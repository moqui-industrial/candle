//! Share Q3_K unpacking between the routed tokens of a prompt. Each 64
//! weights use the same 32 packed bytes twice and four signed subscales.
use super::avx::hsum_float_8;
use super::k_quants::{BlockQ3K, BlockQ8K};
use core::arch::x86_64::*;
use std::ops::Range;

pub(super) fn supported() -> bool {
    is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
pub(super) fn rows(
    weights: &[BlockQ3K],
    kb: usize,
    rows: Range<usize>,
    acts: &[BlockQ8K],
    pairs: &[usize],
    divisor: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    for group in pairs.chunks(6) {
        macro_rules! tile {
            ($count:literal) => {{
                let xs: [&[BlockQ8K]; $count] =
                    std::array::from_fn(|i| &acts[group[i] / divisor * kb..][..kb]);
                for row in rows.clone() {
                    let w = &weights[row * kb..][..kb];
                    for (&pair, v) in group.iter().zip(dot(w, xs)) {
                        put(pair, row, v);
                    }
                }
            }};
        }
        match group.len() {
            1 => tile!(1),
            2 => tile!(2),
            3 => tile!(3),
            4 => tile!(4),
            5 => tile!(5),
            _ => tile!(6),
        }
    }
}

#[inline]
#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
fn dot<const N: usize>(w: &[BlockQ3K], xs: [&[BlockQ8K]; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    for (i, b) in w.iter().enumerate() {
        // SAFETY: the packed arrays contain exactly 64 and 32 bytes.
        let packed = unsafe { _mm512_loadu_si512(b.qs.as_ptr().cast()) };
        let mask = _mm512_broadcast_i64x4(unsafe { _mm256_loadu_si256(b.hmask.as_ptr().cast()) });
        let [lo, hi, extra] =
            std::array::from_fn(|i| u32::from_le_bytes(b.scales.as_chunks::<4>().0[i]));
        let mut sums = [_mm512_setzero_si512(); N];
        for part in 0..4 {
            let nibble = if part % 2 == 0 { lo } else { hi } >> (4 * (part / 2));
            let sc = (nibble & 0x0f0f0f0f) | (((extra >> (2 * part)) & 0x03030303) << 4);
            let sc = _mm_sub_epi8(_mm_cvtsi32_si128(sc as i32), _mm_set1_epi8(32));
            let sc = _mm512_permutexvar_epi16(
                _mm512_set_epi16(
                    3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0,
                    0, 0, 0, 0, 0, 0,
                ),
                _mm512_cvtepi8_epi16(_mm256_castsi128_si256(sc)),
            );
            let bytes = if part < 2 {
                _mm512_shuffle_i64x2::<0x44>(packed, packed)
            } else {
                _mm512_shuffle_i64x2::<0xee>(packed, packed)
            };
            let shift = 4 * (part % 2);
            let shifts = _mm512_mask_blend_epi32(
                0xff00,
                _mm512_set1_epi32(shift),
                _mm512_set1_epi32(shift + 2),
            );
            let low = _mm512_and_si512(_mm512_srlv_epi32(bytes, shifts), _mm512_set1_epi8(3));
            let bits = _mm512_mask_blend_epi8(
                0xffffffff00000000,
                _mm512_set1_epi8(1 << (part * 2)),
                _mm512_set1_epi8(2 << (part * 2)),
            );
            let high =
                _mm512_maskz_mov_epi8(!_mm512_test_epi8_mask(mask, bits), _mm512_set1_epi8(4));
            for j in 0..N {
                // SAFETY: each chunk covers 64 of the 256 activation bytes.
                let q = unsafe {
                    _mm512_loadu_si512(xs[j][i].qs.as_ptr().add(part as usize * 64).cast())
                };
                let v =
                    _mm512_sub_epi16(_mm512_maddubs_epi16(low, q), _mm512_maddubs_epi16(high, q));
                sums[j] = _mm512_dpwssd_epi32(sums[j], v, sc);
            }
        }
        for j in 0..N {
            // Fold before conversion and keep AVX2's block and FMA order.
            let sum = _mm256_add_epi32(
                _mm512_castsi512_si256(sums[j]),
                _mm512_extracti64x4_epi64::<1>(sums[j]),
            );
            let scale = _mm256_set1_ps(xs[j][i].d * b.d.to_f32());
            acc[j] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum), acc[j]);
        }
    }
    std::array::from_fn(|j| hsum_float_8(acc[j]))
}

#[test]
fn grouped_q3k_matches_individual_dots() -> crate::Result<()> {
    use super::{k_quants::GgmlType, Blocks, QuantizedType};
    let (experts, n, topk) = (4, 33, 2);
    // Groups of 8, 5, 4, 3 exercise every tile size except one, then a
    // duplicate route in the eighth token leaves one group of seven.
    let mut ids = [0, 1, 0, 2, 0, 1, 0, 3, 0, 2, 0, 1, 0, 2, 0, 3, 1, 2, 1, 3];
    let mut seed = 17u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as u8
    };
    for kb in [3, 16] {
        let k = kb * 256;
        let w = Blocks::Owned(
            (0..experts * n * kb)
                .map(|_| BlockQ3K {
                    hmask: std::array::from_fn(|_| rand()),
                    qs: std::array::from_fn(|_| rand()),
                    scales: std::array::from_fn(|_| rand()),
                    d: half::f16::from_f32(rand() as i8 as f32 / 1024.),
                })
                .collect(),
        );
        for slots in [1, topk] {
            let x: Vec<_> = (0..ids.len() / topk * slots * k)
                .map(|_| rand() as i8 as f32 / 128.)
                .collect();
            let mut dst = vec![0.; ids.len() * n];
            w.indexed_matmul_t((experts, n, k), &x, slots, &ids, topk, &mut dst)?;
            let mut q = vec![BlockQ8K::zeros(); kb];
            for (pair, &e) in ids.iter().enumerate() {
                let offset = pair / (topk / slots) * k;
                BlockQ8K::from_float(&x[offset..offset + k], &mut q);
                for row in 0..n {
                    let start = (e as usize * n + row) * kb;
                    let dot = BlockQ3K::vec_dot(k, &w.as_slice()[start..start + kb], &q);
                    assert_eq!(dst[pair * n + row].to_bits(), dot.to_bits());
                }
            }
        }
        ids[14] = 3;
    }
    Ok(())
}
