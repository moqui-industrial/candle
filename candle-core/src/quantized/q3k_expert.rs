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

// A scaled Q3_K level lies in [-124, 128], so a bias of 127 fits
// the full range in one unsigned byte. Cancel the bias once per
// activation, in the same eight integer lanes as the AVX2 dot.
#[repr(C, align(64))]
pub(super) struct Act {
    qs: [i8; 256],
    correction: __m256i,
    d: f32,
}

pub(super) fn prepare(xs: &[f32]) -> Vec<Act> {
    use rayon::prelude::*;
    assert!(supported());
    xs.par_chunks_exact(256)
        .map(|v| {
            use super::k_quants::GgmlType;
            let mut q = BlockQ8K::zeros();
            BlockQ8K::from_float(v, std::slice::from_mut(&mut q));
            // SAFETY: supported() checked the required CPU features.
            unsafe { prepare_block(&q) }
        })
        .collect()
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
fn prepare_block(x: &BlockQ8K) -> Act {
    let mut sum = _mm512_setzero_si512();
    for bytes in x.qs.as_chunks::<64>().0 {
        // SAFETY: the unaligned load covers one complete chunk.
        let q = unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) };
        sum = _mm512_dpbusd_epi32(sum, _mm512_set1_epi8(127), q);
    }
    let correction = _mm256_add_epi32(
        _mm512_castsi512_si256(sum),
        _mm512_extracti64x4_epi64::<1>(sum),
    );
    Act {
        qs: x.qs,
        correction,
        d: x.d,
    }
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
pub(super) fn rows(
    weights: &[BlockQ3K],
    kb: usize,
    rows: Range<usize>,
    acts: &[Act],
    pairs: &[usize],
    divisor: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    // Rows are reused across all groups of routed tokens for this expert.
    let decoded: Vec<_> = weights[rows.start * kb..rows.end * kb]
        .iter()
        .map(|b| unpack(b))
        .collect();
    for group in pairs.chunks(6) {
        macro_rules! tile {
            ($count:literal) => {{
                let xs: [&[Act]; $count] =
                    std::array::from_fn(|i| &acts[group[i] / divisor * kb..][..kb]);
                for (row, w) in rows.clone().zip(decoded.chunks_exact(kb)) {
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

struct RowBlock {
    values: [__m512i; 4],
    d: f32,
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
fn unpack(b: &BlockQ3K) -> RowBlock {
    // SAFETY: the packed arrays contain exactly 64 and 32 bytes.
    let packed = unsafe { _mm512_loadu_si512(b.qs.as_ptr().cast()) };
    let mask = _mm512_broadcast_i64x4(unsafe { _mm256_loadu_si256(b.hmask.as_ptr().cast()) });
    let [lo, hi, extra] =
        std::array::from_fn(|i| u32::from_le_bytes(b.scales.as_chunks::<4>().0[i]));
    let mut values = [_mm512_setzero_si512(); 4];
    for part in 0..4 {
        let nibble = if part % 2 == 0 { lo } else { hi } >> (4 * (part / 2));
        let sc = (nibble & 0x0f0f0f0f) | (((extra >> (2 * part)) & 0x03030303) << 4);
        let sc = _mm_sub_epi8(_mm_cvtsi32_si128(sc as i32), _mm_set1_epi8(32));
        let sc = _mm512_permutexvar_epi16(
            _mm512_set_epi16(
                3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
                0, 0, 0, 0,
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
        let codes = _mm512_mask_add_epi8(
            low,
            _mm512_test_epi8_mask(mask, bits),
            low,
            _mm512_set1_epi8(4),
        );
        // Each byte is (code - 4) * scale + 127. The low byte's
        // result is in [3, 255], so there is no carry to its neighbor.
        let levels = _mm512_sub_epi16(codes, _mm512_set1_epi16(0x0404));
        values[part as usize] =
            _mm512_add_epi16(_mm512_mullo_epi16(levels, sc), _mm512_set1_epi16(0x7f7f));
    }
    RowBlock {
        values,
        d: b.d.to_f32(),
    }
}

#[inline]
#[target_feature(enable = "avx512vnni,avx512bw,avx512dq,avx2,fma")]
fn dot<const N: usize>(w: &[RowBlock], xs: [&[Act]; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    for (i, b) in w.iter().enumerate() {
        for j in 0..N {
            let a = &xs[j][i];
            let mut sum = _mm512_setzero_si512();
            for (&values, chunk) in b.values.iter().zip(a.qs.as_chunks::<64>().0) {
                // SAFETY: Act has four full aligned chunks at offset zero.
                let q = unsafe { _mm512_load_si512(chunk.as_ptr().cast()) };
                sum = _mm512_dpbusd_epi32(sum, values, q);
            }
            let folded = _mm256_add_epi32(
                _mm512_castsi512_si256(sum),
                _mm512_extracti64x4_epi64::<1>(sum),
            );
            let dots = _mm256_sub_epi32(folded, a.correction);
            let scale = _mm256_set1_ps(a.d * b.d);
            acc[j] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dots), acc[j]);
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
                .map(|i| {
                    if i % 11 == 0 {
                        // Adjacent scale groups exercise +128 and -124 in the
                        // scaled levels. The bias must keep both in a byte.
                        BlockQ3K {
                            hmask: [0; 32],
                            qs: [0; 64],
                            scales: std::array::from_fn(|i| if i % 2 == 0 { 0 } else { 255 }),
                            d: half::f16::ONE,
                        }
                    } else {
                        BlockQ3K {
                            hmask: std::array::from_fn(|_| rand()),
                            qs: std::array::from_fn(|_| rand()),
                            scales: std::array::from_fn(|_| rand()),
                            d: half::f16::from_f32(rand() as i8 as f32 / 1024.),
                        }
                    }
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
