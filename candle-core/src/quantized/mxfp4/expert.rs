//! Two MXFP4 blocks at a time. The low and high halves retain the even/odd
//! accumulation order of dot_avx2, including the final horizontal sum.
use super::{BlockMXFP4, BlockQ8_0, LEVELS, SCALES};
use crate::quantized::avx::hsum_float_8;
use core::arch::x86_64::*;
use rayon::prelude::*;
use std::ops::Range;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(in crate::quantized) struct Act {
    q: [u8; 64],
    d: [f32; 16],
}

pub(in crate::quantized) fn supported() -> bool {
    is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// Shift signed activations into VNNI's unsigned input. The same correction
/// (-128 times the sum of each four levels) applies to every token.
pub(in crate::quantized) fn prepare(xs: &[BlockQ8_0]) -> Vec<Act> {
    xs.par_chunks_exact(2)
        .map(|b| {
            let mut a = Act {
                q: [0; 64],
                d: [0.; 16],
            };
            for (i, x) in b.iter().enumerate() {
                a.q[i * 32..][..32].copy_from_slice(&x.qs.map(|v| v as u8 ^ 128));
                a.d[i * 8..][..8].fill(x.d.to_f32());
            }
            a
        })
        .collect()
}

#[target_feature(enable = "avx512vnni,avx512vbmi,avx512bw,avx512dq,avx2,fma")]
pub(in crate::quantized) fn rows(
    weights: &[BlockMXFP4],
    kb: usize,
    rows: Range<usize>,
    acts: &[Act],
    pairs: &[usize],
    divisor: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    let blocks = kb / 2;
    for group in pairs.chunks(6) {
        let input = |pair: &usize| {
            let offset = *pair / divisor * blocks;
            &acts[offset..offset + blocks]
        };
        // Six tokens use 48 KiB for a 4096-wide down projection. Specialize
        // the smaller groups as well so the accumulators stay in registers.
        macro_rules! tile {
            ($count:literal) => {{
                let xs: [&[Act]; $count] = std::array::from_fn(|i| input(&group[i]));
                for row in rows.clone() {
                    let w = &weights[row * kb..][..kb];
                    let values = dot(w, xs);
                    for (&pair, v) in group.iter().zip(values) {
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
#[target_feature(enable = "avx512vnni,avx512vbmi,avx512bw,avx512dq,avx2,fma")]
fn dot<const N: usize>(w: &[BlockMXFP4], input: [&[Act]; N]) -> [f32; N] {
    // SAFETY: LEVELS has 16 bytes and the permutation has 64. Both loads are unaligned.
    let levels = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(LEVELS.as_ptr().cast()) });
    // Skip both exponents and duplicate each block's data into two 16-byte
    // lanes. In lanes 1 and 3 select the high nibble instead of the low.
    let idx: [u8; 64] = std::array::from_fn(|i| (i % 16 + 1 + i / 32 * 17) as u8);
    let idx = unsafe { _mm512_loadu_si512(idx.as_ptr().cast()) };
    let mut acc = [_mm512_setzero_ps(); N];
    for (i, b) in w.as_chunks::<2>().0.iter().enumerate() {
        // SAFETY: each pair holds exactly 34 consecutive bytes.
        let packed = unsafe { _mm512_maskz_loadu_epi8((1 << 34) - 1, b.as_ptr().cast()) };
        let codes = _mm512_permutexvar_epi8(idx, packed);
        let codes = _mm512_mask_srli_epi16::<4>(codes, 0xff00ff00, codes);
        let levels = _mm512_shuffle_epi8(levels, _mm512_and_si512(codes, _mm512_set1_epi8(15)));
        let correction = _mm512_sub_epi32(
            _mm512_setzero_si512(),
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(-128), levels),
        );
        let scale = _mm512_mask_blend_ps(
            0xff00,
            _mm512_set1_ps(SCALES[b[0].e as usize]),
            _mm512_set1_ps(SCALES[b[1].e as usize]),
        );
        for j in 0..N {
            // SAFETY: each input slice contains blocks elements. Each Act
            // holds a complete vector of bytes and one of float scales.
            let (q, d) = unsafe {
                let a = &input[j][i];
                (
                    _mm512_load_si512(a.q.as_ptr().cast()),
                    _mm512_load_ps(a.d.as_ptr()),
                )
            };
            let dots = _mm512_dpbusd_epi32(correction, q, levels);
            acc[j] = _mm512_fmadd_ps(_mm512_mul_ps(scale, d), _mm512_cvtepi32_ps(dots), acc[j]);
        }
    }
    std::array::from_fn(|j| {
        let sum = _mm256_add_ps(
            _mm512_castps512_ps256(acc[j]),
            _mm512_extractf32x8_ps::<1>(acc[j]),
        );
        hsum_float_8(sum)
    })
}
