//! AVX2 dot products of the grid quantizations against Q8_K activations, chosen at run time (mr-moqui builds for generic
//! x86-64): ggml-cpu's x86 `ggml_vec_dot_iq*_q8_K` (MIT), each 32 values' codebook rows gathered into a vector with
//! their signs put on the activations, multiplied as unsigned by signed bytes, then by each 16 values' multiplier.
//! IQ1_M, whose rows are signed and shifted, stays on the portable loop. The integer sums are the portable loop's; only
//! the f32 sum over the blocks is in another order.
use super::*;
use std::arch::x86_64::*;

/// Whether this CPU has the instructions (std caches the answer).
#[inline]
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// For each byte of 8 sign bits (the first value's the lowest), 8 bytes of 1 or -1, for `_mm256_sign_epi8`.
static SIGN_BYTES: [u64; 256] = {
    let mut out = [0u64; 256];
    let mut bits = 0;
    while bits < 256 {
        let mut v = 0u64;
        let mut j = 0;
        while j < 8 {
            let byte: u64 = if bits >> j & 1 == 1 { 0xff } else { 0x01 };
            v |= byte << (8 * j);
            j += 1;
        }
        out[bits] = v;
        bits += 1;
    }
    out
};

/// [`SIGN_BYTES`] of 7 stored bits, the eighth making the count of negatives even (ggml's `keven_signs_q2xs`).
#[inline(always)]
fn even(bits: u32) -> i64 {
    SIGN_BYTES[even_signs(bits as usize)] as i64
}

#[inline(always)]
fn signs8(byte: u8) -> i64 {
    SIGN_BYTES[byte as usize] as i64
}

/// A codebook row of 4 magnitudes as one integer, as ggml's tables hold it.
#[inline(always)]
fn row4(r: &[i8; 4]) -> i32 {
    i32::from_le_bytes([r[0] as u8, r[1] as u8, r[2] as u8, r[3] as u8])
}

/// A codebook row of 8 magnitudes as one integer.
#[inline(always)]
fn row8(r: &[i8; 8]) -> i64 {
    i64::from_le_bytes(r.map(|v| v as u8))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(x: __m256) -> f32 {
    let r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

/// 32 values' products: `grid`'s magnitudes, `signs` on the activations `q8`, the first 16's sums times `lo` and the
/// second 16's times `hi`, as 8 i32 lanes.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot32(grid: __m256i, signs: __m256i, q8: *const i8, lo: i16, hi: i16) -> __m256i {
    let q8 = _mm256_loadu_si256(q8 as *const __m256i);
    let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8, signs));
    let scales = _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo));
    _mm256_madd_epi16(dot, scales)
}

/// The sum over the blocks: each block's 8 lanes of integer sums (`block`) times its scale and the activations'.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sum_blocks<T>(
    xs: &[T],
    ys: &[BlockQ8K],
    d: impl Fn(&T) -> f32,
    block: impl Fn(&T, &BlockQ8K) -> __m256i,
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (x, y) in xs.iter().zip(ys) {
        let sum = block(x, y);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d(x) * y.d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum(acc)
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq3s(xs: &[BlockIQ3s], ys: &[BlockQ8K]) -> f32 {
    sum_blocks(
        xs,
        ys,
        |x| x.d.to_f32(),
        |x, y| {
            let mut sum = _mm256_setzero_si256();
            for ib in 0..QK_K / 32 {
                let qs = &x.qs[8 * ib..8 * ib + 8];
                let qh = x.qh[ib] as usize;
                let g = |j: usize| row4(&GRID_3S[qs[j] as usize | (qh >> j & 1) << 8]);
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let s = &x.signs[4 * ib..4 * ib + 4];
                let signs =
                    _mm256_set_epi64x(signs8(s[3]), signs8(s[2]), signs8(s[1]), signs8(s[0]));
                let scale = 2 * (x.scales[ib / 2] >> (4 * (ib % 2)) & 0xf) as i16 + 1;
                let p = dot32(grid, signs, y.qs.as_ptr().add(32 * ib), scale, scale);
                sum = _mm256_add_epi32(sum, p);
            }
            sum
        },
    )
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq3xxs(xs: &[BlockIQ3xxs], ys: &[BlockQ8K]) -> f32 {
    0.25 * sum_blocks(
        xs,
        ys,
        |x| x.d.to_f32(),
        |x, y| {
            let mut sum = _mm256_setzero_si256();
            for (ib, aux) in x.scales_signs.as_chunks::<4>().0.iter().enumerate() {
                let aux = u32::from_le_bytes(*aux);
                let q = &x.qs[8 * ib..8 * ib + 8];
                let g = |j: usize| row4(&GRID_3XXS[q[j] as usize]);
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let signs =
                    _mm256_set_epi64x(even(aux >> 21), even(aux >> 14), even(aux >> 7), even(aux));
                let scale = 2 * (aux >> 28) as i16 + 1;
                let p = dot32(grid, signs, y.qs.as_ptr().add(32 * ib), scale, scale);
                sum = _mm256_add_epi32(sum, p);
            }
            sum
        },
    )
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq2s(xs: &[BlockIQ2s], ys: &[BlockQ8K]) -> f32 {
    0.125
        * sum_blocks(
            xs,
            ys,
            |x| x.d.to_f32(),
            |x, y| {
                let mut sum = _mm256_setzero_si256();
                for ib in 0..QK_K / 32 {
                    let qh = x.qh[ib] as usize;
                    let g = |j: usize| {
                        row8(&GRID_2S[x.qs[4 * ib + j] as usize | (qh >> (2 * j) & 3) << 8])
                    };
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let s = &x.signs[4 * ib..4 * ib + 4];
                    let signs =
                        _mm256_set_epi64x(signs8(s[3]), signs8(s[2]), signs8(s[1]), signs8(s[0]));
                    let lo = 2 * (x.scales[ib] & 0xf) as i16 + 1;
                    let hi = 2 * (x.scales[ib] >> 4) as i16 + 1;
                    let p = dot32(grid, signs, y.qs.as_ptr().add(32 * ib), lo, hi);
                    sum = _mm256_add_epi32(sum, p);
                }
                sum
            },
        )
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq2xs(xs: &[BlockIQ2xs], ys: &[BlockQ8K]) -> f32 {
    0.125
        * sum_blocks(
            xs,
            ys,
            |x| x.d.to_f32(),
            |x, y| {
                let mut sum = _mm256_setzero_si256();
                for ib in 0..QK_K / 32 {
                    let q = &x.qs[4 * ib..4 * ib + 4];
                    let g = |j: usize| row8(&GRID_2XS[u16::from_le(q[j]) as usize & 511]);
                    let e = |j: usize| even((u16::from_le(q[j]) >> 9) as u32);
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let signs = _mm256_set_epi64x(e(3), e(2), e(1), e(0));
                    let lo = 2 * (x.scales[ib] & 0xf) as i16 + 1;
                    let hi = 2 * (x.scales[ib] >> 4) as i16 + 1;
                    let p = dot32(grid, signs, y.qs.as_ptr().add(32 * ib), lo, hi);
                    sum = _mm256_add_epi32(sum, p);
                }
                sum
            },
        )
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq2xxs(xs: &[BlockIQ2xxs], ys: &[BlockQ8K]) -> f32 {
    0.125
        * sum_blocks(
            xs,
            ys,
            |x| x.d.to_f32(),
            |x, y| {
                let mut sum = _mm256_setzero_si256();
                for (ib, q) in x.qs.iter().enumerate() {
                    let aux = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                    let g = |j: usize| row8(&GRID_2XXS[q[j] as usize]);
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let signs = _mm256_set_epi64x(
                        even(aux >> 21),
                        even(aux >> 14),
                        even(aux >> 7),
                        even(aux),
                    );
                    let scale = 2 * (aux >> 28) as i16 + 1;
                    let p = dot32(grid, signs, y.qs.as_ptr().add(32 * ib), scale, scale);
                    sum = _mm256_add_epi32(sum, p);
                }
                sum
            },
        )
}
