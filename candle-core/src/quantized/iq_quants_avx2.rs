//! AVX2 dot products of IQ4_NL (against Q8_0) and IQ4_XS (against Q8_K), chosen at run time as mr-moqui builds for
//! generic x86-64: ggml-cpu's x86 `ggml_vec_dot_iq4_nl_q8_0` and `ggml_vec_dot_iq4_xs_q8_K` (MIT). The codes look up
//! their levels by a byte shuffle, and the levels (signed) multiply the activations through the sign trick of ggml's
//! `mul_add_epi8`. The integer sums are the portable loop's; only the f32 sum over the blocks is in another order.
use super::*;
use std::arch::x86_64::*;

/// Whether this CPU has the instructions (std caches the answer).
#[inline]
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(x: __m256) -> f32 {
    let r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    let r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

/// A block's 32 levels: the 16 bytes of codes, the low nibbles first then the high ones, as the values are ordered.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn levels(qs: *const u8) -> __m256i {
    let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);
    let q = _mm_loadu_si128(qs as *const __m128i);
    _mm256_set_m128i(
        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), m4)),
        _mm_shuffle_epi8(values, _mm_and_si128(q, m4)),
    )
}

/// Signed bytes `x` times signed bytes `y`, adjacent pairs summed into 16 i16 lanes (ggml's `mul_add_epi8`).
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn mul_add(x: __m256i, y: __m256i) -> __m256i {
    _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq4nl(xs: &[BlockIQ4nl], ys: &[BlockQ8_0]) -> f32 {
    let one = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (x, y) in xs.iter().zip(ys) {
        let q8 = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
        let p = _mm256_madd_epi16(mul_add(levels(x.qs.as_ptr()), q8), one);
        let d = _mm256_set1_ps(x.d.to_f32() * y.d.to_f32());
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc);
    }
    hsum(acc)
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn iq4xs(xs: &[BlockIQ4xs], ys: &[BlockQ8K]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (x, y) in xs.iter().zip(ys) {
        let mut sum = _mm256_setzero_si256();
        for ib in 0..QK_K / 32 {
            let q8 = _mm256_loadu_si256(y.qs.as_ptr().add(32 * ib) as *const __m256i);
            let p = mul_add(levels(x.qs.as_ptr().add(16 * ib)), q8);
            let scale = _mm256_set1_epi16((x.scale(ib) - 32) as i16);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, scale));
        }
        acc = _mm256_fmadd_ps(
            _mm256_set1_ps(x.d.to_f32() * y.d),
            _mm256_cvtepi32_ps(sum),
            acc,
        );
    }
    hsum(acc)
}
