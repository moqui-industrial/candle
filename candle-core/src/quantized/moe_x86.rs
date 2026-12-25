//! A K-quant's or an i-quant's weight row against many tokens' Q8_K activations on x86 with AVX-512 VNNI
//! ([`super`]): the row is unpacked once, and each token's dot product is a handful of wide instructions a superblock.
//!
//! For a superblock of 256 values, with `q` the unsigned stored values and `a` the activations (scale `da`):
//!
//! ```text
//! Q4_K, Q5_K: sum = da * (d * sum_sub(sc_sub * sum(q a)) - dmin * sum_sub(m_sub * sum(a)))
//! Q6_K:       sum = da * (d * sum_sub(sc_sub * sum(q a)) - 32 d * sum_sub(sc_sub * sum(a)))   (values q - 32)
//! i-quants:   sum = da * d * sum_sub(sc_sub * (sum(q a) - 128 * sum(a)))                      (values q - 128)
//! ```
//!
//! Weights and activations alike are laid out so that each 32-bit lane of the four 64-byte groups of a superblock
//! holds values of one sub-block (two lanes a sub-block of 32 for Q4_K and Q5_K, one a sub-block of 16 for the others):
//! `vpdpbusd` (u8 times i8, four products summed into each i32 lane) then sums a superblock into one vector whose lanes
//! each belong to one sub-block, the scales apply as a vector of floats, and the second term is one more multiply-add
//! of the sub-blocks' scales with the activations' sums, prepared with the activations. An i-quant's values are signed
//! levels of a codebook, so its second term is taken off in whole numbers, before any rounding: each lane is exactly
//! the vec-dot kernels' sum. Every i-quant reads the activations alike.

use super::{BlockQ8K, GgmlDType, QK_K};
use crate::quantized::iq_grid_quants::{self, GridRows};
use crate::quantized::iq_quants::{BlockIQ4xs, KVALUES_IQ4NL};
use crate::quantized::k_quants::{BlockQ4K, BlockQ5K, BlockQ6K};
use core::arch::x86_64::*;

/// A row's superblock unpacked: its values in the lane layout, and per lane the factor of the first term and of the
/// second.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct Unpacked {
    q: [u8; QK_K],
    sc: [f32; 16],
    mn: [f32; 16],
}

impl Unpacked {
    pub(super) const ZERO: Self = Self {
        q: [0; QK_K],
        sc: [0.0; 16],
        mn: [0.0; 16],
    };
}

/// An activation's superblock prepared: its values in the lane layout, its scale, and per lane its share of the
/// sums the second term takes (times the scale; for the i-quants the whole second term, without the scale).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct Act {
    qs: [i8; QK_K],
    bs: [f32; 16],
    d: f32,
}

impl Act {
    pub(super) const ZERO: Self = Self {
        qs: [0; QK_K],
        bs: [0.0; 16],
        d: 0.0,
    };
}

/// Two lanes a sub-block of 32 (Q4_K, Q5_K), or one a sub-block of 16 (Q6_K; the i-quants, whose stored values are
/// their signed levels plus [`BIAS`]).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Layout {
    K4,
    K6,
    Signed,
}

/// What makes an i-quant's levels, -127 to 113 at the widest (IQ4_XS), unsigned bytes: a flip of the top bit.
const BIAS: i32 = 128;

pub(super) fn layout(dtype: GgmlDType) -> Layout {
    match dtype {
        GgmlDType::Q4K | GgmlDType::Q5K => Layout::K4,
        GgmlDType::Q6K => Layout::K6,
        _ => Layout::Signed,
    }
}

/// For group `z` and lane `l`, the index of the 4 values (a dword of the natural order) the lane holds.
const fn source(layout: Layout, z: usize, l: usize) -> usize {
    match layout {
        // Sub-block l / 2's dwords 2z + l % 2 (of its 8).
        Layout::K4 => (l / 2) * 8 + 2 * z + l % 2,
        // Sub-block l's dword z (of its 4).
        Layout::K6 | Layout::Signed => l * 4 + z,
    }
}

const fn sources(layout: Layout) -> [[u32; 16]; 4] {
    let mut t = [[0u32; 16]; 4];
    let mut z = 0;
    while z < 4 {
        let mut l = 0;
        while l < 16 {
            t[z][l] = source(layout, z, l) as u32;
            l += 1;
        }
        z += 1;
    }
    t
}

const SOURCES_K4: [[u32; 16]; 4] = sources(Layout::K4);
const SOURCES_K6: [[u32; 16]; 4] = sources(Layout::K6);

fn sources_of(layout: Layout) -> &'static [[u32; 16]; 4] {
    match layout {
        Layout::K4 => &SOURCES_K4,
        Layout::K6 | Layout::Signed => &SOURCES_K6,
    }
}

/// Whether `dtype` has this kernel on this CPU.
pub(crate) fn supported(dtype: GgmlDType) -> bool {
    use std::sync::OnceLock;
    static VNNI: OnceLock<bool> = OnceLock::new();
    (matches!(
        dtype,
        GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K | GgmlDType::IQ4XS
    ) || iq_grid_quants::is_grid(dtype))
        && *VNNI.get_or_init(|| {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("f16c")
        })
}

/// An activation's Q8_K block laid out for `dtype`'s rows.
pub(super) fn prepare_one(lay: Layout, x: &BlockQ8K, a: &mut Act) {
    // SAFETY: i8 and u8 have one layout; AVX-512F is there wherever this module's kernels are used.
    unsafe {
        to_lanes(
            &*(x.qs.as_ptr() as *const [u8; QK_K]),
            sources_of(lay),
            &mut *(a.qs.as_mut_ptr() as *mut [u8; QK_K]),
        )
    };
    for l in 0..16 {
        a.bs[l] = match lay {
            // Each of the sub-block's two lanes takes half its sum.
            Layout::K4 => x.d * ((x.bsums[l / 2 * 2] as f32 + x.bsums[l / 2 * 2 + 1] as f32) * 0.5),
            Layout::K6 => x.d * x.bsums[l] as f32,
            // At most 128 * 16 * 128, so exact.
            Layout::Signed => (BIAS * x.bsums[l] as i32) as f32,
        };
    }
    a.d = x.d;
}

/// The row against `N` tokens at once, so the row's values and factors are loaded once for them.
///
/// # Safety
/// This CPU has the kernels ([`supported`]); each of `acts` is as long as `row`, prepared for its layout `lay`.
pub(super) unsafe fn dots<const N: usize>(
    lay: Layout,
    row: &[Unpacked],
    acts: [&[Act]; N],
) -> [f32; N] {
    match lay {
        Layout::Signed => dots_of::<N, true>(row, acts),
        Layout::K4 | Layout::K6 => dots_of::<N, false>(row, acts),
    }
}

#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots_of<const N: usize, const SIGNED: bool>(
    row: &[Unpacked],
    acts: [&[Act]; N],
) -> [f32; N] {
    let mut acc = [_mm512_setzero_ps(); N];
    for (b, u) in row.iter().enumerate() {
        let w = [
            _mm512_load_si512(u.q.as_ptr() as *const _),
            _mm512_load_si512(u.q.as_ptr().add(64) as *const _),
            _mm512_load_si512(u.q.as_ptr().add(128) as *const _),
            _mm512_load_si512(u.q.as_ptr().add(192) as *const _),
        ];
        let sc = _mm512_load_ps(u.sc.as_ptr());
        let mn = _mm512_load_ps(u.mn.as_ptr());
        for i in 0..N {
            let a = &acts[i][b];
            let x = |z: usize| _mm512_load_si512(a.qs.as_ptr().add(z * 64) as *const _);
            // Two chains of two, so the products' latency overlaps.
            let even = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[0], x(0));
            let odd = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[1], x(1));
            let even = _mm512_dpbusd_epi32(even, w[2], x(2));
            let odd = _mm512_dpbusd_epi32(odd, w[3], x(3));
            let sums = _mm512_cvtepi32_ps(_mm512_add_epi32(even, odd));
            let (bs, d) = (_mm512_load_ps(a.bs.as_ptr()), _mm512_set1_ps(a.d));
            if SIGNED {
                // Both below 2^24, so the difference is exact.
                let f = _mm512_mul_ps(_mm512_sub_ps(sums, bs), d);
                acc[i] = _mm512_fmadd_ps(f, sc, acc[i]);
            } else {
                acc[i] = _mm512_fmadd_ps(_mm512_mul_ps(sums, d), sc, acc[i]);
                acc[i] = _mm512_fnmadd_ps(mn, bs, acc[i]);
            }
        }
    }
    let mut out = [0f32; N];
    for i in 0..N {
        out[i] = _mm512_reduce_add_ps(acc[i]);
    }
    out
}

/// Superblock `b` of the row at `row` unpacked straight to the lane layout: each lane's dword of packed bytes picked
/// by a two-register permute, its nibble (and Q5_K's fifth bit, Q6_K's two high bits) shifted out per lane. An i-quant's
/// levels come from its codebook in the values' own order, and are laid out from there.
///
/// # Safety
/// `supported(dtype)`, and `row` points to more than `b` readable blocks of `dtype`.
#[target_feature(enable = "avx512f,avx512bw,f16c")]
pub(super) unsafe fn unpack(dtype: GgmlDType, row: *const u8, b: usize, u: &mut Unpacked) {
    match dtype {
        GgmlDType::Q4K => {
            let blk = &*(row as *const BlockQ4K).add(b);
            lanes_k4(&blk.qs, None, &mut u.q);
            factors_k4(
                &blk.scales,
                f16_bits(blk.d.to_bits()),
                f16_bits(blk.dmin.to_bits()),
                u,
            );
        }
        GgmlDType::Q5K => {
            let blk = &*(row as *const BlockQ5K).add(b);
            lanes_k4(&blk.qs, Some(&blk.qh), &mut u.q);
            factors_k4(
                &blk.scales,
                f16_bits(blk.d.to_bits()),
                f16_bits(blk.dmin.to_bits()),
                u,
            );
        }
        GgmlDType::Q6K => {
            let blk = &*(row as *const BlockQ6K).add(b);
            lanes_q6k(blk, &mut u.q);
            let d = f16_bits(blk.d.to_bits());
            let sc = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    blk.scales.as_ptr() as *const _
                ))),
                _mm512_set1_ps(d),
            );
            _mm512_store_ps(u.sc.as_mut_ptr(), sc);
            _mm512_store_ps(u.mn.as_mut_ptr(), _mm512_mul_ps(sc, _mm512_set1_ps(32.0)));
        }
        GgmlDType::IQ4XS => {
            let blk = &*(row as *const BlockIQ4xs).add(b);
            let mut natural = Natural([0; QK_K]);
            levels_iq4(&blk.qs, &mut natural);
            to_lanes(&natural.0, sources_of(Layout::Signed), &mut u.q);
            let d = blk.d.to_f32();
            u.sc = std::array::from_fn(|l| d * (blk.scale(l / 2) - 32) as f32);
        }
        _ => {
            let mut rows = GridRows::ZERO;
            let d = iq_grid_quants::read(dtype, row, b, &mut rows);
            let mut natural = Natural([0; QK_K]);
            let signs = rows.signs.as_ptr() as *const u64;
            for z in 0..4 {
                let v = _mm512_loadu_si512(rows.values.as_ptr().add(z * 64) as *const _);
                let v = _mm512_mask_sub_epi8(
                    v,
                    signs.add(z).read_unaligned(),
                    _mm512_setzero_si512(),
                    v,
                );
                let q = _mm512_xor_si512(v, _mm512_set1_epi8(BIAS as i8));
                _mm512_store_si512(natural.0.as_mut_ptr().add(z * 64) as *mut _, q);
            }
            to_lanes(&natural.0, sources_of(Layout::Signed), &mut u.q);
            let sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(rows.scales.as_ptr() as *const _));
            _mm512_store_ps(
                u.sc.as_mut_ptr(),
                _mm512_mul_ps(_mm512_cvtepi32_ps(sc), _mm512_set1_ps(d)),
            );
        }
    }
}

/// A superblock's stored values in their own order.
#[repr(C, align(64))]
struct Natural([u8; QK_K]);

/// The level of each of IQ4_XS's codes, plus [`BIAS`].
const LEVELS_IQ4: [u8; 16] = {
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = (KVALUES_IQ4NL[i] as i32 + BIAS) as u8;
        i += 1;
    }
    out
};

// Each 32 values' codes are 16 bytes, the first 16 values in the low nibbles and the others in the high ones.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn levels_iq4(qs: &[u8; QK_K / 2], out: &mut Natural) {
    let levels = _mm512_broadcast_i32x4(_mm_loadu_si128(LEVELS_IQ4.as_ptr() as *const _));
    let twice = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for z in 0..4 {
        let q = _mm256_loadu_si256(qs.as_ptr().add(z * 32) as *const _);
        let q = _mm512_permutexvar_epi64(twice, _mm512_castsi256_si512(q));
        // The second and the fourth 16 bytes take the high nibbles.
        let q = _mm512_mask_srli_epi32::<4>(q, 0xF0F0, q);
        let codes = _mm512_and_si512(q, _mm512_set1_epi8(0x0F));
        _mm512_store_si512(
            out.0.as_mut_ptr().add(z * 64) as *mut _,
            _mm512_shuffle_epi8(levels, codes),
        );
    }
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_bits(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

/// For group `z`, the index of each lane's dword among the packed bytes it is cut from (`qs` for Q4_K and Q5_K, `ql`
/// for Q6_K), and among the high bits (`qh`).
const fn packed_sources(layout: Layout) -> ([[u32; 16]; 4], [[u32; 16]; 4]) {
    let (mut lo, mut hi) = ([[0u32; 16]; 4], [[0u32; 16]; 4]);
    let mut z = 0;
    while z < 4 {
        let mut l = 0;
        while l < 16 {
            let (a, b) = match layout {
                // Sub-block l / 2 is chunk l / 4's low or high nibbles; its dword 2z + l % 2.
                Layout::K4 => ((l / 4) * 8 + 2 * z + l % 2, 2 * z + l % 2),
                // Sub-block l (16 values) is in half l / 8, at ql byte (l % 4) * 16 and qh byte (l % 2) * 16.
                Layout::K6 | Layout::Signed => (
                    (l / 8) * 16 + (l % 4) * 4 + z,
                    (l / 8) * 8 + (l % 2) * 4 + z,
                ),
            };
            lo[z][l] = a as u32;
            hi[z][l] = b as u32;
            l += 1;
        }
        z += 1;
    }
    (lo, hi)
}

const PACKED_K4: ([[u32; 16]; 4], [[u32; 16]; 4]) = packed_sources(Layout::K4);
const PACKED_K6: ([[u32; 16]; 4], [[u32; 16]; 4]) = packed_sources(Layout::K6);

// Q4_K, Q5_K: sub-block s is chunk s / 2's low (even s) or high (odd s) nibbles, its fifth bit Q5_K's bit s of qh.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn lanes_k4(qs: &[u8; QK_K / 2], qh: Option<&[u8; QK_K / 8]>, out: &mut [u8; QK_K]) {
    let (q0, q1) = (
        _mm512_loadu_si512(qs.as_ptr() as *const _),
        _mm512_loadu_si512(qs.as_ptr().add(64) as *const _),
    );
    let low = _mm512_set1_epi8(0x0F);
    let high_nibble: __mmask16 = 0xCCCC; // lanes l with (l / 2) odd
    let qh = qh.map(|qh| _mm512_castsi256_si512(_mm256_loadu_si256(qh.as_ptr() as *const _)));
    let bit = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    for z in 0..4 {
        let v = _mm512_permutex2var_epi32(
            q0,
            _mm512_loadu_si512(PACKED_K4.0[z].as_ptr() as *const _),
            q1,
        );
        let lo = _mm512_and_si512(v, low);
        let hi = _mm512_and_si512(_mm512_srli_epi32(v, 4), low);
        let mut q = _mm512_mask_blend_epi32(high_nibble, lo, hi);
        if let Some(qh) = qh {
            let h = _mm512_permutexvar_epi32(
                _mm512_loadu_si512(PACKED_K4.1[z].as_ptr() as *const _),
                qh,
            );
            let h = _mm512_and_si512(_mm512_srlv_epi32(h, bit), _mm512_set1_epi8(1));
            q = _mm512_or_si512(q, _mm512_slli_epi32(h, 4));
        }
        _mm512_store_si512(out.as_mut_ptr().add(z * 64) as *mut _, q);
    }
}

// Q6_K: in each half of 128, ql's low nibbles hold values 0..64 and its high ones 64..128; qh two bits a value, from
// bit 2 * ((v % 128) / 32).
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn lanes_q6k(blk: &BlockQ6K, out: &mut [u8; QK_K]) {
    let (l0, l1) = (
        _mm512_loadu_si512(blk.ql.as_ptr() as *const _),
        _mm512_loadu_si512(blk.ql.as_ptr().add(64) as *const _),
    );
    let qh = _mm512_loadu_si512(blk.qh.as_ptr() as *const _);
    let low = _mm512_set1_epi8(0x0F);
    let high_nibble: __mmask16 = 0xF0F0; // lanes l with l % 8 >= 4
                                         // Lane l's shift: 2 * ((l % 8) / 2).
    let shift = _mm512_set_epi32(6, 6, 4, 4, 2, 2, 0, 0, 6, 6, 4, 4, 2, 2, 0, 0);
    for z in 0..4 {
        let v = _mm512_permutex2var_epi32(
            l0,
            _mm512_loadu_si512(PACKED_K6.0[z].as_ptr() as *const _),
            l1,
        );
        let lo = _mm512_and_si512(v, low);
        let hi = _mm512_and_si512(_mm512_srli_epi32(v, 4), low);
        let nib = _mm512_mask_blend_epi32(high_nibble, lo, hi);
        let h =
            _mm512_permutexvar_epi32(_mm512_loadu_si512(PACKED_K6.1[z].as_ptr() as *const _), qh);
        let h = _mm512_and_si512(_mm512_srlv_epi32(h, shift), _mm512_set1_epi8(3));
        _mm512_store_si512(
            out.as_mut_ptr().add(z * 64) as *mut _,
            _mm512_or_si512(nib, _mm512_slli_epi32(h, 4)),
        );
    }
}

// Each output group's dwords from the four natural groups: two two-source permutes and a blend.
#[target_feature(enable = "avx512f")]
unsafe fn to_lanes(natural: &[u8; QK_K], src: &[[u32; 16]; 4], out: &mut [u8; QK_K]) {
    let n = |z: usize| _mm512_loadu_si512(natural.as_ptr().add(z * 64) as *const _);
    let (n0, n1, n2, n3) = (n(0), n(1), n(2), n(3));
    for (z, idx) in src.iter().enumerate() {
        let idx = _mm512_loadu_si512(idx.as_ptr() as *const _);
        let low = _mm512_permutex2var_epi32(n0, idx, n1);
        let high = _mm512_permutex2var_epi32(n2, idx, n3);
        // Lanes whose source is in the second half (index bit 5) take the second permute.
        let upper = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
        _mm512_store_si512(
            out.as_mut_ptr().add(z * 64) as *mut _,
            _mm512_mask_blend_epi32(upper, low, high),
        );
    }
}

// ggml's 6-bit scales and mins of the eight sub-blocks of a Q4_K or Q5_K superblock.
fn scales_mins_k4(scales: &[u8; 12]) -> ([u8; 16], [u8; 16]) {
    let (mut sc, mut mn) = ([0u8; 16], [0u8; 16]);
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        mn[j] = scales[j + 4] & 63;
        sc[j + 4] = (scales[j + 8] & 0x0F) | ((scales[j] >> 6) << 4);
        mn[j + 4] = (scales[j + 8] >> 4) | ((scales[j + 4] >> 6) << 4);
    }
    (sc, mn)
}

// Lane l takes sub-block l / 2's scale and min.
#[target_feature(enable = "avx512f")]
unsafe fn factors_k4(scales: &[u8; 12], d: f32, dmin: f32, u: &mut Unpacked) {
    let (sc, mn) = scales_mins_k4(scales);
    let pair = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    let lanes = |v: &[u8; 16], f: f32| {
        let v = _mm512_cvtepu8_epi32(_mm_loadu_si128(v.as_ptr() as *const _));
        _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(pair, v)),
            _mm512_set1_ps(f),
        )
    };
    _mm512_store_ps(u.sc.as_mut_ptr(), lanes(&sc, d));
    _mm512_store_ps(u.mn.as_mut_ptr(), lanes(&mn, dmin));
}
