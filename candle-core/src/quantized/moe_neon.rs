//! An i-quant's weight row against many tokens' Q8_K activations on arm64 ([`super`]), and against one, a decode
//! step's ([`vec_dot`]). The row's levels are laid out once, signed and in their own order; each 16 share a multiplier,
//! so a token's sum over a superblock is 16 signed dot products (SDOT, or plain NEON on a CPU without it), each times
//! its multiplier, in whole numbers: exactly the portable loop's.

use super::{BlockQ8K, GgmlDType, QK_K};
use crate::quantized::iq_grid_quants::{self, GridRows};
use crate::quantized::iq_quants::{BlockIQ4xs, KVALUES_IQ4NL};
use crate::quantized::neon::{has_dotprod, sdot_acc};
use core::arch::aarch64::*;

/// A row's superblock unpacked: its levels, the multiplier of each 16, and its scale.
#[derive(Clone, Copy)]
pub(super) struct Unpacked {
    q: [i8; QK_K],
    sc: [i32; 16],
    d: f32,
}

impl Unpacked {
    pub(super) const ZERO: Self = Self {
        q: [0; QK_K],
        sc: [0; 16],
        d: 0.0,
    };
}

/// An activation's superblock: its values and its scale.
#[derive(Clone, Copy)]
pub(super) struct Act {
    qs: [i8; QK_K],
    d: f32,
}

impl Act {
    pub(super) const ZERO: Self = Self {
        qs: [0; QK_K],
        d: 0.0,
    };
}

/// Every type here reads the activations alike.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Layout;

pub(super) fn layout(_dtype: GgmlDType) -> Layout {
    Layout
}

/// Whether `dtype` has this kernel: the K-quants have repacked kernels of their own on arm64.
pub(crate) fn supported(dtype: GgmlDType) -> bool {
    dtype == GgmlDType::IQ4XS || iq_grid_quants::is_grid(dtype)
}

pub(super) fn prepare_one(_lay: Layout, x: &BlockQ8K, a: &mut Act) {
    a.qs = x.qs;
    a.d = x.d;
}

/// Superblock `b` of the row at `row`.
///
/// # Safety
/// `supported(dtype)`, and `row` points to more than `b` readable blocks of `dtype`.
#[inline]
pub(super) unsafe fn unpack(dtype: GgmlDType, row: *const u8, b: usize, u: &mut Unpacked) {
    if dtype == GgmlDType::IQ4XS {
        let blk = &*(row as *const BlockIQ4xs).add(b);
        let levels = vld1q_s8(KVALUES_IQ4NL.as_ptr());
        // Each 32 values' codes are 16 bytes, the first 16 values in the low nibbles.
        for ib in 0..QK_K / 32 {
            let q = vld1q_u8(blk.qs.as_ptr().add(16 * ib));
            let out = u.q.as_mut_ptr().add(32 * ib);
            vst1q_s8(out, vqtbl1q_s8(levels, vandq_u8(q, vdupq_n_u8(0x0F))));
            vst1q_s8(out.add(16), vqtbl1q_s8(levels, vshrq_n_u8::<4>(q)));
        }
        u.sc = std::array::from_fn(|g| blk.scale(g / 2) - 32);
        u.d = blk.d.to_f32();
        return;
    }
    let mut rows = GridRows::ZERO;
    u.d = iq_grid_quants::read(dtype, row, b, &mut rows);
    u.sc = std::array::from_fn(|g| rows.scales[g] as i32);
    let bits = vcombine_u8(
        vcreate_u8(0x8040_2010_0804_0201),
        vcreate_u8(0x8040_2010_0804_0201),
    );
    for g in 0..16 {
        let v = vld1q_s8(rows.values.as_ptr().add(16 * g));
        let signs = vcombine_u8(
            vdup_n_u8(rows.signs[2 * g]),
            vdup_n_u8(rows.signs[2 * g + 1]),
        );
        // All ones where the value's bit is set: v ^ -1 + 1 is -v.
        let m = vreinterpretq_s8_u8(vtstq_u8(signs, bits));
        vst1q_s8(u.q.as_mut_ptr().add(16 * g), vsubq_s8(veorq_s8(v, m), m));
    }
}

/// The row against `N` tokens at once.
///
/// # Safety
/// Each of `acts` is as long as `row`.
pub(super) unsafe fn dots<const N: usize>(
    _lay: Layout,
    row: &[Unpacked],
    acts: [&[Act]; N],
) -> [f32; N] {
    let mut out = [0f32; N];
    for (b, u) in row.iter().enumerate() {
        for (o, a) in out.iter_mut().zip(acts) {
            *o += u.d * a[b].d * block_sum(u, &a[b].qs) as f32;
        }
    }
    out
}

/// A row of `dtype` at `row` dotted with one token's activations, a block each.
///
/// # Safety
/// `supported(dtype)`, and `row` points to `xs.len()` readable blocks of `dtype`.
pub(crate) unsafe fn vec_dot(dtype: GgmlDType, row: *const u8, xs: &[BlockQ8K]) -> f32 {
    let mut u = Unpacked::ZERO;
    let mut sum = 0f32;
    for (b, x) in xs.iter().enumerate() {
        unpack(dtype, row, b, &mut u);
        sum += u.d * x.d * block_sum(&u, &x.qs) as f32;
    }
    sum
}

#[inline(always)]
unsafe fn block_sum(u: &Unpacked, x: &[i8; QK_K]) -> i32 {
    if has_dotprod() {
        block_sum_dotprod(u, x)
    } else {
        block_sum_of::<false>(u, x)
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn block_sum_dotprod(u: &Unpacked, x: &[i8; QK_K]) -> i32 {
    block_sum_of::<true>(u, x)
}

#[inline(always)]
unsafe fn block_sum_of<const HW: bool>(u: &Unpacked, x: &[i8; QK_K]) -> i32 {
    let mut sum = vdupq_n_s32(0);
    for g in 0..16 {
        let (w, x) = (
            vld1q_s8(u.q.as_ptr().add(16 * g)),
            vld1q_s8(x.as_ptr().add(16 * g)),
        );
        let p = sdot_acc::<HW>(vdupq_n_s32(0), w, x);
        sum = vmlaq_n_s32(sum, p, u.sc[g]);
    }
    vaddvq_s32(sum)
}
