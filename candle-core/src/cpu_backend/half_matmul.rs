//! Half-precision matmuls on the CPU, in f32: gemm has no bf16 kernel, and its f16 kernel
//! accumulates in f16, which loses digits on long reductions (4096 ones sum to 2048). The
//! operands are widened to f32 and multiplied by the f32 gemm; the rhs (the weights, in a
//! linear layer) a block of columns at a time, so the f32 copy stays small whatever its size.
use super::{Map2, MatMul};
use crate::{DType, Layout, Result, WithDType};
use half::{bf16, f16, slice::HalfFloatSliceExt};
use std::mem::MaybeUninit;

/// Whether an f16 matmul on the CPU is computed in f32, as a bf16 one always is, rather than by
/// gemm's f16 kernel. The one switch for f16 matmuls on the CPU (the matmul op and the
/// convolutions' products): f32 sums are worth the widening's cost, on every architecture.
pub(super) const F16_MATMUL_IN_F32: bool = true;

/// At most this many f32 elements of the rhs are widened at once (64 MB).
const RHS_BLOCK_ELEMENTS: usize = 16 << 20;

/// Elements widened by one unit of work on the pool.
const WIDEN_CHUNK: usize = 64 * 1024;

pub(super) trait Half: Copy + Default + Send + Sync + 'static {
    fn widen(src: &[Self], dst: &mut [f32]);
    fn narrow(src: &[f32], dst: &mut [Self]);
}

impl Half for f16 {
    fn widen(src: &[Self], dst: &mut [f32]) {
        src.convert_to_f32_slice(dst)
    }
    fn narrow(src: &[f32], dst: &mut [Self]) {
        dst.convert_from_f32_slice(src)
    }
}

impl Half for bf16 {
    fn widen(src: &[Self], dst: &mut [f32]) {
        src.convert_to_f32_slice(dst)
    }
    fn narrow(src: &[f32], dst: &mut [Self]) {
        dst.convert_from_f32_slice(src)
    }
}

/// `MatMul(bmnk).f`, with f16 (under `F16_MATMUL_IN_F32`) and bf16 computed in f32: for the
/// callers generic over the element type (the convolutions).
pub(super) fn matmul<T: WithDType>(
    bmnk: (usize, usize, usize, usize),
    lhs: &[T],
    lhs_l: &Layout,
    rhs: &[T],
    rhs_l: &Layout,
) -> Result<Vec<T>> {
    match T::DTYPE {
        DType::F16 if F16_MATMUL_IN_F32 => {
            let out = in_f32::<f16>(bmnk, cast(lhs), lhs_l, cast(rhs), rhs_l)?;
            Ok(cast_vec(out))
        }
        DType::BF16 => {
            let out = in_f32::<bf16>(bmnk, cast(lhs), lhs_l, cast(rhs), rhs_l)?;
            Ok(cast_vec(out))
        }
        _ => MatMul(bmnk).f(lhs, lhs_l, rhs, rhs_l),
    }
}

fn cast<T: WithDType, H: Half>(v: &[T]) -> &[H] {
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<H>());
    // SAFETY: called only where T::DTYPE says T is H
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const H, v.len()) }
}

fn cast_vec<H: Half, T: WithDType>(v: Vec<H>) -> Vec<T> {
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<H>());
    let mut v = std::mem::ManuallyDrop::new(v);
    // SAFETY: called only where T::DTYPE says T is H, so the allocation's layout is the same
    unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut T, v.len(), v.capacity()) }
}

/// A lhs that several matmuls share (a convolution's kernel, multiplied into each tile), widened
/// once where `matmul` would widen it at every call.
pub(super) enum SharedLhs<'a, T> {
    Same(&'a [T]),
    Wide(Vec<f32>),
}

impl<'a, T: WithDType> SharedLhs<'a, T> {
    pub(super) fn new(lhs: &'a [T]) -> Self {
        match T::DTYPE {
            DType::F16 if F16_MATMUL_IN_F32 => Self::Wide(widen_par::<f16>(cast(lhs))),
            DType::BF16 => Self::Wide(widen_par::<bf16>(cast(lhs))),
            _ => Self::Same(lhs),
        }
    }

    /// `matmul` with this lhs.
    pub(super) fn matmul(
        &self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs: &[T],
        rhs_l: &Layout,
    ) -> Result<Vec<T>> {
        let lhs = match self {
            Self::Same(lhs) => return MatMul(bmnk).f(lhs, lhs_l, rhs, rhs_l),
            Self::Wide(lhs) => lhs,
        };
        let block = RHS_BLOCK_ELEMENTS;
        if T::DTYPE == DType::BF16 {
            wide_by_blocks::<bf16>(bmnk, lhs, lhs_l, cast(rhs), rhs_l, block).map(cast_vec)
        } else {
            wide_by_blocks::<f16>(bmnk, lhs, lhs_l, cast(rhs), rhs_l, block).map(cast_vec)
        }
    }
}

/// The matmul of half-precision operands in f32. The lhs (the activations) is widened whole;
/// the rhs a block of at most `RHS_BLOCK_ELEMENTS` at a time, a block of its columns (the
/// output's), each multiplied into its columns of the output.
pub(super) fn in_f32<H: Half>(
    bmnk: (usize, usize, usize, usize),
    lhs: &[H],
    lhs_l: &Layout,
    rhs: &[H],
    rhs_l: &Layout,
) -> Result<Vec<H>> {
    in_f32_blocks(bmnk, lhs, lhs_l, rhs, rhs_l, RHS_BLOCK_ELEMENTS)
}

fn in_f32_blocks<H: Half>(
    bmnk: (usize, usize, usize, usize),
    lhs: &[H],
    lhs_l: &Layout,
    rhs: &[H],
    rhs_l: &Layout,
    block_elements: usize,
) -> Result<Vec<H>> {
    let (b, m, n, _) = bmnk;
    if b * m * n == 0 {
        return Ok(Vec::new());
    }
    let (lhs32, lhs32_l) = widen_touched(lhs, lhs_l);
    wide_by_blocks(bmnk, &lhs32, &lhs32_l, rhs, rhs_l, block_elements)
}

/// The matmul of a lhs already in f32 with a half-precision rhs, widened a block at a time.
fn wide_by_blocks<H: Half>(
    bmnk: (usize, usize, usize, usize),
    lhs32: &[f32],
    lhs32_l: &Layout,
    rhs: &[H],
    rhs_l: &Layout,
    block_elements: usize,
) -> Result<Vec<H>> {
    let (b, m, n, k) = bmnk;
    let mut out = vec![H::default(); b * m * n];
    if out.is_empty() {
        return Ok(out);
    }

    let dims = rhs_l.dims();
    let strides = rhs_l.stride();
    let rank = dims.len();
    let (batch_dims, batch_strides) = (&dims[..rank - 2], &strides[..rank - 2]);
    // a rhs broadcast over the batch (a linear layer's weight) is widened once for all batches
    let broadcast = batch_strides.iter().all(|&s| s == 0);
    let copies: usize = if broadcast {
        1
    } else {
        batch_dims.iter().product()
    };
    let block = (block_elements / (k * copies).max(1)).clamp(1, n);

    let mut buf: Vec<f32> = Vec::new();
    for n0 in (0..n).step_by(block) {
        let w = block.min(n - n0);
        let blk_l = gather(rhs, rhs_l, copies, broadcast, n0, w, &mut buf);
        let res = MatMul((b, m, w, k)).f(lhs32, lhs32_l, &buf, &blk_l)?;
        for (row, res) in res.chunks_exact(w).enumerate() {
            H::narrow(res, &mut out[row * n + n0..row * n + n0 + w]);
        }
    }
    Ok(out)
}

/// Columns `n0..n0 + w` of the rhs, for each of `copies` batches, widened into `buf`; returns
/// their layout there. A column of the weight read through `.t()` is contiguous in the source,
/// so the block keeps that orientation.
fn gather<H: Half>(
    rhs: &[H],
    rhs_l: &Layout,
    copies: usize,
    broadcast: bool,
    n0: usize,
    w: usize,
    buf: &mut Vec<f32>,
) -> Layout {
    let dims = rhs_l.dims();
    let strides = rhs_l.stride();
    let rank = dims.len();
    let k = dims[rank - 2];
    let (rs, cs) = (strides[rank - 2], strides[rank - 1]);
    let col_runs = rs == 1 && cs != 1;
    let row_runs = !col_runs && cs == 1;
    let batch_dims = &dims[..rank - 2];
    let batch_strides = &strides[..rank - 2];
    let start = rhs_l.start_offset();
    let batch_offset = |copy: usize| -> usize {
        if broadcast {
            return start;
        }
        let mut rest = copy;
        let mut offset = start;
        for (&d, &s) in batch_dims.iter().zip(batch_strides).rev() {
            offset += (rest % d) * s;
            rest /= d;
        }
        offset
    };

    let per_copy = k * w;
    let len = copies * per_copy;
    buf.clear();
    buf.reserve(len);
    let buf_ptr = buf.spare_capacity_mut().as_mut_ptr() as usize;
    // one unit is a run of the source (a column, or a row of the block) or, with neither
    // contiguous, a row of the block element by element
    let (runs_per_copy, run_len) = if col_runs { (w, k) } else { (k, w) };
    let units = copies * runs_per_copy;
    let run = |range: std::ops::Range<usize>| {
        let buf_ptr = buf_ptr as *mut MaybeUninit<f32>;
        for unit in range {
            let (copy, r) = (unit / runs_per_copy, unit % runs_per_copy);
            let base = batch_offset(copy);
            // SAFETY: each unit has its own run_len elements of buf's spare capacity
            let dst = unsafe {
                std::slice::from_raw_parts_mut(buf_ptr.add(copy * per_copy + r * run_len), run_len)
            };
            if col_runs {
                let src = base + (n0 + r) * cs;
                widen_into(&rhs[src..src + k], dst);
            } else if row_runs {
                let src = base + r * rs + n0;
                widen_into(&rhs[src..src + w], dst);
            } else {
                for (j, d) in dst.iter_mut().enumerate() {
                    let mut one = [0f32];
                    H::widen(&rhs[base + r * rs + (n0 + j) * cs..][..1], &mut one);
                    d.write(one[0]);
                }
            }
        }
    };
    if len > WIDEN_CHUNK && units > 1 {
        let per_unit = run_len.max(1);
        let grain = (WIDEN_CHUNK / per_unit).max(1);
        crate::utils::barrier_pool().execute_chunked(units.div_ceil(grain), |range| {
            run(range.start * grain..(range.end * grain).min(units))
        });
    } else {
        run(0..units);
    }
    // SAFETY: the units together wrote all len elements
    unsafe { buf.set_len(len) };

    let mut shape: Vec<usize> = batch_dims.to_vec();
    shape.extend([k, w]);
    let mut blk_strides: Vec<usize> = if broadcast {
        vec![0; batch_dims.len()]
    } else {
        let mut s = vec![0; batch_dims.len()];
        let mut acc = per_copy;
        for (i, &d) in batch_dims.iter().enumerate().rev() {
            s[i] = acc;
            acc *= d;
        }
        s
    };
    if col_runs {
        blk_strides.extend([1, k]);
    } else {
        blk_strides.extend([w, 1]);
    }
    Layout::new(shape.into(), blk_strides, 0)
}

/// Widens the elements of `src` that `layout` can reach, returning them with a layout that has
/// the same shape and strides and an offset relative to the returned vector.
fn widen_touched<H: Half>(src: &[H], layout: &Layout) -> (Vec<f32>, Layout) {
    let start = layout.start_offset();
    let end = if layout.shape().elem_count() == 0 {
        start
    } else {
        let last: usize = layout
            .dims()
            .iter()
            .zip(layout.stride())
            .map(|(&d, &s)| (d - 1) * s)
            .sum();
        start + last + 1
    };
    let new_l = Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0);
    (widen_par(&src[start..end]), new_l)
}

/// `src` widened into memory not written yet, through a buffer that is: `Half::widen` takes
/// initialized floats.
fn widen_into<H: Half>(src: &[H], dst: &mut [MaybeUninit<f32>]) {
    assert_eq!(src.len(), dst.len());
    let mut buf = [0f32; 512];
    for (src, dst) in src.chunks(buf.len()).zip(dst.chunks_mut(buf.len())) {
        let wide = &mut buf[..src.len()];
        H::widen(src, wide);
        for (d, &w) in dst.iter_mut().zip(wide.iter()) {
            d.write(w);
        }
    }
}

/// `src` widened in chunks across the pool.
fn widen_par<H: Half>(src: &[H]) -> Vec<f32> {
    let len = src.len();
    let mut out: Vec<f32> = Vec::with_capacity(len);
    let out_ptr = out.spare_capacity_mut().as_mut_ptr() as usize;
    let run = |range: std::ops::Range<usize>| {
        for unit in range {
            let (lo, hi) = (unit * WIDEN_CHUNK, len.min((unit + 1) * WIDEN_CHUNK));
            // SAFETY: the units are disjoint ranges of `out`'s spare capacity
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut MaybeUninit<f32>).add(lo), hi - lo)
            };
            widen_into(&src[lo..hi], dst);
        }
    };
    let units = len.div_ceil(WIDEN_CHUNK);
    if units > 1 {
        crate::utils::barrier_pool().execute_chunked(units, run);
    } else {
        run(0..units);
    }
    // SAFETY: every element was written by exactly one unit
    unsafe { out.set_len(len) };
    out
}

#[cfg(test)]
#[path = "half_matmul_tests.rs"]
mod tests;
