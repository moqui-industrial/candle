//! Convolutions (`conv.comp`), as candle's CUDA backend makes them: the input's windows laid out as columns
//! (im2col) and multiplied by the kernel on the product kernels of `matmul.rs`, or, for a transposed convolution, the
//! input multiplied by the kernel and the products overlapped into the output (col2im). The kernel is the product's
//! left operand, broadcast over the batch, so the product comes out as the output's own layout, `(b, c_out, ...)`, with
//! no transposing copy. f32, f16 and bf16: the products accumulate in f32 and are rounded once to the dtype, and a
//! transposed convolution's overlap adds those rounded products in f32 (as candle's CPU and CUDA backends round them
//! too), so at f16 and bf16 an output there is rounded twice; its direct kernel sums in f32 and rounds once.
//!
//! A long input goes in blocks of output positions, so that the columns of one block stay under [`COL_BYTES`]; each
//! block's product is copied into its place in the output.
//!
//! A transposed convolution with padding, an output padding or a dilation, or a kernel that is not contiguous, runs on a
//! direct kernel instead: each output element summed over the input positions and taps that reach it.
//!
//! Each method returns `None` where its kernels do not cover the case (another dtype, a size past 32 bits), so that the
//! op runs on the CPU instead, counted as a fallback.

use super::{elem_bits, kind, MaybeOwned, Push, VulkanStorage, WG_SIZE};
use crate::backend::{BackendDevice, BackendStorage};
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D};
use crate::{DType, Layout, Result, Shape};

/// The most bytes the columns of one block take.
const COL_BYTES: usize = 64 << 20;

/// The furthest element a layout reaches, past its start.
fn extent(l: &Layout) -> usize {
    l.start_offset()
        + l.dims()
            .iter()
            .zip(l.stride())
            .map(|(d, s)| d.saturating_sub(1) * s)
            .sum::<usize>()
}

fn fits(values: &[usize]) -> bool {
    values.iter().all(|v| u32::try_from(*v).is_ok())
}

fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

/// Output positions a block holds: as many as keep `per` elements each of columns under [`COL_BYTES`], at least one.
fn block_len(total: usize, per: usize, dtype: DType) -> usize {
    (COL_BYTES / (per * dtype.size_in_bytes()).max(1)).clamp(1, total.max(1))
}

impl VulkanStorage {
    /// The kernel contiguous, with its start offset: itself or a copy.
    fn contiguous_kernel(&self, l: &Layout) -> Result<Option<(MaybeOwned<'_>, usize)>> {
        Ok(self.contiguous(l)?.map(|(s, off)| (s, off as usize)))
    }

    /// `out[(b, c_out), at .. at + n]` from a block's product `part (b * c_out, n)`, `l_out` positions to a row.
    fn place_block(
        &self,
        out: &mut Self,
        rows: usize,
        n: usize,
        l_out: usize,
        at: usize,
    ) -> Result<()> {
        self.copy2d(out, rows, n, n, l_out, 0, at)
    }

    /// candle's `conv1d` (one group): x (b, c_in, l_in) by the kernel (c_out, c_in, k).
    pub(super) fn conv1d_native(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &ParamsConv1D,
    ) -> Result<Option<Self>> {
        if !is_float(self.dtype) || kernel.dtype != self.dtype {
            return Ok(None);
        }
        let Some(im2col) = elem_bits(self.dtype)
            .and_then(|bits| self.inner().kernel(&format!("im2col1d_b{bits}")))
        else {
            return Ok(None);
        };
        let (b, c_in, l_in) = l.shape().dims3()?;
        let (c_out, k) = (p.c_out, p.k_size);
        let l_out = p.l_out();
        let kk = c_in * k;
        let st = l.stride();
        if !fits(&[extent(l), b * c_out * l_out, l_in + 2 * p.padding]) {
            return Ok(None);
        }
        let Some((w, w_off)) = kernel.contiguous_kernel(kernel_l)? else {
            return Ok(None);
        };
        let n_blk = block_len(l_out, b * kk, self.dtype);
        if b * c_out * l_out == 0 || kk == 0 {
            return Ok(Some(
                self.device
                    .zeros_impl(&Shape::from(b * c_out * l_out), self.dtype)?,
            ));
        }
        if !fits(&[b * n_blk * kk]) {
            return Ok(None);
        }
        let mut out = None;
        let mut l0 = 0;
        while l0 < l_out {
            let n = n_blk.min(l_out - l0);
            let count = b * n * kk;
            let Some(grid) = self.device.grid(count.div_ceil(WG_SIZE)) else {
                return Ok(None);
            };
            let col = self.device.alloc_storage(count, self.dtype)?;
            let push = Push::default()
                .u(count as u32)
                .u(n as u32)
                .u(c_in as u32)
                .u(k as u32)
                .u(l_in as u32)
                .u(p.stride as u32)
                .u(p.padding as u32)
                .u(p.dilation as u32)
                .u(l0 as u32)
                .u(l.start_offset() as u32)
                .u(st[0] as u32)
                .u(st[1] as u32)
                .u(st[2] as u32)
                .u(0);
            self.inner()
                .dispatch(im2col, 0, &[&self.buffer, &col.buffer], &push.0, grid)?;
            // (b, c_out, n): the kernel (c_out, c_in * k) broadcast over the batch, by the columns read as (k, n)
            let w_l = Layout::new((b, c_out, kk).into(), vec![0, kk, 1], w_off);
            let col_l = Layout::new((b, kk, n).into(), vec![n * kk, 1, kk], 0);
            let part = w.matmul(&col, (b, c_out, n, kk), &w_l, &col_l)?;
            if n == l_out {
                return Ok(Some(part));
            }
            let out = match &mut out {
                Some(out) => out,
                None => out.insert(self.device.alloc_storage(b * c_out * l_out, self.dtype)?),
            };
            part.place_block(out, b * c_out, n, l_out, l0)?;
            l0 += n;
        }
        Ok(out)
    }

    /// candle's `conv2d` (one group): x (b, c_in, h, w) by the kernel (c_out, c_in, k_h, k_w).
    pub(super) fn conv2d_native(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &ParamsConv2D,
    ) -> Result<Option<Self>> {
        if !is_float(self.dtype) || kernel.dtype != self.dtype {
            return Ok(None);
        }
        let Some(im2col) = elem_bits(self.dtype)
            .and_then(|bits| self.inner().kernel(&format!("im2col2d_b{bits}")))
        else {
            return Ok(None);
        };
        let (b, c_in, h_in, w_in) = l.shape().dims4()?;
        let (c_out, k_h, k_w) = (p.c_out, p.k_h, p.k_w);
        let (h_out, w_out) = (p.out_h(), p.out_w());
        let m = h_out * w_out;
        let kk = c_in * k_h * k_w;
        let st = l.stride();
        if !fits(&[
            extent(l),
            b * c_out * m,
            h_in + 2 * p.padding,
            w_in + 2 * p.padding,
        ]) {
            return Ok(None);
        }
        let Some((w, w_off)) = kernel.contiguous_kernel(kernel_l)? else {
            return Ok(None);
        };
        if b * c_out * m == 0 || kk == 0 {
            return Ok(Some(
                self.device
                    .zeros_impl(&Shape::from(b * c_out * m), self.dtype)?,
            ));
        }
        let n_blk = block_len(m, b * kk, self.dtype);
        if !fits(&[b * n_blk * kk]) {
            return Ok(None);
        }
        let mut out = None;
        let mut m0 = 0;
        while m0 < m {
            let n = n_blk.min(m - m0);
            let count = b * n * kk;
            let Some(grid) = self.device.grid(count.div_ceil(WG_SIZE)) else {
                return Ok(None);
            };
            let col = self.device.alloc_storage(count, self.dtype)?;
            let push = Push::default()
                .u(count as u32)
                .u(n as u32)
                .u(m0 as u32)
                .u(w_out as u32)
                .u(c_in as u32)
                .u(k_h as u32)
                .u(k_w as u32)
                .u(h_in as u32)
                .u(w_in as u32)
                .u(p.stride as u32)
                .u(p.padding as u32)
                .u(p.dilation as u32)
                .u(l.start_offset() as u32)
                .u(st[0] as u32)
                .u(st[1] as u32)
                .u(st[2] as u32)
                .u(st[3] as u32)
                .u(0);
            self.inner()
                .dispatch(im2col, 0, &[&self.buffer, &col.buffer], &push.0, grid)?;
            let w_l = Layout::new((b, c_out, kk).into(), vec![0, kk, 1], w_off);
            let col_l = Layout::new((b, kk, n).into(), vec![n * kk, 1, kk], 0);
            let part = w.matmul(&col, (b, c_out, n, kk), &w_l, &col_l)?;
            if n == m {
                return Ok(Some(part));
            }
            let out = match &mut out {
                Some(out) => out,
                None => out.insert(self.device.alloc_storage(b * c_out * m, self.dtype)?),
            };
            part.place_block(out, b * c_out, n, m, m0)?;
            m0 += n;
        }
        Ok(out)
    }

    /// candle's `conv_transpose1d` (one group): x (b, c_in, l_in) by the kernel (c_in, c_out, k).
    pub(super) fn conv_transpose1d_native(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &ParamsConvTranspose1D,
    ) -> Result<Option<Self>> {
        // a stride of 0 is the CPU's to report
        if !is_float(self.dtype) || kernel.dtype != self.dtype || p.stride == 0 {
            return Ok(None);
        }
        let (b, c_in, l_in) = l.shape().dims3()?;
        let (c_out, k) = (p.c_out, p.k_size);
        let l_out = p.l_out();
        let total = b * c_out * l_out;
        if !fits(&[extent(l), extent(kernel_l), total, l_out + p.padding]) {
            return Ok(None);
        }
        if total == 0 {
            return Ok(Some(self.device.alloc_storage(0, self.dtype)?));
        }
        let plain = p.padding == 0
            && p.output_padding == 0
            && p.dilation == 1
            && kernel_l.is_contiguous()
            && c_in > 0;
        if plain {
            if let Some(out) = self.conv_transpose1d_col2im(l, kernel, kernel_l, p)? {
                return Ok(Some(out));
            }
        }
        let Some(a) = kind(self.dtype) else {
            return Ok(None);
        };
        let Some(direct) = self.inner().kernel(&format!("conv_transpose1d_{a}")) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid(total.div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let (xs, ws) = (l.stride(), kernel_l.stride());
        let out = self.device.alloc_storage(total, self.dtype)?;
        let push = Push::default()
            .u(total as u32)
            .u(l_out as u32)
            .u(c_out as u32)
            .u(c_in as u32)
            .u(k as u32)
            .u(l_in as u32)
            .u(p.stride as u32)
            .u(p.padding as u32)
            .u(p.dilation as u32)
            .u(l.start_offset() as u32)
            .u(xs[0] as u32)
            .u(xs[1] as u32)
            .u(xs[2] as u32)
            .u(kernel_l.start_offset() as u32)
            .u(ws[0] as u32)
            .u(ws[1] as u32)
            .u(ws[2] as u32);
        self.inner().dispatch(
            direct,
            0,
            &[&self.buffer, &kernel.buffer, &out.buffer],
            &push.0,
            grid,
        )?;
        Ok(Some(out))
    }

    /// A transposed convolution without padding or dilation, its kernel contiguous: the input's positions by the
    /// kernel, (b, l, c_out * k), overlapped into the output by `col2im1d`. In blocks of input positions, each with the
    /// positions before it whose taps reach its outputs, so that each block writes only its own outputs.
    fn conv_transpose1d_col2im(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &ParamsConvTranspose1D,
    ) -> Result<Option<Self>> {
        let Some(a) = kind(self.dtype) else {
            return Ok(None);
        };
        let Some(col2im) = self.inner().kernel(&format!("col2im1d_{a}")) else {
            return Ok(None);
        };
        let (b, c_in, l_in) = l.shape().dims3()?;
        let (c_out, k, stride) = (p.c_out, p.k_size, p.stride);
        let l_out = p.l_out();
        let ck = c_out * k;
        // the input positions before a block whose taps reach its first output
        let halo = k.div_ceil(stride).saturating_sub(1);
        let n_blk = block_len(l_in, b * ck, self.dtype)
            .saturating_sub(halo)
            .max(1);
        if !fits(&[b * (n_blk + halo) * ck]) {
            return Ok(None);
        }
        let xs = l.stride();
        let out = self.device.alloc_storage(b * c_out * l_out, self.dtype)?;
        let mut l0 = 0;
        while l0 < l_in {
            let n = n_blk.min(l_in - l0);
            let base = l0.saturating_sub(halo);
            let rows = l0 + n - base;
            // (b, rows, c_out * k): x's positions [base, l0 + n) as rows, by the kernel broadcast over the batch
            let x_l = Layout::new(
                (b, rows, c_in).into(),
                vec![xs[0], xs[2], xs[1]],
                l.start_offset() + base * xs[2],
            );
            let w_l = Layout::new(
                (b, c_in, ck).into(),
                vec![0, ck, 1],
                kernel_l.start_offset(),
            );
            let col = self.matmul(kernel, (b, rows, ck, c_in), &x_l, &w_l)?;
            // the outputs of this block: from its first position's, to the next block's first (or the end)
            let o0 = l0 * stride;
            let o1 = if l0 + n == l_in {
                l_out
            } else {
                (l0 + n) * stride
            };
            let count = b * c_out * (o1 - o0);
            let Some(grid) = self.device.grid(count.div_ceil(WG_SIZE)) else {
                return Ok(None);
            };
            let push = Push::default()
                .u(count as u32)
                .u((o1 - o0) as u32)
                .u(o0 as u32)
                .u(l_out as u32)
                .u(l_in as u32)
                .u(base as u32)
                .u(rows as u32)
                .u(c_out as u32)
                .u(k as u32)
                .u(stride as u32);
            self.inner()
                .dispatch(col2im, 0, &[&col.buffer, &out.buffer], &push.0, grid)?;
            l0 += n;
        }
        Ok(Some(out))
    }
}
