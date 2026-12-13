//! Pooling and upsampling (`pool.comp`): `avg_pool2d`, `max_pool2d`, `upsample_nearest1d`, `upsample_nearest2d` and
//! `upsample_bilinear2d` over (b, c, h, w) read by its strides, in f32, f16 and bf16. The rows and columns an
//! upsampling reads, and the bilinear weights, are computed on the host in f64 as the CPU computes them, and passed as a
//! table. Each method returns `None` where its kernel does not cover the case (another dtype, a size past 32 bits), so
//! that the op runs on the CPU instead, counted as a fallback.

use super::{kind, Push, VulkanStorage, WG_SIZE};
use crate::backend::BackendDevice;
use crate::{DType, Layout, Result};

/// The furthest element a layout reaches, past its start.
fn extent(l: &Layout) -> usize {
    l.start_offset()
        + l.dims()
            .iter()
            .zip(l.stride())
            .map(|(d, s)| d.saturating_sub(1) * s)
            .sum::<usize>()
}

/// The float kinds the kernels compute in.
fn float_kind(dtype: DType) -> Option<&'static str> {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16).then(|| kind(dtype).expect("a kind"))
}

/// The (b, c, h, w) dims and strides of a rank-4 layout, or of a rank-3 one as (b, c, 1, l).
fn dims4(l: &Layout) -> Option<([usize; 4], [usize; 4])> {
    let (d, s) = (l.dims(), l.stride());
    match (d, s) {
        ([b, c, h, w], [sb, sc, sh, sw]) => Some(([*b, *c, *h, *w], [*sb, *sc, *sh, *sw])),
        ([b, c, w], [sb, sc, sw]) => Some(([*b, *c, 1, *w], [*sb, *sc, 0, *sw])),
        _ => None,
    }
}

/// An upsampling's source rows and weights for `out` positions: (i0, i1, the weight of i1).
type Taps = Vec<(usize, usize, f64)>;

/// The CPU's nearest source index of each output position.
fn nearest(src: usize, out: usize) -> Taps {
    let scale = src as f64 / out as f64;
    (0..out)
        .map(|i| {
            let s = usize::min(src - 1, (i as f64 * scale) as usize);
            (s, s, 0.)
        })
        .collect()
}

/// The CPU's bilinear rows and weights (PyTorch's area_pixel_compute_scale).
fn bilinear(src: usize, out: usize, align_corners: bool, factor: Option<f64>) -> Taps {
    let scale = if align_corners {
        if out > 1 {
            (src - 1) as f64 / (out - 1) as f64
        } else {
            0.0
        }
    } else if let Some(factor) = factor {
        1.0 / factor
    } else {
        src as f64 / out as f64
    };
    (0..out)
        .map(|i| {
            let s = if align_corners {
                scale * i as f64
            } else {
                scale * (i as f64 + 0.5) - 0.5
            };
            let s = s.max(0.0);
            let i0 = s.floor() as usize;
            let i1 = (i0 + 1).min(src - 1);
            (i0, i1, (s - i0 as f64).clamp(0.0, 1.0))
        })
        .collect()
}

impl VulkanStorage {
    /// `avg_pool2d` (`max` false) or `max_pool2d` over windows `k` at strides `s`, no padding.
    pub(super) fn pool2d_native(
        &self,
        l: &Layout,
        k: (usize, usize),
        s: (usize, usize),
        max: bool,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        let Some(([b, c, h, w], st)) = dims4(l).filter(|_| l.dims().len() == 4) else {
            return Ok(None);
        };
        let (Some(h_out), Some(w_out)) = (
            h.checked_sub(k.0).and_then(|d| d.checked_div(s.0)),
            w.checked_sub(k.1).and_then(|d| d.checked_div(s.1)),
        ) else {
            // the CPU reports it
            return Ok(None);
        };
        let (h_out, w_out) = (h_out + 1, w_out + 1);
        let name = if max { "max_pool2d" } else { "avg_pool2d" };
        self.pool_dispatch(
            &format!("{name}_{a}"),
            l,
            [b, c, h_out, w_out],
            st,
            [k.0, k.1, s.0, s.1],
            None,
        )
    }

    /// `upsample_nearest1d`, `upsample_nearest2d` (`bilinear` None) or `upsample_bilinear2d` (`bilinear`: its
    /// align_corners and scale factors) of (b, c, l) or (b, c, h, w) to `h_out` by `w_out` (1 by `l_out` for 1-d).
    pub(super) fn upsample_native(
        &self,
        l: &Layout,
        h_out: usize,
        w_out: usize,
        bilinear_of: Option<(bool, Option<f64>, Option<f64>)>,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        let Some(([b, c, h, w], st)) = dims4(l) else {
            return Ok(None);
        };
        if h == 0 || w == 0 {
            return Ok(None);
        }
        let (rows, cols, name) = match bilinear_of {
            None => (nearest(h, h_out), nearest(w, w_out), "upsample_nearest"),
            Some((align_corners, sh, sw)) => {
                if h == h_out && w == w_out {
                    // the CPU's identity: the input as it is
                    let mut out = self
                        .device
                        .alloc_storage(l.shape().elem_count(), self.dtype)?;
                    return Ok(self.copy_strided_native(&mut out, 0, l)?.then_some(out));
                }
                (
                    bilinear(h, h_out, align_corners, sh),
                    bilinear(w, w_out, align_corners, sw),
                    "upsample_bilinear",
                )
            }
        };
        let mut table = Vec::with_capacity(3 * (h_out + w_out));
        for (i0, i1, weight) in rows.iter().chain(&cols) {
            table.extend([*i0 as u32, *i1 as u32, (*weight as f32).to_bits()]);
        }
        let table = self.device.storage_from_slice(&table)?;
        self.pool_dispatch(
            &format!("{name}_{a}"),
            l,
            [b, c, h_out, w_out],
            st,
            [0; 4],
            Some(&table),
        )
    }

    /// pool.comp's kernel `name` into a contiguous `out` (b, c, h_out, w_out), reading this storage by `st`.
    fn pool_dispatch(
        &self,
        name: &str,
        l: &Layout,
        out: [usize; 4],
        st: [usize; 4],
        window: [usize; 4],
        table: Option<&Self>,
    ) -> Result<Option<Self>> {
        let Some(kernel) = self.inner().kernel(name) else {
            return Ok(None);
        };
        let n: usize = out.iter().product();
        let fits = [n, extent(l)]
            .iter()
            .chain(&out)
            .chain(&st)
            .chain(&window)
            .all(|v| u32::try_from(*v).is_ok());
        let Some(grid) = self.device.grid(n.div_ceil(WG_SIZE)).filter(|_| fits) else {
            return Ok(None);
        };
        let dst = self.device.alloc_storage(n, self.dtype)?;
        if n == 0 {
            return Ok(Some(dst));
        }
        let push = Push::default()
            .u(n as u32)
            .u(out[1] as u32)
            .u(out[2] as u32)
            .u(out[3] as u32)
            .u(window[0] as u32)
            .u(window[1] as u32)
            .u(window[2] as u32)
            .u(window[3] as u32)
            .u(l.start_offset() as u32)
            .u(st[0] as u32)
            .u(st[1] as u32)
            .u(st[2] as u32)
            .u(st[3] as u32);
        let mut buffers = vec![&self.buffer];
        if let Some(table) = table {
            buffers.push(&table.buffer);
        }
        buffers.push(&dst.buffer);
        self.inner().dispatch(kernel, 0, &buffers, &push.0, grid)?;
        Ok(Some(dst))
    }
}
