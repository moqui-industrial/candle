//! The kernels of candle-nn's fused ops (`fused`, `hyper_connection`, `gated_delta_net`: Qwen4's decoder steps), for
//! their `vulkan_fwd`s; the shaders are in candle-vulkan-kernels' `src/shaders/fused`, ported from the fork's Metal
//! `fused.metal`. The callers check the shapes; each method here checks that every operand it reads or writes holds the
//! elements its kernel touches, f32 (contiguous unless a row stride is supplied, a cache of f32, f16 or e4m3),
//! on this device, and returns `None` where its
//! kernel does not cover the case (a dtype, a layout, a size past 32 bits, a device without the subgroup operations the
//! reductions use), so that the op runs on the CPU instead, counted as a fallback.

use super::{nn::row_block, Plan, Push, VulkanStorage, WG_SIZE};
use crate::{DType, Layout, Result};
use std::sync::Arc;

/// Where an operand's elements start, as the kernels take it: `None` unless it is contiguous `dtype` holding `len`
/// elements from there, all within 32 bits.
fn at(s: &VulkanStorage, l: &Layout, dtype: DType, len: usize) -> Option<u32> {
    let off = l.start_offset();
    let fits = l.is_contiguous()
        && s.dtype == dtype
        && l.shape().elem_count() >= len
        && off + len <= s.count
        && u32::try_from(off + len).is_ok();
    fits.then_some(off as u32)
}

fn f32_at(s: &VulkanStorage, l: &Layout, len: usize) -> Option<u32> {
    at(s, l, DType::F32, len)
}

/// A row slice of a packed projection, e.g. QKV or the output gate in QKVZ.
fn row_slice(s: &VulkanStorage, l: &Layout, rows: usize, cols: usize) -> Option<(u32, u32)> {
    if l.is_contiguous() {
        return Some((
            f32_at(s, l, rows.checked_mul(cols)?)?,
            u32::try_from(cols).ok()?,
        ));
    }
    if s.dtype != DType::F32 || l.dims() != [rows, cols] || l.stride()[1] != 1 {
        return None;
    }
    let pitch = l.stride()[0];
    let offset = l.start_offset();
    let end = offset
        .checked_add(rows.checked_sub(1)?.checked_mul(pitch)?)?
        .checked_add(cols)?;
    (end <= s.count && fits(end) && fits(pitch)).then_some((offset as u32, pitch as u32))
}

/// Every operand on one device, or an error.
fn same_device(what: &str, all: &[&VulkanStorage]) -> Result<()> {
    if all.iter().any(|s| !Arc::ptr_eq(s.inner(), all[0].inner())) {
        crate::bail!("{what}: the operands are on different Vulkan devices")
    }
    Ok(())
}

/// Whether the device runs the selects' workgroups of 256 invocations (all but the smallest devices do).
fn select_runs(caps: &super::device::Caps) -> bool {
    caps.max_workgroup_invocations >= 256 && caps.max_workgroup_size_x >= 256
}

/// Whether `n` elements fit the kernels' 32-bit indices.
fn fits(n: usize) -> bool {
    u32::try_from(n).is_ok()
}

/// A single decoded token only launches one workgroup per query head. Split long rows to
/// expose enough parallel work, using fewer splits as more queries are verified together.
/// Each scratch row holds D unnormalized values, a maximum and sum, padded to four floats.
fn decode_splits(t: usize, heads: usize, d: usize, past: usize, selected: usize) -> usize {
    const MAX_FLOATS: usize = (4 << 20) / std::mem::size_of::<f32>();
    let keys = if selected == 0 { past } else { selected };
    if !(1..=16).contains(&t) || heads == 0 || keys < 1024 {
        return 1;
    }
    let rows = t * heads;
    1024usize
        .div_ceil(rows)
        .max(keys.div_ceil(16384))
        .min(keys / 256)
        .min(MAX_FLOATS / rows / (d + 4))
        .clamp(1, 32)
}

/// The shapes of [`VulkanStorage::qk_norm_rope`]: `heads` query heads and `kv_heads` key heads of `head_dim` for `t`
/// tokens at positions `pos0..`, rotary over the first `rot` dims of each.
#[derive(Debug, Clone, Copy)]
pub struct HeadsShape {
    pub t: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub pos0: usize,
}

/// The sizes of [`VulkanStorage::gated_delta_net`]'s layer: `t` tokens, `k_heads` and `v_heads` of `head_dim`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaShape {
    pub t: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub scale: f32,
    pub gate_silu: bool,
}

/// The rows and cache of [`VulkanStorage::attention_gated`]: `t` tokens' `heads` query heads over the `kv_heads` of a
/// cache of `cap` positions of `head_dim`, the first at `pos0`.
#[derive(Debug, Clone, Copy)]
pub struct AttentionShape {
    pub t: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub pos0: usize,
}

impl VulkanStorage {
    /// The workgroup size of a kernel reducing rows of `cols`, and whether the device runs the reductions' subgroup
    /// kernels at all.
    fn reduce_block(&self, cols: usize) -> u32 {
        let caps = &self.inner().caps;
        row_block(
            cols,
            caps.subgroup_size,
            caps.max_workgroup_invocations
                .min(caps.max_workgroup_size_x)
                .min(caps.max_subgroup_workgroup)
                .min(256),
        )
    }

    /// One dispatch of `name` over `groups` workgroups of `block` (spread over y past the device's x limit), or `None`
    /// where the device cannot run it.
    fn run_fused(
        &self,
        name: &str,
        specs: &[u32],
        buffers: &[&super::Buffer],
        push: Push,
        groups: usize,
    ) -> Result<Option<()>> {
        let inner = self.inner();
        let Some(kernel) = inner.kernel(name) else {
            return Ok(None);
        };
        if buffers.len() > inner.caps.max_bindings {
            return Ok(None);
        }
        let Some(grid) = self.device.grid(groups) else {
            return Ok(None);
        };
        if groups > 0 {
            inner.dispatch_with(kernel, specs, buffers, &push.0, [grid[0], grid[1], 1])?;
        }
        Ok(Some(()))
    }

    /// Whether an op whose workgroups reduce over subgroups (one subgroup holding a head's or a column's values) can run
    /// here: the kernels need whole subgroups of the size they are planned for, at most 64 and at least 8.
    fn subgroups_planned(&self) -> Option<u32> {
        let caps = &self.inner().caps;
        let sg = caps.subgroup_size;
        (caps.subgroup_arithmetic && sg.is_power_of_two() && (8..=64).contains(&sg)).then_some(sg)
    }

    /// candle-nn's `hc_norm`: each stream of x (`self`, (rows, hc, d)) RMS-normalized and scaled by its row of `w`
    /// (hc, d).
    pub fn hc_norm(&self, l: &Layout, w: &Self, w_l: &Layout, eps: f32) -> Result<Option<Self>> {
        same_device("hc_norm", &[self, w])?;
        let &[rows, hc, d] = l.dims() else {
            return Ok(None);
        };
        let n = rows * hc * d;
        let (Some(x_off), Some(w_off)) = (f32_at(self, l, n), f32_at(w, w_l, hc * d)) else {
            return Ok(None);
        };
        if self.subgroups_planned().is_none() || hc == 0 || d == 0 {
            return Ok(None);
        }
        let block = self.reduce_block(d);
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u((rows * hc) as u32)
            .u(hc as u32)
            .u(d as u32)
            .u(x_off)
            .u(w_off)
            .f(eps);
        let bufs = [&self.buffer, &w.buffer, &out.buffer];
        Ok(self
            .run_fused("hc_norm_f32", &[block], &bufs, push, rows * hc)?
            .map(|()| out))
    }

    /// candle-nn's `hc_mix`: `mean_s(xn * sigmoid(gate))` of the streams xn (`self`, (rows, hc, d)) and `gate` (as many
    /// elements), (rows, d).
    pub fn hc_mix(&self, l: &Layout, gate: &Self, gate_l: &Layout) -> Result<Option<Self>> {
        same_device("hc_mix", &[self, gate])?;
        let &[rows, hc, d] = l.dims() else {
            return Ok(None);
        };
        let n = rows * hc * d;
        let (Some(x_off), Some(g_off)) = (f32_at(self, l, n), f32_at(gate, gate_l, n)) else {
            return Ok(None);
        };
        if hc == 0 || d == 0 {
            return Ok(None);
        }
        let out = self.device.alloc_storage(rows * d, DType::F32)?;
        let push = Push::default()
            .u((rows * d) as u32)
            .u(hc as u32)
            .u(d as u32)
            .u(x_off)
            .u(g_off);
        let bufs = [&self.buffer, &gate.buffer, &out.buffer];
        let groups = (rows * d).div_ceil(WG_SIZE);
        Ok(self
            .run_fused("hc_mix_f32", &[WG_SIZE as u32], &bufs, push, groups)?
            .map(|()| out))
    }

    /// candle-nn's `hc_combine`: `res + out * 2 * sigmoid(inject * scale)` for res (`self`, (rows, hc, d)), `out`
    /// (rows, d) and `inject` (rows, hc).
    pub fn hc_combine(
        &self,
        l: &Layout,
        out: &Self,
        out_l: &Layout,
        inject: &Self,
        inject_l: &Layout,
        scale: f32,
    ) -> Result<Option<Self>> {
        same_device("hc_combine", &[self, out, inject])?;
        let &[rows, hc, d] = l.dims() else {
            return Ok(None);
        };
        let n = rows * hc * d;
        let (Some(r_off), Some(o_off), Some(i_off)) = (
            f32_at(self, l, n),
            f32_at(out, out_l, rows * d),
            f32_at(inject, inject_l, rows * hc),
        ) else {
            return Ok(None);
        };
        if hc == 0 || d == 0 {
            return Ok(None);
        }
        let y = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u(n as u32)
            .u(hc as u32)
            .u(d as u32)
            .u(r_off)
            .u(o_off)
            .u(i_off)
            .f(scale);
        let bufs = [&self.buffer, &out.buffer, &inject.buffer, &y.buffer];
        Ok(self
            .run_fused(
                "hc_combine_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                n.div_ceil(WG_SIZE),
            )?
            .map(|()| y))
    }

    /// candle-nn's `causal_conv1d` of x (`self`, (t, c)) after `state` (hist, c) with taps `w` (c, k) spaced by
    /// `dilation`, then SiLU where `silu`: the output (t, c) and then the state after it (hist, c), in one storage.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d(
        &self,
        l: &Layout,
        state: &Self,
        state_l: &Layout,
        w: &Self,
        w_l: &Layout,
        (t, c, k): (usize, usize, usize),
        dilation: usize,
        silu: bool,
    ) -> Result<Option<Self>> {
        same_device("causal_conv1d", &[self, state, w])?;
        let hist = k.saturating_sub(1) * dilation;
        let (Some((x_off, x_stride)), Some(s_off), Some(w_off)) = (
            row_slice(self, l, t, c),
            f32_at(state, state_l, hist * c),
            f32_at(w, w_l, c * k),
        ) else {
            return Ok(None);
        };
        let n = (t + hist) * c;
        if k == 0 || !fits(n) {
            return Ok(None);
        }
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u(t as u32)
            .u(c as u32)
            .u(k as u32)
            .u(dilation as u32)
            .u(hist as u32)
            .u(silu as u32)
            .u(x_off)
            .u(s_off)
            .u(w_off)
            .u(x_stride);
        let bufs = [&self.buffer, &state.buffer, &w.buffer, &out.buffer];
        Ok(self
            .run_fused(
                "causal_conv1d_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                n.div_ceil(WG_SIZE),
            )?
            .map(|()| out))
    }

    /// candle-nn's `topk_softmax`: each row of the logits (`self`, (rows, e)) its `k` (at most 32) largest, the lower
    /// index first on a tie, and their softmax among themselves: (rows, k) ids as f32, then (rows, k) weights.
    pub fn topk_softmax(
        &self,
        l: &Layout,
        rows: usize,
        e: usize,
        k: usize,
    ) -> Result<Option<Self>> {
        let Some(off) = f32_at(self, l, rows * e) else {
            return Ok(None);
        };
        if self.subgroups_planned().is_none() || k == 0 || k > 32 || k > e || !fits(2 * rows * k) {
            return Ok(None);
        }
        let block = self.reduce_block(e).max(32);
        let out = self.device.alloc_storage(2 * rows * k, DType::F32)?;
        let push = Push::default()
            .u(rows as u32)
            .u(e as u32)
            .u(k as u32)
            .u(off);
        let bufs = [&self.buffer, &out.buffer];
        Ok(self
            .run_fused("topk_softmax_f32", &[block], &bufs, push, rows)?
            .map(|()| out))
    }

    /// candle-nn's `silu_mul`: `silu(g) * u` for g (`self`) and `u` of the same shape.
    pub fn silu_mul(&self, l: &Layout, u: &Self, u_l: &Layout) -> Result<Option<Self>> {
        same_device("silu_mul", &[self, u])?;
        let n = l.shape().elem_count();
        let (Some(g_off), Some(u_off)) = (f32_at(self, l, n), f32_at(u, u_l, n)) else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default().u(n as u32).u(g_off).u(u_off);
        let bufs = [&self.buffer, &u.buffer, &out.buffer];
        Ok(self
            .run_fused(
                "silu_mul_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                n.div_ceil(WG_SIZE),
            )?
            .map(|()| out))
    }

    /// candle-nn's `silu_scaled_prefix`: `silu(x * scale)` over the first `width` columns of each row of x (`self`,
    /// (rows, cols)), (rows, width).
    pub fn silu_scaled_prefix(
        &self,
        l: &Layout,
        (rows, cols): (usize, usize),
        width: usize,
        scale: f32,
    ) -> Result<Option<Self>> {
        let Some(off) = f32_at(self, l, rows * cols) else {
            return Ok(None);
        };
        let n = rows * width;
        if width == 0 || width > cols {
            return Ok(None);
        }
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u(n as u32)
            .u(cols as u32)
            .u(width as u32)
            .u(off)
            .f(scale);
        let bufs = [&self.buffer, &out.buffer];
        Ok(self
            .run_fused(
                "silu_scaled_prefix_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                n.div_ceil(WG_SIZE),
            )?
            .map(|()| out))
    }

    /// candle-nn's `weighted_sum`: `out[t] = sum_i w[t][i] * y[t][i]` for y (`self`, (t, k, n)) and `w` (t, k), (t, n).
    pub fn weighted_sum(&self, l: &Layout, w: &Self, w_l: &Layout) -> Result<Option<Self>> {
        same_device("weighted_sum", &[self, w])?;
        let &[t, k, n] = l.dims() else {
            return Ok(None);
        };
        let (Some(y_off), Some(w_off)) = (f32_at(self, l, t * k * n), f32_at(w, w_l, t * k)) else {
            return Ok(None);
        };
        if n == 0 {
            return Ok(None);
        }
        let out = self.device.alloc_storage(t * n, DType::F32)?;
        let push = Push::default()
            .u((t * n) as u32)
            .u(k as u32)
            .u(n as u32)
            .u(y_off)
            .u(w_off);
        let bufs = [&self.buffer, &w.buffer, &out.buffer];
        Ok(self
            .run_fused(
                "weighted_sum_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                (t * n).div_ceil(WG_SIZE),
            )?
            .map(|()| out))
    }

    /// candle-nn's `add_gated`: `base + y * sigmoid(x . v)` per row of base (`self`), `y` and `x` (t, n), with `v` (n,).
    #[allow(clippy::too_many_arguments)]
    pub fn add_gated(
        &self,
        l: &Layout,
        y: &Self,
        y_l: &Layout,
        x: &Self,
        x_l: &Layout,
        v: &Self,
        v_l: &Layout,
    ) -> Result<Option<Self>> {
        same_device("add_gated", &[self, y, x, v])?;
        let &[t, n] = l.dims() else {
            return Ok(None);
        };
        let (Some(b_off), Some(y_off), Some(x_off), Some(v_off)) = (
            f32_at(self, l, t * n),
            f32_at(y, y_l, t * n),
            f32_at(x, x_l, t * n),
            f32_at(v, v_l, n),
        ) else {
            return Ok(None);
        };
        if self.subgroups_planned().is_none() || n == 0 {
            return Ok(None);
        }
        let block = self.reduce_block(n);
        let out = self.device.alloc_storage(t * n, DType::F32)?;
        let push = Push::default()
            .u(t as u32)
            .u(n as u32)
            .u(b_off)
            .u(y_off)
            .u(x_off)
            .u(v_off);
        let bufs = [&self.buffer, &y.buffer, &x.buffer, &v.buffer, &out.buffer];
        Ok(self
            .run_fused("add_gated_f32", &[block], &bufs, push, t)?
            .map(|()| out))
    }

    /// candle-nn's `qk_norm_rope`: the per-head RMS norms of the queries in qg (`self`, (t, heads * 2 * head_dim), each
    /// head's query then its gate) and of `k` (t, kv_heads * head_dim) by `q_norm` and `k_norm` (head_dim,), then
    /// GPT-NeoX rotary embedding of each head's first `rot` dims at positions `pos0..` by `inv_freq` (rot / 2,): q (t,
    /// heads, head_dim) and then k (t, kv_heads, head_dim) in one storage.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        l: &Layout,
        k: (&Self, &Layout),
        q_norm: (&Self, &Layout),
        k_norm: (&Self, &Layout),
        inv_freq: (&Self, &Layout),
        shape: HeadsShape,
        eps: f32,
    ) -> Result<Option<Self>> {
        same_device("qk_norm_rope", &[self, k.0, q_norm.0, k_norm.0, inv_freq.0])?;
        let HeadsShape {
            t,
            heads,
            kv_heads,
            head_dim: d,
            rot,
            pos0,
        } = shape;
        let (Some(x_off), Some(k_off), Some(qn_off), Some(kn_off), Some(if_off)) = (
            f32_at(self, l, t * heads * 2 * d),
            f32_at(k.0, k.1, t * kv_heads * d),
            f32_at(q_norm.0, q_norm.1, d),
            f32_at(k_norm.0, k_norm.1, d),
            f32_at(inv_freq.0, inv_freq.1, rot / 2),
        ) else {
            return Ok(None);
        };
        let rows = t * (heads + kv_heads);
        if self.subgroups_planned().is_none()
            || d == 0
            || d > 1024
            || kv_heads == 0
            || heads == 0
            || rot > d
            || !fits(rows * d)
            || !fits(pos0 + t)
        {
            return Ok(None);
        }
        let block = self.reduce_block(d);
        let out = self.device.alloc_storage(rows * d, DType::F32)?;
        let push = Push::default()
            .u(rows as u32)
            .u(d as u32)
            .u(rot as u32)
            .u(pos0 as u32)
            .f(eps)
            .u(x_off)
            .u(qn_off)
            .u(if_off)
            .u(t as u32)
            .u(heads as u32)
            .u(kv_heads as u32)
            .u(k_off)
            .u(kn_off)
            .u((2 * d) as u32)
            .u(0);
        let bufs = [
            &self.buffer,
            &k.0.buffer,
            &q_norm.0.buffer,
            &k_norm.0.buffer,
            &inv_freq.0.buffer,
            &out.buffer,
        ];
        Ok(self
            .run_fused("qk_norm_rope_f32", &[block], &bufs, push, rows)?
            .map(|()| out))
    }

    /// candle-nn's `qk_norm_rope_cos_sin`: [`Self::qk_norm_rope`] for queries (`self`, (t, heads * qs)) of `qs` values a
    /// head (head_dim, or twice it with a gate after each head's query) and token `i`'s angles given by row `i` of `cos`
    /// and `sin` (t, rot / 2) (`shape.pos0` is not read).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_cos_sin(
        &self,
        l: &Layout,
        k: (&Self, &Layout),
        q_norm: (&Self, &Layout),
        k_norm: (&Self, &Layout),
        cos: (&Self, &Layout),
        sin: (&Self, &Layout),
        shape: HeadsShape,
        qs: usize,
        eps: f32,
    ) -> Result<Option<Self>> {
        same_device(
            "qk_norm_rope_cos_sin",
            &[self, k.0, q_norm.0, k_norm.0, cos.0, sin.0],
        )?;
        let HeadsShape {
            t,
            heads,
            kv_heads,
            head_dim: d,
            rot,
            ..
        } = shape;
        let (Some(x_off), Some(k_off), Some(qn_off), Some(kn_off), Some(c_off), Some(s_off)) = (
            f32_at(self, l, t * heads * qs),
            f32_at(k.0, k.1, t * kv_heads * d),
            f32_at(q_norm.0, q_norm.1, d),
            f32_at(k_norm.0, k_norm.1, d),
            f32_at(cos.0, cos.1, t * (rot / 2)),
            f32_at(sin.0, sin.1, t * (rot / 2)),
        ) else {
            return Ok(None);
        };
        let rows = t * (heads + kv_heads);
        if self.subgroups_planned().is_none()
            || self.inner().caps.max_bindings < 7
            || d == 0
            || d > 1024
            || kv_heads == 0
            || heads == 0
            || rot > d
            || (qs != d && qs != 2 * d)
            || !fits(rows * d)
            || !fits(t * heads * qs)
        {
            return Ok(None);
        }
        let block = self.reduce_block(d);
        let out = self.device.alloc_storage(rows * d, DType::F32)?;
        let push = Push::default()
            .u(rows as u32)
            .u(d as u32)
            .u(rot as u32)
            .u(0) // pos0: the angles' rows are the tokens'
            .f(eps)
            .u(x_off)
            .u(qn_off)
            .u(c_off)
            .u(t as u32)
            .u(heads as u32)
            .u(kv_heads as u32)
            .u(k_off)
            .u(kn_off)
            .u(qs as u32)
            .u(s_off);
        let bufs = [
            &self.buffer,
            &k.0.buffer,
            &q_norm.0.buffer,
            &k_norm.0.buffer,
            &cos.0.buffer,
            &sin.0.buffer,
            &out.buffer,
        ];
        Ok(self
            .run_fused("qk_norm_rope_cs_f32", &[block], &bufs, push, rows)?
            .map(|()| out))
    }

    /// candle-nn's `qsa_query`: each row of q (`self`, (t * heads, dim)) RMS-normalized by `q_norm` (dim,) and its first
    /// `rot` values rotated by `inv_freq` to its token's position `pos0 + row / heads`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_query(
        &self,
        l: &Layout,
        q_norm: (&Self, &Layout),
        inv_freq: (&Self, &Layout),
        (rows, heads, dim): (usize, usize, usize),
        rot: usize,
        pos0: usize,
        eps: f32,
    ) -> Result<Option<Self>> {
        same_device("qsa_query", &[self, q_norm.0, inv_freq.0])?;
        let (Some(x_off), Some(qn_off), Some(if_off)) = (
            f32_at(self, l, rows * dim),
            f32_at(q_norm.0, q_norm.1, dim),
            f32_at(inv_freq.0, inv_freq.1, rot / 2),
        ) else {
            return Ok(None);
        };
        if self.subgroups_planned().is_none()
            || dim == 0
            || dim > 1024
            || heads == 0
            || rot > dim
            || !fits(pos0 + rows / heads + 1)
        {
            return Ok(None);
        }
        let block = self.reduce_block(dim);
        let out = self.device.alloc_storage(rows * dim, DType::F32)?;
        let push = Push::default()
            .u(rows as u32)
            .u(dim as u32)
            .u(rot as u32)
            .u(pos0 as u32)
            .f(eps)
            .u(x_off)
            .u(qn_off)
            .u(if_off)
            .u(0)
            .u(heads as u32);
        let bufs = [
            &self.buffer,
            &q_norm.0.buffer,
            &inv_freq.0.buffer,
            &out.buffer,
        ];
        Ok(self
            .run_fused("qsa_query_f32", &[block], &bufs, push, rows)?
            .map(|()| out))
    }

    /// candle-nn's `qsa_pool`, in place on the blocks (`self`, (n, dim)): block `b0 + i` for each of the `complete`
    /// blocks of `block` rows of `rows` (R, dim) is their mean, RMS-normalized by `k_norm` (dim,) and its first `rot`
    /// values rotated by `inv_freq` to position `(b0 + i) * block`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_pool(
        &mut self,
        l: &Layout,
        rows: (&Self, &Layout),
        k_norm: (&Self, &Layout),
        inv_freq: (&Self, &Layout),
        (b0, complete, block): (usize, usize, usize),
        (dim, rot): (usize, usize),
        eps: f32,
    ) -> Result<Option<()>> {
        same_device("qsa_pool", &[self, rows.0, k_norm.0, inv_freq.0])?;
        let (Some(b_off), Some(r_off), Some(kn_off), Some(if_off)) = (
            f32_at(self, l, (b0 + complete) * dim),
            f32_at(rows.0, rows.1, complete * block * dim),
            f32_at(k_norm.0, k_norm.1, dim),
            f32_at(inv_freq.0, inv_freq.1, rot / 2),
        ) else {
            return Ok(None);
        };
        if self.subgroups_planned().is_none()
            || dim == 0
            || dim > 1024
            || block == 0
            || rot > dim
            || !fits((b0 + complete) * block)
        {
            return Ok(None);
        }
        let threads = self.reduce_block(dim);
        let push = Push::default()
            .u(complete as u32)
            .u(dim as u32)
            .u(rot as u32)
            .u(b0 as u32)
            .f(eps)
            .u(r_off)
            .u(kn_off)
            .u(if_off)
            .u(block as u32)
            .u(0)
            .u(0)
            .u(b_off);
        let bufs = [
            &rows.0.buffer,
            &k_norm.0.buffer,
            &inv_freq.0.buffer,
            &self.buffer,
        ];
        self.run_fused("qsa_pool_f32", &[threads], &bufs, push, complete)
    }

    /// candle-nn's `qsa_scores`: q (`self`, (t, heads, dim)) against the first `seen` rows of `blocks` (n, dim),
    /// `scale * sum over heads of relu(q . block)`, (t, seen).
    pub fn qsa_scores(
        &self,
        l: &Layout,
        blocks: (&Self, &Layout),
        (t, heads, dim): (usize, usize, usize),
        seen: usize,
        scale: f32,
    ) -> Result<Option<Self>> {
        same_device("qsa_scores", &[self, blocks.0])?;
        let (Some(q_off), Some(b_off)) = (
            f32_at(self, l, t * heads * dim),
            f32_at(blocks.0, blocks.1, seen * dim),
        ) else {
            return Ok(None);
        };
        let n = t * seen;
        if !fits(n) {
            return Ok(None);
        }
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u(n as u32)
            .u(seen as u32)
            .u(heads as u32)
            .u(dim as u32)
            .u(q_off)
            .u(b_off)
            .f(scale);
        let bufs = [&self.buffer, &blocks.0.buffer, &out.buffer];
        Ok(self
            .run_fused(
                "qsa_scores_f32",
                &[WG_SIZE as u32],
                &bufs,
                push,
                n.div_ceil(WG_SIZE),
            )?
            .map(|()| out))
    }

    /// candle-nn's `qsa_select`: each token's positions (t, picks * block + block - 1) u32 from its row of the scores
    /// (`self`, (t, n)), as candle-nn says.
    pub fn qsa_select(
        &self,
        l: &Layout,
        (t, n): (usize, usize),
        pos0: usize,
        block: usize,
        picks: usize,
    ) -> Result<Option<Self>> {
        let Some(off) = f32_at(self, l, t * n) else {
            return Ok(None);
        };
        let n_sel = picks * block + block - 1;
        // A bit a visible block, twice, in shared memory beside the counts and fused.glsl's reduction arrays.
        let words = n.div_ceil(32).max(1);
        let shared = 8 * words + 4 * 256 + 8 + 2 * 4 * 128;
        let caps = &self.inner().caps;
        if block == 0
            || !select_runs(caps)
            || picks == 0
            || shared > caps.max_shared as usize
            || !fits(t * n_sel)
            || !fits(pos0 + t)
        {
            return Ok(None);
        }
        let out = self.device.alloc_storage(t * n_sel, DType::U32)?;
        let push = Push::default()
            .u(t as u32)
            .u(n as u32)
            .u(pos0 as u32)
            .u(block as u32)
            .u(picks as u32)
            .u(n_sel as u32)
            .u(off);
        let bufs = [&self.buffer, &out.buffer];
        Ok(self
            .run_fused("qsa_select_f32", &[256, words as u32], &bufs, push, t)?
            .map(|()| out))
    }

    /// candle-nn's `top_k`: the `k` largest of each row of x (`self`, (r, n)) in no order, and the values at `extra`'s
    /// indices (-inf past the row): (r, 2 * (k + m)) u32, a row the indices, then the values' bits.
    pub fn top_k(
        &self,
        l: &Layout,
        (r, n): (usize, usize),
        k: usize,
        extra: &[u32],
    ) -> Result<Option<Self>> {
        let Some(off) = f32_at(self, l, r * n) else {
            return Ok(None);
        };
        let m = extra.len();
        let width = 2 * (k + m);
        // First each chunk's k largest, then the k of those.
        let chunk = (4 * k).max(4096);
        let chunks = n.div_ceil(chunk);
        let mc = chunks * k;
        if k == 0 || k > n || !fits(r * mc) || !fits(r * width) || r > 65535 {
            return Ok(None);
        }
        let inner = self.inner();
        let (Some(_), Some(_)) = (inner.kernel("top_k_chunks_f32"), inner.kernel("top_k_f32"))
        else {
            return Ok(None);
        };
        if chunks > inner.caps.max_groups_x as usize || !select_runs(&inner.caps) {
            return Ok(None);
        }
        let ci = self.device.alloc_storage(r * mc, DType::U32)?;
        let cv = self.device.alloc_storage(r * mc, DType::U32)?;
        let out = self.device.alloc_storage(r * width, DType::U32)?;
        // a word for an empty list, never read
        let extra = if m == 0 { &[0u32][..] } else { extra };
        let extra = self.device.upload_new(
            super::cpu_bytes(&crate::CpuStorage::U32(extra.to_vec())).0,
            extra.len(),
            DType::U32,
        )?;
        let push = Push::default()
            .u(r as u32)
            .u(n as u32)
            .u(k as u32)
            .u(chunk as u32)
            .u(chunks as u32)
            .u(off);
        let chunks_kernel = inner.kernel("top_k_chunks_f32").expect("checked above");
        inner.dispatch_with(
            chunks_kernel,
            &[256],
            &[&self.buffer, &ci.buffer, &cv.buffer],
            &push.0,
            [chunks as u32, r as u32, 1],
        )?;
        let push = Push::default()
            .u(r as u32)
            .u(n as u32)
            .u(k as u32)
            .u(mc as u32)
            .u(m as u32)
            .u(off);
        let bufs = [
            &self.buffer,
            &ci.buffer,
            &cv.buffer,
            &extra.buffer,
            &out.buffer,
        ];
        Ok(self
            .run_fused("top_k_f32", &[256], &bufs, push, r)?
            .map(|()| out))
    }

    /// candle-nn's `kv_write`, in place on the cache (`self`, (2, kv_heads, cap, head_dim) of f32, f16 or e4m3): the
    /// rows of `k` and `v` (t, kv_heads, head_dim) f32 at positions `pos0..`.
    pub fn kv_write(
        &mut self,
        l: &Layout,
        k: (&Self, &Layout),
        v: (&Self, &Layout),
        (t, hk, d): (usize, usize, usize),
        (cap, pos0): (usize, usize),
    ) -> Result<Option<()>> {
        same_device("kv_write", &[self, k.0, v.0])?;
        let name = match self.dtype {
            DType::F32 => "kv_write_f32",
            DType::F16 => "kv_write_f16",
            DType::F8E4M3 => "kv_write_f8e4m3",
            _ => return Ok(None),
        };
        let n = t * hk * d;
        let (Some(c_off), Some(k_off), Some(v_off)) = (
            at(self, l, self.dtype, 2 * hk * cap * d),
            f32_at(k.0, k.1, n),
            f32_at(v.0, v.1, n),
        ) else {
            return Ok(None);
        };
        if pos0 + t > cap || !fits(2 * n) {
            return Ok(None);
        }
        let push = Push::default()
            .u(n as u32)
            .u(hk as u32)
            .u(d as u32)
            .u(cap as u32)
            .u(pos0 as u32)
            .u(c_off)
            .u(k_off)
            .u(v_off);
        let bufs = [&self.buffer, &k.0.buffer, &v.0.buffer];
        self.run_fused(name, &[], &bufs, push, (2 * n).div_ceil(WG_SIZE))
    }

    /// Convert a dense prompt's live E4M3 keys and values just once for all its queries. Every
    /// finite E4M3 value fits f16 exactly. The packed scratch has a different head stride than
    /// the cache, and no start offset. Beyond the scratch limit keep reading the cache in place.
    fn prompt_fp8(
        &self,
        cache: (&Self, &Layout),
        qg: &Self,
        out: &Self,
        shape: AttentionShape,
        push: Push,
        (name, specs, groups): (&str, &[u32], usize),
    ) -> Result<bool> {
        let inner = self.inner();
        let caps = &inner.caps;
        if caps.max_bindings < 5
            || caps.max_workgroup_invocations < WG_SIZE as u32
            || caps.max_workgroup_size_x < WG_SIZE as u32
        {
            return Ok(false);
        }
        let (hk, d, live) = (shape.kv_heads, shape.head_dim, shape.pos0 + shape.t);
        let layout = Layout::new(
            (2 * hk, live, d).into(),
            vec![shape.cap * d, d, 1],
            cache.1.start_offset(),
        );
        let Some(plan) = Plan::new(layout.shape(), &[&layout]) else {
            return Ok(false);
        };
        let (Some(cast), Some(attend), Some(cast_grid), Some([x, y])) = (
            inner.kernel("unary_f8e4m3_f16"),
            inner.kernel(name),
            self.device.grid((plan.n as usize).div_ceil(WG_SIZE)),
            self.device.grid(groups),
        ) else {
            return Ok(false);
        };
        let Some(bytes) = (plan.n as usize).checked_mul(2) else {
            return Ok(false);
        };
        self.device.with_scratch(bytes, |kv| {
            inner.dispatch(
                cast,
                0,
                &[&cache.0.buffer, kv],
                &plan.unary_push(0., 0.).0,
                cast_grid,
            )?;
            inner.dispatch_with(
                attend,
                specs,
                &[&self.buffer, kv, &qg.buffer, &self.buffer, &out.buffer],
                &push.0,
                [x, y, 1],
            )
        })
    }

    /// candle-nn's `attention_gated` and `attention_gated_selected`: q (`self`, (t, heads, head_dim)) over the cache
    /// (2, kv_heads, cap, head_dim) of f32, f16 or e4m3, gated by the second half of each head of `qg` (t, heads * 2 *
    /// head_dim), token `i` seeing positions up to `pos0 + i` or those of its row of `sel` (t, n_sel) u32: (t, heads *
    /// head_dim).
    pub fn attention_gated(
        &self,
        l: &Layout,
        cache: (&Self, &Layout),
        qg: (&Self, &Layout),
        sel: Option<(&Self, &Layout)>,
        shape: AttentionShape,
        scale: f32,
    ) -> Result<Option<Self>> {
        let mut all = vec![self, cache.0, qg.0];
        all.extend(sel.map(|s| s.0));
        same_device("attention_gated", &all)?;
        let AttentionShape {
            t,
            heads,
            kv_heads: hk,
            head_dim: d,
            cap,
            pos0,
        } = shape;
        let name = match cache.0.dtype {
            DType::F32 => "attention_gated_f32",
            DType::F16 => "attention_gated_f16",
            DType::F8E4M3 => "attention_gated_f8e4m3",
            _ => return Ok(None),
        };
        let (Some(q_off), Some(c_off), Some(g_off)) = (
            f32_at(self, l, t * heads * d),
            at(cache.0, cache.1, cache.0.dtype, 2 * hk * cap * d),
            f32_at(qg.0, qg.1, t * heads * 2 * d),
        ) else {
            return Ok(None);
        };
        // The selection: its rows' width, or none (the queries bound in its place, read by none).
        let (sel_buf, sel_off, n_sel, sel_stride) = match sel {
            Some((s, sl)) => {
                let &[rows, width] = sl.dims() else {
                    return Ok(None);
                };
                if rows != t || t == 0 || width == 0 || s.dtype != DType::U32 {
                    return Ok(None);
                }
                // Consecutive windows share all but one index. Check the physical
                // extent of the view, which can be much smaller than rows * width.
                let stride = if sl.stride() == [1, 1] {
                    1
                } else if sl.is_contiguous() {
                    width
                } else {
                    return Ok(None);
                };
                let off = sl.start_offset();
                if (t - 1)
                    .checked_mul(stride)
                    .and_then(|v| v.checked_add(width))
                    .and_then(|v| v.checked_add(off))
                    .is_none_or(|end| end > s.count || !fits(end))
                {
                    return Ok(None);
                }
                (&s.buffer, off as u32, width, stride)
            }
            None => (&self.buffer, 0, 0, 0),
        };
        let Some(lanes) = self.subgroups_planned() else {
            return Ok(None);
        };
        let lanes = lanes as usize;
        let caps = &self.inner().caps;
        let block = caps
            .max_workgroup_invocations
            .min(caps.max_workgroup_size_x)
            .min(caps.max_subgroup_workgroup)
            .min(256);
        let slots = (block as usize / lanes).min(8);
        if slots == 0
            || hk == 0
            || heads % hk != 0
            || d % lanes != 0
            || d / lanes > 32
            || pos0 + t > cap
        {
            return Ok(None);
        }
        if 4 * slots * d + 8 * slots + 1024 > caps.max_shared as usize || !fits(t * heads * d) {
            return Ok(None);
        }
        let out = self.device.alloc_storage(t * heads * d, DType::F32)?;
        let params = |capacity: usize, offset| {
            Push::default()
                .u(t as u32)
                .u(heads as u32)
                .u(hk as u32)
                .u(capacity as u32)
                .u(pos0 as u32)
                .u(n_sel as u32)
                .f(scale)
                .u(q_off)
                .u(offset)
                .u(g_off)
                .u(sel_off)
                .u(sel_stride as u32)
        };
        let push = params(cap, c_off);
        let bufs = [
            &self.buffer,
            &cache.0.buffer,
            &qg.0.buffer,
            sel_buf,
            &out.buffer,
        ];
        // Each 16-head group shares a KV row, including on sparse prompts.
        // Keep f32 queries and weights for decode and small verification batches.
        if t >= 32
            && heads / hk == 16
            && d == 128
            && matches!(lanes, 16 | 32 | 64)
            && caps.coopmat_f16 == Some([16, 16, 16])
            && caps.max_shared >= 8192
        {
            let ran = match cache.0.dtype {
                DType::F16 if c_off % 8 == 0 => self
                    .run_fused(
                        "attention_gqa_f16",
                        &[lanes as u32],
                        &bufs,
                        push.clone(),
                        t * hk,
                    )?
                    .is_some(),
                DType::F8E4M3 if n_sel == 0 => self.prompt_fp8(
                    cache,
                    qg.0,
                    &out,
                    shape,
                    params(pos0 + t, 0),
                    ("attention_gqa_f16", &[caps.subgroup_size], t * hk),
                )?,
                _ => false,
            };
            if ran {
                return Ok(Some(out));
            }
        }
        let specs = [
            (lanes * slots) as u32,
            lanes as u32,
            slots as u32,
            (d / lanes) as u32,
        ];
        let rows = t * heads;
        // Qwen4's dense prompt. Reuse the exact half conversion across all
        // queries. Keep the same f32 dot products, softmax and accumulation.
        if caps.stage_fp8_256
            && t >= 64
            && d == 256
            && n_sel == 0
            && cache.0.dtype == DType::F8E4M3
            && self.prompt_fp8(
                cache,
                qg.0,
                &out,
                shape,
                params(pos0 + t, 0),
                ("attention_gated_f16", &specs, rows),
            )?
        {
            return Ok(Some(out));
        }
        // Two queries share a KV head. Each lane reads eight aligned
        // bytes and the group shares the scalar E4M3 conversion table.
        if t >= 64
            && d == 256
            && lanes == 32
            && slots == 8
            && (heads / hk) % 2 == 0
            && cache.0.dtype == DType::F8E4M3
            && c_off % 8 == 0
            && self.inner().info.vendor_id == 0x10de
            && 2 * (4 * slots * d + 8 * slots) + 2048 <= caps.max_shared as usize
            && self
                .run_fused(
                    "attention_gated_fp8_pair",
                    &[],
                    &bufs,
                    push.clone(),
                    rows / 2,
                )?
                .is_some()
        {
            return Ok(Some(out));
        }
        let splits = decode_splits(t, heads, d, pos0, n_sel);
        if splits > 1 && caps.max_bindings >= 5 && block >= 128 {
            let inner = self.inner();
            if let (Some(first), Some(reduce), Some([x, y])) = (
                inner.kernel(name),
                inner.kernel("attention_gated_reduce_f32"),
                self.device.grid(rows),
            ) {
                let bytes = rows * splits * (d + 4) * std::mem::size_of::<f32>();
                if self.device.with_scratch(bytes, |partial| {
                    inner.dispatch_with(
                        first,
                        &specs,
                        &[
                            &self.buffer,
                            &cache.0.buffer,
                            &qg.0.buffer,
                            sel_buf,
                            partial,
                        ],
                        &push.0,
                        [x, y, splits as u32],
                    )?;
                    let merge = Push::default()
                        .u(rows as u32)
                        .u(d as u32)
                        .u(splits as u32)
                        .u(g_off);
                    inner.dispatch_with(
                        reduce,
                        &[],
                        &[partial, &qg.0.buffer, &out.buffer],
                        &merge.0,
                        [x, y, 1],
                    )
                })? {
                    return Ok(Some(out));
                }
            }
        }
        Ok(self
            .run_fused(name, &specs, &bufs, push, t * heads)?
            .map(|()| out))
    }

    /// candle-nn's `gated_delta_net`: the rule over qkv (`self`, (t, (2 k_heads + v_heads) head_dim)), `ba` (t, 2
    /// v_heads), the gate `z` (t, v_heads head_dim), `dt_bias` and `a` (v_heads,), the output norm's weight (head_dim,)
    /// and the state (v_heads, head_dim, head_dim): the output (t, v_heads head_dim) and then the state after it, in one
    /// storage.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net(
        &self,
        l: &Layout,
        ba: (&Self, &Layout),
        z: (&Self, &Layout),
        dt_bias: (&Self, &Layout),
        a: (&Self, &Layout),
        norm: (&Self, &Layout),
        state: (&Self, &Layout),
        shape: DeltaShape,
    ) -> Result<Option<Self>> {
        same_device(
            "gated_delta_net",
            &[self, ba.0, z.0, dt_bias.0, a.0, norm.0, state.0],
        )?;
        let DeltaShape {
            t,
            k_heads: hk,
            v_heads: hv,
            head_dim: d,
            eps,
            scale,
            gate_silu,
        } = shape;
        let (
            Some(qkv_off),
            Some(ba_off),
            Some((z_off, z_stride)),
            Some(dt_off),
            Some(a_off),
            Some(n_off),
            Some(s_off),
        ) = (
            f32_at(self, l, t * (2 * hk + hv) * d),
            f32_at(ba.0, ba.1, t * 2 * hv),
            row_slice(z.0, z.1, t, hv * d),
            f32_at(dt_bias.0, dt_bias.1, hv),
            f32_at(a.0, a.1, hv),
            f32_at(norm.0, norm.1, d),
            f32_at(state.0, state.1, hv * d * d),
        )
        else {
            return Ok(None);
        };
        let Some(lanes) = self.subgroups_planned() else {
            return Ok(None);
        };
        let lanes = lanes as usize;
        let n_out = t * hv * d;
        let n = n_out + hv * d * d;
        if hk == 0
            || hv % hk != 0
            || d % lanes != 0
            || d % 8 != 0
            || d / lanes > 32
            || !fits(n)
            || !fits(t * (2 * hk + hv) * d)
        {
            return Ok(None);
        }
        let inner = self.inner();
        let (Some(rule), Some(finish)) =
            (inner.kernel("gdn_rule_f32"), inner.kernel("gdn_finish_f32"))
        else {
            return Ok(None);
        };
        if inner.caps.max_bindings < 6 {
            return Ok(None);
        }
        // The prefill kernel holds four columns per subgroup and prefetches
        // the next token. Its vec4 QKV loads require four rows per lane and
        // an aligned first row. Leave short runs on the eight-column rule.
        // The smaller card already fills its SMs with eight columns at
        // 128 tokens. Only use the wider grid there for full prompt chunks.
        let min_tokens = if inner.caps.shader_cores >= 64 {
            64
        } else {
            512
        };
        let (rule, cols) = if t >= min_tokens && d == 128 && lanes == 32 && qkv_off % 4 == 0 {
            inner
                .kernel("gdn_prefill_f32")
                .map_or((rule, 8), |prefill| (prefill, 4))
        } else {
            (rule, 8)
        };
        let groups = hv * d / cols;
        let (Some(rule_grid), Some(finish_grid)) =
            (self.device.grid(groups), self.device.grid(t * hv))
        else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(n, DType::F32)?;
        let push = Push::default()
            .u(t as u32)
            .u(hk as u32)
            .u(hv as u32)
            .f(eps)
            .f(scale)
            .u(qkv_off)
            .u(ba_off)
            .u(dt_off)
            .u(a_off)
            .u(s_off)
            .u(n_out as u32);
        // For aligned NVIDIA prefill, share one vec4 per token and value head.
        // The original prefill remains available when scratch space is tight.
        let factors;
        let mut gates = &ba.0.buffer;
        let mut recurrence = rule;
        let specs = [lanes as u32, (d / lanes) as u32];
        if cols == 4 && inner.info.vendor_id == 0x10de {
            if let (Some(prepare), Some(prepared)) = (
                inner.kernel("gdn_prepare_f32"),
                inner.kernel("gdn_prepared_f32"),
            ) {
                if let Ok(tmp) = self.device.alloc_storage(t * hv * 4, DType::F32) {
                    factors = tmp;
                    inner.dispatch_with(
                        prepare,
                        &specs,
                        &[
                            &self.buffer,
                            &ba.0.buffer,
                            &dt_bias.0.buffer,
                            &a.0.buffer,
                            &factors.buffer,
                        ],
                        &push.0,
                        [finish_grid[0], finish_grid[1], 1],
                    )?;
                    gates = &factors.buffer;
                    recurrence = prepared;
                }
            }
        }
        inner.dispatch_with(
            recurrence,
            &specs,
            &[
                &self.buffer,
                gates,
                &dt_bias.0.buffer,
                &a.0.buffer,
                &state.0.buffer,
                &out.buffer,
            ],
            &push.0,
            [rule_grid[0], rule_grid[1], 1],
        )?;
        if t > 0 {
            let push = Push::default()
                .u((t * hv) as u32)
                .u(d as u32)
                .f(eps)
                .u(gate_silu as u32)
                .u(z_off)
                .u(n_off)
                .u(hv as u32)
                .u(z_stride);
            inner.dispatch_with(
                finish,
                &[self.reduce_block(d)],
                &[&out.buffer, &z.0.buffer, &norm.0.buffer],
                &push.0,
                [finish_grid[0], finish_grid[1], 1],
            )?;
        }
        Ok(Some(out))
    }
}

/// NemoChonk's FP32 gated delta product. A single decay per token precedes
/// three sequential updates, then one scaled read. The state has shape
/// (24 heads, 64 value columns, 128 keys). The input state is immutable.
///
/// Returns (readout, next state), or None for unsupported devices or layouts.
/// qkv rows are Q, three K and three V projections. alpha and beta contain
/// one and three logits per head, respectively. params holds A followed by dt.
pub fn gated_delta_product(
    qkv: &crate::Tensor,
    alpha: &crate::Tensor,
    beta: &crate::Tensor,
    params: &crate::Tensor,
    state: &crate::Tensor,
) -> Result<Option<(crate::Tensor, crate::Tensor)>> {
    gated_delta_product_impl(qkv, alpha, beta, params, state, false)
}

/// Verify up to four tokens in one GDP pass. Returns the readouts and
/// (tokens, 24, 64, 128) states, so the caller can commit any prefix
/// without replaying the recurrence. The input state remains immutable.
pub fn gated_delta_product_steps(
    qkv: &crate::Tensor,
    alpha: &crate::Tensor,
    beta: &crate::Tensor,
    params: &crate::Tensor,
    state: &crate::Tensor,
) -> Result<Option<(crate::Tensor, crate::Tensor)>> {
    gated_delta_product_impl(qkv, alpha, beta, params, state, true)
}

fn gated_delta_product_impl(
    qkv: &crate::Tensor,
    alpha: &crate::Tensor,
    beta: &crate::Tensor,
    params: &crate::Tensor,
    state: &crate::Tensor,
    steps: bool,
) -> Result<Option<(crate::Tensor, crate::Tensor)>> {
    use crate::{op::BackpropOp, Storage, Tensor};
    let &[t, 16896] = qkv.dims() else {
        return Ok(None);
    };
    if !(1..=512).contains(&t)
        || (steps && t > 4)
        || alpha.dims() != [t, 24]
        || beta.dims() != [t, 72]
        || params.dims() != [2, 24]
        || state.dims() != [24, 64, 128]
    {
        return Ok(None);
    }
    let inputs = [qkv, alpha, beta, params, state];
    let refs = inputs.map(Tensor::storage_and_layout);
    let mut offsets = [0; 5];
    let mut buffers = Vec::with_capacity(5);
    for (i, (s, l)) in refs.iter().enumerate() {
        let Storage::Vulkan(storage) = &**s else {
            return Ok(None);
        };
        let Some(off) = f32_at(storage, l, inputs[i].elem_count()) else {
            return Ok(None);
        };
        offsets[i] = off;
        buffers.push(storage);
    }
    same_device("gated_delta_product", &buffers)?;
    let x = buffers[0];
    let inner = x.inner();
    let Some(lanes) = x.subgroups_planned() else {
        return Ok(None);
    };
    if inner.caps.max_bindings < 5 || offsets[0] % 2 != 0 || offsets[4] % 2 != 0 {
        return Ok(None);
    }
    let (Some(prepare), Some(rule)) = (
        inner.kernel("gdp_prepare_f32"),
        inner.kernel("gdp_rule_f32"),
    ) else {
        return Ok(None);
    };
    let factors = x.device.alloc_storage(t * 24 * 8, DType::F32)?;
    let out = x.device.alloc_storage(t * 1536, DType::F32)?;
    let rows = if steps { t } else { 1 };
    let next = x.device.alloc_storage(rows * 24 * 64 * 128, DType::F32)?;
    let specs = [lanes, 64 / lanes];
    let push = offsets
        .into_iter()
        .fold(Push::default().u(t as u32), Push::u)
        .u(steps as u32);
    inner.dispatch_with(
        prepare,
        &specs,
        &[
            &x.buffer,
            &buffers[1].buffer,
            &buffers[2].buffer,
            &buffers[3].buffer,
            &factors.buffer,
        ],
        &push.0,
        [24 * t as u32, 1, 1],
    )?;
    inner.dispatch_with(
        rule,
        &specs,
        &[
            &x.buffer,
            &factors.buffer,
            &buffers[4].buffer,
            &out.buffer,
            &next.buffer,
        ],
        &push.0,
        [1536, 1, 1],
    )?;
    Ok(Some((
        Tensor::from_storage(Storage::Vulkan(out), (t, 1536), BackpropOp::none(), false),
        Tensor::from_storage(
            Storage::Vulkan(next),
            if steps {
                vec![t, 24, 64, 128]
            } else {
                vec![24, 64, 128]
            },
            BackpropOp::none(),
            false,
        ),
    )))
}
