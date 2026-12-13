//! The kernels of candle-nn's custom ops (softmax over the last dimension, rms_norm, layer_norm,
//! the rotary embeddings and sigmoid), for their `vulkan_fwd`s. Each returns `None` where its
//! kernel does not cover the case (a dtype other than f32, f16 and bf16, an operand that is not
//! contiguous, a size past 32 bits), so that the op runs on the CPU instead, counted as a fallback
//! ([`note_fallback`](super::note_fallback)).

use super::{kind, Push, VulkanStorage, WG_SIZE};
use crate::{DType, Layout, Result};
use std::sync::Arc;

/// The rotary embeddings of candle-nn's `rotary_emb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// `rope_i`: rotates neighboring pairs, on x of (b, h, t, d).
    Interleaved,
    /// `rope`: rotates the two halves of the last dimension, on x of (b, h, t, d).
    Halves,
    /// `rope_thd`: rotates the two halves of the last dimension, on x of (b, t, h, d).
    HalvesThd,
}

/// The float kinds the kernels compute in.
fn float_kind(dtype: DType) -> Option<&'static str> {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16).then(|| kind(dtype).expect("a kind"))
}

/// A contiguous operand's start offset, as the kernels take it.
fn contiguous_offset(l: &Layout) -> Option<u32> {
    if !l.is_contiguous() {
        return None;
    }
    u32::try_from(l.start_offset()).ok()
}

/// The workgroup size for a row of `cols`: a power of two from 32 to 1024 (or the device's most), about a quarter of
/// the row, so that each invocation has a few elements, and at least one subgroup of `subgroup`.
pub(super) fn row_block(cols: usize, subgroup: u32, most: u32) -> u32 {
    let most = 1u32 << most.min(1024).ilog2();
    ((cols.next_power_of_two() / 4) as u32)
        .clamp(32, most)
        .max(subgroup.next_power_of_two())
        .min(most)
}

impl VulkanStorage {
    /// One of rows.comp's ops (`name`: softmax, rms_norm or layer_norm) over the last dimension.
    fn rows_op(
        &self,
        name: &str,
        l: &Layout,
        params: &[(&Self, &Layout)],
        eps: f32,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        let Some(x_off) = contiguous_offset(l) else {
            return Ok(None);
        };
        let dims = l.dims();
        let Some(&cols) = dims.last() else {
            return Ok(None);
        };
        let n = l.shape().elem_count();
        let mut offs = [0u32; 2];
        for (i, (s, pl)) in params.iter().enumerate() {
            let Some(off) = contiguous_offset(pl) else {
                return Ok(None);
            };
            // The kernel reads alpha (and beta) at off + i for i below cols.
            let fits = u32::try_from(off as usize + cols).is_ok();
            if s.dtype != self.dtype || pl.shape().elem_count() < cols || !fits {
                return Ok(None);
            }
            offs[i] = off;
        }
        if u32::try_from(n + x_off as usize).is_err() {
            return Ok(None);
        }
        let inner = self.inner();
        let caps = &inner.caps;
        let block = row_block(
            cols,
            caps.subgroup_size,
            caps.max_workgroup_invocations
                .min(caps.max_workgroup_size_x)
                .min(caps.max_subgroup_workgroup),
        );
        // The subgroup form needs whole subgroups of the size it runs at.
        let kernel = match inner.kernel(&format!("{name}_sg_{a}")) {
            Some(k) if block.is_multiple_of(caps.subgroup_size) => Some(k),
            _ => inner.kernel(&format!("{name}_{a}")),
        };
        let Some(kernel) = kernel else {
            return Ok(None);
        };
        let rows = n.checked_div(cols).unwrap_or(0);
        let Some(grid) = self.device.grid(rows) else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(n, self.dtype)?;
        if n > 0 {
            let push = Push::default()
                .u(rows as u32)
                .u(cols as u32)
                .u(x_off)
                .u(offs[0])
                .u(offs[1])
                .f(eps);
            let mut buffers = vec![&self.buffer];
            buffers.extend(params.iter().map(|(s, _)| &s.buffer));
            buffers.push(&out.buffer);
            self.inner().dispatch_with(
                kernel,
                &[block],
                &buffers,
                &push.0,
                [grid[0], grid[1], 1],
            )?;
        }
        Ok(Some(out))
    }

    /// candle-nn's `softmax_last_dim`: the softmax over the last dimension of a contiguous tensor.
    pub fn softmax_last_dim(&self, l: &Layout) -> Result<Option<Self>> {
        self.rows_op("softmax", l, &[], 0.)
    }

    /// candle-nn's `rms_norm`: `x / sqrt(mean(x^2) + eps) * alpha` over the last dimension.
    pub fn rms_norm(
        &self,
        l: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        self.rows_op("rms_norm", l, &[(alpha, alpha_l)], eps)
    }

    /// candle-nn's `layer_norm`: `(x - mean) / sqrt(var + eps) * alpha + beta` over the last
    /// dimension.
    pub fn layer_norm(
        &self,
        l: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        beta: &Self,
        beta_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        self.rows_op("layer_norm", l, &[(alpha, alpha_l), (beta, beta_l)], eps)
    }

    /// candle-nn's rotary embeddings of x (`self`, four dimensions) by `cos` and `sin`, each of
    /// (t, d / 2) or (b, t, d / 2).
    pub fn rope(
        &self,
        l: &Layout,
        cos: &Self,
        cos_l: &Layout,
        sin: &Self,
        sin_l: &Layout,
        rope: RopeKind,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        if cos.dtype != self.dtype || sin.dtype != self.dtype {
            return Ok(None);
        }
        let (Some(x_off), Some(cos_off), Some(sin_off)) = (
            contiguous_offset(l),
            contiguous_offset(cos_l),
            contiguous_offset(sin_l),
        ) else {
            return Ok(None);
        };
        let &[d0, d1, d2, d] = l.dims() else {
            return Ok(None);
        };
        let (b, h, t) = match rope {
            RopeKind::HalvesThd => (d0, d2, d1),
            _ => (d0, d1, d2),
        };
        let n = b * h * t * d;
        if d % 2 != 0 || u32::try_from(n + x_off as usize).is_err() {
            return Ok(None);
        }
        let batched = cos_l.dims().len() == 3 && sin_l.dims().len() == 3;
        let stride_b = if batched { h * t * d } else { 0 };
        let Some(kernel) = self.inner().kernel(&format!("rope_{a}")) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid((n / 2).div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let mode = match rope {
            RopeKind::Interleaved => 0,
            RopeKind::Halves => 1,
            RopeKind::HalvesThd => 2,
        };
        let out = self.device.alloc_storage(n, self.dtype)?;
        if n > 0 {
            let push = Push::default()
                .u((n / 2) as u32)
                .u((t * d) as u32)
                .u(d as u32)
                .u(h as u32)
                .u(t as u32)
                .u(stride_b as u32)
                .u(x_off)
                .u(cos_off)
                .u(sin_off);
            self.inner().dispatch_with(
                kernel,
                &[mode],
                &[&self.buffer, &cos.buffer, &sin.buffer, &out.buffer],
                &push.0,
                [grid[0], grid[1], 1],
            )?;
        }
        Ok(Some(out))
    }

    /// candle-nn's `sdpa` of a few queries over a key/value cache, every query seeing every key (a decode step):
    /// `softmax(q k^T * scale) v` in f32 for q (`self`, contiguous, (b, hq, sq, d)), k (b, hkv, skv, d) and v
    /// (b, hkv, skv, dv), k and v views with their last dimension contiguous, hq a multiple of hkv. The output is
    /// (b, hq, sq, dv). None where the kernel does not cover the case (more than 16 query rows to a key/value head,
    /// heads wider than 256 or no multiple of 4, an offset or stride no multiple of 4, another dtype). An error where q,
    /// k and v are not all on this device.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_vector(
        &self,
        q_l: &Layout,
        k: &Self,
        k_l: &Layout,
        v: &Self,
        v_l: &Layout,
        scale: f32,
    ) -> Result<Option<Self>> {
        if !Arc::ptr_eq(self.inner(), k.inner()) || !Arc::ptr_eq(self.inner(), v.inner()) {
            crate::bail!("sdpa: q, k and v are on different Vulkan devices")
        }
        if self.dtype != DType::F32 || k.dtype != DType::F32 || v.dtype != DType::F32 {
            return Ok(None);
        }
        let Some(q_off) = contiguous_offset(q_l) else {
            return Ok(None);
        };
        let (&[b, hq, sq, d], &[kb, hkv, skv, kd], &[vb, vh, vs, dv]) =
            (q_l.dims(), k_l.dims(), v_l.dims())
        else {
            return Ok(None);
        };
        if kb != b
            || vb != b
            || vh != hkv
            || vs != skv
            || kd != d
            || hkv == 0
            || !hq.is_multiple_of(hkv)
        {
            return Ok(None);
        }
        let g = hq / hkv * sq;
        let (ks, vstr) = (k_l.stride(), v_l.stride());
        if g == 0
            || g > 16
            || d == 0
            || d > 256
            || dv == 0
            || dv > 256
            || skv == 0
            || ks[3] != 1
            || vstr[3] != 1
        {
            return Ok(None);
        }
        // The kernel moves values four at a time.
        let fours = [
            d,
            dv,
            q_off as usize,
            k_l.start_offset(),
            ks[0],
            ks[1],
            ks[2],
            v_l.start_offset(),
            vstr[0],
            vstr[1],
            vstr[2],
        ];
        if !fours.iter().all(|v| v.is_multiple_of(4)) {
            return Ok(None);
        }
        let fits = |v: usize| u32::try_from(v).is_ok();
        let extent = |l: &Layout| {
            l.start_offset()
                + l.dims()
                    .iter()
                    .zip(l.stride())
                    .map(|(n, s)| n.saturating_sub(1) * s)
                    .sum::<usize>()
        };
        // Chunks of up to 64 keys, of at most 4096 floats of keys or values, halved until the kernel's shared memory
        // (the query rows, a chunk with each key's row padded by 4 floats, the scores) fits the device.
        let (d4, dv4) = (d / 4, dv / 4);
        let shared = |ch: usize| 16 * (g * d4 + ch * (d4.max(dv4) + 1)) + 4 * g * ch;
        let mut ch = 1usize << (4096 / d.max(dv)).min(64).ilog2();
        while ch > 1 && shared(ch) > self.inner().caps.max_shared as usize {
            ch /= 2;
        }
        if shared(ch) > self.inner().caps.max_shared as usize {
            return Ok(None);
        }
        let chunks = skv.div_ceil(ch);
        let parts = b * hkv * chunks * g * (dv + 2);
        if ![
            extent(q_l),
            extent(k_l),
            extent(v_l),
            parts,
            b * hq * sq * dv,
        ]
        .iter()
        .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let inner = self.inner();
        let (Some(split), Some(reduce)) = (
            inner.kernel("sdpa_vec_split_f32"),
            inner.kernel("sdpa_vec_reduce_f32"),
        ) else {
            return Ok(None);
        };
        let heads = b * hkv;
        let Some(grid) = self.device.grid(heads) else {
            return Ok(None);
        };
        if chunks > inner.caps.max_groups_x as usize || hkv > 65535 || b > 65535 {
            return Ok(None);
        }
        let part = self.device.alloc_storage(parts, DType::F32)?;
        let out = self.device.alloc_storage(b * hq * sq * dv, DType::F32)?;
        let push = Push::default()
            .u(d as u32)
            .u(dv as u32)
            .u(skv as u32)
            .u(hkv as u32)
            .u(chunks as u32)
            .f(scale)
            .u(q_off)
            .u(k_l.start_offset() as u32)
            .u(ks[0] as u32)
            .u(ks[1] as u32)
            .u(ks[2] as u32)
            .u(v_l.start_offset() as u32)
            .u(vstr[0] as u32)
            .u(vstr[1] as u32)
            .u(vstr[2] as u32)
            .u(heads as u32);
        let skv4 = ch * (d4.max(dv4) + 1);
        let specs = [ch as u32, g as u32, d4 as u32, dv4 as u32, skv4 as u32];
        inner.dispatch_with(
            split,
            &specs,
            &[&self.buffer, &k.buffer, &v.buffer, &part.buffer],
            &push.0,
            [chunks as u32, hkv as u32, b as u32],
        )?;
        inner.dispatch_with(
            reduce,
            &specs,
            &[&part.buffer, &out.buffer],
            &push.0,
            [grid[0], grid[1], 1],
        )?;
        Ok(Some(out))
    }

    /// candle-nn's `sdpa_prefill`: the attention of a prompt's queries, flash attention's way (no matrix of scores),
    /// `softmax(q k^T * scale) v` in f32 for q (`self`, contiguous, (b, hq, sq, d)), k (b, hkv, skv, d) and v (b, hkv,
    /// skv, dv), k and v views with their last dimension contiguous, hq a multiple of hkv (at most 32 query heads to a
    /// key head, and a count of them that divides 32), query `i` seeing keys `j <= i + diag`. The output is (b, hq, sq,
    /// dv). None where the kernel does not cover the case (heads wider than 256 or no multiple of 16, heads too wide
    /// for a tile of 32 rows in the device's shared memory (256 in 48 KiB), another dtype, a size past 32 bits). An
    /// error where q, k and v are not all on this device.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_prefill(
        &self,
        q_l: &Layout,
        k: &Self,
        k_l: &Layout,
        v: &Self,
        v_l: &Layout,
        scale: f32,
        diag: usize,
    ) -> Result<Option<Self>> {
        if !Arc::ptr_eq(self.inner(), k.inner()) || !Arc::ptr_eq(self.inner(), v.inner()) {
            crate::bail!("sdpa: q, k and v are on different Vulkan devices")
        }
        if self.dtype != DType::F32 || k.dtype != DType::F32 || v.dtype != DType::F32 {
            return Ok(None);
        }
        let Some(q_off) = contiguous_offset(q_l) else {
            return Ok(None);
        };
        let (&[b, hq, sq, d], &[kb, hkv, skv, kd], &[vb, vh, vs, dv]) =
            (q_l.dims(), k_l.dims(), v_l.dims())
        else {
            return Ok(None);
        };
        if kb != b
            || vb != b
            || vh != hkv
            || vs != skv
            || kd != d
            || hkv == 0
            || !hq.is_multiple_of(hkv)
            || sq == 0
            || skv == 0
        {
            return Ok(None);
        }
        let g = hq / hkv;
        let (ks, vstr) = (k_l.stride(), v_l.stride());
        if g > 32 || d == 0 || d > 256 || dv == 0 || dv > 256 || ks[3] != 1 || vstr[3] != 1 {
            return Ok(None);
        }
        let extent = |l: &Layout| {
            l.start_offset()
                + l.dims()
                    .iter()
                    .zip(l.stride())
                    .map(|(n, s)| n.saturating_sub(1) * s)
                    .sum::<usize>()
        };
        let fits = |v: usize| u32::try_from(v).is_ok();
        if ![
            extent(q_l) + 1,
            extent(k_l) + 1,
            extent(v_l) + 1,
            b * hq * sq * dv,
            sq + diag,
        ]
        .iter()
        .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let inner = self.inner();
        let caps = &inner.caps;
        let push = Push::default()
            .u(b as u32)
            .u(hq as u32)
            .u(hkv as u32)
            .u(sq as u32)
            .u(skv as u32)
            .u(diag as u32)
            .f(scale)
            .u(q_off)
            .u(k_l.start_offset() as u32)
            .u(ks[0] as u32)
            .u(ks[1] as u32)
            .u(ks[2] as u32)
            .u(v_l.start_offset() as u32)
            .u(vstr[0] as u32)
            .u(vstr[1] as u32)
            .u(vstr[2] as u32);
        // On cooperative matrices of f16 (16 by 16 by 16) where the device has them, for heads of up to 128 in steps
        // of 16 and up to 8 query heads to a key head: a subgroup a query head of 16 positions, 4 or G subgroups a
        // workgroup, keys 16 at a time (Qwen3-4B's heads, 512 queries, on the RTX 5070 Ti: 0.13 ms against 0.16 at 32
        // keys and 0.19 at 64, and the f32 kernel's 0.35). q is cast to f16 first, with rows to spare past its end for
        // a last tile's loads (their results are not stored).
        if let (Some([16, 16, 16]), Some(kernel)) =
            (caps.coopmat_f16, inner.kernel("sdpa_flash_cm_f32"))
        {
            let nsg = g.max(4);
            let bc = 16usize;
            let sgs = caps.subgroup_size as usize;
            let block = nsg * sgs;
            let per_wg = 16 * (nsg / g);
            let shared = 2 * bc * (d.max(dv) + 8)
                + 6 * nsg * 16 * bc
                + 4 * nsg * 16 * (sgs / 16)
                + 12 * nsg * 16
                + 4 * 256;
            let tiles = sq.div_ceil(per_wg);
            let vec4 = [
                k_l.start_offset(),
                ks[0],
                ks[1],
                ks[2],
                v_l.start_offset(),
                vstr[0],
                vstr[1],
                vstr[2],
            ]
            .iter()
            .all(|v| v.is_multiple_of(4));
            if d.is_multiple_of(16)
                && dv.is_multiple_of(16)
                && d <= 128
                && dv <= 128
                && g <= 8
                && nsg.is_multiple_of(g)
                && (16..=64).contains(&sgs)
                && bc.is_multiple_of(sgs / 16)
                && shared <= caps.max_shared as usize
                && block as u32
                    <= caps
                        .max_workgroup_invocations
                        .min(caps.max_workgroup_size_x)
                && block as u32 <= caps.max_subgroup_workgroup
                && tiles <= caps.max_groups_x as usize
                && hkv <= 65535
                && b <= 65535
                && fits(b * hq * sq * d + per_wg * d)
            {
                let Some(q16) = self.unary_native_into(
                    q_l,
                    0,
                    0.0,
                    0.0,
                    DType::F16,
                    b * hq * sq * d + per_wg * d,
                )?
                else {
                    return Ok(None);
                };
                let mut push = push.clone();
                push.0[7] = 0; // q_off: q16 starts at 0
                let out = self.device.alloc_storage(b * hq * sq * dv, DType::F32)?;
                inner.dispatch_with(
                    kernel,
                    &[
                        block as u32,
                        nsg as u32,
                        bc as u32,
                        d as u32,
                        dv as u32,
                        g as u32,
                        vec4 as u32,
                        sgs as u32,
                    ],
                    &[&q16.buffer, &k.buffer, &v.buffer, &out.buffer],
                    &push.0,
                    [tiles as u32, hkv as u32, b as u32],
                )?;
                return Ok(Some(out));
            }
        }
        let Some(kernel) = inner.kernel("sdpa_flash_f32") else {
            return Ok(None);
        };
        // A workgroup of 128 invocations: rows of queries (G heads of rows / G positions), keys bc at a time; an
        // invocation holds 4 rows by dv / (512 / rows) dims of the output. The largest tiles that fit the device's
        // shared memory.
        let block = 128usize;
        if (block as u32)
            > caps
                .max_workgroup_invocations
                .min(caps.max_workgroup_size_x)
        {
            return Ok(None);
        }
        let shared = |rows: usize, bc: usize| {
            4 * (rows * (d + 1) + bc * (d + 1) + bc * (dv + 1) + rows * bc + 3 * rows)
        };
        // Rows of 32 queries and keys 8 at a time at least: smaller tiles lost to the products and softmax (heads of 256
        // in NVIDIA's 48 KiB of shared memory, 16 rows by 8 keys: a layer of 16 heads over 2, 512 queries after 3584
        // positions on the RTX 5070 Ti, 5.7 ms against 2.8), and the caller takes that path.
        let tile = [(32usize, 16usize), (32, 8)]
            .into_iter()
            .find(|&(rows, bc)| {
                let egs = 4 * block / rows;
                rows.is_multiple_of(g)
                    && dv.is_multiple_of(egs)
                    && dv / egs <= 16
                    && shared(rows, bc) <= caps.max_shared as usize
            });
        let Some((rows, bc)) = tile else {
            return Ok(None);
        };
        let ept = dv / (4 * block / rows);
        let tiles = sq.div_ceil(rows / g);
        if tiles > caps.max_groups_x as usize || hkv > 65535 || b > 65535 {
            return Ok(None);
        }
        let out = self.device.alloc_storage(b * hq * sq * dv, DType::F32)?;
        let specs = [
            block as u32,
            rows as u32,
            bc as u32,
            d as u32,
            dv as u32,
            g as u32,
            ept as u32,
        ];
        inner.dispatch_with(
            kernel,
            &specs,
            &[&self.buffer, &k.buffer, &v.buffer, &out.buffer],
            &push.0,
            [tiles as u32, hkv as u32, b as u32],
        )?;
        Ok(Some(out))
    }

    /// candle-nn's `sigmoid`, `1 / (1 + exp(-x))`, of a tensor of any layout.
    pub fn sigmoid(&self, l: &Layout) -> Result<Option<Self>> {
        if float_kind(self.dtype).is_none() {
            return Ok(None);
        }
        self.unary_native(l, super::OP_SIGMOID, 0., 0., self.dtype)
    }
}
