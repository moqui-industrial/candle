//! Quantized kernels: GGML blocks in device memory, multiplied, dequantized and looked up by the shaders ported from
//! ggml-vulkan (`candle-vulkan-kernels/src/shaders/ggml`).
//!
//! The blocks of a quantized tensor are a `u8` storage of their bytes, as the GGUF file has them. A product of a few
//! rows (at most [`MAT_VEC_MAX_ROWS`], a decode step) runs on ggml's matrix-vector kernels, one variant a type, with
//! ggml's rows per workgroup and workgroup sizes per vendor; more rows (a prompt) on the tiled product, which
//! dequantizes each tile of the weight into shared memory as it loads it, with cooperative matrices of f16 where the
//! device has them. The input is f32 with its rows contiguous (another dtype or layout is cast or copied to that on
//! the device first, and the result cast back to the input's dtype). Experts chosen by id (`indexed_moe_forward`) run on the matrix-vector kernels' id
//! form, every token's choices in one dispatch.

use super::matmul::{coopmat_tile, scalar_tile, Tile};
use super::{MaybeOwned, Push, VulkanDevice, VulkanStorage};
use crate::quantized::GgmlDType;
use crate::{DType, Layout, Result};
use std::sync::Arc;

/// The most rows a product takes the matrix-vector kernels for (ggml's `mul_mat_vec_max_cols`).
pub(crate) const MAT_VEC_MAX_ROWS: usize = 8;
/// The most workgroups one dispatch has along y.
const MAX_GROUPS_Y: usize = 65535;
/// The tiled product's step along K (mul_mm_q.comp's BK): a block of the 32-value types.
const QMM_BK: u32 = 32;

/// For a short Q4_K verification batch, the usual 32-by-32 tile spends at least
/// half its multiplies on padding. Use ggml's narrow KHR tile instead: two
/// subgroups each compute 16 output channels by 16 tokens. The K loop, f16
/// shared operands and f32 accumulators are unchanged.
fn dense_coopmat_tile(
    t: &str,
    tokens: usize,
    regular: Tile,
    usable: impl Fn(&Tile) -> bool,
) -> Option<Tile> {
    if t == "q4_k" && tokens > MAT_VEC_MAX_ROWS && tokens <= 16 && regular.warp == 32 {
        let narrow = Tile {
            block: 2 * regular.warp,
            bm: 32,
            bn: 16,
            wm: 16,
            wn: 16,
            ..regular
        };
        if usable(&narrow) {
            return Some(narrow);
        }
    }
    usable(&regular).then_some(regular)
}

/// The kernels' name for a GGML type with quantized kernels.
pub(crate) fn type_name(dtype: GgmlDType) -> Option<&'static str> {
    Some(match dtype {
        GgmlDType::MXFP4 => "mxfp4",
        GgmlDType::Q2_0 => "q2_0",
        GgmlDType::Q4_0 => "q4_0",
        GgmlDType::Q4_1 => "q4_1",
        GgmlDType::Q5_0 => "q5_0",
        GgmlDType::Q5_1 => "q5_1",
        GgmlDType::Q8_0 => "q8_0",
        GgmlDType::Q2K => "q2_k",
        GgmlDType::Q3K => "q3_k",
        GgmlDType::Q4K => "q4_k",
        GgmlDType::Q5K => "q5_k",
        GgmlDType::Q6K => "q6_k",
        GgmlDType::IQ4NL => "iq4_nl",
        GgmlDType::IQ4XS => "iq4_xs",
        GgmlDType::IQ3S => "iq3_s",
        GgmlDType::IQ3XXS => "iq3_xxs",
        GgmlDType::IQ2S => "iq2_s",
        GgmlDType::IQ2XS => "iq2_xs",
        GgmlDType::IQ2XXS => "iq2_xxs",
        GgmlDType::IQ1S => "iq1_s",
        GgmlDType::IQ1M => "iq1_m",
        _ => return None,
    })
}

/// Whether the device runs the kernels of `dtype`: its blocks are kept on the device only then.
pub(crate) fn supports(device: &VulkanDevice, dtype: GgmlDType) -> bool {
    let Some(t) = type_name(dtype) else {
        return false;
    };
    let inner = &device.inner;
    // The shared-memory forms need nothing past 8- and 16-bit storage and 8- and 16-bit integers; the subgroup and
    // cooperative forms are taken where the device has them.
    ["qmv", "qmv_id", "qrows", "qmm"]
        .iter()
        .all(|k| inner.kernel(&format!("{k}_{t}")).is_some())
}

/// The matrix-vector kernels' rows per workgroup, by type and vendor (ggml's rm_stdq, rm_kq and rm_iq).
fn mat_vec_rows(vendor_id: u32, dtype: GgmlDType) -> u32 {
    let (rm_stdq, rm_kq) = match vendor_id {
        // AMD: ggml's GCN numbers; its RDNA ones are NVIDIA's.
        0x1002 => (2, 4),
        0x8086 => (2, 2),
        _ => (1, 2),
    };
    match dtype {
        GgmlDType::Q8_0 => rm_stdq,
        GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 => 2 * rm_stdq,
        // ggml's rm_iq.
        GgmlDType::IQ4NL
        | GgmlDType::IQ4XS
        | GgmlDType::IQ3S
        | GgmlDType::IQ3XXS
        | GgmlDType::IQ2S
        | GgmlDType::IQ2XS
        | GgmlDType::IQ2XXS
        | GgmlDType::IQ1S
        | GgmlDType::IQ1M => 2 * rm_kq,
        _ => rm_kq,
    }
}

/// The matrix-vector kernels' workgroup size: a subgroup, or four where the matrix has few rows of many values (ggml's
/// DMMV_WG_SIZE_LARGE, on NVIDIA and Intel), at least 16 for the types that take 16 invocations a block.
fn mat_vec_block(vendor_id: u32, subgroup: u32, dtype: GgmlDType, rows: usize, k: usize) -> u32 {
    let sixteen = !matches!(
        dtype,
        GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0
    );
    let sg = if sixteen { subgroup.max(16) } else { subgroup };
    let large = matches!(vendor_id, 0x10de | 0x8086)
        && if dtype == GgmlDType::Q6K {
            rows < 4096 && k >= 1024
        } else {
            rows <= 8192 && k >= 1024
        };
    if large {
        sg * 4
    } else {
        sg
    }
}

impl VulkanDevice {
    /// A storage of `count` elements of `dtype` from their bytes (a `u8` storage of a quantized tensor's blocks).
    pub(crate) fn storage_from_bytes(
        &self,
        bytes: &[u8],
        count: usize,
        dtype: DType,
    ) -> Result<VulkanStorage> {
        self.upload_new(bytes, count, dtype)
    }
}

impl VulkanStorage {
    /// The storage's bytes, read to the host.
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>> {
        self.inner().download(&self.buffer, 0, self.byte_len())
    }

    /// The storage as f32 under a contiguous layout whose start is a multiple of 4 elements (the kernels' vec4 loads):
    /// itself, or a cast or copy. With the start offset.
    fn as_f32_rows(&self, layout: &Layout) -> Result<Option<(MaybeOwned<'_>, usize)>> {
        if self.dtype == DType::F32
            && layout.is_contiguous()
            && layout.start_offset().is_multiple_of(4)
        {
            return Ok(Some((MaybeOwned::Borrowed(self), layout.start_offset())));
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Ok(None);
        }
        use crate::backend::BackendStorage;
        Ok(Some((
            MaybeOwned::Owned(self.to_dtype(layout, DType::F32)?),
            0,
        )))
    }

    /// `x @ w.T` for the quantized `w` (`self`: blocks of `dtype`, `n` rows of `k`) and `x` (rows of `k`, any layout):
    /// rows of `n`, in `x`'s dtype. None where no kernel covers it.
    pub(crate) fn qmatmul(
        &self,
        dtype: GgmlDType,
        (n, k): (usize, usize),
        x: &Self,
        x_l: &Layout,
        q8_single_rows: bool,
    ) -> Result<Option<Self>> {
        let Some(t) = type_name(dtype) else {
            return Ok(None);
        };
        // A strided x is made contiguous on the device (as_f32_rows).
        if k == 0 || !k.is_multiple_of(dtype.block_size()) {
            return Ok(None);
        }
        let m = x_l.shape().elem_count() / k;
        let fits = |v: usize| u32::try_from(v).is_ok();
        if ![m * n, m * k, n * k, x_l.start_offset() + m * k]
            .iter()
            .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let Some((xf, x_off)) = x.as_f32_rows(x_l)? else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(m * n, DType::F32)?;
        if m == 0 || n == 0 {
            return Ok(Some(out));
        }
        let done = if m <= MAT_VEC_MAX_ROWS {
            self.qmat_vec(dtype, t, (m, n, k), &xf, x_off, &out, None, q8_single_rows)?
        } else {
            self.qmat_mat(t, (m, n, k), &xf, x_off, &out)?
        };
        if !done {
            return Ok(None);
        }
        if x.dtype == DType::F32 {
            return Ok(Some(out));
        }
        use crate::backend::BackendStorage;
        Ok(Some(out.to_dtype(&Layout::contiguous((m, n)), x.dtype)?))
    }

    /// `x @ w.T + r` for the quantized `w` (`self`: blocks of `dtype`, `n` rows of `k`), `x` (at most
    /// [`MAT_VEC_MAX_ROWS`] rows of `k`, any layout) and `r` (f32, contiguous, x's rows of `n`) in one dispatch: the
    /// residual added as the product is stored (ggml's MUL_MAT_ADD), f32. None where it has no kernel for the case.
    pub(crate) fn qmatmul_add(
        &self,
        dtype: GgmlDType,
        (n, k): (usize, usize),
        x: &Self,
        x_l: &Layout,
        r: &Self,
        r_l: &Layout,
    ) -> Result<Option<Self>> {
        let Some(t) = type_name(dtype) else {
            return Ok(None);
        };
        if k == 0 || !k.is_multiple_of(dtype.block_size()) || n == 0 {
            return Ok(None);
        }
        let m = x_l.shape().elem_count() / k;
        let Some(r_off) = r_l.contiguous_offsets().map(|(o, _)| o) else {
            return Ok(None);
        };
        if m == 0
            || m > MAT_VEC_MAX_ROWS
            || r.dtype != DType::F32
            || r_l.shape().elem_count() != m * n
            || ![
                m * n,
                m * k,
                n * k,
                x_l.start_offset() + m * k,
                r_off + m * n,
            ]
            .iter()
            .all(|v| u32::try_from(*v).is_ok())
        {
            return Ok(None);
        }
        let Some((xf, x_off)) = x.as_f32_rows(x_l)? else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(m * n, DType::F32)?;
        if !self.qmat_vec(
            dtype,
            t,
            (m, n, k),
            &xf,
            x_off,
            &out,
            Some((r, r_off)),
            false,
        )? {
            return Ok(None);
        }
        Ok(Some(out))
    }

    /// ggml's mul_mat_vec: `m` rows of x (at most [`MAT_VEC_MAX_ROWS`]) against every row of the weight, with the
    /// residual `add` (its storage and offset, laid out as the result) added where given.
    #[allow(clippy::too_many_arguments)]
    fn qmat_vec(
        &self,
        dtype: GgmlDType,
        t: &str,
        (m, n, k): (usize, usize, usize),
        x: &Self,
        x_off: usize,
        out: &Self,
        add: Option<(&Self, usize)>,
        q8_single_rows: bool,
    ) -> Result<bool> {
        let inner = self.inner();
        let caps = &inner.caps;
        let block = mat_vec_block(inner.info.vendor_id, caps.subgroup_size, dtype, n, k);
        let fused = if add.is_some() { "_add" } else { "" };
        let kernel = match inner.kernel(&format!("qmv_sg{fused}_{t}")) {
            Some(kn)
                if block.is_multiple_of(caps.subgroup_size)
                    && block <= caps.max_subgroup_workgroup =>
            {
                kn
            }
            _ => match inner.kernel(&format!("qmv{fused}_{t}")) {
                Some(kn) => kn,
                None => return Ok(false),
            },
        };
        // Distribute the final sums across lanes without changing their order.
        // The specialized kernel expects one or four full 32-lane subgroups.
        let kernel = if t == "q4_k"
            && (2..=MAT_VEC_MAX_ROWS).contains(&m)
            && add.is_none()
            && caps.subgroup_size == 32
            && matches!(block, 32 | 128)
            && block <= caps.max_subgroup_workgroup
            && caps.subgroup_arithmetic
        {
            inner.kernel("qmv_sg_mrow_q4_k").unwrap_or(kernel)
        } else {
            kernel
        };
        let rows = mat_vec_rows(inner.info.vendor_id, dtype);
        // Keep the existing reduction tree and the order of each lane's dot
        // product. The packed kernels share input loads across eight outputs.
        // Partial workgroups still use the original bounded loads.
        let (kernel, rows) = if m == 1
            && inner.info.vendor_id == 0x10de
            && matches!(t, "iq3_s" | "iq3_xxs" | "iq2_s")
            && k >= 4096
            && n >= 512
            && n.is_multiple_of(8)
            && caps.subgroup_size == 32
            && matches!(block, 32 | 128)
            && block <= caps.max_subgroup_workgroup
            && caps.subgroup_arithmetic
        {
            let form = if block == 32 { "single" } else { "packed" };
            inner
                .kernel(&format!("qmv_sg_{form}{fused}_{t}"))
                .map_or((kernel, rows), |fast| (fast, 8))
        } else {
            (kernel, rows)
        };
        // The shader specializes on the number of columns. Multi-column
        // code can contract different floating point operations. Dispatch
        // independent vectors along Y with a zero weight stride so every
        // workgroup reads the same matrix in a single launch.
        let single = q8_single_rows && dtype == GgmlDType::Q8_0 && m > 1;
        let (gx, gz) = mat_vec_grid(n, rows, caps.max_groups_x as usize);
        let push = Push::default()
            .u(k as u32) // ncols
            .u(k as u32) // stride_a
            .u(k as u32) // stride_b
            .u(n as u32) // stride_d
            .u(if single { 0 } else { (n * k) as u32 }) // batch_stride_a
            .u(k as u32) // batch_stride_b: the next row of x
            .u(n as u32) // batch_stride_d: the next row of the result
            .u(x_off as u32)
            .u(0) // base_work_group_y
            .u(1) // ne02
            .u(1) // ne12
            .u(1) // broadcast2
            .u(1); // broadcast3
        match add {
            Some((r, r_off)) => inner.dispatch_with(
                kernel,
                &[block, rows, m as u32],
                &[&self.buffer, &x.buffer, &r.buffer, &out.buffer],
                &push.u(r_off as u32).0,
                [gx, 1, gz],
            )?,
            None => inner.dispatch_with(
                kernel,
                &[block, rows, if single { 1 } else { m as u32 }],
                &[&self.buffer, &x.buffer, &out.buffer],
                &push.0,
                [gx, if single { m as u32 } else { 1 }, gz],
            )?,
        }
        Ok(true)
    }

    /// The tiled product of `m` rows of x by the weight's `n` rows, the weight dequantized tile by tile.
    fn qmat_mat(
        &self,
        t: &str,
        (m, n, k): (usize, usize, usize),
        x: &Self,
        x_off: usize,
        out: &Self,
    ) -> Result<bool> {
        if self.qmat_mat_cm2(t, (m, n, k), x, x_off, out)? {
            return Ok(true);
        }
        let inner = self.inner();
        let caps = &inner.caps;
        let usable = |tile: &Tile, coopmat: bool| {
            tile.is_valid(coopmat)
                && tile.shared_bytes(coopmat) + table_bytes(t) <= caps.max_shared
                && tile.block <= caps.max_workgroup_invocations
                && tile.block <= caps.max_workgroup_size_x
                && (!coopmat || tile.block <= caps.max_subgroup_workgroup)
        };
        let with_bk = |mut tile: Tile| {
            tile.bk = QMM_BK;
            tile
        };
        let cooperative = caps.coopmat_f16.and_then(|shape| {
            let kernel = inner.kernel(&format!("qmm_cm_{t}"))?;
            let regular = with_bk(coopmat_tile(shape, caps.subgroup_size, n, m, 1));
            let tile = dense_coopmat_tile(t, m, regular, |tile| usable(tile, true))?;
            // Prefetch whole scale groups while multiplying the previous tile.
            // For draft verification use exactly 16 columns and spend shared memory on K.
            let packed = matches!(
                t,
                "iq3_s" | "iq3_xxs" | "iq2_s" | "iq2_xs" | "iq2_xxs" | "q2_k" | "q3_k"
            );
            let verify = m == 16
                && (packed || matches!(t, "q8_0" | "iq4_xs" | "iq1_m" | "iq1_s" | "q2_0" | "q6_k"));
            // Prompt kernels read and store full tiles without bounds checks.
            let prompt = packed && m.is_multiple_of(128);
            if inner.info.vendor_id == 0x10de
                && tile.warp == 32
                && shape == [16, 16, 16]
                && k >= 4096
                && n >= 256
                && (verify || prompt)
            {
                let (form, fast) = if verify {
                    (
                        "verify",
                        Tile {
                            block: 128,
                            bm: 64,
                            bn: 16,
                            bk: 128,
                            wm: 16,
                            wn: 16,
                            ..tile
                        },
                    )
                } else {
                    // A single 128-token pipeline stage can leave much of the GPU
                    // idle. Split both axes when there are fewer than two waves.
                    // For longer prompts, narrow the weight panel on deep down
                    // projections. IQ2_S measured better with the wider panel.
                    let groups = (m / 128) * (n / 128);
                    let (bm, bn) = if m == 128 && groups < 2 * caps.shader_cores as usize {
                        (64, 64)
                    } else if m >= 256 && n >= 4096 && k / 2 > n && t != "iq2_s" {
                        (64, 128)
                    } else {
                        (128, 128)
                    };
                    (
                        "prompt",
                        Tile {
                            block: 2 * bm,
                            bm,
                            bn,
                            bk: 32,
                            wm: 32,
                            wn: bn / 2,
                            ..tile
                        },
                    )
                };
                if n.is_multiple_of(fast.bm as usize)
                    && k.is_multiple_of(fast.bk as usize)
                    && usable(&fast, true)
                {
                    if let Some(kernel) = inner.kernel(&format!("qmm_cm_{form}_{t}")) {
                        return Some((kernel, fast));
                    }
                }
            }
            if t == "q8_0"
                && n >= 256
                && m >= 128
                && inner.info.vendor_id == 0x10de
                && tile.warp == 32
                && shape == [16, 16, 16]
            {
                // With a long K and few outputs, a 64x64 tile leaves most
                // SMs idle. Use more workgroups and four Q8 blocks per trip
                // through the barriers. Keep bounded stores for partial tiles.
                let blocks = n.div_ceil(64) * m.div_ceil(64);
                if k >= 2048
                    && k.is_multiple_of(128)
                    && n <= 512
                    && blocks <= caps.shader_cores as usize
                {
                    let deep = Tile {
                        bm: 32,
                        bn: 32,
                        bk: 128,
                        wm: 16,
                        wn: 16,
                        ..tile
                    };
                    if usable(&deep, true) {
                        if let Some(kernel) = inner.kernel("qmm_cm_deep_q8_0") {
                            return Some((kernel, deep));
                        }
                    }
                }
                // Only full tiles may store the cooperative matrices directly.
                if m.is_multiple_of(tile.bn as usize) && n.is_multiple_of(tile.bm as usize) {
                    if let Some(fast) = inner.kernel("qmm_cm_full_q8_0") {
                        return Some((fast, tile));
                    }
                }
            }
            // As for Q4_K below, prefetch each 64-column pair. Q5_K also
            // reuses each word of high bits over the whole 256-column block.
            if t == "q5_k"
                && inner.info.vendor_id == 0x10de
                && tile.warp == 32
                && shape == [16, 16, 16]
                && k >= 2048
                && n >= 1024
                && m >= 128
                && n.is_multiple_of(128)
                && m.is_multiple_of(128)
            {
                // Four subgroups per tile. Halve one dimension at a time
                // until there is at least one workgroup per SM.
                let groups = (n / 128) * (m / 128);
                let cores = caps.shader_cores as usize;
                let bm = if groups <= cores { 64 } else { 128 };
                let bn = if 2 * groups <= cores { 64 } else { 128 };
                let paired = Tile {
                    bm,
                    bn,
                    bk: 64,
                    wm: bm / 2,
                    wn: bn / 2,
                    ..tile
                };
                // The two input tiles and the eight scale/min pairs per row.
                let scratch = (bm + bn) * (paired.bk + 8) * 2 + bm * 8 * 8;
                if usable(&paired, true) && caps.max_shared >= scratch {
                    if let Some(fast) = inner.kernel("qmm_pair_prefetch_q5_k") {
                        return Some((fast, paired));
                    }
                }
            }
            // Load each Q4_K header and packed word once for two 32-column
            // groups. Keep the small tile for devices short on shared memory.
            if t == "q4_k" && k >= 4096 && tile.warp == 32 && shape == [16, 16, 16] {
                let paired = Tile { bk: 64, ..tile };
                let full = m.is_multiple_of(tile.bn as usize) && n.is_multiple_of(tile.bm as usize);
                // Four K steps share the eight scale/min pairs for each row.
                // The direct store needs no output staging, only A and B tiles.
                let scratch = (paired.bm + paired.bn) * (paired.bk + 8) * 2 + paired.bm * 8 * 8;
                if full
                    && m >= 128
                    && n >= 1024
                    && caps.max_shared >= scratch
                    && (paired.bm * 8).is_multiple_of(paired.block)
                    && usable(&paired, true)
                {
                    if let Some(fast) = inner.kernel("qmm_pair_prefetch_q4_k") {
                        return Some((fast, paired));
                    }
                }
                let name = if full {
                    "qmm_pair_full_q4_k"
                } else {
                    "qmm_pair_q4_k"
                };
                if let Some(fast) = inner.kernel(name).filter(|_| usable(&paired, true)) {
                    return Some((fast, paired));
                }
            }
            Some((kernel, tile))
        });
        let (kernel, tile) = match cooperative {
            Some(c) => c,
            None => {
                let Some(kernel) = inner.kernel(&format!("qmm_{t}")) else {
                    return Ok(false);
                };
                let tile = with_bk(scalar_tile(inner.info.vendor_id, n, m));
                if !usable(&tile, false) {
                    return Ok(false);
                }
                (kernel, tile)
            }
        };
        let gx = n.div_ceil(tile.bm as usize);
        let gy = m.div_ceil(tile.bn as usize);
        if gx > caps.max_groups_x as usize || gy > MAX_GROUPS_Y {
            return Ok(false);
        }
        // The kernel reads x 16 bytes at a time (as_f32_rows starts it at a multiple of 4; K is whole blocks).
        debug_assert!(x_off.is_multiple_of(4) && k.is_multiple_of(4));
        let specs = [
            tile.block,
            tile.bm,
            tile.bn,
            tile.bk,
            tile.wm,
            tile.wn,
            tile.wmiter,
            tile.tm,
            tile.tn,
            tile.tk,
            tile.warp,
        ];
        let push = Push::default()
            .u(n as u32)
            .u(m as u32)
            .u(k as u32)
            .u(x_off as u32)
            .u(k as u32);
        inner.dispatch_with(
            kernel,
            &specs,
            &[&self.buffer, &x.buffer, &out.buffer],
            &push.0,
            [gx as u32, gy as u32, 1],
        )?;
        Ok(true)
    }

    /// [`Self::qmat_mat`] on NVIDIA's workgroup-scope cooperative matrices (ggml's mul_mm_cm2), x cast to f16 first,
    /// for the K-quants with K under [`CM2_MAX_K`]: false otherwise, or where the device or the build has no such
    /// kernel. On the RTX 5070 Ti, with a 512-token prompt of Qwen3-4B's shapes, this kernel's f16 accumulator beat the
    /// KHR kernel's f32 one by 10% to 25% there (Q4_K 4096 by 2560 in 107-119 us against 131-148, 9728 by 2560 in
    /// 275-319 against 308-348, Q6_K 1024 by 2560 in 45-59 against 62-66); it ran level or slower at a K of 4096 and
    /// more (2560 by 9728 in 363 against 317), and on the 32-value types (Q8_0 2560 by 2560 in 94 against 81).
    fn qmat_mat_cm2(
        &self,
        t: &str,
        (m, n, k): (usize, usize, usize),
        x: &Self,
        x_off: usize,
        out: &Self,
    ) -> Result<bool> {
        let inner = self.inner();
        let caps = &inner.caps;
        if !cm2_on(caps) || k >= CM2_MAX_K || !t.ends_with("_k") {
            return Ok(false);
        }
        let Some(kernel) = inner.kernel(&format!("qmm_cm2_{t}")) else {
            return Ok(false);
        };
        let tile = cm2_tile(n, m, caps.shader_cores);
        let gx = n.div_ceil(tile.bm as usize);
        let gy = m.div_ceil(tile.bn as usize);
        // x as f16 rows, as many as whole tiles of BN, so that every tile takes the kernel's fast path: the rows past
        // m are not written, and reach only columns of the result that are not stored.
        let padded = gy * tile.bn as usize;
        if gx > caps.max_groups_x as usize
            || gy > MAX_GROUPS_Y
            || u32::try_from(padded * k).is_err()
            || !cm2_fits(caps, &tile, t, false)
        {
            return Ok(false);
        }
        let Some(x16) = x.unary_native_into(
            &Layout::contiguous_with_offset((m, k), x_off),
            0,
            0.0,
            0.0,
            DType::F16,
            padded * k,
        )?
        else {
            return Ok(false);
        };
        let push = Push::default()
            .u(n as u32) // M: the weight's rows
            .u(m as u32) // N: x's rows
            .u(k as u32)
            .u(0) // b_off
            .u(k as u32) // stride_b
            .u(n as u32) // stride_d
            .u(padded as u32);
        inner.dispatch_with(
            kernel,
            &tile.specs(),
            &[&self.buffer, &x16.buffer, &out.buffer],
            &push.0,
            [gx as u32, gy as u32, 1],
        )?;
        Ok(true)
    }

    /// Rows of the quantized matrix (`self`: blocks of `dtype`, `rows_a` rows of `cols`) dequantized to f32: those
    /// `ids` names (u32, contiguous from `ids_off`, `count` of them), or with no ids the first `count` in order. An id
    /// of `rows_a` or more gives a row of zeros. None where no kernel covers it.
    pub(crate) fn qrows(
        &self,
        dtype: GgmlDType,
        (rows_a, cols): (usize, usize),
        ids: Option<(&Self, usize)>,
        count: usize,
    ) -> Result<Option<Self>> {
        let Some(t) = type_name(dtype) else {
            return Ok(None);
        };
        let inner = self.inner();
        let Some(kernel) = inner.kernel(&format!("qrows_{t}")) else {
            return Ok(None);
        };
        if !cols.is_multiple_of(dtype.block_size())
            || u32::try_from(rows_a * cols).is_err()
            || u32::try_from(count * cols).is_err()
        {
            return Ok(None);
        }
        let out = self.device.alloc_storage(count * cols, DType::F32)?;
        // Each invocation writes two values; a workgroup is 256 invocations.
        let gx = cols.div_ceil(512);
        if count == 0 || gx == 0 {
            return Ok(Some(out));
        }
        if gx > inner.caps.max_groups_x as usize {
            return Ok(None);
        }
        // With no ids, the ids binding is any buffer: it is not read.
        let (ids_buf, ids_off) = match ids {
            Some((s, off)) => (&s.buffer, off),
            None => (&self.buffer, 0),
        };
        let mut base = 0;
        while base < count {
            let chunk = (count - base).min(MAX_GROUPS_Y);
            let push = Push::default()
                .u(cols as u32)
                .u(rows_a as u32)
                .u(ids_off as u32)
                .u(ids.is_some() as u32)
                .u(base as u32);
            inner.dispatch_with(
                kernel,
                &[],
                &[&self.buffer, ids_buf, &out.buffer],
                &push.0,
                [gx as u32, chunk as u32, 1],
            )?;
            base += chunk;
        }
        Ok(Some(out))
    }

    /// The experts' products of a prompt (`moe_mmq_forward`), each expert's rows read once for a tile of the pairs that
    /// chose it, on the tiled kernel (cooperative matrices where the device has them): the quantized `self` is
    /// `experts` matrices of `n` rows of `k`, `x` rows of `k` (a token's, or with `per_choice` a pair's), the routing
    /// grouped by `groups`. The result is `(tokens * topk, n)` f32. None where no kernel covers it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmoe_mm(
        &self,
        dtype: GgmlDType,
        (experts, n, k): (usize, usize, usize),
        x: &Self,
        x_l: &Layout,
        groups: &MoeTiles,
        per_choice: bool,
    ) -> Result<Option<Self>> {
        if !Arc::ptr_eq(self.inner(), x.inner()) || !Arc::ptr_eq(self.inner(), groups.tiles.inner())
        {
            crate::bail!(
                "moe_mmq_forward: the weights, x and the routing are on different Vulkan devices"
            )
        }
        let Some(t) = type_name(dtype) else {
            return Ok(None);
        };
        let pairs = groups.tokens * groups.topk;
        let x_rows = if per_choice { pairs } else { groups.tokens };
        if k == 0
            || groups.experts != experts
            || !k.is_multiple_of(dtype.block_size())
            || x_l.shape().elem_count() != x_rows * k
            || u32::try_from(experts * n * k).is_err()
            || u32::try_from(pairs * n).is_err()
            || u32::try_from(x_rows * k + x_l.start_offset()).is_err()
        {
            return Ok(None);
        }
        let inner = self.inner();
        let caps = &inner.caps;
        if let Some(out) = self.qmoe_mm_cm2(t, (n, k), x, x_l, groups, per_choice)? {
            return Ok(Some(out));
        }
        let usable = |tile: &Tile, coopmat: bool| {
            tile.is_valid(coopmat)
                && tile.shared_bytes(coopmat) + table_bytes(t) <= caps.max_shared
                && tile.block <= caps.max_workgroup_invocations
                && tile.block <= caps.max_workgroup_size_x
                && (!coopmat || tile.block <= caps.max_subgroup_workgroup)
        };
        let with_bk = |mut tile: Tile| {
            tile.bk = QMM_BK;
            tile
        };
        // The small tiles, MOE_TILE_COLS wide: a prompt's pairs come a few tens to an expert (512 tokens' 8 choices of
        // 256 experts, 16 on average).
        let cooperative = caps
            .coopmat_f16
            .and_then(|shape| {
                let regular = with_bk(coopmat_tile(shape, caps.subgroup_size, n, MOE_TILE_COLS, 1));
                // Qwen4 and NemoChonk route a prompt across many experts. Eight subgroups
                // reuse the same 32 routed input rows across 128 output rows,
                // staging 64 weights per row per K step.
                let wide_three_bit = t == "iq3_s"
                    || (matches!(t, "iq3_xxs" | "q3_k") && inner.info.vendor_id == 0x10de);
                if wide_three_bit && n >= 128 && regular.warp == 32 && shape == [16, 16, 16] {
                    let wide = Tile {
                        block: 256,
                        bm: 128,
                        bn: 32,
                        bk: 64,
                        wm: 16,
                        // active_column tests the two halves of one 32-pair warp tile.
                        wn: 32,
                        ..regular
                    };
                    if usable(&wide, true) {
                        if let Some(kernel) = inner.kernel(&format!("qmm_id_wide_{t}")) {
                            return Some((kernel, wide));
                        }
                    }
                }
                let kernel = inner.kernel(&format!("qmm_id_cm_{t}"))?;
                // The smaller IQ formats share their grid across four
                // subgroups instead of reloading it for every subgroup.
                if inner.info.vendor_id == 0x10de
                    && regular.warp == 32
                    && shape == [16, 16, 16]
                    && n >= 128
                    && matches!(t, "iq3_xxs" | "iq2_s" | "iq2_xxs" | "iq2_xs" | "iq1_m")
                {
                    let rows = if t == "iq3_xxs" { 64 } else { 128 };
                    let grouped = Tile {
                        block: 128,
                        bm: rows,
                        wm: rows / 4,
                        ..regular
                    };
                    if usable(&grouped, true) {
                        return Some((kernel, grouped));
                    }
                }
                Some((kernel, regular))
            })
            .filter(|(_, tile)| usable(tile, true));
        let (kernel, tile) = match cooperative {
            Some(c) => c,
            None => {
                let Some(kernel) = inner.kernel(&format!("qmm_id_{t}")) else {
                    return Ok(None);
                };
                let tile = with_bk(scalar_tile(inner.info.vendor_id, n, MOE_TILE_COLS));
                if !usable(&tile, false) {
                    return Ok(None);
                }
                (kernel, tile)
            }
        };
        if caps.max_bindings < 5 || tile.bn as usize != MOE_TILE_COLS {
            return Ok(None);
        }
        let ntiles = groups.ntiles;
        let gx = n.div_ceil(tile.bm as usize);
        if gx > caps.max_groups_x as usize || ntiles > MAX_GROUPS_Y {
            return Ok(None);
        }
        let Some((xf, x_off)) = x.as_f32_rows(x_l)? else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(pairs * n, DType::F32)?;
        if ntiles == 0 || n == 0 {
            return Ok(Some(out));
        }
        let rows = if per_choice {
            &groups.rows_choice
        } else {
            &groups.rows_token
        };
        let specs = [
            tile.block,
            tile.bm,
            tile.bn,
            tile.bk,
            tile.wm,
            tile.wn,
            tile.wmiter,
            tile.tm,
            tile.tn,
            tile.tk,
            tile.warp,
        ];
        let push = Push::default()
            .u(n as u32)
            .u(pairs as u32)
            .u(k as u32)
            .u(x_off as u32)
            .u(k as u32);
        inner.dispatch_with(
            kernel,
            &specs,
            &[
                &self.buffer,
                &xf.buffer,
                &out.buffer,
                &groups.tiles.buffer,
                &rows.buffer,
            ],
            &push.0,
            [gx as u32, ntiles as u32, 1],
        )?;
        Ok(Some(out))
    }

    /// [`Self::qmoe_mm`] on NVIDIA's workgroup-scope cooperative matrices (ggml's mul_mm_cm2's id form), x cast to f16
    /// first: None where the device or the build has no such kernel. The checks of `qmoe_mm` are made.
    fn qmoe_mm_cm2(
        &self,
        t: &str,
        (n, k): (usize, usize),
        x: &Self,
        x_l: &Layout,
        groups: &MoeTiles,
        per_choice: bool,
    ) -> Result<Option<Self>> {
        let inner = self.inner();
        let caps = &inner.caps;
        if !cm2_on(caps) || caps.max_bindings < 5 {
            return Ok(None);
        }
        let Some(kernel) = inner.kernel(&format!("qmm_id_cm2_{t}")) else {
            return Ok(None);
        };
        let tile = Cm2Tile {
            bm: 128,
            bn: MOE_TILE_COLS as u32,
            bk: 32,
            smaller: false,
        };
        let pairs = groups.tokens * groups.topk;
        let ntiles = groups.ntiles;
        let gx = n.div_ceil(tile.bm as usize);
        if gx > caps.max_groups_x as usize
            || ntiles > MAX_GROUPS_Y
            || !cm2_fits(caps, &tile, t, true)
        {
            return Ok(None);
        }
        let out = self.device.alloc_storage(pairs * n, DType::F32)?;
        if ntiles == 0 || n == 0 {
            return Ok(Some(out));
        }
        use crate::backend::BackendStorage;
        let x16 = x.to_dtype(x_l, DType::F16)?;
        let rows = if per_choice {
            &groups.rows_choice
        } else {
            &groups.rows_token
        };
        let push = Push::default()
            .u(n as u32) // M: an expert's rows
            .u(pairs as u32) // N
            .u(k as u32)
            .u(0) // b_off
            .u(k as u32) // stride_b
            .u(n as u32) // stride_d
            .u(0); // padded_n: B's rows come by the tiles' map
        inner.dispatch_with(
            kernel,
            &tile.specs(),
            &[
                &self.buffer,
                &x16.buffer,
                &out.buffer,
                &groups.tiles.buffer,
                &rows.buffer,
            ],
            &push.0,
            [gx as u32, ntiles as u32, 1],
        )?;
        Ok(Some(out))
    }

    /// The experts' products (`indexed_moe_forward`): the quantized `self` is `experts` matrices of `n` rows of `k`;
    /// `x` is `(tokens, x_rows, k)` (`x_rows` 1, or one row per choice), `ids` `(tokens, topk)` u32. The result is
    /// `(tokens, topk, n)` in x's dtype; a choice of an expert past the last gives a row of zeros. None where no
    /// kernel covers it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmoe(
        &self,
        dtype: GgmlDType,
        (experts, n, k): (usize, usize, usize),
        x: &Self,
        x_l: &Layout,
        (tokens, x_rows): (usize, usize),
        ids: &Self,
        ids_l: &Layout,
        topk: usize,
    ) -> Result<Option<Self>> {
        let Some(t) = type_name(dtype) else {
            return Ok(None);
        };
        if !ids_l.is_contiguous()
            || ids.dtype != DType::U32
            || !k.is_multiple_of(dtype.block_size())
            || !(x_rows == 1 || x_rows == topk)
        {
            return Ok(None);
        }
        let fits = |v: usize| u32::try_from(v).is_ok();
        if ![
            experts * n * k,
            tokens * topk * n,
            tokens * x_rows * k + x_l.start_offset(),
        ]
        .iter()
        .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let inner = self.inner();
        let caps = &inner.caps;
        let block = mat_vec_block(inner.info.vendor_id, caps.subgroup_size, dtype, n, k);
        let kernel = match inner.kernel(&format!("qmv_id_sg_{t}")) {
            Some(kn)
                if block.is_multiple_of(caps.subgroup_size)
                    && block <= caps.max_subgroup_workgroup =>
            {
                kn
            }
            _ => match inner.kernel(&format!("qmv_id_{t}")) {
                Some(kn) => kn,
                None => return Ok(None),
            },
        };
        let Some((xf, x_off)) = x.as_f32_rows(x_l)? else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(tokens * topk * n, DType::F32)?;
        if tokens * topk * n == 0 {
            return Ok(Some(out));
        }
        let rows = mat_vec_rows(inner.info.vendor_id, dtype);
        // IQ1_M's 768-wide up projection can share the 4 KiB codebook across
        // four independent subgroups. Each still computes the same four rows.
        // At width 4096 all four subgroups cooperate on each set of four rows.
        let (kernel, block, tile) = if dtype == GgmlDType::IQ1M
            && matches!((k, block), (768, 32) | (4096, 128))
            && n.is_multiple_of(16)
            && inner.info.vendor_id == 0x10de
            && caps.subgroup_size == 32
            && caps.max_subgroup_workgroup >= 128
            && caps.subgroup_arithmetic
        {
            let name = if k == 768 {
                "qmv_id_sg_up_iq1_m"
            } else {
                "qmv_id_sg_down_iq1_m"
            };
            inner.kernel(name).map_or((kernel, block, rows), |fast| {
                (fast, 128, if k == 768 { 4 * rows } else { rows })
            })
        } else {
            (kernel, block, rows)
        };
        let (gx, gz) = mat_vec_grid(n, tile, caps.max_groups_x as usize);
        let total = tokens * topk;
        let mut base = 0;
        while base < total {
            let chunk = (total - base).min(MAX_GROUPS_Y);
            let push = Push::default()
                .u(k as u32) // ncols
                .u(k as u32) // stride_a
                .u(k as u32) // stride_b: the next row of a token's x
                .u(n as u32) // stride_d: the next choice's row of the result
                .u((n * k) as u32) // batch_stride_a: the next expert
                .u((x_rows * k) as u32) // batch_stride_b: the next token's x
                .u((topk * n) as u32) // batch_stride_d: the next token's result
                .u(x_off as u32)
                .u(topk as u32) // nei0
                .u(x_rows as u32) // ne11
                .u(topk as u32) // nbi1: the next token's ids
                .u(experts as u32)
                .u(ids_l.start_offset() as u32)
                .u(base as u32);
            inner.dispatch_with(
                kernel,
                &[block, rows, 1],
                &[&self.buffer, &xf.buffer, &ids.buffer, &out.buffer],
                &push.0,
                [gx, chunk as u32, gz],
            )?;
            base += chunk;
        }
        if x.dtype == DType::F32 {
            return Ok(Some(out));
        }
        use crate::backend::BackendStorage;
        Ok(Some(out.to_dtype(
            &Layout::contiguous((tokens * topk, n)),
            x.dtype,
        )?))
    }
}

/// The (token, choice) pairs of a routing grouped by the expert they chose, for [`VulkanStorage::qmoe_mm`]: tiles of
/// up to `cols` of an expert's pairs, `(expert, first pair, pairs, 0)`, and each pair in that order's input row and
/// output row (the pair, `token * topk + choice`). The input row is the pair's (`per_choice`) or its token's. None where
/// an id names no expert.
/// The columns of a tile of the experts' grouped product: the pairs of one expert it takes at most.
const MOE_TILE_COLS: usize = 32;

/// A tile of mul_mm_cm2.comp: its specialization constants but the workgroup's size, 256.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cm2Tile {
    bm: u32,
    bn: u32,
    bk: u32,
    /// Narrower matrices for a last tile along N of a half or a quarter of BN.
    smaller: bool,
}

impl Cm2Tile {
    fn specs(&self) -> [u32; 5] {
        [256, self.bm, self.bn, self.bk, self.smaller as u32]
    }
}

/// Whether the quantized prompt products take the workgroup-scope kernels, which accumulate in f16: only where
/// `CANDLE_VULKAN_COOPMAT2=1` turned them on when the device opened (`Caps::coopmat2`).
fn cm2_on(caps: &super::device::Caps) -> bool {
    caps.coopmat2
}

/// Whether mul_mm_cm2's shared memory for `tile` and type `t` (Q4_K's and Q5_K's scales a tile, the id form's rows,
/// IQ4's table) fits beside what the workgroup-scope matrices keep of it.
fn cm2_fits(caps: &super::device::Caps, tile: &Cm2Tile, t: &str, id: bool) -> bool {
    let scales = if matches!(t, "q4_k" | "q5_k") {
        8 * 8 * (tile.bm as usize + 2)
    } else {
        0
    };
    let rows = if id { 8 * tile.bn as usize } else { 0 };
    let table = table_bytes(t) as usize;
    scales + rows + table + caps.coopmat2_reserved_shared as usize <= caps.max_shared as usize
}

/// The shared memory a type's kernels fill with its lookup table at their start (types.glsl's `init_iq_shmem`): IQ4's
/// 16 values, and the grid quantizations' codebooks (IQ1_S and IQ1_M use 16-bit entries).
fn table_bytes(t: &str) -> u32 {
    match t {
        "mxfp4" => 16,
        "iq4_nl" | "iq4_xs" => 64,
        "iq1_s" | "iq1_m" => 2048 * 2,
        "iq2_xxs" => 256 * 8,
        "iq2_xs" => 512 * 8,
        "iq2_s" => 1024 * 8,
        "iq3_xxs" => 256 * 4,
        "iq3_s" => 512 * 4,
        _ => 0,
    }
}

/// The K from which a dense quantized product takes the KHR kernel rather than the workgroup-scope one
/// ([`VulkanStorage::qmat_mat_cm2`]).
const CM2_MAX_K: usize = 4096;

/// ggml's tile for a workgroup-scope product of a weight of `m` rows and `n` rows of input on a device of `cores`
/// streaming multiprocessors (0 where not known): its small (32 by 64, K 128), medium (128 by 128) or large (128 by
/// 256, K 64) tile, the large where the medium's would be more than the device runs at once, by ggml's cm2 selector.
fn cm2_tile(m: usize, n: usize, cores: u32) -> Cm2Tile {
    let small = Cm2Tile {
        bm: 32,
        bn: 64,
        bk: 128,
        smaller: false,
    };
    let medium = Cm2Tile {
        bm: 128,
        bn: 128,
        bk: 64,
        smaller: true,
    };
    let large = Cm2Tile {
        bm: 128,
        bn: 256,
        bk: 64,
        smaller: true,
    };
    let cores = if cores == 0 { 64 } else { cores as usize };
    let tiles = |t: &Cm2Tile| m.div_ceil(t.bm as usize) * n.div_ceil(t.bn as usize);
    let (tiles_l, tiles_m) = (tiles(&large), tiles(&medium));
    let prefer_large =
        tiles_m > cores || tiles_l > cores || (tiles_l <= cores / 3 && tiles_m > cores / 2);
    if n > medium.bn as usize && prefer_large {
        large
    } else if m > small.bm as usize && n > small.bn as usize {
        medium
    } else {
        small
    }
}

/// A routing's (token, choice) pairs grouped by the expert they chose, on the device, for the grouped products of a
/// layer's experts (`QTensor::moe_mmq_forward_grouped`): made once from the routing, and used for each
/// of the layer's products.
pub struct MoeTiles {
    pub(crate) tokens: usize,
    pub(crate) topk: usize,
    pub(crate) experts: usize,
    /// `(expert, first pair, pairs, 0)`, MOE_TILE_COLS pairs at most.
    tiles: VulkanStorage,
    ntiles: usize,
    /// Each pair in the tiles' order, its input row and its output row: the input a token's row, or a pair's.
    rows_token: VulkanStorage,
    rows_choice: VulkanStorage,
}

impl MoeTiles {
    /// Group bounded top-k results in one workgroup, without reading the routing
    /// or the number of tiles back to the host. Larger chunks use host grouping.
    pub(crate) fn from_topk(
        ids: &VulkanStorage,
        layout: &Layout,
        experts: usize,
    ) -> Result<Option<Self>> {
        let (tokens, topk) = layout.shape().dims2()?;
        let pairs = layout.shape().elem_count();
        let inner = ids.inner();
        let caps = &inner.caps;
        let off = layout.start_offset();
        if !(1..=256).contains(&experts)
            || !(1..=8192).contains(&pairs)
            || ids.dtype != DType::U32
            || !layout.is_contiguous()
            || off > ids.count.saturating_sub(pairs)
            || ids.count < pairs
            || u32::try_from(off + pairs).is_err()
            || caps.max_bindings < 4
            || caps.max_workgroup_invocations < 256
            || caps.max_workgroup_size_x < 256
            || caps.max_shared < 3072
        {
            return Ok(None);
        }
        let Some(kernel) = inner.kernel("moe_tiles") else {
            return Ok(None);
        };
        // Each nonempty expert needs one pair for its first tile and
        // MOE_TILE_COLS more per additional tile. Empty slots have count 0.
        let active = experts.min(pairs);
        let ntiles = active + (pairs - active) / MOE_TILE_COLS;
        let alloc = |n| ids.device.alloc_storage(n, DType::U32);
        let tiles = alloc(4 * ntiles)?;
        let rows_token = alloc(2 * pairs)?;
        let rows_choice = alloc(2 * pairs)?;
        let push = Push::default()
            .u(off as u32)
            .u(pairs as u32)
            .u(topk as u32)
            .u(experts as u32)
            .u(ntiles as u32);
        inner.dispatch_with(
            kernel,
            &[],
            &[
                &ids.buffer,
                &tiles.buffer,
                &rows_token.buffer,
                &rows_choice.buffer,
            ],
            &push.0,
            [1, 1, 1],
        )?;
        Ok(Some(Self {
            tokens,
            topk,
            experts,
            tiles,
            ntiles,
            rows_token,
            rows_choice,
        }))
    }

    /// The routing `ids` (`tokens` rows of `topk`, on the host) of `experts` grouped, on `device`. An error where an id
    /// names no expert.
    pub fn new(
        device: &VulkanDevice,
        ids: &[u32],
        tokens: usize,
        topk: usize,
        experts: usize,
    ) -> Result<Self> {
        if ids.len() != tokens * topk {
            crate::bail!("MoeTiles: {} ids for {tokens} tokens of {topk}", ids.len())
        }
        let group = |per_choice| moe_tiles(ids, experts, topk, per_choice, MOE_TILE_COLS);
        let (Some((tiles, rows_token)), Some((_, rows_choice))) = (group(false), group(true))
        else {
            crate::bail!("MoeTiles: an id names no expert of {experts}")
        };
        let upload = |v: Vec<u32>| {
            // a word for an empty list, never read
            let v = if v.is_empty() { vec![0] } else { v };
            let count = v.len();
            let host = crate::CpuStorage::U32(v);
            device.upload_new(super::cpu_bytes(&host).0, count, DType::U32)
        };
        let ntiles = tiles.len() / 4;
        Ok(Self {
            tokens,
            topk,
            experts,
            tiles: upload(tiles)?,
            ntiles,
            rows_token: upload(rows_token)?,
            rows_choice: upload(rows_choice)?,
        })
    }

    /// The tokens, the choices a token and the experts of the routing.
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.tokens, self.topk, self.experts)
    }
}

pub(crate) fn moe_tiles(
    ids: &[u32],
    experts: usize,
    topk: usize,
    per_choice: bool,
    cols: usize,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut counts = vec![0usize; experts];
    for &e in ids {
        *counts.get_mut(e as usize)? += 1;
    }
    let mut first = vec![0usize; experts];
    let mut at = 0;
    let mut tiles = Vec::new();
    for e in 0..experts {
        first[e] = at;
        let mut c = 0;
        while c < counts[e] {
            let take = (counts[e] - c).min(cols);
            tiles.extend([e as u32, (at + c) as u32, take as u32, 0]);
            c += take;
        }
        at += counts[e];
    }
    let mut rows = vec![0u32; 2 * ids.len()];
    for (pair, &e) in ids.iter().enumerate() {
        let place = first[e as usize];
        first[e as usize] += 1;
        let src = if per_choice { pair } else { pair / topk };
        rows[2 * place] = src as u32;
        rows[2 * place + 1] = pair as u32;
    }
    Some((tiles, rows))
}

/// The matrix-vector grid for `n` rows of the weight, `rows` to a workgroup: x, and z where x would pass the device's
/// limit (as ggml splits it, 64 along z).
fn mat_vec_grid(n: usize, rows: u32, max_x: usize) -> (u32, u32) {
    let groups = n.div_ceil(rows as usize);
    if groups <= max_x {
        (groups as u32, 1)
    } else {
        (groups.div_ceil(64) as u32, 64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_q4k_tile_only_for_short_cooperative_products() {
        for shape in [[16, 16, 16], [16, 16, 8], [8, 8, 16]] {
            for tokens in [8, 9, 15, 16, 17, 32, 512] {
                let mut base = coopmat_tile(shape, 32, 6656, tokens, 1);
                base.bk = QMM_BK;
                let tile = dense_coopmat_tile("q4_k", tokens, base, |t| t.is_valid(true)).unwrap();
                assert_eq!([tile.tm, tile.tn, tile.tk], shape);
                assert_eq!(tile.bk, QMM_BK);
                if (9..=16).contains(&tokens) {
                    assert_eq!((tile.bm, tile.bn, tile.wm, tile.wn), (32, 16, 16, 16));
                    assert_eq!(tile.block, 64);
                } else {
                    assert_eq!(
                        (tile.bm, tile.bn, tile.block),
                        (base.bm, base.bn, base.block)
                    );
                }
            }
        }
    }

    #[test]
    fn narrow_q4k_tile_keeps_the_regular_and_scalar_fallbacks() {
        for warp in [8, 32, 64] {
            let mut base = coopmat_tile([16, 16, 16], warp, 6656, 16, 1);
            base.bk = QMM_BK;
            let limited = |t: &Tile| t.block <= warp && t.is_valid(true);
            assert_eq!(
                dense_coopmat_tile("q4_k", 16, base, limited).unwrap().bn,
                32
            );
            assert!(dense_coopmat_tile("q4_k", 16, base, |_| false).is_none());
            assert_eq!(
                dense_coopmat_tile("q6_k", 16, base, |_| true).unwrap().bn,
                32
            );
            if warp != 32 {
                assert_eq!(
                    dense_coopmat_tile("q4_k", 16, base, |_| true).unwrap().bn,
                    32
                );
            }
        }
    }
}
