//! Candle's Vulkan backend.
//!
//! Tensors live in device memory ([`memory`]), ops are recorded into command buffers and submitted
//! at sync points ([`device`]), and the kernels are the SPIR-V of `candle-vulkan-kernels`. An op
//! with no kernel for its case (its dtype, its layout, or an op not ported yet) runs on the CPU:
//! its operands are read to the host, the CPU backend runs it, and the result is written back, each
//! such run counted by op name in [`fallback_counts`] and the first one of each op logged.
//!
//! The device is opened through the Vulkan loader at run time (`ash`'s `loaded`), so a build with
//! Vulkan runs on a machine without it, on the CPU.
//!
//! # Devices
//!
//! [`list_devices`] numbers the devices: discrete GPUs first, then integrated, virtual and other
//! GPUs, then software devices (lavapipe), each group in the driver's order. Every
//! `Device::new_vulkan(n)` shares one logical device, queue and memory pool for `n`, and that
//! device lives as long as the process: there is no teardown, the driver reclaims it at exit. Only
//! the pipeline cache has state worth keeping (below).
//!
//! # Limits
//!
//! - **Tensor size.** A tensor is one buffer in one allocation, bound whole as a storage buffer, so
//!   its size rounded up to 256 bytes can be no larger than the least of the device's
//!   `maxBufferSize`, `maxStorageBufferRange` and `maxMemoryAllocationSize`: 4 GiB less a few bytes
//!   on NVIDIA and RADV, 128 MiB on lavapipe. Allocating a larger one fails with an error naming
//!   the limit. Splitting the binding, or keeping such tensors on the host, is for a later version.
//! - **Offsets and counts** are 32-bit in the kernels; an op past that runs on the CPU.
//! - **Dtypes.** The kernels compute in f32, f16, bf16, u8, u32 and i64 (f16 and bf16 in f32), cast
//!   f64 to and from f32 and i64, and fp8 e4m3 to and from the float kinds (as the `float8` crate rounds and
//!   saturates); copies move any dtype. A kernel needing a device feature the device lacks (8- or 16-bit
//!   storage, 64-bit integers, subgroup arithmetic: read from its SPIR-V when it is built) is not
//!   used, and its ops run on the CPU.
//!
//! # Products
//!
//! `matmul` in f32, f16 and bf16 runs on a tiled kernel ported from ggml-vulkan's `mul_mm`, with
//! `VK_KHR_cooperative_matrix` for f16 and bf16 where the device has it (and, for bf16,
//! `VK_KHR_shader_bfloat16`), or for one row or one column on a matrix-vector kernel; every form
//! accumulates in f32 and reads its operands by their strides, transposed and broadcast ones
//! included. What a device offers, its cooperative matrix shapes among it, is logged at `tracing`'s
//! debug level when it opens.
//!
//! # Convolutions
//!
//! `conv1d` and `conv2d` lay the input's windows out as columns and multiply them by the kernel on the product
//! kernels; `conv_transpose1d` multiplies the input by the kernel and overlaps the products into the output, or, with
//! padding or a dilation, runs on a direct kernel (`conv.rs`). The products are rounded to the dtype before the
//! overlap adds them (in f32), as on the CPU, so at f16 and bf16 such an output is rounded twice. Long inputs go in blocks, so that the columns stay
//! under 64 MiB. Groups are candle's own, a convolution per group.
//!
//! # Pooling and upsampling
//!
//! `avg_pool2d`, `max_pool2d` and the nearest and bilinear upsamplings run on `pool.comp`, the rows and columns an
//! upsampling reads computed on the host as the CPU computes them (`pool.rs`).
//!
//! # Quantized tensors
//!
//! A quantized tensor of a type with kernels (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, IQ4_NL and
//! IQ4_XS) keeps its GGML blocks in device memory (`quant.rs`, with the shaders ported from
//! ggml-vulkan). A product of up to eight rows (a decode step) runs on ggml's matrix-vector kernels,
//! more rows (a prompt) on a tiled kernel that dequantizes the weight's tiles into shared memory as
//! it loads them, with cooperative matrices of f16 where the device has them (the input rows are
//! rounded to f16 there); dequantization, embedding lookups and the experts' products
//! (`indexed_moe_forward`) run there too. Every form accumulates in f32. Other types (Q8_1, Q8_K)
//! keep their blocks on the host, their ops counted as fallbacks.
//!
//! With `CANDLE_VULKAN_COOPMAT2=1` set when a device opens, where it has NVIDIA's cooperative
//! matrices of workgroup scope (`VK_NV_cooperative_matrix2`), the experts' products of a prompt and
//! the K-quants' products of a K under 4096 run on ggml's `mul_mm_cm2` instead: the weight decoded
//! as the matrices load it, accumulated in f16 as ggml's are. It is faster on GeForce cards (a
//! 512-token prompt of Qwen4 split across an RTX 5070 Ti and 5060 Ti about 9%), and less exact:
//! its error is about 10 to 20 times the f32 accumulator's (Q4_K at K = 3840, 4.7e-3 of the
//! result's largest magnitude against 2.5e-4; at K = 2048, 3.1e-3 against 2.8e-4). Its decode functions take buffer device addresses, so every
//! buffer of such a device has one.
//!
//! Set `CANDLE_VULKAN_STAGE_FP8_256=1` before opening a device to convert live FP8 keys and
//! values once per dense gated prompt with 256-wide heads and at least 64 tokens. The temporary
//! FP16 buffer saves repeated conversions. The alternate shader can round attention differently
//! and change generated tokens. By default these prompts read FP8 directly.
//!
//! # Errors
//!
//! An op's commands run after it returns, when their batch is submitted. If a submission fails (or
//! the device is lost while work is pending), the results of the ops in it are not there: the op
//! whose recording submitted the batch gets the error, and the device is marked lost, so that every
//! later op on it, and every read, fails too rather than see stale data (as CUDA's errors are
//! sticky). The process must open the device again, which it can only do by restarting: a known
//! limit, as devices live as long as the process, so a long-lived one (a server's ML helper) keeps
//! failing on that device until it restarts.
//!
//! # Where results differ from the CPU's
//!
//! - **NaN in min, max, argmin and argmax** is skipped, as the CUDA backend does, where the CPU's
//!   result depends on whether a NaN comes first. A reduction over NaN alone gives the identity
//!   (+inf for min, -inf for max, index 0).
//! - **Ids out of range** in `index_select` and `gather` give zero where the CPU reports an error.
//!   An id at its type's maximum gives zero, as on the CPU.
//! - **Sums** accumulate in f32 (f16 and bf16 included) in a tree, so they can differ from the
//!   CPU's sequential sums in the last bits, and are usually closer to the exact sum.
//! - **Transcendentals** (exp, tanh, erf...) are the device's, within a few ulps of the CPU's.
//!
//! # The pipeline cache
//!
//! Pipelines are built when first used. Where [`set_pipeline_cache_path`] or else
//! `CANDLE_VULKAN_PIPELINE_CACHE` names a file, the driver's pipeline cache is loaded from it when
//! the device is opened, or when the path is set for a device already open (if it was written by
//! the same device and driver), and written back at a sync point (a read to the host,
//! `synchronize`) when pipelines were built since it was last written and at least 2 s have passed
//! since then. Pipelines built after the last sync point are written only by
//! [`VulkanDevice::save_pipeline_cache`] or [`save_pipeline_caches`], which a program should call
//! when it shuts down. Device `n` past the first uses the file name with `.n` added. lavapipe keeps
//! no pipeline cache.
//!
//! # Validation
//!
//! `CANDLE_VULKAN_VALIDATION=1` turns on the Khronos validation layer where it is installed; its
//! messages go to standard error (written past a test harness's capture), and its errors are
//! counted ([`validation_errors`]). With `CANDLE_VULKAN_VALIDATION=fatal`, as test runs should set
//! it, the first error stops the process (an abort), so that the run fails. Without root, unpack
//! the layer from the distribution's package:
//!
//! ```text
//! apt-get download vulkan-validationlayers && dpkg -x vulkan-validationlayers_*.deb vvl
//! export VK_LAYER_PATH=$PWD/vvl/usr/share/vulkan/explicit_layer.d
//! export LD_LIBRARY_PATH=$PWD/vvl/usr/lib/x86_64-linux-gnu
//! CANDLE_VULKAN_VALIDATION=fatal VK_LAYER_VALIDATE_SYNC=1 cargo test -p candle-core -p candle-nn --features vulkan --tests
//! ```
//!
//! (`VK_LAYER_VALIDATE_SYNC=1` adds the synchronization checks.) The suite reports nothing on the
//! RTX 5070 Ti, the RADV iGPU of a Ryzen 9900X, or lavapipe.
//!
//! # Profiling
//!
//! With `CANDLE_VULKAN_PROFILE=1` set when a device opens, a GPU timestamp is written after each
//! command, and [`take_profile`] gives the GPU time by kernel since its last call, and the host's
//! waits for the GPU at sync points. The timestamps cost a little time of their own.
//!
//! `CANDLE_VULKAN_DEVICE=n` picks the device the tests run on, and
//! `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json` restricts the loader to lavapipe.

mod conv;
mod device;
mod fused;
mod matmul;
mod memory;
mod nn;
mod pool;
mod quant;

pub(crate) use quant::supports as quant_supports;

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, DeviceLocation, Error, Layout, Result, Shape};
use device::{Buffer, DeviceInner};
use memory::MemKind;
use std::sync::{Arc, Mutex};

pub use crate::vulkan_shared::{
    fallback_count, fallback_counts, note_fallback, reset_fallback_counts, VulkanDeviceInfo,
    VulkanDeviceType,
};
pub use device::{
    list_devices, save_pipeline_caches, set_pipeline_cache_path, take_profile, validation_errors,
};
pub use fused::{
    gated_delta_product, gated_delta_product_steps, AttentionShape, DeltaShape, HeadsShape,
};
pub use nn::RopeKind;
pub use quant::MoeTiles;

/// The most dimensions a kernel takes after merging (the shaders' MAX_DIMS).
const MAX_DIMS: usize = 6;
/// The workgroup size of every kernel (the shaders' WG_SIZE).
const WG_SIZE: usize = 256;
/// Bound the workspace retained by a device and its clones. A larger op takes its ordinary kernel.
/// A Glimmer global layer converts 1 KiB per live token, up to a 128k prompt.
const SCRATCH_BYTES: usize = 128 << 20;

/// A Vulkan device. Every `VulkanDevice` of one ordinal shares one logical device, queue and memory
/// pool.
#[derive(Clone)]
pub struct VulkanDevice {
    inner: Arc<DeviceInner>,
    // Buffer owns an Arc<DeviceInner>. Keeping it here, outside DeviceInner, avoids a reference cycle.
    scratch: Arc<Mutex<Option<Buffer>>>,
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanDevice({}: {})",
            self.inner.info.ordinal, self.inner.info.name
        )
    }
}

impl VulkanDevice {
    /// Submit recorded commands so they can run during independent host
    /// work. This does not wait for completion. Reads still wait as usual.
    pub fn submit_pending(&self) -> Result<()> {
        self.inner.submit_pending()
    }

    /// This device's description.
    pub fn info(&self) -> &VulkanDeviceInfo {
        &self.inner.info
    }

    /// Whether the device has KHR cooperative matrices of f16 (16 by 16 by 16) that the kernels use.
    pub fn cooperative_matrices(&self) -> bool {
        self.inner.caps.coopmat_f16 == Some([16, 16, 16])
    }

    /// Whether the quantized prompt products run on NVIDIA's workgroup-scope matrices, accumulated in
    /// f16 (`CANDLE_VULKAN_COOPMAT2=1` when the device opened, on a device that has them; the module's
    /// docs).
    pub fn workgroup_matrices(&self) -> bool {
        self.inner.caps.coopmat2
    }

    /// Whether tensors live in memory the CPU can read in place (an integrated GPU or a software
    /// device).
    pub fn shares_host_memory(&self) -> bool {
        self.inner.uma
    }

    /// Bytes of device memory the backend holds (in use or kept for reuse).
    pub fn reserved_bytes(&self) -> u64 {
        self.inner.reserved_bytes()
    }

    /// The device memory this process may still allocate, in bytes, where the device reports its budget
    /// (`VK_EXT_memory_budget`: NVIDIA's and Mesa's drivers among others): the budget of the heap tensors live in less
    /// what the process uses of it. The budget is the heap less other processes' use, as the driver estimates it, so it
    /// moves as they allocate. Memory the backend keeps for reuse with no tensor in it (freed blocks it has not given
    /// back) counts as available, as an allocation whose new block would pass the budget gives it back first; the
    /// rest of [`Self::reserved_bytes`] counts as used. None where the device does not report it.
    pub fn memory_available(&self) -> Option<u64> {
        let (budget, usage) = self.inner.memory_budget()?;
        Some(budget.saturating_sub(usage) + self.inner.kept_bytes())
    }

    /// Writes the pipeline cache to its file ([`set_pipeline_cache_path`]'s, else the one
    /// `CANDLE_VULKAN_PIPELINE_CACHE` names, with `.N` added for device N past the first), if it has
    /// one. The backend also writes it at sync points after new pipelines were built.
    pub fn save_pipeline_cache(&self) -> Result<()> {
        self.inner.save_pipeline_cache()
    }

    /// Sets the least time between two writes of the pipeline cache at sync points (2 s unless
    /// set). For tests, which cannot rely on timing.
    #[doc(hidden)]
    pub fn set_pipeline_cache_save_interval(&self, interval: std::time::Duration) {
        self.inner.set_cache_save_interval(interval)
    }

    fn alloc_storage(&self, count: usize, dtype: DType) -> Result<VulkanStorage> {
        let bytes = (count * unit_size(dtype)) as u64;
        let buffer = self.inner.alloc(MemKind::Device, bytes)?;
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
        })
    }

    /// Borrow scratch for one sequence of dispatches. Keep the lock until the final reader is recorded:
    /// another thread must not overwrite the result between the passes. The queue's ordinary range
    /// barriers order the next writer after that reader, including across batch boundaries.
    /// Return false if the allocation cannot fit. Once recording starts, propagate any error.
    fn with_scratch(
        &self,
        bytes: usize,
        record: impl FnOnce(&Buffer) -> Result<()>,
    ) -> Result<bool> {
        if !(1..=SCRATCH_BYTES).contains(&bytes) {
            return Ok(false);
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if scratch.as_ref().is_none_or(|b| b.size() < bytes as u64) {
            // Grow geometrically as attention's live prefix lengthens.
            *scratch = None;
            let Ok(buf) = self
                .inner
                .alloc(MemKind::Device, bytes.next_power_of_two() as u64)
            else {
                return Ok(false);
            };
            *scratch = Some(buf);
        }
        record(scratch.as_ref().expect("allocated above"))?;
        Ok(true)
    }

    fn upload_new(&self, bytes: &[u8], count: usize, dtype: DType) -> Result<VulkanStorage> {
        let storage = self.alloc_storage(count, dtype)?;
        self.inner.upload(&storage.buffer, 0, bytes, true)?;
        Ok(storage)
    }

    /// The workgroup grid for `groups` workgroups: x capped at the device's limit, the rest over y.
    fn grid(&self, groups: usize) -> Option<[u32; 2]> {
        let max_x = self.inner.caps.max_groups_x as usize;
        let x = groups.clamp(1, max_x);
        let y = groups.div_ceil(x);
        (y <= 65535).then_some([x as u32, y.max(1) as u32])
    }
}

/// A tensor's storage on a Vulkan device: `count` elements of `dtype` (bytes, for the sub-byte
/// dummy types).
pub struct VulkanStorage {
    buffer: Buffer,
    device: VulkanDevice,
    count: usize,
    dtype: DType,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanStorage({:?} x {} on {:?})",
            self.dtype, self.count, self.device
        )
    }
}

/// The size of one stored unit: the element size, or a byte for the dummy types stored as raw
/// bytes.
fn unit_size(dtype: DType) -> usize {
    dtype.size_in_bytes().max(1)
}

/// The kernels' name for a dtype they compute in.
fn kind(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("f32"),
        DType::F16 => Some("f16"),
        DType::BF16 => Some("bf16"),
        DType::U8 => Some("u8"),
        DType::U32 => Some("u32"),
        DType::I64 => Some("i64"),
        // Casts to and from f32 only.
        DType::F64 => Some("f64"),
        // Casts to and from f32, f16 and bf16 only.
        DType::F8E4M3 => Some("f8e4m3"),
        _ => None,
    }
}

fn is_float_kind(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

/// The bit width the element-size kernels move a dtype's elements as.
fn elem_bits(dtype: DType) -> Option<u32> {
    match dtype.size_in_bytes() {
        1 => Some(8),
        2 => Some(16),
        4 => Some(32),
        8 => Some(64),
        _ => None,
    }
}

/// The index width the gather kernels read ids as. i32 ids are read as u32, so that a negative one is out of range and
/// gives zero, as other ids out of range do.
fn ids_bits(dtype: DType) -> Option<u32> {
    match dtype {
        DType::U8 => Some(8),
        DType::U32 | DType::I32 => Some(32),
        DType::I64 => Some(64),
        _ => None,
    }
}

fn cpu_bytes(cpu: &CpuStorage) -> (&[u8], usize) {
    fn bytes<T>(v: &[T]) -> (&[u8], usize) {
        // SAFETY: plain-old-data elements viewed as their bytes, borrowed from `v`.
        let b = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        (b, v.len())
    }
    match cpu {
        CpuStorage::U8(v) => bytes(v),
        CpuStorage::U32(v) => bytes(v),
        CpuStorage::I16(v) => bytes(v),
        CpuStorage::I32(v) => bytes(v),
        CpuStorage::I64(v) => bytes(v),
        CpuStorage::BF16(v) => bytes(v),
        CpuStorage::F16(v) => bytes(v),
        CpuStorage::F32(v) => bytes(v),
        CpuStorage::F64(v) => bytes(v),
        CpuStorage::F8E4M3(v) => bytes(v),
        CpuStorage::F6E2M3(v) => bytes(v),
        CpuStorage::F6E3M2(v) => bytes(v),
        CpuStorage::F4(v) => bytes(v),
        CpuStorage::F8E8M0(v) => bytes(v),
    }
}

fn cpu_from_bytes(dtype: DType, bytes: &[u8], count: usize) -> CpuStorage {
    fn vec<T: Copy>(bytes: &[u8], count: usize) -> Vec<T> {
        let mut v: Vec<T> = Vec::with_capacity(count);
        debug_assert!(bytes.len() >= count * std::mem::size_of::<T>());
        // SAFETY: `count` plain-old-data elements are copied from `bytes`, which holds at least
        // that many, into the vector's capacity, then exposed.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                v.as_mut_ptr() as *mut u8,
                count * std::mem::size_of::<T>(),
            );
            v.set_len(count);
        }
        v
    }
    match dtype {
        DType::U8 => CpuStorage::U8(vec(bytes, count)),
        DType::U32 => CpuStorage::U32(vec(bytes, count)),
        DType::I16 => CpuStorage::I16(vec(bytes, count)),
        DType::I32 => CpuStorage::I32(vec(bytes, count)),
        DType::I64 => CpuStorage::I64(vec(bytes, count)),
        DType::BF16 => CpuStorage::BF16(vec(bytes, count)),
        DType::F16 => CpuStorage::F16(vec(bytes, count)),
        DType::F32 => CpuStorage::F32(vec(bytes, count)),
        DType::F64 => CpuStorage::F64(vec(bytes, count)),
        DType::F8E4M3 => CpuStorage::F8E4M3(vec(bytes, count)),
        DType::F6E2M3 => CpuStorage::F6E2M3(vec(bytes, count)),
        DType::F6E3M2 => CpuStorage::F6E3M2(vec(bytes, count)),
        DType::F4 => CpuStorage::F4(vec(bytes, count)),
        DType::F8E8M0 => CpuStorage::F8E8M0(vec(bytes, count)),
    }
}

// -------------------------------------------------------------------------------------------------
// Layout plans.

/// An elementwise op's walk over a shape: dimensions merged where every operand allows it, as u32
/// for the kernels.
struct Plan {
    n: u32,
    dims: [u32; MAX_DIMS],
    rank: u32,
    /// Per operand: its strides, start offset and whether it is contiguous.
    strides: Vec<[u32; MAX_DIMS]>,
    offsets: Vec<u32>,
    flags: u32,
}

impl Plan {
    /// Input walk and scalar arguments for unary.comp (including casts into scratch).
    fn unary_push(&self, p0: f32, p1: f32) -> Push {
        Push::default()
            .u(self.n)
            .u(self.rank)
            .u(self.flags)
            .u(self.offsets[0])
            .u(0)
            .f(p0)
            .f(p1)
            .arr(&self.dims)
            .arr(&self.strides[0])
    }

    /// None where the merged shape has more than MAX_DIMS dimensions or an offset does not fit in
    /// u32.
    fn new(shape: &Shape, layouts: &[&Layout]) -> Option<Plan> {
        let dims = shape.dims();
        let n = shape.elem_count();
        if n == 0 {
            // Nothing to walk: the callers dispatch nothing.
            return Some(Plan {
                n: 0,
                dims: [1; MAX_DIMS],
                rank: 0,
                strides: vec![[0; MAX_DIMS]; layouts.len()],
                offsets: vec![0; layouts.len()],
                flags: 0,
            });
        }
        // From the innermost dimension out: (size, strides per operand).
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for d in (0..dims.len()).rev() {
            let size = dims[d];
            if size == 1 {
                continue;
            }
            let st: Vec<usize> = layouts.iter().map(|l| l.stride()[d]).collect();
            if let Some((gsize, gst)) = groups.last_mut() {
                if st.iter().zip(gst.iter()).all(|(s, g)| *s == *g * *gsize) {
                    *gsize *= size;
                    continue;
                }
            }
            groups.push((size, st));
        }
        groups.reverse();
        if groups.len() > MAX_DIMS || n > u32::MAX as usize {
            return None;
        }
        let mut plan = Plan {
            n: n as u32,
            dims: [1; MAX_DIMS],
            rank: groups.len() as u32,
            strides: vec![[0; MAX_DIMS]; layouts.len()],
            offsets: Vec::with_capacity(layouts.len()),
            flags: 0,
        };
        for (i, (size, _)) in groups.iter().enumerate() {
            plan.dims[i] = *size as u32;
        }
        for (k, l) in layouts.iter().enumerate() {
            let mut extent = l.start_offset();
            for (i, (size, st)) in groups.iter().enumerate() {
                extent += (size - 1) * st[k];
                plan.strides[k][i] = u32::try_from(st[k]).ok()?;
            }
            if extent > u32::MAX as usize {
                return None;
            }
            plan.offsets.push(l.start_offset() as u32);
            if l.is_contiguous() {
                plan.flags |= 1 << k;
            }
        }
        Some(plan)
    }
}

/// Builds a kernel's push constants as u32 words.
#[derive(Default, Clone)]
struct Push(Vec<u32>);

impl Push {
    fn u(mut self, v: u32) -> Self {
        self.0.push(v);
        self
    }

    fn f(self, v: f32) -> Self {
        self.u(v.to_bits())
    }

    fn arr(mut self, v: &[u32; MAX_DIMS]) -> Self {
        self.0.extend_from_slice(v);
        self
    }
}

fn unary_code(name: &str) -> Option<u32> {
    Some(match name {
        "exp" => 1,
        "log" => 2,
        "sin" => 3,
        "cos" => 4,
        "abs" => 5,
        "neg" => 6,
        "recip" => 7,
        "sqr" => 8,
        "sqrt" => 9,
        "gelu" => 10,
        "gelu_erf" => 11,
        "erf" => 12,
        "relu" => 13,
        "silu" => 14,
        "tanh" => 15,
        "floor" => 16,
        "ceil" => 17,
        "round" => 18,
        "sign" => 19,
        _ => return None,
    })
}

const OP_AFFINE: u32 = 20;
const OP_ELU: u32 = 21;
const OP_POWF: u32 = 22;
const OP_SIGMOID: u32 = 23;

fn binary_code(name: &str) -> Option<u32> {
    Some(match name {
        "add" => 0,
        "sub" => 1,
        "mul" => 2,
        "div" => 3,
        "minimum" => 4,
        "maximum" => 5,
        _ => return None,
    })
}

fn cmp_code(op: CmpOp) -> u32 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

/// A storage, or a contiguous copy of one.
enum MaybeOwned<'a> {
    Borrowed(&'a VulkanStorage),
    Owned(VulkanStorage),
}

impl std::ops::Deref for MaybeOwned<'_> {
    type Target = VulkanStorage;

    fn deref(&self) -> &VulkanStorage {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s,
        }
    }
}

impl VulkanStorage {
    fn inner(&self) -> &Arc<DeviceInner> {
        &self.device.inner
    }

    /// The storage's whole size in bytes, whatever part of it a tensor's layout covers: what a view keeps alive.
    pub fn byte_len(&self) -> usize {
        self.count * unit_size(self.dtype)
    }

    /// Copy all of the backing storage. Tensor::to_device keeps the original layout, including
    /// any view offset and strides. The two logical devices never share Vulkan handles.
    pub(crate) fn transfer_to_device(&self, device: &VulkanDevice) -> Result<Self> {
        let out = device.alloc_storage(self.count, self.dtype)?;
        self.inner()
            .transfer(&self.buffer, &out.buffer, self.byte_len())?;
        Ok(out)
    }

    /// Writes a CPU storage of the same dtype and element count over this storage, in place, after
    /// the commands recorded before.
    pub fn overwrite_from_cpu(&mut self, cpu: &CpuStorage) -> Result<()> {
        let (bytes, count) = cpu_bytes(cpu);
        if cpu.dtype() != self.dtype || count != self.count {
            crate::bail!(
                "vulkan: writing {:?} x {count} over {:?} x {}",
                cpu.dtype(),
                self.dtype,
                self.count
            )
        }
        self.inner().upload(&self.buffer, 0, bytes, false)
    }

    // -- Fallbacks to the CPU ---------------------------------------------------------------------

    fn fallback(
        &self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let cpu = self.to_cpu_storage()?;
        let out = f(&cpu)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    fn fallback2(
        &self,
        other: &Self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage, &CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let a = self.to_cpu_storage()?;
        let b = other.to_cpu_storage()?;
        let out = f(&a, &b)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    fn fallback3(
        &self,
        b: &Self,
        c: &Self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage, &CpuStorage, &CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let x = self.to_cpu_storage()?;
        let y = b.to_cpu_storage()?;
        let z = c.to_cpu_storage()?;
        let out = f(&x, &y, &z)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    // -- Native kernels ---------------------------------------------------------------------------

    /// A contiguous view of this storage under `layout`, with its start offset: itself where the
    /// layout is contiguous, else a copy.
    fn contiguous(&self, layout: &Layout) -> Result<Option<(MaybeOwned<'_>, u32)>> {
        if layout.is_contiguous() {
            let Ok(offset) = u32::try_from(layout.start_offset()) else {
                return Ok(None);
            };
            return Ok(Some((MaybeOwned::Borrowed(self), offset)));
        }
        let n = layout.shape().elem_count();
        let mut out = self.device.alloc_storage(n, self.dtype)?;
        if !self.copy_strided_native(&mut out, 0, layout)? {
            return Ok(None);
        }
        Ok(Some((MaybeOwned::Owned(out), 0)))
    }

    /// Copies the elements of this storage under `layout`, in order, into `dst` at `dst_offset`.
    fn copy_strided_native(
        &self,
        dst: &mut Self,
        dst_offset: usize,
        layout: &Layout,
    ) -> Result<bool> {
        let Some(bits) = elem_bits(self.dtype) else {
            return Ok(false);
        };
        let Some(kernel) = self.inner().kernel(&format!("copy_b{bits}")) else {
            return Ok(false);
        };
        let Some(plan) = Plan::new(layout.shape(), &[layout]) else {
            return Ok(false);
        };
        let Ok(d_off) = u32::try_from(dst_offset) else {
            return Ok(false);
        };
        if plan.n == 0 {
            return Ok(true);
        }
        let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) else {
            return Ok(false);
        };
        let push = Push::default()
            .u(plan.n)
            .u(plan.rank)
            .u(plan.flags)
            .u(plan.offsets[0])
            .u(d_off)
            .arr(&plan.dims)
            .arr(&plan.strides[0]);
        self.inner()
            .dispatch(kernel, 0, &[&self.buffer, &dst.buffer], &push.0, grid)?;
        Ok(true)
    }

    /// `op` (a unary.comp op code) over this storage under `layout`, into `out_dtype`.
    fn unary_native(
        &self,
        layout: &Layout,
        op: u32,
        p0: f32,
        p1: f32,
        out_dtype: DType,
    ) -> Result<Option<Self>> {
        self.unary_native_into(layout, op, p0, p1, out_dtype, 0)
    }

    /// [`Self::unary_native`] into a new storage of at least `capacity` elements (its elements past the result's are
    /// not written).
    fn unary_native_into(
        &self,
        layout: &Layout,
        op: u32,
        p0: f32,
        p1: f32,
        out_dtype: DType,
        capacity: usize,
    ) -> Result<Option<Self>> {
        let (Some(a), Some(d)) = (kind(self.dtype), kind(out_dtype)) else {
            return Ok(None);
        };
        if op != 0 && !(is_float_kind(self.dtype) && self.dtype == out_dtype) {
            return Ok(None);
        }
        let Some(kernel) = self.inner().kernel(&format!("unary_{a}_{d}")) else {
            return Ok(None);
        };
        let Some(plan) = Plan::new(layout.shape(), &[layout]) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let out = self
            .device
            .alloc_storage((plan.n as usize).max(capacity), out_dtype)?;
        if plan.n > 0 {
            let push = plan.unary_push(p0, p1);
            self.inner()
                .dispatch(kernel, op, &[&self.buffer, &out.buffer], &push.0, grid)?;
        }
        Ok(Some(out))
    }

    /// A binary op or comparison (`cmp`) of this storage and `rhs`, broadcast by their layouts.
    fn binary_native(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        op: u32,
        cmp: bool,
    ) -> Result<Option<Self>> {
        let Some(a) = kind(self.dtype) else {
            return Ok(None);
        };
        if rhs.dtype != self.dtype {
            return Ok(None);
        }
        let name = if cmp {
            format!("cmp_{a}")
        } else {
            format!("binary_{a}")
        };
        let Some(kernel) = self.inner().kernel(&name) else {
            return Ok(None);
        };
        let shape = lhs_l.shape();
        let Some(plan) = Plan::new(shape, &[lhs_l, rhs_l]) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let out_dtype = if cmp { DType::U8 } else { self.dtype };
        let out = self.device.alloc_storage(plan.n as usize, out_dtype)?;
        if plan.n > 0 {
            let push = Push::default()
                .u(plan.n)
                .u(plan.rank)
                .u(plan.flags)
                .u(plan.offsets[0])
                .u(plan.offsets[1])
                .arr(&plan.dims)
                .arr(&plan.strides[0])
                .arr(&plan.strides[1]);
            self.inner().dispatch(
                kernel,
                op,
                &[&self.buffer, &rhs.buffer, &out.buffer],
                &push.0,
                grid,
            )?;
        }
        Ok(Some(out))
    }

    fn reduce_native(
        &self,
        op: ReduceOp,
        layout: &Layout,
        reduce_dims: &[usize],
    ) -> Result<Option<Self>> {
        let Some(a) = kind(self.dtype) else {
            return Ok(None);
        };
        let arg = matches!(op, ReduceOp::ArgMin | ReduceOp::ArgMax);
        let dims = layout.dims();
        let stride = layout.stride();
        // Merges the dimensions of one group (kept or reduced), as Plan does for one operand.
        let merge = |keep: bool| -> Option<(u32, u32, [u32; MAX_DIMS], [u32; MAX_DIMS])> {
            let mut groups: Vec<(usize, usize)> = Vec::new();
            for d in (0..dims.len()).rev() {
                if reduce_dims.contains(&d) == keep || dims[d] == 1 {
                    continue;
                }
                if let Some((gsize, gst)) = groups.last_mut() {
                    if stride[d] == *gst * *gsize {
                        *gsize *= dims[d];
                        continue;
                    }
                }
                groups.push((dims[d], stride[d]));
            }
            groups.reverse();
            if groups.len() > MAX_DIMS {
                return None;
            }
            let mut ds = [1u32; MAX_DIMS];
            let mut ss = [0u32; MAX_DIMS];
            let mut count = 1usize;
            for (i, (size, st)) in groups.iter().enumerate() {
                ds[i] = u32::try_from(*size).ok()?;
                ss[i] = u32::try_from(*st).ok()?;
                count *= size;
            }
            Some((u32::try_from(count).ok()?, groups.len() as u32, ds, ss))
        };
        let (Some((n_out, rank_o, dims_o, strides_o)), Some((n_red, rank_r, dims_r, strides_r))) =
            (merge(true), merge(false))
        else {
            return Ok(None);
        };
        let extent: usize = layout.start_offset()
            + dims
                .iter()
                .zip(stride)
                .map(|(d, s)| d.saturating_sub(1) * s)
                .sum::<usize>();
        // An empty sum is zero; an empty min, max or arg is the CPU's error.
        if extent > u32::MAX as usize || (n_red == 0 && op != ReduceOp::Sum) {
            return Ok(None);
        }
        // An invocation per output element for short reductions, a workgroup per output element
        // otherwise.
        let per_thread = n_red <= 128;
        let groups = if per_thread {
            (n_out as usize).div_ceil(WG_SIZE)
        } else {
            n_out as usize
        };
        let Some(grid) = self.device.grid(groups) else {
            return Ok(None);
        };
        let (name, code) = match op {
            ReduceOp::Sum | ReduceOp::Min | ReduceOp::Max => {
                let code = match op {
                    ReduceOp::Sum => 0,
                    ReduceOp::Min => 1,
                    _ => 2,
                };
                let sg = format!("reduce_sg_{a}");
                // The subgroup form's workgroup of 256 within the device's subgroup workgroup limit.
                let fits = self.inner().caps.max_subgroup_workgroup >= WG_SIZE as u32;
                if !per_thread && fits && self.inner().kernel(&sg).is_some() {
                    (sg, code)
                } else {
                    (format!("reduce_{a}"), code)
                }
            }
            ReduceOp::ArgMin => (format!("argreduce_{a}"), 0),
            ReduceOp::ArgMax => (format!("argreduce_{a}"), 1),
        };
        let Some(kernel) = self.inner().kernel(&name) else {
            return Ok(None);
        };
        let out_dtype = if arg { DType::U32 } else { self.dtype };
        let out = self.device.alloc_storage(n_out as usize, out_dtype)?;
        if n_out > 0 {
            let push = Push::default()
                .u(n_out)
                .u(n_red)
                .u(layout.start_offset() as u32)
                .u(rank_o)
                .u(rank_r)
                .u(per_thread as u32)
                .arr(&dims_o)
                .arr(&strides_o)
                .arr(&dims_r)
                .arr(&strides_r);
            self.inner()
                .dispatch(kernel, code, &[&self.buffer, &out.buffer], &push.0, grid)?;
        }
        Ok(Some(out))
    }

    fn where_native(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Option<Self>> {
        let (Some(cbits), Some(bits)) = (ids_bits(self.dtype), elem_bits(t.dtype)) else {
            return Ok(None);
        };
        if f.dtype != t.dtype {
            return Ok(None);
        }
        let Some(kernel) = self.inner().kernel(&format!("where_c{cbits}_b{bits}")) else {
            return Ok(None);
        };
        let Some(plan) = Plan::new(layout.shape(), &[layout, t_l, f_l]) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(plan.n as usize, t.dtype)?;
        if plan.n > 0 {
            let push = Push::default()
                .u(plan.n)
                .u(plan.rank)
                .u(plan.flags)
                .u(plan.offsets[0])
                .u(plan.offsets[1])
                .u(plan.offsets[2])
                .arr(&plan.dims)
                .arr(&plan.strides[0])
                .arr(&plan.strides[1])
                .arr(&plan.strides[2]);
            self.inner().dispatch(
                kernel,
                0,
                &[&self.buffer, &t.buffer, &f.buffer, &out.buffer],
                &push.0,
                grid,
            )?;
        }
        Ok(Some(out))
    }

    /// index_select (`gather` false) or gather of this storage by `ids` along `dim`.
    fn index_native(
        &self,
        src_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        dim: usize,
        gather: bool,
    ) -> Result<Option<Self>> {
        let (Some(bits), Some(ibits)) = (elem_bits(self.dtype), ids_bits(ids.dtype)) else {
            return Ok(None);
        };
        let name = if gather { "gather" } else { "index_select" };
        let Some(kernel) = self.inner().kernel(&format!("{name}_i{ibits}_b{bits}")) else {
            return Ok(None);
        };
        let src_dims = src_l.dims();
        let ids_dims = ids_l.dims();
        if dim >= src_dims.len() || (!gather && ids_dims.len() != 1) {
            return Ok(None);
        }
        if gather && (ids_dims.len() != src_dims.len() || dim >= ids_dims.len()) {
            return Ok(None);
        }
        let (out_dims, ids_dim, ids_stride) = if gather {
            (ids_dims.to_vec(), ids_dims[dim], 0usize)
        } else {
            let mut d = src_dims.to_vec();
            d[dim] = ids_dims[0];
            (d, ids_dims[0], ids_l.stride()[0])
        };
        let n: usize = out_dims.iter().product();
        let right: usize = out_dims[dim + 1..].iter().product();
        let src_right: usize = src_dims[dim + 1..].iter().product();
        let fits = |v: usize| u32::try_from(v).is_ok();
        if ![n, right, src_right, src_dims[dim], ids_dim, ids_stride]
            .iter()
            .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let Some(grid) = self.device.grid(n.div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let Some((src, src_off)) = self.contiguous(src_l)? else {
            return Ok(None);
        };
        // index_select reads its ids by stride; gather needs them contiguous.
        let (ids_c, ids_off) = if gather {
            match ids.contiguous(ids_l)? {
                Some(c) => c,
                None => return Ok(None),
            }
        } else {
            let Ok(off) = u32::try_from(ids_l.start_offset()) else {
                return Ok(None);
            };
            (MaybeOwned::Borrowed(ids), off)
        };
        let out = self.device.alloc_storage(n, self.dtype)?;
        if n > 0 {
            let push = Push::default()
                .u(n as u32)
                .u(ids_dim as u32)
                .u(right as u32)
                .u(src_dims[dim] as u32)
                .u(src_right as u32)
                .u(src_off)
                .u(ids_off)
                .u(ids_stride as u32)
                // The shader's run-time zero (it stores zeros converted from it).
                .u(0);
            self.inner().dispatch(
                kernel,
                0,
                &[&src.buffer, &ids_c.buffer, &out.buffer],
                &push.0,
                grid,
            )?;
        }
        Ok(Some(out))
    }
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        let out = self.device.alloc_storage(self.count, self.dtype)?;
        self.inner().copy(
            device::CopyKind::Clone,
            &self.buffer,
            0,
            &out.buffer,
            0,
            self.byte_len() as u64,
        )?;
        Ok(out)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let bytes = self.inner().download(&self.buffer, 0, self.byte_len())?;
        Ok(cpu_from_bytes(self.dtype, &bytes, self.count))
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        match self.unary_native(layout, OP_AFFINE, mul as f32, add as f32, self.dtype)? {
            Some(s) => Ok(s),
            None => self.fallback("affine", |c| c.affine(layout, mul, add)),
        }
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        match self.unary_native(layout, OP_POWF, e as f32, 0.0, self.dtype)? {
            Some(s) => Ok(s),
            None => self.fallback("powf", |c| c.powf(layout, e)),
        }
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        match self.unary_native(layout, OP_ELU, alpha as f32, 0.0, self.dtype)? {
            Some(s) => Ok(s),
            None => self.fallback("elu", |c| c.elu(layout, alpha)),
        }
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        match self.reduce_native(op, layout, reduce_dims)? {
            Some(s) => Ok(s),
            None => self.fallback(op.name(), |c| c.reduce_op(op, layout, reduce_dims)),
        }
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        match self.binary_native(rhs, lhs_l, rhs_l, cmp_code(op), true)? {
            Some(s) => Ok(s),
            None => self.fallback2(rhs, "cmp", |a, b| a.cmp(op, b, lhs_l, rhs_l)),
        }
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            let mut out = self
                .device
                .alloc_storage(layout.shape().elem_count(), dtype)?;
            if self.copy_strided_native(&mut out, 0, layout)? {
                return Ok(out);
            }
        } else if let Some(s) = self.unary_native(layout, 0, 0.0, 0.0, dtype)? {
            return Ok(s);
        }
        self.fallback("to_dtype", |c| c.to_dtype(layout, dtype))
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if let Some(code) = unary_code(B::NAME) {
            if let Some(s) = self.unary_native(layout, code, 0.0, 0.0, self.dtype)? {
                return Ok(s);
            }
        }
        self.fallback(B::NAME, |c| c.unary_impl::<B>(layout))
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if let Some(code) = binary_code(B::NAME) {
            if let Some(s) = self.binary_native(rhs, lhs_l, rhs_l, code, false)? {
                return Ok(s);
            }
        }
        self.fallback2(rhs, B::NAME, |a, b| a.binary_impl::<B>(b, lhs_l, rhs_l))
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        match self.where_native(layout, t, t_l, f, f_l)? {
            Some(s) => Ok(s),
            None => self.fallback3(t, f, "where_cond", |c, t, f| {
                c.where_cond(layout, t, t_l, f, f_l)
            }),
        }
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        if let Some(s) = self.conv1d_native(l, kernel, kernel_l, params)? {
            return Ok(s);
        }
        self.fallback2(kernel, "conv1d", |a, k| a.conv1d(l, k, kernel_l, params))
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        if let Some(s) = self.conv_transpose1d_native(l, kernel, kernel_l, params)? {
            return Ok(s);
        }
        self.fallback2(kernel, "conv_transpose1d", |a, k| {
            a.conv_transpose1d(l, k, kernel_l, params)
        })
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        if let Some(s) = self.conv2d_native(l, kernel, kernel_l, params)? {
            return Ok(s);
        }
        self.fallback2(kernel, "conv2d", |a, k| a.conv2d(l, k, kernel_l, params))
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        self.fallback2(kernel, "conv_transpose2d", |a, k| {
            a.conv_transpose2d(l, k, kernel_l, params)
        })
    }

    fn avg_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        if let Some(out) = self.pool2d_native(l, k, s, false)? {
            return Ok(out);
        }
        self.fallback("avg_pool2d", |c| c.avg_pool2d(l, k, s))
    }

    fn max_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        if let Some(out) = self.pool2d_native(l, k, s, true)? {
            return Ok(out);
        }
        self.fallback("max_pool2d", |c| c.max_pool2d(l, k, s))
    }

    fn upsample_nearest1d(&self, l: &Layout, sz: usize) -> Result<Self> {
        if let Some(out) = self.upsample_native(l, 1, sz, None)? {
            return Ok(out);
        }
        self.fallback("upsample_nearest1d", |c| c.upsample_nearest1d(l, sz))
    }

    fn upsample_nearest2d(&self, l: &Layout, h: usize, w: usize) -> Result<Self> {
        if let Some(out) = self.upsample_native(l, h, w, None)? {
            return Ok(out);
        }
        self.fallback("upsample_nearest2d", |c| c.upsample_nearest2d(l, h, w))
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        if let Some(out) = self.upsample_native(l, h, w, Some((align_corners, scale_h, scale_w)))? {
            return Ok(out);
        }
        self.fallback("upsample_bilinear2d", |c| {
            c.upsample_bilinear2d(l, h, w, align_corners, scale_h, scale_w)
        })
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        match self.index_native(l, ids, ids_l, dim, true)? {
            Some(s) => Ok(s),
            None => self.fallback2(ids, "gather", |s, i| s.gather(l, i, ids_l, dim)),
        }
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        note_fallback("scatter_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.scatter_set(
            l,
            &ids.to_cpu_storage()?,
            ids_l,
            &src.to_cpu_storage()?,
            src_l,
            dim,
        )?;
        self.overwrite_from_cpu(&cpu)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        note_fallback("scatter_add_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.scatter_add_set(
            l,
            &ids.to_cpu_storage()?,
            ids_l,
            &src.to_cpu_storage()?,
            src_l,
            dim,
        )?;
        self.overwrite_from_cpu(&cpu)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        match self.index_native(l, ids, ids_l, dim, false)? {
            Some(s) => Ok(s),
            None => self.fallback2(ids, "index_select", |s, i| s.index_select(i, l, ids_l, dim)),
        }
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        self.fallback3(ids, src, "index_add", |s, i, x| {
            s.index_add(l, i, ids_l, x, src_l, dim)
        })
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if let Some(s) = self.matmul_native(rhs, bmnk, lhs_l, rhs_l)? {
            return Ok(s);
        }
        self.fallback2(rhs, "matmul", |a, b| a.matmul(b, bmnk, lhs_l, rhs_l))
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if dst.dtype == self.dtype && self.copy_strided_native(dst, dst_offset, src_l)? {
            return Ok(());
        }
        note_fallback("copy_strided_src");
        let src = self.to_cpu_storage()?;
        let mut cpu = dst.to_cpu_storage()?;
        src.copy_strided_src(&mut cpu, dst_offset, src_l)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        let n = d1 * d2;
        let fits = [n, d2, src_s, dst_s, src_o, dst_o]
            .iter()
            .all(|v| u32::try_from(*v).is_ok());
        let kernel =
            elem_bits(self.dtype).and_then(|b| self.inner().kernel(&format!("copy2d_b{b}")));
        let grid = self.device.grid(n.div_ceil(WG_SIZE));
        if let (true, true, Some(kernel), Some(grid)) =
            (fits, dst.dtype == self.dtype, kernel, grid)
        {
            if n > 0 {
                let push = Push::default()
                    .u(n as u32)
                    .u(d2 as u32)
                    .u(src_s as u32)
                    .u(dst_s as u32)
                    .u(src_o as u32)
                    .u(dst_o as u32);
                self.inner()
                    .dispatch(kernel, 0, &[&self.buffer, &dst.buffer], &push.0, grid)?;
            }
            return Ok(());
        }
        note_fallback("copy2d");
        let src = self.to_cpu_storage()?;
        let mut cpu = dst.to_cpu_storage()?;
        src.copy2d(&mut cpu, d1, d2, src_s, dst_s, src_o, dst_o)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn const_set(&mut self, v: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        let bits: u64 = match v {
            Scalar::U8(v) => v as u64,
            Scalar::U32(v) => v as u64,
            Scalar::I16(v) => v as u16 as u64,
            Scalar::I32(v) => v as u32 as u64,
            Scalar::I64(v) => v as u64,
            Scalar::BF16(v) => v.to_bits() as u64,
            Scalar::F16(v) => v.to_bits() as u64,
            Scalar::F32(v) => v.to_bits() as u64,
            Scalar::F64(v) => v.to_bits(),
            Scalar::F8E4M3(v) => v.to_bits() as u64,
        };
        let kernel = elem_bits(self.dtype).and_then(|b| self.inner().kernel(&format!("fill_b{b}")));
        let plan = Plan::new(l.shape(), &[l]);
        if let (Some(kernel), Some(plan), true) = (kernel, plan, v.dtype() == self.dtype) {
            if let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) {
                if plan.n > 0 {
                    let push = Push::default()
                        .u(plan.n)
                        .u(plan.rank)
                        .u(plan.flags)
                        .u(plan.offsets[0])
                        .u(bits as u32)
                        .u((bits >> 32) as u32)
                        .arr(&plan.dims)
                        .arr(&plan.strides[0]);
                    self.inner()
                        .dispatch(kernel, 0, &[&self.buffer], &push.0, grid)?;
                }
                return Ok(());
            }
        }
        note_fallback("const_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.const_set(v, l)?;
        self.overwrite_from_cpu(&cpu)
    }
}

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(ordinal: usize) -> Result<Self> {
        Ok(Self {
            inner: device::device(ordinal)?,
            scratch: Default::default(),
        })
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Vulkan {
            gpu_id: self.inner.info.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<VulkanStorage> {
        let storage = self.alloc_storage(shape.elem_count(), dtype)?;
        self.inner.zero(&storage.buffer)?;
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<VulkanStorage> {
        self.alloc_storage(shape.elem_count(), dtype)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, data: &[T]) -> Result<VulkanStorage> {
        // SAFETY: plain-old-data elements viewed as their bytes, borrowed from `data`.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_new(bytes, data.len(), T::DTYPE)
    }

    fn storage_from_cpu_storage(&self, cpu: &CpuStorage) -> Result<VulkanStorage> {
        let (bytes, count) = cpu_bytes(cpu);
        self.upload_new(bytes, count, cpu.dtype())
    }

    fn storage_from_cpu_storage_owned(&self, cpu: CpuStorage) -> Result<VulkanStorage> {
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<VulkanStorage> {
        use rand::Rng;
        note_fallback("rand_uniform");
        let n = shape.elem_count();
        let values: Vec<f64> = {
            let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
            (0..n)
                .map(|_| lo + (up - lo) * rng.1.random::<f64>())
                .collect()
        };
        self.storage_from_cpu_storage_owned(random_storage(values, dtype, "rand_uniform")?)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<VulkanStorage> {
        use rand_distr::Distribution;
        note_fallback("rand_normal");
        let n = shape.elem_count();
        let normal = rand_distr::Normal::new(mean, std).map_err(Error::wrap)?;
        let values: Vec<f64> = {
            let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
            (0..n).map(|_| normal.sample(&mut rng.1)).collect()
        };
        self.storage_from_cpu_storage_owned(random_storage(values, dtype, "rand_normal")?)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        use rand::SeedableRng;
        let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
        *rng = (seed, rand::rngs::StdRng::seed_from_u64(seed));
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(self.inner.rng.lock().unwrap_or_else(|e| e.into_inner()).0)
    }

    fn synchronize(&self) -> Result<()> {
        self.inner.wait_idle()
    }
}

/// Random values, generated on the host, in a float dtype.
fn random_storage(values: Vec<f64>, dtype: DType, op: &str) -> Result<CpuStorage> {
    Ok(match dtype {
        DType::F32 => CpuStorage::F32(values.into_iter().map(|v| v as f32).collect()),
        DType::F64 => CpuStorage::F64(values),
        DType::F16 => CpuStorage::F16(values.into_iter().map(half::f16::from_f64).collect()),
        DType::BF16 => CpuStorage::BF16(values.into_iter().map(half::bf16::from_f64).collect()),
        _ => crate::bail!("{op}: unsupported dtype {dtype:?}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Tensor};

    #[test]
    fn transfer_between_logical_devices() -> Result<()> {
        let src = crate::test_utils::vulkan_test_device()?;
        let Device::Vulkan(dev) = &src else {
            unreachable!()
        };
        // A second logical device even on hosts with a single physical GPU.
        let dst = Device::Vulkan(VulkanDevice {
            inner: device::private_device(dev.inner.info.ordinal)?,
            scratch: Default::default(),
        });
        assert!(!src.same_device(&dst));
        let values = Tensor::arange(0f32, 60., &src)?.reshape((10, 6))?;
        let view = values.to_dtype(DType::F16)?.narrow(0, 2, 5)?.t()?;
        let moved = view.to_device(&dst)?;
        assert!(moved.device().same_device(&dst));
        assert_eq!(view.stride(), moved.stride());
        let back = moved.to_dtype(DType::F32)?.to_device(&src)?;
        assert_eq!(
            back.to_vec2::<f32>()?,
            values.narrow(0, 2, 5)?.t()?.to_vec2::<f32>()?
        );
        let empty = Tensor::zeros(0, DType::U8, &src)?.to_device(&dst)?;
        assert!(empty.to_vec1::<u8>()?.is_empty());
        // A second staging chunk with a byte count that is not a multiple of four.
        let n = (16 << 20) + 3;
        let mut bytes = vec![0u8; n];
        bytes[1] = 7;
        bytes[n - 4..].copy_from_slice(&[8, 9, 10, 11]);
        let large = Tensor::from_slice(&bytes, n, &dst)?.to_device(&src)?;
        assert_eq!(large.to_vec1::<u8>()?, bytes);
        Ok(())
    }

    #[test]
    fn scratch_is_bounded_and_reused_by_clones() -> Result<()> {
        let Device::Vulkan(dev) = crate::test_utils::vulkan_test_device()? else {
            unreachable!()
        };
        let clone = dev.clone();
        let mut allocation = None;
        assert!(dev.with_scratch(4097, |b| {
            assert!(b.size() >= 4097);
            allocation = Some((b.vk_buffer(), b.offset()));
            Ok(())
        })?);
        assert!(!clone.with_scratch(SCRATCH_BYTES + 1, |_| unreachable!())?);
        assert!(clone.with_scratch(1024, |b| {
            assert_eq!(allocation, Some((b.vk_buffer(), b.offset())));
            Ok(())
        })?);
        Ok(())
    }

    /// A new block that would pass the memory budget gives the kept blocks back first, on a driver that would not
    /// refuse it: here the budget is capped just past what the process uses, with a block kept.
    #[test]
    fn a_new_block_past_the_budget_gives_the_kept_ones_back() -> Result<()> {
        let ordinal = std::env::var("CANDLE_VULKAN_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let inner = device::private_device(ordinal)?;
        if inner.memory_budget().is_none() {
            println!("{}: no memory budget", inner.info.name);
            return Ok(());
        }
        let device = Device::Vulkan(VulkanDevice {
            inner: inner.clone(),
            scratch: Default::default(),
        });
        // 40 MiB, a dedicated block, freed and kept
        let a = Tensor::zeros(10 << 20, crate::DType::F32, &device)?;
        device.synchronize()?;
        drop(a);
        device.synchronize()?;
        assert!(inner.kept_bytes() >= 40 << 20);
        // under the budget: a block of another class is made beside the kept one
        let b = Tensor::zeros(15 << 20, crate::DType::F32, &device)?;
        device.synchronize()?;
        assert_eq!(inner.budget_trims(), 0);
        assert!(inner.kept_bytes() >= 40 << 20);
        drop(b);
        device.synchronize()?;
        // the budget capped at what the process uses: a block of a third class gives the kept ones back first
        let (_, usage) = inner.memory_budget().expect("a budget");
        inner.set_budget_cap(usage + (16 << 20));
        let c = Tensor::zeros(20 << 20, crate::DType::F32, &device)?;
        device.synchronize()?;
        inner.set_budget_cap(0);
        assert_eq!(inner.budget_trims(), 1);
        assert_eq!(inner.kept_bytes(), 0);
        assert_eq!(c.dims(), [20 << 20]);
        Ok(())
    }

    /// A failed submission loses the work recorded before it: the op that submitted gets the
    /// error, and every later op and read on the device fails too, rather than read stale data.
    #[test]
    fn a_failed_submit_is_sticky() -> Result<()> {
        let ordinal = std::env::var("CANDLE_VULKAN_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let inner = device::private_device(ordinal)?;
        let device = Device::Vulkan(VulkanDevice {
            inner: inner.clone(),
            scratch: Default::default(),
        });
        let x = Tensor::arange(0f32, 8., &device)?;
        let y = (x.exp()? + 1.)?;
        assert_eq!(y.to_vec1::<f32>()?.len(), 8);
        // Work recorded, then a submission that fails.
        let z = (&y * 2.)?;
        inner.fail_next_submit();
        let err = device.synchronize().unwrap_err().to_string();
        assert!(err.contains("submitting"), "{err}");
        // z's result was lost: reading it fails, as does every later op.
        let err = z.to_vec1::<f32>().unwrap_err().to_string();
        assert!(err.contains("no more work"), "{err}");
        assert!((&y + 1.).is_err());
        assert!(Tensor::zeros(4, DType::F32, &device).is_err());
        assert!(Tensor::new(&[1f32, 2.], &device).is_err());
        assert!(device.synchronize().is_err());
        Ok(())
    }

    /// The hazard rules: a barrier before a command that reads what one since the last barrier wrote (RAW), writes
    /// what one read (WAR) or wrote (WAW), including a part of one range overlapping another of the same block; none
    /// between commands of disjoint ranges, or for a range a command both reads and writes itself.
    #[test]
    fn hazards_order_what_must_wait() {
        use ash::vk::Handle;
        let block = ash::vk::Buffer::from_raw(1);
        let other = ash::vk::Buffer::from_raw(2);
        let (a, b, c, d) = (
            (block, 0, 256),
            (block, 256, 512),
            (block, 512, 768),
            (other, 0, 256),
        );
        let mut h = device::Hazards::new();
        // The first command of a batch always waits.
        assert!(h.order(&[a], &[b]));
        // Independent: reads a (read before), writes c (untouched).
        assert!(!h.order(&[a], &[c]));
        // Read after write.
        assert!(h.order(&[b], &[d]));
        // Write after read: b was read since the barrier.
        assert!(h.order(&[d], &[b]));
        // Write after write.
        assert!(h.order(&[], &[b]));
        // A range overlapping b in part, in the same block; then one in another block at the same offsets.
        assert!(h.order(&[], &[(block, 300, 400)]));
        assert!(!h.order(&[], &[(other, 300, 400)]));
        // A buffer bound twice, read and written by one command: no hazard against itself.
        assert!(!h.order(
            &[(block, 1024, 1280), (block, 1024, 1280)],
            &[(block, 1024, 1280)]
        ));
        // Owed after a transfer: the next command waits whatever it touches.
        h.owe();
        assert!(h.order(&[(block, 4096, 4352)], &[(block, 8192, 8448)]));
    }

    /// Reusing x for an independent result while an earlier dispatch reads it
    /// needs a write-after-read barrier. Host-visible memory cannot do this.
    #[test]
    fn only_queue_ordered_ranges_are_recycled_before_submit() -> Result<()> {
        let ordinal = std::env::var("CANDLE_VULKAN_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let inner = device::private_device(ordinal)?;
        let device = Device::Vulkan(VulkanDevice {
            inner: inner.clone(),
            scratch: Default::default(),
        });
        let address = |t: &Tensor| {
            let (s, _) = t.storage_and_layout();
            let crate::Storage::Vulkan(s) = &*s else {
                unreachable!()
            };
            (s.buffer.vk_buffer(), s.buffer.offset())
        };
        let x = Tensor::arange(0f32, 1024., &device)?;
        let y = Tensor::arange(1f32, 1025., &device)?;
        device.synchronize()?;
        let addr = address(&x);
        let first = x.sqr()?;
        drop(x);
        let start = inner.barrier_count();
        let second = y.neg()?;
        assert_eq!(address(&second) == addr, !inner.uma);
        assert_eq!(inner.barrier_count() - start, u64::from(!inner.uma));
        let a = first.to_vec1::<f32>()?;
        let b = second.to_vec1::<f32>()?;
        for i in 0..1024 {
            assert_eq!(a[i], (i * i) as f32);
            assert_eq!(b[i], -((i + 1) as f32));
        }
        Ok(())
    }

    /// The barriers recorded on a device: none between dispatches of one input to separate outputs, one before a
    /// dispatch that reads what another wrote.
    #[test]
    fn independent_dispatches_share_a_barrier() -> Result<()> {
        let ordinal = std::env::var("CANDLE_VULKAN_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let inner = device::private_device(ordinal)?;
        let device = Device::Vulkan(VulkanDevice {
            inner: inner.clone(),
            scratch: Default::default(),
        });
        let x = Tensor::arange(0f32, 64., &device)?;
        device.synchronize()?;
        let start = inner.barrier_count();
        // Three reads of x to three outputs: one barrier, the batch's first.
        let (p, q, r) = (x.exp()?, x.sin()?, x.cos()?);
        assert_eq!(inner.barrier_count() - start, 1);
        // A read of p's output waits for it.
        let s = (&p + &q)?;
        assert_eq!(inner.barrier_count() - start, 2);
        // An in-place write of r, which nothing read since the barrier: no wait. Of p, which s read: a wait.
        r.const_set(1f32.into())?;
        assert_eq!(inner.barrier_count() - start, 2);
        p.const_set(2f32.into())?;
        assert_eq!(inner.barrier_count() - start, 3);
        // The device's exp and sin, within a few ulps of the CPU's.
        assert!((s.to_vec1::<f32>()?[1] - (1f32.exp() + 1f32.sin())).abs() < 1e-5);
        assert_eq!(r.to_vec1::<f32>()?[0], 1.0);
        Ok(())
    }
}
