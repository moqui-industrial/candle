//! Quantized tensors on a Vulkan device.
//!
//! The blocks of a type the device has kernels for (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, IQ4_NL, IQ4_XS and the
//! grid quantizations IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS and IQ1_M,
//! where it has 8- and 16-bit storage and integers) live in device memory, as the file has them, and their products,
//! dequantization, embedding lookups and experts' products run there (`vulkan_backend::quant`). An F32, F16 or BF16
//! tensor is a dense storage of its dtype. The blocks of any other type (Q8_1, Q8_K) stay on the host, and their ops
//! run on the CPU, each counted as a fallback (`candle_core::vulkan::fallback_counts`). Quantizing runs on the CPU
//! too. The tensor reports its Vulkan device either way.

use super::{GgmlDType, QuantizedType};
use crate::backend::{BackendDevice, BackendStorage};
use crate::vulkan_shared::note_fallback;
use crate::{CpuStorage, DType, Layout, Result, Shape, VulkanDevice, VulkanStorage};
use std::borrow::Cow;

enum Data {
    /// The blocks on the device: a `u8` storage of their bytes, or for F32, F16 and BF16 a storage of that dtype.
    Device(VulkanStorage),
    /// The blocks on the host, for a type the device has no kernels for.
    Host(Box<dyn QuantizedType>),
}

pub struct QVulkanStorage {
    dtype: GgmlDType,
    device: VulkanDevice,
    data: Data,
    pub(super) q8_single_rows: bool,
}

/// The dense dtype of a GGML float type.
fn dense_dtype(dtype: GgmlDType) -> Option<DType> {
    match dtype {
        GgmlDType::F32 => Some(DType::F32),
        GgmlDType::F16 => Some(DType::F16),
        GgmlDType::BF16 => Some(DType::BF16),
        _ => None,
    }
}

/// Blocks on the host, borrowed or read from the device.
pub enum HostBlocks<'a> {
    Borrowed(&'a dyn QuantizedType),
    Owned(Box<dyn QuantizedType>),
}

impl<'a> std::ops::Deref for HostBlocks<'a> {
    type Target = dyn QuantizedType + 'a;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(b) => *b,
            Self::Owned(b) => b.as_ref(),
        }
    }
}

impl QVulkanStorage {
    /// The storage of `bytes` of blocks of `dtype`: on the device where it has kernels for the type, else on the host.
    pub fn from_data(device: &VulkanDevice, dtype: GgmlDType, bytes: &[u8]) -> Result<Self> {
        let data = if let Some(dense) = dense_dtype(dtype) {
            let count = bytes.len() / dense.size_in_bytes();
            Data::Device(device.storage_from_bytes(bytes, count, dense)?)
        } else if crate::vulkan::quant_supports(device, dtype) {
            Data::Device(device.storage_from_bytes(bytes, bytes.len(), DType::U8)?)
        } else {
            Data::Host(dtype.from_data(Cow::Borrowed(bytes)))
        };
        Ok(Self {
            dtype,
            device: device.clone(),
            data,
            q8_single_rows: false,
        })
    }

    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let host = dtype.cpu_zeros(elem_count);
        Self::from_host(device, host)
    }

    fn from_host(device: &VulkanDevice, host: Box<dyn QuantizedType>) -> Result<Self> {
        // SAFETY: the blocks are `storage_size_in_bytes` initialized bytes at `as_ptr`, borrowed from `host`.
        let bytes =
            unsafe { std::slice::from_raw_parts(host.as_ptr(), host.storage_size_in_bytes()) };
        let dtype = host.dtype();
        if dense_dtype(dtype).is_some() || crate::vulkan::quant_supports(device, dtype) {
            Self::from_data(device, dtype, bytes)
        } else {
            Ok(Self {
                dtype,
                device: device.clone(),
                data: Data::Host(host),
                q8_single_rows: false,
            })
        }
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    /// Whether the blocks are in device memory.
    pub fn on_device(&self) -> bool {
        matches!(self.data, Data::Device(_))
    }

    /// The blocks on the host: borrowed where they live there, else read from the device.
    pub fn host(&self) -> Result<HostBlocks<'_>> {
        match &self.data {
            Data::Host(h) => Ok(HostBlocks::Borrowed(h.as_ref())),
            Data::Device(s) => Ok(HostBlocks::Owned(
                self.dtype.from_data(Cow::Owned(s.to_bytes()?)),
            )),
        }
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        match &self.data {
            Data::Host(h) => h.storage_size_in_bytes(),
            Data::Device(s) => s.byte_len(),
        }
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        match &self.data {
            Data::Host(h) => {
                // SAFETY: the blocks are `storage_size_in_bytes` initialized bytes at `as_ptr`, borrowed from `h`.
                let bytes =
                    unsafe { std::slice::from_raw_parts(h.as_ptr(), h.storage_size_in_bytes()) };
                Ok(Cow::Borrowed(bytes))
            }
            Data::Device(s) => Ok(Cow::Owned(s.to_bytes()?)),
        }
    }

    fn quantized_host(&self, f: impl FnOnce(&mut dyn QuantizedType) -> Result<()>) -> Result<Self> {
        let mut host = self.dtype.cpu_zeros(self.elem_count());
        f(host.as_mut())?;
        Self::from_host(&self.device, host)
    }

    fn elem_count(&self) -> usize {
        self.storage_size_in_bytes() / self.dtype.type_size() * self.dtype.block_size()
    }

    pub fn quantize(&mut self, src: &VulkanStorage) -> Result<()> {
        note_fallback("quantize");
        let src = src.to_cpu_storage()?;
        self.quantize_onto(&src)
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &VulkanStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        note_fallback("quantize");
        let src = src.to_cpu_storage()?;
        self.quantize_imatrix_onto(&src, imatrix_weights, n_per_row)
    }

    pub fn quantize_onto(&mut self, src: &CpuStorage) -> Result<()> {
        let src = src.as_slice::<f32>()?;
        *self = self.quantized_host(|h| h.from_float(src))?;
        Ok(())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        let src = src.as_slice::<f32>()?;
        *self = self.quantized_host(|h| h.from_float_imatrix(src, imatrix_weights, n_per_row))?;
        Ok(())
    }

    /// The tensor dequantized to f32, as rows of `cols` (its last dim).
    pub fn dequantize(&self, elem_count: usize, cols: usize) -> Result<VulkanStorage> {
        match &self.data {
            Data::Device(s) if dense_dtype(self.dtype).is_some() => {
                s.to_dtype(&Layout::contiguous(elem_count), DType::F32)
            }
            Data::Device(s) => {
                let cols = if cols > 0 && elem_count.is_multiple_of(cols) {
                    cols
                } else {
                    elem_count
                };
                let rows = elem_count.checked_div(cols).unwrap_or(0);
                if let Some(out) = s.qrows(self.dtype, (rows, cols), None, rows)? {
                    return Ok(out);
                }
                note_fallback("dequantize");
                let cpu = self.host()?.dequantize(elem_count)?;
                self.device.storage_from_cpu_storage_owned(cpu)
            }
            Data::Host(h) => {
                note_fallback("dequantize");
                let cpu = h.dequantize(elem_count)?;
                self.device.storage_from_cpu_storage_owned(cpu)
            }
        }
    }

    /// The rows `ids` names (u32 on this device, contiguous; i32 ids read as u32, a negative one out of range) of the
    /// `(rows, hidden)` tensor, dequantized to f32.
    pub fn embedding(
        &self,
        ids: &VulkanStorage,
        ids_l: &Layout,
        rows: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        let count = ids_l.shape().elem_count();
        match &self.data {
            Data::Device(s) if dense_dtype(self.dtype).is_some() => {
                let table = Layout::contiguous((rows, hidden));
                let picked = s.index_select(ids, &table, ids_l, 0)?;
                picked.to_dtype(&Layout::contiguous((count, hidden)), DType::F32)
            }
            Data::Device(s) => {
                if ids_l.is_contiguous() && matches!(ids.dtype(), DType::U32 | DType::I32) {
                    if let Some(out) = s.qrows(
                        self.dtype,
                        (rows, hidden),
                        Some((ids, ids_l.start_offset())),
                        count,
                    )? {
                        return Ok(out);
                    }
                }
                self.embedding_on_host(ids, ids_l, rows, hidden)
            }
            Data::Host(_) => self.embedding_on_host(ids, ids_l, rows, hidden),
        }
    }

    fn embedding_on_host(
        &self,
        ids: &VulkanStorage,
        ids_l: &Layout,
        rows: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        note_fallback("qembedding");
        let ids = ids.to_cpu_storage()?;
        let ids = match (ids_l.contiguous_offsets(), &ids) {
            // i32 ids read as u32, as on the device
            (Some((a, b)), crate::CpuStorage::I32(v)) => {
                v[a..b].iter().map(|&i| i as u32).collect()
            }
            (Some((a, b)), _) => ids.as_slice::<u32>()?[a..b].to_vec(),
            (None, _) => crate::bail!("qembedding: ids are not contiguous"),
        };
        let cpu = self.host()?.embedding(&ids, rows, hidden)?;
        self.device.storage_from_cpu_storage_owned(cpu)
    }

    /// [`Self::fwd`] with `r` (f32, contiguous, the result's shape) added as the result is stored, for a few rows of
    /// x (a decode step) of a type with kernels: None where it does not apply.
    pub fn fwd_add(
        &self,
        self_shape: &Shape,
        x: &VulkanStorage,
        x_l: &Layout,
        r: &VulkanStorage,
        r_l: &Layout,
    ) -> Result<Option<VulkanStorage>> {
        let (n, k) = self_shape.dims2()?;
        let Data::Device(s) = &self.data else {
            return Ok(None);
        };
        if x_l.dims().last() != Some(&k) || x.dtype() != DType::F32 {
            return Ok(None);
        }
        s.qmatmul_add(self.dtype, (n, k), x, x_l, r, r_l)
    }

    /// `x @ self.T` for the `(n, k)` tensor: the result in x's dtype and shape, its last dim `n`. None where it has no
    /// kernel (the caller runs it on the CPU).
    pub fn fwd(
        &self,
        self_shape: &Shape,
        x: &VulkanStorage,
        x_l: &Layout,
    ) -> Result<Option<(VulkanStorage, Shape)>> {
        let (n, k) = self_shape.dims2()?;
        let mut out_shape = x_l.shape().dims().to_vec();
        if out_shape.last() != Some(&k) {
            crate::bail!("input tensor {x_l:?} incompatible with {self_shape:?}")
        }
        out_shape.pop();
        out_shape.push(n);
        let m = x_l.shape().elem_count() / k.max(1);
        let Data::Device(s) = &self.data else {
            return Ok(None);
        };
        if dense_dtype(self.dtype).is_some() {
            // x (m, k), cast to the weight's dtype (and made contiguous) where it differs, by the weight transposed,
            // (k, n); the result in x's dtype. The weight is never cast whole, so an f32 x meets an F16 or BF16 weight
            // in the weight's dtype: the products accumulate in f32 but the result is rounded to the weight's dtype
            // before it is cast to f32 (where the CPU keeps f32). QMatMul makes these types dense tensors, so only a
            // QTensor's own forward comes here.
            let xw = if s.dtype() != x.dtype() || !x_l.is_contiguous() {
                Some(x.to_dtype(x_l, s.dtype())?)
            } else {
                None
            };
            let (xw, x_off) = match &xw {
                Some(c) => (c, 0),
                None => (x, x_l.start_offset()),
            };
            let lhs_l = Layout::contiguous_with_offset((1, m, k), x_off);
            let rhs_l = Layout::new((1, k, n).into(), vec![n * k, 1, k], 0);
            let out = xw.matmul(s, (1, m, n, k), &lhs_l, &rhs_l)?;
            let out = if out.dtype() == x.dtype() {
                out
            } else {
                out.to_dtype(&Layout::contiguous((m, n)), x.dtype())?
            };
            return Ok(Some((out, out_shape.into())));
        }
        Ok(s.qmatmul(self.dtype, (n, k), x, x_l, self.q8_single_rows)?
            .map(|out| (out, out_shape.into())))
    }

    /// The experts' products of a prompt (`moe_mmq_forward`): the `(experts, n, k)` tensor, x `(rows, k)` (a row per
    /// token, or per choice), the routing grouped by `groups`. `(tokens * topk, n)` f32, or None where it has no kernel.
    pub fn moe_mm_forward(
        &self,
        self_shape: &Shape,
        x: &VulkanStorage,
        x_l: &Layout,
        groups: &crate::vulkan::MoeTiles,
        per_choice: bool,
    ) -> Result<Option<VulkanStorage>> {
        let Data::Device(s) = &self.data else {
            return Ok(None);
        };
        let (experts, n, k) = self_shape.dims3()?;
        s.qmoe_mm(self.dtype, (experts, n, k), x, x_l, groups, per_choice)
    }

    /// The experts' products of `indexed_moe_forward`: the `(experts, n, k)` tensor, x `(tokens, x_rows, k)`, ids
    /// `(tokens, topk)` u32. None where it has no kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_moe_forward(
        &self,
        self_shape: &Shape,
        x: &VulkanStorage,
        x_l: &Layout,
        ids: &VulkanStorage,
        ids_l: &Layout,
    ) -> Result<Option<(VulkanStorage, Shape)>> {
        let Data::Device(s) = &self.data else {
            return Ok(None);
        };
        let (experts, n, k) = self_shape.dims3()?;
        let (tokens, x_rows, xk) = x_l.shape().dims3()?;
        let (ids_tokens, topk) = ids_l.shape().dims2()?;
        if xk != k || ids_tokens != tokens || (x_rows != 1 && x_rows != topk) {
            crate::bail!(
                "indexed_moe_forward: input {:?} and ids {:?} do not fit weights {self_shape:?}",
                x_l.shape(),
                ids_l.shape(),
            )
        }
        Ok(s.qmoe(
            self.dtype,
            (experts, n, k),
            x,
            x_l,
            (tokens, x_rows),
            ids,
            ids_l,
            topk,
        )?
        .map(|out| (out, Shape::from((tokens, topk, n)))))
    }
}
