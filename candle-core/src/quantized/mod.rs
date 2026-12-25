use crate::{
    backend::BackendStorage, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use iq_grid_quants::{
    BlockIQ1m, BlockIQ1s, BlockIQ2s, BlockIQ2xs, BlockIQ2xxs, BlockIQ3s, BlockIQ3xxs,
};
use iq_quants::{BlockIQ4nl, BlockIQ4xs};
use k_quants::*;
use memmap2::Mmap;
use std::borrow::Cow;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod ggml_file;
pub mod gguf_file;
pub mod imatrix_file;
pub mod iq_grid_quants;
mod iq_grid_tables;
pub mod iq_quants;
pub mod k_quants;
pub mod mxfp4;
#[cfg(target_arch = "x86_64")]
mod q3k_expert;
use mxfp4::BlockMXFP4;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(feature = "metal")]
pub use metal::MoeGroups;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod moe_rows;
#[cfg(target_arch = "x86_64")]
mod quantize_x86;
pub mod repack;
#[cfg(target_arch = "x86_64")]
pub(crate) mod repack_x86;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}
pub mod vulkan;

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "neon")
))]
pub mod neon;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
use half::{bf16, f16};

pub use k_quants::GgmlType;

fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

fn owned<T: k_quants::GgmlType + Send + Sync + 'static>(blocks: Vec<T>) -> Box<dyn QuantizedType> {
    Box::new(Blocks::Owned(blocks))
}

/// A window of `map` as quantized blocks, checked to hold whole blocks, to start on one and to lie inside the map.
fn mapped_blocks<T: k_quants::GgmlType + Send + Sync + 'static>(
    map: Arc<Mmap>,
    range: Range<usize>,
) -> Result<Box<dyn QuantizedType>> {
    let type_size = std::mem::size_of::<T>();
    if range.start > range.end || range.end > map.len() {
        crate::bail!(
            "a mapped {:?} window {range:?} is not inside the {} byte mapping",
            T::DTYPE,
            map.len()
        )
    }
    if !range.len().is_multiple_of(type_size) {
        crate::bail!(
            "a mapped {:?} window of {} bytes is not a whole number of {type_size} byte blocks",
            T::DTYPE,
            range.len()
        )
    }
    // `from_raw_parts` needs the pointer aligned, so the map's base counts, not only the offset.
    let align = std::mem::align_of::<T>();
    let addr = map.as_ptr() as usize + range.start;
    if !addr.is_multiple_of(align) {
        crate::bail!(
            "a mapped {:?} window starts at {addr:#x}, which is not {align}-byte aligned",
            T::DTYPE
        )
    }
    Ok(Box::new(Blocks::Mapped {
        map,
        start: range.start,
        len: range.len() / type_size,
        _marker: PhantomData::<T>,
    }))
}

pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    #[allow(dead_code)]
    repacked_qs: repack::PackedCache,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
            Device::Vulkan(device) => Ok(QStorage::Vulkan(vulkan::QVulkanStorage::zeros(
                device, elem_count, dtype,
            )?)),
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
    Vulkan(vulkan::QVulkanStorage),
}

/// Lossless encodings for formats without direct CUDA or Metal kernels. Only
/// the new blocks are uploaded so the device keeps a single quantized copy.
#[cfg(any(feature = "cuda", feature = "metal", test))]
enum GpuRepack {
    IQ1M(Vec<BlockIQ1m>),
    Q4_0(Vec<BlockQ4_0>),
}

#[cfg(any(feature = "cuda", feature = "metal", test))]
impl GpuRepack {
    fn from_blocks<T: GgmlType + 'static>(blocks: &[T]) -> Result<Option<Self>> {
        // GgmlType is public, so a DTYPE alone cannot justify casting T.
        fn checked<U: GgmlType + 'static>(block: &dyn std::any::Any) -> Result<&U> {
            block.downcast_ref::<U>().ok_or_else(|| {
                crate::Error::Msg(format!("unexpected block type for {:?}", U::DTYPE))
            })
        }
        match T::DTYPE {
            GgmlDType::MXFP4 => crate::bail!("MXFP4 requires CPU or Vulkan storage"),
            GgmlDType::IQ1S => {
                let mut out = Vec::with_capacity(blocks.len());
                for b in blocks {
                    out.push(checked::<BlockIQ1s>(b)?.to_iq1m());
                }
                Ok(Some(Self::IQ1M(out)))
            }
            GgmlDType::Q2_0 => {
                let mut out = Vec::with_capacity(2 * blocks.len());
                for b in blocks {
                    out.extend(checked::<BlockQ2_0>(b)?.to_q4_0());
                }
                Ok(Some(Self::Q4_0(out)))
            }
            _ => Ok(None),
        }
    }
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        let data: &[u8] = &data;
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(Cow::Borrowed(data)))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::IQ4NL => metal::load_quantized(d, as_t_slice::<BlockIQ4nl>(data)),
                GgmlDType::IQ4XS => metal::load_quantized(d, as_t_slice::<BlockIQ4xs>(data)),
                GgmlDType::IQ3S => metal::load_quantized(d, as_t_slice::<BlockIQ3s>(data)),
                GgmlDType::IQ3XXS => metal::load_quantized(d, as_t_slice::<BlockIQ3xxs>(data)),
                GgmlDType::IQ2S => metal::load_quantized(d, as_t_slice::<BlockIQ2s>(data)),
                GgmlDType::IQ2XS => metal::load_quantized(d, as_t_slice::<BlockIQ2xs>(data)),
                GgmlDType::IQ2XXS => metal::load_quantized(d, as_t_slice::<BlockIQ2xxs>(data)),
                GgmlDType::IQ1M => metal::load_quantized(d, as_t_slice::<BlockIQ1m>(data)),
                GgmlDType::IQ1S => metal::load_quantized(d, as_t_slice::<BlockIQ1s>(data)),
                GgmlDType::MXFP4 => crate::bail!("MXFP4 requires CPU or Vulkan storage"),
                GgmlDType::Q2_0 => metal::load_quantized(d, as_t_slice::<BlockQ2_0>(data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::IQ4NL => cuda::load_quantized(d, as_t_slice::<BlockIQ4nl>(data)),
                GgmlDType::IQ4XS => cuda::load_quantized(d, as_t_slice::<BlockIQ4xs>(data)),
                GgmlDType::IQ3S => cuda::load_quantized(d, as_t_slice::<BlockIQ3s>(data)),
                GgmlDType::IQ3XXS => cuda::load_quantized(d, as_t_slice::<BlockIQ3xxs>(data)),
                GgmlDType::IQ2S => cuda::load_quantized(d, as_t_slice::<BlockIQ2s>(data)),
                GgmlDType::IQ2XS => cuda::load_quantized(d, as_t_slice::<BlockIQ2xs>(data)),
                GgmlDType::IQ2XXS => cuda::load_quantized(d, as_t_slice::<BlockIQ2xxs>(data)),
                GgmlDType::IQ1M => cuda::load_quantized(d, as_t_slice::<BlockIQ1m>(data)),
                GgmlDType::IQ1S => cuda::load_quantized(d, as_t_slice::<BlockIQ1s>(data)),
                GgmlDType::MXFP4 => crate::bail!("MXFP4 requires CPU or Vulkan storage"),
                GgmlDType::Q2_0 => cuda::load_quantized(d, as_t_slice::<BlockQ2_0>(data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Vulkan(d) => Ok(Self::Vulkan(vulkan::QVulkanStorage::from_data(
                d, dtype, data,
            )?)),
        }
    }

    /// Quantized CPU storage that borrows `range` of `map` instead of copying it.
    ///
    /// The mapping lives as long as the storage. Its pages are read at their first use and are page cache, reclaimed
    /// as any clean file page is, rather than a copy in anonymous memory. The storage is read-only: quantizing into it
    /// is an error. A repack (the x86 and aarch64 tiles) is built beside it at the first multiply, in memory of its own.
    pub fn from_mapped(map: Arc<Mmap>, range: Range<usize>, dtype: GgmlDType) -> Result<Self> {
        Ok(Self::Cpu(dtype.from_mapped(map, range)?))
    }

    /// CPU storage that owns `blocks`.
    pub fn from_blocks<T: k_quants::GgmlType + Send + Sync + 'static>(blocks: Vec<T>) -> Self {
        Self::Cpu(owned(blocks))
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
            QStorage::Vulkan(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
            QStorage::Vulkan(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
            QStorage::Vulkan(storage) => Device::Vulkan(storage.device().clone()),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
            QStorage::Vulkan(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?)?;
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => storage.quantize(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row)?;
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?)?;
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row)?;
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    /// The values as f32; `cols` is the last dim (the rows a Vulkan kernel walks).
    fn dequantize(&self, elem_count: usize, cols: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
            QStorage::Vulkan(storage) => Ok(Storage::Vulkan(storage.dequantize(elem_count, cols)?)),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Vulkan(storage) => storage.data(),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ4NL,
    IQ4XS,
    IQ3S,
    IQ3XXS,
    IQ2S,
    IQ2XS,
    IQ2XXS,
    IQ1M,
    IQ1S,
    MXFP4,
    Q2_0,
}

impl GgmlDType {
    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            19 => Self::IQ1S,
            39 => Self::MXFP4,
            42 => Self::Q2_0,
            29 => Self::IQ1M,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::IQ4NL => 20,
            Self::IQ4XS => 23,
            Self::IQ3S => 21,
            Self::IQ3XXS => 18,
            Self::IQ2S => 22,
            Self::IQ2XS => 17,
            Self::IQ2XXS => 16,
            Self::IQ1S => 19,
            Self::MXFP4 => 39,
            Self::Q2_0 => 42,
            Self::IQ1M => 29,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => owned(vec![f32::zeros(); elem_count]),
            Self::F16 => owned(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => owned(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => owned(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => owned(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => owned(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => owned(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => owned(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => owned(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => owned(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => owned(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => owned(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => owned(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => owned(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::IQ4NL => owned(vec![
                BlockIQ4nl::zeros();
                elem_count / BlockIQ4nl::BLCK_SIZE
            ]),
            Self::IQ4XS => owned(vec![
                BlockIQ4xs::zeros();
                elem_count / BlockIQ4xs::BLCK_SIZE
            ]),
            Self::IQ3S => owned(vec![BlockIQ3s::zeros(); elem_count / BlockIQ3s::BLCK_SIZE]),
            Self::IQ3XXS => owned(vec![
                BlockIQ3xxs::zeros();
                elem_count / BlockIQ3xxs::BLCK_SIZE
            ]),
            Self::IQ2S => owned(vec![BlockIQ2s::zeros(); elem_count / BlockIQ2s::BLCK_SIZE]),
            Self::IQ2XS => owned(vec![
                BlockIQ2xs::zeros();
                elem_count / BlockIQ2xs::BLCK_SIZE
            ]),
            Self::IQ2XXS => owned(vec![
                BlockIQ2xxs::zeros();
                elem_count / BlockIQ2xxs::BLCK_SIZE
            ]),
            Self::IQ1M => owned(vec![BlockIQ1m::zeros(); elem_count / BlockIQ1m::BLCK_SIZE]),
            Self::IQ1S => owned(vec![BlockIQ1s::zeros(); elem_count / BlockIQ1s::BLCK_SIZE]),
            Self::MXFP4 => owned(vec![
                BlockMXFP4::zeros();
                elem_count / BlockMXFP4::BLCK_SIZE
            ]),
            Self::Q2_0 => owned(vec![BlockQ2_0::zeros(); elem_count / BlockQ2_0::BLCK_SIZE]),
            Self::BF16 => owned(vec![bf16::zeros(); elem_count]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        let data: &[u8] = &data;
        match self {
            Self::F32 => owned(as_t_slice::<f32>(data).to_vec()),
            Self::F16 => owned(as_t_slice::<f16>(data).to_vec()),
            Self::Q4_0 => owned(as_t_slice::<BlockQ4_0>(data).to_vec()),
            Self::Q4_1 => owned(as_t_slice::<BlockQ4_1>(data).to_vec()),
            Self::Q5_0 => owned(as_t_slice::<BlockQ5_0>(data).to_vec()),
            Self::Q5_1 => owned(as_t_slice::<BlockQ5_1>(data).to_vec()),
            Self::Q8_0 => owned(as_t_slice::<BlockQ8_0>(data).to_vec()),
            Self::Q8_1 => owned(as_t_slice::<BlockQ8_1>(data).to_vec()),
            Self::Q2K => owned(as_t_slice::<BlockQ2K>(data).to_vec()),
            Self::Q3K => owned(as_t_slice::<BlockQ3K>(data).to_vec()),
            Self::Q4K => owned(as_t_slice::<BlockQ4K>(data).to_vec()),
            Self::Q5K => owned(as_t_slice::<BlockQ5K>(data).to_vec()),
            Self::Q6K => owned(as_t_slice::<BlockQ6K>(data).to_vec()),
            Self::Q8K => owned(as_t_slice::<BlockQ8K>(data).to_vec()),
            Self::IQ4NL => owned(as_t_slice::<BlockIQ4nl>(data).to_vec()),
            Self::IQ4XS => owned(as_t_slice::<BlockIQ4xs>(data).to_vec()),
            Self::IQ3S => owned(as_t_slice::<BlockIQ3s>(data).to_vec()),
            Self::IQ3XXS => owned(as_t_slice::<BlockIQ3xxs>(data).to_vec()),
            Self::IQ2S => owned(as_t_slice::<BlockIQ2s>(data).to_vec()),
            Self::IQ2XS => owned(as_t_slice::<BlockIQ2xs>(data).to_vec()),
            Self::IQ2XXS => owned(as_t_slice::<BlockIQ2xxs>(data).to_vec()),
            Self::IQ1M => owned(as_t_slice::<BlockIQ1m>(data).to_vec()),
            Self::IQ1S => owned(as_t_slice::<BlockIQ1s>(data).to_vec()),
            Self::MXFP4 => owned(as_t_slice::<BlockMXFP4>(data).to_vec()),
            Self::Q2_0 => owned(as_t_slice::<BlockQ2_0>(data).to_vec()),
            Self::BF16 => owned(as_t_slice::<bf16>(data).to_vec()),
        }
    }

    /// Quantized blocks borrowed from `range` of `map`: unlike [`Self::from_data`], nothing is copied, and the
    /// storage keeps the map alive and reads its pages at their first use.
    pub fn from_mapped(
        self,
        map: Arc<Mmap>,
        range: Range<usize>,
    ) -> Result<Box<dyn QuantizedType>> {
        match self {
            Self::F32 => mapped_blocks::<f32>(map, range),
            Self::F16 => mapped_blocks::<f16>(map, range),
            Self::Q4_0 => mapped_blocks::<BlockQ4_0>(map, range),
            Self::Q4_1 => mapped_blocks::<BlockQ4_1>(map, range),
            Self::Q5_0 => mapped_blocks::<BlockQ5_0>(map, range),
            Self::Q5_1 => mapped_blocks::<BlockQ5_1>(map, range),
            Self::Q8_0 => mapped_blocks::<BlockQ8_0>(map, range),
            Self::Q8_1 => mapped_blocks::<BlockQ8_1>(map, range),
            Self::Q2K => mapped_blocks::<BlockQ2K>(map, range),
            Self::Q3K => mapped_blocks::<BlockQ3K>(map, range),
            Self::Q4K => mapped_blocks::<BlockQ4K>(map, range),
            Self::Q5K => mapped_blocks::<BlockQ5K>(map, range),
            Self::Q6K => mapped_blocks::<BlockQ6K>(map, range),
            Self::Q8K => mapped_blocks::<BlockQ8K>(map, range),
            Self::IQ4NL => mapped_blocks::<BlockIQ4nl>(map, range),
            Self::IQ4XS => mapped_blocks::<BlockIQ4xs>(map, range),
            Self::IQ3S => mapped_blocks::<BlockIQ3s>(map, range),
            Self::IQ3XXS => mapped_blocks::<BlockIQ3xxs>(map, range),
            Self::IQ2S => mapped_blocks::<BlockIQ2s>(map, range),
            Self::IQ2XS => mapped_blocks::<BlockIQ2xs>(map, range),
            Self::IQ2XXS => mapped_blocks::<BlockIQ2xxs>(map, range),
            Self::IQ1M => mapped_blocks::<BlockIQ1m>(map, range),
            Self::IQ1S => mapped_blocks::<BlockIQ1s>(map, range),
            Self::MXFP4 => mapped_blocks::<BlockMXFP4>(map, range),
            Self::Q2_0 => mapped_blocks::<BlockQ2_0>(map, range),
            Self::BF16 => mapped_blocks::<bf16>(map, range),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
            Self::IQ4NL => std::mem::size_of::<BlockIQ4nl>(),
            Self::IQ4XS => std::mem::size_of::<BlockIQ4xs>(),
            Self::IQ3S => std::mem::size_of::<BlockIQ3s>(),
            Self::IQ3XXS => std::mem::size_of::<BlockIQ3xxs>(),
            Self::IQ2S => std::mem::size_of::<BlockIQ2s>(),
            Self::IQ2XS => std::mem::size_of::<BlockIQ2xs>(),
            Self::IQ2XXS => std::mem::size_of::<BlockIQ2xxs>(),
            Self::IQ1M => std::mem::size_of::<BlockIQ1m>(),
            Self::IQ1S => std::mem::size_of::<BlockIQ1s>(),
            Self::MXFP4 => std::mem::size_of::<BlockMXFP4>(),
            Self::Q2_0 => std::mem::size_of::<BlockQ2_0>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::MXFP4 => mxfp4::QK_MXFP4,
            Self::Q2_0 => k_quants::QK2_0,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => k_quants::QK_K,
            Self::IQ4NL => iq_quants::QK4_NL,
            Self::IQ4XS => k_quants::QK_K,
            Self::IQ3S
            | Self::IQ3XXS
            | Self::IQ2S
            | Self::IQ2XS
            | Self::IQ2XXS
            | Self::IQ1M
            | Self::IQ1S => k_quants::QK_K,
        }
    }

    /// Whether blocks of this type only come from files: there is no quantizer for it here, and quantizing to it is an
    /// error.
    pub fn is_read_only(&self) -> bool {
        matches!(
            self,
            Self::IQ3S
                | Self::IQ3XXS
                | Self::IQ2S
                | Self::IQ2XS
                | Self::IQ2XXS
                | Self::IQ1M
                | Self::IQ1S
                | Self::MXFP4
                | Self::Q2_0
        )
    }
}

/// From this many tokens, the CPU's mixture-of-experts products go expert by expert: each expert's rows read once for
/// all the tokens that chose it.
const EXPERT_MAJOR_FROM: usize = 4;

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    /// The mixture-of-experts product on the CPU: `self` is `(experts, n, k)`, `lhs` is `(batch, x_rows, k)` with
    /// `x_rows` 1 or `topk`, `ids` is `(batch, topk)`; `dst` `(batch, topk, n)` gets each chosen expert's rows times its
    /// input row.
    fn indexed_matmul_t(
        &self,
        shape: (usize, usize, usize),
        lhs: &[f32],
        x_rows: usize,
        ids: &[u32],
        topk: usize,
        dst: &mut [f32],
    ) -> Result<()>;
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    /// Whether the blocks are a mapped file's pages (`QStorage::from_mapped`) rather than memory of their own.
    fn is_mapped(&self) -> bool;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    /// Quantizes `xs` into the blocks; an error on read-only (mapped) storage.
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]) -> Result<()>;
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(
        &mut self,
        xs: &[f32],
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()>;
    fn size(&self) -> usize;
}

/// The blocks behind a CPU quantized tensor: owned, or a window of a memory map (`QStorage::from_mapped`).
enum Blocks<T> {
    Owned(Vec<T>),
    Mapped {
        map: Arc<Mmap>,
        /// The window's first byte in the map.
        start: usize,
        /// Its length in blocks.
        len: usize,
        _marker: PhantomData<T>,
    },
}

impl<T> Blocks<T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(blocks) => blocks,
            // SAFETY: `mapped_blocks` checked that the window holds whole blocks, starts aligned for `T` and lies inside
            // the map, which `self` keeps alive; the block types are plain data, valid for any bytes. The mapping is
            // read-only, and the file is not changed while it is mapped (`gguf_file::Content::from_mmap`'s contract).
            Self::Mapped {
                map, start, len, ..
            } => unsafe { std::slice::from_raw_parts(map.as_ptr().add(*start).cast::<T>(), *len) },
        }
    }

    fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        match self {
            Self::Owned(blocks) => Ok(blocks),
            Self::Mapped { .. } => {
                crate::bail!("a memory-mapped quantized tensor is read-only")
            }
        }
    }
}

impl<T: k_quants::GgmlType + Send + Sync + 'static> QuantizedType for Blocks<T>
where
    T::VecDotType: 'static,
{
    fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn indexed_matmul_t(
        &self,
        (n_experts, n, k): (usize, usize, usize),
        lhs: &[f32],
        x_rows: usize,
        ids: &[u32],
        topk: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        use rayon::prelude::*;
        let blocks = self.as_slice();
        // Output rows per task: about 32 KB of weights, so a matrix of short rows (a down projection's) is not cut
        // into tasks whose scheduling costs as much as their reads, while a decode step's few (token, expert) pairs
        // still share out over the pool.
        // An expert's rows per task of the expert-major pass.
        const EXPERT_ROWS_PER_TASK: usize = 32;
        if !k.is_multiple_of(T::BLCK_SIZE) || !k.is_multiple_of(T::VecDotType::BLCK_SIZE) {
            crate::bail!(
                "indexed matmul: k {k} is not whole blocks of {:?}",
                T::DTYPE
            )
        }
        let kb = k / T::BLCK_SIZE;
        let kxb = k / T::VecDotType::BLCK_SIZE;
        let rows_per_task = ((32 << 10) / (kb * std::mem::size_of::<T>()).max(1)).clamp(16, 256);
        if blocks.len() != n_experts * n * kb {
            crate::bail!(
                "indexed matmul: {} blocks for ({n_experts}, {n}, {k})",
                blocks.len()
            )
        }
        if topk == 0 || !ids.len().is_multiple_of(topk) {
            crate::bail!("indexed matmul: {} ids for top {topk}", ids.len())
        }
        let batch = ids.len() / topk;
        if lhs.len() != batch * x_rows * k || ids.len().checked_mul(n) != Some(dst.len()) {
            crate::bail!("indexed matmul: input or output does not fit {batch} rows of {topk}")
        }
        if let Some(&e) = ids.iter().find(|&&e| e as usize >= n_experts) {
            crate::bail!("indexed matmul: expert {e} of {n_experts}")
        }
        // For a prompt, where this CPU has the kernels: each expert's row unpacked once and dotted with all its tokens.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if batch >= EXPERT_MAJOR_FROM && moe_rows::supported(T::DTYPE) {
            // SAFETY: the dtype is supported, k whole blocks, and the sizes were checked above.
            unsafe {
                moe_rows::indexed(
                    T::DTYPE,
                    &mut [(blocks.as_ptr() as *const u8, dst)],
                    (n_experts, n, k),
                    lhs,
                    x_rows,
                    ids,
                    topk,
                )
            };
            return Ok(());
        }
        // Q3_K uses its own aligned activation blocks. Prepare directly
        // from the input rather than allocating a second set of Q8_K rows.
        #[cfg(target_arch = "x86_64")]
        let q3 = if batch >= EXPERT_MAJOR_FROM
            && T::DTYPE == GgmlDType::Q3K
            && ids.len() / 2 >= n_experts
            && q3k_expert::supported()
        {
            use std::any::Any;
            (self as &dyn Any)
                .downcast_ref::<Blocks<k_quants::BlockQ3K>>()
                .map(|w| (w.as_slice(), q3k_expert::prepare(lhs)))
        } else {
            None
        };
        let input_blocks = batch * x_rows * kxb;
        #[cfg(target_arch = "x86_64")]
        let input_blocks = if q3.is_some() { 0 } else { input_blocks };
        // Each input row quantized once, for all the experts that read it.
        // A decode step's few rows are quantized here: waking the pool for them costs more than the work.
        let mut xq = vec![T::VecDotType::zeros(); input_blocks];
        if batch * x_rows <= 16 {
            for (q, x) in xq.chunks_mut(kxb).zip(lhs.chunks(k)) {
                T::VecDotType::from_float(x, q);
            }
        } else {
            xq.par_chunks_mut(kxb)
                .zip(lhs.par_chunks(k))
                .for_each(|(q, x)| T::VecDotType::from_float(x, q));
        }
        let x_of = |pair: usize| if x_rows == 1 { pair / topk } else { pair };
        if batch < EXPERT_MAJOR_FROM {
            dst.par_chunks_mut(rows_per_task)
                .enumerate()
                .for_each(|(task, out)| {
                    for (i, o) in out.iter_mut().enumerate() {
                        let at = task * rows_per_task + i;
                        let (pair, row) = (at / n, at % n);
                        let expert = ids[pair] as usize;
                        let w = &blocks[(expert * n + row) * kb..(expert * n + row + 1) * kb];
                        let x = x_of(pair);
                        *o = T::vec_dot(k, w, &xq[x * kxb..(x + 1) * kxb]);
                    }
                });
            return Ok(());
        }
        // Expert-major, for a prompt's many tokens: each expert's rows are read once, a slice of them at a time, for
        // all the (token, choice) pairs that chose it, whose quantized rows stay in the cache meanwhile.
        let mut pairs: Vec<Vec<usize>> = vec![Vec::new(); n_experts];
        for (pair, &e) in ids.iter().enumerate() {
            pairs[e as usize].push(pair);
        }
        let slices = n.div_ceil(EXPERT_ROWS_PER_TASK);
        let tasks: Vec<(usize, usize)> = (0..n_experts)
            .filter(|&e| !pairs[e].is_empty())
            .flat_map(|e| (0..slices).map(move |s| (e, s)))
            .collect();
        // Short prompts rarely reuse a row. Keep the ordinary per-pair dot for them.
        #[cfg(target_arch = "x86_64")]
        let grouped = if T::DTYPE == GgmlDType::MXFP4
            && kb.is_multiple_of(2)
            && ids.len() / 2 >= n_experts
            && mxfp4::expert::supported()
        {
            use std::any::Any;
            (self as &dyn Any)
                .downcast_ref::<Blocks<BlockMXFP4>>()
                .zip((&xq as &dyn Any).downcast_ref::<Vec<k_quants::BlockQ8_0>>())
                .map(|(w, a)| (w.as_slice(), mxfp4::expert::prepare(a)))
        } else {
            None
        };
        let out = dst.as_mut_ptr() as usize;
        tasks.par_iter().for_each(|&(expert, slice)| {
            let rows = slice * EXPERT_ROWS_PER_TASK..((slice + 1) * EXPERT_ROWS_PER_TASK).min(n);
            let put = |pair: usize, row: usize, v| {
                // SAFETY: each (pair, row) of dst belongs to only this pair's expert and row's slice.
                // The length was checked as batch * topk * n.
                unsafe { *(out as *mut f32).add(pair * n + row) = v };
            };
            #[cfg(target_arch = "x86_64")]
            if let Some((w, acts)) = &grouped {
                let weights = &w[expert * n * kb..][..n * kb];
                let divisor = if x_rows == 1 { topk } else { 1 };
                // SAFETY: grouped requires supported() above.
                unsafe {
                    mxfp4::expert::rows(weights, kb, rows, acts, &pairs[expert], divisor, put)
                };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if let Some((w, acts)) = &q3 {
                let weights = &w[expert * n * kb..][..n * kb];
                let divisor = if x_rows == 1 { topk } else { 1 };
                // SAFETY: q3 requires supported() above.
                unsafe { q3k_expert::rows(weights, kb, rows, acts, &pairs[expert], divisor, put) };
                return;
            }
            for row in rows {
                let w = &blocks[(expert * n + row) * kb..(expert * n + row + 1) * kb];
                for &pair in &pairs[expert] {
                    let x = x_of(pair);
                    let v = T::vec_dot(k, w, &xq[x * kxb..(x + 1) * kxb]);
                    put(pair, row, v);
                }
            }
        });
        Ok(())
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        let blocks = self.as_slice();
        if !hidden.is_multiple_of(T::BLCK_SIZE) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                T::BLCK_SIZE
            )
        }
        let row_blocks = hidden / T::BLCK_SIZE;
        if blocks.len() != rows * row_blocks {
            crate::bail!(
                "quantized tensor has {} blocks, expected {}",
                blocks.len(),
                rows * row_blocks
            )
        }
        let mut out = vec![0f32; ids.len() * hidden];
        for (out_row, &row_id) in ids.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                crate::bail!("embedding id {row} is out of range for {rows} rows")
            }
            let src = &blocks[row * row_blocks..(row + 1) * row_blocks];
            let dst = &mut out[out_row * hidden..(out_row + 1) * hidden];
            T::to_float(src, dst);
        }
        Ok(CpuStorage::F32(out))
    }

    fn size(&self) -> usize {
        std::mem::size_of_val(self.as_slice())
    }

    fn from_float(&mut self, xs: &[f32]) -> Result<()> {
        T::from_float(xs, self.as_mut_slice()?);
        Ok(())
    }

    fn from_float_imatrix(
        &mut self,
        xs: &[f32],
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        T::from_float_imatrix(xs, self.as_mut_slice()?, imatrix_weights, n_per_row);
        Ok(())
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        std::mem::size_of_val(self.as_slice())
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_slice().as_ptr() as *const u8
    }
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_quantizes(dtype: GgmlDType) -> Result<()> {
    if dtype.is_read_only() {
        crate::bail!("{dtype:?} has no quantizer: its tensors are read from files")
    }
    Ok(())
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    /// Use the single-vector Vulkan Q8_0 kernel for each row of small, unfused
    /// products. This preserves decode rounding when verifying several tokens
    /// before a sensitive operation such as activation quantization. Larger
    /// tiled products, other formats and other devices are unchanged.
    pub fn with_vulkan_q8_single_rows(mut self) -> Self {
        if let QStorage::Vulkan(storage) = &mut self.storage {
            storage.q8_single_rows = true;
        }
        self
    }

    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self {
            storage,
            shape,
            repacked_qs: repack::PackedCache::new(),
        })
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_quantizes(dtype)?;
        check_shape(shape, block_size)?;
        // force_contiguous (not contiguous) always copies, so a non-zero layout
        // offset (e.g. from narrow().contiguous() on an already-contiguous
        // view) is resolved before the raw storage reaches the quantizer below,
        // which reads from element 0 with no offset awareness. See #3864.
        let src = src
            .to_dtype(crate::DType::F32)?
            .force_contiguous()?
            .flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: repack::PackedCache::new(),
        })
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_quantizes(dtype)?;
        check_shape(shape, block_size)?;
        // force_contiguous (not contiguous) always copies, resolving a non-zero
        // layout offset before the raw storage reaches the quantizer, which
        // reads from element 0 with no offset awareness. See #3864.
        let src = src
            .to_dtype(crate::DType::F32)?
            .force_contiguous()?
            .flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: repack::PackedCache::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_quantizes(dtype)?;
        check_shape(shape, block_size)?;
        // force_contiguous (not contiguous) always copies, resolving a non-zero
        // layout offset before the raw storage reaches the quantizer, which
        // reads from element 0 with no offset awareness. See #3864.
        let src = src
            .to_dtype(crate::DType::F32)?
            .force_contiguous()?
            .flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: repack::PackedCache::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_quantizes(dtype)?;
        check_shape(shape, block_size)?;
        // force_contiguous (not contiguous) always copies, resolving a non-zero
        // layout offset before the raw storage reaches the quantizer, which
        // reads from element 0 with no offset awareness. See #3864.
        let src = src
            .to_dtype(crate::DType::F32)?
            .force_contiguous()?
            .flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: repack::PackedCache::new(),
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let cols = self.shape.dims().last().copied().unwrap_or(1);
        let storage = self.storage.dequantize(self.shape.elem_count(), cols)?;
        let none = crate::op::BackpropOp::none();
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = self.shape.dims2()?;
        if !hidden.is_multiple_of(self.dtype().block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype().block_size()
            )
        }
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        let device = self.device();
        let ids = ids.to_device(&device)?;
        // Vulkan's lookups take i32 ids as they are (read as u32), which it has no cast of.
        let ids = if device.is_vulkan() && ids.dtype() == DType::I32 {
            ids
        } else {
            ids.to_dtype(DType::U32)?
        };
        let ids = ids.flatten_all()?.contiguous()?;
        let storage = match &self.storage {
            QStorage::Cpu(storage) => {
                let ids = ids.to_vec1::<u32>()?;
                Storage::Cpu(storage.embedding(&ids, rows, hidden)?)
            }
            QStorage::Metal(storage) => match &*ids.storage() {
                Storage::Metal(ids_storage) => {
                    Storage::Metal(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Cuda(storage) => match &*ids.storage() {
                Storage::Cuda(ids_storage) => {
                    Storage::Cuda(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Vulkan(storage) => match &*ids.storage() {
                Storage::Vulkan(ids_storage) => {
                    Storage::Vulkan(storage.embedding(ids_storage, ids.layout(), rows, hidden)?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
        };
        let none = crate::op::BackpropOp::none();
        Ok(crate::tensor::from_storage(storage, out_shape, none, false))
    }

    /// Whether the tensor borrows its blocks from a mapped file, on the CPU or Metal, rather than holding a copy
    /// ([`gguf_file::TensorInfo::read_mapped`]).
    pub fn is_mapped(&self) -> bool {
        match &self.storage {
            QStorage::Cpu(storage) => storage.is_mapped(),
            QStorage::Metal(storage) => storage.is_mapped(),
            QStorage::Cuda(_) | QStorage::Vulkan(_) => false,
        }
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    /// The bytes of the CPU's repack of this tensor: tiles built at its first multiply and kept
    /// beside its blocks. 0 before then, and for a tensor multiplied from its blocks.
    /// [`repack::repacked_size`] says beforehand what they will be.
    pub fn repacked_size_in_bytes(&self) -> usize {
        self.repacked_qs.size_in_bytes()
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    /// A mixture of experts' product for many tokens on a CUDA GPU by MMQ (the int8 tensor-core GEMM llama.cpp runs a
    /// prompt's experts with), and on a Vulkan GPU by its tiled quantized product (cooperative matrices of f16 where the
    /// device has them): `self` is `(experts, n, k)`, `x` `(T, k)` (each token's row, for all its choices) or
    /// `(T * topk, k)` (a row per choice), `ids` `(T, topk)`. Returns `(T, topk, n)` f32, as
    /// [`Self::indexed_moe_forward`]; `None` where the weights are not on a CUDA GPU or their dtype has no kernel.
    pub fn moe_mmq_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
        if matches!(self.storage, QStorage::Vulkan(_)) {
            return self.moe_mm_vulkan(x, ids);
        }
        #[cfg(feature = "cuda")]
        {
            let QStorage::Cuda(q) = &self.storage else {
                return Ok(None);
            };
            if !fast_mmq::moe_supports(self.dtype()) {
                return Ok(None);
            }
            let (experts, n, k) = self.shape.dims3()?;
            let (t, topk) = ids.dims2()?;
            let (rows, xk) = x.dims2()?;
            let per_choice = match rows {
                r if r == t => false,
                r if r == t * topk => true,
                _ => crate::bail!(
                    "moe_mmq_forward: x {:?} for ids {:?}",
                    x.shape(),
                    ids.shape()
                ),
            };
            if xk != k {
                crate::bail!(
                    "moe_mmq_forward: x {:?} for experts {:?}",
                    x.shape(),
                    self.shape
                )
            }
            // The pairs in expert order, each expert's in their own order.
            let ids_host = ids
                .to_dtype(crate::DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let mut bounds = vec![0i32; experts + 1];
            for &e in &ids_host {
                if e as usize >= experts {
                    crate::bail!("moe_mmq_forward: expert {e} of {experts}")
                }
                bounds[e as usize + 1] += 1;
            }
            let ncols_max = bounds.iter().copied().max().unwrap_or(0) as usize;
            for e in 0..experts {
                bounds[e + 1] += bounds[e];
            }
            let mut cursor: Vec<i32> = bounds[..experts].to_vec();
            let (mut src, mut dst) = (vec![0i32; t * topk], vec![0i32; t * topk]);
            for (pair, &e) in ids_host.iter().enumerate() {
                let at = cursor[e as usize] as usize;
                cursor[e as usize] += 1;
                dst[at] = pair as i32;
                src[at] = if per_choice { pair } else { pair / topk } as i32;
            }
            let x = x.to_dtype(crate::DType::F32)?.contiguous()?;
            let (xs, xl) = x.storage_and_layout();
            let crate::Storage::Cuda(xs) = &*xs else {
                crate::bail!("moe_mmq_forward: x is not on the GPU")
            };
            let out = fast_mmq::moe_fwd(
                q,
                (experts, n, k),
                xs,
                xl,
                &src,
                &dst,
                &bounds,
                ncols_max,
                t * topk,
            )?;
            let out = Tensor::from_storage(
                crate::Storage::Cuda(out),
                (t, topk, n),
                crate::op::BackpropOp::none(),
                false,
            );
            Ok(Some(out))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (x, ids);
            Ok(None)
        }
    }

    /// [`Self::moe_mmq_forward`] on a Vulkan GPU: the routing grouped once ([`Self::moe_tiles`]), then the product.
    fn moe_mm_vulkan(&self, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
        let experts = self.shape.dims3()?.0;
        let Some(groups) = Self::moe_tiles(ids, experts)? else {
            return Ok(None);
        };
        self.moe_mmq_forward_grouped(x, &groups)
    }

    /// The pairs of a routing `ids` `(T, topk)` grouped by which of `experts` they chose, for
    /// [`Self::moe_mmq_forward_grouped`] on a Vulkan GPU: the routing is read to the host once, and the groups serve
    /// each of a layer's products (gate, up and down). None where the ids are not on a Vulkan device.
    pub fn moe_tiles(ids: &Tensor, experts: usize) -> Result<Option<crate::vulkan::MoeTiles>> {
        let Device::Vulkan(device) = ids.device() else {
            return Ok(None);
        };
        let (t, topk) = ids.dims2()?;
        let ids_host = ids
            .to_dtype(crate::DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        Ok(Some(crate::vulkan::MoeTiles::new(
            device, &ids_host, t, topk, experts,
        )?))
    }

    /// Like [`Self::moe_tiles`] for IDs produced by top-k over exactly `experts` logits.
    /// On supported Vulkan devices this skips host validation and groups on device.
    /// Use [`Self::moe_tiles`] instead for arbitrary IDs that require range checking.
    #[cfg(feature = "vulkan")]
    pub fn moe_tiles_from_topk(
        ids: &Tensor,
        experts: usize,
    ) -> Result<Option<crate::vulkan::MoeTiles>> {
        {
            let (storage, layout) = ids.storage_and_layout();
            if let Storage::Vulkan(s) = &*storage {
                if let Some(groups) = crate::vulkan::MoeTiles::from_topk(s, layout, experts)? {
                    return Ok(Some(groups));
                }
            }
        }
        Self::moe_tiles(ids, experts)
    }

    /// [`Self::moe_mmq_forward`] on a Vulkan GPU with the routing grouped already ([`Self::moe_tiles`]): `x` is `(T,
    /// k)` (each token's row) or `(T * topk, k)` (a row per choice). `(T, topk, n)` f32; None where the weights are not
    /// on a Vulkan GPU or their dtype has no kernel.
    pub fn moe_mmq_forward_grouped(
        &self,
        x: &Tensor,
        groups: &crate::vulkan::MoeTiles,
    ) -> Result<Option<Tensor>> {
        let QStorage::Vulkan(q) = &self.storage else {
            return Ok(None);
        };
        let (experts, n, k) = self.shape.dims3()?;
        let (t, topk, group_experts) = groups.dims();
        let (rows, xk) = x.dims2()?;
        let per_choice = match rows {
            r if r == t * topk && topk > 1 => true,
            r if r == t => false,
            _ => crate::bail!(
                "moe_mmq_forward: x {:?} for a routing of {t} tokens of {topk}",
                x.shape()
            ),
        };
        if xk != k || group_experts != experts {
            crate::bail!(
                "moe_mmq_forward: x {:?} and {group_experts} experts for experts {:?}",
                x.shape(),
                self.shape
            )
        }
        let (xs, xl) = x.storage_and_layout();
        let Storage::Vulkan(xs) = &*xs else {
            crate::bail!("moe_mmq_forward: the weights are on Vulkan, x is not")
        };
        let Some(out) = q.moe_mm_forward(&self.shape, xs, xl, groups, per_choice)? else {
            return Ok(None);
        };
        Ok(Some(Tensor::from_storage(
            Storage::Vulkan(out),
            (t, topk, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    /// A mixture of experts' product for many tokens on Metal: `self` is `(experts, n, k)`, `x` `(T, k)` (each token's
    /// row, for all its choices) or `(T * topk, k)` (a row per choice), the routing grouped by [`MoeGroups`]. Each
    /// expert's weights are read once for up to 32 of the pairs that chose it. Returns `(T, topk, n)` f32, as
    /// [`Self::indexed_moe_forward`]; `None` where the dtype has no kernel.
    #[cfg(feature = "metal")]
    pub fn moe_grouped_forward(&self, x: &Tensor, groups: &MoeGroups) -> Result<Option<Tensor>> {
        let (experts, n, k) = self.shape.dims3()?;
        let x = x.contiguous()?;
        if x.dims2()?.1 != k || groups.experts != experts {
            crate::bail!(
                "moe_grouped_forward: x {:?} and {} experts for weights {:?}",
                x.shape(),
                groups.experts,
                self.shape
            )
        }
        let (xs, xl) = x.storage_and_layout();
        let (QStorage::Metal(q), Storage::Metal(xs)) = (&self.storage, &*xs) else {
            crate::bail!("moe_grouped_forward: the weights and x must be on Metal")
        };
        let Some(out) = q.moe_grouped_forward((n, k), xs, xl, groups)? else {
            return Ok(None);
        };
        Ok(Some(crate::tensor::from_storage(
            Storage::Metal(out),
            (groups.tokens, groups.topk, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    /// The pairs of a routing `ids` `(T, topk)` u32 on Metal grouped by which of `experts` they chose.
    #[cfg(feature = "metal")]
    pub fn moe_groups(ids: &Tensor, experts: usize) -> Result<MoeGroups> {
        let ids = ids.contiguous()?;
        let (s, l) = ids.storage_and_layout();
        let Storage::Metal(s) = &*s else {
            crate::bail!("moe_groups: the ids must be on Metal")
        };
        MoeGroups::new(s, l, experts)
    }

    /// Whether [`Self::moe_swiglu_cpu`] has its expert-major kernel for a prompt's tokens with experts of these dtypes
    /// on this CPU: the K-quants and the i-quants on x86 with AVX-512 VNNI, the i-quants on arm64, in any mix. Without
    /// it a prompt's tokens go through the vec-dot kernels, an expert's rows read for each.
    pub fn moe_swiglu_cpu_prompt_kernel(gate: GgmlDType, up: GgmlDType, down: GgmlDType) -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            [gate, up, down].into_iter().all(moe_rows::supported)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (gate, up, down);
            false
        }
    }

    /// A whole SwiGLU mixture-of-experts on the CPU, without tensors in between: for `x` `(batch, k)`, its chosen
    /// experts `ids` `(batch, topk)` and their `weights` `(batch, topk)`,
    /// `sum_j weights[b][j] * down[e](silu(gate[e] x[b]) * up[e] x[b])` with `e = ids[b][j]`, `(batch, n)`. `gate` and
    /// `up` are `(experts, width, k)`, `down` `(experts, n, width)`, all on the CPU.
    pub fn moe_swiglu_cpu(
        gate: &QTensor,
        up: &QTensor,
        down: &QTensor,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let (QStorage::Cpu(g), QStorage::Cpu(u), QStorage::Cpu(dn)) =
            (&gate.storage, &up.storage, &down.storage)
        else {
            crate::bail!("moe_swiglu_cpu: the experts must be on the CPU")
        };
        let (experts, width, k) = gate.shape.dims3()?;
        let (d_experts, n, d_width) = down.shape.dims3()?;
        if up.shape.dims3()? != (experts, width, k) || d_experts != experts || d_width != width {
            crate::bail!(
                "moe_swiglu_cpu: gate {:?}, up {:?} and down {:?} do not fit",
                gate.shape,
                up.shape,
                down.shape
            )
        }
        let (batch, xk) = x.dims2()?;
        let (ids_batch, topk) = ids.dims2()?;
        if xk != k || ids_batch != batch || weights.dims2()? != (batch, topk) {
            crate::bail!(
                "moe_swiglu_cpu: x {:?}, ids {:?} or weights do not fit",
                x.shape(),
                ids.shape()
            )
        }
        let lhs = x
            .to_dtype(crate::DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ids = ids
            .to_dtype(crate::DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let w = weights
            .to_dtype(crate::DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        // A prompt where this CPU has the kernels: the whole mixture by moe_rows, with no buffer of every (token,
        // choice)'s output.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let block = |q: &QTensor| q.dtype().block_size();
            let size = |q: &QTensor, rows: usize, cols: usize| {
                rows * cols / block(q) * q.dtype().type_size()
            };
            if batch >= EXPERT_MAJOR_FROM
                && Self::moe_swiglu_cpu_prompt_kernel(g.dtype(), u.dtype(), dn.dtype())
                && k.is_multiple_of(k_quants::QK_K)
                && width.is_multiple_of(k_quants::QK_K)
                && g.storage_size_in_bytes() == size(gate, experts * width, k)
                && u.storage_size_in_bytes() == size(up, experts * width, k)
                && dn.storage_size_in_bytes() == size(down, experts * n, width)
            {
                if let Some(&e) = ids.iter().find(|&&e| e as usize >= experts) {
                    crate::bail!("moe_swiglu_cpu: expert {e} of {experts}")
                }
                let mut out = vec![0f32; batch * n];
                let wts = |q: &dyn QuantizedType| moe_rows::Weights {
                    w: q.as_ptr(),
                    dtype: q.dtype(),
                };
                // SAFETY: the dtypes are supported, k and width whole superblocks, and the weights' sizes and the ids
                // were checked above.
                unsafe {
                    moe_rows::moe_swiglu(
                        [wts(g.as_ref()), wts(u.as_ref()), wts(dn.as_ref())],
                        (experts, width, n, k),
                        &lhs,
                        &ids,
                        &w,
                        topk,
                        &mut out,
                    )
                };
                return Tensor::from_vec(out, (batch, n), x.device());
            }
        }
        let mut h = vec![0f32; batch * topk * width];
        let mut hu = vec![0f32; batch * topk * width];
        // Gate and up together, so one wake of the pool serves both.
        let (rg, ru) = rayon::join(
            || g.indexed_matmul_t((experts, width, k), &lhs, 1, &ids, topk, &mut h),
            || u.indexed_matmul_t((experts, width, k), &lhs, 1, &ids, topk, &mut hu),
        );
        rg?;
        ru?;
        // A prompt's many rows on the pool; a decode step's on the calling thread.
        use rayon::prelude::*;
        let swiglu = |h: &mut [f32], u: &[f32]| {
            for (h, u) in h.iter_mut().zip(u) {
                *h = *h / (1.0 + (-*h).exp()) * u;
            }
        };
        if batch > 1 {
            h.par_chunks_mut(width)
                .zip(hu.par_chunks(width))
                .for_each(|(h, u)| swiglu(h, u));
        } else {
            swiglu(&mut h, &hu);
        }
        let mut y = vec![0f32; batch * topk * n];
        dn.indexed_matmul_t((experts, n, width), &h, topk, &ids, topk, &mut y)?;
        let mut out = vec![0f32; batch * n];
        let sum = |b: usize, o: &mut [f32]| {
            for j in 0..topk {
                let wj = w[b * topk + j];
                let yr = &y[(b * topk + j) * n..(b * topk + j + 1) * n];
                for (o, y) in o.iter_mut().zip(yr) {
                    *o += wj * y;
                }
            }
        };
        if batch > 1 {
            out.par_chunks_mut(n)
                .enumerate()
                .for_each(|(b, o)| sum(b, o));
        } else {
            sum(0, &mut out);
        }
        Tensor::from_vec(out, (batch, n), x.device())
    }

    /// Applies weights `[experts, n, k]` to inputs `[tokens, slots, k]`, returning `[tokens, topk, n]`.
    /// Ids have shape `[tokens, topk]`; slots is one or topk.
    /// The caller applies routing weights and reduces across selected experts.
    /// Metal requires contiguous F32 inputs, U32 ids, and k divisible by 32.
    /// An id that names no expert gives a row of zeros on a GPU; the CPU refuses it.
    /// The CPU computes it in f32 from any input dtype.
    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        // The CUDA kernels read their inputs' storage from its start: a view (an offset, or strides) gets a buffer of
        // its own first.
        let own = |t: &Tensor| {
            if !matches!(self.storage, QStorage::Cuda(_))
                || (t.is_contiguous() && t.layout().start_offset() == 0)
            {
                Ok(t.clone())
            } else {
                t.force_contiguous()
            }
        };
        let (x, ids) = (&own(x)?, &own(ids)?);
        if let QStorage::Vulkan(s) = &self.storage {
            let ids_u32 = ids.to_dtype(crate::DType::U32)?.contiguous()?;
            let (x_guard, ids_guard) = (x.storage(), ids_u32.storage());
            if let (Storage::Vulkan(x_storage), Storage::Vulkan(ids_storage)) =
                (&*x_guard, &*ids_guard)
            {
                if let Some((storage, out_shape)) = s.indexed_moe_forward(
                    self.shape(),
                    x_storage,
                    x.layout(),
                    ids_storage,
                    ids_u32.layout(),
                )? {
                    return Ok(crate::tensor::from_storage(
                        Storage::Vulkan(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
        }
        match &self.storage {
            QStorage::Cuda(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => crate::bail!("indexed_moe_forward: CUDA weights need CUDA inputs"),
            },
            QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                let host;
                let s = match &self.storage {
                    QStorage::Cpu(s) => s.as_ref(),
                    QStorage::Vulkan(s) => {
                        crate::vulkan_shared::note_fallback("indexed_moe_forward");
                        host = s.host()?;
                        &*host
                    }
                    _ => unreachable!("matched above"),
                };
                let (n_experts, n, k) = self.shape.dims3()?;
                let (batch, x_rows, xk) = x.dims3()?;
                let (ids_batch, topk) = ids.dims2()?;
                if xk != k || ids_batch != batch || (x_rows != 1 && x_rows != topk) {
                    crate::bail!(
                        "indexed_moe_forward: input {:?} and ids {:?} do not fit weights {:?}",
                        x.shape(),
                        ids.shape(),
                        self.shape
                    )
                }
                let ids = ids
                    .to_dtype(crate::DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                let mut dst = vec![0f32; batch * topk * n];
                let mut run = |lhs: &[f32]| {
                    s.indexed_matmul_t((n_experts, n, k), lhs, x_rows, &ids, topk, &mut dst)
                };
                let input = x.to_dtype(crate::DType::F32)?.flatten_all()?;
                // Avoid cloning an entire expanded prompt for the down projection.
                if input.device().is_cpu() && input.is_contiguous() {
                    let (storage, layout) = input.storage_and_layout();
                    let Storage::Cpu(cpu) = &*storage else {
                        unreachable!()
                    };
                    run(&cpu.as_slice::<f32>()?[layout.start_offset()..][..input.elem_count()])?;
                } else {
                    run(&input.to_vec1::<f32>()?)?;
                }
                Tensor::from_vec(dst, (batch, topk, n), x.device())
            }
            #[cfg(feature = "metal")]
            QStorage::Metal(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Metal(x_storage), Storage::Metal(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Metal(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => crate::bail!("Metal indexed MoE requires Metal input and expert ids"),
            },
            #[cfg(not(feature = "metal"))]
            QStorage::Metal(_) => crate::bail!("indexed_moe_forward is not implemented on Metal"),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            _ => {
                panic!("Not implemented!")
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.embedding(ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                let mut final_dims = ids.dims().to_vec();
                final_dims.push(w.dim(D::Minus1)?);
                let ids = ids.to_device(w.device())?.flatten_all()?;
                w.index_select(&ids, 0)?.reshape(final_dims)
            }
        }
    }
}

impl QTensor {
    /// Fused m==1 matmul over same-dtype tensors sharing one lhs (e.g. qkv or gate+up in
    /// decode): one lhs quantization and one parallel region. None when unsupported.
    pub fn gemv_fused_shared_lhs(ts: &[&Self], lhs: &Tensor) -> Result<Option<Vec<Tensor>>> {
        #[cfg(target_arch = "aarch64")]
        {
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            if batch.iter().product::<usize>() != 1 {
                return Ok(None);
            }
            let mut ns = Vec::with_capacity(ts.len());
            let mut parts: Vec<(&dyn QuantizedType, &repack::PackedCache)> =
                Vec::with_capacity(ts.len());
            for t in ts {
                let (n, tk) = t.shape.dims2()?;
                if tk != k {
                    return Ok(None);
                }
                let QStorage::Cpu(s) = &t.storage else {
                    return Ok(None);
                };
                ns.push(n);
                parts.push((s.as_ref(), &t.repacked_qs));
            }
            let storage = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*storage else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let slice = &slice[offset..offset + k];
            let mut dsts: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0f32; n]).collect();
            if !repack::try_gemv_fused(k, slice, &parts, &mut dsts)? {
                return Ok(None);
            }
            drop(storage);
            let outs = dsts
                .into_iter()
                .zip(&ns)
                .map(|(d, &n)| {
                    let mut shape = dims.to_vec();
                    *shape.last_mut().unwrap() = n;
                    Tensor::from_vec(d, shape, &crate::Device::Cpu)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(outs))
        }
        #[cfg(target_arch = "x86_64")]
        {
            // the fused kernel is 512-bit only; downlevel tiers fall through to
            // per-matmul calls which dispatch to the 256-bit kernels
            if repack_x86::level() != Some(repack_x86::X86Level::Avx512Vnni) {
                return Ok(None);
            }
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            let m: usize = batch.iter().product();
            if m == 0 {
                return Ok(None);
            }
            let dtype = ts[0].dtype();
            let mut shapes = Vec::with_capacity(ts.len());
            for t in ts {
                let Ok((n, tk)) = t.shape.dims2() else {
                    return Ok(None);
                };
                if tk != k
                    || t.dtype() != dtype
                    || !matches!(&t.storage, QStorage::Cpu(_))
                    || !repack_x86::select(dtype, m, n, k)
                {
                    return Ok(None);
                }
                shapes.push(n);
            }
            let guard = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let lhs_data = &slice[offset..offset + m * k];
            let lhs_q = repack_x86::quantize_lhs(dtype, lhs_data, m, k);
            let packs: Vec<&repack_x86::PackedX86> = ts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let n = shapes[i];
                    t.repacked_qs
                        .x86_get_or_init(|| repack_x86::pack(dtype, t.storage_ref(), n, k))
                })
                .collect();
            let parts: Vec<(&repack_x86::PackedX86, usize)> = packs
                .iter()
                .zip(shapes.iter())
                .map(|(p, &n)| (*p, n))
                .collect();
            let mut dsts: Vec<Vec<f32>> = shapes.iter().map(|&n| vec![0f32; m * n]).collect();
            repack_x86::gemv_fused(&parts, &lhs_q, m, k, &mut dsts);
            drop(guard);
            let mut out = Vec::with_capacity(ts.len());
            let mut out_dims = dims.to_vec();
            for (dst, &n) in dsts.into_iter().zip(shapes.iter()) {
                *out_dims.last_mut().unwrap() = n;
                out.push(Tensor::from_vec(
                    dst,
                    out_dims.clone(),
                    &crate::Device::Cpu,
                )?);
            }
            Ok(Some(out))
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = (ts, lhs);
            Ok(None)
        }
    }
}

impl QTensor {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn storage_ref(&self) -> &dyn QuantizedType {
        match &self.storage {
            QStorage::Cpu(s) => s.as_ref(),
            _ => unreachable!("cpu-only path"),
        }
    }

    /// Indexed (MoE) matmul over stacked expert weights [n_experts, n_out, k]: each
    /// (token, expert-id) pair gemvs against its expert's rows via the repacked cache.
    /// Returns None when the layout, dtype, or device is unsupported.
    pub fn indexed_gemv(&self, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(target_arch = "aarch64")]
        {
            if !x.device().is_cpu()
                || !matches!(x.dtype(), crate::DType::F32 | crate::DType::BF16)
                || !x.is_contiguous()
            {
                return Ok(None);
            }
            let Ok((n_experts, n_out, k)) = self.shape.dims3() else {
                return Ok(None);
            };
            let Ok((batch, x_t, xk)) = x.dims3() else {
                return Ok(None);
            };
            let Ok((ids_b, topk)) = ids.dims2() else {
                return Ok(None);
            };
            if xk != k || ids_b != batch || (x_t != 1 && x_t != topk) {
                return Ok(None);
            }
            let QStorage::Cpu(storage) = &self.storage else {
                return Ok(None);
            };
            let ids_v: Vec<u32> = ids
                .to_dtype(crate::DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            if ids_v.iter().any(|&e| e as usize >= n_experts) {
                crate::bail!("expert index out of range");
            }
            let guard = x.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let offset = x.layout().start_offset();
            let n_rows = batch * x_t;
            let widened;
            let lhs: &[f32] = if x.dtype() == crate::DType::BF16 {
                let bslice = cpu.as_slice::<half::bf16>()?;
                widened = widen_bf16(&bslice[offset..offset + n_rows * k]);
                &widened
            } else {
                let slice = cpu.as_slice::<f32>()?;
                &slice[offset..offset + n_rows * k]
            };
            let mut dst = vec![0f32; batch * topk * n_out];
            let ok = repack::try_indexed_gemv(
                storage.as_ref(),
                &self.repacked_qs,
                n_experts,
                n_out,
                k,
                lhs,
                n_rows,
                &ids_v,
                topk,
                &mut dst,
            )?;
            drop(guard);
            if !ok {
                return Ok(None);
            }
            let out = Tensor::from_vec(dst, (batch, topk, n_out), &crate::Device::Cpu)?;
            if x.dtype() == crate::DType::BF16 {
                Ok(Some(out.to_dtype(crate::DType::BF16)?))
            } else {
                Ok(Some(out))
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (x, ids);
            Ok(None)
        }
    }
}

fn widen_bf16(src: &[half::bf16]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut f32;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = v.to_f32() };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

fn narrow_bf16(src: &[f32]) -> Vec<half::bf16> {
    let mut out: Vec<half::bf16> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut half::bf16;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = half::bf16::from_f32(*v) };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

const WIDEN_CHUNK: usize = 32 * 1024;

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        // On a Vulkan device, the Vulkan fallback runs this on the blocks read to the host.
        let host;
        let self_storage: &dyn QuantizedType = match &self.storage {
            QStorage::Cpu(storage) => storage.as_ref(),
            QStorage::Vulkan(storage) => {
                host = storage.host()?;
                &*host
            }
            QStorage::Metal(_) | QStorage::Cuda(_) => crate::bail!("Invalid storage"),
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage,
                    &self.repacked_qs,
                    mkn,
                    slice,
                    &mut dst_storage,
                )?;
                if used_packed {
                    return Ok((crate::CpuStorage::F32(dst_storage), dst_shape));
                }

                self_storage.matmul_t(mkn, slice, &mut dst_storage)?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            DType::BF16 => {
                // widen to f32 once and take the repacked path; output stays bf16
                let slice = storage.as_slice::<half::bf16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let lhs = widen_bf16(slice);
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage,
                    &self.repacked_qs,
                    mkn,
                    &lhs,
                    &mut dst_storage,
                )?;
                if !used_packed {
                    self_storage.matmul_t(mkn, &lhs, &mut dst_storage)?;
                }
                let dst: Vec<half::bf16> = narrow_bf16(&dst_storage);
                Ok((crate::CpuStorage::BF16(dst), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16/bf16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::VulkanStorage, Shape)> {
        use crate::backend::{BackendDevice, BackendStorage};
        if let QStorage::Vulkan(q) = &self.storage {
            if let Some(done) = q.fwd(&self.shape, storage, layout)? {
                return Ok(done);
            }
        }
        crate::vulkan_shared::note_fallback(self.name());
        let cpu = storage.to_cpu_storage()?;
        let (out, shape) = self.cpu_fwd(&cpu, layout)?;
        Ok((storage.device().storage_from_cpu_storage_owned(out)?, shape))
    }
}

impl QMatMul {
    /// `forward(xs) + residual`, `residual` of the result's shape: on Vulkan, for a few rows of f32 input (a decode
    /// step), in one dispatch, the residual added as the product is stored; otherwise the product, then the sum.
    pub fn forward_add(&self, xs: &Tensor, residual: &Tensor) -> Result<Tensor> {
        if let Self::QTensor(t) = self {
            if xs.device().is_vulkan()
                && xs.dtype() == DType::F32
                && residual.dtype() == DType::F32
                && xs.rank() >= 2
            {
                let mut dims = xs.dims().to_vec();
                dims.pop();
                dims.push(t.shape().dims2()?.0);
                if residual.dims() == dims.as_slice() {
                    let op = QMatMulAdd(t.clone());
                    return xs.apply_op2_no_bwd(&residual.contiguous()?, &op);
                }
            }
        }
        crate::Module::forward(self, xs)? + residual
    }
}

/// [`QMatMul::forward_add`]'s op: the quantized product of its first operand, plus its second.
struct QMatMulAdd(std::sync::Arc<QTensor>);

impl crate::CustomOp2 for QMatMulAdd {
    fn name(&self) -> &'static str {
        "qmatmul-add"
    }

    fn cpu_fwd(
        &self,
        x: &crate::CpuStorage,
        x_l: &crate::Layout,
        r: &crate::CpuStorage,
        r_l: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        use crate::backend::BackendStorage;
        let (y, shape) = crate::CustomOp1::cpu_fwd(self.0.as_ref(), x, x_l)?;
        let sum = y.binary_impl::<crate::op::Add>(r, &crate::Layout::contiguous(&shape), r_l)?;
        Ok((sum, shape))
    }

    fn vulkan_fwd(
        &self,
        x: &crate::VulkanStorage,
        x_l: &crate::Layout,
        r: &crate::VulkanStorage,
        r_l: &crate::Layout,
    ) -> Result<(crate::VulkanStorage, Shape)> {
        use crate::backend::BackendStorage;
        let mut shape = x_l.dims().to_vec();
        shape.pop();
        shape.push(self.0.shape().dims2()?.0);
        if let QStorage::Vulkan(q) = &self.0.storage {
            if let Some(out) = q.fwd_add(&self.0.shape, x, x_l, r, r_l)? {
                return Ok((out, Shape::from(shape)));
            }
        }
        let (y, shape) = crate::CustomOp1::vulkan_fwd(self.0.as_ref(), x, x_l)?;
        let sum = y.binary_impl::<crate::op::Add>(r, &crate::Layout::contiguous(&shape), r_l)?;
        Ok((sum, shape))
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => xs.contiguous()?.apply_op1_no_bwd(t.as_ref()),
            Self::Tensor(w) => {
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}

#[cfg(test)]
mod low_bit_tests {
    use super::*;

    #[repr(align(2))]
    struct Bytes<const N: usize>([u8; N]);

    fn read(id: u32, raw: &[u8]) -> Result<Vec<f32>> {
        let dtype = GgmlDType::from_u32(id)?;
        assert_eq!(dtype.to_u32(), id);
        assert!(dtype.is_read_only());
        let n = raw.len() / dtype.type_size() * dtype.block_size();
        let mut bytes = vec![0];
        bytes.extend_from_slice(raw);
        let q = ggml_file::qtensor_from_ggml(dtype, &bytes[1..], vec![n], &Device::Cpu)?;
        assert_eq!(q.data()?.as_ref(), raw);
        q.dequantize(&Device::Cpu)?.to_vec1()
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn upload(device: Device) -> Result<()> {
        use GgmlDType::*;
        for (src, dst) in [(IQ1S, IQ1M), (Q2_0, Q4_0)] {
            // Keep scales and all intermediates exactly representable in f16.
            let mut raw = vec![0; src.type_size() * 8];
            for (i, block) in raw.chunks_exact_mut(src.type_size()).enumerate() {
                block[..2].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (i * 37 + j * 23) as u8;
                }
            }
            let n = 8 * src.block_size();
            let q = ggml_file::qtensor_from_ggml(src, &raw, vec![2, n / 2], &device)?;
            assert_eq!(q.dtype(), dst);
            assert_eq!(
                q.dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                read(src.to_u32(), &raw)?
            );
            assert!(ggml_file::qtensor_from_ggml(src, &raw, vec![16, n / 16], &device).is_err());
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_low_bit_upload() -> Result<()> {
        upload(Device::new_cuda(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_low_bit_upload() -> Result<()> {
        upload(Device::new_metal(0)?)
    }

    #[test]
    fn iq1_s_grid_shifts_scales_and_gpu_repack() -> Result<()> {
        let mut bytes = Bytes([0; 50]);
        let d = f16::from_bits(0x3def);
        bytes.0[..2].copy_from_slice(&d.to_le_bytes());
        for i in 0..8u16 {
            // Alternate the all-negative and all-positive grid rows, reversing the
            // shift direction every 32 values and covering every scale code.
            let start = 2 + i as usize * 4;
            bytes.0[start..start + 4].copy_from_slice(&[0, 255, 0, 255]);
            let h = (i << 12) | ((i % 2) << 15) | (7 << 3) | (7 << 9);
            let pos = 34 + i as usize * 2;
            bytes.0[pos..pos + 2].copy_from_slice(&h.to_le_bytes());
        }
        let values = read(19, &bytes.0)?;
        for (j, &v) in values.iter().enumerate() {
            let base = if (j / 8) % 2 == 0 { -1.0 } else { 1.0 };
            let shift = if (j / 32) % 2 == 0 { 0.125 } else { -0.125 };
            assert_eq!(v, d.to_f32() * (2 * (j / 32) + 1) as f32 * (base + shift));
        }
        let blocks = as_t_slice::<BlockIQ1s>(&bytes.0);
        let Some(GpuRepack::IQ1M(packed)) = GpuRepack::from_blocks(blocks)? else {
            panic!()
        };
        let mut out = [0.; 256];
        BlockIQ1m::to_float(&packed, &mut out);
        assert_eq!(values, out);
        Ok(())
    }

    #[test]
    fn q2_0_codes_matmul_and_gpu_repack() -> Result<()> {
        let (m, k, n) = (3, 128, 7);
        let mut bytes = Bytes([0; 14 * 18]);
        for (i, block) in bytes.0.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&f16::from_f32((i + 1) as f32 / 8.).to_le_bytes());
            for (j, b) in block[2..].iter_mut().enumerate() {
                *b = 0xe4u8.rotate_left(((i + j) % 8) as u32);
            }
        }
        let values = read(42, &bytes.0)?;
        assert_eq!(&values[..4], &[-0.125, 0., 0.125, 0.25]);
        let blocks = as_t_slice::<BlockQ2_0>(&bytes.0);
        let Some(GpuRepack::Q4_0(packed)) = GpuRepack::from_blocks(blocks)? else {
            panic!()
        };
        let mut out = vec![0.; n * k];
        BlockQ4_0::to_float(&packed, &mut out);
        assert_eq!(values, out);

        // Exact Q8_0 activation blocks, two per Q2_0 block. Include a column quad and tail.
        let lhs: Vec<_> = (0..m * k)
            .map(|i| {
                if i % 32 == 0 {
                    127.
                } else {
                    (i % 23) as f32 - 11.
                }
            })
            .collect();
        let mut product = vec![0.; m * n];
        let mut half = vec![f16::ZERO; m * n];
        matmul((m, k, n), &lhs, blocks, &mut product)?;
        matmul_f16(
            (m, k, n),
            &lhs.iter().copied().map(f16::from_f32).collect::<Vec<_>>(),
            blocks,
            &mut half,
        )?;
        for i in 0..m * n {
            let row = &lhs[i / n * k..(i / n + 1) * k];
            let col = &values[i % n * k..(i % n + 1) * k];
            let expected = row.iter().zip(col).map(|(a, b)| a * b).sum::<f32>();
            assert_eq!(product[i], expected);
            assert_eq!(half[i], f16::from_f32(expected));
        }
        Ok(())
    }
}
