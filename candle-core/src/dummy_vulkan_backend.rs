#![allow(dead_code)]
//! The Vulkan backend's stand-in when candle is built without the `vulkan` feature: the types exist
//! so that code can name them, and every operation reports that Vulkan was not built.
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, Error, Layout, Result, Shape};

#[derive(Debug, Clone)]
pub struct VulkanDevice;

#[derive(Debug)]
pub struct VulkanStorage;

macro_rules! fail {
    () => {
        unimplemented!("vulkan support has not been enabled, add `vulkan` feature to enable.")
    };
}

impl VulkanStorage {
    pub(crate) fn transfer_to_device(&self, _: &VulkanDevice) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}

impl crate::backend::BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn dtype(&self) -> DType {
        fail!()
    }

    fn device(&self) -> &Self::Device {
        fail!()
    }

    fn const_set(&mut self, _: crate::scalar::Scalar, _: &Layout) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn affine(&self, _: &Layout, _: f64, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn powf(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn elu(&self, _: &Layout, _: f64) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn reduce_op(&self, _: ReduceOp, _: &Layout, _: &[usize]) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn cmp(&self, _: CmpOp, _: &Self, _: &Layout, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn to_dtype(&self, _: &Layout, _: DType) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn unary_impl<B: UnaryOpT>(&self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn binary_impl<B: BinaryOpT>(&self, _: &Self, _: &Layout, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn where_cond(&self, _: &Layout, _: &Self, _: &Layout, _: &Self, _: &Layout) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv1d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv_transpose1d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv2d(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn conv_transpose2d(
        &self,
        _l: &Layout,
        _kernel: &Self,
        _kernel_l: &Layout,
        _params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn index_select(&self, _: &Self, _: &Layout, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
    fn gather(&self, _: &Layout, _: &Self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn scatter_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn scatter_add_set(
        &mut self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn index_add(
        &self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn matmul(
        &self,
        _: &Self,
        _: (usize, usize, usize, usize),
        _: &Layout,
        _: &Layout,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn copy_strided_src(&self, _: &mut Self, _: usize, _: &Layout) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn copy2d(
        &self,
        _: &mut Self,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn avg_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn max_pool2d(&self, _: &Layout, _: (usize, usize), _: (usize, usize)) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_nearest1d(&self, _: &Layout, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_nearest2d(&self, _: &Layout, _: usize, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn upsample_bilinear2d(
        &self,
        _: &Layout,
        _: usize,
        _: usize,
        _: bool,
        _: Option<f64>,
        _: Option<f64>,
    ) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}

impl crate::backend::BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;
    fn new(_: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn set_seed(&self, _: u64) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn get_current_seed(&self) -> Result<u64> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn location(&self) -> crate::DeviceLocation {
        fail!()
    }

    fn same_device(&self, _: &Self) -> bool {
        fail!()
    }

    fn zeros_impl(&self, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    unsafe fn alloc_uninit(&self, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, _: &[T]) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn storage_from_cpu_storage(&self, _: &CpuStorage) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn storage_from_cpu_storage_owned(&self, _: CpuStorage) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn rand_uniform(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn rand_normal(&self, _: &Shape, _: DType, _: f64, _: f64) -> Result<Self::Storage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

pub use crate::vulkan_shared::{
    fallback_count, fallback_counts, note_fallback, reset_fallback_counts, VulkanDeviceInfo,
    VulkanDeviceType,
};

/// Names the Vulkan pipeline cache file; without the `vulkan` feature, nothing to do.
pub fn set_pipeline_cache_path(_: Option<std::path::PathBuf>) {}

/// Writes the Vulkan pipeline caches; without the `vulkan` feature, nothing to do.
pub fn save_pipeline_caches() -> Result<()> {
    Ok(())
}

/// The Vulkan devices; without the `vulkan` feature, an error.
pub fn list_devices() -> Result<Vec<VulkanDeviceInfo>> {
    Err(Error::NotCompiledWithVulkanSupport)
}

impl VulkanStorage {
    /// Writes a CPU storage of the same dtype and element count over this storage, in place.
    pub fn overwrite_from_cpu(&mut self, _: &CpuStorage) -> Result<()> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}

impl VulkanDevice {
    /// This device's description.
    pub fn info(&self) -> &VulkanDeviceInfo {
        fail!()
    }
}

/// Whether the device runs the quantized kernels of a type: never, without Vulkan.
pub(crate) fn quant_supports(_: &VulkanDevice, _: crate::quantized::GgmlDType) -> bool {
    false
}

impl VulkanDevice {
    pub(crate) fn storage_from_bytes(&self, _: &[u8], _: usize, _: DType) -> Result<VulkanStorage> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}

impl VulkanStorage {
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    pub fn byte_len(&self) -> usize {
        0
    }

    pub(crate) fn qmatmul(
        &self,
        _: crate::quantized::GgmlDType,
        _: (usize, usize),
        _: &Self,
        _: &Layout,
        _: bool,
    ) -> Result<Option<Self>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    pub(crate) fn qmatmul_add(
        &self,
        _: crate::quantized::GgmlDType,
        _: (usize, usize),
        _: &Self,
        _: &Layout,
        _: &Self,
        _: &Layout,
    ) -> Result<Option<Self>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    pub(crate) fn qrows(
        &self,
        _: crate::quantized::GgmlDType,
        _: (usize, usize),
        _: Option<(&Self, usize)>,
        _: usize,
    ) -> Result<Option<Self>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qmoe(
        &self,
        _: crate::quantized::GgmlDType,
        _: (usize, usize, usize),
        _: &Self,
        _: &Layout,
        _: (usize, usize),
        _: &Self,
        _: &Layout,
        _: usize,
    ) -> Result<Option<Self>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    pub(crate) fn qmoe_mm(
        &self,
        _: crate::quantized::GgmlDType,
        _: (usize, usize, usize),
        _: &Self,
        _: &Layout,
        _: &MoeTiles,
        _: bool,
    ) -> Result<Option<Self>> {
        Err(Error::NotCompiledWithVulkanSupport)
    }
}

/// A routing grouped by expert for Vulkan's grouped products: none, without Vulkan.
pub struct MoeTiles;

impl MoeTiles {
    pub fn new(_: &VulkanDevice, _: &[u32], _: usize, _: usize, _: usize) -> Result<Self> {
        Err(Error::NotCompiledWithVulkanSupport)
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (0, 0, 0)
    }
}

/// The GPU time by kernel: none, without Vulkan.
pub fn take_profile() -> Vec<(&'static str, u64, f64)> {
    Vec::new()
}

/// The validation layer's errors: none, without Vulkan.
pub fn validation_errors() -> u64 {
    0
}
