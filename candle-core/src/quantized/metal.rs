use super::{GgmlDType, QStorage};
use crate::backend::BackendStorage;
use crate::{DType, Layout, MetalDevice, MetalStorage, Result, Shape, D};
use candle_metal_kernels::metal::Buffer;
use std::sync::Arc;

mod moe;

/// The most input rows a product takes by [`candle_metal_kernels::call_quantized_matmul_few`]; more go through the
/// matrix kernels.
const FEW_ROWS: usize = 8;

pub struct QMetalStorage {
    dtype: GgmlDType,
    device: MetalDevice,
    buffer: Arc<Buffer>,
    /// Where the blocks start in `buffer`, and their bytes: a buffer over mapped pages starts at a page, and a pooled
    /// one may be longer than what it was asked for.
    offset: usize,
    len: usize,
    /// Whether `buffer` is a file's mapped pages, which are read-only.
    mapped: bool,
}

impl QMetalStorage {
    pub fn zeros(device: &MetalDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        if dtype == GgmlDType::MXFP4 {
            crate::bail!("MXFP4 requires CPU or Vulkan storage")
        }
        if matches!(dtype, GgmlDType::IQ1S | GgmlDType::Q2_0) {
            crate::bail!("{dtype:?} must be loaded from quantized blocks")
        }
        let size = elem_count * dtype.type_size() / dtype.block_size();
        let buffer = device
            .new_buffer_builder()
            .with_zeros(size)
            .with_label("qstorage_zeros")
            .build()?;
        Ok(Self {
            buffer,
            device: device.clone(),
            dtype,
            offset: 0,
            len: size,
            mapped: false,
        })
    }

    /// Storage that borrows `range` of `map` instead of copying it, the bytes of whole blocks of `dtype`: the GPU reads the
    /// file's own pages. See [`MetalDevice::new_mapped_buffer`]. Quantizing into it gives it a buffer of its own.
    pub fn from_mapped(
        device: &MetalDevice,
        map: &Arc<memmap2::Mmap>,
        range: std::ops::Range<usize>,
        dtype: GgmlDType,
    ) -> Result<Self> {
        // Request the GGUF reader's copy path so these blocks can be repacked.
        if dtype == GgmlDType::MXFP4 {
            crate::bail!("MXFP4 requires CPU or Vulkan storage")
        }
        if matches!(dtype, GgmlDType::IQ1S | GgmlDType::Q2_0) {
            crate::bail!("{dtype:?} must be repacked for Metal")
        }
        let len = range.len();
        if !len.is_multiple_of(dtype.type_size()) {
            crate::bail!("a mapped {dtype:?} window of {len} bytes is not whole blocks")
        }
        let (buffer, offset) = device.new_mapped_buffer(map, range)?;
        // What Metal asks of an offset it binds a buffer at, and more than any block type does.
        if !offset.is_multiple_of(4) {
            crate::bail!("a mapped {dtype:?} window starts {offset} bytes into its page")
        }
        Ok(Self {
            buffer,
            device: device.clone(),
            dtype,
            offset,
            len,
            mapped: true,
        })
    }

    /// Whether the blocks are a mapped file's pages ([`Self::from_mapped`]) rather than memory of their own.
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Takes `blocks`, freshly uploaded, for its own.
    fn replace(&mut self, buffer: Arc<Buffer>, len: usize) {
        self.buffer = buffer;
        self.offset = 0;
        self.len = len;
        self.mapped = false;
    }

    /// The blocks' buffer and where they start in it, as the kernels take them.
    fn weights(&self) -> (&Buffer, usize) {
        (&self.buffer, self.offset)
    }

    /// The blocks copied to a buffer the CPU reads, once the GPU has run what came before.
    fn read_back(&self, label: &str) -> Result<Arc<Buffer>> {
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size(self.len)
            .with_label(label)
            .build()?;
        {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("blit_to_cpu");
            blit.copy_from_buffer(&self.buffer, self.offset, &buffer, 0, self.len);
        }
        self.device.flush_and_wait_current()?;
        Ok(buffer)
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    /// The buffer the blocks are in, from [`Self::offset`] on.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Where the blocks start in [`Self::buffer`], in bytes: 0 but for a mapped window.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<MetalStorage> {
        use crate::quantized::k_quants::GgmlType;

        let buffer = self.read_back("qstorage_dequantize_blit")?;
        let mut out = vec![0.0; elem_count];
        let block_len = elem_count / self.dtype.block_size();
        match self.dtype {
            GgmlDType::F32 => {
                let vec: Vec<f32> = read_to_vec(&buffer, block_len);
                f32::to_float(&vec, &mut out);
            }
            GgmlDType::F16 => {
                let vec: Vec<half::f16> = read_to_vec(&buffer, block_len);
                half::f16::to_float(&vec, &mut out);
            }
            GgmlDType::BF16 => {
                let vec: Vec<half::bf16> = read_to_vec(&buffer, block_len);
                half::bf16::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_0 => {
                let vec: Vec<crate::quantized::BlockQ4_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_1 => {
                let vec: Vec<crate::quantized::BlockQ4_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_0 => {
                let vec: Vec<crate::quantized::BlockQ5_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_1 => {
                let vec: Vec<crate::quantized::BlockQ5_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q8_0 => {
                let vec: Vec<crate::quantized::BlockQ8_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q8_1 => {
                let vec: Vec<crate::quantized::BlockQ8_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q2K => {
                let vec: Vec<crate::quantized::BlockQ2K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ2K::to_float(&vec, &mut out);
            }
            GgmlDType::Q3K => {
                let vec: Vec<crate::quantized::BlockQ3K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ3K::to_float(&vec, &mut out);
            }
            GgmlDType::Q4K => {
                let vec: Vec<crate::quantized::BlockQ4K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4K::to_float(&vec, &mut out);
            }
            GgmlDType::Q5K => {
                let vec: Vec<crate::quantized::BlockQ5K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5K::to_float(&vec, &mut out);
            }
            GgmlDType::Q6K => {
                let vec: Vec<crate::quantized::BlockQ6K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ6K::to_float(&vec, &mut out);
            }
            GgmlDType::Q8K => {
                let vec: Vec<crate::quantized::BlockQ8K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8K::to_float(&vec, &mut out);
            }
            GgmlDType::IQ4NL => {
                let vec: Vec<crate::quantized::BlockIQ4nl> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ4nl::to_float(&vec, &mut out);
            }
            GgmlDType::IQ4XS => {
                let vec: Vec<crate::quantized::BlockIQ4xs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ4xs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ3S => {
                let vec: Vec<crate::quantized::BlockIQ3s> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ3s::to_float(&vec, &mut out);
            }
            GgmlDType::IQ3XXS => {
                let vec: Vec<crate::quantized::BlockIQ3xxs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ3xxs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ2S => {
                let vec: Vec<crate::quantized::BlockIQ2s> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2s::to_float(&vec, &mut out);
            }
            GgmlDType::IQ2XS => {
                let vec: Vec<crate::quantized::BlockIQ2xs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2xs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ2XXS => {
                let vec: Vec<crate::quantized::BlockIQ2xxs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2xxs::to_float(&vec, &mut out);
            }
            GgmlDType::MXFP4 | GgmlDType::IQ1S | GgmlDType::Q2_0 => {
                crate::bail!("expected repacked GPU storage")
            }
            GgmlDType::IQ1M => {
                let vec: Vec<crate::quantized::BlockIQ1m> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ1m::to_float(&vec, &mut out);
            }
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&out)
            .with_label("qstorage_dequantized")
            .build()?;
        Ok(MetalStorage::new(
            buffer,
            self.device.clone(),
            elem_count,
            DType::F32,
        ))
    }

    pub fn quantize(&mut self, src: &MetalStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize(&src)?;
        let data = qcpu_storage.data()?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&data)
            .with_label("qstorage_quantized")
            .build()?;
        self.replace(buffer, data.len());
        Ok(())
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &MetalStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize_imatrix(&src, imatrix_weights, n_per_row)?;
        let data = qcpu_storage.data()?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&data)
            .with_label("qstorage_quantize_imatrix")
            .build()?;
        self.replace(buffer, data.len());
        Ok(())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &crate::CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Quantization only happens on CPU for now.
        let elem_count = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row)?;
        } else {
            unreachable!()
        }

        let data = qcpu_storage.data()?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&data)
            .with_label("qstorage_quantize_imatrix_onto")
            .build()?;
        self.replace(buffer, data.len());
        Ok(())
    }

    pub fn quantize_onto(&mut self, src: &crate::CpuStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let elem_count = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float(src.as_slice::<f32>()?)?;
        } else {
            unreachable!()
        }

        let data = qcpu_storage.data()?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&data)
            .with_label("qstorage_quantize_onto")
            .build()?;
        self.replace(buffer, data.len());
        Ok(())
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.len
    }

    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids: &MetalStorage,
        ids_l: &Layout,
    ) -> Result<MetalStorage> {
        use crate::MetalError;

        if ids.dtype() != DType::U32 {
            crate::bail!("quantized embedding expects u32 ids, got {:?}", ids.dtype())
        }
        if !ids_l.is_contiguous() {
            crate::bail!("quantized embedding requires contiguous ids")
        }
        if !hidden.is_multiple_of(self.dtype.block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype.block_size()
            )
        }
        let expected_size = rows * hidden * self.dtype.type_size() / self.dtype.block_size();
        if self.storage_size_in_bytes() != expected_size {
            crate::bail!(
                "quantized tensor has {} bytes, expected {expected_size}",
                self.storage_size_in_bytes()
            )
        }
        let ids_len = ids_l.shape().elem_count();
        let device = self.device.clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(ids_len * hidden, DType::F32)
            .with_label("qembedding")
            .build()?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_quantized_get_rows(
            device.device(),
            &encoder,
            device.kernels(),
            metal_kernel_dtype(self.dtype),
            hidden,
            hidden * self.dtype.type_size() / self.dtype.block_size(),
            ids_len,
            self.weights(),
            ids.buffer(),
            ids_l.start_offset() * DType::U32.size_in_bytes(),
            &dst,
        )
        .map_err(MetalError::from)?;
        Ok(MetalStorage::new(
            dst,
            device.clone(),
            ids_len * hidden,
            DType::F32,
        ))
    }

    fn fwd_mv(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use crate::MetalError;

        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let (n, k) = self_shape.dims2()?;
        let mut dst_shape = src_shape.dims().to_vec();

        // We always use a single batch dimension and stack all the tensors in the batch on the
        // second dimension as the implementation in candle-metal-kernels doesn't handle batch
        // properly.
        let m = match dst_shape.len() {
            3 => dst_shape[0] * dst_shape[1],
            2 => dst_shape[0],
            n => crate::bail!("Invalid rank {n} for quantized matmul metal"),
        };
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        let device = storage.device().clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), DType::F32)
            .with_label("qmatmul")
            .build()?;
        let encoder = device.command_encoder()?;
        // A few wide rows by segments over several simdgroups: the kernels below run a row on one, and wait on it.
        if let (1, true, Some(name)) = (
            m,
            k >= 4096 && n <= 1024,
            candle_metal_kernels::quantized_matmul_mv_seg_kernel(metal_kernel_dtype(self.dtype)),
        ) {
            candle_metal_kernels::call_quantized_matmul_mv_seg(
                device.device(),
                &encoder,
                device.kernels(),
                name,
                (1, n, k),
                k / self.dtype.block_size() * self.dtype.type_size(),
                1,
                8,
                self.weights(),
                (
                    storage.buffer(),
                    layout.start_offset() * storage.dtype().size_in_bytes(),
                ),
                None,
                (&dst, 0),
            )
            .map_err(MetalError::from)?;
            let dst_storage =
                crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), DType::F32);
            return Ok((dst_storage, dst_shape));
        }
        // In some cases it would be better to use the mm variant, though it has its drawbacks
        // around memory alignment.
        for batch_id in 0..m {
            candle_metal_kernels::call_quantized_matmul_mv_t(
                device.device(),
                &encoder,
                device.kernels(),
                metal_kernel_dtype(self.dtype),
                (1, 1, n, k),
                storage.buffer(),
                (layout.start_offset() + batch_id * k) * storage.dtype().size_in_bytes(),
                self.weights(),
                batch_id * n * DType::F32.size_in_bytes(),
                &dst,
            )
            .map_err(MetalError::from)?;
        }
        let dst_storage =
            crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), DType::F32);
        Ok((dst_storage, dst_shape))
    }

    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use crate::MetalError;

        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let n = self_shape.dim(D::Minus2)?;
        let k = self_shape.dim(D::Minus1)?;
        let mut dst_shape = src_shape.dims().to_vec();

        if src_shape.rank() < self_shape.rank() {
            crate::bail!(
                "input rank ({}) must be >= weight rank ({})",
                src_shape.rank(),
                self_shape.rank()
            )
        }

        if src_shape.dim(D::Minus2)? == 1 {
            return self.fwd_mv(self_shape, storage, layout);
        }

        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        let device = storage.device().clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), DType::F32)
            .with_label("qmatmul")
            .build()?;
        let encoder = device.command_encoder()?;

        assert_eq!(storage.dtype(), DType::F32);

        // A few rows by kernels of their own, rather than as a matrix kernel's tile of 32.
        let rows = src_shape.elem_count() / k;
        if self_shape.rank() == 2
            && rows <= FEW_ROWS
            && candle_metal_kernels::call_quantized_matmul_few(
                device.device(),
                &encoder,
                device.kernels(),
                metal_kernel_dtype(self.dtype),
                (rows, n, k),
                k / self.dtype.block_size() * self.dtype.type_size(),
                self.weights(),
                (
                    storage.buffer(),
                    layout.start_offset() * storage.dtype().size_in_bytes(),
                ),
                &dst,
            )
            .map_err(MetalError::from)?
        {
            let n = dst_shape.elem_count();
            let dst_storage = crate::MetalStorage::new(dst, device.clone(), n, DType::F32);
            return Ok((dst_storage, dst_shape));
        }

        if self_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", self_shape.rank())
        }
        let src0_l = crate::Layout::contiguous(
            [vec![1; 4 - self_shape.rank()], self_shape.dims().to_vec()].concat(),
        );
        let src0_stride = src0_l
            .stride()
            .iter()
            .map(|x| x * self.dtype.type_size() / self.dtype.block_size())
            .collect::<Vec<_>>();

        if src_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", src_shape.rank())
        }
        let src1_l = crate::Layout::contiguous(
            [vec![1; 4 - src_shape.rank()], src_shape.dims().to_vec()].concat(),
        );

        candle_metal_kernels::call_quantized_matmul_mm_t(
            device.device(),
            &encoder,
            device.kernels(),
            metal_kernel_dtype(self.dtype),
            src0_l.dims(),
            &src0_stride,
            self.weights(),
            src1_l.dims(),
            &src1_l
                .stride()
                .iter()
                .map(|x| x * DType::F32.size_in_bytes())
                .collect::<Vec<_>>(),
            storage.buffer(),
            // The input's own offset: src1_l has its shape alone, and a view starts where its rows do.
            layout.start_offset() * storage.dtype().size_in_bytes(),
            dst_shape.dims(),
            0,
            &dst,
        )
        .map_err(MetalError::from)?;

        let dst_storage =
            crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), DType::F32);
        Ok((dst_storage, dst_shape))
    }

    /// [`super::QTensor::moe_grouped_forward`]: the weights `(experts, n, k)`, `x` `(T, k)` or `(T * topk, k)` f32,
    /// contiguous; `None` where the dtype has no kernel.
    pub(crate) fn moe_grouped_forward(
        &self,
        (n, k): (usize, usize),
        x: &MetalStorage,
        x_l: &Layout,
        groups: &MoeGroups,
    ) -> Result<Option<MetalStorage>> {
        use crate::MetalError;
        let Some(name) =
            candle_metal_kernels::quantized_matmul_moe_kernel(metal_kernel_dtype(self.dtype))
        else {
            return Ok(None);
        };
        let pairs = groups.tokens * groups.topk;
        let rows = x_l.shape().dim(0)?;
        let div = match rows {
            r if r == groups.tokens => groups.topk,
            r if r == pairs => 1,
            _ => crate::bail!(
                "moe_grouped_forward: x {:?} for {} tokens of {} choices",
                x_l.shape(),
                groups.tokens,
                groups.topk
            ),
        };
        if x.dtype() != DType::F32 || !x_l.is_contiguous() {
            crate::bail!("moe_grouped_forward: the input must be contiguous f32")
        }
        let device = x.device().clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(pairs * n, DType::F32)
            .with_label("moe_grouped")
            .build()?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_quantized_matmul_moe(
            device.device(),
            &encoder,
            device.kernels(),
            name,
            (n, k),
            k / self.dtype.block_size() * self.dtype.type_size(),
            div,
            (&groups.tiles, groups.max_tiles),
            self.weights(),
            (x.buffer(), x_l.start_offset() * DType::F32.size_in_bytes()),
            &groups.order,
            &dst,
        )
        .map_err(MetalError::from)?;
        drop(encoder);
        Ok(Some(MetalStorage::new(dst, device, pairs * n, DType::F32)))
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        let buffer = self.read_back("qstorage_data_blit")?;
        Ok(read_to_vec::<u8>(&buffer, self.len))
    }
}

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    device: &MetalDevice,
    data: &[T],
) -> Result<QStorage> {
    use super::GpuRepack;
    match GpuRepack::from_blocks(data)? {
        Some(GpuRepack::IQ1M(blocks)) => upload_quantized(device, &blocks),
        Some(GpuRepack::Q4_0(blocks)) => upload_quantized(device, &blocks),
        None => upload_quantized(device, data),
    }
}

fn upload_quantized<T: super::GgmlType + 'static>(
    device: &MetalDevice,
    data: &[T],
) -> Result<QStorage> {
    let buffer = device
        .new_buffer_builder()
        .with_data(data)
        .with_label("qstorage_load_quantized")
        .build()?;
    let device = device.clone();
    Ok(QStorage::Metal(QMetalStorage {
        dtype: T::DTYPE,
        device,
        buffer,
        offset: 0,
        len: std::mem::size_of_val(data),
        mapped: false,
    }))
}

fn read_to_vec<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
    slice.to_vec()
}

/// The Metal kernels' name for a quantized dtype.
fn metal_kernel_dtype(value: GgmlDType) -> candle_metal_kernels::GgmlDType {
    match value {
        GgmlDType::Q4_0 => candle_metal_kernels::GgmlDType::Q4_0,
        GgmlDType::Q4_1 => candle_metal_kernels::GgmlDType::Q4_1,
        GgmlDType::Q5_0 => candle_metal_kernels::GgmlDType::Q5_0,
        GgmlDType::Q5_1 => candle_metal_kernels::GgmlDType::Q5_1,
        GgmlDType::Q8_0 => candle_metal_kernels::GgmlDType::Q8_0,
        GgmlDType::Q8_1 => candle_metal_kernels::GgmlDType::Q8_1,
        GgmlDType::Q2K => candle_metal_kernels::GgmlDType::Q2K,
        GgmlDType::Q3K => candle_metal_kernels::GgmlDType::Q3K,
        GgmlDType::Q4K => candle_metal_kernels::GgmlDType::Q4K,
        GgmlDType::Q5K => candle_metal_kernels::GgmlDType::Q5K,
        GgmlDType::Q6K => candle_metal_kernels::GgmlDType::Q6K,
        GgmlDType::Q8K => candle_metal_kernels::GgmlDType::Q8K,
        GgmlDType::F16 => candle_metal_kernels::GgmlDType::F16,
        GgmlDType::F32 => candle_metal_kernels::GgmlDType::F32,
        GgmlDType::BF16 => candle_metal_kernels::GgmlDType::BF16,
        GgmlDType::IQ4NL => candle_metal_kernels::GgmlDType::IQ4NL,
        GgmlDType::IQ4XS => candle_metal_kernels::GgmlDType::IQ4XS,
        GgmlDType::IQ3S => candle_metal_kernels::GgmlDType::IQ3S,
        GgmlDType::IQ3XXS => candle_metal_kernels::GgmlDType::IQ3XXS,
        GgmlDType::IQ2S => candle_metal_kernels::GgmlDType::IQ2S,
        GgmlDType::IQ2XS => candle_metal_kernels::GgmlDType::IQ2XS,
        GgmlDType::IQ2XXS => candle_metal_kernels::GgmlDType::IQ2XXS,
        GgmlDType::MXFP4 | GgmlDType::IQ1S | GgmlDType::Q2_0 => unreachable!("repacked at upload"),
        GgmlDType::IQ1M => candle_metal_kernels::GgmlDType::IQ1M,
    }
}

/// The (token, choice) pairs of a mixture of experts grouped by expert on Metal, for
/// [`super::QTensor::moe_grouped_forward`]: made once for a layer's three products.
pub struct MoeGroups {
    pub(crate) tokens: usize,
    pub(crate) topk: usize,
    pub(crate) experts: usize,
    /// The pairs (`token * topk + choice`) by expert.
    order: Arc<Buffer>,
    /// `(expert, its first pair's place in order, how many, 0)`, up to 32 pairs each; empty ones after the last.
    tiles: Arc<Buffer>,
    max_tiles: usize,
}

impl MoeGroups {
    /// `ids` `(T, topk)` u32, contiguous, of `experts`.
    pub(crate) fn new(ids: &MetalStorage, ids_l: &Layout, experts: usize) -> Result<Self> {
        use candle_metal_kernels::{call_fused, FusedArg, FusedGrid, MOE_TILE_PAIRS};
        let (tokens, topk) = ids_l.shape().dims2()?;
        if ids.dtype() != DType::U32 || !ids_l.is_contiguous() || experts == 0 {
            crate::bail!("MoeGroups: the ids must be contiguous u32")
        }
        let device = ids.device();
        let pairs = tokens * topk;
        // Each expert's pairs fill whole tiles but for its last.
        let max_tiles = pairs / MOE_TILE_PAIRS + experts.min(pairs);
        let buffer = |n: usize| {
            device
                .new_buffer_builder()
                .with_size_for(n, DType::U32)
                .with_label("moe_groups")
                .build()
        };
        let (order, tiles) = (buffer(pairs)?, buffer(4 * max_tiles)?);
        let encoder = device.command_encoder()?;
        call_fused(
            device.device(),
            &encoder,
            device.kernels(),
            "moe_group",
            &[
                FusedArg::In(
                    ids.buffer(),
                    ids_l.start_offset() * DType::U32.size_in_bytes(),
                ),
                FusedArg::Out(&order, 0),
                FusedArg::Out(&tiles, 0),
                FusedArg::I32(pairs as i32),
                FusedArg::I32(experts as i32),
                FusedArg::I32(MOE_TILE_PAIRS as i32),
                FusedArg::I32(max_tiles as i32),
            ],
            &[experts * 4],
            FusedGrid::Groups([1, 1, 1], 512),
        )
        .map_err(crate::MetalError::from)?;
        Ok(Self {
            tokens,
            topk,
            experts,
            order,
            tiles,
            max_tiles,
        })
    }
}
