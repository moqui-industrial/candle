//! Quantized tensors on a Vulkan device against the CPU: products of one, a few and many rows (the matrix-vector and
//! tiled kernels) of every type with kernels, at K and N that are no multiple of a tile, with inputs at an offset and
//! in f16 and bf16; dequantization, embedding lookups and the experts' products; a type without kernels on the host.
//! They run on the device `CANDLE_VULKAN_DEVICE` names, else the first.
#![cfg(feature = "vulkan")]

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{test_utils::vulkan_test_device, vulkan, DType, Device, Module, Result, Tensor};

/// The types with Vulkan kernels.
const TYPES: &[GgmlDType] = &[
    GgmlDType::MXFP4,
    GgmlDType::Q2_0,
    GgmlDType::Q4_0,
    GgmlDType::Q4_1,
    GgmlDType::Q5_0,
    GgmlDType::Q5_1,
    GgmlDType::Q8_0,
    GgmlDType::Q2K,
    GgmlDType::Q3K,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
    GgmlDType::IQ4NL,
    GgmlDType::IQ4XS,
    GgmlDType::IQ3S,
    GgmlDType::IQ3XXS,
    GgmlDType::IQ2S,
    GgmlDType::IQ2XS,
    GgmlDType::IQ2XXS,
    GgmlDType::IQ1S,
    GgmlDType::IQ1M,
];

/// Values in [-1, 1) from a seed, the same on every run.
fn pseudo_random(shape: &[usize], seed: u64) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1.
        })
        .collect();
    Tensor::from_vec(v, shape, &Device::Cpu)
}

/// `n` blocks of a grid type (which has no quantizer: its blocks come from files), pseudo-random but for their scale:
/// every code of these types is a valid one.
fn grid_blocks(dtype: GgmlDType, n: usize, seed: u64) -> Vec<u8> {
    let d = half::f16::from_f32(0.0123).to_bits();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut out = Vec::with_capacity(n * dtype.type_size());
    for _ in 0..n {
        let mut block: Vec<u8> = (0..dtype.type_size())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect();
        if dtype == GgmlDType::MXFP4 {
            block[0] = 118 + block[0] % 5;
        } else if dtype == GgmlDType::IQ1M {
            // The scale is in the high 4 bits of the last four u16.
            for i in 0..4 {
                let b = &mut block[48 + 2 * i + 1];
                *b = (*b & 0xf) | (((d >> (4 * i)) & 0xf) << 4) as u8;
            }
        } else {
            block[..2].copy_from_slice(&d.to_le_bytes());
        }
        out.extend(block);
    }
    out
}

/// A weight of `dtype` on the CPU and the same blocks on the device.
fn weights(
    dtype: GgmlDType,
    dims: &[usize],
    seed: u64,
    device: &Device,
) -> Result<(QTensor, QTensor)> {
    let cpu = if dtype.is_read_only() {
        let n: usize = dims.iter().product::<usize>() / dtype.block_size();
        let raw = grid_blocks(dtype, n, seed);
        candle_core::quantized::ggml_file::qtensor_from_ggml(
            dtype,
            &raw,
            dims.to_vec(),
            &Device::Cpu,
        )?
    } else {
        QTensor::quantize(&pseudo_random(dims, seed)?, dtype)?
    };
    let data = cpu.data()?;
    let gpu =
        candle_core::quantized::ggml_file::qtensor_from_ggml(dtype, &data, dims.to_vec(), device)?;
    Ok((cpu, gpu))
}

/// `got` against `want`, both f32 on the CPU: within `tol` of the largest magnitude of `want`.
fn close(want: &Tensor, got: &Tensor, tol: f32, what: &str) -> Result<()> {
    assert_eq!(want.dims(), got.dims(), "{what}");
    let w = want.flatten_all()?.to_vec1::<f32>()?;
    let g = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let scale = w.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in w.iter().zip(&g).enumerate() {
        assert!(
            (a - b).abs() <= tol * scale,
            "{what}: element {i}: want {a}, vulkan {b} (scale {scale})"
        );
    }
    Ok(())
}

/// The product with the weight dequantized on the CPU, in f32: what the kernels compute but for their order of sums
/// (and, for the tiled cooperative one, the input rounded to f16).
fn reference(w: &QTensor, x: &Tensor) -> Result<Tensor> {
    let wd = w.dequantize(&Device::Cpu)?;
    x.to_dtype(DType::F32)?.matmul(&wd.t()?)
}

/// Held by each test: the fallback counters are the process's, so a test that counts none must not run beside one
/// that falls back.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn no_fallbacks(before: &[(&'static str, u64)], what: &str) {
    let after = vulkan::fallback_counts();
    assert_eq!(
        before,
        after.as_slice(),
        "{what}: an op fell back to the CPU"
    );
}

/// Every type, one row (decode), a few (the matrix-vector kernel's columns) and many (the tiled kernel, with partial
/// tiles), K of several blocks, N that is no multiple of a workgroup's rows.
#[test]
fn products_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    for &dtype in TYPES {
        let k = if dtype.block_size() == 256 {
            768
        } else {
            352usize.next_multiple_of(dtype.block_size())
        };
        for n in [7, 129] {
            let (cpu, gpu) = weights(dtype, &[n, k], n as u64, &device)?;
            let mm = QMatMul::from_qtensor(gpu)?;
            for m in [1, 3, 8, 9, 70] {
                let x = pseudo_random(&[m, k], 100 + m as u64)?;
                let want = reference(&cpu, &x)?;
                let before = vulkan::fallback_counts();
                let got = mm.forward(&x.to_device(&device)?)?;
                no_fallbacks(&before, &format!("{dtype:?} {m}x{k} by {n}"));
                // f32 sums in another order; the tiled product with cooperative matrices rounds x to f16.
                close(&want, &got, 4e-3, &format!("{dtype:?} {m}x{k} by {n}"))?;
            }
        }
    }
    Ok(())
}

/// Complete tiles for low-bit prompts and 16-token draft verification, at a
/// nonzero input offset. In particular, exercise both halves of every GGML
/// block and cross a superblock boundary. Partial tiles use the guarded kernel.
#[test]
fn dense_low_bit_products() -> Result<()> {
    use GgmlDType::*;
    let _serial = serial();
    let device = vulkan_test_device()?;
    let k = 4096;
    for dtype in [
        IQ3S, IQ3XXS, IQ2S, IQ2XS, IQ2XXS, Q2K, Q3K, IQ1M, IQ1S, IQ4XS, Q8_0, Q6K, Q2_0,
    ] {
        let prefetch = matches!(dtype, IQ3S | IQ3XXS | IQ2S | IQ2XS | IQ2XXS | Q2K | Q3K);
        let n = if prefetch { 1280 } else { 512 };
        let (cpu, gpu) = weights(dtype, &[n, k], 91, &device)?;
        let mm = QMatMul::from_qtensor(gpu)?;
        let input = pseudo_random(&[258, k], 92)?;
        let x = input.to_device(&device)?;
        let want = reference(&cpu, &input.narrow(0, 1, 257)?.contiguous()?)?;
        for m in [1, 16, 17, 128, 129, 256, 257] {
            let before = vulkan::fallback_counts();
            let got = mm.forward(&x.narrow(0, 1, m)?)?;
            let what = format!("{dtype:?} {m}x{k} by {n}");
            no_fallbacks(&before, &what);
            close(&want.narrow(0, 0, m)?, &got, 4e-3, &what)?;
        }
        if prefetch {
            // A rectangular grid of 10 by 16 full 128x128 tiles.
            // Reuse the CPU product, including rows on both sides of tile boundaries.
            let wide = x.narrow(0, 1, 256)?.repeat((8, 1))?;
            let before = vulkan::fallback_counts();
            let got = mm.forward(&wide)?;
            let what = format!("{dtype:?} wide prompt");
            no_fallbacks(&before, &what);
            close(&want.narrow(0, 0, 256)?.repeat((8, 1))?, &got, 4e-3, &what)?;
        }
    }
    Ok(())
}

/// The deep projection uses 64 weight rows and 128 tokens per tile. Its
/// 65-by-2 grid tests both the tile order and a width not divisible by 128.
#[test]
fn deep_iq3_prompt() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (m, n, k) = (256, 4160, 8448);
    let (cpu, gpu) = weights(GgmlDType::IQ3XXS, &[n, k], 93, &device)?;
    let mm = QMatMul::from_qtensor(gpu)?;
    let input = pseudo_random(&[m, k], 94)?;
    let x = input.to_device(&device)?;
    let want = reference(&cpu, &input)?;
    let before = vulkan::fallback_counts();
    let got = mm.forward(&x)?;
    no_fallbacks(&before, "deep IQ3_XXS");
    close(&want, &got, 4e-3, "deep IQ3_XXS")?;

    // One output row short of a full tile must use guarded stores.
    let (_, gpu) = weights(GgmlDType::IQ3XXS, &[n - 1, k], 93, &device)?;
    let mm = QMatMul::from_qtensor(gpu)?;
    let got = mm.forward(&x)?;
    no_fallbacks(&before, "partial IQ3_XXS");
    close(&want.narrow(1, 0, n - 1)?, &got, 4e-3, "partial IQ3_XXS")
}

/// One and four subgroups, with a partial final workgroup for comparison.
#[test]
fn packed_iq_decode() -> Result<()> {
    use GgmlDType::*;
    let _serial = serial();
    let device = vulkan_test_device()?;
    let k = 4096;
    let full = pseudo_random(&[2, k], 67)?;
    let input = full.to_device(&device)?.narrow(0, 1, 1)?;
    let x = full.narrow(0, 1, 1)?;
    for dtype in [IQ3S, IQ3XXS, IQ2S] {
        for n in [512, 513, 8320] {
            let (cpu, gpu) = weights(dtype, &[n, k], 32, &device)?;
            let mm = QMatMul::from_qtensor(gpu)?;
            let want = reference(&cpu, &x)?;
            let before = vulkan::fallback_counts();
            let got = mm.forward(&input)?;
            let what = format!("{dtype:?} single by {n}");
            no_fallbacks(&before, &what);
            close(&want, &got, 1e-4, &what)?;
            let residual = pseudo_random(&[2, n], 68)?;
            let other = residual.to_device(&device)?.narrow(0, 1, 1)?;
            let sum = mm.forward_add(&input, &other)?;
            no_fallbacks(&before, &what);
            close(&(&want + residual.narrow(0, 1, 1)?)?, &sum, 1e-4, &what)?;
        }
    }
    Ok(())
}

#[test]
fn q8_verification_matches_individual_decode_rows() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    for (n, k) in [(24, 3072), (512, 768), (256, 4096)] {
        let (_, gpu) = weights(GgmlDType::Q8_0, &[n, k], 81, &device)?;
        let matrix = QMatMul::from_qtensor(gpu.with_vulkan_q8_single_rows())?;
        let x = pseudo_random(&[9, k], 13)?.to_device(&device)?;
        let before = vulkan::fallback_counts();
        let mut rows = Vec::new();
        for i in 1..=8 {
            rows.push(matrix.forward(&x.narrow(0, i, 1)?)?);
            if matches!(i, 2 | 3 | 4 | 8) {
                let got = matrix.forward(&x.narrow(0, 1, i)?)?;
                let want = Tensor::cat(&rows, 0)?;
                assert_eq!(got.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
            }
        }
        no_fallbacks(&before, "Q8_0 single-row verification");
    }
    Ok(())
}

/// Full 64- and 128-row cooperative stores, the four trailing channels of
/// Qwen4's narrow projection, and a partial prompt with nonzero input offset.
#[test]
fn q8_prompt_products() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    for (m, n, k) in [
        (128, 512, 256),
        (512, 2048, 256),
        (129, 260, 2048),
        (128, 260, 2080),
        (129, 512, 256),
    ] {
        let (cpu, gpu) = weights(GgmlDType::Q8_0, &[n, k], 129, &device)?;
        let input = pseudo_random(&[m * k + 4], 51)?;
        let rows = |data: &Tensor| data.narrow(0, 4, m * k)?.reshape((m, k));
        let want = reference(&cpu, &rows(&input)?)?;
        let before = vulkan::fallback_counts();
        let got = QMatMul::from_qtensor(gpu)?.forward(&rows(&input.to_device(&device)?)?)?;
        no_fallbacks(&before, "Q8_0 prompt");
        let err = relative_error(&want, &got)?;
        assert!(err < 1e-3, "Q8_0 {m}x{k} by {n}: {err}");
    }
    Ok(())
}

/// Q5_K high bits span four successive tiles along K. Check all of them
/// at a nonzero input offset, and a prompt just short of a full tile.
#[test]
fn paired_q5k_products() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (n, k) = (2048, 4096); // K large enough to bypass optional FP16 accumulation.
    let (cpu, gpu) = weights(GgmlDType::Q5K, &[n, k], 73, &device)?;
    let mm = QMatMul::from_qtensor(gpu)?;
    for m in [127, 128, 512] {
        let x = pseudo_random(&[m + 1, k], 119)?;
        let want = reference(&cpu, &x.narrow(0, 1, m)?)?;
        let before = vulkan::fallback_counts();
        let got = mm.forward(&x.to_device(&device)?.narrow(0, 1, m)?)?;
        no_fallbacks(&before, "paired Q5_K");
        let err = relative_error(&want, &got)?;
        assert!(err < 1e-3, "Q5_K {m}x{k} by {n}: {err}");
    }
    Ok(())
}

/// Both the direct cooperative stores and the bounded stores at a prompt
/// tail, with nonzero input offset and distinct scales in each half-block.
#[test]
fn paired_q4k_products() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let k = 4096;
    // Include full prefetch tiles at both 64x64 and 128x128.
    for (m, n) in [
        (16, 64),
        (64, 128),
        (65, 127),
        (37, 65),
        (128, 1024),
        (256, 4096),
    ] {
        let (cpu, gpu) = weights(GgmlDType::Q4K, &[n, k], 139, &device)?;
        let input = pseudo_random(&[m * k + 4], 49)?;
        let rows = |data: &Tensor| data.narrow(0, 4, m * k)?.reshape((m, k));
        let x = rows(&input)?;
        let before = vulkan::fallback_counts();
        let got = QMatMul::from_qtensor(gpu)?.forward(&rows(&input.to_device(&device)?)?)?;
        no_fallbacks(&before, "paired Q4_K");
        let err = relative_error(&reference(&cpu, &x)?, &got)?;
        assert!(err < 1e-3, "Q4_K {m}x{k} by {n}: {err}");
    }
    Ok(())
}

/// A narrow Q4_K verification batch at Glimmer's hidden width. Cover a partial
/// output tile, the last full column tile and the switch back to a wider tile.
#[test]
fn narrow_q4k_products() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (n, k) = (65, 6656);
    let (cpu, gpu) = weights(GgmlDType::Q4K, &[n, k], 71, &device)?;
    let mm = QMatMul::from_qtensor(gpu)?;
    for m in [15, 16, 17] {
        let x = pseudo_random(&[m, k], 72)?;
        let before = vulkan::fallback_counts();
        let got = mm.forward(&x.to_device(&device)?)?;
        no_fallbacks(&before, "narrow Q4_K");
        let err = relative_error(&reference(&cpu, &x)?, &got)?;
        assert!(err < 1e-3, "Q4_K {m}x{k} by {n}: {err}");
    }
    Ok(())
}

/// The product with a residual added (`QMatMul::forward_add`): in one dispatch for a few rows, the product and then
/// the sum for many, against the CPU's product plus the residual; batched input (b, t, k).
#[test]
fn products_with_a_residual_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    for &dtype in TYPES {
        let k = if dtype.block_size() == 256 {
            768
        } else {
            352usize.next_multiple_of(dtype.block_size())
        };
        let n = 129;
        let (cpu, gpu) = weights(dtype, &[n, k], 7, &device)?;
        let mm = QMatMul::from_qtensor(gpu)?;
        for m in [1, 3, 8, 70] {
            let x = pseudo_random(&[1, m, k], 200 + m as u64)?;
            let r = pseudo_random(&[1, m, n], 300 + m as u64)?;
            let want = (reference(&cpu, &x.squeeze(0)?)?.unsqueeze(0)? + &r)?;
            let before = vulkan::fallback_counts();
            let got = mm.forward_add(&x.to_device(&device)?, &r.to_device(&device)?)?;
            no_fallbacks(
                &before,
                &format!("{dtype:?} {m}x{k} by {n} with a residual"),
            );
            close(
                &want,
                &got,
                4e-3,
                &format!("{dtype:?} {m}x{k} by {n} with a residual"),
            )?;
        }
    }
    Ok(())
}

/// Inputs at an offset (a multiple of four elements and not), batched in three dims, and in f16 and bf16, whose
/// results come back in the input's dtype.
#[test]
fn product_inputs_of_every_layout_and_dtype() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (n, k) = (96, 512);
    for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0, GgmlDType::Q6K] {
        let (cpu, gpu) = weights(dtype, &[n, k], 5, &device)?;
        let mm = QMatMul::from_qtensor(gpu)?;
        for m in [1, 2, 40] {
            let flat = pseudo_random(&[m * k + 3], 9)?;
            for start in [0, 1, 3] {
                let x = flat.narrow(0, start, m * k)?.reshape((m, k))?;
                let xg = flat
                    .to_device(&device)?
                    .narrow(0, start, m * k)?
                    .reshape((m, k))?;
                let what = format!("{dtype:?} {m} rows from {start}");
                let before = vulkan::fallback_counts();
                let got = mm.forward(&xg)?;
                no_fallbacks(&before, &what);
                close(&reference(&cpu, &x)?, &got, 4e-3, &what)?;
            }
            let x3 = pseudo_random(&[2, m, k], 11)?;
            let got = mm.forward(&x3.to_device(&device)?)?;
            assert_eq!(got.dims(), &[2, m, n]);
            close(
                &reference(&cpu, &x3.reshape((2 * m, k))?)?.reshape((2, m, n))?,
                &got,
                4e-3,
                &format!("{dtype:?} batched"),
            )?;
            for half in [DType::F16, DType::BF16] {
                let xh = pseudo_random(&[m, k], 13)?.to_dtype(half)?;
                let got = mm.forward(&xh.to_device(&device)?)?;
                assert_eq!(got.dtype(), half);
                let tol = if half == DType::F16 { 5e-3 } else { 2e-2 };
                close(
                    &reference(&cpu, &xh)?,
                    &got,
                    tol,
                    &format!("{dtype:?} {half:?}"),
                )?;
            }
        }
    }
    Ok(())
}

/// Dequantization and embedding lookups give the CPU's values; the F32, F16 and BF16 types are dense on the device.
#[test]
fn dequantize_and_embedding_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let types = TYPES
        .iter()
        .copied()
        .chain([GgmlDType::F32, GgmlDType::F16, GgmlDType::BF16]);
    for dtype in types {
        let (rows, hidden) = (37, 512);
        let (cpu, gpu) = weights(dtype, &[rows, hidden], 21, &device)?;
        let before = vulkan::fallback_counts();
        let d = gpu.dequantize(&device)?;
        close(
            &cpu.dequantize(&Device::Cpu)?,
            &d,
            1e-6,
            &format!("{dtype:?} dequantize"),
        )?;
        let ids_c = Tensor::new(&[3u32, 0, 36, 3, 17], &Device::Cpu)?;
        let e = gpu.embedding(&ids_c.to_device(&device)?)?;
        no_fallbacks(&before, &format!("{dtype:?} dequantize and embedding"));
        close(
            &cpu.embedding(&ids_c)?,
            &e,
            1e-6,
            &format!("{dtype:?} embedding"),
        )?;
        // ids of another dtype and shape.
        let ids2 = Tensor::new(&[[1i64, 2], [36, 0]], &Device::Cpu)?;
        let e2 = gpu.embedding(&ids2.to_device(&device)?)?;
        assert_eq!(e2.dims(), &[2, 2, hidden]);
        close(
            &cpu.embedding(&ids2)?,
            &e2,
            1e-6,
            &format!("{dtype:?} embedding of i64"),
        )?;
        // i32 ids (a script's token ids) on the device, with no cast and no fallback.
        let before = vulkan::fallback_counts();
        let ids3 = Tensor::new(&[36i32, 3, 0], &Device::Cpu)?;
        let e3 = gpu.embedding(&ids3.to_device(&device)?)?;
        no_fallbacks(&before, &format!("{dtype:?} embedding of i32"));
        close(
            &cpu.embedding(&ids3.to_dtype(DType::U32)?)?,
            &e3,
            1e-6,
            &format!("{dtype:?} embedding of i32"),
        )?;
        // the blocks read back are the file's.
        assert_eq!(cpu.data()?.as_ref(), gpu.data()?.as_ref(), "{dtype:?} data");
    }
    Ok(())
}

/// The largest error of `got` against `want`, over `want`'s largest magnitude.
fn relative_error(want: &Tensor, got: &Tensor) -> Result<f32> {
    let w = want.flatten_all()?.to_vec1::<f32>()?;
    let g = got
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(w.len(), g.len());
    assert!(w.iter().chain(&g).all(|x| x.is_finite()));
    let scale = w.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    Ok(w.iter()
        .zip(&g)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale)
}

/// Long rows against the products dequantized on the CPU, within each path's bound: K just under 4096 (the K-quants'
/// 3840, the 32-value types' 4064) and Qwen4's experts' 2048, dense and grouped by expert, of a weight of more rows than
/// a workgroup-scope tile (128) with a partial last tile. The f32-accumulating kernels (the default) within 1e-3 of the
/// largest result (measured 2.5e-4 to 2.9e-4 on the RTX 5070 Ti); with `CANDLE_VULKAN_COOPMAT2=1` on a device that has
/// NVIDIA's workgroup-scope matrices, whose f16 accumulator ran 2.7e-3 to 4.7e-3 there, within 1.2e-2.
#[test]
fn long_products_within_their_bound() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let cm2 = match &device {
        Device::Vulkan(d) => d.workgroup_matrices(),
        _ => false,
    };
    let (n, m) = (200, 70);
    for (dtype, k) in [
        (GgmlDType::Q4K, 3840),
        (GgmlDType::Q6K, 3840),
        (GgmlDType::Q8_0, 4064),
        (GgmlDType::Q4K, 2048),
    ] {
        let bound = if cm2 && dtype.block_size() == 256 {
            1.2e-2
        } else {
            1e-3
        };
        let (cpu, gpu) = weights(dtype, &[n, k], 71, &device)?;
        let x = pseudo_random(&[m, k], 72)?;
        let got = QMatMul::from_qtensor(gpu)?.forward(&x.to_device(&device)?)?;
        let err = relative_error(&reference(&cpu, &x)?, &got)?;
        println!("{dtype:?} {m}x{k} by {n}: {err:.2e} of the largest");
        assert!(err < bound, "{dtype:?} {m}x{k} by {n}: {err} past {bound}");
    }
    // Qwen4's experts: K 2048, grouped by expert, every pair of a token's two choices its own row.
    let (experts, topk, tokens, k) = (4, 2, 40, 2048);
    let bound = if cm2 { 1.2e-2 } else { 1e-3 };
    for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0] {
        let (cpu, gpu) = weights(dtype, &[experts, n, k], 73, &device)?;
        let ids: Vec<u32> = (0..tokens * topk).map(|i| (i % experts) as u32).collect();
        let ids_c = Tensor::from_vec(ids, (tokens, topk), &Device::Cpu)?;
        let x = pseudo_random(&[tokens, topk, k], 74)?;
        let got = gpu
            .moe_mmq_forward(
                &x.reshape((tokens * topk, k))?.to_device(&device)?,
                &ids_c.to_device(&device)?,
            )?
            .expect("a kernel");
        let err = relative_error(&reference_moe(&cpu, &x, &ids_c)?, &got)?;
        println!("{dtype:?} experts, K {k}: {err:.2e} of the largest");
        assert!(err < bound, "{dtype:?} experts, K {k}: {err} past {bound}");
    }
    Ok(())
}

/// Experts chosen by id: one row per token for all its choices, and one per choice; one token and several.
#[test]
fn experts_by_id_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (experts, n, topk) = (6, 40, 3);
    for &dtype in TYPES {
        // An even count of blocks, as the CPU's Q4_1 product needs.
        let k = 512;
        let (cpu, gpu) = weights(dtype, &[experts, n, k], 31, &device)?;
        for tokens in [1, 5] {
            let ids: Vec<u32> = (0..tokens * topk)
                .map(|i| ((i * 7 + 2) % experts) as u32)
                .collect();
            let ids_c = Tensor::from_vec(ids, (tokens, topk), &Device::Cpu)?;
            for x_rows in [1, topk] {
                let x = pseudo_random(&[tokens, x_rows, k], 41)?;
                let want = cpu.indexed_moe_forward(&x, &ids_c)?;
                let before = vulkan::fallback_counts();
                let got =
                    gpu.indexed_moe_forward(&x.to_device(&device)?, &ids_c.to_device(&device)?)?;
                let what = format!("{dtype:?} {tokens} tokens, {x_rows} rows each");
                no_fallbacks(&before, &what);
                // The CPU multiplies by x quantized to 8 bits; the device by x in f32.
                close(&want, &got, 2e-2, &what)?;
                close(&reference_moe(&cpu, &x, &ids_c)?, &got, 4e-3, &what)?;
            }
        }
    }
    Ok(())
}

/// A prompt's experts grouped by expert (`moe_mmq_forward`): many tokens, an expert chosen by more of them than a tile
/// holds and one by none, a row per token and a row per choice, every type; against the products dequantized on the
/// CPU.
#[test]
fn grouped_experts_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (experts, n, topk, tokens) = (7, 136, 3, 45);
    for &dtype in TYPES {
        let k = if dtype.block_size() == 256 { 512 } else { 320 };
        let (cpu, gpu) = weights(dtype, &[experts, n, k], 53, &device)?;
        // Expert 0 takes every token's first choice (45 pairs, past a tile of 32), experts 1 to 5 the others; expert 6
        // none.
        let ids: Vec<u32> = (0..tokens * topk)
            .map(|i| if i % topk == 0 { 0 } else { (1 + i % 5) as u32 })
            .collect();
        let ids_c = Tensor::from_vec(ids, (tokens, topk), &Device::Cpu)?;
        // The routing grouped once, for both forms of x, as a layer's gate, up and down products share it.
        let groups =
            QTensor::moe_tiles_from_topk(&ids_c.to_device(&device)?, experts)?.expect("on Vulkan");
        for x_rows in [1, topk] {
            let x = pseudo_random(&[tokens, x_rows, k], 61)?;
            let want = reference_moe(&cpu, &x, &ids_c)?;
            let before = vulkan::fallback_counts();
            let got = gpu
                .moe_mmq_forward(
                    &x.reshape((tokens * x_rows, k))?.to_device(&device)?,
                    &ids_c.to_device(&device)?,
                )?
                .expect("a kernel for every type");
            let what = format!("{dtype:?} grouped, {x_rows} rows a token");
            no_fallbacks(&before, &what);
            // The cooperative kernel rounds x to f16.
            close(&want, &got, 4e-3, &what)?;
            let again = gpu
                .moe_mmq_forward_grouped(
                    &x.reshape((tokens * x_rows, k))?.to_device(&device)?,
                    &groups,
                )?
                .expect("a kernel for every type");
            close(&want, &again, 4e-3, &format!("{what}, grouped once"))?;
        }
    }
    Ok(())
}

/// The device grouping at its maximum pair count, with an offset. First fill
/// every tile slot (255 singletons and one hot expert), then leave most empty.
/// Verify both row maps against checked host grouping, including expert 255.
#[test]
fn device_grouping_preserves_rows() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (experts, tokens, topk, n, k) = (256, 1024, 8, 32, 64);
    let (_, gpu) = weights(GgmlDType::Q8_0, &[experts, n, k], 31, &device)?;
    let pairs = tokens * topk;
    for singletons in [255, 0] {
        let ids: Vec<u32> = (0..pairs)
            .map(|i| if i < singletons { i as u32 } else { 255 })
            .collect();
        let ids = Tensor::from_vec(
            [vec![u32::MAX; topk], ids].concat(),
            (tokens + 1, topk),
            &device,
        )?;
        assert!(QTensor::moe_tiles(&ids, experts).is_err());
        let ids = ids.narrow(0, 1, tokens)?;
        let host = QTensor::moe_tiles(&ids, experts)?.expect("on Vulkan");
        let grouped = QTensor::moe_tiles_from_topk(&ids, experts)?.expect("on Vulkan");
        for rows in [tokens, pairs] {
            let x = pseudo_random(&[rows, k], 119)?.to_device(&device)?;
            let project = |groups| -> Result<Vec<f32>> {
                gpu.moe_mmq_forward_grouped(&x, groups)?
                    .expect("Q8_0")
                    .flatten_all()?
                    .to_vec1()
            };
            assert_eq!(project(&host)?, project(&grouped)?);
        }
    }
    Ok(())
}

/// Narrow up and wide down products used during token verification. Pad
/// each expert by four rows to force the ordinary path on the same data.
#[test]
fn iq1_m_indexed_verification_matches_unpacked_experts() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (experts, n, topk) = (3, 48, 10);
    let dtype = GgmlDType::IQ1M;
    for (k, rows) in [(768, 1), (4096, topk)] {
        let (cpu, gpu) = weights(dtype, &[experts, n, k], 87, &device)?;
        let mut padded = Vec::new();
        let bytes = k / dtype.block_size() * dtype.type_size();
        for expert in cpu.data()?.chunks_exact(n * bytes) {
            padded.extend_from_slice(expert);
            padded.extend_from_slice(&expert[..4 * bytes]);
        }
        let old = candle_core::quantized::ggml_file::qtensor_from_ggml(
            dtype,
            &padded,
            vec![experts, n + 4, k],
            &device,
        )?;
        for tokens in 1..=4 {
            let ids: Vec<u32> = (0..=tokens * topk).map(|i| (i % experts) as u32).collect();
            let ids = Tensor::from_vec(ids, tokens * topk + 1, &Device::Cpu)?;
            let ids_g = ids
                .to_device(&device)?
                .narrow(0, 1, tokens * topk)?
                .reshape((tokens, topk))?;
            let x = pseudo_random(&[tokens + 1, rows, k], 321)?;
            let xg = x.to_device(&device)?.narrow(0, 1, tokens)?;
            let want = reference_moe(
                &cpu,
                &x.narrow(0, 1, tokens)?,
                &ids_g.to_device(&Device::Cpu)?,
            )?;
            let before = vulkan::fallback_counts();
            let got = gpu.indexed_moe_forward(&xg, &ids_g)?;
            let regular = old.indexed_moe_forward(&xg, &ids_g)?.narrow(2, 0, n)?;
            no_fallbacks(&before, "IQ1_M verification");
            close(&want, &got, 1e-4, "IQ1_M indexed verification")?;
            close(&regular, &got, 0., "IQ1_M reduction order")?;
        }
    }
    Ok(())
}

/// The wide IQ3 tiles, with a partial last output tile, two superblocks
/// along K and more than 32 pairs for one expert. Give the others 15, 16
/// and 17 pairs to cover skipping the second 16-column matrix exactly
/// up to its boundary. Exercise gate/up and per-choice down routing.
#[test]
fn wide_three_bit_experts_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (experts, n, k, tokens, topk) = (4, 136, 512, 48, 2);
    let ids: Vec<u32> = (0..tokens)
        .flat_map(|i| [0, 1 + u32::from(i >= 15) + u32::from(i >= 31)])
        .collect();
    let ids = Tensor::from_vec(ids, (tokens, topk), &Device::Cpu)?;
    let device_ids = ids.to_device(&device)?;
    let groups = QTensor::moe_tiles(&device_ids, experts)?.expect("on Vulkan");
    let routed = QTensor::moe_tiles_from_topk(&device_ids, experts)?.expect("on Vulkan");
    for dtype in [GgmlDType::IQ3S, GgmlDType::IQ3XXS, GgmlDType::Q3K] {
        let (cpu, gpu) = weights(dtype, &[experts, n, k], 73, &device)?;
        for rows in [1, topk] {
            // The cached input bases include the layout offset for both row maps.
            let x = pseudo_random(&[tokens * rows + 1, k], 61)?;
            let want = reference_moe(
                &cpu,
                &x.narrow(0, 1, tokens * rows)?.reshape((tokens, rows, k))?,
                &ids,
            )?;
            let input = x.to_device(&device)?.narrow(0, 1, tokens * rows)?;
            let before = vulkan::fallback_counts();
            let got = gpu
                .moe_mmq_forward_grouped(&input, &groups)?
                .expect("three-bit experts");
            let grouped = gpu
                .moe_mmq_forward_grouped(&input, &routed)?
                .expect("three-bit experts");
            assert_eq!(
                got.flatten_all()?.to_vec1::<f32>()?,
                grouped.flatten_all()?.to_vec1::<f32>()?
            );
            let what = format!("wide {dtype:?}, {rows} rows per token");
            no_fallbacks(&before, &what);
            close(&want, &got, 4e-3, &what)?;
        }
    }
    Ok(())
}

/// The experts' products with each expert dequantized on the CPU, in f32.
fn reference_moe(w: &QTensor, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let wd = w.dequantize(&Device::Cpu)?;
    let (tokens, x_rows, _) = x.dims3()?;
    let ids = ids.to_vec2::<u32>()?;
    let mut rows = Vec::new();
    for (t, choices) in ids.iter().enumerate() {
        for (j, &e) in choices.iter().enumerate() {
            let xr = x
                .get(t)?
                .get(if x_rows == 1 { 0 } else { j })?
                .unsqueeze(0)?;
            rows.push(xr.matmul(&wd.get(e as usize)?.t()?)?.squeeze(0)?);
        }
    }
    Tensor::stack(&rows, 0)?.reshape((tokens, ids[0].len(), ()))
}

/// A type without kernels keeps its blocks on the host, and its products run on the CPU, counted.
#[test]
fn a_type_without_kernels_falls_back() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let w = pseudo_random(&[16, 256], 3)?;
    let cpu = QTensor::quantize(&w, GgmlDType::Q8K)?;
    let gpu = QTensor::quantize(&w.to_device(&device)?, GgmlDType::Q8K)?;
    assert!(gpu.device().same_device(&device));
    let x = pseudo_random(&[2, 256], 4)?;
    let before = vulkan::fallback_count("qmatmul");
    let got = QMatMul::from_qtensor(gpu)?.forward(&x.to_device(&device)?)?;
    assert!(vulkan::fallback_count("qmatmul") > before);
    close(&QMatMul::from_qtensor(cpu)?.forward(&x)?, &got, 1e-5, "Q8K")?;
    Ok(())
}

/// Products with K of 1024 and more (where the matrix-vector kernels take four subgroups to a workgroup on NVIDIA and
/// Intel) and many rows, of every type.
#[test]
fn products_of_long_rows_agree_with_the_cpu() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    for &dtype in TYPES {
        let (n, k) = (300, 2560);
        let (cpu, gpu) = weights(dtype, &[n, k], 7, &device)?;
        let mm = QMatMul::from_qtensor(gpu)?;
        for m in [1, 5, 40] {
            let x = pseudo_random(&[m, k], 8)?;
            let before = vulkan::fallback_counts();
            let got = mm.forward(&x.to_device(&device)?)?;
            let what = format!("{dtype:?} {m}x{k} by {n}");
            no_fallbacks(&before, &what);
            close(&reference(&cpu, &x)?, &got, 4e-3, &what)?;
        }
    }
    Ok(())
}

/// A strided input (a transposed one) is made contiguous on the device, not run on the CPU.
#[test]
fn a_strided_input_runs_on_the_device() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (n, k) = (64, 256);
    let (cpu, gpu) = weights(GgmlDType::Q4K, &[n, k], 9, &device)?;
    let mm = QMatMul::from_qtensor(gpu)?;
    for m in [2, 30] {
        let xt = pseudo_random(&[k, m], 10)?;
        let x = xt.t()?;
        let before = vulkan::fallback_counts();
        let got = mm.forward(&xt.to_device(&device)?.t()?)?;
        no_fallbacks(&before, "a transposed input");
        close(
            &reference(&cpu, &x.contiguous()?)?,
            &got,
            4e-3,
            "a transposed input",
        )?;
    }
    Ok(())
}

/// Ids past the last row or expert give rows of zeros (where the CPU refuses them), the other rows the CPU's.
#[test]
fn out_of_range_ids_give_zero_rows() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (cpu, gpu) = weights(GgmlDType::Q4K, &[10, 256], 11, &device)?;
    let ids = Tensor::new(&[2u32, 10, 4, 4000], &device)?;
    let e = gpu.embedding(&ids)?.to_device(&Device::Cpu)?;
    let want = cpu.embedding(&Tensor::new(&[2u32, 4], &Device::Cpu)?)?;
    close(&want.get(0)?, &e.get(0)?, 1e-6, "row 2")?;
    close(&want.get(1)?, &e.get(2)?, 1e-6, "row 4")?;
    for i in [1, 3] {
        assert!(
            e.get(i)?.to_vec1::<f32>()?.iter().all(|v| *v == 0.0),
            "row {i}"
        );
    }
    let (experts, n, k) = (4, 16, 256);
    let (cpu, gpu) = weights(GgmlDType::Q8_0, &[experts, n, k], 12, &device)?;
    let x = pseudo_random(&[2, 1, k], 13)?;
    let ids = Tensor::new(&[[1u32, 4], [9, 3]], &Device::Cpu)?;
    let got = gpu
        .indexed_moe_forward(&x.to_device(&device)?, &ids.to_device(&device)?)?
        .to_device(&Device::Cpu)?;
    let valid = Tensor::new(&[[1u32, 1], [3, 3]], &Device::Cpu)?;
    let want = reference_moe(&cpu, &x, &valid)?;
    close(
        &want.get(0)?.get(0)?,
        &got.get(0)?.get(0)?,
        4e-3,
        "expert 1",
    )?;
    close(
        &want.get(1)?.get(1)?,
        &got.get(1)?.get(1)?,
        4e-3,
        "expert 3",
    )?;
    for (t, j) in [(0, 1), (1, 0)] {
        let row = got.get(t)?.get(j)?.to_vec1::<f32>()?;
        assert!(row.iter().all(|v| *v == 0.0), "token {t} choice {j}");
    }
    Ok(())
}

/// More rows than one dispatch takes (65535): a dequantization and an embedding lookup are split.
#[test]
fn many_rows_are_split_across_dispatches() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let (rows, cols) = (70_000, 32);
    let (cpu, gpu) = weights(GgmlDType::Q8_0, &[rows, cols], 14, &device)?;
    let before = vulkan::fallback_counts();
    let d = gpu.dequantize(&device)?;
    close(
        &cpu.dequantize(&Device::Cpu)?,
        &d,
        1e-6,
        "70000 rows dequantized",
    )?;
    let ids: Vec<u32> = (0..rows as u32).rev().collect();
    let ids_c = Tensor::from_vec(ids, rows, &Device::Cpu)?;
    let e = gpu.embedding(&ids_c.to_device(&device)?)?;
    no_fallbacks(&before, "70000 rows");
    close(&cpu.embedding(&ids_c)?, &e, 1e-6, "70000 rows looked up")?;
    Ok(())
}
