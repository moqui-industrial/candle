//! The Vulkan backend's convolutions, pooling and upsampling against the CPU's: conv1d, conv2d and conv_transpose1d in
//! f32, f16 and bf16, with padding, strides, dilations, groups, batches, strided operands and inputs long enough to go
//! in blocks; avg_pool2d, max_pool2d and the nearest and bilinear upsamplings. Each runs with no op falling back to
//! the CPU. They run on the device `CANDLE_VULKAN_DEVICE` names, else the first.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};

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

/// One test at a time: each checks that the sum of the fallback counts does not move, and one makes a fallback.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sum of the fallback counts, for a check that an op ran on the device.
fn fallbacks() -> u64 {
    vulkan::fallback_counts().iter().map(|(_, n)| n).sum()
}

/// `got` (from the device) against `want` (the CPU's in f32 of the same rounded values, rounded once to the dtype),
/// within one rounding of the dtype either side, or f32's differences in the order of the sums.
fn agrees(want: &Tensor, got: &Tensor, what: &str) -> Result<()> {
    assert_eq!(want.dims(), got.dims(), "{what}");
    let dtype = got.dtype();
    let want = want
        .to_dtype(dtype)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let got = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let tol = match dtype {
        DType::F32 => 1e-5,
        DType::F16 => 2e-3,
        _ => 1.6e-2,
    };
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(
            (w - g).abs() <= tol * w.abs().max(1.0),
            "{what} {dtype:?}: element {i}: want {w}, vulkan {g}"
        );
    }
    Ok(())
}

/// The operands in `dtype` on the CPU (rounded) and on the device.
fn operands(t: &Tensor, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
    let rounded = t.to_dtype(dtype)?;
    Ok((rounded.to_dtype(DType::F32)?, rounded.to_device(device)?))
}

const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// conv1d of every form: (batch, c_in, length, c_out, k, padding, stride, dilation, groups).
#[test]
fn conv1d_agrees_with_the_cpu() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    let cases = [
        (1, 1, 10, 1, 3, 0, 1, 1, 1),
        (2, 3, 17, 5, 3, 1, 1, 1, 1),
        (1, 4, 33, 6, 5, 2, 2, 1, 1),
        (2, 4, 40, 4, 3, 3, 1, 3, 1),
        (1, 6, 25, 6, 7, 3, 1, 1, 6), // depthwise
        (1, 4, 19, 8, 3, 0, 3, 2, 2),
        (1, 3, 5, 2, 5, 0, 1, 1, 1), // the kernel spans the input
        (1, 2, 1, 3, 1, 0, 1, 1, 1),
    ];
    for (i, &(b, c_in, l, c_out, k, pad, stride, dil, groups)) in cases.iter().enumerate() {
        let x = pseudo_random(&[b, c_in, l], 2 * i as u64 + 1)?;
        let w = pseudo_random(&[c_out, c_in / groups, k], 2 * i as u64 + 2)?;
        for dtype in DTYPES {
            let (xc, xg) = operands(&x, dtype, &device)?;
            let (wc, wg) = operands(&w, dtype, &device)?;
            let before = fallbacks();
            let got = xg.conv1d(&wg, pad, stride, dil, groups)?;
            assert_eq!(fallbacks(), before, "case {i} {dtype:?} fell back");
            let want = xc.conv1d(&wc, pad, stride, dil, groups)?;
            agrees(&want, &got, &format!("conv1d case {i}"))?;
        }
    }
    // a transposed input and a kernel that is not contiguous
    let x = pseudo_random(&[2, 21, 5], 40)?;
    let w = pseudo_random(&[3, 6, 5], 41)?;
    let (xc, xg) = operands(&x, DType::F32, &device)?;
    let (wc, wg) = operands(&w, DType::F32, &device)?;
    let before = fallbacks();
    let got = xg
        .transpose(1, 2)?
        .conv1d(&wg.transpose(1, 2)?, 1, 1, 1, 1)?;
    assert_eq!(fallbacks(), before, "strided operands fell back");
    let want =
        xc.transpose(1, 2)?
            .contiguous()?
            .conv1d(&wc.transpose(1, 2)?.contiguous()?, 1, 1, 1, 1)?;
    agrees(&want, &got, "conv1d of strided operands")?;
    Ok(())
}

/// A conv1d whose columns pass the block size (64 MiB) goes in blocks, each written into its place.
#[test]
fn a_long_conv1d_goes_in_blocks() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    // 60000 positions of 32 channels by 9 taps: 69 MB of f32 columns, two blocks
    let x = pseudo_random(&[1, 32, 60000], 50)?;
    let w = pseudo_random(&[4, 32, 9], 51)?;
    let (xc, xg) = operands(&x, DType::F32, &device)?;
    let (wc, wg) = operands(&w, DType::F32, &device)?;
    let before = fallbacks();
    let got = xg.conv1d(&wg, 4, 1, 1, 1)?;
    assert_eq!(fallbacks(), before);
    agrees(&xc.conv1d(&wc, 4, 1, 1, 1)?, &got, "a long conv1d")?;
    Ok(())
}

/// Blocked convolutions of a batch of two at bf16: each block's columns and products hold both batches.
#[test]
fn blocked_convolutions_of_a_batch_at_bf16() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    // 2 by 60000 positions of 32 channels by 9 taps at bf16: 69 MB of columns, two blocks
    let x = pseudo_random(&[2, 32, 60000], 400)?;
    let w = pseudo_random(&[4, 32, 9], 401)?;
    let (xc, xg) = operands(&x, DType::BF16, &device)?;
    let (wc, wg) = operands(&w, DType::BF16, &device)?;
    let before = fallbacks();
    let got = xg.conv1d(&wg, 4, 1, 1, 1)?;
    assert_eq!(fallbacks(), before);
    agrees(
        &xc.conv1d(&wc, 4, 1, 1, 1)?,
        &got,
        "a long conv1d of two at bf16",
    )?;
    // 2 by 40000 positions by 64 channels by 8 taps at bf16: 82 MB of products, two blocks
    let x = pseudo_random(&[2, 8, 40000], 402)?;
    let w = pseudo_random(&[8, 64, 8], 403)?;
    let (xc, xg) = operands(&x, DType::BF16, &device)?;
    let (wc, wg) = operands(&w, DType::BF16, &device)?;
    let before = fallbacks();
    let got = xg.conv_transpose1d(&wg, 0, 0, 4, 1, 1)?;
    assert_eq!(fallbacks(), before);
    // the products rounded to bf16 before the overlap adds them, as the CPU rounds its own
    let want = xc
        .to_dtype(DType::BF16)?
        .conv_transpose1d(&wc.to_dtype(DType::BF16)?, 0, 0, 4, 1, 1)?
        .to_dtype(DType::F32)?;
    agrees(&want, &got, "a long conv_transpose1d of two at bf16")?;
    Ok(())
}

/// conv2d of every form: (batch, c_in, h, w, c_out, k_h, k_w, padding, stride, dilation, groups).
#[test]
fn conv2d_agrees_with_the_cpu() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    let cases = [
        (1, 1, 5, 5, 1, 3, 3, 0, 1, 1, 1),
        (2, 3, 16, 13, 4, 3, 3, 1, 2, 1, 1), // the speech encoder's stem: stride 2, padding 1
        (1, 2, 9, 11, 3, 2, 3, 1, 1, 2, 1),
        (1, 4, 8, 8, 4, 3, 3, 1, 1, 1, 2),
        (1, 3, 7, 6, 5, 1, 1, 0, 2, 1, 1),
    ];
    for (i, &(b, c_in, h, wd, c_out, kh, kw, pad, stride, dil, groups)) in cases.iter().enumerate()
    {
        let x = pseudo_random(&[b, c_in, h, wd], 3 * i as u64 + 1)?;
        let w = pseudo_random(&[c_out, c_in / groups, kh, kw], 3 * i as u64 + 2)?;
        for dtype in DTYPES {
            let (xc, xg) = operands(&x, dtype, &device)?;
            let (wc, wg) = operands(&w, dtype, &device)?;
            let before = fallbacks();
            let got = xg.conv2d(&wg, pad, stride, dil, groups)?;
            assert_eq!(fallbacks(), before, "case {i} {dtype:?} fell back");
            let want = xc.conv2d(&wc, pad, stride, dil, groups)?;
            agrees(&want, &got, &format!("conv2d case {i}"))?;
        }
    }
    // a permuted input (the speech encoder's chunks are a permuted view)
    let x = pseudo_random(&[8, 2, 10], 60)?;
    let w = pseudo_random(&[3, 1, 3, 3], 61)?;
    let (xc, xg) = operands(&x, DType::F32, &device)?;
    let (wc, wg) = operands(&w, DType::F32, &device)?;
    let before = fallbacks();
    let got = xg
        .permute((1, 0, 2))?
        .unsqueeze(1)?
        .conv2d(&wg, 1, 2, 1, 1)?;
    assert_eq!(fallbacks(), before);
    let want = xc
        .permute((1, 0, 2))?
        .contiguous()?
        .unsqueeze(1)?
        .conv2d(&wc, 1, 2, 1, 1)?;
    agrees(&want, &got, "conv2d of a permuted input")?;
    // columns past the block size: 512 by 512 positions of 8 channels by 3 by 3 taps, 75 MB of f32
    let x = pseudo_random(&[1, 8, 512, 512], 70)?;
    let w = pseudo_random(&[2, 8, 3, 3], 71)?;
    let (xc, xg) = operands(&x, DType::F32, &device)?;
    let (wc, wg) = operands(&w, DType::F32, &device)?;
    let before = fallbacks();
    let got = xg.conv2d(&wg, 1, 1, 1, 1)?;
    assert_eq!(fallbacks(), before);
    agrees(&xc.conv2d(&wc, 1, 1, 1, 1)?, &got, "a large conv2d")?;
    Ok(())
}

/// conv_transpose1d of every form: (batch, c_in, length, c_out, k, padding, output padding, stride, dilation,
/// groups). Without padding and dilation it is the product and overlap (col2im); with them the direct kernel.
#[test]
fn conv_transpose1d_agrees_with_the_cpu() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    let cases = [
        (1, 1, 6, 1, 3, 0, 0, 1, 1, 1),
        (2, 4, 9, 3, 4, 0, 0, 2, 1, 1), // the codec's upsampling: k = 2 * stride
        (1, 6, 7, 5, 10, 0, 0, 5, 1, 1),
        (1, 3, 5, 2, 3, 0, 0, 4, 1, 1), // stride past k: gaps of zeros
        (1, 4, 8, 3, 7, 0, 0, 3, 1, 1), // k not a multiple of the stride
        (1, 3, 8, 4, 3, 1, 0, 2, 1, 1),
        (2, 2, 6, 3, 3, 1, 1, 2, 1, 1),
        (1, 3, 5, 2, 3, 0, 0, 1, 2, 1),
        (1, 4, 6, 3, 4, 0, 0, 2, 1, 2),
    ];
    for (i, &(b, c_in, l, c_out, k, pad, out_pad, stride, dil, groups)) in cases.iter().enumerate()
    {
        let x = pseudo_random(&[b, c_in, l], 5 * i as u64 + 1)?;
        let w = pseudo_random(&[c_in, c_out, k], 5 * i as u64 + 2)?;
        for dtype in DTYPES {
            let (xc, xg) = operands(&x, dtype, &device)?;
            let (wc, wg) = operands(&w, dtype, &device)?;
            let before = fallbacks();
            let got = xg.conv_transpose1d(&wg, pad, out_pad, stride, dil, groups)?;
            assert_eq!(fallbacks(), before, "case {i} {dtype:?} fell back");
            let want = xc.conv_transpose1d(&wc, pad, out_pad, stride, dil, groups)?;
            agrees(&want, &got, &format!("conv_transpose1d case {i}"))?;
        }
    }
    // a strided input, and a kernel that is not contiguous (the direct kernel)
    let x = pseudo_random(&[1, 9, 4], 90)?;
    let w = pseudo_random(&[4, 6, 3], 91)?;
    let (xc, xg) = operands(&x, DType::F32, &device)?;
    let (wc, wg) = operands(&w, DType::F32, &device)?;
    let before = fallbacks();
    let got = xg.transpose(1, 2)?.conv_transpose1d(
        &wg.transpose(1, 2)?.contiguous()?.transpose(1, 2)?,
        0,
        0,
        3,
        1,
        1,
    )?;
    assert_eq!(fallbacks(), before);
    let want = xc
        .transpose(1, 2)?
        .contiguous()?
        .conv_transpose1d(&wc, 0, 0, 3, 1, 1)?;
    agrees(&want, &got, "conv_transpose1d of strided operands")?;
    // a stride of 0 is left to the CPU
    let before = vulkan::fallback_count("conv_transpose1d");
    let got = xg.transpose(1, 2)?.conv_transpose1d(&wg, 0, 0, 0, 1, 1)?;
    assert_eq!(vulkan::fallback_count("conv_transpose1d"), before + 1);
    let want = xc
        .transpose(1, 2)?
        .contiguous()?
        .conv_transpose1d(&wc, 0, 0, 0, 1, 1)?;
    agrees(&want, &got, "conv_transpose1d with a stride of 0")?;
    Ok(())
}

/// A transposed convolution whose products pass the block size goes in blocks of input positions, each with the
/// positions before it whose taps reach its outputs.
#[test]
fn a_long_conv_transpose1d_goes_in_blocks() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    // 40000 positions by 64 channels by 8 taps: 82 MB of f32 products, two blocks; and k not a multiple of the stride
    for (k, stride) in [(8, 4), (7, 3)] {
        let x = pseudo_random(&[1, 8, 40000], 100 + k as u64)?;
        let w = pseudo_random(&[8, 64, k], 110 + k as u64)?;
        let (xc, xg) = operands(&x, DType::F32, &device)?;
        let (wc, wg) = operands(&w, DType::F32, &device)?;
        let before = fallbacks();
        let got = xg.conv_transpose1d(&wg, 0, 0, stride, 1, 1)?;
        assert_eq!(fallbacks(), before);
        let want = xc.conv_transpose1d(&wc, 0, 0, stride, 1, 1)?;
        agrees(&want, &got, &format!("a long conv_transpose1d, k {k}"))?;
    }
    Ok(())
}

/// avg_pool2d and max_pool2d of windows and strides, on a strided input too; the max as the CPU's loop takes it, a NaN
/// first in its window kept and a later one skipped.
#[test]
fn pooling_agrees_with_the_cpu() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    let x = pseudo_random(&[2, 3, 9, 11], 200)?;
    for (k, stride) in [
        ((2, 2), (2, 2)),
        ((3, 3), (1, 1)),
        ((2, 3), (3, 2)),
        ((1, 1), (1, 1)),
    ] {
        for dtype in DTYPES {
            let (xc, xg) = operands(&x, dtype, &device)?;
            let before = fallbacks();
            let avg = xg.avg_pool2d_with_stride(k, stride)?;
            let max = xg.max_pool2d_with_stride(k, stride)?;
            let max_t = xg.transpose(2, 3)?.max_pool2d_with_stride(k, stride)?;
            assert_eq!(fallbacks(), before, "{k:?} {stride:?} {dtype:?} fell back");
            agrees(&xc.avg_pool2d_with_stride(k, stride)?, &avg, "avg_pool2d")?;
            // the max moves values: exact
            let want = xc.max_pool2d_with_stride(k, stride)?.to_dtype(dtype)?;
            assert_eq!(
                want.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
                max.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
                "max_pool2d {k:?} {stride:?} {dtype:?}"
            );
            let want = xc
                .transpose(2, 3)?
                .contiguous()?
                .max_pool2d_with_stride(k, stride)?
                .to_dtype(dtype)?;
            assert_eq!(
                want.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
                max_t
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
                "max_pool2d of a transposed input"
            );
        }
    }
    let nan = Tensor::new(
        &[[[[f32::NAN, 1., 2., 3.], [0., f32::NAN, 5., f32::NAN]]]],
        &Device::Cpu,
    )?;
    let got = nan
        .to_device(&device)?
        .max_pool2d(2)?
        .to_device(&Device::Cpu)?;
    let want = nan.max_pool2d(2)?;
    let bits = |t: &Tensor| -> Result<Vec<u32>> {
        Ok(t.flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() })
            .collect())
    };
    assert_eq!(bits(&got)?, bits(&want)?);
    Ok(())
}

/// The nearest upsamplings move values exactly where the CPU's do; the bilinear one blends them as the CPU does (in
/// f32 here, f64 there), with and without align_corners and scale factors, and gives its input back at its own size.
#[test]
fn upsampling_agrees_with_the_cpu() -> Result<()> {
    let _one = serial();
    let device = vulkan_test_device()?;
    let x = pseudo_random(&[2, 3, 5, 7], 300)?;
    let exact = |want: &Tensor, got: &Tensor, what: &str| -> Result<()> {
        assert_eq!(want.dims(), got.dims(), "{what}");
        assert_eq!(
            want.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            got.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            "{what}"
        );
        Ok(())
    };
    for dtype in DTYPES {
        let (xc, xg) = operands(&x, dtype, &device)?;
        let xc = xc.to_dtype(dtype)?;
        let before = fallbacks();
        for (h, w) in [(10, 14), (7, 3), (5, 7), (13, 1)] {
            exact(
                &xc.upsample_nearest2d(h, w)?,
                &xg.upsample_nearest2d(h, w)?,
                &format!("upsample_nearest2d {h}x{w} {dtype:?}"),
            )?;
            exact(
                &xc.transpose(2, 3)?.upsample_nearest2d(h, w)?,
                &xg.transpose(2, 3)?.upsample_nearest2d(h, w)?,
                "upsample_nearest2d of a transposed input",
            )?;
        }
        let x1c = xc.flatten(2, 3)?;
        let x1g = xg.flatten(2, 3)?;
        for l in [70, 35, 12, 1] {
            exact(
                &x1c.upsample_nearest1d(l)?,
                &x1g.upsample_nearest1d(l)?,
                &format!("upsample_nearest1d {l} {dtype:?}"),
            )?;
        }
        let xf = xc.to_dtype(DType::F32)?;
        for align in [false, true] {
            for (h, w) in [(10, 14), (3, 4), (5, 7), (1, 9)] {
                agrees(
                    &xf.upsample_bilinear2d(h, w, align)?,
                    &xg.upsample_bilinear2d(h, w, align)?,
                    &format!("upsample_bilinear2d {h}x{w} align {align}"),
                )?;
            }
            agrees(
                &xf.upsample_bilinear2d_with_scale(2.5, 1.5, align)?,
                &xg.upsample_bilinear2d_with_scale(2.5, 1.5, align)?,
                "upsample_bilinear2d by scale factors",
            )?;
            agrees(
                &xf.transpose(2, 3)?.upsample_bilinear2d(9, 4, align)?,
                &xg.transpose(2, 3)?.upsample_bilinear2d(9, 4, align)?,
                "upsample_bilinear2d of a transposed input",
            )?;
        }
        assert_eq!(fallbacks(), before, "{dtype:?} fell back");
    }
    Ok(())
}
