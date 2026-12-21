//! Compare a few Q4_K rows with the same rows decoded separately. The ignored
//! test times warm repeated products on synthetic Glimmer projections. Set
//! CANDLE_VULKAN_PROFILE=1 before starting it to see the selected kernels.
#![cfg(feature = "vulkan")]

use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType, QMatMul};
use candle_core::{test_utils::vulkan_test_device, vulkan, Device, Module, Result, Tensor};
use std::time::Instant;

// All scale/min bytes and packed nibbles are valid. Keep the two half scales
// finite, and use a repeatable set of blocks so even FFN setup is inexpensive.
fn inputs(device: &Device, n: usize, k: usize) -> Result<(QMatMul, Tensor)> {
    let mut state = 0x165c_fac3u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let ty = GgmlDType::Q4K;
    let mut tile = vec![0; 4093 * ty.type_size()];
    for block in tile.chunks_exact_mut(ty.type_size()) {
        for word in block.as_chunks_mut::<4>().0 {
            word.copy_from_slice(&next().to_le_bytes());
        }
        block[1] = 0x18;
        block[3] = 0x24;
    }
    let mut bytes = vec![0; n * k / ty.block_size() * ty.type_size()];
    for dst in bytes.chunks_mut(tile.len()) {
        dst.copy_from_slice(&tile[..dst.len()]);
    }
    let w = qtensor_from_ggml(ty, &bytes, vec![n, k], device)?;
    let x = (0..9 * k)
        .map(|_| (next() >> 8) as f32 / 8_388_608. - 1.)
        .collect();
    // Exercise b_off in both the one-row and the multi-row kernel.
    let x = Tensor::from_vec(x, (9, k), device)?.narrow(0, 1, 8)?;
    Ok((QMatMul::from_qtensor(w)?, x))
}

#[test]
fn verify_rows_in_decode_order() -> Result<()> {
    let device = vulkan_test_device()?;
    let before = vulkan::fallback_counts();
    // Both workgroup sizes, partial output pairs, non-multiple K tile counts.
    for (n, k) in [(257, 6656), (65, 19968), (8193, 768)] {
        let (mm, x) = inputs(&device, n, k)?;
        let mut expected = Vec::with_capacity(8 * n);
        for i in 0..8 {
            let y = mm.forward(&x.narrow(0, i, 1)?)?;
            expected.extend(y.flatten_all()?.to_vec1::<f32>()?);
        }
        for m in 2..=8 {
            let y = mm.forward(&x.narrow(0, 0, m)?)?;
            assert_eq!(y.dims(), &[m, n]);
            for (i, v) in y.flatten_all()?.to_vec1::<f32>()?.into_iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    expected[i].to_bits(),
                    "{m}x{k} by {n}, element {i}, batched {v} vs decode {}",
                    expected[i]
                );
            }
        }
    }
    assert_eq!(before, vulkan::fallback_counts());
    Ok(())
}

#[test]
#[ignore = "timing of repeated Vulkan products"]
fn glimmer_projections() -> Result<()> {
    const REPS: usize = 32;
    let device = vulkan_test_device()?;
    let before = vulkan::fallback_counts();
    for (n, k) in [
        (256, 6656),
        (4096, 6656),
        (6656, 4096),
        (19968, 6656),
        (6656, 19968),
    ] {
        let (mm, x) = inputs(&device, n, k)?;
        for m in [1, 2, 4, 6, 8] {
            let x = x.narrow(0, 0, m)?;
            for _ in 0..3 {
                let _ = mm.forward(&x)?;
            }
            device.synchronize()?;
            vulkan::take_profile();
            let mut samples = [0.; 5];
            for elapsed in &mut samples {
                let start = Instant::now();
                for _ in 0..REPS {
                    let _ = mm.forward(&x)?;
                }
                device.synchronize()?;
                *elapsed = start.elapsed().as_secs_f64() * 1e6 / REPS as f64;
            }
            samples.sort_by(f64::total_cmp);
            let profile = vulkan::take_profile();
            println!("{m}x{k} by {n}: {:.2} us/dispatch, {profile:?}", samples[2]);
        }
    }
    assert_eq!(before, vulkan::fallback_counts());
    Ok(())
}
