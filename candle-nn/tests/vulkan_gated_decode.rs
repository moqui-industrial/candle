//! Long causal rows, verification batches and grouped prompts. Compare to the CPU
//! implementation on inputs that fit all three cache formats exactly.
#![cfg(feature = "vulkan")]

use candle::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};
use candle_nn::fused::attention_gated_selected;

#[test]
fn gated_decode_and_prefill() -> Result<()> {
    let gpu = vulkan_test_device()?;
    let cpu = &Device::Cpu;
    let d = 128;
    let scale = 1.0 / (d as f32).sqrt();
    let mut seed = 17u32;
    let mut values = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 28) as f32 * 0.125 - 1.
            })
            .collect::<Vec<_>>()
    };
    for (t, h, hk, past, dtype) in [
        (33, 32, 2, 17, DType::F16),
        (32, 16, 1, 0, DType::F8E4M3),
        (1, 32, 2, 4099, DType::F8E4M3),
        (3, 4, 2, 3111, DType::F16),
        (16, 2, 1, 2051, DType::F32),
    ] {
        let cap = past + t + 1;
        let mut q = values(t * h * d);
        let mut cache = values(2 * hk * cap * d);
        // Give the first key and the causal edge enough weight to expose incorrect
        // split rescaling, dropped remainders, or attending to future positions.
        for head in q.chunks_exact_mut(d) {
            head[0] = 8.;
        }
        for keys in cache[..hk * cap * d].chunks_exact_mut(cap * d) {
            keys[0] = 11.;
            for j in past..cap {
                keys[j * d] = 12.;
            }
        }
        let q = Tensor::from_vec(q, (t, h, d), cpu)?;
        let cache = Tensor::from_vec(cache, (2, hk, cap, d), cpu)?;
        let gates = Tensor::from_vec(values((t + 1) * h * 2 * d), (t + 1, h * 2 * d), cpu)?;
        let run = |dev: &Device, dt, selected: bool| -> Result<Vec<f32>> {
            let sel = if selected {
                // Leave whole splits empty, with valid keys in the first and last.
                let width = if past >= 1024 { 1027 } else { 19 };
                let idx = (0..t)
                    .flat_map(|i| {
                        let mut row = vec![u32::MAX; width];
                        if t == 33 && i % 2 == 0 {
                            // A complete 16-key tile at a nonzero sliding-window offset.
                            for (j, key) in row[..16].iter_mut().enumerate() {
                                *key = (past + i - 16 + j) as u32;
                            }
                        } else {
                            row[0] = 0;
                        }
                        row[width - 2] = (past + i) as u32;
                        row
                    })
                    .collect();
                Some(Tensor::from_vec(idx, (t, width), dev)?)
            } else {
                None
            };
            attention_gated_selected(
                &q.to_device(dev)?,
                &cache.to_device(dev)?.to_dtype(dt)?,
                &gates.to_device(dev)?.narrow(0, 1, t)?,
                past,
                scale,
                sel.as_ref(),
                1,
            )?
            .to_device(cpu)?
            .flatten_all()?
            .to_vec1()
        };
        for selected in [false, true] {
            let expected = run(cpu, DType::F32, selected)?;
            let got = run(&gpu, dtype, selected)?;
            assert_eq!(got.len(), expected.len());
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 3e-4,
                    "t={t}, {dtype:?}, selected={selected}, output[{i}] = {a}, expected {b}"
                );
            }
        }
    }
    assert_eq!(vulkan::fallback_count("attention-gated"), 0);
    Ok(())
}
