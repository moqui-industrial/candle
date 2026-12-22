//! Long causal rows, verification batches and grouped prompts. Compare to the CPU
//! implementation on inputs that fit all three cache formats exactly.
#![cfg(feature = "vulkan")]

use candle::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};
use candle_nn::fused::attention_gated_selected;

#[test]
fn queued_fp8_prompts_and_decode_share_scratch() -> Result<()> {
    let gpu = vulkan_test_device()?;
    for (h, hk, d, prompt) in [(32, 2, 128, 32), (16, 2, 256, 64)] {
        queued_prompts(&gpu, h, hk, d, prompt)?;
    }
    Ok(())
}

fn queued_prompts(gpu: &Device, h: usize, hk: usize, d: usize, prompt: usize) -> Result<()> {
    let cap = 1051;
    let q = Tensor::zeros((prompt + 1, h, d), DType::F32, gpu)?;
    let gates = Tensor::zeros((prompt + 1, h * 2 * d), DType::F32, gpu)?;
    let len = 2 * hk * cap * d;
    let mut queued = Vec::new();
    for sign in [1f32, -1.] {
        // Nonzero offset, unused capacity and opposite values on adjacent KV heads.
        // Uniform scores and a zero gate give exactly half of each E4M3 value.
        let mut data = vec![0f32; len + 3];
        for (head, values) in data[3 + hk * cap * d..]
            .chunks_exact_mut(cap * d)
            .enumerate()
        {
            let s = if head == 0 { sign } else { -sign };
            for row in values.chunks_exact_mut(d) {
                row[..3].copy_from_slice(&[s * 448., s / 512., s * 0.25]);
            }
        }
        let cache = Tensor::from_vec(data, len + 3, gpu)?
            .to_dtype(DType::F8E4M3)?
            .narrow(0, 3, len)?
            .reshape((2, hk, cap, d))?;
        for (rows, past) in [(prompt, 17), (1, 1024), (prompt + 1, 71)] {
            let out = attention_gated_selected(
                &q.narrow(0, 0, rows)?,
                &cache,
                &gates.narrow(0, 0, rows)?,
                past,
                1. / (d as f32).sqrt(),
                None,
                1,
            )?;
            queued.push((out, sign));
        }
    }
    // No intermediate readbacks. A subsequent scratch write must follow the prior reader.
    for (out, sign) in queued {
        let values = out.flatten_all()?.to_vec1::<f32>()?;
        for (i, head) in values.chunks_exact(d).enumerate() {
            let s = if i % h < h / hk { sign } else { -sign };
            assert!((head[0] - s * 224.).abs() < 1e-3);
            assert!((head[1] - s / 1024.).abs() < 1e-7);
            assert!((head[2] - s * 0.125).abs() < 1e-6);
        }
    }
    assert_eq!(vulkan::fallback_count("attention-gated"), 0);
    Ok(())
}

#[test]
fn gated_decode_and_prefill() -> Result<()> {
    let gpu = vulkan_test_device()?;
    let cpu = &Device::Cpu;
    let mut seed = 17u32;
    let mut values = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 28) as f32 * 0.125 - 1.
            })
            .collect::<Vec<_>>()
    };
    for (t, h, hk, d, past, dtype) in [
        (33, 32, 2, 128, 17, DType::F16),
        (32, 16, 1, 128, 0, DType::F8E4M3),
        (64, 16, 2, 256, 17, DType::F8E4M3),
        (1, 32, 2, 128, 4099, DType::F8E4M3),
        (3, 4, 2, 128, 3111, DType::F16),
        (16, 2, 1, 128, 2051, DType::F32),
    ] {
        let scale = 1.0 / (d as f32).sqrt();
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

#[test]
fn overlapping_windows_match_dense_selections() -> Result<()> {
    let dev = vulkan_test_device()?;
    let (heads, d) = (16, 128);
    for (rows, width) in [(33, 45), (3, 1027), (16, 203)] {
        let cap = width + rows + 4;
        let shape = (rows, heads, d);
        let q = Tensor::ones(shape, DType::F32, &dev)?;
        let gates = Tensor::zeros((rows, 2 * heads * d), DType::F32, &dev)?;
        let mut values = vec![0.; 2 * cap * d];
        for (i, v) in values[cap * d..].chunks_exact_mut(d).enumerate() {
            v.fill(i as f32);
        }
        let kv = Tensor::from_vec(values, (2, 1, cap, d), &dev)?.to_dtype(DType::F16)?;
        let idx = Tensor::arange(0u32, cap as u32, &dev)?
            .narrow(0, 3, width + rows - 1)?
            .unfold(0, width, 1)?;
        assert_eq!(idx.stride(), &[1, 1]);
        let run = |selection: &Tensor| -> Result<Vec<f32>> {
            attention_gated_selected(&q, &kv, &gates, width + 2, 0.125, Some(selection), 1)?
                .flatten_all()?
                .to_vec1()
        };
        let compact = run(&idx)?;
        let dense = run(&idx.contiguous()?)?;
        assert_eq!(compact, dense);
        for (t, row) in compact.chunks_exact(heads * d).enumerate() {
            let expected = ((3 + t) as f32 + (width - 1) as f32 / 2.) / 2.;
            assert!(
                (row[0] - expected).abs() < 1e-3,
                "{t}: {} vs {expected}",
                row[0]
            );
        }
    }
    Ok(())
}

/// A Qwen4 prefix at the staging threshold and the same queries in two
/// direct reads, including an offset into the second half of both inputs.
#[test]
fn qwen4_fp8_prompt_matches_direct_reads() -> Result<()> {
    let gpu = vulkan_test_device()?;
    let (t, h, hk, d, cap, past) = (64, 16, 2, 256, 103, 17);
    let values = |n: usize| (0..n).map(|i| (i as f32 * 0.117).sin()).collect::<Vec<_>>();
    let q = Tensor::from_vec(values(t * h * d), (t, h, d), &gpu)?;
    let gates = Tensor::from_vec(values(t * h * 2 * d), (t, h * 2 * d), &gpu)?;
    let cache = Tensor::from_vec(values(2 * hk * cap * d), (2, hk, cap, d), &gpu)?
        .to_dtype(DType::F8E4M3)?;
    let run = |start, rows| {
        attention_gated_selected(
            &q.narrow(0, start, rows)?,
            &cache,
            &gates.narrow(0, start, rows)?,
            past + start,
            1. / (d as f32).sqrt(),
            None,
            1,
        )?
        .flatten_all()?
        .to_vec1::<f32>()
    };
    let whole = run(0, t)?;
    let direct = [run(0, t / 2)?, run(t / 2, t / 2)?].concat();
    for (i, (a, b)) in whole.iter().zip(&direct).enumerate() {
        assert!((a - b).abs() <= 1e-6, "staged {a}, direct {b} at {i}");
    }
    Ok(())
}

/// The direct FP8 reader must keep scalar attention's reductions. An unaligned
/// cache view forces the byte reader, even when a packed reader is available.
#[test]
fn packed_fp8_matches_byte_reads() -> Result<()> {
    let gpu = vulkan_test_device()?;
    let (t, h, hk, d, past) = (67, 16, 2, 256, 37);
    let cap = t + past + 5;
    let mut seed = 37u32;
    let mut random = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<_>>()
    };
    let q = Tensor::from_vec(random(t * h * d), (t, h, d), &gpu)?;
    let gates = Tensor::from_vec(random(t * h * 2 * d), (t, h * 2 * d), &gpu)?;
    let len = 2 * hk * cap * d;
    let mut data = random(len);
    for row in data.chunks_exact_mut(d) {
        row[..4].copy_from_slice(&[448., -448., 1. / 512., -3. / 512.]);
    }
    let mut padded = vec![0.; 1];
    padded.extend_from_slice(&data);
    let shape = (2, hk, cap, d);
    let aligned = Tensor::from_vec(data, shape, &gpu)?.to_dtype(DType::F8E4M3)?;
    let offset = Tensor::from_vec(padded, len + 1, &gpu)?
        .to_dtype(DType::F8E4M3)?
        .narrow(0, 1, len)?
        .reshape(shape)?;
    let end = (t + past) as u32;
    let selected = Tensor::arange(0u32, end, &gpu)?.unfold(0, past + 1, 1)?;
    // Out-of-cache indices must be skipped like the padding sentinel.
    let padded = |hole: u32| {
        let rows: Vec<u32> = (0..t as u32).flat_map(|i| [i, hole]).collect();
        Tensor::from_vec(rows, (t, 2), &gpu)
    };
    let sentinel = padded(u32::MAX)?;
    let outside = padded(cap as u32)?;
    let run = |cache, selection| -> Result<Vec<f32>> {
        attention_gated_selected(&q, cache, &gates, past, 1. / 16., selection, 1)?
            .flatten_all()?
            .to_vec1()
    };
    for selection in [None, Some(&selected), Some(&sentinel)] {
        let expected = run(&offset, selection)?;
        let actual = run(&aligned, selection)?;
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "output[{i}]");
        }
    }
    for cache in [&offset, &aligned] {
        assert!(run(cache, Some(&sentinel))? == run(cache, Some(&outside))?);
    }
    Ok(())
}
