//! candle-nn's custom ops on Vulkan, in f32, f16 and bf16, against the CPU's, on the device
//! `CANDLE_VULKAN_DEVICE` names: each runs its kernel (no fallback is counted) and agrees within
//! a rounding of its dtype.
#![cfg(feature = "vulkan")]

use candle::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};

/// Values in [-scale, scale) from a seed, the same on every run.
fn pseudo_random(shape: &[usize], seed: u64, scale: f32) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (((x >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1.) * scale
        })
        .collect();
    Tensor::from_vec(v, shape, &Device::Cpu)
}

/// `got` against `want_f32` within `tol` of the larger of 1 and `want`'s magnitude, element by element.
fn agree_within(want_f32: &Tensor, got: &Tensor, tol: f64, what: &str) -> Result<()> {
    let want = want_f32
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let got = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert_eq!(want.len(), got.len(), "{what}");
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(
            (w - g).abs() <= tol * w.abs().max(1.0),
            "{what}: element {i}: want {w}, vulkan {g}"
        );
    }
    Ok(())
}

/// The device's result against the CPU's in f32 on the same (rounded) inputs, rounded once to the
/// dtype; the device computes in f32 and rounds once.
fn agree(want_f32: &Tensor, got: &Tensor, what: &str) -> Result<()> {
    let dtype = got.dtype();
    let want = want_f32
        .to_dtype(dtype)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let got = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert_eq!(want.len(), got.len(), "{what}");
    // f32: the CPU sums a row in order, the device in a tree, which over 150k values differ in the
    // fifth digit (the device's nearer the exact sum).
    let tol = match dtype {
        DType::F32 => 1e-4,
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

/// The tests of this binary, one at a time: the fallback counters are the process's, and one test
/// makes a fallback the others assert they do not.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The fallback counters of the ops these tests run.
fn counts() -> Vec<u64> {
    [
        "softmax-last-dim",
        "rms-norm",
        "layer-norm",
        "rotary-emb",
        "rotary-emb-int",
        "rotary-emb-thd",
        "sigmoid",
    ]
    .iter()
    .map(|op| vulkan::fallback_count(op))
    .collect()
}

#[test]
fn softmax_and_norms_agree() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    // Short rows (attention scores), a model's hidden size, and a vocabulary's long rows.
    for (rows, cols) in [(37, 9), (5, 1024), (3, 151_936), (300, 128)] {
        let x = pseudo_random(&[rows, cols], cols as u64, 4.)?;
        let alpha = pseudo_random(&[cols], 1, 1.)?;
        let beta = pseudo_random(&[cols], 2, 1.)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (x, alpha, beta) = (
                x.to_dtype(dtype)?,
                alpha.to_dtype(dtype)?,
                beta.to_dtype(dtype)?,
            );
            let (x32, a32, b32) = (
                x.to_dtype(DType::F32)?,
                alpha.to_dtype(DType::F32)?,
                beta.to_dtype(DType::F32)?,
            );
            let (xg, ag, bg) = (
                x.to_device(&device)?,
                alpha.to_device(&device)?,
                beta.to_device(&device)?,
            );
            let what = format!("({rows}, {cols})");
            agree(
                &candle_nn::ops::softmax_last_dim(&x32)?,
                &candle_nn::ops::softmax_last_dim(&xg)?,
                &format!("softmax {what}"),
            )?;
            agree(
                &candle_nn::ops::rms_norm(&x32, &a32, 1e-6)?,
                &candle_nn::ops::rms_norm(&xg, &ag, 1e-6)?,
                &format!("rms_norm {what}"),
            )?;
            agree(
                &candle_nn::ops::layer_norm(&x32, &a32, &b32, 1e-5)?,
                &candle_nn::ops::layer_norm(&xg, &ag, &bg, 1e-5)?,
                &format!("layer_norm {what}"),
            )?;
            // alpha and beta at an offset in their storage.
            let wide = Tensor::cat(&[&alpha, &beta, &alpha], 0)?;
            let (ao, bo) = (wide.narrow(0, 1, cols)?, wide.narrow(0, cols + 2, cols)?);
            let (ao32, bo32) = (ao.to_dtype(DType::F32)?, bo.to_dtype(DType::F32)?);
            let wide_g = wide.to_device(&device)?;
            let (aog, bog) = (
                wide_g.narrow(0, 1, cols)?,
                wide_g.narrow(0, cols + 2, cols)?,
            );
            agree(
                &candle_nn::ops::rms_norm(&x32, &ao32, 1e-6)?,
                &candle_nn::ops::rms_norm(&xg, &aog, 1e-6)?,
                &format!("rms_norm, alpha at an offset {what}"),
            )?;
            agree(
                &candle_nn::ops::layer_norm(&x32, &ao32, &bo32, 1e-5)?,
                &candle_nn::ops::layer_norm(&xg, &aog, &bog, 1e-5)?,
                &format!("layer_norm, alpha and beta at offsets {what}"),
            )?;
            // A row of a larger tensor, at an offset.
            agree(
                &candle_nn::ops::softmax_last_dim(&x32.narrow(0, 1, 2)?)?,
                &candle_nn::ops::softmax_last_dim(&xg.narrow(0, 1, 2)?)?,
                &format!("softmax of rows at an offset {what}"),
            )?;
        }
    }
    assert_eq!(counts(), before);
    Ok(())
}

#[test]
fn rotary_embeddings_agree() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    let (b, h, t, d) = (2, 3, 7, 16);
    let x = pseudo_random(&[b, h, t, d], 1, 2.)?;
    let cos = pseudo_random(&[t, d / 2], 2, 1.)?;
    let sin = pseudo_random(&[t, d / 2], 3, 1.)?;
    let cos3 = pseudo_random(&[b, t, d / 2], 4, 1.)?;
    let sin3 = pseudo_random(&[b, t, d / 2], 5, 1.)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let c = |t: &Tensor| t.to_dtype(dtype);
        let (x, cos, sin, cos3, sin3) = (c(&x)?, c(&cos)?, c(&sin)?, c(&cos3)?, c(&sin3)?);
        let f = |t: &Tensor| t.to_dtype(DType::F32);
        let g = |t: &Tensor| t.to_device(&device);
        let xt = x.transpose(1, 2)?.contiguous()?;
        for (cs, sn, what) in [(&cos, &sin, "2d"), (&cos3, &sin3, "3d")] {
            use candle_nn::rotary_emb::{rope, rope_i, rope_thd};
            agree(
                &rope(&f(&x)?, &f(cs)?, &f(sn)?)?,
                &rope(&g(&x)?, &g(cs)?, &g(sn)?)?,
                &format!("rope, {what} cos"),
            )?;
            agree(
                &rope_i(&f(&x)?, &f(cs)?, &f(sn)?)?,
                &rope_i(&g(&x)?, &g(cs)?, &g(sn)?)?,
                &format!("rope_i, {what} cos"),
            )?;
            agree(
                &rope_thd(&f(&xt)?, &f(cs)?, &f(sn)?)?,
                &rope_thd(&g(&xt)?, &g(cs)?, &g(sn)?)?,
                &format!("rope_thd, {what} cos"),
            )?;
        }
        // cos and sin at an offset (a table of more positions, from position 2), and x at an
        // offset (the second sequence of a batch).
        use candle_nn::rotary_emb::{rope, rope_i, rope_thd};
        let at_offset = |t: &Tensor| -> Result<Tensor> {
            let junk = Tensor::ones((2, t.dim(1)?), dtype, &Device::Cpu)?;
            Tensor::cat(&[&junk, t], 0)?.narrow(0, 2, t.dim(0)?)
        };
        let (cs, sn) = (at_offset(&cos)?, at_offset(&sin)?);
        let (cs_g, sn_g) = (g(&cs)?, g(&sn)?);
        assert!(cs_g.layout().start_offset() > 0 && cs_g.is_contiguous());
        let x1 = x.narrow(0, 1, 1)?;
        let x1g = g(&x)?.narrow(0, 1, 1)?;
        assert!(x1g.layout().start_offset() > 0);
        agree(
            &rope(&f(&x1)?, &f(&cs)?, &f(&sn)?)?,
            &rope(&x1g, &cs_g, &sn_g)?,
            "rope, x, cos and sin at offsets",
        )?;
        agree(
            &rope_i(&f(&x1)?, &f(&cs)?, &f(&sn)?)?,
            &rope_i(&x1g, &cs_g, &sn_g)?,
            "rope_i, x, cos and sin at offsets",
        )?;
        let xt1 = xt.narrow(0, 1, 1)?;
        agree(
            &rope_thd(&f(&xt1)?, &f(&cs)?, &f(&sn)?)?,
            &rope_thd(&g(&xt)?.narrow(0, 1, 1)?, &cs_g, &sn_g)?,
            "rope_thd, x, cos and sin at offsets",
        )?;
    }
    assert_eq!(counts(), before);
    Ok(())
}

#[test]
fn sigmoid_agrees() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    let x = pseudo_random(&[6, 40], 7, 30.)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let x = x.to_dtype(dtype)?;
        let xg = x.to_device(&device)?;
        let x32 = x.to_dtype(DType::F32)?;
        agree(
            &candle_nn::ops::sigmoid(&x32)?,
            &candle_nn::ops::sigmoid(&xg)?,
            "sigmoid",
        )?;
        // Strided: a transposed view.
        agree(
            &candle_nn::ops::sigmoid(&x32.t()?)?,
            &candle_nn::ops::sigmoid(&xg.t()?)?,
            "sigmoid of a transposed view",
        )?;
    }
    assert_eq!(counts(), before);
    Ok(())
}

/// A case the kernels do not cover runs on the CPU, counted: softmax over f64.
#[test]
fn uncovered_cases_fall_back() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let x = pseudo_random(&[3, 5], 9, 1.)?.to_dtype(DType::F64)?;
    let before = vulkan::fallback_count("softmax-last-dim");
    agree(
        &candle_nn::ops::softmax_last_dim(&x)?,
        &candle_nn::ops::softmax_last_dim(&x.to_device(&device)?)?,
        "softmax of f64",
    )?;
    assert!(vulkan::fallback_count("softmax-last-dim") > before);
    Ok(())
}

/// Attention as the CPU computes it: grouped key/value heads repeated, softmax(q k^T * scale) v.
fn attention_reference(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, hq, sq, _) = q.dims4()?;
    let (_, hkv, skv, d) = k.dims4()?;
    let dv = v.dim(3)?;
    let groups = hq / hkv;
    let expand = |t: &Tensor, w: usize| -> Result<Tensor> {
        t.unsqueeze(2)?
            .broadcast_as((b, hkv, groups, skv, w))?
            .contiguous()?
            .reshape((b, hq, skv, w))
    };
    let (k, v) = (expand(k, d)?, expand(v, dv)?);
    let scores = (q.contiguous()?.matmul(&k.t()?.contiguous()?)? * scale)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let out = probs.matmul(&v)?;
    assert_eq!(out.dims(), &[b, hq, sq, dv]);
    Ok(out)
}

/// sdpa of a few queries over a key/value cache's view (a decode step), grouped-query heads, keys that are no
/// multiple of a chunk, heads of 64 and 128, one and several queries and batches.
#[test]
fn sdpa_of_a_decode_step_agrees() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    // (batch, query heads, key/value heads, queries, key width, value width, keys): 16 query rows to a key/value head
    // at the widest heads (the chunk halved to fit 32 KiB of shared memory), values wider than keys.
    for (b, hq, hkv, sq, d, dv, skv) in [
        (1, 32, 8, 1, 128, 128, 1),
        (1, 32, 8, 1, 128, 128, 33),
        (1, 32, 8, 1, 128, 128, 600),
        (2, 8, 2, 3, 64, 64, 70),
        (1, 16, 1, 1, 64, 64, 5),
        (1, 16, 1, 1, 256, 256, 300),
        (1, 8, 2, 2, 64, 128, 50),
    ] {
        let cap = skv + 7;
        let q = pseudo_random(&[b, hq, sq, d], 1, 1.)?;
        // The cache's buffers hold more positions than it has: k and v are views of their first skv.
        let kc = pseudo_random(&[b, hkv, cap, d], 2, 1.)?;
        let vc = pseudo_random(&[b, hkv, cap, dv], 3, 1.)?;
        let (k, v) = (kc.narrow(2, 0, skv)?, vc.narrow(2, 0, skv)?);
        let scale = 1. / (d as f64).sqrt();
        let want = attention_reference(&q, &k, &v, scale)?;
        let (kg, vg) = (
            kc.to_device(&device)?.narrow(2, 0, skv)?,
            vc.to_device(&device)?.narrow(2, 0, skv)?,
        );
        let got = candle_nn::ops::sdpa(
            &q.to_device(&device)?,
            &kg,
            &vg,
            None,
            false,
            scale as f32,
            1.0,
        )?;
        agree(
            &want,
            &got,
            &format!("sdpa b {b} hq {hq} hkv {hkv} sq {sq} d {d} dv {dv} skv {skv}"),
        )?;
        // sdpa_decode gives the same, as an option.
        let again = candle_nn::ops::sdpa_decode(&q.to_device(&device)?, &kg, &vg, scale as f32)?;
        agree(&want, &again.expect("covered"), "sdpa_decode")?;
    }
    // A case the kernel does not take is an error, not a wrong answer.
    let q = pseudo_random(&[1, 32, 1, 128], 1, 1.)?.to_device(&device)?;
    let k = pseudo_random(&[1, 8, 4, 128], 1, 1.)?.to_device(&device)?;
    assert!(candle_nn::ops::sdpa(&q, &k, &k, None, true, 1.0, 1.0).is_err());
    // A case sdpa_decode does not cover is None: f16, and a key's values not contiguous.
    let q16 = q.to_dtype(DType::F16)?;
    let k16 = k.to_dtype(DType::F16)?;
    assert!(candle_nn::ops::sdpa_decode(&q16, &k16, &k16, 1.0)?.is_none());
    let kt = pseudo_random(&[1, 8, 128, 4], 1, 1.)?
        .to_device(&device)?
        .transpose(2, 3)?;
    assert!(candle_nn::ops::sdpa_decode(&q, &kt, &kt, 1.0)?.is_none());
    // q on one device and k and v on another is an error, where there are two.
    if vulkan::list_devices()?.len() > 1 {
        let other = (0..2)
            .map(Device::new_vulkan)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .find(|d| !d.same_device(&device))
            .expect("a second device");
        let k_other = pseudo_random(&[1, 8, 4, 128], 1, 1.)?.to_device(&other)?;
        assert!(candle_nn::ops::sdpa_decode(&q, &k_other, &k_other, 1.0).is_err());
    }
    Ok(())
}

/// A prompt's attention flash attention's way (sdpa_prefill) against the CPU's with a causal mask: query `i` seeing keys
/// up to `i + diagonal` (a prompt after a cache's earlier positions), or every key; grouped-query heads, heads of 64 to
/// 256, values wider than keys, a key cache's views, positions no multiple of a tile.
#[test]
fn sdpa_of_a_prompt_agrees() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let cooperative = match &device {
        Device::Vulkan(d) => d.cooperative_matrices(),
        _ => false,
    };
    // (batch, query heads, key/value heads, queries, key width, value width, earlier positions, causal)
    for (b, hq, hkv, sq, d, dv, pos0, causal) in [
        (1, 32, 8, 70, 128, 128, 0, true),
        (1, 32, 8, 41, 128, 128, 37, true),
        (2, 8, 2, 19, 64, 64, 5, true),
        (1, 16, 2, 33, 256, 256, 9, true),
        (1, 8, 8, 17, 64, 128, 0, false),
        (1, 6, 3, 1, 128, 128, 30, true),
        // eight query heads to a key head, and five to seven (no divisor of 32: the cooperative kernel's alone), heads
        // of 80 and 96
        (1, 32, 4, 37, 128, 128, 0, true),
        (1, 10, 2, 21, 80, 80, 3, true),
        (1, 6, 1, 18, 96, 96, 0, true),
        (1, 7, 1, 33, 64, 64, 5, true),
    ] {
        let skv = pos0 + sq;
        let cap = skv + 7;
        let q = pseudo_random(&[b, hq, sq, d], 4, 1.)?;
        let kc = pseudo_random(&[b, hkv, cap, d], 5, 1.)?;
        let vc = pseudo_random(&[b, hkv, cap, dv], 6, 1.)?;
        let (k, v) = (kc.narrow(2, 0, skv)?, vc.narrow(2, 0, skv)?);
        let scale = 1. / (d as f64).sqrt();
        // The reference: each query's keys up to its own position.
        let groups = hq / hkv;
        let mut rows = Vec::new();
        for bi in 0..b {
            for h in 0..hq {
                for i in 0..sq {
                    let seen = if causal { pos0 + i + 1 } else { skv };
                    let qr = q.get(bi)?.get(h)?.narrow(0, i, 1)?;
                    let kr = k.get(bi)?.get(h / groups)?.narrow(0, 0, seen)?;
                    let vr = v.get(bi)?.get(h / groups)?.narrow(0, 0, seen)?;
                    let s = (qr.matmul(&kr.t()?.contiguous()?)? * scale)?;
                    rows.push(candle_nn::ops::softmax_last_dim(&s)?.matmul(&vr.contiguous()?)?);
                }
            }
        }
        let want = Tensor::cat(&rows, 0)?.reshape((b, hq, sq, dv))?;
        let (kg, vg) = (
            kc.to_device(&device)?.narrow(2, 0, skv)?,
            vc.to_device(&device)?.narrow(2, 0, skv)?,
        );
        let diagonal = if causal { pos0 } else { skv };
        let got =
            candle_nn::ops::sdpa_prefill(&q.to_device(&device)?, &kg, &vg, scale as f32, diagonal)?;
        let what =
            format!("sdpa_prefill b {b} hq {hq} hkv {hkv} sq {sq} d {d} dv {dv} after {pos0}");
        match got {
            // Within f16's rounding: on cooperative matrices q, k and v are rounded to f16 (as ggml's are).
            Some(got) => agree_within(&want, &got, 3e-3, &what)?,
            // Heads of 256 only where the device's shared memory holds tiles of 32 rows (64 KiB: RADV, lavapipe); five
            // to seven query heads to a key head only on cooperative matrices.
            None => assert!(
                d > 128 || (32 % (hq / hkv) != 0 && !cooperative),
                "{what}: not covered"
            ),
        }
    }
    // Not covered: three query heads to a key head (no divisor of 32), and f16.
    let q3 = pseudo_random(&[1, 3, 5, 64], 1, 1.)?.to_device(&device)?;
    let k1 = pseudo_random(&[1, 1, 5, 64], 2, 1.)?.to_device(&device)?;
    assert!(candle_nn::ops::sdpa_prefill(&q3, &k1, &k1, 1.0, 0)?.is_none());
    let q = pseudo_random(&[1, 4, 3, 64], 1, 1.)?.to_device(&device)?;
    let k = pseudo_random(&[1, 4, 3, 64], 2, 1.)?.to_device(&device)?;
    let (q16, k16) = (q.to_dtype(DType::F16)?, k.to_dtype(DType::F16)?);
    assert!(candle_nn::ops::sdpa_prefill(&q16, &k16, &k16, 1.0, 0)?.is_none());
    Ok(())
}

/// sdpa_prefill's time against the plain products and softmax, at Qwen3-4B's heads (`SDPA_HQ` 32 over `SDPA_HKV` 8, of
/// `SDPA_D` 128), for a piece of `SDPA_T` (512) queries after `SDPA_POS0` (0) positions: `cargo test --release -p candle-nn --features vulkan --test
/// vulkan_ops sdpa_prefill_time -- --ignored --nocapture`.
#[test]
#[ignore = "a timing"]
fn sdpa_prefill_time() -> Result<()> {
    let device = vulkan_test_device()?;
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (sq, pos0) = (env("SDPA_T", 512), env("SDPA_POS0", 0));
    let (hq, hkv, d) = (env("SDPA_HQ", 32), env("SDPA_HKV", 8), env("SDPA_D", 128));
    let g = hq / hkv;
    let skv = pos0 + sq;
    let q = pseudo_random(&[1, hq, sq, d], 1, 1.)?.to_device(&device)?;
    let k = pseudo_random(&[1, hkv, skv, d], 2, 1.)?.to_device(&device)?;
    let v = pseudo_random(&[1, hkv, skv, d], 3, 1.)?.to_device(&device)?;
    let scale = 1. / (d as f64).sqrt();
    let flash = || candle_nn::ops::sdpa_prefill(&q, &k, &v, scale as f32, pos0);
    let plain = || -> Result<Tensor> {
        let qg = (q.reshape((1, hkv, g * sq, d))? * scale)?;
        let s = qg.matmul(&k.t()?)?.reshape((1, hq, sq, skv))?;
        let p = candle_nn::ops::softmax_last_dim(&s)?.reshape((1, hkv, g * sq, skv))?;
        p.matmul(&v)
    };
    for (name, run) in [
        (
            "flash",
            &(|| flash().map(|_| ())) as &dyn Fn() -> Result<()>,
        ),
        (
            "plain",
            &(|| plain().map(|_| ())) as &dyn Fn() -> Result<()>,
        ),
    ] {
        // Half a second of it first, so that the GPU's clocks are up.
        let warm = std::time::Instant::now();
        while warm.elapsed().as_millis() < 500 {
            run()?;
            device.synchronize()?;
        }
        let started = std::time::Instant::now();
        for _ in 0..50 {
            run()?;
        }
        device.synchronize()?;
        println!(
            "{name}: {sq} queries after {pos0}: {:.3} ms",
            started.elapsed().as_secs_f64() * 1e3 / 50.0
        );
    }
    Ok(())
}
