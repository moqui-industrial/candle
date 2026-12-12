//! The GPU timestamps of `CANDLE_VULKAN_PROFILE`, in a test binary of their own: the variable is read when the device
//! opens, which this test does first.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};

#[test]
fn profile_counts_kernels_and_waits() -> Result<()> {
    // The test binary's only test, before any other thread reads the environment.
    std::env::set_var("CANDLE_VULKAN_PROFILE", "1");
    let device = vulkan_test_device()?;
    let a = Tensor::ones((64, 64), DType::F32, &Device::Cpu)?.to_device(&device)?;
    vulkan::take_profile();
    // Independent products of one input, then a sum of all of them: each kernel's count is as recorded.
    let p: Vec<Tensor> = (0..3).map(|_| a.matmul(&a)).collect::<Result<_>>()?;
    let s = ((&p[0] + &p[1])? + &p[2])?;
    assert_eq!(s.to_device(&Device::Cpu)?.to_vec2::<f32>()?[0][0], 192.0);
    let profile = vulkan::take_profile();
    let count = |name: &str| profile.iter().find(|p| p.0 == name).map_or(0, |p| p.1);
    if profile.is_empty() {
        // A queue without timestamps profiles nothing.
        println!("skipped: the device's queue has no timestamps");
        return Ok(());
    }
    assert_eq!(count("binary_f32"), 2, "{profile:?}");
    assert!(
        count("matmul_f32") + count("matmul_cm_f32") >= 3,
        "{profile:?}"
    );
    assert!(count("(host waits for the GPU)") >= 1, "{profile:?}");
    assert!(profile.iter().all(|p| p.2 >= 0.0));
    // Taken: nothing is left.
    assert!(vulkan::take_profile().is_empty());
    Ok(())
}
