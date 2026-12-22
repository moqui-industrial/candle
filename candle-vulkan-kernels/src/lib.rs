//! Candle's Vulkan compute shaders, as SPIR-V.
//!
//! The GLSL sources in `src/shaders` are compiled by `glslc` when this crate is built, one SPIR-V
//! module per variant (a source with a set of defines: the element types, the element size, a
//! subgroup path). Nothing compiled is committed. The ops of a shader are picked by specialization
//! constants when its pipeline is built, so a variant covers every op of its kind. A variant needing
//! a GLSL extension the glslc lacks (`GL_EXT_bfloat16` in Debian 13's) is left out with a build
//! warning ([`skipped`]), and the backend runs its ops on its other kernels.
//!
//! Some shaders are ported from llama.cpp's `ggml-vulkan` (MIT); their headers say so, and
//! `LICENSE-ggml` carries its notice.

/// The variant stores 8-bit values in storage buffers (`storageBuffer8BitAccess`).
pub const NEEDS_8BIT: u32 = 1;
/// The variant stores 16-bit values in storage buffers (`storageBuffer16BitAccess`).
pub const NEEDS_16BIT: u32 = 2;
/// The variant computes in 64-bit integers (`shaderInt64`).
pub const NEEDS_INT64: u32 = 4;
/// The variant uses subgroup arithmetic in compute shaders (`GroupNonUniformArithmetic`).
pub const NEEDS_SUBGROUP_ARITHMETIC: u32 = 8;
/// The variant computes in 8-bit integers (`shaderInt8`).
pub const NEEDS_INT8: u32 = 16;
/// The variant computes in 16-bit integers (`shaderInt16`).
pub const NEEDS_INT16: u32 = 32;
/// The variant computes in 16-bit floats (`shaderFloat16`).
pub const NEEDS_FLOAT16: u32 = 64;
/// The variant computes in 64-bit floats (`shaderFloat64`).
pub const NEEDS_FLOAT64: u32 = 128;
/// The variant uses basic subgroup operations in compute shaders (`GroupNonUniform`).
pub const NEEDS_SUBGROUP_BASIC: u32 = 256;
/// The variant uses subgroup arithmetic and 8-, 16- or 64-bit integers or f16, so its subgroup
/// operations may take those types (`shaderSubgroupExtendedTypes`).
pub const NEEDS_SUBGROUP_EXTENDED_TYPES: u32 = 512;
/// The variant uses cooperative matrices (`VK_KHR_cooperative_matrix`).
pub const NEEDS_COOPMAT: u32 = 1024;
/// The variant declares the Vulkan memory model (`vulkanMemoryModel`), as cooperative matrix
/// kernels do.
pub const NEEDS_MEMORY_MODEL: u32 = 2048;
/// The variant has bf16 values as a shader type (`VK_KHR_shader_bfloat16`'s `shaderBFloat16Type`).
pub const NEEDS_BF16: u32 = 4096;
/// The variant has cooperative matrices of bf16 (`shaderBFloat16CooperativeMatrix`).
pub const NEEDS_BF16_COOPMAT: u32 = 8192;
/// The variant uses NVIDIA's cooperative matrices of workgroup scope (`VK_NV_cooperative_matrix2`, with its
/// workgroup scope, flexible dimensions, reductions, conversions, per-element operations, tensor addressing and block
/// loads) and buffer device addresses (`bufferDeviceAddress`).
pub const NEEDS_COOPMAT2: u32 = 16384;

/// One compiled variant.
#[derive(Debug)]
pub struct Kernel {
    /// The variant's name, as `unary_f16_f32` or `copy_b32`.
    pub name: &'static str,
    /// Its SPIR-V, as bytes (not necessarily aligned to four: copy it into words before use).
    pub spirv: &'static [u8],
    /// The device features it needs, as `NEEDS_*` bits, read at build time from the capabilities
    /// its SPIR-V declares.
    pub needs: u32,
    /// The bindings it may write, as bits (binding `i` is bit `i`): the storage buffers its SPIR-V does not declare
    /// NonWritable (`readonly`), read at build time. Every other binding it only reads.
    pub writes: u32,
}

mod generated {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}

/// Every variant, sorted by name.
pub fn all() -> &'static [Kernel] {
    generated::KERNELS
}

/// The variants left out of this build because its glslc lacks an extension they need (`GL_EXT_bfloat16` in Debian
/// 13's): the backend runs their ops on its other kernels.
pub fn skipped() -> &'static [&'static str] {
    generated::SKIPPED
}

/// The variant of this name.
pub fn get(name: &str) -> Option<&'static Kernel> {
    let kernels = generated::KERNELS;
    kernels
        .binary_search_by(|k| k.name.cmp(name))
        .ok()
        .map(|i| &kernels[i])
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernels_are_spirv() {
        assert!(!super::all().is_empty());
        for k in super::all() {
            assert_eq!(k.spirv.len() % 4, 0, "{}", k.name);
            let magic = u32::from_le_bytes(k.spirv[..4].try_into().unwrap());
            assert_eq!(magic, 0x0723_0203, "{}", k.name);
        }
        // No kernel computes in f64, which runs on the CPU. Only the quantized kernels (ggml's,
        // which unpack blocks in 8- and 16-bit integers) compute in 8- or 16-bit integers; the rest
        // only store such values, which the storage features cover. Only the cooperative matrix
        // kernels compute in f16 (the f16 one's matrices are f16; glslang declares Float16 for the
        // bf16 one as well).
        let narrow = super::NEEDS_INT8 | super::NEEDS_INT16;
        for k in super::all() {
            assert_eq!(k.needs & super::NEEDS_FLOAT64, 0, "{}", k.name);
            let quantized = k.name.starts_with('q');
            if !quantized {
                assert_eq!(k.needs & narrow, 0, "{}", k.name);
            }
            // KHR and NVIDIA cooperative products and attention use half operands.
            let f16 = k.name.contains("_cm_")
                || k.name.contains("_cm2_")
                || k.name.starts_with("qmm_pair_")
                || matches!(k.name, "qmm_id_wide_iq3_s" | "qmm_id_wide_iq3_xxs")
                || k.name == "attention_gqa_f16";
            assert_eq!(k.needs & super::NEEDS_FLOAT16 != 0, f16, "{}", k.name);
        }
        // Every quantized type has each of its forms.
        for t in [
            "q2_0", "q4_0", "q8_0", "q4_k", "q6_k", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs",
            "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s", "iq1_m",
        ] {
            for form in [
                "qmv",
                "qmv_sg",
                "qmv_id",
                "qmv_id_sg",
                "qrows",
                "qmm",
                "qmm_cm",
                "qmm_id",
                "qmm_id_cm",
            ] {
                let name = format!("{form}_{t}");
                let skipped = super::skipped().contains(&name.as_str());
                assert_eq!(super::get(&name).is_some(), !skipped, "{name}");
            }
        }
        let qmv = super::get("qmv_sg_q4_k").unwrap();
        assert_ne!(qmv.needs & super::NEEDS_SUBGROUP_ARITHMETIC, 0);
        assert_ne!(qmv.needs & super::NEEDS_8BIT, 0);
        if let Some(cm) = super::get("matmul_cm_bf16") {
            assert_ne!(cm.needs & super::NEEDS_BF16_COOPMAT, 0);
            assert_ne!(cm.needs & super::NEEDS_COOPMAT, 0);
        } else {
            assert!(super::skipped().contains(&"matmul_cm_bf16"));
        }
        // Each kernel writes at least one output. GDP writes both the readout and the next state.
        for k in super::all() {
            assert_ne!(k.writes, 0, "{}", k.name);
        }
        assert_eq!(super::get("gdp_prepare_f32").unwrap().writes, 1 << 4);
        assert_eq!(
            super::get("gdp_rule_f32").unwrap().writes,
            (1 << 3) | (1 << 4)
        );
        assert_eq!(super::get("gdn_prepare_f32").unwrap().writes, 1 << 4);
        assert_eq!(super::get("gdn_prepared_f32").unwrap().writes, 1 << 5);
        assert_eq!(super::get("binary_f32").unwrap().writes, 1 << 2);
        assert_eq!(super::get("qmv_id_q4_k").unwrap().writes, 1 << 3);
        assert_eq!(super::get("rms_norm_f32").unwrap().writes, 1 << 2);
        assert_eq!(super::get("sdpa_vec_split_f32").unwrap().writes, 1 << 3);
        let gather = super::get("gather_i8_b16").unwrap();
        assert_eq!(gather.needs, super::NEEDS_8BIT | super::NEEDS_16BIT);
        let sg = super::get("reduce_sg_f32").unwrap();
        assert_eq!(
            sg.needs,
            super::NEEDS_SUBGROUP_BASIC | super::NEEDS_SUBGROUP_ARITHMETIC
        );
        assert!(super::get("copy_b32").is_some());
        assert!(super::get("unary_f16_f32").is_some());
        assert!(super::get("no_such_kernel").is_none());
    }
}
