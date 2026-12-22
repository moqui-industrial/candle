//! Compiles the GLSL shaders in `src/shaders` to SPIR-V with `glslc`, one module per variant, and
//! writes the table `kernels.rs` that embeds them. A variant is a source with a set of defines, as
//! llama.cpp's `vulkan-shaders-gen` makes them: the element types of its operands, an element size,
//! or a subgroup path.

use std::path::{Path, PathBuf};
use std::process::Command;

// The GLSL extensions a variant's types call for (they set NEED_8BIT, NEED_16BIT and NEED_INT64).
// What a variant needs of the device is read from its compiled module instead (`capabilities`).
const EXT_8BIT: u32 = 1;
const EXT_16BIT: u32 = 2;
const EXT_INT64: u32 = 4;

// The `needs` bits of lib.rs.
const NEEDS_8BIT: u32 = 1;
const NEEDS_16BIT: u32 = 2;
const NEEDS_INT64: u32 = 4;
const NEEDS_SUBGROUP_ARITHMETIC: u32 = 8;
const NEEDS_INT8: u32 = 16;
const NEEDS_INT16: u32 = 32;
const NEEDS_FLOAT16: u32 = 64;
const NEEDS_FLOAT64: u32 = 128;
const NEEDS_SUBGROUP_BASIC: u32 = 256;
const NEEDS_SUBGROUP_EXTENDED_TYPES: u32 = 512;
const NEEDS_COOPMAT: u32 = 1024;
const NEEDS_MEMORY_MODEL: u32 = 2048;
const NEEDS_BF16: u32 = 4096;
const NEEDS_BF16_COOPMAT: u32 = 8192;
const NEEDS_COOPMAT2: u32 = 16384;

/// The typed kinds: (name, the shaders' K_ constant).
const KINDS: &[(&str, &str)] = &[
    ("f32", "K_F32"),
    ("f16", "K_F16"),
    ("bf16", "K_BF16"),
    ("u8", "K_U8"),
    ("u32", "K_U32"),
    ("i64", "K_I64"),
];

const ELEM_BITS: &[u32] = &[8, 16, 32, 64];

/// The GGML block types with quantized kernels: (name, the ggml shaders' DATA_A_ define).
const QUANT_TYPES: &[(&str, &str)] = &[
    ("mxfp4", "DATA_A_MXFP4"),
    ("q2_0", "DATA_A_Q2_0"),
    ("q4_0", "DATA_A_Q4_0"),
    ("q4_1", "DATA_A_Q4_1"),
    ("q5_0", "DATA_A_Q5_0"),
    ("q5_1", "DATA_A_Q5_1"),
    ("q8_0", "DATA_A_Q8_0"),
    ("q2_k", "DATA_A_Q2_K"),
    ("q3_k", "DATA_A_Q3_K"),
    ("q4_k", "DATA_A_Q4_K"),
    ("q5_k", "DATA_A_Q5_K"),
    ("q6_k", "DATA_A_Q6_K"),
    ("iq4_nl", "DATA_A_IQ4_NL"),
    ("iq4_xs", "DATA_A_IQ4_XS"),
    ("iq3_s", "DATA_A_IQ3_S"),
    ("iq3_xxs", "DATA_A_IQ3_XXS"),
    ("iq2_s", "DATA_A_IQ2_S"),
    ("iq2_xs", "DATA_A_IQ2_XS"),
    ("iq2_xxs", "DATA_A_IQ2_XXS"),
    ("iq1_s", "DATA_A_IQ1_S"),
    ("iq1_m", "DATA_A_IQ1_M"),
];

/// GLSL extensions a glslc may not have (Debian 13's, shaderc 2025.2, has no `GL_EXT_bfloat16`), each with a small
/// shader that uses it. A variant that requires one this glslc cannot compile is skipped, with a warning, and
/// the backend runs without it (`get` gives none for its name).
const OPTIONAL_EXTENSIONS: &[(&str, &str)] = &[
    (
        "GL_EXT_bfloat16",
        "#version 450
#extension GL_EXT_bfloat16 : require
layout(local_size_x = 1) in;
layout(binding = 0) buffer B { float b[]; };
void main() { bfloat16_t x = bfloat16_t(b[0]); b[0] = float(x); }
",
    ),
    (
        "GL_KHR_cooperative_matrix",
        "#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 32) in;
layout(binding = 0) buffer B { float b[]; };
void main() {
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> m = coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>(0.0);
    b[0] = float(m[0]);
}
",
    ),
    (
        "GL_NV_cooperative_matrix2",
        "#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_NV_cooperative_matrix2 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 32) in;
layout(binding = 0) buffer B { float16_t b[]; };
void main() {
    tensorLayoutNV<2> t = createTensorLayoutNV(2);
    t = setTensorLayoutDimensionNV(t, 16, 16);
    coopmat<float16_t, gl_ScopeWorkgroup, 16, 16, gl_MatrixUseA> m;
    coopMatLoadTensorNV(m, b, 0, sliceTensorLayoutNV(t, 0, 16, 0, 16));
    b[0] = m[0];
}
",
    ),
];

struct Variant {
    name: String,
    source: &'static str,
    defines: Vec<String>,
    exts: u32,
    /// The optional GLSL extensions it needs ([`OPTIONAL_EXTENSIONS`]).
    requires: Vec<&'static str>,
    /// Compiled for Vulkan 1.3 (SPIR-V 1.6), as GL_NV_cooperative_matrix2 needs; else for Vulkan 1.2.
    vulkan13: bool,
}

impl Variant {
    fn new(name: String, source: &'static str) -> Self {
        Self {
            name,
            source,
            defines: Vec::new(),
            exts: 0,
            requires: Vec::new(),
            vulkan13: false,
        }
    }

    fn requires(mut self, ext: &'static str) -> Self {
        debug_assert!(OPTIONAL_EXTENSIONS.iter().any(|(e, _)| *e == ext));
        self.requires.push(ext);
        self
    }

    fn vulkan13(mut self) -> Self {
        self.vulkan13 = true;
        self
    }

    fn define(mut self, d: impl Into<String>) -> Self {
        self.defines.push(d.into());
        self
    }

    fn need(mut self, exts: u32) -> Self {
        self.exts |= exts;
        self
    }
}

fn kind_needs(kind: &str) -> u32 {
    match kind {
        "u8" => EXT_8BIT,
        "f16" | "bf16" => EXT_16BIT,
        "i64" => EXT_INT64,
        _ => 0,
    }
}

fn bits_needs(bits: u32) -> u32 {
    match bits {
        8 => EXT_8BIT,
        16 => EXT_16BIT,
        _ => 0,
    }
}

fn is_int(kind: &str) -> bool {
    matches!(kind, "u8" | "u32" | "i64")
}

fn variants() -> Vec<Variant> {
    let mut v = Vec::new();
    for &bits in ELEM_BITS {
        for (name, source) in [
            ("copy", "copy.comp"),
            ("copy2d", "copy2d.comp"),
            ("fill", "fill.comp"),
        ] {
            v.push(
                Variant::new(format!("{name}_b{bits}"), source)
                    .define(format!("ELEM_BITS={bits}"))
                    .need(bits_needs(bits)),
            );
        }
        for cond in [8, 32, 64] {
            v.push(
                Variant::new(format!("where_c{cond}_b{bits}"), "where.comp")
                    .define(format!("ELEM_BITS={bits}"))
                    .define(format!("COND_BITS={cond}"))
                    .need(bits_needs(bits) | bits_needs(cond)),
            );
        }
        for ids in [8, 32, 64] {
            for (name, gather) in [("index_select", false), ("gather", true)] {
                let mut k = Variant::new(format!("{name}_i{ids}_b{bits}"), "index.comp")
                    .define(format!("ELEM_BITS={bits}"))
                    .define(format!("IDS_BITS={ids}"))
                    .need(bits_needs(bits) | bits_needs(ids));
                if gather {
                    k = k.define("GATHER");
                }
                v.push(k);
            }
        }
    }
    for &(a, ak) in KINDS {
        for &(d, dk) in KINDS {
            // A same-type integer "cast" is a copy, which the copy shaders do.
            if a == d && is_int(a) {
                continue;
            }
            v.push(
                Variant::new(format!("unary_{a}_{d}"), "unary.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={dk}"))
                    .need(kind_needs(a) | kind_needs(d)),
            );
        }
        v.push(
            Variant::new(format!("binary_{a}"), "binary.comp")
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .need(kind_needs(a)),
        );
        v.push(
            Variant::new(format!("cmp_{a}"), "binary.comp")
                .define(format!("A_KIND={ak}"))
                .define("D_KIND=K_U8")
                .define("CMP")
                .need(kind_needs(a) | EXT_8BIT),
        );
        v.push(
            Variant::new(format!("reduce_{a}"), "reduce.comp")
                .define(format!("A_KIND={ak}"))
                .need(kind_needs(a)),
        );
        v.push(
            Variant::new(format!("argreduce_{a}"), "reduce.comp")
                .define(format!("A_KIND={ak}"))
                .define("ARG")
                .need(kind_needs(a)),
        );
        // Subgroup arithmetic on 64-bit integers needs another extension; i64 sums take the
        // shared-memory path.
        if a != "i64" {
            v.push(
                Variant::new(format!("reduce_sg_{a}"), "reduce.comp")
                    .define(format!("A_KIND={ak}"))
                    .define("SUBGROUP")
                    .need(kind_needs(a)),
            );
        }
    }
    // f64 casts to and from f32 (model scripts make f64 scalars and tables and cast them): f64's bits converted in
    // integer arithmetic. Not to f16 or bf16, which would round twice where the CPU rounds once.
    v.push(
        Variant::new("unary_f64_f32".into(), "unary.comp")
            .define("A_KIND=K_F64")
            .define("D_KIND=K_F32")
            .need(EXT_INT64),
    );
    v.push(
        Variant::new("unary_f32_f64".into(), "unary.comp")
            .define("A_KIND=K_F32")
            .define("D_KIND=K_F64"),
    );
    // f64 to and from i64 (a script's f64 scalar made an index), in 64-bit integers, exactly as Rust's `as`.
    v.push(
        Variant::new("unary_f64_i64".into(), "unary.comp")
            .define("A_KIND=K_F64")
            .define("D_KIND=K_I64")
            .need(EXT_INT64),
    );
    v.push(
        Variant::new("unary_i64_f64".into(), "unary.comp")
            .define("A_KIND=K_I64")
            .define("D_KIND=K_F64")
            .need(EXT_INT64),
    );
    v.push(Variant::new("matmul_three_f32".into(), "matmul_three.comp"));
    // Products: the tiled one and the matrix-vector one in each float kind, and the cooperative matrix
    // one in f16 and bf16.
    for &(a, ak) in &KINDS[..3] {
        // f16 operands are read as float16_t (NATIVE_F16), which needs only 16-bit storage.
        for (name, source) in [("matmul", "matmul.comp"), ("gemv", "gemv.comp")] {
            v.push(
                Variant::new(format!("{name}_{a}"), source)
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define("NATIVE_F16")
                    .need(kind_needs(a)),
            );
        }
        // The ops of candle-nn's custom ops: softmax, the norms and rotary embeddings.
        for (name, define) in [
            ("softmax", "SOFTMAX"),
            ("rms_norm", "RMS_NORM"),
            ("layer_norm", "LAYER_NORM"),
        ] {
            v.push(
                Variant::new(format!("{name}_{a}"), "rows.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define(define)
                    .define("NATIVE_F16")
                    .need(kind_needs(a)),
            );
            v.push(
                Variant::new(format!("{name}_sg_{a}"), "rows.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define(define)
                    .define("NATIVE_F16")
                    .define("SUBGROUP")
                    .need(kind_needs(a)),
            );
        }
        v.push(
            Variant::new(format!("rope_{a}"), "rope.comp")
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .define("NATIVE_F16")
                .need(kind_needs(a)),
        );
        if a != "f32" {
            let mut k = Variant::new(format!("matmul_cm_{a}"), "matmul.comp")
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .define("COOPMAT")
                .define("NATIVE_F16")
                .need(kind_needs(a))
                .requires("GL_KHR_cooperative_matrix");
            if a == "bf16" {
                k = k.requires("GL_EXT_bfloat16");
            }
            v.push(k);
        }
    }
    // f8e4m3 casts to and from the float kinds (a KV cache's e4m3).
    for &(f, fk) in &KINDS[..3] {
        v.push(
            Variant::new(format!("unary_{f}_f8e4m3"), "unary.comp")
                .define(format!("A_KIND={fk}"))
                .define("D_KIND=K_F8E4M3")
                .need(kind_needs(f) | EXT_8BIT),
        );
        v.push(
            Variant::new(format!("unary_f8e4m3_{f}"), "unary.comp")
                .define("A_KIND=K_F8E4M3")
                .define(format!("D_KIND={fk}"))
                .need(kind_needs(f) | EXT_8BIT),
        );
    }
    v.push(Variant::new("moe_tiles".into(), "fused/moe_tiles.comp"));
    // The fused ops of candle-nn's `fused`, `hyper_connection` and `gated_delta_net` (src/shaders/fused), f32.
    for (name, source, define) in [
        ("hc_norm_f32", "fused/hc.comp", "HC_NORM"),
        ("hc_mix_f32", "fused/hc.comp", "HC_MIX"),
        ("hc_combine_f32", "fused/hc.comp", "HC_COMBINE"),
        ("causal_conv1d_f32", "fused/small.comp", "CAUSAL_CONV1D"),
        ("silu_mul_f32", "fused/small.comp", "SILU_MUL"),
        (
            "silu_scaled_prefix_f32",
            "fused/small.comp",
            "SILU_SCALED_PREFIX",
        ),
        ("weighted_sum_f32", "fused/small.comp", "WEIGHTED_SUM"),
        ("add_gated_f32", "fused/small.comp", "ADD_GATED"),
        ("qsa_scores_f32", "fused/small.comp", "QSA_SCORES"),
        (
            "topk_softmax_f32",
            "fused/topk_softmax.comp",
            "TOPK_SOFTMAX",
        ),
        ("qk_norm_rope_f32", "fused/norm_rope.comp", "QK_NORM_ROPE"),
        ("qsa_query_f32", "fused/norm_rope.comp", "QSA_QUERY"),
        ("qsa_pool_f32", "fused/norm_rope.comp", "QSA_POOL"),
        ("top_k_chunks_f32", "fused/select.comp", "TOP_K_CHUNKS"),
        ("top_k_f32", "fused/select.comp", "TOP_K"),
        ("qsa_select_f32", "fused/select.comp", "QSA_SELECT"),
        ("gdp_prepare_f32", "fused/gdp.comp", "PREPARE"),
        ("gdp_rule_f32", "fused/gdp.comp", "RULE"),
        ("gdn_rule_f32", "fused/gdn.comp", "RULE"),
        ("gdn_prefill_f32", "fused/gdn.comp", "PREFILL"),
        ("gdn_prepare_f32", "fused/gdn.comp", "PREPARE"),
        ("gdn_prepared_f32", "fused/gdn.comp", "PREPARED"),
        ("gdn_finish_f32", "fused/gdn.comp", "FINISH"),
    ] {
        v.push(Variant::new(name.into(), source).define(define));
    }
    // qk_norm_rope with its angles given (their cos and sin).
    v.push(
        Variant::new("qk_norm_rope_cs_f32".into(), "fused/norm_rope.comp")
            .define("QK_NORM_ROPE")
            .define("COS_SIN"),
    );
    // A KV cache of f32, f16 or e4m3: its writes, and attention over it.
    for (cache, kind, exts) in [
        ("f32", "K_F32", 0),
        ("f16", "K_F16", EXT_16BIT),
        ("f8e4m3", "K_F8E4M3", EXT_8BIT),
    ] {
        v.push(
            Variant::new(format!("kv_write_{cache}"), "fused/kv_write.comp")
                .define(format!("D_KIND={kind}"))
                .need(exts),
        );
        v.push(
            Variant::new(format!("attention_gated_{cache}"), "fused/attention.comp")
                .define(format!("A_KIND={kind}"))
                .define("NATIVE_F16")
                .need(exts),
        );
    }
    v.push(Variant::new(
        "attention_gated_fp8_pair".into(),
        "fused/attention_fp8_pair.comp",
    ));
    v.push(
        Variant::new("attention_gqa_f16".into(), "fused/attention_gqa.comp")
            .define("A_KIND=K_F16")
            .define("NATIVE_F16")
            .need(EXT_16BIT)
            .requires("GL_KHR_cooperative_matrix"),
    );
    v.push(Variant::new(
        "attention_gated_reduce_f32".into(),
        "fused/attention_reduce.comp",
    ));
    // Attention of a few queries over a key/value cache, in two passes.
    v.push(Variant::new("sdpa_vec_split_f32".into(), "sdpa_vec.comp").define("SPLIT"));
    v.push(Variant::new("sdpa_vec_reduce_f32".into(), "sdpa_vec.comp").define("REDUCE"));
    // Attention of a prompt's queries, flash attention's way.
    v.push(Variant::new("sdpa_flash_f32".into(), "sdpa_flash.comp"));
    // The same on cooperative matrices of f16.
    v.push(
        Variant::new("sdpa_flash_cm_f32".into(), "sdpa_flash_cm.comp")
            .requires("GL_KHR_cooperative_matrix"),
    );
    // Quantized products, ported from ggml-vulkan (src/shaders/ggml): for each GGML type, the matrix-vector product of
    // a few rows (shared-memory and subgroup reductions), its form over experts chosen by id, the tiled product of many
    // rows (scalar and cooperative), and the rows dequantized (an embedding lookup, or the whole tensor).
    for &(t, define) in QUANT_TYPES {
        // The K-quants and the i-quants except IQ1_S and IQ4_NL have a mat-vec of their own; the rest share ggml's generic one.
        let mv = match t {
            "q2_k" => "ggml/mul_mat_vec_q2_k.comp",
            "q3_k" => "ggml/mul_mat_vec_q3_k.comp",
            "q4_k" => "ggml/mul_mat_vec_q4_k.comp",
            "q5_k" => "ggml/mul_mat_vec_q5_k.comp",
            "q6_k" => "ggml/mul_mat_vec_q6_k.comp",
            "iq4_xs" => "ggml/mul_mat_vec_iq4_xs.comp",
            "iq3_s" => "ggml/mul_mat_vec_iq3_s.comp",
            "iq3_xxs" => "ggml/mul_mat_vec_iq3_xxs.comp",
            "iq2_s" => "ggml/mul_mat_vec_iq2_s.comp",
            "iq2_xs" => "ggml/mul_mat_vec_iq2_xs.comp",
            "iq2_xxs" => "ggml/mul_mat_vec_iq2_xxs.comp",
            "iq1_m" => "ggml/mul_mat_vec_iq1_m.comp",
            _ => "ggml/mul_mat_vec.comp",
        };
        let quant = |name: String, source: &'static str| {
            Variant::new(name, source)
                .define(format!("{define}=1"))
                .define("FLOAT_TYPE=float")
                .define("FLOAT_TYPEV2=vec2")
                .define("B_TYPE=float")
                .define("B_TYPEV2=vec2")
                .define("B_TYPEV4=vec4")
                .define("D_TYPE=float")
        };
        if matches!(t, "iq3_xxs" | "iq3_s" | "iq2_s") {
            let source = "ggml/mul_mat_vec_iq_packed.comp";
            for (name, reduce) in [
                ("packed", "USE_SUBGROUP_ADD=1"),
                ("single", "USE_SUBGROUP_ADD_NO_SHMEM=1"),
            ] {
                v.push(quant(format!("qmv_sg_{name}_{t}"), source).define(reduce));
                v.push(
                    quant(format!("qmv_sg_{name}_add_{t}"), source)
                        .define(reduce)
                        .define("FUSE_ADD"),
                );
            }
        }
        v.push(quant(format!("qmv_{t}"), mv));
        v.push(quant(format!("qmv_sg_{t}"), mv).define("USE_SUBGROUP_ADD=1"));
        if t == "q4_k" {
            v.push(
                quant("qmv_sg_mrow_q4_k".into(), mv)
                    .define("USE_SUBGROUP_ADD=1")
                    .define("Q4_K_MROW=1"),
            );
        }
        // The same with a residual added as the result is stored (ggml's MUL_MAT_ADD).
        v.push(quant(format!("qmv_add_{t}"), mv).define("FUSE_ADD"));
        v.push(
            quant(format!("qmv_sg_add_{t}"), mv)
                .define("USE_SUBGROUP_ADD=1")
                .define("FUSE_ADD"),
        );
        v.push(quant(format!("qmv_id_{t}"), mv).define("MUL_MAT_ID=1"));
        v.push(
            quant(format!("qmv_id_sg_{t}"), mv)
                .define("MUL_MAT_ID=1")
                .define("USE_SUBGROUP_ADD=1"),
        );
        if t == "iq1_m" {
            for (name, width, reduce) in [
                ("up", 768, "USE_SUBGROUP_ADD_NO_SHMEM=1"),
                ("down", 4096, "USE_SUBGROUP_ADD=1"),
            ] {
                v.push(
                    quant(format!("qmv_id_sg_{name}_{t}"), mv)
                        .define("MUL_MAT_ID=1")
                        .define(format!("IQ1M_K={width}"))
                        .define(reduce),
                );
            }
        }
        v.push(quant(format!("qrows_{t}"), "ggml/get_rows_quant.comp"));
        v.push(quant(format!("qmm_{t}"), "ggml/mul_mm_q.comp"));
        v.push(
            quant(format!("qmm_cm_{t}"), "ggml/mul_mm_q.comp")
                .define("COOPMAT")
                .requires("GL_KHR_cooperative_matrix"),
        );
        if t == "q8_0" {
            v.push(
                quant("qmm_cm_deep_q8_0".into(), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("DEEP_Q8_0")
                    .requires("GL_KHR_cooperative_matrix"),
            );
            v.push(
                quant("qmm_cm_full_q8_0".into(), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("FAST_STORE")
                    .requires("GL_KHR_cooperative_matrix"),
            );
        }
        let prefetch = matches!(
            t,
            "iq3_s" | "iq3_xxs" | "iq2_s" | "iq2_xs" | "iq2_xxs" | "q2_k" | "q3_k"
        );
        if prefetch || matches!(t, "q8_0" | "iq4_xs" | "iq1_m" | "iq1_s" | "q2_0" | "q6_k") {
            let variant = |name| {
                let mut shader = quant(format!("qmm_cm_{name}_{t}"), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("FAST_STORE")
                    .requires("GL_KHR_cooperative_matrix");
                if prefetch {
                    shader = shader.define("PREFETCH_LOW_BIT");
                }
                shader
            };
            if prefetch {
                v.push(variant("prompt"));
            }
            v.push(variant("verify").define("VERIFY_LOW_BIT"));
        }
        if matches!(t, "q4_k" | "q5_k") {
            v.push(
                quant(format!("qmm_pair_prefetch_{t}"), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("PAIR_K")
                    .define("FAST_STORE")
                    .define("PREFETCH_PAIR_K")
                    .requires("GL_KHR_cooperative_matrix"),
            );
        }
        if t == "q4_k" {
            for (name, full) in [("qmm_pair_q4_k", false), ("qmm_pair_full_q4_k", true)] {
                let kernel = quant(name.into(), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("PAIR_K")
                    .requires("GL_KHR_cooperative_matrix");
                v.push(if full {
                    kernel.define("FAST_STORE")
                } else {
                    kernel
                });
            }
        }
        if matches!(t, "iq3_s" | "iq3_xxs" | "q3_k") {
            v.push(
                quant(format!("qmm_id_wide_{t}"), "ggml/mul_mm_q.comp")
                    .define("COOPMAT")
                    .define("MUL_MAT_ID")
                    .define("WIDE_IQ3")
                    .requires("GL_KHR_cooperative_matrix"),
            );
        }
        v.push(quant(format!("qmm_id_{t}"), "ggml/mul_mm_q.comp").define("MUL_MAT_ID"));
        v.push(
            quant(format!("qmm_id_cm_{t}"), "ggml/mul_mm_q.comp")
                .define("COOPMAT")
                .define("MUL_MAT_ID")
                .requires("GL_KHR_cooperative_matrix"),
        );
        // These formats have KHR and scalar products but no NV tensor-load decoder.
        if matches!(t, "iq1_s" | "q2_0" | "mxfp4") {
            continue;
        }
        // NVIDIA's cooperative matrices of workgroup scope (ggml's mul_mm_cm2), the weight decoded as it loads, on
        // f16 input rows, accumulated in f16 as ggml's f16acc variants are (clamped to f16's range at the end): on
        // GeForce cards an f16 accumulator runs at twice an f32 one's rate.
        for (name, id) in [("qmm_cm2", false), ("qmm_id_cm2", true)] {
            let mut k = Variant::new(format!("{name}_{t}"), "ggml/mul_mm_cm2.comp")
                .define(format!("{define}=1"))
                .define("FLOAT_TYPE=float16_t")
                .define("ACC_TYPE=float16_t")
                .define("ACC_TYPE_MAX=float16_t(65504.0)")
                .requires("GL_NV_cooperative_matrix2")
                .vulkan13();
            if id {
                k = k.define("MUL_MAT_ID");
            }
            v.push(k);
        }
    }
    v.extend(conv_variants());
    for k in v.iter_mut() {
        if k.exts & EXT_8BIT != 0 {
            k.defines.push("NEED_8BIT".into());
        }
        if k.exts & EXT_16BIT != 0 {
            k.defines.push("NEED_16BIT".into());
        }
        if k.exts & EXT_INT64 != 0 {
            k.defines.push("NEED_INT64".into());
        }
    }
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// The convolutions' pieces (conv.comp): the columns of a 1-d and a 2-d convolution by element size (f16 and bf16
/// alike), and the transposed convolution's overlap and direct form in each float kind; and pooling and upsampling
/// (pool.comp) in each float kind.
fn conv_variants() -> Vec<Variant> {
    let mut v = Vec::new();
    for bits in [16, 32] {
        for (name, define) in [("im2col1d", "IM2COL1D"), ("im2col2d", "IM2COL2D")] {
            v.push(
                Variant::new(format!("{name}_b{bits}"), "conv.comp")
                    .define(define)
                    .define(format!("ELEM_BITS={bits}"))
                    .need(bits_needs(bits)),
            );
        }
    }
    for &(a, ak) in &KINDS[..3] {
        for (name, source, defines) in [
            ("col2im1d", "conv.comp", &["COL2IM1D"][..]),
            ("conv_transpose1d", "conv.comp", &["CONV_TRANSPOSE1D"][..]),
            ("avg_pool2d", "pool.comp", &["AVG_POOL2D"][..]),
            ("max_pool2d", "pool.comp", &["MAX_POOL2D"][..]),
            (
                "upsample_nearest",
                "pool.comp",
                &["UPSAMPLE", "NEAREST"][..],
            ),
            ("upsample_bilinear", "pool.comp", &["UPSAMPLE"][..]),
        ] {
            let mut k = Variant::new(format!("{name}_{a}"), source)
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .need(kind_needs(a));
            for d in defines {
                k = k.define(*d);
            }
            v.push(k);
        }
    }
    v
}

const MISSING_GLSLC: &str = "\
candle-vulkan-kernels: glslc, the GLSL to SPIR-V compiler, was not found.
The Vulkan backend compiles its shaders with it when it is built. Install it:
  Debian and Ubuntu: sudo apt install glslc
  Fedora:            sudo dnf install glslc
  Arch:              sudo pacman -S shaderc
  openSUSE:          sudo zypper install shaderc
  Windows:           the LunarG Vulkan SDK (winget install KhronosGroup.VulkanSDK), which carries glslc
  elsewhere:         set GLSLC to the compiler's path";

fn glslc() -> PathBuf {
    let glslc = std::env::var_os("GLSLC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("glslc"));
    match Command::new(&glslc).arg("--version").output() {
        Ok(out) if out.status.success() => glslc,
        _ => {
            for line in MISSING_GLSLC.lines() {
                println!("cargo::error={line}");
            }
            if std::env::var_os("GLSLC").is_some() {
                println!(
                    "cargo::error=(GLSLC is set to {}, which did not run)",
                    glslc.display()
                );
            }
            std::process::exit(1);
        }
    }
}

/// Whether `glslc` compiles `probe`, a shader that uses the extension `ext`.
fn compiles(glslc: &Path, out_dir: &Path, ext: &str, probe: &str) -> bool {
    let src = out_dir.join(format!("probe_{ext}.comp"));
    if std::fs::write(&src, probe).is_err() {
        return false;
    }
    // GL_NV_cooperative_matrix2 for Vulkan 1.3's SPIR-V, the only one its variants are compiled for; every other
    // extension for the base target, Vulkan 1.2, as its variants are, so that a glslc that compiles it only for 1.3
    // does not keep variants it cannot build.
    let target = if ext == "GL_NV_cooperative_matrix2" {
        "--target-env=vulkan1.3"
    } else {
        "--target-env=vulkan1.2"
    };
    Command::new(glslc)
        .arg("-fshader-stage=compute")
        .arg(target)
        .arg(&src)
        .arg("-o")
        .arg(out_dir.join(format!("probe_{ext}.spv")))
        .output()
        .is_ok_and(|o| o.status.success())
}

fn compile(glslc: &Path, src_dir: &Path, out_dir: &Path, k: &Variant) -> Result<PathBuf, String> {
    let out = out_dir.join(format!("{}.spv", k.name));
    let mut cmd = Command::new(glslc);
    cmd.arg("-fshader-stage=compute")
        .arg(if k.vulkan13 {
            "--target-env=vulkan1.3"
        } else {
            "--target-env=vulkan1.2"
        })
        .arg("-I")
        .arg(src_dir);
    cmd.arg("-O");
    for d in &k.defines {
        cmd.arg(format!("-D{d}"));
    }
    cmd.arg(src_dir.join(k.source)).arg("-o").arg(&out);
    let result = cmd
        .output()
        .map_err(|e| format!("{}: running {}: {e}", k.name, glslc.display()))?;
    if !result.status.success() {
        return Err(format!(
            "{} ({} with {:?}):\n{}{}",
            k.name,
            k.source,
            k.defines,
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    Ok(out)
}

/// The bindings a SPIR-V module may write, as bits: a storage buffer bound at `binding` that is not NonWritable
/// (glslang's `readonly`, on the variable or on every member of its block). A binding with several variables (views of
/// one buffer as different types) is written if any of them may be.
fn written_bindings(spirv: &[u8]) -> Result<u32, String> {
    use std::collections::{HashMap, HashSet};
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut member_nw: HashMap<u32, HashSet<u32>> = HashMap::new();
    let mut members: HashMap<u32, usize> = HashMap::new();
    let mut pointee: HashMap<u32, u32> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let opcode = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            return Err(format!("a malformed instruction at word {i}"));
        }
        let ops = &words[i + 1..i + count];
        match opcode {
            // OpDecorate target Binding n | NonWritable
            71 if ops.len() >= 2 => match ops[1] {
                33 if ops.len() >= 3 => {
                    binding.insert(ops[0], ops[2]);
                }
                24 => {
                    non_writable.insert(ops[0]);
                }
                _ => {}
            },
            // OpMemberDecorate struct member NonWritable
            72 if ops.len() >= 3 && ops[2] == 24 => {
                member_nw.entry(ops[0]).or_default().insert(ops[1]);
            }
            // OpTypeStruct result members...
            30 if !ops.is_empty() => {
                members.insert(ops[0], ops.len() - 1);
            }
            // OpTypePointer result storage-class type
            32 if ops.len() >= 3 => {
                pointee.insert(ops[0], ops[2]);
            }
            // OpVariable type result storage-class
            59 if ops.len() >= 3 => variables.push((ops[0], ops[1], ops[2])),
            _ => {}
        }
        i += count;
    }
    let mut written = 0u32;
    for (ty, id, class) in variables {
        // StorageBuffer, or Uniform (a BufferBlock of older SPIR-V); push constants and shared memory have no binding.
        if class != 12 && class != 2 {
            continue;
        }
        let Some(&b) = binding.get(&id) else {
            continue;
        };
        let block = pointee.get(&ty).copied();
        let all_members_nw = block.is_some_and(|st| {
            let n = members.get(&st).copied().unwrap_or(0);
            n > 0 && member_nw.get(&st).is_some_and(|m| m.len() >= n)
        });
        if !non_writable.contains(&id) && !all_members_nw {
            if b >= 32 {
                return Err(format!("binding {b} is past the 32 a kernel may have"));
            }
            written |= 1 << b;
        }
    }
    Ok(written)
}

/// The capabilities a SPIR-V module declares (its `OpCapability` instructions).
fn capabilities(spirv: &[u8]) -> Result<Vec<u32>, String> {
    if spirv.len() < 20 || !spirv.len().is_multiple_of(4) {
        return Err("not a SPIR-V module".into());
    }
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words[0] != 0x0723_0203 {
        return Err("not a little-endian SPIR-V module".into());
    }
    let mut caps = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let opcode = words[i] & 0xffff;
        if count == 0 {
            return Err(format!("a zero-length instruction at word {i}"));
        }
        if i + count > words.len() {
            return Err(format!(
                "the instruction at word {i} ({count} words) runs past the module's end ({} words)",
                words.len()
            ));
        }
        // OpCapability: one operand, the capability.
        if opcode == 17 {
            if count < 2 {
                return Err(format!("an OpCapability without its operand at word {i}"));
            }
            caps.push(words[i + 1]);
        }
        i += count;
    }
    Ok(caps)
}

/// The `needs` bits for a module's capabilities. A capability not listed here stops the build, so
/// that a shader cannot come to need a device feature the backend does not check for. Subgroup
/// arithmetic on an 8-, 16- or 64-bit integer type or on f16 (GroupNonUniformArithmetic with Int8,
/// Int16, Int64 or Float16) also needs `shaderSubgroupExtendedTypes`: the module cannot say which
/// types its subgroup operations take, so a module with both is taken to need it.
fn needs_of(caps: &[u32]) -> Result<u32, String> {
    let mut needs = 0;
    for &cap in caps {
        needs |= match cap {
            1 => 0,                          // Shader
            9 => NEEDS_FLOAT16,              // Float16
            10 => NEEDS_FLOAT64,             // Float64
            11 => NEEDS_INT64,               // Int64
            22 => NEEDS_INT16,               // Int16
            39 => NEEDS_INT8,                // Int8
            61 => NEEDS_SUBGROUP_BASIC,      // GroupNonUniform
            63 => NEEDS_SUBGROUP_ARITHMETIC, // GroupNonUniformArithmetic
            4433 => NEEDS_16BIT,             // StorageBuffer16BitAccess
            4448 => NEEDS_8BIT,              // StorageBuffer8BitAccess
            5116 => NEEDS_BF16,              // BFloat16TypeKHR
            5118 => NEEDS_BF16_COOPMAT,      // BFloat16CooperativeMatrixKHR
            5345 => NEEDS_MEMORY_MODEL,      // VulkanMemoryModel
            6022 => NEEDS_COOPMAT,           // CooperativeMatrixKHR
            // PhysicalStorageBufferAddresses (the decode functions' block pointers), and the capabilities of
            // VK_NV_cooperative_matrix2: its reductions, conversions, per-element operations, tensor addressing and
            // block loads, and SPV_NV_tensor_addressing's.
            5347 | 5430..=5434 | 5439 => NEEDS_COOPMAT2,
            other => return Err(format!("the SPIR-V capability {other} has no device check")),
        };
    }
    let extended = NEEDS_INT8 | NEEDS_INT16 | NEEDS_INT64 | NEEDS_FLOAT16;
    if needs & NEEDS_SUBGROUP_ARITHMETIC != 0 && needs & extended != 0 {
        needs |= NEEDS_SUBGROUP_EXTENDED_TYPES;
    }
    Ok(needs)
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=GLSLC");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_dir = manifest.join("src").join("shaders");
    // The whole directory: cargo reruns this when any file in it is added, removed or changed.
    println!("cargo::rerun-if-changed={}", src_dir.display());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let spv_dir = out_dir.join("spv");
    std::fs::create_dir_all(&spv_dir).unwrap();

    let glslc = glslc();
    // The variants this glslc can compile: those needing an optional extension it lacks are left out.
    let missing: Vec<&str> = OPTIONAL_EXTENSIONS
        .iter()
        .filter(|(ext, probe)| !compiles(&glslc, &out_dir, ext, probe))
        .map(|(ext, _)| *ext)
        .collect();
    let (variants, skipped): (Vec<Variant>, Vec<Variant>) = variants()
        .into_iter()
        .partition(|k| k.requires.iter().all(|e| !missing.contains(e)));
    if !skipped.is_empty() {
        let version = Command::new(&glslc)
            .arg("--version")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|v| v.lines().next().map(str::to_string))
            .unwrap_or_default();
        println!(
            "cargo::warning=candle-vulkan-kernels: {} ({version}) has no {}: {} shader variants left out ({}); the Vulkan \
             backend runs those products on its other kernels. A newer glslc builds them.",
            glslc.display(),
            missing.join(", "),
            skipped.len(),
            skipped.iter().map(|k| k.name.as_str()).collect::<Vec<_>>().join(", ")
        );
    }
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|j| j.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<(usize, Result<PathBuf, String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= variants.len() {
                            break;
                        }
                        done.push((i, compile(&glslc, &src_dir, &spv_dir, &variants[i])));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mut paths = vec![PathBuf::new(); variants.len()];
    let mut errors = Vec::new();
    for (i, r) in results {
        match r {
            Ok(p) => paths[i] = p,
            Err(e) => errors.push(e),
        }
    }
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("{e}");
        }
        println!(
            "cargo::error=candle-vulkan-kernels: {} shader variants failed to compile (their glslc output is above)",
            errors.len()
        );
        std::process::exit(1);
    }

    let mut table = String::from("pub(crate) static KERNELS: &[crate::Kernel] = &[\n");
    for (k, path) in variants.iter().zip(&paths) {
        let spirv = std::fs::read(path).unwrap();
        let checked = capabilities(&spirv)
            .and_then(|caps| needs_of(&caps))
            .and_then(|needs| {
                let writes = written_bindings(&spirv)?;
                if writes == 0 {
                    return Err("it writes no binding".into());
                }
                Ok((needs, writes))
            });
        let (needs, writes) = match checked {
            Ok(n) => n,
            Err(e) => {
                println!("cargo::error=candle-vulkan-kernels: {}: {e}", k.name);
                std::process::exit(1);
            }
        };
        table.push_str(&format!(
            "    crate::Kernel {{ name: {:?}, spirv: include_bytes!({:?}), needs: {}, writes: {} }},\n",
            k.name,
            path.display().to_string(),
            needs,
            writes
        ));
    }
    table.push_str("];\n");
    table.push_str("pub(crate) static SKIPPED: &[&str] = &[\n");
    for k in &skipped {
        table.push_str(&format!("    {:?},\n", k.name));
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("kernels.rs"), table).unwrap();
}
