// What the fused ops' kernels share (candle-nn's `fused`, `hyper_connection` and `gated_delta_net`, ported from the
// fork's Metal `fused.metal`): reductions over a workgroup of whole subgroups, SiLU and sigmoid, and sine and cosine
// that hold for a long context's angles. f32, unless a cache's type is said.
//
// A workgroup's size is a multiple of the subgroup size the host plans for (Caps::subgroup_size: 32 on NVIDIA, 64 on
// RADV, 8 on lavapipe), which these kernels are built to run at (they use subgroup arithmetic, so the backend requires
// full subgroups of that size).

#include "common.glsl"
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// "None yet" for a running maximum: no infinities are relied on.
#define LOWEST (-1e30)

float silu_f(float x) {
    return x / (1.0 + exp(-x));
}

float sigmoid_f(float x) {
    return 1.0 / (1.0 + exp(-x));
}

// The most subgroups a workgroup has: 1024 invocations of 8.
#define FUSED_MAX_SUBGROUPS 128
shared float fused_red[FUSED_MAX_SUBGROUPS];
shared uint fused_red_u[FUSED_MAX_SUBGROUPS];

// The sum of v over the workgroup. Every invocation must call it (it has barriers).
float group_sum(float v) {
    v = subgroupAdd(v);
    if (gl_NumSubgroups == 1) {
        return v;
    }
    // the last call's reads of fused_red are done before it is written again
    barrier();
    if (subgroupElect()) {
        fused_red[gl_SubgroupID] = v;
    }
    barrier();
    float r = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) {
        r += fused_red[i];
    }
    return r;
}

// The maximum of v over the workgroup, as group_sum.
float group_max(float v) {
    v = subgroupMax(v);
    if (gl_NumSubgroups == 1) {
        return v;
    }
    barrier();
    if (subgroupElect()) {
        fused_red[gl_SubgroupID] = v;
    }
    barrier();
    float r = fused_red[0];
    for (uint i = 1; i < gl_NumSubgroups; i++) {
        r = max(r, fused_red[i]);
    }
    return r;
}

// The least of v over the workgroup, as group_sum.
uint group_min_u(uint v) {
    v = subgroupMin(v);
    if (gl_NumSubgroups == 1) {
        return v;
    }
    barrier();
    if (subgroupElect()) {
        fused_red_u[gl_SubgroupID] = v;
    }
    barrier();
    uint r = fused_red_u[0];
    for (uint i = 1; i < gl_NumSubgroups; i++) {
        r = min(r, fused_red_u[i]);
    }
    return r;
}

// sin and cos of `a` radians within an ulp or two, for the angles of a long context's positions (to about 4e5), where a
// device's own sin and cos lose most of their bits (Vulkan bounds their error only on [-pi, pi]). `a` is reduced by
// multiples of 2 pi in three parts (Cody and Waite): k * C1 and k * C2 are exact below 2^16 multiples, as is the first
// subtraction, and the second where k is large. Then by multiples of pi / 2 to [-pi / 4, pi / 4], and Cephes' sinf and
// cosf polynomials there. Its range: past 2^16 multiples of 2 pi (about 4.1e5 radians, a position of 4.1e5 at the
// fastest frequency, 1) k * C1 is no longer exact and the error grows with the angle; a context of 256k is within it.
void sincos_precise(float a, out float s, out float c) {
    const float k = floor(a * 0.15915494309189535 + 0.5);
    const float C1 = 6.28125;
    const float C2 = 0.00193023681640625; // 253 / 2^17
    const float C3 = 5.0703631802269253e-06;
    // `precise`: the steps in this order, neither reassociated nor fused (which would undo the reduction)
    precise const float r = ((a - k * C1) - k * C2) - k * C3;
    const float q = floor(r * 0.63661977236758134 + 0.5);
    precise const float y = (r - q * 1.5703125) - q * 4.8382679489659752e-4;
    const float z = y * y;
    const float sn = y + y * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4));
    const float cs = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5));
    const int quadrant = int(q) & 3;
    if (quadrant == 0) {
        s = sn;
        c = cs;
    } else if (quadrant == 1) {
        s = cs;
        c = -sn;
    } else if (quadrant == 2) {
        s = -sn;
        c = -cs;
    } else {
        s = -cs;
        c = sn;
    }
}

// A float's bits as an unsigned key in the floats' total order.
uint sort_key(uint u) {
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
