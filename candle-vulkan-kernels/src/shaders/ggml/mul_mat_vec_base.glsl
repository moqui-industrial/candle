// From ggml-vulkan's vulkan-shaders/mul_mat_vec_base.glsl and mul_mat_vec_iface.glsl (llama.cpp e43fe3b, MIT; see
// LICENSE-ggml), adapted for candle:
// - the bindings are A (the blocks), B (the f32 vector or vectors), for the experts' form the ids, and D (the f32
//   output) last: ggml's fused bias and scale operands (and its fusion flags) are left out, but for its residual's
//   add (FUSE_ADD, a binding before D);
// - B starts at `b_off` elements into its buffer (a multiple of 4, as its vec4 loads need);
// - with MUL_MAT_ID, workgroup y is (token, slot) over every token at once, where ggml dispatches once a token: the
//   slot is y % nei0 and the token y / nei0; an id of n_experts or more gives a row of zeros (where ggml's -1 does).

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

#include "types.glsl"

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
#if defined(A_TYPEV4)
layout (binding = 0) readonly buffer AV4 {A_TYPEV4 data_a_v4[];};
#endif
#if defined(A_TYPE_PACKED16)
layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32[];};
#endif
#if defined(A_TYPE_PACKED64)
layout (binding = 0) readonly buffer A_PACKED64 {A_TYPE_PACKED64 data_a_packed64[];};
#endif

layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
#ifdef B_TYPEV2
layout (binding = 1) readonly buffer BV2 {B_TYPEV2 data_b_v2[];};
#endif
#ifdef B_TYPEV4
layout (binding = 1) readonly buffer BV4 {B_TYPEV4 data_b_v4[];};
#endif

// The output is the last binding, as candle's kernels have it.
#ifdef MUL_MAT_ID
layout (binding = 2) readonly buffer IDS {uint data_ids[];};
layout (binding = 3) writeonly buffer D {D_TYPE data_d[];};
#elif defined(FUSE_ADD)
// With FUSE_ADD, D = A B + R: R (a residual, laid out as D, from `r_off`) is added as the result is stored (ggml's
// MUL_MAT_ADD fusion).
layout (binding = 2) readonly buffer R {D_TYPE data_r[];};
layout (binding = 3) writeonly buffer D {D_TYPE data_d[];};
#else
layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};
#endif

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint b_off;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint nbi1;
    uint n_experts;
    uint ids_off;
    uint base_work_group_y;
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#ifdef FUSE_ADD
    uint r_off;
#endif
#endif
} p;

#ifdef FUSE_ADD
#define STORE_D(i, v) data_d[i] = D_TYPE(v) + data_r[p.r_off + (i)]
#else
#define STORE_D(i, v) data_d[i] = D_TYPE(v)
#endif

#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id out of range skips the slot, the result row is zeroed
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef MUL_MAT_ID
    const uint yid = gl_WorkGroupID.y + p.base_work_group_y;
    const uint expert_i0 = yid % p.nei0;
    const uint expert_i1 = yid / p.nei0;
#else
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;
#endif

#ifndef MUL_MAT_ID
    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#else
    const uint expert = data_ids[p.ids_off + expert_i0 + expert_i1 * p.nbi1];
    expert_skip = expert >= p.n_experts;
    expert_id   = expert_skip ? 0 : expert; // clamp, so that the offsets below stay in range
#endif

    a_offset =
#ifdef MUL_MAT_ID
            expert_id * (p.batch_stride_a / QUANT_K);
#else
            batch_idx_a * (p.batch_stride_a / QUANT_K);
#endif
    b_offset = p.b_off +
#ifdef MUL_MAT_ID
            (expert_i0 % p.ne11) * p.stride_b + expert_i1 * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b;
#endif
    d_offset =
#ifdef MUL_MAT_ID
            expert_i0 * p.stride_d + expert_i1 * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d;
#endif
}

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#ifdef MUL_MAT_ID
#define SKIP_EXPERT(v) if (expert_skip) { v = FLOAT_TYPE(0); }
#else
#define SKIP_EXPERT(v)
#endif

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                SKIP_EXPERT(temp[j][n])
                STORE_D(j*p.batch_stride_d + d_offset + first_row + n, temp[j][n]);
            }
        }
    }
}
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                temp[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    temp[j][n] += tmpsh[j][n][s];
                }
                SKIP_EXPERT(temp[j][n])
                STORE_D(j*p.batch_stride_d + d_offset + first_row + n, temp[j][n]);
            }
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                SKIP_EXPERT(tmpsh[j][n][0])
                STORE_D(j*p.batch_stride_d + d_offset + first_row + n, tmpsh[j][n][0]);
            }
        }
    }
#endif
}
#endif
