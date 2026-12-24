// The i-quants on CUDA: IQ4_NL, IQ4_XS, and ggml's grid quantizations below 4 bits (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS,
// IQ2_XXS, IQ1_M), as Qwen4's 3 bit GGUFs have them. Each type gets:
// - the matrix-vector product of 1 to 8 rows of Q8_1 activations (mmvq_gguf.cu's form, for fast_mmvq.rs);
// - the indexed product over stacked experts (quantized.cu's indexed_moe_forward form, a decode step's experts);
// - dequantization to f32 and f16.
// The dot products and the dequantization are llama.cpp's (ggml-cuda's vecdotq.cuh, as vendored in
// mmq_gguf/mmq_vecdotq.cuh, and dequantize.cuh), MIT. The tiled products of many rows (MMQ) are the
// mmq_instance_iq*.cu files.

#include "mmq_gguf/mmq_common.cuh"
#include "mmq_gguf/mmq_vecdotq.cuh"

// ---------------------------------------------------------------------------------------------------------------------
// Each type's block size, its ints of quants a block, and how many of them a thread takes at once.

template <ggml_type type> struct iq_mmvq;

#define IQ_MMVQ_TRAITS(TYPE, BLOCK, VDR, VEC_DOT)                                                                           \
    template <> struct iq_mmvq<TYPE> {                                                                                 \
        static constexpr int qk  = ggml_cuda_type_traits<TYPE>::qk;                                                    \
        static constexpr int qi  = ggml_cuda_type_traits<TYPE>::qi;                                                    \
        static constexpr int vdr = VDR;                                                                                \
        static constexpr size_t bytes = sizeof(BLOCK);                                                                 \
        static __device__ __forceinline__ float vec_dot(const void * vx, const block_q8_1 * y, const int & kbx,       \
                                                        const int & iqs) {                                             \
            return VEC_DOT(vx, y, kbx, iqs);                                                                           \
        }                                                                                                              \
    };

IQ_MMVQ_TRAITS(GGML_TYPE_IQ2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ2_XS,  block_iq2_xs,  VDR_IQ2_XS_Q8_1_MMVQ,  vec_dot_iq2_xs_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ2_S,   block_iq2_s,   VDR_IQ2_S_Q8_1_MMVQ,   vec_dot_iq2_s_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ3_S,   block_iq3_s,   VDR_IQ3_S_Q8_1_MMVQ,   vec_dot_iq3_s_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ1_M,   block_iq1_m,   VDR_IQ1_M_Q8_1_MMVQ,   vec_dot_iq1_m_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ4_NL,  block_iq4_nl,  VDR_IQ4_NL_Q8_1_MMVQ,  vec_dot_iq4_nl_q8_1)
IQ_MMVQ_TRAITS(GGML_TYPE_IQ4_XS,  block_iq4_xs,  VDR_IQ4_XS_Q8_1_MMVQ,  vec_dot_iq4_xs_q8_1)

template <typename T> static __device__ __forceinline__ T iq_cast(float x);
template <> __device__ __forceinline__ float iq_cast<float>(float x) { return x; }
template <> __device__ __forceinline__ half iq_cast<half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 iq_cast<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// ---------------------------------------------------------------------------------------------------------------------
// The matrix-vector product: `ncols_dst` columns of Q8_1 activations, `stride_col_y` blocks apart, against each of
// `nrows_x` rows of `ncols_x` weights. mmvq_gguf.cu's mmvq_core_impl over llama.cpp's four-argument dot products.

static constexpr __device__ int iq_mmvq_nwarps(int ncols_dst) { return ncols_dst <= 4 ? 4 : 2; }
static constexpr __device__ int iq_mmvq_rows(int ncols_dst) { return ncols_dst == 1 ? 1 : 2; }

template <ggml_type type, typename dst_t, int ncols_dst>
static __global__ void iq_mmvq_kernel(const void * __restrict__ vx, const block_q8_1 * __restrict__ y,
                                      dst_t * __restrict__ dst, const int ncols_x, const int nrows_x,
                                      const int stride_col_y, const int stride_col_dst) {
    using t = iq_mmvq<type>;
    constexpr int nwarps = iq_mmvq_nwarps(ncols_dst);
    constexpr int rows_per_block = iq_mmvq_rows(ncols_dst);

    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int row0 = rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / t::qk;
    constexpr int blocks_per_iter = t::vdr * nwarps * WARP_SIZE / t::qi;

    float tmp[ncols_dst][rows_per_block] = {{0.0f}};

    for (int kbx = tid / (t::qi / t::vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (t::qk / QK8_1);
        const int kqs = t::vdr * (tid % (t::qi / t::vdr));
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                // The last block's second row may be past the end: it reads row 0 instead, and is not stored.
                const int row = min(row0 + i, nrows_x - 1);
                tmp[j][i] += t::vec_dot(vx, &y[j * stride_col_y + kby], row * blocks_per_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst][rows_per_block][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum(tmp[j][i]);
        }
        if (threadIdx.x < rows_per_block && row0 + (int) threadIdx.x < nrows_x) {
            dst[j * stride_col_dst + row0 + threadIdx.x] = iq_cast<dst_t>(tmp[j][threadIdx.x]);
        }
    }
}

template <ggml_type type, typename dst_t>
static void iq_mmvq_launch(const void * vx, const void * vy, void * dst, int ncols_x, int nrows_x, int stride_col_y,
                           int stride_col_dst, int b_size, void * stream) {
    const int rows = b_size <= 1 ? 1 : 2;
    const dim3 grid((nrows_x + rows - 1) / rows, 1, 1);
    const dim3 block(WARP_SIZE, b_size <= 4 ? 4 : 2, 1);
    cudaStream_t s = (cudaStream_t) stream;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    dst_t * d = (dst_t *) dst;
    switch (b_size) {
#define IQ_MMVQ_CASE(N)                                                                                                \
    case N:                                                                                                            \
        iq_mmvq_kernel<type, dst_t, N><<<grid, block, 0, s>>>(vx, y, d, ncols_x, nrows_x, stride_col_y,              \
                                                             stride_col_dst);                                          \
        break;
        IQ_MMVQ_CASE(1) IQ_MMVQ_CASE(2) IQ_MMVQ_CASE(3) IQ_MMVQ_CASE(4)
        IQ_MMVQ_CASE(5) IQ_MMVQ_CASE(6) IQ_MMVQ_CASE(7) IQ_MMVQ_CASE(8)
#undef IQ_MMVQ_CASE
    default:
        break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The indexed product over stacked experts `(experts, n, k)`: for each (token, choice) `task`, the chosen expert's `n`
// rows against the token's Q8_1 row (`input_dim1` 1) or the choice's own (`input_dim1` topk). Grid (n, batch, topk).
// The ids are the device's own, so they are checked here: one that names no expert gives a row of zeros.

template <ggml_type type>
static __global__ void iq_indexed_moe_kernel(const void * __restrict__ all_weights, const void * __restrict__ all_inputs,
                                             const unsigned int * __restrict__ indices, float * __restrict__ all_outputs,
                                             const int experts, const int n, const int k, const int k_padded,
                                             const int input_dim1) {
    using t = iq_mmvq<type>;
    constexpr int nwarps = 4;
    const int batch = blockIdx.y;
    const int task = batch * gridDim.z + blockIdx.z;
    const int input_idx = input_dim1 == 1 ? batch : task;
    const int row = blockIdx.x;
    if (row >= n) {
        return;
    }
    const unsigned int expert = indices[task];
    if (expert >= (unsigned int) experts) {
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            all_outputs[(size_t) task * n + row] = 0.0f;
        }
        return;
    }
    const int blocks_per_row_x = k / t::qk;
    const size_t expert_bytes = (size_t) n * blocks_per_row_x * t::bytes;
    const char * w = (const char *) all_weights + expert * expert_bytes;
    const block_q8_1 * x = (const block_q8_1 *) all_inputs + (size_t) input_idx * (k_padded / QK8_1);

    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = t::vdr * nwarps * WARP_SIZE / t::qi;
    float tmp = 0.0f;
    for (int kbx = tid / (t::qi / t::vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (t::qk / QK8_1);
        const int kqs = t::vdr * (tid % (t::qi / t::vdr));
        tmp += t::vec_dot(w, &x[kby], row * blocks_per_row_x + kbx, kqs);
    }

    __shared__ float tmp_shared[nwarps - 1][WARP_SIZE];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        for (int l = 0; l < nwarps - 1; ++l) {
            tmp += tmp_shared[l][threadIdx.x];
        }
        tmp = warp_reduce_sum(tmp);
        if (threadIdx.x == 0) {
            all_outputs[(size_t) task * n + row] = tmp;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Dequantization: llama.cpp's dequantize.cuh, 32 threads a super-block of 256 values (IQ4_NL: of 8 blocks of 32).

template <typename dst_t> static __device__ void deq_iq2_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq2_xxs * x = (const block_iq2_xxs *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint16_t * q2 = x[ibs].qs + 4 * ib;
    const uint8_t * aux8 = (const uint8_t *) q2;
    const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) {
        y[j] = iq_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template <typename dst_t> static __device__ void deq_iq2_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq2_xs * x = (const block_iq2_xs *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint16_t * q2 = x[ibs].qs + 4 * ib;
    const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) {
        y[j] = iq_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template <typename dst_t> static __device__ void deq_iq2_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq2_s * x = (const block_iq2_s *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint8_t * grid =
        (const uint8_t *) (iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j) {
        y[j] = iq_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template <typename dst_t> static __device__ void deq_iq3_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq3_xxs * x = (const block_iq3_xxs *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint8_t * q3 = x[ibs].qs + 8 * ib;
    const uint16_t * gas = (const uint16_t *) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint8_t * grid1 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t * grid2 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = iq_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = iq_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}

template <typename dst_t> static __device__ void deq_iq3_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq3_s * x = (const block_iq3_s *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint8_t * qs = x[ibs].qs + 8 * ib;
    const uint8_t * grid1 = (const uint8_t *) (iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t * grid2 = (const uint8_t *) (iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = iq_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = iq_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}

template <typename dst_t> static __device__ void deq_iq1_m(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq1_m * x = (const block_iq1_m *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 8 * il;
    const uint16_t * sc = (const uint16_t *) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t * q = (const int8_t *) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = iq_cast<dst_t>(d * (q[j] + delta));
    }
}

template <typename dst_t> static __device__ void deq_iq4_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq4_xs * x = (const block_iq4_xs *) vx;
    const int il = tid / 8, ib = tid % 8;
    dst_t * y = yy + 32 * ib + 4 * il;
    const uint8_t * q4 = x[ibs].qs + 16 * ib + 4 * il;
    const float d = (float) x[ibs].d *
                    ((((x[ibs].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[ibs].scales_h >> 2 * ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = iq_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = iq_cast<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}

#define IQ_DEQ_KERNEL(NAME)                                                                                            \
    template <typename dst_t> static __global__ void NAME##_kernel(const void * __restrict__ vx, dst_t * __restrict__ y) { \
        const int64_t i = blockIdx.x;                                                                                  \
        NAME(vx, i, y + i * QK_K, threadIdx.x);                                                                        \
    }
IQ_DEQ_KERNEL(deq_iq2_xxs)
IQ_DEQ_KERNEL(deq_iq2_xs)
IQ_DEQ_KERNEL(deq_iq2_s)
IQ_DEQ_KERNEL(deq_iq3_xxs)
IQ_DEQ_KERNEL(deq_iq3_s)
IQ_DEQ_KERNEL(deq_iq1_m)
IQ_DEQ_KERNEL(deq_iq4_xs)

// IQ4_NL: blocks of 32, a thread a block's 32 values, so a tensor need not be whole super-blocks.
template <typename dst_t>
static __global__ void deq_iq4_nl_kernel(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t nb32) {
    const int64_t ib = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb32) {
        return;
    }
    const block_iq4_nl * x = (const block_iq4_nl *) vx + ib;
    const float d = (float) x->d;
    dst_t * out = y + ib * QK4_NL;
    for (int j = 0; j < QK4_NL / 2; ++j) {
        out[j] = iq_cast<dst_t>(d * kvalues_iq4nl[x->qs[j] & 0xf]);
        out[j + QK4_NL / 2] = iq_cast<dst_t>(d * kvalues_iq4nl[x->qs[j] >> 4]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The host's entry points (candle-kernels/src/ffi.rs).

#define IQ_ENTRIES(TAG, TYPE, DEQ)                                                                                     \
    extern "C" void launch_mmvq_gguf_##TAG##_bf16_plain(const void * vx, const void * vy, void * dst, int ncols_x,    \
                                                        int nrows_x, int stride_col_y, int stride_col_dst, int b_size, \
                                                        void * stream) {                                               \
        iq_mmvq_launch<TYPE, __nv_bfloat16>(vx, vy, dst, ncols_x, nrows_x, stride_col_y, stride_col_dst, b_size,      \
                                            stream);                                                                   \
    }                                                                                                                  \
    extern "C" void launch_mmvq_gguf_##TAG##_f16_plain(const void * vx, const void * vy, void * dst, int ncols_x,     \
                                                       int nrows_x, int stride_col_y, int stride_col_dst, int b_size,  \
                                                       void * stream) {                                                \
        iq_mmvq_launch<TYPE, half>(vx, vy, dst, ncols_x, nrows_x, stride_col_y, stride_col_dst, b_size, stream);      \
    }                                                                                                                  \
    extern "C" void launch_mmvq_gguf_##TAG##_f32_plain(const void * vx, const void * vy, void * dst, int ncols_x,     \
                                                       int nrows_x, int stride_col_y, int stride_col_dst, int b_size,  \
                                                       void * stream) {                                                \
        iq_mmvq_launch<TYPE, float>(vx, vy, dst, ncols_x, nrows_x, stride_col_y, stride_col_dst, b_size, stream);     \
    }                                                                                                                  \
    extern "C" void launch_indexed_moe_##TAG##_q8_1(const void * weights, const void * inputs,                        \
                                                    const unsigned int * ids, float * out, int experts, int n, int k,  \
                                                    int batch, int topk, int k_padded, int input_dim1, void * stream) { \
        const dim3 grid(n, batch, topk);                                                                               \
        const dim3 block(WARP_SIZE, 4, 1);                                                                             \
        iq_indexed_moe_kernel<TYPE><<<grid, block, 0, (cudaStream_t) stream>>>(weights, inputs, ids, out, experts, n,  \
                                                                               k, k_padded, input_dim1);               \
    }                                                                                                                  \
    extern "C" void launch_dequantize_##TAG##_f32(const void * vx, void * y, int64_t elems, void * stream) {          \
        launch_deq_##DEQ<float>(vx, (float *) y, elems, (cudaStream_t) stream);                                        \
    }                                                                                                                  \
    extern "C" void launch_dequantize_##TAG##_f16(const void * vx, void * y, int64_t elems, void * stream) {          \
        launch_deq_##DEQ<half>(vx, (half *) y, elems, (cudaStream_t) stream);                                          \
    }

#define IQ_DEQ_LAUNCH(NAME)                                                                                            \
    template <typename dst_t> static void launch_deq_##NAME(const void * vx, dst_t * y, int64_t elems, cudaStream_t s) { \
        NAME##_kernel<dst_t><<<elems / QK_K, 32, 0, s>>>(vx, y);                                                       \
    }
IQ_DEQ_LAUNCH(deq_iq2_xxs)
IQ_DEQ_LAUNCH(deq_iq2_xs)
IQ_DEQ_LAUNCH(deq_iq2_s)
IQ_DEQ_LAUNCH(deq_iq3_xxs)
IQ_DEQ_LAUNCH(deq_iq3_s)
IQ_DEQ_LAUNCH(deq_iq1_m)
IQ_DEQ_LAUNCH(deq_iq4_xs)
template <typename dst_t> static void launch_deq_deq_iq4_nl(const void * vx, dst_t * y, int64_t elems, cudaStream_t s) {
    const int64_t nb32 = elems / QK4_NL;
    deq_iq4_nl_kernel<dst_t><<<(nb32 + 127) / 128, 128, 0, s>>>(vx, y, nb32);
}

IQ_ENTRIES(iq2_xxs, GGML_TYPE_IQ2_XXS, deq_iq2_xxs)
IQ_ENTRIES(iq2_xs,  GGML_TYPE_IQ2_XS,  deq_iq2_xs)
IQ_ENTRIES(iq2_s,   GGML_TYPE_IQ2_S,   deq_iq2_s)
IQ_ENTRIES(iq3_xxs, GGML_TYPE_IQ3_XXS, deq_iq3_xxs)
IQ_ENTRIES(iq3_s,   GGML_TYPE_IQ3_S,   deq_iq3_s)
IQ_ENTRIES(iq1_m,   GGML_TYPE_IQ1_M,   deq_iq1_m)
IQ_ENTRIES(iq4_nl,  GGML_TYPE_IQ4_NL,  deq_iq4_nl)
IQ_ENTRIES(iq4_xs,  GGML_TYPE_IQ4_XS,  deq_iq4_xs)
