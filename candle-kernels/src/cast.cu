#include "cuda_utils.cuh"
#include<stdint.h>

// A float to a narrow integer as Rust's `as` does, and so candle's CPU: NaN to 0, clamped to the integer's range,
// truncated toward zero. A plain conversion converts to a 32-bit integer and stores its low bits, so 40000.0 as i16 was
// -25536 and 300.0 as u8 was 44.
__device__ __forceinline__ int16_t sat_i16(float v) {
    return isnan(v) ? int16_t(0) : static_cast<int16_t>(fminf(fmaxf(v, -32768.0f), 32767.0f));
}
__device__ __forceinline__ int16_t sat_i16(double v) {
    return isnan(v) ? int16_t(0) : static_cast<int16_t>(fmin(fmax(v, -32768.0), 32767.0));
}
__device__ __forceinline__ uint8_t sat_u8(float v) {
    return isnan(v) ? uint8_t(0) : static_cast<uint8_t>(fminf(fmaxf(v, 0.0f), 255.0f));
}
__device__ __forceinline__ uint8_t sat_u8(double v) {
    return isnan(v) ? uint8_t(0) : static_cast<uint8_t>(fmin(fmax(v, 0.0), 255.0));
}

// cvt saturates a float to i32, u32 and i64 itself, but NaN is not always 0 there (f64 to i32 and f32 to i64 give the
// integer's minimum), where Rust's `as` gives 0.
template <typename T, typename F>
__device__ __forceinline__ T nan_to_zero(F v) { return isnan(v) ? T(0) : static_cast<T>(v); }

// Stores `x` into `dst` as a cast does: a plain conversion, but saturating for a float to an integer (overloads, which
// are chosen over the template for an exact match).
template <typename S, typename T>
__device__ __forceinline__ void cast_store(T &dst, S x) { dst = static_cast<T>(x); }
__device__ __forceinline__ void cast_store(int16_t &dst, float x) { dst = sat_i16(x); }
__device__ __forceinline__ void cast_store(int16_t &dst, double x) { dst = sat_i16(x); }
__device__ __forceinline__ void cast_store(int16_t &dst, __half x) { dst = sat_i16(__half2float(x)); }
__device__ __forceinline__ void cast_store(int16_t &dst, __nv_bfloat16 x) { dst = sat_i16(__bfloat162float(x)); }
__device__ __forceinline__ void cast_store(int32_t &dst, float x) { dst = nan_to_zero<int32_t>(x); }
__device__ __forceinline__ void cast_store(int32_t &dst, double x) { dst = nan_to_zero<int32_t>(x); }
__device__ __forceinline__ void cast_store(int32_t &dst, __half x) { dst = nan_to_zero<int32_t>(__half2float(x)); }
__device__ __forceinline__ void cast_store(int32_t &dst, __nv_bfloat16 x) { dst = nan_to_zero<int32_t>(__bfloat162float(x)); }
__device__ __forceinline__ void cast_store(uint32_t &dst, float x) { dst = nan_to_zero<uint32_t>(x); }
__device__ __forceinline__ void cast_store(uint32_t &dst, double x) { dst = nan_to_zero<uint32_t>(x); }
__device__ __forceinline__ void cast_store(uint32_t &dst, __half x) { dst = nan_to_zero<uint32_t>(__half2float(x)); }
__device__ __forceinline__ void cast_store(uint32_t &dst, __nv_bfloat16 x) { dst = nan_to_zero<uint32_t>(__bfloat162float(x)); }
__device__ __forceinline__ void cast_store(int64_t &dst, float x) { dst = nan_to_zero<int64_t>(x); }
__device__ __forceinline__ void cast_store(int64_t &dst, double x) { dst = nan_to_zero<int64_t>(x); }
__device__ __forceinline__ void cast_store(int64_t &dst, __half x) { dst = nan_to_zero<int64_t>(__half2float(x)); }
__device__ __forceinline__ void cast_store(int64_t &dst, __nv_bfloat16 x) { dst = nan_to_zero<int64_t>(__bfloat162float(x)); }
__device__ __forceinline__ void cast_store(uint8_t &dst, float x) { dst = sat_u8(x); }
__device__ __forceinline__ void cast_store(uint8_t &dst, double x) { dst = sat_u8(x); }
__device__ __forceinline__ void cast_store(uint8_t &dst, __half x) { dst = sat_u8(__half2float(x)); }
__device__ __forceinline__ void cast_store(uint8_t &dst, __nv_bfloat16 x) { dst = sat_u8(__bfloat162float(x)); }

template <typename S, typename T>
__device__ void cast_(
    const size_t numel,
    const size_t num_dims,
    const size_t *info,
    const S *inp,
    T *out
) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            cast_store(out[i], inp[i]);
        }
    }
    else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            cast_store(out[i], inp[strided_i]);
        }
    }
}

#define F8E4M3_TO_FLOAT(x) __half2float(__nv_cvt_fp8_to_halfraw(x.__x, __NV_E4M3))

template <typename T>
__device__ void cast_fp8_(
    const size_t numel,
    const size_t num_dims,
    const size_t *info,
    const __nv_fp8_e4m3 *inp,
    T *out
) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            cast_store(out[i], F8E4M3_TO_FLOAT(inp[i]));
        }
    }
    else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            cast_store(out[i], F8E4M3_TO_FLOAT(inp[strided_i]));
        }
    }
}
template <typename S>
__device__ void cast_fp8_into_(
    const size_t numel,
    const size_t num_dims,
    const size_t *info,
    const S *inp,
    __nv_fp8_e4m3 *out
) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            out[i] = __nv_fp8_e4m3((float)inp[i]);
        }
    }
    else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            out[i] = __nv_fp8_e4m3((float)inp[strided_i]);
        }
    }
}

template <typename S, typename T, typename I>
__device__ void cast_through(
    const size_t numel,
    const size_t num_dims,
    const size_t *info,
    const S *inp,
    T *out
) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            cast_store(out[i], static_cast<I>(inp[i]));
        }
    }
    else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            cast_store(out[i], static_cast<I>(inp[strided_i]));
        }
    }
}


#define CAST_OP(SRC_TYPENAME, DST_TYPENAME, FN_NAME) \
extern "C" __global__ void FN_NAME( \
    const size_t numel, \
    const size_t num_dims, \
    const size_t *info, \
    const SRC_TYPENAME *inp, \
    DST_TYPENAME *out \
) { \
    cast_<SRC_TYPENAME, DST_TYPENAME>(numel, num_dims, info, inp, out); \
} \


#define CAST_OP_FP8(SRC_TYPENAME, DST_TYPENAME, FN_NAME) \
extern "C" __global__ void FN_NAME( \
    const size_t numel, \
    const size_t num_dims, \
    const size_t *info, \
    const SRC_TYPENAME *inp, \
    DST_TYPENAME *out \
) { \
    cast_fp8_<DST_TYPENAME>(numel, num_dims, info, inp, out); \
} \


#define CAST_OP_FP8_INTO(SRC_TYPENAME, DST_TYPENAME, FN_NAME) \
extern "C" __global__ void FN_NAME( \
    const size_t numel, \
    const size_t num_dims, \
    const size_t *info, \
    const SRC_TYPENAME *inp, \
    DST_TYPENAME *out \
) { \
    cast_fp8_into_<SRC_TYPENAME>(numel, num_dims, info, inp, out); \
} \

#define CAST_THROUGH_OP(SRC_TYPENAME, DST_TYPENAME, INT_TYPENAME, FN_NAME) \
extern "C" __global__ void FN_NAME( \
    const size_t numel, \
    const size_t num_dims, \
    const size_t *info, \
    const SRC_TYPENAME *inp, \
    DST_TYPENAME *out \
) { \
    cast_through<SRC_TYPENAME, DST_TYPENAME, INT_TYPENAME>(numel, num_dims, info, inp, out); \
} \

#if __CUDA_ARCH__ >= 800
CAST_OP(__nv_bfloat16, __nv_bfloat16, cast_bf16_bf16)
CAST_OP(__nv_fp8_e4m3, __nv_fp8_e4m3, cast_f8_e4m3_f8_e4m3)

// Vectorized bf16->f32 cast: 8 bf16 elements per float4 load
extern "C" __global__ void cast_bf16_f32(
    const size_t numel, const size_t num_dims, const size_t *info,
    const __nv_bfloat16 *inp, float *out) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        if (numel >= 8 && is_aligned_16(inp)) {
            const size_t vec_numel = numel / 8;
            const float4 *inp4 = reinterpret_cast<const float4*>(inp);
            for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_numel; i += blockDim.x * gridDim.x) {
                float4 v = inp4[i];
                const __nv_bfloat16 *bp = reinterpret_cast<const __nv_bfloat16*>(&v);
                float *outp = out + i * 8;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    outp[j] = __bfloat162float(bp[j]);
                }
            }
            const size_t tail_start = vec_numel * 8;
            for (unsigned int i = tail_start + blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
                out[i] = __bfloat162float(inp[i]);
            }
        } else {
            for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
                out[i] = __bfloat162float(inp[i]);
            }
        }
    } else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            out[i] = __bfloat162float(inp[strided_i]);
        }
    }
}

// Vectorized f32->bf16 cast: 4 f32 elements per float4 load
extern "C" __global__ void cast_f32_bf16(
    const size_t numel, const size_t num_dims, const size_t *info,
    const float *inp, __nv_bfloat16 *out) {
    const size_t *dims = info;
    const size_t *strides = info + num_dims;
    if (info == nullptr || is_contiguous(num_dims, dims, strides)) {
        if (numel >= 4 && is_aligned_16(inp)) {
            const size_t vec_numel = numel / 4;
            const float4 *inp4 = reinterpret_cast<const float4*>(inp);
            for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_numel; i += blockDim.x * gridDim.x) {
                float4 v = inp4[i];
                __nv_bfloat16 *outp = out + i * 4;
                outp[0] = __float2bfloat16_rn(v.x);
                outp[1] = __float2bfloat16_rn(v.y);
                outp[2] = __float2bfloat16_rn(v.z);
                outp[3] = __float2bfloat16_rn(v.w);
            }
            const size_t tail_start = vec_numel * 4;
            for (unsigned int i = tail_start + blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
                out[i] = __float2bfloat16_rn(inp[i]);
            }
        } else {
            for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
                out[i] = __float2bfloat16_rn(inp[i]);
            }
        }
    } else {
        for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
            unsigned strided_i = get_strided_index(i, num_dims, dims, strides);
            out[i] = __float2bfloat16_rn(inp[strided_i]);
        }
    }
}

CAST_OP(__nv_bfloat16, int16_t, cast_bf16_i16)
CAST_OP(__nv_bfloat16, int32_t, cast_bf16_i32)
CAST_OP(__nv_bfloat16, uint32_t, cast_bf16_u32)
CAST_THROUGH_OP(__nv_bfloat16, int64_t, float, cast_bf16_i64)
CAST_OP(__nv_bfloat16, double,   cast_bf16_f64)
CAST_OP(uint8_t, __nv_bfloat16, cast_u8_bf16)
CAST_OP(uint32_t, __nv_bfloat16, cast_u32_bf16)
CAST_OP(int16_t, __nv_bfloat16, cast_i16_bf16)
CAST_OP(int32_t, __nv_bfloat16, cast_i32_bf16)
CAST_OP(double,   __nv_bfloat16, cast_f64_bf16)
CAST_THROUGH_OP(__nv_bfloat16, uint8_t, float, cast_bf16_u8)
CAST_THROUGH_OP(__nv_bfloat16, __half,   float, cast_bf16_f16)
CAST_THROUGH_OP(__half,   __nv_bfloat16, float, cast_f16_bf16)

CAST_OP_FP8(__nv_fp8_e4m3, float,    cast_f8_e4m3_f32)
CAST_OP_FP8_INTO(float,    __nv_fp8_e4m3, cast_f32_f8_e4m3)
CAST_OP_FP8(__nv_fp8_e4m3, uint8_t, cast_f8_e4m3_u8)
CAST_OP_FP8(__nv_fp8_e4m3, __half, cast_f8_e4m3_f16)
CAST_OP_FP8(__nv_fp8_e4m3, double,  cast_f8_e4m3_f64)
CAST_OP_FP8_INTO(__half,   __nv_fp8_e4m3, cast_f16_f8_e4m3)
CAST_OP_FP8_INTO(double,   __nv_fp8_e4m3, cast_f64_f8_e4m3)
CAST_OP_FP8_INTO(uint8_t,   __nv_fp8_e4m3, cast_u8_f8_e4m3)
CAST_OP_FP8_INTO(int16_t,   __nv_fp8_e4m3, cast_i16_f8_e4m3)
CAST_OP_FP8_INTO(int32_t,   __nv_fp8_e4m3, cast_i32_f8_e4m3)
CAST_OP_FP8(__nv_fp8_e4m3, int16_t, cast_f8_e4m3_i16)
CAST_OP_FP8(__nv_fp8_e4m3, int32_t, cast_f8_e4m3_i32)
CAST_OP_FP8(__nv_fp8_e4m3, __nv_bfloat16, cast_f8_e4m3_bf16)
CAST_OP_FP8_INTO(__nv_bfloat16, __nv_fp8_e4m3, cast_bf16_f8_e4m3)
#else
#include <cuda.h>
#if CUDA_VERSION >= 11000
CAST_THROUGH_OP(__nv_bfloat16, int16_t, float, cast_bf16_i16)
CAST_THROUGH_OP(__nv_bfloat16, int32_t, float, cast_bf16_i32)
CAST_THROUGH_OP(__nv_bfloat16, uint32_t, float, cast_bf16_u32)
CAST_THROUGH_OP(__nv_bfloat16, int64_t, float, cast_bf16_i64)
CAST_OP(__nv_bfloat16, float,    cast_bf16_f32)
CAST_OP(float,    __nv_bfloat16, cast_f32_bf16)
CAST_THROUGH_OP(__nv_bfloat16, uint8_t, float, cast_bf16_u8)
CAST_THROUGH_OP(__nv_bfloat16, __half,  float, cast_bf16_f16)
CAST_THROUGH_OP(__nv_bfloat16, double,  float, cast_bf16_f64)
CAST_THROUGH_OP(__half,   __nv_bfloat16, float, cast_f16_bf16)
CAST_THROUGH_OP(double,   __nv_bfloat16, float, cast_f64_bf16)
CAST_THROUGH_OP(uint8_t,   __nv_bfloat16, float, cast_u8_bf16)
CAST_THROUGH_OP(int16_t,   __nv_bfloat16, float, cast_i16_bf16)
CAST_THROUGH_OP(int32_t,   __nv_bfloat16, float, cast_i32_bf16)
CAST_THROUGH_OP(__nv_bfloat16, __nv_fp8_e4m3, float, cast_bf16_f8_e4m3)
#endif
#endif

#if __CUDA_ARCH__ >= 530
CAST_OP(__half, __half, cast_f16_f16)

CAST_THROUGH_OP(__half, int16_t,  float, cast_f16_i16)
CAST_THROUGH_OP(__half, int32_t,  float, cast_f16_i32)
CAST_THROUGH_OP(__half, int64_t,  float, cast_f16_i64)
CAST_THROUGH_OP(__half, uint8_t,  float, cast_f16_u8)
CAST_OP(__half, uint32_t, cast_f16_u32)
CAST_OP(__half, float,    cast_f16_f32)
CAST_OP(__half, double,   cast_f16_f64)
CAST_OP(uint8_t,  __half, cast_u8_f16 )
CAST_OP(uint32_t, __half, cast_u32_f16)
CAST_OP(int16_t,  __half, cast_i16_f16)
CAST_OP(int32_t,  __half, cast_i32_f16)
CAST_OP(float,    __half, cast_f32_f16)
CAST_OP(double,   __half, cast_f64_f16)
#endif

CAST_OP(uint32_t, uint32_t, cast_u32_u32)
CAST_OP(uint32_t, uint8_t,  cast_u32_u8 )
CAST_OP(uint32_t, int16_t,  cast_u32_i16 )
CAST_OP(uint32_t, int32_t,  cast_u32_i32 )
CAST_OP(uint32_t, int64_t,  cast_u32_i64 )
CAST_OP(uint32_t, float,    cast_u32_f32)
CAST_OP(uint32_t, double,   cast_u32_f64)

CAST_OP(uint8_t, uint32_t, cast_u8_u32)
CAST_OP(uint8_t, uint8_t,  cast_u8_u8 )
CAST_OP(uint8_t, int16_t,  cast_u8_i16 )
CAST_OP(uint8_t, int32_t,  cast_u8_i32 )
CAST_OP(uint8_t, int64_t,  cast_u8_i64 )
CAST_OP(uint8_t, float,    cast_u8_f32)
CAST_OP(uint8_t, double,   cast_u8_f64)

CAST_OP(int16_t, uint32_t, cast_i16_u32)
CAST_OP(int16_t, uint8_t,  cast_i16_u8 )
CAST_OP(int16_t, int16_t,  cast_i16_i16 )
CAST_OP(int16_t, int32_t,  cast_i16_i32 )
CAST_OP(int16_t, int64_t,  cast_i16_i64 )
CAST_OP(int16_t, float,    cast_i16_f32)
CAST_OP(int16_t, double,   cast_i16_f64)

CAST_OP(int32_t, uint32_t, cast_i32_u32)
CAST_OP(int32_t, uint8_t,  cast_i32_u8 )
CAST_OP(int32_t, int16_t,  cast_i32_i16 )
CAST_OP(int32_t, int32_t,  cast_i32_i32 )
CAST_OP(int32_t, int64_t,  cast_i32_i64 )
CAST_OP(int32_t, float,    cast_i32_f32)
CAST_OP(int32_t, double,   cast_i32_f64)

CAST_OP(int64_t, uint32_t, cast_i64_u32)
CAST_OP(int64_t, uint8_t,  cast_i64_u8 )
CAST_OP(int64_t, int16_t,  cast_i64_i16 )
CAST_OP(int64_t, int32_t,  cast_i64_i32 )
CAST_OP(int64_t, int64_t,  cast_i64_i64 )
CAST_OP(int64_t, float,    cast_i64_f32)
CAST_OP(int64_t, double,   cast_i64_f64)

CAST_OP(float, uint8_t,  cast_f32_u8 )
CAST_OP(float, uint32_t, cast_f32_u32)
CAST_OP(float, int16_t,  cast_f32_i16 )
CAST_OP(float, int32_t,  cast_f32_i32 )
CAST_OP(float, int64_t,  cast_f32_i64 )
CAST_OP(float, float,    cast_f32_f32)
CAST_OP(float, double,   cast_f32_f64)

CAST_OP(double, uint8_t,  cast_f64_u8 )
CAST_OP(double, uint32_t, cast_f64_u32)
CAST_OP(double, int16_t,  cast_f64_i16 )
CAST_OP(double, int32_t,  cast_f64_i32 )
CAST_OP(double, int64_t,  cast_f64_i64 )
CAST_OP(double, float,    cast_f64_f32)
CAST_OP(double, double,   cast_f64_f64)
