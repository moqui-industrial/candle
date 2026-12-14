#include <metal_stdlib>
using namespace metal;

// Utils
METAL_FUNC uint get_strided_index(
    uint idx,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides
) {
    uint strided_i = 0;
    for (uint d = 0; d < num_dims; d++) {
        uint dim_idx = num_dims - 1 - d;
        strided_i += (idx % dims[dim_idx]) * strides[dim_idx];
        idx /= dims[dim_idx];
    }
    return strided_i;
}

template<uint Y>
constexpr uint div_ceil(uint x) {
    return x / Y + (x % Y > 0);
}

template<uint X, uint Y>
constexpr uint div_ceil() {
    return X / Y + (X % Y > 0);
}

template<typename T>
constexpr uint work_per_thread() {
    return div_ceil<8, sizeof(T)>();
}

// Kernels
template <
    typename T,
    typename U,
    typename IR = T,
    int W = work_per_thread<T>()
>
[[kernel]] void cast_kernel(
    constant size_t &dim,
    device const T* input,
    device U* output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = static_cast<U>(static_cast<IR>(input[i]));
    }
}

template <typename T, typename U, typename IR = T>
[[kernel]] void cast_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant const T *input,
    device U *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    output[tid] = static_cast<U>(
        static_cast<IR>(input[get_strided_index(tid, num_dims, dims, strides)])
    );
}

// To an integer as the CPU casts (Rust's `as`): truncated, saturated at the type's bounds, 0 for NaN. The NaN test reads
// the bits, since the fast math mode takes it that there is none.
template <typename U>
METAL_FUNC U saturate_to(float x) {
    if ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) return U(0);
    // The first value past the maximum (a power of two, exact at f32) and the minimum (0 or minus a power of two).
    constexpr float past = 2.0f * float(uint64_t(1) << (8 * sizeof(U) - (U(-1) < U(0) ? 2 : 1)));
    constexpr float low = U(-1) < U(0) ? -past : 0.0f;
    if (x >= past) return numeric_limits<U>::max();
    if (x <= low) return numeric_limits<U>::min();
    return static_cast<U>(x);
}

template <typename T, typename U, int W = work_per_thread<T>()>
[[kernel]] void cast_saturating(
    constant size_t &dim,
    device const T* input,
    device U* output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = saturate_to<U>(static_cast<float>(input[i]));
    }
}

template <typename T, typename U>
[[kernel]] void cast_saturating_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    device const T *input,
    device U *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    output[tid] = saturate_to<U>(static_cast<float>(input[get_strided_index(tid, num_dims, dims, strides)]));
}

// Macros to help initialize kernels
#define init_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define init_cast(tname, t, uname, u)                                           \
    init_kernel("cast_" #tname "_" #uname, cast_kernel, t, u)                   \
    init_kernel("cast_" #tname "_" #uname "_strided", cast_kernel_strided, t, u)

#define init_cast_saturating(tname, t, uname, u)                                    \
    init_kernel("cast_" #tname "_" #uname, cast_saturating, t, u)                   \
    init_kernel("cast_" #tname "_" #uname "_strided", cast_saturating_strided, t, u)

#if defined(__HAVE_BFLOAT__)
#define init_cast_floats(tname, t)      \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)      \
    init_cast(tname, t, bf16, bfloat)
#else
#define init_cast_floats(tname, t)      \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)
#endif

// From a float: to the floats, and to the integers saturating.
#define init_cast_from_float(tname, t)             \
    init_cast_floats(tname, t)                     \
    init_cast_saturating(tname, t, i64, int64_t)   \
    init_cast_saturating(tname, t, i32, int32_t)   \
    init_cast_saturating(tname, t, i16, int16_t)   \
    init_cast_saturating(tname, t, u32, uint32_t)  \
    init_cast_saturating(tname, t, u8, uint8_t)

// From an integer: to the floats, and to the integers wrapping, as the CPU's.
#define init_cast_from_int(tname, t)    \
    init_cast_floats(tname, t)          \
    init_cast(tname, t, i64, int64_t)   \
    init_cast(tname, t, i32, int32_t)   \
    init_cast(tname, t, i16, int16_t)   \
    init_cast(tname, t, u32, uint32_t)  \
    init_cast(tname, t, u8, uint8_t)

init_cast_from_float(f32, float);
init_cast_from_float(f16, half);
#if defined(__HAVE_BFLOAT__)
init_cast_from_float(bf16, bfloat);
#endif
init_cast_from_int(i64, int64_t);
init_cast_from_int(i32, int32_t);
init_cast_from_int(i16, int16_t);
init_cast_from_int(u32, uint32_t);
init_cast_from_int(u8, uint8_t);
