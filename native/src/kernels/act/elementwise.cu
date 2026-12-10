/*
 * Kernel: Elementwise SiLU, Row-Broadcast AddBias, and Sequence Concat/Slice
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:168-172, 222, 244
 *
 * Math:
 *   SiLU(x): out[i] = x[i] / (1 + exp(-x[i]))
 *   AddBias(x, b): out[r, c] = x[r, c] + b[c]
 *   ConcatSeq(a[S1, D], b[S2, D]): out[0..S1-1] = a, out[S1..S1+S2-1] = b
 *   SliceSeq(x[S, D], start, count): out[0..count-1] = x[start..start+count-1]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; math in FP32.
 * Determinism (N-03):
 *   100% deterministic elementwise kernels.
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cmath>

namespace mx::kernels {

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__global__ __launch_bounds__(256) void silu_kernel(const T* __restrict__ x, T* __restrict__ out, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = to_f32(x[idx]);
    out[idx] = from_f32<T>(v / (1.0f + expf(-v)));
}

template <typename T>
__global__ __launch_bounds__(256) void add_bias_kernel(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int rows,
    int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(cols));
    out[idx] = from_f32<T>(to_f32(x[idx]) + to_f32(bias[col]));
}

} // namespace

mx_status launch_silu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int64_t count) noexcept {
    if (count <= 0 || x == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_silu");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("act.silu");
    constexpr int kThreads = 256;
    const size_t n = static_cast<size_t>(count);
    const dim3 grid(static_cast<unsigned int>((n + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        silu_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(out), n);
    } else if (dtype == MX_DTYPE_BF16) {
        silu_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), n);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for silu");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "silu_kernel");
}

mx_status launch_add_bias(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* bias,
    void* out,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || x == nullptr || bias == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_add_bias");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("act.add_bias");
    constexpr int kThreads = 256;
    const size_t total = static_cast<size_t>(rows) * cols;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        add_bias_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<const float*>(bias), static_cast<float*>(out), rows, cols);
    } else if (dtype == MX_DTYPE_BF16) {
        add_bias_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(bias),
            static_cast<__nv_bfloat16*>(out), rows, cols);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for add_bias");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "add_bias_kernel");
}

} // namespace mx::kernels
