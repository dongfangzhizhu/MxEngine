/*
 * Kernel: Group-256 Fast Walsh-Hadamard Transform (ConvRot) & Row-Wise Int8 Dequant
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31, V-10, ADR-0001
 *
 * Math:
 *   1) FWHT-256 (orthogonal, symmetric):
 *      For each row and each 256-element block x[0..255]:
 *      8 butterfly stages (stride = 1, 2, 4, 8, 16, 32, 64, 128):
 *        (u, v) -> (u + v, u - v)
 *      Normalized by 1 / sqrt(256) = 1 / 16.0f.
 *      Property: FWHT256(FWHT256(x)) == x.
 *   2) Row-wise Int8 Dequant (K-15 reference path):
 *      out[r, c] = static_cast<float>(weight_i8[r, c]) * weight_scale[r]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; all butterfly additions & scaling strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic (fixed butterfly order in shared memory).
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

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

// 128 threads per block; each block transforms one 256-element group in shared memory
template <typename T>
__global__ __launch_bounds__(128) void fwht256_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int total_groups) {
    const int group_idx = blockIdx.x;
    if (group_idx >= total_groups) return;

    __shared__ float s[256];
    const int tid = threadIdx.x; // 0..127
    const size_t base = static_cast<size_t>(group_idx) * 256;

    s[tid]       = to_f32(x[base + tid]);
    s[tid + 128] = to_f32(x[base + tid + 128]);
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 8; ++stage) {
        const int half = 1 << stage;
        const int block_id = tid >> stage;
        const int offset = tid & (half - 1);
        const int i0 = (block_id << (stage + 1)) + offset;
        const int i1 = i0 + half;

        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    constexpr float kNorm = 1.0f / 16.0f; // 1 / sqrt(256)
    out[base + tid]       = from_f32<T>(s[tid] * kNorm);
    out[base + tid + 128] = from_f32<T>(s[tid + 128] * kNorm);
}

template <typename T>
__global__ __launch_bounds__(256) void dequant_i8_rowwise_kernel(
    const int8_t* __restrict__ weight_i8,
    const float* __restrict__ weight_scale,
    T* __restrict__ out,
    int rows,
    int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(cols));
    const float val = static_cast<float>(weight_i8[idx]) * weight_scale[r];
    out[idx] = from_f32<T>(val);
}

} // namespace

mx_status launch_fwht256(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0 || x == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_fwht256 (cols must be multiple of 256)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fwht256");
    const int total_groups = rows * (cols / 256);
    const dim3 grid(static_cast<unsigned int>(total_groups));
    const dim3 block(128);

    if (dtype == MX_DTYPE_F32) {
        fwht256_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(out), total_groups);
    } else if (dtype == MX_DTYPE_BF16) {
        fwht256_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), total_groups);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for fwht256");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fwht256_kernel");
}

mx_status launch_dequant_i8_rowwise(
    cudaStream_t stream,
    int32_t out_dtype,
    const int8_t* weight_i8,
    const float* weight_scale,
    void* out,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || weight_i8 == nullptr || weight_scale == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_dequant_i8_rowwise");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.dequant_i8_rowwise");
    const size_t total = static_cast<size_t>(rows) * cols;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (out_dtype == MX_DTYPE_F32) {
        dequant_i8_rowwise_kernel<float><<<grid, block, 0, stream>>>(
            weight_i8, weight_scale, static_cast<float*>(out), rows, cols);
    } else if (out_dtype == MX_DTYPE_BF16) {
        dequant_i8_rowwise_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            weight_i8, weight_scale, static_cast<__nv_bfloat16*>(out), rows, cols);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported out_dtype for dequant_i8_rowwise");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "dequant_i8_rowwise_kernel");
}

} // namespace mx::kernels
