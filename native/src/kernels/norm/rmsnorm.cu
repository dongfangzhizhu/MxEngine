/*
 * Kernel: RMSNorm, AdaLN Modulation, QK-Norm, and Residual-Gate
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:32-39, 76-83, 93-103, 177, 244-245
 *
 * Math:
 *   RMSNorm(x, w, eps): y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i, eps = 1e-6
 *   AdaLN(x, w, shift, scale, eps): y_i = RMSNorm(x, w, eps)_i * (1 + scale_i) + shift_i
 *   ResidualGate(x, y, gate): out_i = x_i + y_i * gate_i
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; reduction and intermediate math strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic (warp shuffle + fixed shared-memory tree reduction; zero atomicAdd).
 * Alignment / Shape:
 *   x: [rows, hidden_dim], w: [hidden_dim], shift/scale/gate: [hidden_dim] (broadcast across rows).
 */

#include "core/mx_internal.hpp"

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

template <typename T, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void rmsnorm_adaln_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ shift,   // nullable
    const T* __restrict__ scale,   // nullable
    T* __restrict__ y,
    int rows,
    int hidden_dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const T* x_row = x + static_cast<size_t>(row) * hidden_dim;
    T* y_row = y + static_cast<size_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += BLOCK_THREADS) {
        const float v = to_f32(x_row[i]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[BLOCK_THREADS / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[wid] = sum_sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (BLOCK_THREADS / 32)) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    const bool has_mod = (shift != nullptr && scale != nullptr);
    for (int i = threadIdx.x; i < hidden_dim; i += BLOCK_THREADS) {
        float val = to_f32(x_row[i]) * inv_rms * to_f32(weight[i]);
        if (has_mod) {
            val = val * (1.0f + to_f32(scale[i])) + to_f32(shift[i]);
        }
        y_row[i] = from_f32<T>(val);
    }
}

template <typename T>
__global__ __launch_bounds__(256) void residual_gate_kernel(
    const T* __restrict__ x,
    const T* __restrict__ residual,
    const T* __restrict__ gate,
    T* __restrict__ out,
    int rows,
    int hidden_dim) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * hidden_dim;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(hidden_dim));
    const float val = to_f32(x[idx]) + to_f32(residual[idx]) * to_f32(gate[col]);
    out[idx] = from_f32<T>(val);
}

} // namespace

mx_status launch_rmsnorm(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* weight,
    const void* shift,
    const void* scale,
    void* y,
    int32_t rows,
    int32_t hidden_dim,
    float eps) noexcept {
    if (rows <= 0 || hidden_dim <= 0 || x == nullptr || weight == nullptr || y == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_rmsnorm");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA(shift != nullptr ? "norm.rmsnorm_adaln" : "norm.rmsnorm");
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>(rows));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        rmsnorm_adaln_kernel<float, kThreads><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(weight),
            static_cast<const float*>(shift),
            static_cast<const float*>(scale),
            static_cast<float*>(y),
            rows, hidden_dim, eps);
    } else if (dtype == MX_DTYPE_BF16) {
        rmsnorm_adaln_kernel<__nv_bfloat16, kThreads><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<const __nv_bfloat16*>(shift),
            static_cast<const __nv_bfloat16*>(scale),
            static_cast<__nv_bfloat16*>(y),
            rows, hidden_dim, eps);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for rmsnorm");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "rmsnorm_adaln_kernel");
}

mx_status launch_residual_gate(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* residual,
    const void* gate,
    void* out,
    int32_t rows,
    int32_t hidden_dim) noexcept {
    if (rows <= 0 || hidden_dim <= 0 || x == nullptr || residual == nullptr || gate == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_residual_gate");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("norm.residual_gate");
    const size_t total = static_cast<size_t>(rows) * hidden_dim;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        residual_gate_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(residual),
            static_cast<const float*>(gate),
            static_cast<float*>(out),
            rows, hidden_dim);
    } else if (dtype == MX_DTYPE_BF16) {
        residual_gate_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<__nv_bfloat16*>(out),
            rows, hidden_dim);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for residual_gate");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "residual_gate_kernel");
}

} // namespace mx::kernels
