/*
 * Kernel: MOSS-Image _situ(hidden, gate) Activation
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:8-9, 102-103
 *
 * Math:
 *   Input x: [rows, 2 * ffn_dim], split per row into:
 *     hidden = x[row, 0 .. ffn_dim - 1]
 *     gate   = x[row, ffn_dim .. 2 * ffn_dim - 1]
 *   out[row, j] = (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0))
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; transcendental math strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic elementwise kernel.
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

template <typename T>
__global__ __launch_bounds__(256) void situ_split_kernel(
    const T* __restrict__ up_gate,
    T* __restrict__ out,
    int rows,
    int ffn_dim) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * ffn_dim;
    if (idx >= total) return;

    const int row = static_cast<int>(idx / static_cast<size_t>(ffn_dim));
    const int col = static_cast<int>(idx % static_cast<size_t>(ffn_dim));
    const size_t base = static_cast<size_t>(row) * (2 * ffn_dim);

    const float hidden = to_f32(up_gate[base + col]);
    const float gate = to_f32(up_gate[base + ffn_dim + col]);

    const float sig = 1.0f / (1.0f + expf(-gate));
    const float g_term = 4.0f * tanhf(gate * 0.25f) * sig;
    const float h_term = 25.0f * tanhf(hidden * 0.04f);
    out[idx] = from_f32<T>(g_term * h_term);
}

} // namespace

mx_status launch_situ(
    cudaStream_t stream,
    int32_t dtype,
    const void* up_gate,
    void* out,
    int32_t rows,
    int32_t ffn_dim) noexcept {
    if (rows <= 0 || ffn_dim <= 0 || up_gate == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_situ");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("act.situ");
    const size_t total = static_cast<size_t>(rows) * ffn_dim;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        situ_split_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(up_gate),
            static_cast<float*>(out),
            rows, ffn_dim);
    } else if (dtype == MX_DTYPE_BF16) {
        situ_split_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(up_gate),
            static_cast<__nv_bfloat16*>(out),
            rows, ffn_dim);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for situ");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "situ_split_kernel");
}

} // namespace mx::kernels
