/*
 * Kernel: Deterministic Online-Softmax Scaled Dot-Product Attention (Naive-Correct Reference, K-15)
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31, D-01
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:20-25
 *
 * Math:
 *   Q, K, V, Out: [seq_len, num_heads, head_dim] (non-causal joint attention)
 *   scale = 1 / sqrt(head_dim)
 *   Out[s, h, :] = sum_t softmax_t( (Q[s,h,:] . K[t,h,:]) * scale ) * V[t,h,:]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; dot products, softmax, and output accumulation strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic (one warp per (query_pos, head); sequential K/V scan with online softmax).
 *   Note: This is the K-15 naive-correct reference implementation; cuDNN SDPA / FlashAttention
 *   optimized variant will be benchmarked against this in D-01 / M3.
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cfloat>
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

// One warp (32 threads) computes one (query_idx, head_idx) row for head_dim <= 256 (max 8 regs/thread)
template <typename T, int MAX_ELEMS_PER_LANE>
__global__ __launch_bounds__(128) void sdpa_online_warp_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim,
    float inv_sqrt_d) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total_rows = seq_len * num_heads;
    if (global_warp >= total_rows) return;

    const int h = global_warp % num_heads;
    const int s_q = global_warp / num_heads;

    const size_t q_base = (static_cast<size_t>(s_q) * num_heads + h) * head_dim;

    float q_reg[MAX_ELEMS_PER_LANE];
    float acc[MAX_ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? to_f32(q[q_base + d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int s_k = 0; s_k < seq_len; ++s_k) {
        const size_t kv_base = (static_cast<size_t>(s_k) * num_heads + h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                dot += q_reg[i] * to_f32(k[kv_base + d]);
            }
        }
        dot = warp_reduce_sum(dot);
        // Broadcast full dot score from lane 0 to all lanes
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * inv_sqrt_d;

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + p * to_f32(v[kv_base + d]);
            }
        }
    }

    const float inv_l = 1.0f / l_i;
    #pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            out[q_base + d] = from_f32<T>(acc[i] * inv_l);
        }
    }
}

} // namespace

mx_status launch_sdpa(
    cudaStream_t stream,
    int32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim) noexcept {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
        q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_sdpa (head_dim must be 1..256)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("attn.sdpa.ref_online");
    const int total_warps = seq_len * num_heads;
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;
    const dim3 grid(static_cast<unsigned int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (dtype == MX_DTYPE_F32) {
        if (head_dim <= 128) {
            sdpa_online_warp_kernel<float, 4><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d);
        } else {
            sdpa_online_warp_kernel<float, 8><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d);
        }
    } else if (dtype == MX_DTYPE_BF16) {
        if (head_dim <= 128) {
            sdpa_online_warp_kernel<__nv_bfloat16, 4><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d);
        } else {
            sdpa_online_warp_kernel<__nv_bfloat16, 8><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d);
        }
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for sdpa");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "sdpa_online_warp_kernel");
}

} // namespace mx::kernels
