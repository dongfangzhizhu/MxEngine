/*
 * Kernel: MOSS-Image 4D RoPE Half-Split Rotation
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:12-17, 106-134
 *
 * Math:
 *   x: [seq_len, num_heads, head_dim] (contiguous)
 *   rope_sin_cos: [seq_len, head_dim] where:
 *     sin_half = rope[s, 0 .. half-1]
 *     cos_half = rope[s, half .. head_dim-1]
 *   For d in 0..half-1:
 *     a = x[s, h, d], b = x[s, h, d + half]
 *     out[s, h, d]        = a * cos_half[d] - b * sin_half[d]
 *     out[s, h, d + half] = b * cos_half[d] + a * sin_half[d]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; sin/cos rotation computed in FP32.
 * Determinism (N-03):
 *   100% deterministic elementwise pair kernel.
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

template <typename T>
__global__ __launch_bounds__(256) void rope_half_split_kernel(
    const T* __restrict__ x,
    const float* __restrict__ rope_sin_cos,
    T* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim) {
    const int half = head_dim >> 1;
    const size_t total_pairs = static_cast<size_t>(seq_len) * num_heads * half;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int d = static_cast<int>(idx % static_cast<size_t>(half));
    const size_t sh = idx / static_cast<size_t>(half);
    const int h = static_cast<int>(sh % static_cast<size_t>(num_heads));
    const int s = static_cast<int>(sh / static_cast<size_t>(num_heads));

    const size_t x_base = (static_cast<size_t>(s) * num_heads + h) * head_dim;
    const size_t r_base = static_cast<size_t>(s) * head_dim;

    const float sin_v = rope_sin_cos[r_base + d];
    const float cos_v = rope_sin_cos[r_base + half + d];
    const float a = to_f32(x[x_base + d]);
    const float b = to_f32(x[x_base + half + d]);

    out[x_base + d]        = from_f32<T>(a * cos_v - b * sin_v);
    out[x_base + half + d] = from_f32<T>(b * cos_v + a * sin_v);
}

template <typename T>
__global__ __launch_bounds__(256) void rope_interleaved_kernel(
    const T* __restrict__ x,
    const float* __restrict__ rope_cos_sin,
    T* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim) {
    const int half = head_dim >> 1;
    const size_t total_pairs = static_cast<size_t>(seq_len) * num_heads * half;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int d = static_cast<int>(idx % static_cast<size_t>(half));
    const size_t sh = idx / static_cast<size_t>(half);
    const int h = static_cast<int>(sh % static_cast<size_t>(num_heads));
    const int s = static_cast<int>(sh / static_cast<size_t>(num_heads));

    const size_t x_base = (static_cast<size_t>(s) * num_heads + h) * head_dim;
    const size_t r_base = static_cast<size_t>(s) * head_dim;

    const float cos_v = rope_cos_sin[r_base + 2 * d];
    const float sin_v = rope_cos_sin[r_base + 2 * d + 1];
    const float a = to_f32(x[x_base + 2 * d]);
    const float b = to_f32(x[x_base + 2 * d + 1]);

    out[x_base + 2 * d]     = from_f32<T>(a * cos_v - b * sin_v);
    out[x_base + 2 * d + 1] = from_f32<T>(a * sin_v + b * cos_v);
}

template <typename T>
__global__ __launch_bounds__(256) void split_qkv_kernel(
    const T* __restrict__ qkv,
    T* __restrict__ q,
    T* __restrict__ k,
    T* __restrict__ v,
    int rows,
    int dim) {
    const size_t total = static_cast<size_t>(rows) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int row = static_cast<int>(idx / static_cast<size_t>(dim));
    const int col = static_cast<int>(idx % static_cast<size_t>(dim));
    const size_t src_base = static_cast<size_t>(row) * (3 * dim);

    q[idx] = qkv[src_base + col];
    k[idx] = qkv[src_base + dim + col];
    v[idx] = qkv[src_base + 2 * dim + col];
}

} // namespace

mx_status launch_split_qkv(
    cudaStream_t stream,
    int32_t dtype,
    const void* qkv,
    void* q,
    void* k,
    void* v,
    int32_t rows,
    int32_t dim) noexcept {
    if (rows <= 0 || dim <= 0 || qkv == nullptr || q == nullptr || k == nullptr || v == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_split_qkv");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("rope.split_qkv");
    const size_t total = static_cast<size_t>(rows) * dim;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        split_qkv_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(qkv), static_cast<float*>(q),
            static_cast<float*>(k), static_cast<float*>(v), rows, dim);
    } else if (dtype == MX_DTYPE_BF16) {
        split_qkv_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv), static_cast<__nv_bfloat16*>(q),
            static_cast<__nv_bfloat16*>(k), static_cast<__nv_bfloat16*>(v), rows, dim);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for split_qkv");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "split_qkv_kernel");
}

mx_status launch_rope_apply(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* rope_sin_cos,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim) noexcept {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 ||
        x == nullptr || rope_sin_cos == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_rope_apply");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("rope.apply_4d");
    const size_t total_pairs = static_cast<size_t>(seq_len) * num_heads * (head_dim >> 1);
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        rope_half_split_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(rope_sin_cos),
            static_cast<float*>(out),
            seq_len, num_heads, head_dim);
    } else if (dtype == MX_DTYPE_BF16) {
        rope_half_split_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const float*>(rope_sin_cos),
            static_cast<__nv_bfloat16*>(out),
            seq_len, num_heads, head_dim);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for rope_apply");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "rope_half_split_kernel");
}

mx_status launch_rope_interleaved(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const float* rope_cos_sin,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim) noexcept {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 ||
        x == nullptr || rope_cos_sin == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_rope_interleaved");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("rope.apply_interleaved");
    const size_t total_pairs = static_cast<size_t>(seq_len) * num_heads * (head_dim >> 1);
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        rope_interleaved_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), rope_cos_sin, static_cast<float*>(out),
            seq_len, num_heads, head_dim);
    } else if (dtype == MX_DTYPE_BF16) {
        rope_interleaved_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), rope_cos_sin, static_cast<__nv_bfloat16*>(out),
            seq_len, num_heads, head_dim);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for rope_interleaved");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "rope_interleaved_kernel");
}

} // namespace mx::kernels
