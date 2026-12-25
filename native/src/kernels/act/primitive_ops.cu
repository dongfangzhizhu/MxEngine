/*
 * Kernel: High-Performance Primitive Tensor Ops (Tiled Transpose, Channel Broadcast Add, In-Plan Cast, Broadcast Binary)
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31; Guide P2-2, P3-2
 *
 * Math:
 *   transpose_2d(x[R, C]) -> y[C, R]:
 *     y[c * R + r] = cast(x[r * C + c])  (32x32 padded SMEM bank-conflict-free tiled transpose, O(R*C))
 *   broadcast_add_ch(x[C, HW], bias[C]) -> y[C, HW]:
 *     y[c * HW + p] = x[c * HW + p] + bias[c]  (O(C*HW) coalesced bandwidth, replaces O(C*HW) GEMM with ones)
 *   elem_cast(src[N]) -> dst[N]:
 *     dst[i] = cast(src[i])  (supports F32 <-> BF16 inside CUDA Graph Plans)
 *   elem_binary_bc(a, b) -> y:
 *     y[r, c] = op(a[r, c], b[bc_idx])  for op in {add=0, sub=1, mul=2, div=3}, mode in {same=0, row_b=1, col_b=2, scalar_b=3}
 *
 * DType policy (N-01, N-02):
 *   Supports FP32 and BF16; arithmetic computed in FP32.
 * Determinism (N-03):
 *   100% deterministic, zero atomics, explicit stream.
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cstdint>

namespace mx::kernels {

namespace {

constexpr int kTileDim = 32;
constexpr int kBlockRows = 8;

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

// 32x32 bank-conflict-free shared-memory tiled 2D transpose with optional dtype conversion (P3-2)
template <typename TIn, typename TOut>
__global__ __launch_bounds__(kTileDim * kBlockRows) void transpose_2d_tiled_kernel(
    const TIn* __restrict__ x,
    TOut* __restrict__ y,
    int32_t rows,
    int32_t cols) {
    __shared__ float tile[kTileDim][kTileDim + 1]; // +1 padding eliminates 32-way shared memory bank conflicts

    const int32_t c_in = static_cast<int32_t>(blockIdx.x) * kTileDim + threadIdx.x;
    const int32_t r_base = static_cast<int32_t>(blockIdx.y) * kTileDim + threadIdx.y;

    #pragma unroll
    for (int32_t j = 0; j < kTileDim; j += kBlockRows) {
        const int32_t r = r_base + j;
        if (r < rows && c_in < cols) {
            tile[threadIdx.y + j][threadIdx.x] = to_f32(x[static_cast<size_t>(r) * cols + c_in]);
        }
    }

    __syncthreads();

    // Output shape is [cols, rows]: row index = c_out, col index = r_out
    const int32_t r_out = static_cast<int32_t>(blockIdx.y) * kTileDim + threadIdx.x;
    const int32_t c_out_base = static_cast<int32_t>(blockIdx.x) * kTileDim + threadIdx.y;

    #pragma unroll
    for (int32_t j = 0; j < kTileDim; j += kBlockRows) {
        const int32_t c_out = c_out_base + j;
        if (c_out < cols && r_out < rows) {
            y[static_cast<size_t>(c_out) * rows + r_out] = from_f32<TOut>(tile[threadIdx.x][threadIdx.y + j]);
        }
    }
}

// Coalesced channel broadcast add: y[c, hw] = x[c, hw] + bias[c] (P3-2)
template <typename T>
__global__ __launch_bounds__(256) void broadcast_add_ch_kernel(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int32_t channels,
    int32_t hw) {
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    if (c >= channels) return;
    const int32_t p = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    const size_t idx = static_cast<size_t>(c) * hw + p;
    y[idx] = from_f32<T>(to_f32(x[idx]) + to_f32(bias[c]));
}

template <typename TIn, typename TOut>
__global__ __launch_bounds__(256) void elem_cast_kernel(
    const TIn* __restrict__ src,
    TOut* __restrict__ dst,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = from_f32<TOut>(to_f32(src[idx]));
}

template <typename T>
__global__ __launch_bounds__(256) void elem_binary_bc_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ y,
    int32_t rows,
    int32_t cols,
    int32_t op_code,
    int32_t bc_mode) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    size_t b_idx = idx;
    if (bc_mode == 1) {
        b_idx = idx % static_cast<size_t>(cols); // row broadcast [R, C] op [C]
    } else if (bc_mode == 2) {
        b_idx = idx / static_cast<size_t>(cols); // col broadcast [R, C] op [R, 1]
    } else if (bc_mode == 3) {
        b_idx = 0; // scalar broadcast [R, C] op [1]
    }

    const float va = to_f32(a[idx]);
    const float vb = to_f32(b[b_idx]);
    float res = va;
    if (op_code == 0) res = va + vb;
    else if (op_code == 1) res = va - vb;
    else if (op_code == 2) res = va * vb;
    else if (op_code == 3) res = va / vb;
    y[idx] = from_f32<T>(res);
}

} // namespace

mx_status launch_transpose_2d(
    cudaStream_t stream,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* x,
    void* y,
    int32_t rows,
    int32_t cols) noexcept {
    if (!x || !y || rows <= 0 || cols <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.transpose_2d");
    dim3 block(kTileDim, kBlockRows, 1);
    dim3 grid(
        static_cast<unsigned>((cols + kTileDim - 1) / kTileDim),
        static_cast<unsigned>((rows + kTileDim - 1) / kTileDim),
        1);

    if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_F32) {
        transpose_2d_tiled_kernel<float, float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(y), rows, cols);
    } else if (in_dtype == MX_DTYPE_BF16 && out_dtype == MX_DTYPE_BF16) {
        transpose_2d_tiled_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), rows, cols);
    } else if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_BF16) {
        transpose_2d_tiled_kernel<float, __nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<__nv_bfloat16*>(y), rows, cols);
    } else if (in_dtype == MX_DTYPE_BF16 && out_dtype == MX_DTYPE_F32) {
        transpose_2d_tiled_kernel<__nv_bfloat16, float><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<float*>(y), rows, cols);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_transpose_2d");
}

mx_status launch_broadcast_add_ch(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* bias,
    void* y,
    int32_t channels,
    int32_t hw) noexcept {
    if (!x || !bias || !y || channels <= 0 || hw <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.broadcast_add_ch");
    constexpr int kThreads = 256;
    dim3 block(kThreads, 1, 1);
    dim3 grid(static_cast<unsigned>((hw + kThreads - 1) / kThreads), static_cast<unsigned>(channels), 1);

    if (dtype == MX_DTYPE_F32) {
        broadcast_add_ch_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<const float*>(bias), static_cast<float*>(y), channels, hw);
    } else if (dtype == MX_DTYPE_BF16) {
        broadcast_add_ch_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(y), channels, hw);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_broadcast_add_ch");
}

mx_status launch_elem_cast(
    cudaStream_t stream,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* src,
    void* dst,
    int64_t count) noexcept {
    if (!src || !dst || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.cast");
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);

    if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_BF16) {
        elem_cast_kernel<float, __nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), count);
    } else if (in_dtype == MX_DTYPE_BF16 && out_dtype == MX_DTYPE_F32) {
        elem_cast_kernel<__nv_bfloat16, float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), count);
    } else if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_F32) {
        elem_cast_kernel<float, float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(src), static_cast<float*>(dst), count);
    } else if (in_dtype == MX_DTYPE_BF16 && out_dtype == MX_DTYPE_BF16) {
        elem_cast_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), count);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_elem_cast");
}

mx_status launch_elem_binary_bc(
    cudaStream_t stream,
    int32_t dtype,
    const void* a,
    const void* b,
    void* y,
    int32_t rows,
    int32_t cols,
    int32_t op_code,
    int32_t bc_mode) noexcept {
    if (!a || !b || !y || rows <= 0 || cols <= 0 || op_code < 0 || op_code > 3 || bc_mode < 0 || bc_mode > 3) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("act.elem_binary_bc");
    constexpr int kThreads = 256;
    const size_t total = static_cast<size_t>(rows) * cols;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);

    if (dtype == MX_DTYPE_F32) {
        elem_binary_bc_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(y), rows, cols, op_code, bc_mode);
    } else if (dtype == MX_DTYPE_BF16) {
        elem_binary_bc_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(y), rows, cols, op_code, bc_mode);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_elem_binary_bc");
}

mx_status launch_copy_bytes(
    cudaStream_t stream,
    const void* src,
    void* dst,
    uint64_t bytes) noexcept {
    if (!src || !dst || bytes == 0) return MX_ERR_INVALID_ARGUMENT;
    if (src == dst) return MX_STATUS_OK;
    nvtxRangePushA("act.copy_bytes");
    cudaError_t err = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, stream);
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_copy_bytes");
}

} // namespace mx::kernels
