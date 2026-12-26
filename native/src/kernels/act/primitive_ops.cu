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

#include <cmath>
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

template <>
__device__ __forceinline__ float to_f32<uint8_t>(uint8_t v) { return static_cast<float>(v); }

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

// Audit P0-1: CLIP QuickGELU activation used by OpenCLIP ViT-L/14 text tower.
//   QuickGELU(x) = x * sigmoid(1.702 * x) = x / (1 + exp(-1.702 * x))
template <typename T>
__global__ __launch_bounds__(256) void quick_gelu_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = to_f32(x[idx]);
    out[idx] = from_f32<T>(v / (1.0f + expf(-1.702f * v)));
}

// Audit P1-4: Stable row-wise softmax (one CTA per row, 256-thread block reduction, deterministic).
// Audit P0-1: Diffusers Timesteps sinusoidal embedding computed 100% on device.
// For each scalar value v in values[count], writes dim outputs:
//   half = dim / 2; angle_j = v * exp(-ln(10000) * j / half)
//   flip_sin_to_cos=1 -> [cos(angle_0..half-1), sin(angle_0..half-1)]
//   flip_sin_to_cos=0 -> [sin(angle_0..half-1), cos(angle_0..half-1)]
__global__ __launch_bounds__(256) void sincos_embedding_kernel(
    const float* __restrict__ values,
    float* __restrict__ out,
    int32_t count,
    int32_t dim,
    int32_t flip_sin_to_cos) {
    const int64_t total = static_cast<int64_t>(count) * dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = static_cast<int32_t>(idx / dim);
    const int32_t i = static_cast<int32_t>(idx % dim);
    const int32_t half = dim / 2;
    const int32_t j = (i < half) ? i : (i - half);
    const double angle = static_cast<double>(values[c]) * exp(-log(10000.0) * static_cast<double>(j) / static_cast<double>(half));
    const double s = sin(angle);
    const double co = cos(angle);
    const bool first_is_cos = (flip_sin_to_cos != 0);
    const double v = (i < half) ? (first_is_cos ? co : s) : (first_is_cos ? s : co);
    out[idx] = static_cast<float>(v);
}

template <typename T>
__global__ __launch_bounds__(256) void softmax_row_kernel(
    const T* __restrict__ x,
    T* __restrict__ y,
    int32_t cols) {
    __shared__ float s_reduce[256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const T* __restrict__ xr = x + static_cast<size_t>(row) * cols;
    T* __restrict__ yr = y + static_cast<size_t>(row) * cols;

    float local_max = -INFINITY;
    for (int32_t c = tid; c < cols; c += 256) {
        local_max = fmaxf(local_max, to_f32(xr[c]));
    }
    s_reduce[tid] = local_max;
    __syncthreads();
    for (int32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + stride]);
        __syncthreads();
    }
    const float row_max = s_reduce[0];

    float local_sum = 0.0f;
    for (int32_t c = tid; c < cols; c += 256) {
        local_sum += expf(to_f32(xr[c]) - row_max);
    }
    s_reduce[tid] = local_sum;
    __syncthreads();
    for (int32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_reduce[tid] += s_reduce[tid + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_reduce[0];
    for (int32_t c = tid; c < cols; c += 256) {
        yr[c] = from_f32<T>(expf(to_f32(xr[c]) - row_max) * inv_sum);
    }
}

// Fixed-size shape/axis payloads passed BY VALUE into CUDA kernel parameter space (never host pointers!).
struct NdI32x8 { int32_t v[8]; };

// Audit P1-4: Generic N-D permute (rank <= 8). Output linear index maps back through in_shape/perm.
template <typename TIn, typename TOut>
__global__ __launch_bounds__(256) void permute_nd_kernel(
    const TIn* __restrict__ x,
    TOut* __restrict__ y,
    int32_t rank,
    int32_t total,
    NdI32x8 in_shape,
    NdI32x8 perm) {
    const int32_t out_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out_idx >= total) return;

    int32_t in_stride[8];
    int32_t out_shape[8];
    int32_t s = 1;
    for (int32_t d = rank - 1; d >= 0; --d) {
        in_stride[d] = s;
        s *= in_shape.v[d];
    }
    for (int32_t d = 0; d < rank; ++d) out_shape[d] = in_shape.v[perm.v[d]];

    int32_t rem = out_idx;
    int32_t in_idx = 0;
    for (int32_t d = rank - 1; d >= 0; --d) {
        const int32_t coord = rem % out_shape[d];
        rem /= out_shape[d];
        in_idx += coord * in_stride[perm.v[d]];
    }
    y[out_idx] = from_f32<TOut>(to_f32(x[in_idx]));
}

// Audit P1-4: Generic N-D slice (rank <= 8) with positive/negative step.
template <typename T>
__global__ __launch_bounds__(256) void slice_nd_kernel(
    const T* __restrict__ x,
    T* __restrict__ y,
    int32_t rank,
    int32_t total,
    NdI32x8 in_shape,
    NdI32x8 out_shape,
    NdI32x8 starts,
    NdI32x8 steps) {
    const int32_t out_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out_idx >= total) return;

    int32_t in_stride[8];
    int32_t out_stride[8];
    int32_t si = 1, so = 1;
    for (int32_t d = rank - 1; d >= 0; --d) {
        in_stride[d] = si;
        out_stride[d] = so;
        si *= in_shape.v[d];
        so *= out_shape.v[d];
    }

    int32_t rem = out_idx;
    int32_t in_idx = 0;
    for (int32_t d = 0; d < rank; ++d) {
        const int32_t coord = rem / out_stride[d];
        rem %= out_stride[d];
        in_idx += (starts.v[d] + coord * steps.v[d]) * in_stride[d];
    }
    y[out_idx] = x[in_idx];
}

// Audit P1-4: Generic N-D broadcast binary op (rank <= 8, numpy/ONNX right-aligned broadcast).
template <typename T>
__global__ __launch_bounds__(256) void elem_binary_nd_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ y,
    int32_t rank,
    int32_t total,
    NdI32x8 a_shape,
    NdI32x8 b_shape,
    NdI32x8 out_shape,
    int32_t op_code) {
    const int32_t out_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out_idx >= total) return;

    int32_t a_stride[8], b_stride[8], out_stride[8];
    int32_t sa = 1, sb = 1, so = 1;
    for (int32_t d = rank - 1; d >= 0; --d) {
        a_stride[d] = (a_shape.v[d] == 1) ? 0 : sa;
        b_stride[d] = (b_shape.v[d] == 1) ? 0 : sb;
        out_stride[d] = so;
        sa *= a_shape.v[d];
        sb *= b_shape.v[d];
        so *= out_shape.v[d];
    }

    int32_t rem = out_idx;
    int32_t a_idx = 0, b_idx = 0;
    for (int32_t d = 0; d < rank; ++d) {
        const int32_t coord = rem / out_stride[d];
        rem %= out_stride[d];
        a_idx += coord * a_stride[d];
        b_idx += coord * b_stride[d];
    }
    const float va = to_f32(a[a_idx]);
    const float vb = to_f32(b[b_idx]);
    float res = va;
    if (op_code == 0) res = va + vb;
    else if (op_code == 1) res = va - vb;
    else if (op_code == 2) res = va * vb;
    else if (op_code == 3) res = va / vb;
    y[out_idx] = from_f32<T>(res);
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
    } else if (in_dtype == MX_DTYPE_U8 && out_dtype == MX_DTYPE_F32) {
        elem_cast_kernel<uint8_t, float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(src), static_cast<float*>(dst), count);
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

mx_status launch_sincos_embedding(
    cudaStream_t stream,
    const void* values,
    void* out,
    int32_t count,
    int32_t dim,
    int32_t flip_sin_to_cos) noexcept {
    if (!values || !out || count <= 0 || dim <= 0 || (dim % 2) != 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.sincos_embedding");
    constexpr int kThreads = 256;
    const size_t total = static_cast<size_t>(count) * static_cast<size_t>(dim);
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    sincos_embedding_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(values), static_cast<float*>(out), count, dim, flip_sin_to_cos);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_sincos_embedding");
}

mx_status launch_quick_gelu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int64_t count) noexcept {
    if (!x || !out || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.quick_gelu");
    constexpr int kThreads = 256;
    const size_t total = static_cast<size_t>(count);
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    if (dtype == MX_DTYPE_F32) {
        quick_gelu_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(out), count);
    } else if (dtype == MX_DTYPE_BF16) {
        quick_gelu_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), count);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_quick_gelu");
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

mx_status launch_softmax(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* y,
    int32_t rows,
    int32_t cols) noexcept {
    if (!x || !y || rows <= 0 || cols <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("act.softmax_nd");
    dim3 grid(static_cast<unsigned>(rows), 1, 1);
    dim3 block(256, 1, 1);
    if (dtype == MX_DTYPE_F32) {
        softmax_row_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(y), cols);
    } else if (dtype == MX_DTYPE_BF16) {
        softmax_row_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), cols);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_softmax");
}

mx_status launch_permute(
    cudaStream_t stream,
    int32_t rank,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* x,
    void* y,
    const int32_t* in_shape,
    const int32_t* perm) noexcept {
    if (!x || !y || !in_shape || !perm || rank < 1 || rank > 8) return MX_ERR_INVALID_ARGUMENT;
    int32_t total = 1;
    for (int32_t d = 0; d < rank; ++d) {
        if (in_shape[d] <= 0 || perm[d] < 0 || perm[d] >= rank) return MX_ERR_INVALID_ARGUMENT;
        total *= in_shape[d];
    }
    nvtxRangePushA("act.permute_nd");
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    const bool ok = (in_dtype == MX_DTYPE_F32 || in_dtype == MX_DTYPE_BF16) &&
                    (out_dtype == MX_DTYPE_F32 || out_dtype == MX_DTYPE_BF16);
    if (!ok) {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    NdI32x8 shape{}, axes{};
    for (int32_t d = 0; d < rank; ++d) { shape.v[d] = in_shape[d]; axes.v[d] = perm[d]; }
    if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_F32) {
        permute_nd_kernel<float, float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(y), rank, total, shape, axes);
    } else if (in_dtype == MX_DTYPE_BF16 && out_dtype == MX_DTYPE_BF16) {
        permute_nd_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), rank, total, shape, axes);
    } else if (in_dtype == MX_DTYPE_F32 && out_dtype == MX_DTYPE_BF16) {
        permute_nd_kernel<float, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(x), static_cast<__nv_bfloat16*>(y), rank, total, shape, axes);
    } else {
        permute_nd_kernel<__nv_bfloat16, float><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<float*>(y), rank, total, shape, axes);
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_permute");
}

mx_status launch_slice(
    cudaStream_t stream,
    int32_t rank,
    int32_t dtype,
    const void* x,
    void* y,
    const int32_t* in_shape,
    const int32_t* out_shape,
    const int32_t* starts,
    const int32_t* steps) noexcept {
    if (!x || !y || !in_shape || !out_shape || !starts || !steps || rank < 1 || rank > 8) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    int32_t total = 1;
    for (int32_t d = 0; d < rank; ++d) {
        if (in_shape[d] <= 0 || out_shape[d] < 0 || steps[d] == 0) return MX_ERR_INVALID_ARGUMENT;
        total *= out_shape[d];
    }
    if (total == 0) return MX_STATUS_OK;
    nvtxRangePushA("act.slice_nd");
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    NdI32x8 inS{}, outS{}, st{}, sp{};
    for (int32_t d = 0; d < rank; ++d) {
        inS.v[d] = in_shape[d]; outS.v[d] = out_shape[d]; st.v[d] = starts[d]; sp.v[d] = steps[d];
    }
    if (dtype == MX_DTYPE_F32) {
        slice_nd_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(x), static_cast<float*>(y), rank, total, inS, outS, st, sp);
    } else if (dtype == MX_DTYPE_BF16) {
        slice_nd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), rank, total, inS, outS, st, sp);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_slice");
}

mx_status launch_elem_binary_nd(
    cudaStream_t stream,
    int32_t rank,
    int32_t dtype,
    int32_t op_code,
    const void* a,
    const void* b,
    void* y,
    const int32_t* a_shape,
    const int32_t* b_shape,
    const int32_t* out_shape) noexcept {
    if (!a || !b || !y || !a_shape || !b_shape || !out_shape || rank < 1 || rank > 8 ||
        op_code < 0 || op_code > 3) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    int32_t total = 1;
    for (int32_t d = 0; d < rank; ++d) {
        if (a_shape[d] <= 0 || b_shape[d] <= 0 || out_shape[d] <= 0) return MX_ERR_INVALID_ARGUMENT;
        if (a_shape[d] != 1 && a_shape[d] != out_shape[d]) return MX_ERR_INVALID_ARGUMENT;
        if (b_shape[d] != 1 && b_shape[d] != out_shape[d]) return MX_ERR_INVALID_ARGUMENT;
        total *= out_shape[d];
    }
    nvtxRangePushA("act.elem_binary_nd");
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    NdI32x8 aS{}, bS{}, outS{};
    for (int32_t d = 0; d < rank; ++d) {
        aS.v[d] = a_shape[d]; bS.v[d] = b_shape[d]; outS.v[d] = out_shape[d];
    }
    if (dtype == MX_DTYPE_F32) {
        elem_binary_nd_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(y),
            rank, total, aS, bS, outS, op_code);
    } else if (dtype == MX_DTYPE_BF16) {
        elem_binary_nd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(y),
            rank, total, aS, bS, outS, op_code);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "launch_elem_binary_nd");
}

} // namespace mx::kernels
