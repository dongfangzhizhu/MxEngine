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

// 128 threads per block; each block transforms one 256-element group using ConvRot Regular Hadamard H_4^{\otimes 4}
// H_4 = 0.5 * [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (symmetric, involutive, row-sum = +1)
__device__ __forceinline__ void convrot_regular_hadamard_256(float* s, int tid) {
    #pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        const int shift = stage * 2;
        const int stride = 1 << shift;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        int i0 = 0;
        if (tid < 64) {
            const int block_id = tid >> shift;
            const int offset = tid & (stride - 1);
            i0 = (block_id << (shift + 2)) + offset;
            const float a = s[i0];
            const float b = s[i0 + stride];
            const float c = s[i0 + 2 * stride];
            const float d = s[i0 + 3 * stride];
            const float half_sum = 0.5f * (a + b + c + d);
            r0 = half_sum - d;
            r1 = half_sum - c;
            r2 = half_sum - b;
            r3 = half_sum - a;
        }
        __syncthreads();
        if (tid < 64) {
            s[i0]              = r0;
            s[i0 + stride]     = r1;
            s[i0 + 2 * stride] = r2;
            s[i0 + 3 * stride] = r3;
        }
        __syncthreads();
    }
}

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

    convrot_regular_hadamard_256(s, tid);

    out[base + tid]       = from_f32<T>(s[tid]);
    out[base + tid + 128] = from_f32<T>(s[tid + 128]);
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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Shared epilogue: reduce absmax across the block, write the per-row scale and quantize smem -> int8.
// Mirrors comfy_kitchen's quantize_int8_rowwise_convrot64 numerics exactly:
//   scale      = max(absmax * (1/127), 1e-30)
//   inv_scale  = rcp.approx(bf16(scale))
//   q          = round_even(bf16(bf16(x) * inv_scale)) clamped to [-128, 127]
__device__ __forceinline__ void quantize_smem_row_i8(
    const float* smem, int8_t* o_row, float* out_scale_row, int tid, int cols, float* warp_scratch) {
    float local_max = 0.0f;
    for (int i = tid; i < cols; i += 128) {
        local_max = fmaxf(local_max, fabsf(smem[i]));
    }
    local_max = warp_max(local_max);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) warp_scratch[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(warp_scratch[0], warp_scratch[1]), fmaxf(warp_scratch[2], warp_scratch[3]));
        const float sc = fmaxf(m * 0.0078740157186985015869f, 1.0e-30f);
        warp_scratch[0] = sc;
        *out_scale_row = sc;
    }
    __syncthreads();
    const float sc_bf = __bfloat162float(__float2bfloat16(warp_scratch[0]));
    float inv_scale;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_scale) : "f"(sc_bf));
    for (int i = tid; i < cols; i += 128) {
        const float xb = __bfloat162float(__float2bfloat16(smem[i]));
        const float prod = __bfloat162float(__float2bfloat16(xb * inv_scale));
        int q = __float2int_rn(prod);
        q = max(-128, min(127, q));
        o_row[i] = static_cast<int8_t>(q);
    }
}

// Fused (1+weight) RMSNorm in FP32 + FWHT-256 + per-row INT8 quantization (matches comfy_kitchen's
// fused ConvRot quantizer: the normalized activation is NOT rounded to BF16 before rotation).
template <typename T>
__global__ __launch_bounds__(128) void fwht256_quant_i8_rmsnorm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ norm_weight,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows,
    int cols,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float smem[];
    __shared__ float warp_scratch[4];
    const int tid = threadIdx.x;
    const T* x_row = x + static_cast<size_t>(row) * cols;
    int8_t* o_row = out_i8 + static_cast<size_t>(row) * cols;

    float local_sq = 0.0f;
    for (int i = tid; i < cols; i += 128) {
        const float v = to_f32(x_row[i]);
        smem[i] = v;
        local_sq += v * v;
    }
    local_sq = warp_sum(local_sq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) warp_scratch[wid] = local_sq;
    __syncthreads();
    const float total_sq = warp_scratch[0] + warp_scratch[1] + warp_scratch[2] + warp_scratch[3];
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    for (int i = tid; i < cols; i += 128) {
        const float w = __bfloat162float(__float2bfloat16(1.0f + to_f32(norm_weight[i])));
        smem[i] = smem[i] * inv_rms * w;
    }
    __syncthreads();

    const int num_groups = cols >> 8;
    for (int g = 0; g < num_groups; ++g) {
        convrot_regular_hadamard_256(smem + (g << 8), tid);
    }
    quantize_smem_row_i8(smem, o_row, out_scale + row, tid, cols, warp_scratch);
}

// Fused SiLU(gate) * up in FP32 + FWHT-256 + per-row INT8 quantization (no BF16 round-trip).
template <typename T>
__global__ __launch_bounds__(128) void fwht256_quant_i8_swiglu_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float smem[];
    __shared__ float warp_scratch[4];
    const int tid = threadIdx.x;
    const T* gate_row = gate + static_cast<size_t>(row) * cols;
    const T* up_row = up + static_cast<size_t>(row) * cols;
    int8_t* o_row = out_i8 + static_cast<size_t>(row) * cols;

    for (int i = tid; i < cols; i += 128) {
        const float g = to_f32(gate_row[i]);
        const float u = to_f32(up_row[i]);
        smem[i] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();

    const int num_groups = cols >> 8;
    for (int g = 0; g < num_groups; ++g) {
        convrot_regular_hadamard_256(smem + (g << 8), tid);
    }
    quantize_smem_row_i8(smem, o_row, out_scale + row, tid, cols, warp_scratch);
}

/*
 * Fused single-pass FWHT-256 + dynamic per-row symmetric INT8 quantization (P-08 #1).
 * One block (128 threads) processes one row of length `cols` (multiple of 256, up to 8192):
 *   1) Loads row into dynamic shared memory (cols * 4 bytes, <= 32 KiB for cols <= 8192)
 *   2) Runs 8-stage FWHT-256 on every 256-element group in-place in shared memory
 *   3) Computes row-wise absmax across all `cols` elements -> row_scale = absmax / 127.0f
 *   4) Quantizes & stores int8_t out_i8[row, 0..cols-1] and float out_scale[row]
 * Determinism (N-03): 100% deterministic (no atomicAdd).
 */
template <typename T>
__global__ __launch_bounds__(128) void fwht256_quant_i8_rowwise_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ float smem[]; // size = cols floats
    const int tid = threadIdx.x;    // 0..127
    const int num_groups = cols >> 8;
    const T* x_row = x + static_cast<size_t>(row) * cols;
    int8_t* o_row = out_i8 + static_cast<size_t>(row) * cols;

    float local_max = 0.0f;

    for (int g = 0; g < num_groups; ++g) {
        const int g_base = g << 8;
        float* s = smem + g_base;
        s[tid]       = to_f32(x_row[g_base + tid]);
        s[tid + 128] = to_f32(x_row[g_base + tid + 128]);
        __syncthreads();

        convrot_regular_hadamard_256(s, tid);

        local_max = fmaxf(local_max, fmaxf(fabsf(s[tid]), fabsf(s[tid + 128])));
    }

    // Reduce absmax across 128 threads (4 warps)
    local_max = warp_max(local_max);
    __shared__ float warp_maxes[4];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) warp_maxes[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float m = (lane < 4) ? warp_maxes[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) {
            const float sc = fmaxf(m * 0.0078740157186985015869f, 1.0e-30f);
            warp_maxes[0] = sc;
            out_scale[row] = sc;
        }
    }
    __syncthreads();

    const float sc_bf = __bfloat162float(__float2bfloat16(warp_maxes[0]));
    float inv_scale;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_scale) : "f"(sc_bf));
    for (int i = tid; i < cols; i += 128) {
        const float xb = __bfloat162float(__float2bfloat16(smem[i]));
        const float prod = __bfloat162float(__float2bfloat16(xb * inv_scale));
        int q = __float2int_rn(prod);
        q = max(-128, min(127, q));
        o_row[i] = static_cast<int8_t>(q);
    }
}

// Unlimited-width (cols > 8192, any multiple of 256) two-pass FWHT-256 + rowwise INT8 quantizer
// using only 1 KiB of shared memory (supports UMT5 10240, LongCat 11008, MiniMax-H3 14336+).
template <typename T>
__global__ __launch_bounds__(128) void fwht256_quant_i8_wide_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float s[256];
    __shared__ float warp_maxes[4];
    const int tid = threadIdx.x;
    const int num_groups = cols >> 8;
    const T* x_row = x + static_cast<size_t>(row) * cols;
    int8_t* o_row = out_i8 + static_cast<size_t>(row) * cols;

    float local_max = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        const int g_base = g << 8;
        s[tid]       = to_f32(x_row[g_base + tid]);
        s[tid + 128] = to_f32(x_row[g_base + tid + 128]);
        __syncthreads();
        convrot_regular_hadamard_256(s, tid);
        local_max = fmaxf(local_max, fmaxf(fabsf(s[tid]), fabsf(s[tid + 128])));
        __syncthreads();
    }

    local_max = warp_max(local_max);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) warp_maxes[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? warp_maxes[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) {
            const float sc = fmaxf(m * 0.0078740157186985015869f, 1.0e-30f);
            warp_maxes[0] = sc;
            out_scale[row] = sc;
        }
    }
    __syncthreads();

    const float sc_bf = __bfloat162float(__float2bfloat16(warp_maxes[0]));
    float inv_scale;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_scale) : "f"(sc_bf));
    for (int g = 0; g < num_groups; ++g) {
        const int g_base = g << 8;
        s[tid]       = to_f32(x_row[g_base + tid]);
        s[tid + 128] = to_f32(x_row[g_base + tid + 128]);
        __syncthreads();
        convrot_regular_hadamard_256(s, tid);
        const float xb0 = __bfloat162float(__float2bfloat16(s[tid]));
        const float xb1 = __bfloat162float(__float2bfloat16(s[tid + 128]));
        int q0 = __float2int_rn(__bfloat162float(__float2bfloat16(xb0 * inv_scale)));
        int q1 = __float2int_rn(__bfloat162float(__float2bfloat16(xb1 * inv_scale)));
        q0 = max(-128, min(127, q0));
        q1 = max(-128, min(127, q1));
        o_row[g_base + tid]       = static_cast<int8_t>(q0);
        o_row[g_base + tid + 128] = static_cast<int8_t>(q1);
        __syncthreads();
    }
}

/*
 * Dequantize INT32 GEMM output using per-row activation scale and per-column weight scale:
 *   out[m, n] = static_cast<T>(static_cast<float>(c_i32[m, n]) * x_scale[m] * w_scale[n])
 */
template <typename T>
__global__ __launch_bounds__(256) void dequant_i32_to_out_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    T* __restrict__ out,
    int rows,
    int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(cols));
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));
    const float val = static_cast<float>(c_i32[idx]) * x_scale[r] * w_scale[c];
    out[idx] = from_f32<T>(val);
}

} // namespace

mx_status launch_fwht256_quant_i8(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* x,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0 || !x || !out_i8 || !out_scale) {
        mx::detail::set_last_error("invalid arguments to launch_fwht256_quant_i8 (cols must be multiple of 256)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fwht256_quant_i8");
    const dim3 grid(static_cast<unsigned int>(rows));
    const dim3 block(128);

    if (cols <= 8192) {
        const size_t smem_bytes = static_cast<size_t>(cols) * sizeof(float);
        if (in_dtype == MX_DTYPE_F32) {
            fwht256_quant_i8_rowwise_kernel<float><<<grid, block, smem_bytes, stream>>>(
                static_cast<const float*>(x), out_i8, out_scale, rows, cols);
        } else if (in_dtype == MX_DTYPE_BF16) {
            fwht256_quant_i8_rowwise_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
                static_cast<const __nv_bfloat16*>(x), out_i8, out_scale, rows, cols);
        } else {
            nvtxRangePop();
            mx::detail::set_last_error("unsupported in_dtype for fwht256_quant_i8");
            return MX_ERR_UNSUPPORTED;
        }
    } else {
        if (in_dtype == MX_DTYPE_F32) {
            fwht256_quant_i8_wide_kernel<float><<<grid, block, 0, stream>>>(
                static_cast<const float*>(x), out_i8, out_scale, rows, cols);
        } else if (in_dtype == MX_DTYPE_BF16) {
            fwht256_quant_i8_wide_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x), out_i8, out_scale, rows, cols);
        } else {
            nvtxRangePop();
            mx::detail::set_last_error("unsupported in_dtype for fwht256_quant_i8");
            return MX_ERR_UNSUPPORTED;
        }
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fwht256_quant_i8_rowwise_kernel");
}

mx_status launch_fwht256_quant_i8_rmsnorm(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* x,
    const void* norm_weight,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols,
    float eps) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0 || cols > 8192 || !x || !norm_weight || !out_i8 || !out_scale) {
        mx::detail::set_last_error("invalid arguments to launch_fwht256_quant_i8_rmsnorm (cols must be multiple of 256, <= 8192)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fwht256_quant_i8_rmsnorm");
    const dim3 grid(static_cast<unsigned int>(rows));
    const dim3 block(128);
    const size_t smem_bytes = static_cast<size_t>(cols) * sizeof(float);
    if (in_dtype == MX_DTYPE_BF16) {
        fwht256_quant_i8_rmsnorm_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(norm_weight),
            out_i8, out_scale, rows, cols, eps);
    } else if (in_dtype == MX_DTYPE_F32) {
        fwht256_quant_i8_rmsnorm_kernel<float><<<grid, block, smem_bytes, stream>>>(
            static_cast<const float*>(x), static_cast<const float*>(norm_weight),
            out_i8, out_scale, rows, cols, eps);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported in_dtype for fwht256_quant_i8_rmsnorm");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fwht256_quant_i8_rmsnorm_kernel");
}

mx_status launch_fwht256_quant_i8_swiglu(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* gate,
    const void* up,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0 || cols > 8192 || !gate || !up || !out_i8 || !out_scale) {
        mx::detail::set_last_error("invalid arguments to launch_fwht256_quant_i8_swiglu (cols must be multiple of 256, <= 8192)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fwht256_quant_i8_swiglu");
    const dim3 grid(static_cast<unsigned int>(rows));
    const dim3 block(128);
    const size_t smem_bytes = static_cast<size_t>(cols) * sizeof(float);
    if (in_dtype == MX_DTYPE_BF16) {
        fwht256_quant_i8_swiglu_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up),
            out_i8, out_scale, rows, cols);
    } else if (in_dtype == MX_DTYPE_F32) {
        fwht256_quant_i8_swiglu_kernel<float><<<grid, block, smem_bytes, stream>>>(
            static_cast<const float*>(gate), static_cast<const float*>(up),
            out_i8, out_scale, rows, cols);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported in_dtype for fwht256_quant_i8_swiglu");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fwht256_quant_i8_swiglu_kernel");
}

mx_status launch_dequant_i32_to_out(
    cudaStream_t stream,
    int32_t out_dtype,
    const int32_t* c_i32,
    const float* x_scale,
    const float* w_scale,
    void* out,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || !c_i32 || !x_scale || !w_scale || !out) {
        mx::detail::set_last_error("invalid arguments to launch_dequant_i32_to_out");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.dequant_i32_to_out");
    const size_t total = static_cast<size_t>(rows) * cols;
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    if (out_dtype == MX_DTYPE_F32) {
        dequant_i32_to_out_kernel<float><<<grid, kThreads, 0, stream>>>(
            c_i32, x_scale, w_scale, static_cast<float*>(out), rows, cols);
    } else if (out_dtype == MX_DTYPE_BF16) {
        dequant_i32_to_out_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            c_i32, x_scale, w_scale, static_cast<__nv_bfloat16*>(out), rows, cols);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported out_dtype for dequant_i32_to_out");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "dequant_i32_to_out_kernel");
}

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

namespace {

__global__ void svdq_int4_dequant_bf16_kernel(
    const int8_t* __restrict__ qweight,
    const __nv_bfloat16* __restrict__ wscales,
    const __nv_bfloat16* __restrict__ smooth_factor,
    __nv_bfloat162* __restrict__ out_vec,
    int32_t rows,
    int32_t cols,
    int32_t group_size) {
    const int32_t half_cols = cols >> 1;
    const size_t total_pairs = static_cast<size_t>(rows) * static_cast<size_t>(half_cols);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int32_t n = static_cast<int32_t>(idx / static_cast<size_t>(half_cols));
    const int32_t k0 = static_cast<int32_t>((idx % static_cast<size_t>(half_cols)) << 1);
    const int32_t g = k0 / group_size;

    const int8_t packed = qweight[idx];
    const int32_t lo = static_cast<int32_t>(static_cast<int8_t>(packed << 4)) >> 4;
    const int32_t hi = static_cast<int32_t>(packed) >> 4;
    const float scale = __bfloat162float(wscales[static_cast<size_t>(g) * static_cast<size_t>(rows) + static_cast<size_t>(n)]);

    float v0 = static_cast<float>(lo) * scale;
    float v1 = static_cast<float>(hi) * scale;
    if (smooth_factor != nullptr) {
        const float sf0 = __bfloat162float(smooth_factor[k0]);
        const float sf1 = __bfloat162float(smooth_factor[k0 + 1]);
        v0 = (sf0 != 0.0f) ? (v0 / sf0) : 0.0f;
        v1 = (sf1 != 0.0f) ? (v1 / sf1) : 0.0f;
    }
    out_vec[idx] = __floats2bfloat162_rn(v0, v1);
}

} // namespace

mx_status launch_svdq_int4_dequant_bf16(
    cudaStream_t stream,
    const int8_t* qweight,
    const void* wscales_bf16,
    const void* smooth_factor_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t cols,
    int32_t group_size) noexcept {
    if (rows <= 0 || cols <= 0 || (cols & 1) != 0 || group_size <= 0 || (cols % group_size) != 0 ||
        (group_size & 1) != 0 || !qweight || !wscales_bf16 || !out_bf16) {
        mx::detail::set_last_error("invalid arguments to launch_svdq_int4_dequant_bf16");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.svdq_int4_dequant_bf16");
    const size_t total_pairs = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 1);
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads));
    const dim3 block(kThreads);
    svdq_int4_dequant_bf16_kernel<<<grid, block, 0, stream>>>(
        qweight,
        static_cast<const __nv_bfloat16*>(wscales_bf16),
        static_cast<const __nv_bfloat16*>(smooth_factor_bf16),
        static_cast<__nv_bfloat162*>(out_bf16),
        rows,
        cols,
        group_size);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "svdq_int4_dequant_bf16_kernel");
}

} // namespace mx::kernels
