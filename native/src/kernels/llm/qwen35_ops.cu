/*
 * Kernel: Qwen3.5-9B Text Encoder Ops (W4A8 GPTQ Dequant, SwiGLU, Causal Conv1d+SiLU)
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31, V-01, V-10, ADR-0001
 *
 * Ops:
 *   1) dequant_asym_w4a8_kernel:
 *        weight_packed: uint8 [rows, cols/2] (2x 4-bit indices per byte: lo = even col, hi = odd col)
 *        codebook:      fp32  [16]
 *        s_channel:     fp32  [rows]
 *        s_rel:         fp8_e4m3 [rows, cols/16]
 *        out[r, c] = codebook[q] * s_channel[r] * fp8_e4m3_to_f32(s_rel[r, c / 16])
 *   2) swiglu_pair_kernel:
 *        out[i] = silu(gate[i]) * up[i]
 *   3) causal_conv1d_silu_kernel:
 *        Depthwise causal 1D convolution (kernel_size = 4) + SiLU for Gated DeltaNet linear_attn
 *        x: [seq, channels], weight: [channels, 4] -> out: [seq, channels]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; dequantization and transcendental math strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic (zero atomicAdd).
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <nvtx3/nvToolsExt.h>

#include <cmath>
#include <cstdint>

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
__global__ __launch_bounds__(256) void dequant_asym_w4a8_kernel(
    const uint8_t* __restrict__ weight_packed, // [rows, cols/2]
    const float* __restrict__ codebook,        // [16]
    const float* __restrict__ s_channel,       // [rows]
    const uint8_t* __restrict__ s_rel_fp8,     // [rows, cols/16] (FP8 E4M3FN)
    T* __restrict__ out,                       // [rows, cols]
    int rows,
    int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int r = static_cast<int>(idx / static_cast<size_t>(cols));
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));

    const uint8_t packed = weight_packed[static_cast<size_t>(r) * (cols >> 1) + (c >> 1)];
    const uint8_t nibble = (c & 1) == 0 ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);

    __nv_fp8_e4m3 sr_raw;
    sr_raw.__x = s_rel_fp8[static_cast<size_t>(r) * (cols >> 4) + (c >> 4)];
    const float s_rel = static_cast<float>(sr_raw);

    const float val = codebook[nibble] * s_channel[r] * s_rel;
    out[idx] = from_f32<T>(val);
}

template <typename T>
__global__ __launch_bounds__(256) void swiglu_pair_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = to_f32(gate[idx]);
    const float u = to_f32(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = from_f32<T>(silu_g * u);
}

template <typename T>
__global__ __launch_bounds__(256) void causal_conv1d_k4_silu_kernel(
    const T* __restrict__ x,      // [seq, channels]
    const T* __restrict__ weight, // [channels, 4]
    T* __restrict__ out,          // [seq, channels]
    int seq_len,
    int channels) {
    const size_t total = static_cast<size_t>(seq_len) * channels;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int s = static_cast<int>(idx / static_cast<size_t>(channels));
    const int c = static_cast<int>(idx % static_cast<size_t>(channels));

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_s = s - (3 - k);
        if (src_s >= 0) {
            acc += to_f32(x[static_cast<size_t>(src_s) * channels + c]) *
                   to_f32(weight[static_cast<size_t>(c) * 4 + k]);
        }
    }
    const float silu = acc / (1.0f + expf(-acc));
    out[idx] = from_f32<T>(silu);
}

} // namespace

mx_status launch_dequant_asym_w4a8(
    cudaStream_t stream,
    int32_t out_dtype,
    const uint8_t* weight_packed,
    const float* codebook,
    const float* s_channel,
    const uint8_t* s_rel_fp8,
    void* out,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 16) != 0 || !weight_packed || !codebook || !s_channel || !s_rel_fp8 || !out) {
        mx::detail::set_last_error("invalid arguments to launch_dequant_asym_w4a8");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.dequant_asym_w4a8");
    const size_t total = static_cast<size_t>(rows) * cols;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    if (out_dtype == MX_DTYPE_F32) {
        dequant_asym_w4a8_kernel<float><<<grid, 256, 0, stream>>>(
            weight_packed, codebook, s_channel, s_rel_fp8, static_cast<float*>(out), rows, cols);
    } else if (out_dtype == MX_DTYPE_BF16) {
        dequant_asym_w4a8_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            weight_packed, codebook, s_channel, s_rel_fp8, static_cast<__nv_bfloat16*>(out), rows, cols);
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported out_dtype for dequant_asym_w4a8");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "dequant_asym_w4a8_kernel");
}

mx_status launch_swiglu_pair(
    cudaStream_t stream,
    int32_t dtype,
    const void* gate,
    const void* up,
    void* out,
    int64_t count) noexcept {
    if (count <= 0 || !gate || !up || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("llm.swiglu");
    const size_t n = static_cast<size_t>(count);
    const dim3 grid(static_cast<unsigned int>((n + 255) / 256));
    if (dtype == MX_DTYPE_F32) {
        swiglu_pair_kernel<float><<<grid, 256, 0, stream>>>(
            static_cast<const float*>(gate), static_cast<const float*>(up), static_cast<float*>(out), n);
    } else if (dtype == MX_DTYPE_BF16) {
        swiglu_pair_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up), static_cast<__nv_bfloat16*>(out), n);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "swiglu_pair_kernel");
}

mx_status launch_causal_conv1d_k4_silu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* weight,
    void* out,
    int32_t seq_len,
    int32_t channels) noexcept {
    if (seq_len <= 0 || channels <= 0 || !x || !weight || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("llm.causal_conv1d_k4_silu");
    const size_t total = static_cast<size_t>(seq_len) * channels;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    if (dtype == MX_DTYPE_F32) {
        causal_conv1d_k4_silu_kernel<float><<<grid, 256, 0, stream>>>(
            static_cast<const float*>(x), static_cast<const float*>(weight), static_cast<float*>(out), seq_len, channels);
    } else if (dtype == MX_DTYPE_BF16) {
        causal_conv1d_k4_silu_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight), static_cast<__nv_bfloat16*>(out), seq_len, channels);
    } else {
        nvtxRangePop();
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "causal_conv1d_k4_silu_kernel");
}

} // namespace mx::kernels
