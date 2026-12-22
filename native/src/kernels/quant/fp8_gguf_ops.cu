#include "core/mx_internal.hpp"
#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nvtx3/nvToolsExt.h>

#include <cstdint>

namespace mx::kernels {
namespace {

// Exact OCP FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa; 0x7F/0xFF=NaN, no Inf) -> float32
__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        // Subnormal: (-1)^sign * 2^(-6) * (mant / 8) = mant * 2^(-9)
        float v = ldexpf(static_cast<float>(mant), -9);
        return sign ? -v : v;
    }
    if (exp == 0xFu && mant == 0x7u) {
        return 0.0f; // clamp NaN defensively in weight dequant
    }
    // Normal: (-1)^sign * 2^(exp - 7) * (1 + mant / 8)
    float v = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}

// Exact IEEE FP8 E5M2 (1 sign, 5 exponent bias=15, 2 mantissa) -> float32
__device__ __forceinline__ float decode_fp8_e5m2(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x3u;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        // Subnormal: (-1)^sign * 2^(-14) * (mant / 4) = mant * 2^(-16)
        float v = ldexpf(static_cast<float>(mant), -16);
        return sign ? -v : v;
    }
    if (exp == 0x1Fu) {
        return 0.0f; // Inf/NaN guarded
    }
    // Normal: (-1)^sign * 2^(exp - 15) * (1 + mant / 4)
    float v = ldexpf(1.0f + static_cast<float>(mant) * 0.25f, static_cast<int>(exp) - 15);
    return sign ? -v : v;
}

__global__ __launch_bounds__(256) void dequant_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scale_f32,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t cols,
    int32_t is_e5m2,
    int32_t scale_mode)
{
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint8_t b = src[idx];
    float v = is_e5m2 ? decode_fp8_e5m2(b) : decode_fp8_e4m3fn(b);
    if (scale_f32 != nullptr) {
        if (scale_mode == 1) {
            v *= scale_f32[0];
        } else if (scale_mode == 2) {
            const int32_t r = static_cast<int32_t>(idx / cols);
            v *= scale_f32[r];
        }
    }
    out[idx] = __float2bfloat16(v);
}

// GGUF Q8_0 block (32 elements = 34 bytes: fp16 d + int8 qs[32])
__global__ __launch_bounds__(256) void dequant_q8_0_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t elem_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = elem_idx >> 5;
    if (b >= num_blocks) return;
    const int32_t j = static_cast<int32_t>(elem_idx & 31);

    const uint8_t* blk = blocks + b * 34;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const int8_t q = static_cast<int8_t>(blk[2 + j]);
    out[elem_idx] = __float2bfloat16(d * static_cast<float>(q));
}

// GGUF Q4_0 block (32 elements = 18 bytes: fp16 d + uint8 qs[16], low nibbles -> 0..15, high nibbles -> 16..31)
__global__ __launch_bounds__(256) void dequant_q4_0_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t elem_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = elem_idx >> 5;
    if (b >= num_blocks) return;
    const int32_t j = static_cast<int32_t>(elem_idx & 31);

    const uint8_t* blk = blocks + b * 18;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const uint8_t packed = blk[2 + (j & 15)];
    const int32_t nib = (j < 16) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
    out[elem_idx] = __float2bfloat16(d * static_cast<float>(nib - 8));
}

// GGUF Q5_K super-block (256 elements = 176 bytes):
// [0..1]   f16 d
// [2..3]   f16 dmin
// [4..15]  uint8 scales[12] (packed 6-bit scales & mins for 8 sub-blocks of 32)
// [16..47] uint8 qh[32]     (high 5th bit for each element across 8 groups of 32)
// [48..175] uint8 qs[128]   (low 4 bits, 4 pairs of 32 low/high nibbles)
__global__ __launch_bounds__(256) void dequant_q5_k_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t b = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (b >= num_blocks || tid >= 256) return;

    const uint8_t* blk = blocks + b * 176;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const uint16_t dmin_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float dmin = __half2float(*reinterpret_cast<const __half*>(&dmin_bits));

    const uint8_t* sc = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;

    const int32_t group64 = tid >> 6;          // 0..3
    const int32_t within64 = tid & 63;         // 0..63
    const int32_t sub = group64 * 2 + (within64 >= 32 ? 1 : 0); // 0..7
    const int32_t l = within64 & 31;           // 0..31

    const uint8_t q_byte = qs[group64 * 32 + l];
    const int32_t low4 = (within64 < 32) ? (q_byte & 0x0F) : ((q_byte >> 4) & 0x0F);
    const int32_t high1 = ((qh[l] >> sub) & 1) << 4;
    const int32_t q_val = low4 | high1;

    uint8_t sc_q = 0, m_q = 0;
    if (sub < 4) {
        sc_q = sc[sub] & 63;
        m_q = sc[sub + 4] & 63;
    } else {
        sc_q = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4);
        m_q = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
    }

    const float val = d * static_cast<float>(sc_q) * static_cast<float>(q_val) - dmin * static_cast<float>(m_q);
    out[b * 256 + tid] = __float2bfloat16(val);
}

// GGUF Q6_K super-block (256 elements = 210 bytes):
// [0..127]   uint8 ql[128]
// [128..191] uint8 qh[64]
// [192..207] int8  scales[16]
// [208..209] f16   d
__global__ __launch_bounds__(256) void dequant_q6_k_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t b = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (b >= num_blocks || tid >= 256) return;

    const uint8_t* blk = blocks + b * 210;
    const uint8_t* ql_all = blk;
    const uint8_t* qh_all = blk + 128;
    const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
    const uint16_t d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));

    const int32_t half128 = tid >> 7;          // 0 or 1
    const int32_t within128 = tid & 127;       // 0..127
    const int32_t q_slot = within128 >> 5;     // 0..3 (which 32-elem lane)
    const int32_t l = within128 & 31;          // 0..31
    const int32_t is = l >> 4;                 // 0 or 1

    const uint8_t* ql = ql_all + half128 * 64;
    const uint8_t* qh = qh_all + half128 * 32;
    const int8_t* sc = sc_all + half128 * 8;

    int32_t low4 = 0;
    int32_t high2 = 0;
    int8_t scale = 0;
    if (q_slot == 0) {
        low4 = ql[l] & 0x0F;
        high2 = ((qh[l] >> 0) & 3) << 4;
        scale = sc[is + 0];
    } else if (q_slot == 1) {
        low4 = ql[l + 32] & 0x0F;
        high2 = ((qh[l] >> 2) & 3) << 4;
        scale = sc[is + 2];
    } else if (q_slot == 2) {
        low4 = (ql[l] >> 4) & 0x0F;
        high2 = ((qh[l] >> 4) & 3) << 4;
        scale = sc[is + 4];
    } else {
        low4 = (ql[l + 32] >> 4) & 0x0F;
        high2 = ((qh[l] >> 6) & 3) << 4;
        scale = sc[is + 6];
    }

    const int32_t q = (low4 | high2) - 32;
    out[b * 256 + tid] = __float2bfloat16(d * static_cast<float>(scale) * static_cast<float>(q));
}

// Wan 2.1 causal 2x temporal pixel-unshuffle:
// Input:  [2*C, T_in, H, W] BF16 (channel layout [2, C, T_in, H, W] from time_conv)
// Output: [C, T_out, H, W] BF16 where T_out = 2*T_in - 1:
//   t_out = 0           <- x[0*C + c, t_in = 0, h, w]
//   t_out = 2*t_in - 1  <- x[0*C + c, t_in,     h, w]  (t_in >= 1)
//   t_out = 2*t_in      <- x[1*C + c, t_in,     h, w]  (t_in >= 1)
__global__ __launch_bounds__(256) void wan_time_unshuffle_2x_bf16_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int32_t c_out,
    int32_t t_in,
    int32_t h,
    int32_t w)
{
    const int32_t t_out = 2 * t_in - 1;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t out_thw = static_cast<int64_t>(t_out) * hw;
    const int64_t total = static_cast<int64_t>(c_out) * out_thw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx / out_thw);
    const int64_t rem = idx - static_cast<int64_t>(c) * out_thw;
    const int32_t ot = static_cast<int32_t>(rem / hw);
    const int64_t sp = rem - static_cast<int64_t>(ot) * hw;

    const int32_t it = (ot == 0) ? 0 : ((ot + 1) >> 1);
    const int32_t slot = (ot == 0) ? 0 : (((ot - 1) & 1) == 0 ? 0 : 1);
    const int32_t in_c = slot * c_out + c;
    const int64_t in_thw = static_cast<int64_t>(t_in) * hw;
    y[idx] = x[static_cast<int64_t>(in_c) * in_thw + static_cast<int64_t>(it) * hw + sp];
}

} // namespace

mx_status launch_dequant_fp8_to_bf16(
    cudaStream_t stream,
    int32_t fp8_dtype,
    const void* src_fp8,
    const float* scale_f32,
    void* out_bf16,
    int32_t rows,
    int32_t cols,
    int32_t scale_mode) noexcept
{
    if (rows <= 0 || cols <= 0 || !src_fp8 || !out_bf16) return MX_ERR_INVALID_ARGUMENT;
    if (fp8_dtype != MX_DTYPE_FP8_E4M3 && fp8_dtype != MX_DTYPE_FP8_E5M2) return MX_ERR_UNSUPPORTED;
    nvtxRangePushA(fp8_dtype == MX_DTYPE_FP8_E5M2 ? "quant.dequant_fp8_e5m2" : "quant.dequant_fp8_e4m3");
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    dequant_fp8_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(src_fp8),
        scale_f32,
        static_cast<__nv_bfloat16*>(out_bf16),
        rows, cols,
        fp8_dtype == MX_DTYPE_FP8_E5M2 ? 1 : 0,
        scale_mode);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "dequant_fp8_to_bf16_kernel");
}

mx_status launch_dequant_gguf_bf16(
    cudaStream_t stream,
    int32_t ggml_type,
    const uint8_t* blocks,
    void* out_bf16,
    int64_t num_blocks) noexcept
{
    if (!blocks || !out_bf16 || num_blocks <= 0) return MX_ERR_INVALID_ARGUMENT;
    switch (ggml_type) {
        case 12: // GGML_TYPE_Q4_K
            return launch_dequant_q4_k_m_bf16(stream, blocks, out_bf16, num_blocks);
        case 8: { // GGML_TYPE_Q8_0 (32 elems/block)
            nvtxRangePushA("quant.dequant_q8_0");
            const int64_t total = num_blocks * 32;
            const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
            dequant_q8_0_bf16_kernel<<<grid, 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q8_0_bf16_kernel");
        }
        case 2: { // GGML_TYPE_Q4_0 (32 elems/block)
            nvtxRangePushA("quant.dequant_q4_0");
            const int64_t total = num_blocks * 32;
            const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
            dequant_q4_0_bf16_kernel<<<grid, 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q4_0_bf16_kernel");
        }
        case 13: { // GGML_TYPE_Q5_K (256 elems/block)
            nvtxRangePushA("quant.dequant_q5_k");
            dequant_q5_k_bf16_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q5_k_bf16_kernel");
        }
        case 14: { // GGML_TYPE_Q6_K (256 elems/block)
            nvtxRangePushA("quant.dequant_q6_k");
            dequant_q6_k_bf16_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q6_k_bf16_kernel");
        }
        default:
            return MX_ERR_UNSUPPORTED;
    }
}

mx_status launch_wan_time_unshuffle_2x_bf16(
    cudaStream_t stream,
    const void* x_bf16,
    void* y_bf16,
    int32_t c_out,
    int32_t t_in,
    int32_t h,
    int32_t w) noexcept
{
    if (!x_bf16 || !y_bf16 || c_out <= 0 || t_in <= 0 || h <= 0 || w <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.wan_time_unshuffle_2x");
    const int64_t total = static_cast<int64_t>(c_out) * (2 * t_in - 1) * h * w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    wan_time_unshuffle_2x_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        static_cast<uint16_t*>(y_bf16),
        c_out, t_in, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "wan_time_unshuffle_2x_bf16_kernel");
}

} // namespace mx::kernels
