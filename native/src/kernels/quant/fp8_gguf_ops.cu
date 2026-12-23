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
        } else if (scale_mode == 3) {
            // 128x128 Blockwise FP8 (DeepSeek / Qwen / Flux community FP8 standard, Audit G02)
            const int32_t r = static_cast<int32_t>(idx / cols);
            const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * cols);
            const int32_t col_blocks = (cols + 127) >> 7;
            v *= scale_f32[(r >> 7) * col_blocks + (c >> 7)];
        }
    }
    out[idx] = __float2bfloat16(v);
}

// Exact portable float -> OCP FP8 E4M3FN (round-to-nearest-even, saturate to +/-448.0, no Inf)
__device__ __forceinline__ uint8_t encode_fp8_e4m3fn(float x) {
    if (isnan(x)) return 0x00u;
    const uint32_t sign = (x < 0.0f) ? 1u : 0u;
    float ax = fabsf(x);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>((sign << 7) | 0x7Eu); // max finite = 448.0
    }
    if (ax == 0.0f) {
        return static_cast<uint8_t>(sign << 7);
    }
    // Subnormal range: < 2^(-6) = 0.015625
    if (ax < 0.015625f) {
        const int32_t m = static_cast<int32_t>(rintf(ax * 512.0f)); // * 2^9
        if (m <= 0) return static_cast<uint8_t>(sign << 7);
        if (m >= 8) return static_cast<uint8_t>((sign << 7) | (1u << 3)); // rounds up to min normal
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(m));
    }
    int32_t e = 0;
    float frac = frexpf(ax, &e); // ax = frac * 2^e, frac in [0.5, 1.0)
    int32_t exp_unbiased = e - 1;
    int32_t exp_biased = exp_unbiased + 7;
    float mant_f = (frac * 2.0f - 1.0f) * 8.0f;
    int32_t mant = static_cast<int32_t>(rintf(mant_f));
    if (mant >= 8) {
        mant = 0;
        exp_biased += 1;
    }
    if (exp_biased >= 15) {
        // E4M3FN max exponent=15 only allows mant=0..6 (mant=7 is NaN)
        if (exp_biased > 15 || mant >= 7) {
            return static_cast<uint8_t>((sign << 7) | 0x7Eu);
        }
    }
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(exp_biased) << 3) | static_cast<uint32_t>(mant));
}

// Fast deterministic multi-SM vectorized absmax reduction for dynamic per-tensor FP8 scale:
// atomicMax on unsigned int bit-representation of nonnegative IEEE-754 floats is strictly monotonic,
// associative, and commutative (100% bit-exact regardless of block arrival order, saturating all SMs).
__global__ __launch_bounds__(256) void fp8_absmax_bf16_grid_kernel(
    const __nv_bfloat16* __restrict__ src,
    unsigned int* __restrict__ out_max_bits,
    int64_t total)
{
    __shared__ float smem[8];
    float local_max = 0.0f;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t vec_count = total >> 3; // 8 BF16 elements = 16 bytes (uint4)
    const uint4* __restrict__ src_vec = reinterpret_cast<const uint4*>(src);

    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        for (int64_t v = tid; v < vec_count; v += stride) {
            const uint4 pack = src_vec[v];
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(pairs[p]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        for (int64_t idx = (vec_count << 3) + tid; idx < total; idx += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[idx])));
        }
    } else {
        for (int64_t idx = tid; idx < total; idx += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[idx])));
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, offset));
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float bm = (lane < 8) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            bm = fmaxf(bm, __shfl_down_sync(0xFFFFFFFFu, bm, offset));
        }
        if (lane == 0 && bm > 0.0f) {
            atomicMax(out_max_bits, __float_as_uint(bm));
        }
    }
}

__global__ __launch_bounds__(32) void fp8_absmax_finalize_kernel(float* __restrict__ out_scale_f32)
{
    if (threadIdx.x == 0) {
        const float absmax = out_scale_f32[0];
        const float s = absmax / 448.0f;
        out_scale_f32[0] = (s > 1e-12f) ? s : 1.0f;
    }
}

__device__ __forceinline__ uint16_t pack_two_fp8_e4m3fn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    // Hardware Ada/Hopper 2x FP32 -> 2x OCP FP8 E4M3FN conversion (single PTX instruction)
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint16_t>(encode_fp8_e4m3fn(a)) |
           (static_cast<uint16_t>(encode_fp8_e4m3fn(b)) << 8);
#endif
}

__global__ __launch_bounds__(256) void quant_bf16_to_fp8_e4m3_vec4_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ scale_f32,
    uint8_t* __restrict__ out_fp8,
    int64_t total)
{
    const float inv_scale = 1.0f / scale_f32[0];
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t vec4_count = total >> 2;

    if (tid < vec4_count &&
        (reinterpret_cast<uintptr_t>(src) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(out_fp8) & 3u) == 0u) {
        const uint2 pack = reinterpret_cast<const uint2*>(src)[tid];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&pack);
        const float2 f0 = __bfloat1622float2(pairs[0]);
        const float2 f1 = __bfloat1622float2(pairs[1]);
        const uint16_t lo = pack_two_fp8_e4m3fn(f0.x * inv_scale, f0.y * inv_scale);
        const uint16_t hi = pack_two_fp8_e4m3fn(f1.x * inv_scale, f1.y * inv_scale);
        reinterpret_cast<uint32_t*>(out_fp8)[tid] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    } else if (tid < vec4_count) {
        const int64_t base = tid << 2;
        for (int j = 0; j < 4; ++j) {
            out_fp8[base + j] = encode_fp8_e4m3fn(__bfloat162float(src[base + j]) * inv_scale);
        }
    }
    const int64_t tail_idx = (vec4_count << 2) + tid;
    if (tail_idx < total) {
        out_fp8[tail_idx] = encode_fp8_e4m3fn(__bfloat162float(src[tail_idx]) * inv_scale);
    }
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

// GGUF Q3_K super-block (256 elements = 110 bytes: hmask[32], qs[64], scales[12], f16 d, Audit G02)
__global__ __launch_bounds__(256) void dequant_q3_k_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t b = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (b >= num_blocks || tid >= 256) return;

    const uint8_t* blk = blocks + b * 110;
    const uint8_t* hm = blk;
    const uint8_t* qs_all = blk + 32;
    const uint8_t* sc_raw = blk + 96;
    const uint16_t d_bits = static_cast<uint16_t>(blk[108]) | (static_cast<uint16_t>(blk[109]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));

    // Unpack 16 6-bit scales from 12 bytes (exact GGML block_q3_K layout)
    const int32_t sub = tid >> 4; // 0..15 (16 sub-blocks of 16 elements)
    int32_t scale_u6 = 0;
    if (sub < 4) {
        scale_u6 = (sc_raw[sub] & 0x0F) | (((sc_raw[8 + sub] >> 0) & 0x03) << 4);
    } else if (sub < 8) {
        scale_u6 = (sc_raw[sub] & 0x0F) | (((sc_raw[8 + (sub - 4)] >> 2) & 0x03) << 4);
    } else if (sub < 12) {
        scale_u6 = (sc_raw[sub - 8] >> 4) | (((sc_raw[8 + (sub - 8)] >> 4) & 0x03) << 4);
    } else {
        scale_u6 = (sc_raw[sub - 8] >> 4) | (((sc_raw[8 + (sub - 12)] >> 6) & 0x03) << 4);
    }
    const int32_t scale_s = scale_u6 - 32;

    const int32_t half128 = tid >> 7;        // 0 or 1
    const int32_t within128 = tid & 127;     // 0..127
    const int32_t shift_group = within128 >> 5; // 0..3 -> shift 0, 2, 4, 6
    const int32_t l = within128 & 31;        // 0..31
    const int32_t h_bit_idx = half128 * 4 + shift_group; // 0..7

    const uint8_t q_low2 = (qs_all[half128 * 32 + l] >> (shift_group * 2)) & 0x03;
    const uint8_t h_bit = (hm[l] >> h_bit_idx) & 0x01;
    const int32_t q = static_cast<int32_t>(q_low2) - (h_bit ? 0 : 4);
    out[b * 256 + tid] = __float2bfloat16(d * static_cast<float>(scale_s) * static_cast<float>(q));
}

// GGUF Q2_K super-block (256 elements = 84 bytes: scales[16], qs[64], f16 d, f16 dmin, Audit G02)
__global__ __launch_bounds__(256) void dequant_q2_k_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t b = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (b >= num_blocks || tid >= 256) return;

    const uint8_t* blk = blocks + b * 84;
    const uint8_t* scales = blk;
    const uint8_t* qs_all = blk + 16;
    const uint16_t d_bits = static_cast<uint16_t>(blk[80]) | (static_cast<uint16_t>(blk[81]) << 8);
    const uint16_t dmin_bits = static_cast<uint16_t>(blk[82]) | (static_cast<uint16_t>(blk[83]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float dmin = __half2float(*reinterpret_cast<const __half*>(&dmin_bits));

    const int32_t sub = tid >> 4; // 0..15
    const uint8_t sc_byte = scales[sub];
    const float dl = d * static_cast<float>(sc_byte & 0x0F);
    const float ml = dmin * static_cast<float>(sc_byte >> 4);

    const int32_t half128 = tid >> 7;
    const int32_t within128 = tid & 127;
    const int32_t shift_group = within128 >> 5; // 0..3
    const int32_t l = within128 & 31;
    const int32_t q2 = (qs_all[half128 * 32 + l] >> (shift_group * 2)) & 0x03;

    out[b * 256 + tid] = __float2bfloat16(dl * static_cast<float>(q2) - ml);
}

// BitsAndBytes NF4 block (64 elements = 36 bytes: f32 absmax + uint8 packed[32], Dettmers et al. QLoRA codebook, Audit G02)
__constant__ float kNf4Codebook[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};

__global__ __launch_bounds__(256) void dequant_nf4_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    const int64_t elem_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = elem_idx >> 6; // 64 elems/block
    if (b >= num_blocks) return;
    const int32_t j = static_cast<int32_t>(elem_idx & 63);

    const uint8_t* blk = blocks + b * 36;
    const uint32_t am_bits =
        static_cast<uint32_t>(blk[0]) |
        (static_cast<uint32_t>(blk[1]) << 8) |
        (static_cast<uint32_t>(blk[2]) << 16) |
        (static_cast<uint32_t>(blk[3]) << 24);
    float absmax = 0.0f;
    memcpy(&absmax, &am_bits, sizeof(float));
    const uint8_t packed = blk[4 + (j >> 1)];
    const int32_t nib = ((j & 1) == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
    out[elem_idx] = __float2bfloat16(absmax * kNf4Codebook[nib]);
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
        case 11: { // GGML_TYPE_Q3_K (256 elems/block)
            nvtxRangePushA("quant.dequant_q3_k");
            dequant_q3_k_bf16_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q3_k_bf16_kernel");
        }
        case 10: { // GGML_TYPE_Q2_K (256 elems/block)
            nvtxRangePushA("quant.dequant_q2_k");
            dequant_q2_k_bf16_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_q2_k_bf16_kernel");
        }
        case 100: { // BitsAndBytes NF4 (64 elems/block)
            nvtxRangePushA("quant.dequant_nf4");
            const int64_t total = num_blocks * 64;
            const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
            dequant_nf4_bf16_kernel<<<grid, 256, 0, stream>>>(
                blocks, static_cast<__nv_bfloat16*>(out_bf16), num_blocks);
            cudaError_t err = cudaGetLastError();
            nvtxRangePop();
            return mx::detail::map_cuda_error(err, "dequant_nf4_bf16_kernel");
        }
        default:
            return MX_ERR_UNSUPPORTED;
    }
}

mx_status launch_quant_bf16_to_fp8_e4m3(
    cudaStream_t stream,
    const void* src_bf16,
    void* out_fp8,
    float* out_scale_f32,
    int32_t rows,
    int32_t cols) noexcept
{
    if (!src_bf16 || !out_fp8 || !out_scale_f32 || rows <= 0 || cols <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("quant.quant_bf16_to_fp8_e4m3");
    const int64_t total = static_cast<int64_t>(rows) * cols;
    cudaError_t err = cudaMemsetAsync(out_scale_f32, 0, sizeof(float), stream);
    if (err != cudaSuccess) {
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "cudaMemsetAsync(fp8_scale)");
    }
    const int64_t vec8 = (total + 7) >> 3;
    const unsigned int reduce_blocks = static_cast<unsigned int>(vec8 < 256 ? 1 : ((vec8 + 255) / 256 < 256 ? (vec8 + 255) / 256 : 256));
    fp8_absmax_bf16_grid_kernel<<<reduce_blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<unsigned int*>(out_scale_f32),
        total);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "fp8_absmax_bf16_grid_kernel");
    }
    fp8_absmax_finalize_kernel<<<1, 32, 0, stream>>>(out_scale_f32);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "fp8_absmax_finalize_kernel");
    }
    const int64_t vec4 = (total + 3) >> 2;
    const dim3 grid(static_cast<unsigned int>((vec4 + 255) / 256));
    quant_bf16_to_fp8_e4m3_vec4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        out_scale_f32,
        static_cast<uint8_t*>(out_fp8),
        total);
    err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "quant_bf16_to_fp8_e4m3_vec4_kernel");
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
