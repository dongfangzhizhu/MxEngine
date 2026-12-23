#include "kernels/mx_kernels.hpp"
#include "core/mx_internal.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nvtx3/nvToolsExt.h>

#include <cmath>
#include <cstdint>

namespace mx::kernels {
namespace {

__device__ __forceinline__ float decode_fp8_e4m3_reg(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf(static_cast<float>(mant), -9);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f; // OCP E4M3FN NaN -> clamp safe
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float decode_fp8_e5m2_reg(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x3u;
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf(static_cast<float>(mant), -16);
    } else if (exp == 31u) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.25f, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

// Fused register-level W8A16 FP8 GEMM (Audit H04):
// Computes C[M, N] = alpha * (A_bf16[M, K] @ dequant_in_registers(B_fp8[N, K], scale)^T) + beta * C[M, N]
// ZERO temporary BF16 weight buffer in global memory! Supports scale_mode:
//   0 = unscaled, 1 = scalar F32[1], 2 = per-row F32[N], 3 = 128x128 blockwise F32[ceil(N/128)*ceil(K/128)].
// Works on ALL SM architectures (sm_80/86/89/90) and ANY M, N, K alignment!
// Tiled 32x32 output block with K-tile=32 in shared memory; weights unpacked directly in registers on load.
template <bool IsE5M2>
__global__ __launch_bounds__(256) void fused_w8a16_fp8_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const uint8_t* __restrict__ B_fp8,     // [N, K]
    const float* __restrict__ scale_f32,   // nullable
    __nv_bfloat16* __restrict__ C,         // [M, N]
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_mode,
    float alpha,
    float beta)
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x; // 0..255 (16x16 threads -> 2x2 output per thread)
    const int ty = tid >> 4;     // 0..15 -> rows 2*ty, 2*ty+1
    const int tx = tid & 15;     // 0..15 -> cols 2*tx, 2*tx+1

    const int32_t col_blocks = (K + 127) >> 7;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    const float scalar_scale = (scale_mode == 1 && scale_f32 != nullptr) ? scale_f32[0] : 1.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A tile [32, 32] -> 4 elements per thread
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rm = elem >> 5;
            const int ck = elem & 31;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
            sA[rm][ck] = (gm < M && gk < K) ? __bfloat162float(A[static_cast<int64_t>(gm) * K + gk]) : 0.0f;
        }

        // Load + register-dequantize B_fp8 tile [32, 32] -> 4 elements per thread (ZERO global BF16 scratch!)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rn = elem >> 5;
            const int ck = elem & 31;
            const int gn = block_n + rn;
            const int gk = k0 + ck;
            float bv = 0.0f;
            if (gn < N && gk < K) {
                const uint8_t bits = B_fp8[static_cast<int64_t>(gn) * K + gk];
                bv = IsE5M2 ? decode_fp8_e5m2_reg(bits) : decode_fp8_e4m3_reg(bits);
                if (scale_mode == 1) {
                    bv *= scalar_scale;
                } else if (scale_mode == 2 && scale_f32 != nullptr) {
                    bv *= scale_f32[gn];
                } else if (scale_mode == 3 && scale_f32 != nullptr) {
                    bv *= scale_f32[(gn >> 7) * col_blocks + (gk >> 7)];
                }
            }
            sB[rn][ck] = bv;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float a0 = sA[ty * 2][kk];
            const float a1 = sA[ty * 2 + 1][kk];
            const float b0 = sB[tx * 2][kk];
            const float b1 = sB[tx * 2 + 1][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    const int gm0 = block_m + ty * 2;
    const int gm1 = gm0 + 1;
    const int gn0 = block_n + tx * 2;
    const int gn1 = gn0 + 1;

    auto store = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            const int64_t idx = static_cast<int64_t>(gm) * N + gn;
            float out = alpha * val;
            if (beta != 0.0f) out += beta * __bfloat162float(C[idx]);
            C[idx] = __float2bfloat16(out);
        }
    };
    store(gm0, gn0, acc00);
    store(gm0, gn1, acc01);
    store(gm1, gn0, acc10);
    store(gm1, gn1, acc11);
}

// Fused register-level W8A8 FP8 fallback GEMM for < sm_89 or non-16-aligned dimensions (Audit H04):
// Computes C_bf16[M, N] = alpha * (dequant(A_fp8, a_scale) @ dequant(B_fp8, b_scale)^T) + beta * C
__global__ __launch_bounds__(256) void fused_fp8_fp8_fallback_gemm_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ b_scale,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t a_is_e5m2,
    int32_t b_is_e5m2,
    float alpha,
    float beta)
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const float sa = (a_scale != nullptr) ? a_scale[0] : 1.0f;
    const float sb = (b_scale != nullptr) ? b_scale[0] : 1.0f;
    const float eff_alpha = alpha * sa * sb;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rm = elem >> 5;
            const int ck = elem & 31;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
            float av = 0.0f;
            if (gm < M && gk < K) {
                const uint8_t bits = A_fp8[static_cast<int64_t>(gm) * K + gk];
                av = a_is_e5m2 ? decode_fp8_e5m2_reg(bits) : decode_fp8_e4m3_reg(bits);
            }
            sA[rm][ck] = av;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rn = elem >> 5;
            const int ck = elem & 31;
            const int gn = block_n + rn;
            const int gk = k0 + ck;
            float bv = 0.0f;
            if (gn < N && gk < K) {
                const uint8_t bits = B_fp8[static_cast<int64_t>(gn) * K + gk];
                bv = b_is_e5m2 ? decode_fp8_e5m2_reg(bits) : decode_fp8_e4m3_reg(bits);
            }
            sB[rn][ck] = bv;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float a0 = sA[ty * 2][kk];
            const float a1 = sA[ty * 2 + 1][kk];
            const float b0 = sB[tx * 2][kk];
            const float b1 = sB[tx * 2 + 1][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    const int gm0 = block_m + ty * 2;
    const int gm1 = gm0 + 1;
    const int gn0 = block_n + tx * 2;
    const int gn1 = gn0 + 1;
    auto store = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            const int64_t idx = static_cast<int64_t>(gm) * N + gn;
            float out = eff_alpha * val;
            if (beta != 0.0f) out += beta * __bfloat162float(C[idx]);
            C[idx] = __float2bfloat16(out);
        }
    };
    store(gm0, gn0, acc00);
    store(gm0, gn1, acc01);
    store(gm1, gn0, acc10);
    store(gm1, gn1, acc11);
}

// Fused register-level W4A16 AWQ & GPTQ INT4 GEMM (Audit H04):
// Unpacks 4-bit weights (8 nibbles per uint32) directly in registers/shared tile with ZERO BF16 weight scratch!
// Layout:
//   - AWQ  (format = 0): qweight_u32 [N, K/8] (row-major, nibble shift = awq_order[j]*4: 0,4,1,5,2,6,3,7 or linear k),
//                        scales_bf16 [N, K/group_size], qzeros_u32 [N, (K/group_size + 7)/8] (optional; if null -> zero=8).
//   - GPTQ (format = 1): qweight_u32 [N, K/8] (row-major, sequential 4-bit nibbles),
//                        scales_bf16 [N, K/group_size], qzeros_u32 [N, (K/group_size + 7)/8] (stored as zero-1 in GPTQ v1; if null -> zero=8).
__device__ __forceinline__ int32_t unpack_nibble(uint32_t word, int32_t lane, int32_t format) {
    // AWQ interleave order within each uint32: [0, 2, 4, 6, 1, 3, 5, 7] -> bit shift
    static constexpr uint8_t kAwqShifts[8] = { 0, 16, 4, 20, 8, 24, 12, 28 };
    const uint32_t shift = (format == 0) ? static_cast<uint32_t>(kAwqShifts[lane & 7]) : static_cast<uint32_t>((lane & 7) << 2);
    return static_cast<int32_t>((word >> shift) & 0xFu);
}

__global__ __launch_bounds__(256) void fused_w4a16_awq_gptq_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,        // [M, K]
    const uint32_t* __restrict__ qweight_u32,   // [N, K / 8]
    const __nv_bfloat16* __restrict__ scales,   // [N, num_groups]
    const uint32_t* __restrict__ qzeros_u32,    // nullable [N, ceil(num_groups / 8)]
    __nv_bfloat16* __restrict__ C,              // [M, N]
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t format)                             // 0 = AWQ, 1 = GPTQ
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int32_t k_words = K >> 3;
    const int32_t num_groups = (K + group_size - 1) / group_size;
    const int32_t z_words = (num_groups + 7) >> 3;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rm = elem >> 5;
            const int ck = elem & 31;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
            sA[rm][ck] = (gm < M && gk < K) ? __bfloat162float(A[static_cast<int64_t>(gm) * K + gk]) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int elem = tid + i * 256;
            const int rn = elem >> 5;
            const int ck = elem & 31;
            const int gn = block_n + rn;
            const int gk = k0 + ck;
            float bv = 0.0f;
            if (gn < N && gk < K) {
                const uint32_t w = qweight_u32[static_cast<int64_t>(gn) * k_words + (gk >> 3)];
                const int32_t q = unpack_nibble(w, gk & 7, format);
                const int32_t grp = gk / group_size;
                const float sc = __bfloat162float(scales[static_cast<int64_t>(gn) * num_groups + grp]);
                int32_t zp = 8;
                if (qzeros_u32 != nullptr) {
                    const uint32_t zw = qzeros_u32[static_cast<int64_t>(gn) * z_words + (grp >> 3)];
                    zp = unpack_nibble(zw, grp & 7, format);
                    if (format == 1) zp += 1; // GPTQ v1 stores zero_point - 1
                }
                bv = static_cast<float>(q - zp) * sc;
            }
            sB[rn][ck] = bv;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float a0 = sA[ty * 2][kk];
            const float a1 = sA[ty * 2 + 1][kk];
            const float b0 = sB[tx * 2][kk];
            const float b1 = sB[tx * 2 + 1][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    const int gm0 = block_m + ty * 2;
    const int gm1 = gm0 + 1;
    const int gn0 = block_n + tx * 2;
    const int gn1 = gn0 + 1;
    if (gm0 < M && gn0 < N) C[static_cast<int64_t>(gm0) * N + gn0] = __float2bfloat16(acc00);
    if (gm0 < M && gn1 < N) C[static_cast<int64_t>(gm0) * N + gn1] = __float2bfloat16(acc01);
    if (gm1 < M && gn0 < N) C[static_cast<int64_t>(gm1) * N + gn0] = __float2bfloat16(acc10);
    if (gm1 < M && gn1 < N) C[static_cast<int64_t>(gm1) * N + gn1] = __float2bfloat16(acc11);
}

__global__ __launch_bounds__(256) void add_inplace_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t count)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] += src[idx];
}

} // namespace

mx_status launch_fused_w8a16_fp8_gemm(
    cudaStream_t stream,
    const void* a_bf16,
    const void* b_fp8,
    const float* b_scale_f32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t fp8_dtype,
    int32_t scale_mode,
    float alpha,
    float beta) noexcept
{
    if (!a_bf16 || !b_fp8 || !c_bf16 || m <= 0 || n <= 0 || k <= 0) return MX_ERR_INVALID_ARGUMENT;
    if (scale_mode < 0 || scale_mode > 3) return MX_ERR_INVALID_ARGUMENT;
    if (scale_mode > 0 && !b_scale_f32) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("quant.fused_w8a16_fp8_gemm");
    const dim3 grid(static_cast<unsigned int>((n + 31) / 32), static_cast<unsigned int>((m + 31) / 32));
    if (fp8_dtype == MX_DTYPE_FP8_E5M2) {
        fused_w8a16_fp8_gemm_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a_bf16),
            static_cast<const uint8_t*>(b_fp8),
            b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16),
            m, n, k, scale_mode, alpha, beta);
    } else {
        fused_w8a16_fp8_gemm_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a_bf16),
            static_cast<const uint8_t*>(b_fp8),
            b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16),
            m, n, k, scale_mode, alpha, beta);
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fused_w8a16_fp8_gemm_kernel");
}

mx_status launch_fused_fp8_fp8_fallback_gemm(
    cudaStream_t stream,
    const void* a_fp8,
    const float* a_scale_f32,
    const void* b_fp8,
    const float* b_scale_f32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype_a,
    int32_t dtype_b,
    float alpha,
    float beta) noexcept
{
    if (!a_fp8 || !b_fp8 || !c_bf16 || m <= 0 || n <= 0 || k <= 0) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("quant.fused_fp8_fallback_gemm");
    const dim3 grid(static_cast<unsigned int>((n + 31) / 32), static_cast<unsigned int>((m + 31) / 32));
    fused_fp8_fp8_fallback_gemm_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(a_fp8), a_scale_f32,
        static_cast<const uint8_t*>(b_fp8), b_scale_f32,
        static_cast<__nv_bfloat16*>(c_bf16),
        m, n, k,
        dtype_a == MX_DTYPE_FP8_E5M2 ? 1 : 0,
        dtype_b == MX_DTYPE_FP8_E5M2 ? 1 : 0,
        alpha, beta);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fused_fp8_fp8_fallback_gemm_kernel");
}

mx_status launch_fused_w4a16_awq_gptq_gemm(
    cudaStream_t stream,
    const void* a_bf16,
    const void* qweight_u32,
    const void* scales_bf16,
    const void* qzeros_u32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t format) noexcept
{
    if (!a_bf16 || !qweight_u32 || !scales_bf16 || !c_bf16 ||
        m <= 0 || n <= 0 || k <= 0 || (k % 8) != 0 || group_size <= 0 || (format != 0 && format != 1)) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA(format == 0 ? "quant.fused_w4a16_awq_gemm" : "quant.fused_w4a16_gptq_gemm");
    const dim3 grid(static_cast<unsigned int>((n + 31) / 32), static_cast<unsigned int>((m + 31) / 32));
    fused_w4a16_awq_gptq_gemm_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const uint32_t*>(qweight_u32),
        static_cast<const __nv_bfloat16*>(scales_bf16),
        static_cast<const uint32_t*>(qzeros_u32),
        static_cast<__nv_bfloat16*>(c_bf16),
        m, n, k, group_size, format);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "fused_w4a16_awq_gptq_gemm_kernel");
}

mx_status launch_add_inplace_f32(
    cudaStream_t stream,
    float* dst,
    const float* src,
    int64_t count) noexcept
{
    if (!dst || !src || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    const dim3 grid(static_cast<unsigned int>((count + 255) / 256));
    add_inplace_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, count);
    return mx::detail::map_cuda_error(cudaGetLastError(), "add_inplace_f32_kernel");
}

} // namespace mx::kernels
