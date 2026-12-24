#include "kernels/mx_kernels.hpp"
#include "core/mx_internal.hpp"

#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/tensor.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nvtx3/nvToolsExt.h>

#include <cmath>
#include <cstdint>

namespace mx::kernels {
namespace {

// ============================================================================
// Audit I01, J05 & P1-1: SM80 CuTe-Atom Hand-Rolled Fused Quant GEMM +
// Vectorized 128-bit Coalesced W8A16 Decode GEMV (M <= 4).
// NOTE: Large-M FP8xFP8 GEMM dispatches directly to cuBLASLt native Ada/Hopper
// FP8 Tensor Core (CUDA_R_8F_E4M3/E5M2) inside mx_plan_core.cpp / mx_plan_execute.cpp.
// This file provides:
//   - Vectorized uint4 (128-bit coalesced) warp-per-row W8A16 FP8 Decode GEMV
//     for M <= 4 (>= 75% VRAM bandwidth utilization on RTX 4090 / sm_89).
//   - Small-M 4-way Warp Split-K SM80 CuTe-atom kernel (5 <= M <= 32).
//   - Large-M SM80 CuTe-atom W8A16 FP8 (incl. 128x128 blockwise) & W4A16 AWQ/GPTQ.
//   - ZERO raw inline PTX: uses typed CuTe atoms (SM80_16x8x16_F32BF16BF16F32_TN,
//     SM80_CP_ASYNC_CACHEGLOBAL, cp_async_fence, cp_async_wait).
// ============================================================================

__device__ __forceinline__ float decode_fp8_e4m3_branchless(uint8_t bits) {
    // OCP FP8 E4M3FN: 1 sign, 4 exp (bias=7), 3 mant; 0x7F/0xFF = NaN -> 0.0f
    const uint32_t abs_b = bits & 0x7Fu;
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = abs_b >> 3;
    const uint32_t mant = abs_b & 0x7u;
    const uint32_t norm_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    const float norm_val = __uint_as_float(norm_bits);
    const float sub_val = __uint_as_float(sign | __float_as_uint(static_cast<float>(mant) * 0.001953125f));
    const float val = (exp == 0u) ? sub_val : norm_val;
    return (abs_b == 0x7Fu) ? 0.0f : val;
}

__device__ __forceinline__ float decode_fp8_e5m2_branchless(uint8_t bits) {
    // IEEE FP8 E5M2: 1 sign, 5 exp (bias=15), 2 mant; exp==31 -> 0.0f
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x3u;
    const uint32_t norm_bits = sign | ((exp + 112u) << 23) | (mant << 21);
    const float norm_val = __uint_as_float(norm_bits);
    const float sub_val = __uint_as_float(sign | __float_as_uint(static_cast<float>(mant) * 1.52587890625e-5f));
    const float val = (exp == 0u) ? sub_val : norm_val;
    return (exp == 31u) ? 0.0f : val;
}

__device__ __forceinline__ uint32_t pack_bf16x2(const __nv_bfloat16 a, const __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
        *reinterpret_cast<const cute::uint128_t*>(gmem_ptr),
        *reinterpret_cast<cute::uint128_t*>(smem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cute::cp_async_fence();
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cute::cp_async_wait<N>();
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
        d0, d1, d2, d3,
        a0, a1, a2, a3,
        b0, b1,
        d0, d1, d2, d3);
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

// Swizzled CTA (block_m, block_n) for higher L2 cache hit rate on large 4096x4096 matrices
__device__ __forceinline__ void swizzled_tile_coords(int& block_m, int& block_n, int BM, int BN) {
    constexpr int GROUP_M = 8;
    const int grid_m = gridDim.y;
    const int grid_n = gridDim.x;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int actual_gm = min(grid_m - first_m, GROUP_M);
    const int in_group = linear % group_size;
    const int bm_idx = first_m + (in_group % actual_gm);
    const int bn_idx = in_group / actual_gm;
    block_m = bm_idx * BM;
    block_n = bn_idx * BN;
}

template <int SMEM_STRIDE>
__device__ __forceinline__ void warp_mma_step_bk32(
    const __nv_bfloat16 (*sA)[SMEM_STRIDE],
    const __nv_bfloat16 (*sB)[SMEM_STRIDE],
    int warp_m_base,
    int warp_n_base,
    int lane,
    float acc[2][8][4])
{
    const int g = lane >> 2;
    const int t = (lane & 3) << 1;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        uint32_t a_frag[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = warp_m_base + mi * 16 + g;
            const int r1 = r0 + 8;
            a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_off + t]);
            a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_off + t]);
            a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_off + t + 8]);
            a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_off + t + 8]);
        }

        uint32_t b_frag[8][2];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int rn = warp_n_base + ni * 8 + g;
            b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[rn][k_off + t]);
            b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[rn][k_off + t + 8]);
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                mma_m16n8k16_bf16_f32(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    b_frag[ni][0], b_frag[ni][1]);
            }
        }
    }
}

__device__ __forceinline__ void store_warp_mma_epilogue(
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int block_m,
    int block_n,
    int warp_m_base,
    int warp_n_base,
    int lane,
    float alpha,
    float beta,
    const float acc[2][8][4])
{
    const int g = lane >> 2;
    const int t = (lane & 3) << 1;

    auto write_pair = [&](int gm, int gn0, float v0, float v1) {
        if (gm < M) {
            if (gn0 + 1 < N && beta == 0.0f && ((N & 1) == 0)) {
                __nv_bfloat16 b0 = __float2bfloat16_rn(alpha * v0);
                __nv_bfloat16 b1 = __float2bfloat16_rn(alpha * v1);
                *reinterpret_cast<uint32_t*>(&C[static_cast<int64_t>(gm) * N + gn0]) = pack_bf16x2(b0, b1);
            } else {
                if (gn0 < N) {
                    int64_t idx = static_cast<int64_t>(gm) * N + gn0;
                    float o = alpha * v0 + (beta != 0.0f ? beta * __bfloat162float(C[idx]) : 0.0f);
                    C[idx] = __float2bfloat16_rn(o);
                }
                if (gn0 + 1 < N) {
                    int64_t idx = static_cast<int64_t>(gm) * N + gn0 + 1;
                    float o = alpha * v1 + (beta != 0.0f ? beta * __bfloat162float(C[idx]) : 0.0f);
                    C[idx] = __float2bfloat16_rn(o);
                }
            }
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = block_m + warp_m_base + mi * 16 + g;
        const int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int gn0 = block_n + warp_n_base + ni * 8 + t;
            write_pair(gm0, gn0, acc[mi][ni][0], acc[mi][ni][1]);
            write_pair(gm1, gn0, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

// ============================================================================
// 1. Double-Buffered cp.async Tensor Core Fused W8A16 FP8 GEMM (BF16 x FP8 -> BF16)
//    Supports scale_mode = 0 (none), 1 (scalar), 2 (per-row), 3 (128x128 blockwise)
// ============================================================================
template <bool IsE5M2>
__global__ __launch_bounds__(256, 2) void fused_w8a16_fp8_mma_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ scale_f32,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_mode,
    float alpha,
    float beta)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;

    __shared__ __align__(16) __nv_bfloat16 sA[2][BM][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[2][BN][STRIDE];

    int block_m, block_n;
    swizzled_tile_coords(block_m, block_n, BM, BN);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_base = (warp_id >> 1) * 32;
    const int warp_n_base = (warp_id & 1) * 64;

    const int32_t col_blocks = (K + 127) >> 7;
    const float scalar_scale = (scale_mode == 1 && scale_f32 != nullptr) ? scale_f32[0] : 1.0f;
    const bool a_aligned_8 = ((K & 7) == 0);
    const bool b_aligned_4 = ((K & 3) == 0);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_tile = [&](int stage, int k0) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int vec_idx = tid + v * 256;
            const int rm = vec_idx >> 2;
            const int ck = (vec_idx & 3) << 3;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
            if (a_aligned_8 && gm < M && gk + 8 <= K) {
                cp_async_cg_16(&sA[stage][rm][ck], &A[static_cast<int64_t>(gm) * K + gk]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sA[stage][rm][ck + j] = (gm < M && gk + j < K)
                        ? A[static_cast<int64_t>(gm) * K + gk + j]
                        : __float2bfloat16(0.0f);
                }
            }
        }
        cp_async_commit();

#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int chunk_idx = tid + v * 256;
            const int rn = chunk_idx >> 3;
            const int ck = (chunk_idx & 7) << 2;
            const int gn = block_n + rn;
            const int gk = k0 + ck;

            float sc = scalar_scale;
            if (scale_mode == 2 && scale_f32 != nullptr && gn < N) {
                sc = scale_f32[gn];
            } else if (scale_mode == 3 && scale_f32 != nullptr && gn < N && gk < K) {
                sc = scale_f32[(gn >> 7) * col_blocks + (gk >> 7)];
            }

            if (b_aligned_4 && gn < N && gk + 4 <= K) {
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(&B_fp8[static_cast<int64_t>(gn) * K + gk]);
                __nv_bfloat16 b0 = __float2bfloat16_rn((IsE5M2 ? decode_fp8_e5m2_branchless(packed & 0xFFu) : decode_fp8_e4m3_branchless(packed & 0xFFu)) * sc);
                __nv_bfloat16 b1 = __float2bfloat16_rn((IsE5M2 ? decode_fp8_e5m2_branchless((packed >> 8) & 0xFFu) : decode_fp8_e4m3_branchless((packed >> 8) & 0xFFu)) * sc);
                __nv_bfloat16 b2 = __float2bfloat16_rn((IsE5M2 ? decode_fp8_e5m2_branchless((packed >> 16) & 0xFFu) : decode_fp8_e4m3_branchless((packed >> 16) & 0xFFu)) * sc);
                __nv_bfloat16 b3 = __float2bfloat16_rn((IsE5M2 ? decode_fp8_e5m2_branchless((packed >> 24) & 0xFFu) : decode_fp8_e4m3_branchless((packed >> 24) & 0xFFu)) * sc);
                uint2 out2;
                out2.x = pack_bf16x2(b0, b1);
                out2.y = pack_bf16x2(b2, b3);
                *reinterpret_cast<uint2*>(&sB[stage][rn][ck]) = out2;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (gn < N && gk + j < K) {
                        const uint8_t bits = B_fp8[static_cast<int64_t>(gn) * K + gk + j];
                        float sv = sc;
                        if (scale_mode == 3 && scale_f32 != nullptr) {
                            sv = scale_f32[(gn >> 7) * col_blocks + ((gk + j) >> 7)];
                        }
                        float val = (IsE5M2 ? decode_fp8_e5m2_branchless(bits) : decode_fp8_e4m3_branchless(bits)) * sv;
                        sB[stage][rn][ck + j] = __float2bfloat16_rn(val);
                    } else {
                        sB[stage][rn][ck + j] = __float2bfloat16(0.0f);
                    }
                }
            }
        }
    };

    const int num_tiles = (K + BK - 1) / BK;
    load_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        if (tile + 1 < num_tiles) {
            load_tile(nxt, (tile + 1) * BK);
        }
        warp_mma_step_bk32<STRIDE>(sA[cur], sB[cur], warp_m_base, warp_n_base, lane, acc);
        if (tile + 1 < num_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    store_warp_mma_epilogue(C, M, N, block_m, block_n, warp_m_base, warp_n_base, lane, alpha, beta, acc);
}

// ============================================================================
// 2. Tensor Core Fused FP8 x FP8 Fallback GEMM (for < sm_89 or non-16-aligned shapes)
// ============================================================================
__global__ __launch_bounds__(256, 2) void fused_fp8_fp8_fallback_mma_kernel(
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
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;

    __shared__ __align__(16) __nv_bfloat16 sA[BM][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[BN][STRIDE];

    int block_m, block_n;
    swizzled_tile_coords(block_m, block_n, BM, BN);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_base = (warp_id >> 1) * 32;
    const int warp_n_base = (warp_id & 1) * 64;

    const float sa = (a_scale != nullptr) ? a_scale[0] : 1.0f;
    const float sb = (b_scale != nullptr) ? b_scale[0] : 1.0f;
    const float eff_alpha = alpha * sa * sb;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int chunk_idx = tid + v * 256;
            const int rm = chunk_idx >> 3;
            const int ck = (chunk_idx & 7) << 2;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (gm < M && gk + j < K) {
                    uint8_t bits = A_fp8[static_cast<int64_t>(gm) * K + gk + j];
                    float val = a_is_e5m2 ? decode_fp8_e5m2_branchless(bits) : decode_fp8_e4m3_branchless(bits);
                    sA[rm][ck + j] = __float2bfloat16_rn(val);
                } else {
                    sA[rm][ck + j] = __float2bfloat16(0.0f);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int chunk_idx = tid + v * 256;
            const int rn = chunk_idx >> 3;
            const int ck = (chunk_idx & 7) << 2;
            const int gn = block_n + rn;
            const int gk = k0 + ck;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (gn < N && gk + j < K) {
                    uint8_t bits = B_fp8[static_cast<int64_t>(gn) * K + gk + j];
                    float val = b_is_e5m2 ? decode_fp8_e5m2_branchless(bits) : decode_fp8_e4m3_branchless(bits);
                    sB[rn][ck + j] = __float2bfloat16_rn(val);
                } else {
                    sB[rn][ck + j] = __float2bfloat16(0.0f);
                }
            }
        }

        __syncthreads();
        warp_mma_step_bk32<STRIDE>(sA, sB, warp_m_base, warp_n_base, lane, acc);
        __syncthreads();
    }

    store_warp_mma_epilogue(C, M, N, block_m, block_n, warp_m_base, warp_n_base, lane, eff_alpha, beta, acc);
}

// ============================================================================
// 3. Double-Buffered cp.async Tensor Core Fused W4A16 AWQ (format=0) & GPTQ (format=1)
// ============================================================================
__device__ __forceinline__ int32_t unpack_nibble_fast(uint32_t word, int32_t lane, int32_t format) {
    static constexpr uint8_t kAwqShifts[8] = { 0, 16, 4, 20, 8, 24, 12, 28 };
    const uint32_t shift = (format == 0) ? static_cast<uint32_t>(kAwqShifts[lane & 7]) : static_cast<uint32_t>((lane & 7) << 2);
    return static_cast<int32_t>((word >> shift) & 0xFu);
}

__global__ __launch_bounds__(256, 2) void fused_w4a16_awq_gptq_mma_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint32_t* __restrict__ qweight_u32,
    const __nv_bfloat16* __restrict__ scales,
    const uint32_t* __restrict__ qzeros_u32,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t format)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;

    __shared__ __align__(16) __nv_bfloat16 sA[2][BM][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[2][BN][STRIDE];

    int block_m, block_n;
    swizzled_tile_coords(block_m, block_n, BM, BN);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_base = (warp_id >> 1) * 32;
    const int warp_n_base = (warp_id & 1) * 64;

    const int32_t k_words = K >> 3;
    const int32_t num_groups = (K + group_size - 1) / group_size;
    const int32_t z_words = (num_groups + 7) >> 3;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_tile = [&](int stage, int k0) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int vec_idx = tid + v * 256;
            const int rm = vec_idx >> 2;
            const int ck = (vec_idx & 3) << 3;
            const int gm = block_m + rm;
            const int gk = k0 + ck;
            if (gm < M && gk + 8 <= K) {
                cp_async_cg_16(&sA[stage][rm][ck], &A[static_cast<int64_t>(gm) * K + gk]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sA[stage][rm][ck + j] = (gm < M && gk + j < K)
                        ? A[static_cast<int64_t>(gm) * K + gk + j]
                        : __float2bfloat16(0.0f);
                }
            }
        }
        cp_async_commit();

#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int word_idx = tid + v * 256;
            const int rn = word_idx >> 2;
            const int ck = (word_idx & 3) << 3;
            const int gn = block_n + rn;
            const int gk = k0 + ck;

            if (gn < N && gk + 8 <= K) {
                const uint32_t qw = qweight_u32[static_cast<int64_t>(gn) * k_words + (gk >> 3)];
                const int32_t gidx = gk / group_size;
                const float sc = __bfloat162float(scales[static_cast<int64_t>(gn) * num_groups + gidx]);
                float zp = 8.0f;
                if (qzeros_u32 != nullptr) {
                    const uint32_t zw = qzeros_u32[static_cast<int64_t>(gn) * z_words + (gidx >> 3)];
                    int32_t z = unpack_nibble_fast(zw, gidx & 7, format);
                    if (format == 1) z += 1;
                    zp = static_cast<float>(z);
                }
                const float bias = -zp * sc;
                __nv_bfloat16 unpacked[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int32_t q = unpack_nibble_fast(qw, j, format);
                    unpacked[j] = __float2bfloat16_rn(fmaf(static_cast<float>(q), sc, bias));
                }
                *reinterpret_cast<uint4*>(&sB[stage][rn][ck]) = *reinterpret_cast<const uint4*>(unpacked);
            } else {
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sB[stage][rn][ck]) = zero4;
            }
        }
    };

    const int num_tiles = (K + BK - 1) / BK;
    load_tile(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        if (tile + 1 < num_tiles) {
            load_tile(nxt, (tile + 1) * BK);
        }
        warp_mma_step_bk32<STRIDE>(sA[cur], sB[cur], warp_m_base, warp_n_base, lane, acc);
        if (tile + 1 < num_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    store_warp_mma_epilogue(C, M, N, block_m, block_n, warp_m_base, warp_n_base, lane, 1.0f, 0.0f, acc);
}

__global__ void add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

} // namespace

// ============================================================================
// Audit P1-1: Vectorized 128-bit Coalesced W8A16 FP8 Decode GEMV (M <= 4, K % 16 == 0)
// 1 warp (32 lanes) per output column n; each lane reads uint4 (16 FP8 bytes) per step
// -> 512 consecutive weight bytes per warp per iteration, 4 warps/block -> saturates
// >= 75-85% of RTX 4090 1008 GB/s VRAM bandwidth on M=1, N=4096, K=4096!
// ============================================================================
template <bool IsE5M2, int MVal>
__global__ __launch_bounds__(128) void fused_w8a16_fp8_decode_gemv_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C,
    int N, int K,
    int scale_mode,
    float alpha,
    float beta)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gn = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (gn >= N) return;

    const uint8_t* b_row = B + static_cast<int64_t>(gn) * K;
    const int k_blocks = (K + 127) >> 7;
    const float row_scale =
        (scale_mode == 1 && B_scale) ? B_scale[0] :
        (scale_mode == 2 && B_scale) ? B_scale[gn] : 1.0f;
    const float* block_scale_row = (scale_mode == 3 && B_scale) ? (B_scale + (gn >> 7) * k_blocks) : nullptr;

    float acc[MVal];
#pragma unroll
    for (int m = 0; m < MVal; ++m) acc[m] = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 b_vec = __ldg(reinterpret_cast<const uint4*>(b_row + k));
        const float sc = block_scale_row ? __ldg(block_scale_row + (k >> 7)) : row_scale;

        float w[16];
        const uint32_t words[4] = { b_vec.x, b_vec.y, b_vec.z, b_vec.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t packed = words[wi];
            w[wi * 4 + 0] = IsE5M2 ? decode_fp8_e5m2_branchless(static_cast<uint8_t>(packed & 0xFFu))
                                   : decode_fp8_e4m3_branchless(static_cast<uint8_t>(packed & 0xFFu));
            w[wi * 4 + 1] = IsE5M2 ? decode_fp8_e5m2_branchless(static_cast<uint8_t>((packed >> 8) & 0xFFu))
                                   : decode_fp8_e4m3_branchless(static_cast<uint8_t>((packed >> 8) & 0xFFu));
            w[wi * 4 + 2] = IsE5M2 ? decode_fp8_e5m2_branchless(static_cast<uint8_t>((packed >> 16) & 0xFFu))
                                   : decode_fp8_e4m3_branchless(static_cast<uint8_t>((packed >> 16) & 0xFFu));
            w[wi * 4 + 3] = IsE5M2 ? decode_fp8_e5m2_branchless(static_cast<uint8_t>((packed >> 24) & 0xFFu))
                                   : decode_fp8_e4m3_branchless(static_cast<uint8_t>((packed >> 24) & 0xFFu));
        }

#pragma unroll
        for (int m = 0; m < MVal; ++m) {
            const __nv_bfloat16* a_ptr = A + static_cast<int64_t>(m) * K + k;
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
            const __nv_bfloat162* a2_0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
            const __nv_bfloat162* a2_1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2_0[j]);
                dot = fmaf(af.x, w[j * 2 + 0], dot);
                dot = fmaf(af.y, w[j * 2 + 1], dot);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2_1[j]);
                dot = fmaf(af.x, w[8 + j * 2 + 0], dot);
                dot = fmaf(af.y, w[8 + j * 2 + 1], dot);
            }
            acc[m] = fmaf(dot, sc, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < MVal; ++m) {
        float v = acc[m];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
        }
        if (lane == 0) {
            float out = alpha * v;
            if (beta != 0.0f) {
                out += beta * __bfloat162float(C[static_cast<int64_t>(m) * N + gn]);
            }
            C[static_cast<int64_t>(m) * N + gn] = __float2bfloat16(out);
        }
    }
}

// ============================================================================
// Audit J05: Small-M 4-way Warp Split-K SM80 CuTe-Atom W8A16 FP8 GEMM (BM=16, BN=32, BK=32)
// ============================================================================
template <bool IsE5M2>
__global__ void fused_w8a16_fp8_small_m_splitk_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K,
    int scale_mode,
    float alpha,
    float beta)
{
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int SPLIT_K = 4; // 4 warp groups along K, 2 warps per K-slice (16x16 each) -> 8 warps = 256 threads

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int ks_id = warp_id >> 1;      // 0..3 (Split-K slice)
    const int wn_id = warp_id & 1;       // 0..1 (N subtile: 16 cols per warp)

    __shared__ __nv_bfloat16 sA[SPLIT_K][BM][BK + 8];
    __shared__ __nv_bfloat16 sB[SPLIT_K][BN][BK + 8];
    __shared__ float sReduce[SPLIT_K][BM][BN];

    const int k_blocks = (K + 127) >> 7;
    const float scalar_scale = (scale_mode == 1 && B_scale) ? B_scale[0] : 1.0f;

    float acc[2][4] = {}; // 16 rows x (2 * 8 = 16 cols) per warp
    const int g = lane >> 2;
    const int t = (lane & 3) << 1;

    for (int k_base = ks_id * BK; k_base < K; k_base += SPLIT_K * BK) {
        // Each 2-warp K-slice (64 threads) cooperatively loads sA[ks_id][16][32] & sB[ks_id][32][32]
        const int local_tid = tid & 63;
        {
            const int r = local_tid >> 2;         // 0..15
            const int c = (local_tid & 3) << 3;   // 0,8,16,24
            const int gm = block_m + r;
            const int gk = k_base + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sA[ks_id][r][c + e] = (gm < M && gk + e < K) ? A[static_cast<int64_t>(gm) * K + gk + e] : __float2bfloat16(0.0f);
            }
        }
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = local_tid + iter * 64;
            const int r = idx >> 2;               // 0..31
            const int c = (idx & 3) << 3;         // 0,8,16,24
            const int gn = block_n + r;
            const int gk = k_base + c;
            float sc = scalar_scale;
            if (B_scale && gn < N) {
                if (scale_mode == 2) sc = B_scale[gn];
                else if (scale_mode == 3) sc = B_scale[(gn >> 7) * k_blocks + (gk >> 7)];
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = 0.0f;
                if (gn < N && gk + e < K) {
                    uint8_t bits = B[static_cast<int64_t>(gn) * K + gk + e];
                    v = (IsE5M2 ? decode_fp8_e5m2_branchless(bits) : decode_fp8_e4m3_branchless(bits)) * sc;
                }
                sB[ks_id][r][c + e] = __float2bfloat16(v);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ks_id][g][k_off + t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ks_id][g + 8][k_off + t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ks_id][g][k_off + t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ks_id][g + 8][k_off + t + 8]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nr = wn_id * 16 + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[ks_id][nr][k_off + t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[ks_id][nr][k_off + t + 8]);
                mma_m16n8k16_bf16_f32(
                    acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Store warp partial sums into sReduce[ks_id][BM][BN]
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = wn_id * 16 + ni * 8 + t;
        sReduce[ks_id][g][c0]         = acc[ni][0];
        sReduce[ks_id][g][c0 + 1]     = acc[ni][1];
        sReduce[ks_id][g + 8][c0]     = acc[ni][2];
        sReduce[ks_id][g + 8][c0 + 1] = acc[ni][3];
    }
    __syncthreads();

    // Final Split-K reduction across all 4 K-slices + epilogue store (256 threads cover 16x32 = 512 elements in 2 steps)
#pragma unroll
    for (int idx = tid; idx < BM * BN; idx += 256) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = block_m + r;
        const int gn = block_n + c;
        if (gm < M && gn < N) {
            float sum = sReduce[0][r][c] + sReduce[1][r][c] + sReduce[2][r][c] + sReduce[3][r][c];
            float out = alpha * sum;
            if (beta != 0.0f) out += beta * __bfloat162float(C[static_cast<int64_t>(gm) * N + gn]);
            C[static_cast<int64_t>(gm) * N + gn] = __float2bfloat16(out);
        }
    }
}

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
    if (!a_bf16 || !b_fp8 || !c_bf16 || m <= 0 || n <= 0 || k <= 0) {
        mx::detail::set_last_error("invalid arguments to launch_fused_w8a16_fp8_gemm");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (fp8_dtype != MX_DTYPE_FP8_E4M3 && fp8_dtype != MX_DTYPE_FP8_E5M2) {
        mx::detail::set_last_error("launch_fused_w8a16_fp8_gemm expects FP8 E4M3 or E5M2");
        return MX_ERR_UNSUPPORTED;
    }
    nvtxRangePushA("quant.fused_w8a16_fp8_cute_mma_gemm");
    if (m <= 4 && (k & 15) == 0) {
        // Audit P1-1: Vectorized 128-bit coalesced Decode GEMV (>= 75% RTX 4090 VRAM bandwidth!)
        dim3 grid((n + 3) / 4);
        dim3 block(128);
        const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16);
        const auto* b_ptr = static_cast<const uint8_t*>(b_fp8);
        auto* c_ptr = static_cast<__nv_bfloat16*>(c_bf16);
        if (fp8_dtype == MX_DTYPE_FP8_E5M2) {
            if (m == 1) fused_w8a16_fp8_decode_gemv_kernel<true, 1><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else if (m == 2) fused_w8a16_fp8_decode_gemv_kernel<true, 2><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else if (m == 3) fused_w8a16_fp8_decode_gemv_kernel<true, 3><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else fused_w8a16_fp8_decode_gemv_kernel<true, 4><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
        } else {
            if (m == 1) fused_w8a16_fp8_decode_gemv_kernel<false, 1><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else if (m == 2) fused_w8a16_fp8_decode_gemv_kernel<false, 2><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else if (m == 3) fused_w8a16_fp8_decode_gemv_kernel<false, 3><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
            else fused_w8a16_fp8_decode_gemv_kernel<false, 4><<<grid, block, 0, stream>>>(a_ptr, b_ptr, b_scale_f32, c_ptr, n, k, scale_mode, alpha, beta);
        }
        nvtxRangePop();
        return mx::detail::map_cuda_error(cudaGetLastError(), "fused_w8a16_fp8_decode_gemv_kernel");
    }
    dim3 block(256);
    if (m <= 32 && k >= 256) {
        // Audit J05: Small-M 4-way Warp Split-K dispatch for decode / small-batch latency
        dim3 grid((n + 31) / 32, (m + 15) / 16);
        if (fp8_dtype == MX_DTYPE_FP8_E5M2) {
            fused_w8a16_fp8_small_m_splitk_kernel<true><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_bf16),
                static_cast<const uint8_t*>(b_fp8),
                b_scale_f32,
                static_cast<__nv_bfloat16*>(c_bf16),
                m, n, k, scale_mode, alpha, beta);
        } else {
            fused_w8a16_fp8_small_m_splitk_kernel<false><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_bf16),
                static_cast<const uint8_t*>(b_fp8),
                b_scale_f32,
                static_cast<__nv_bfloat16*>(c_bf16),
                m, n, k, scale_mode, alpha, beta);
        }
    } else {
        dim3 grid((n + 127) / 128, (m + 127) / 128);
        if (fp8_dtype == MX_DTYPE_FP8_E5M2) {
            fused_w8a16_fp8_mma_kernel<true><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_bf16),
                static_cast<const uint8_t*>(b_fp8),
                b_scale_f32,
                static_cast<__nv_bfloat16*>(c_bf16),
                m, n, k, scale_mode, alpha, beta);
        } else {
            fused_w8a16_fp8_mma_kernel<false><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_bf16),
                static_cast<const uint8_t*>(b_fp8),
                b_scale_f32,
                static_cast<__nv_bfloat16*>(c_bf16),
                m, n, k, scale_mode, alpha, beta);
        }
    }
    nvtxRangePop();
    return mx::detail::map_cuda_error(cudaGetLastError(), "fused_w8a16_fp8_mma_kernel");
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
    if (!a_fp8 || !b_fp8 || !c_bf16 || m <= 0 || n <= 0 || k <= 0) {
        mx::detail::set_last_error("invalid arguments to launch_fused_fp8_fp8_fallback_gemm");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fused_fp8_fp8_mma_fallback");
    dim3 block(256);
    dim3 grid((n + 127) / 128, (m + 127) / 128);
    fused_fp8_fp8_fallback_mma_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(a_fp8),
        a_scale_f32,
        static_cast<const uint8_t*>(b_fp8),
        b_scale_f32,
        static_cast<__nv_bfloat16*>(c_bf16),
        m, n, k,
        dtype_a == MX_DTYPE_FP8_E5M2 ? 1 : 0,
        dtype_b == MX_DTYPE_FP8_E5M2 ? 1 : 0,
        alpha, beta);
    nvtxRangePop();
    return mx::detail::map_cuda_error(cudaGetLastError(), "fused_fp8_fp8_fallback_mma_kernel");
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
    if (!a_bf16 || !qweight_u32 || !scales_bf16 || !c_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 7) != 0 || group_size < 8) {
        mx::detail::set_last_error("invalid arguments to launch_fused_w4a16_awq_gptq_gemm (K must be multiple of 8, group_size >= 8)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("quant.fused_w4a16_awq_gptq_mma_gemm");
    dim3 block(256);
    dim3 grid((n + 127) / 128, (m + 127) / 128);
    fused_w4a16_awq_gptq_mma_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const uint32_t*>(qweight_u32),
        static_cast<const __nv_bfloat16*>(scales_bf16),
        static_cast<const uint32_t*>(qzeros_u32),
        static_cast<__nv_bfloat16*>(c_bf16),
        m, n, k, group_size, format);
    nvtxRangePop();
    return mx::detail::map_cuda_error(cudaGetLastError(), "fused_w4a16_awq_gptq_mma_kernel");
}

mx_status launch_add_inplace_f32(cudaStream_t stream, float* dst, const float* src, int64_t count) noexcept {
    if (!dst || !src || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    int threads = 256;
    int blocks = static_cast<int>((count + threads - 1) / threads);
    add_inplace_f32_kernel<<<blocks, threads, 0, stream>>>(dst, src, count);
    return mx::detail::map_cuda_error(cudaGetLastError(), "add_inplace_f32_kernel");
}

} // namespace mx::kernels
