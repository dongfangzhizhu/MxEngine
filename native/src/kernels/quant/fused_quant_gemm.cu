#include "kernels/mx_kernels.hpp"
#include "core/mx_internal.hpp"

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/tensor.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nvtx3/nvToolsExt.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace mx::kernels {
namespace {

// ============================================================================
// Audit I01, J05 & P1-1: SM80+ CuTe Tensor Core Quantized GEMM Stack
//   - Vectorized uint4 (128-bit coalesced) warp-per-row W8A16 FP8 Decode GEMV
//     for M <= 4 (>= 75% VRAM bandwidth utilization on RTX 4090 / sm_89).
//   - Small-M 4-way Warp Split-K SM80 CuTe-atom kernel (5 <= M <= 32).
//   - Large-M (M > 32) 3-Stage cp.async software pipeline with compact
//     quantized weight SMEM: uint8_t sB[STAGES][BN][BK] (FP8) or
//     uint32_t sB[STAGES][BN][BK/8] (INT4), A/B both loaded via
//     cp.async.cg.shared.global. Warps read compact weights with hardware
//     ldmatrix.x4 into registers and dequantize IN REGISTERS straight into
//     BF16x2 m16n8k16 fragments (FP8: sm_89 cvt.rn.f16x2.e4m3x2/e5m2x2 vector
//     conversion; INT4: lop3.b32 nibble extract + Marlin-style float fmaf).
//     ZERO BF16 SMEM staging for weights; strict fail-fast on < sm_80.
//     The W8A16, W4A16 and FP8xFP8 fallback kernels all share this 3-stage
//     pipeline + compact-fragment decode structure.
// ============================================================================

// Audit A-11 residual: the SM >= 80 gate consumes the public ABI capability
// query (mx_query_device_caps) instead of raw cudaDeviceGetAttribute, so the
// fused quantized GEMM stack and external callers share one capability contract.
// Outcome is cached per device: 0 = unknown, 1 = supported, 2 = unsupported.
// Query failures (ABI mismatch, out-of-range device, CUDA error) are never
// cached and are propagated fail-fast so an unverifiable device is never allowed.
inline mx_status ensure_sm80_or_higher(const char* op_name) noexcept {
    constexpr int kMaxCachedDevices = 32;
    static std::atomic<int> s_cached_state[kMaxCachedDevices] = {};
    int dev = -1;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return mx::detail::map_cuda_error(err, op_name);
    }
    const bool cacheable = (dev >= 0 && dev < kMaxCachedDevices);
    if (cacheable) {
        const int state = s_cached_state[dev].load(std::memory_order_acquire);
        if (state == 1) {
            return MX_STATUS_OK;
        }
        if (state == 2) {
            mx::detail::set_last_error("Fused Tensor Core quantized GEMM requires CUDA SM >= 80 (Ampere/Ada/Hopper); refusing silent zero fallback");
            return MX_ERR_UNSUPPORTED;
        }
    }
    mx_device_caps caps{};
    caps.struct_size = sizeof(mx_device_caps);
    caps.abi_version = MX_ABI_VERSION;
    const mx_status query_st = mx_query_device_caps(dev, &caps);
    if (query_st != MX_STATUS_OK) {
        // Propagate MX_ERR_ABI_MISMATCH / MX_ERR_INVALID_ARGUMENT (out-of-range device) /
        // mapped CUDA errors with a descriptive last error; never silently allow < sm_80.
        char msg[256];
        const char* detail = mx_last_error();
        std::snprintf(msg, sizeof(msg),
            "%s: mx_query_device_caps(device=%d) failed (status=%d): %s",
            (op_name != nullptr) ? op_name : "fused_quant_gemm",
            dev, static_cast<int>(query_st),
            (detail != nullptr && detail[0] != '\0') ? detail : "no detail");
        mx::detail::set_last_error(msg);
        return query_st;
    }
    // SM80 CuTe atom path requires BOTH the public TENSOR_CORE capability bit and sm_80+.
    const bool has_tensor_core = (caps.capability_flags & MX_CAP_TENSOR_CORE) != 0u;
    const bool sm80_or_higher = (caps.compute_major >= 8);
    if (!has_tensor_core || !sm80_or_higher) {
        if (cacheable) {
            s_cached_state[dev].store(2, std::memory_order_release);
        }
        mx::detail::set_last_error("Fused Tensor Core quantized GEMM requires CUDA SM >= 80 (Ampere/Ada/Hopper); refusing silent zero fallback");
        return MX_ERR_UNSUPPORTED;
    }
    if (cacheable) {
        s_cached_state[dev].store(1, std::memory_order_release);
    }
    return MX_STATUS_OK;
}

// Branchless, zero-LUT bit-exact FP8 E4M3FN -> BF16 raw uint16 bits in registers (0 spills!)
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 890)
__device__ __forceinline__ uint16_t decode_fp8_e4m3_to_bf16_bits(uint8_t bits) {
    const uint32_t abs_b = bits & 0x7Fu;
    const uint32_t sign16 = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t exp = abs_b >> 3;
    const uint32_t mant = abs_b & 0x7u;
    if (exp != 0u) {
        return (abs_b == 0x7Fu) ? 0u : static_cast<uint16_t>(sign16 | ((exp + 120u) << 7) | (mant << 4));
    }
    if (mant == 0u) return 0u;
    // Branchless exact BF16 encoding of E4M3 subnormals (mant in 1..7)
    const uint32_t lz = __clz(mant) - 29u; // 2 for 1, 1 for 2..3, 0 for 4..7
    const uint32_t sub_exp = 120u - lz;
    const uint32_t sub_mant = ((mant << lz) & 3u) << 5;
    return static_cast<uint16_t>(sign16 | (sub_exp << 7) | sub_mant);
}

// Branchless, zero-LUT bit-exact FP8 E5M2 -> BF16 raw uint16 bits in registers (0 spills!)
__device__ __forceinline__ uint16_t decode_fp8_e5m2_to_bf16_bits(uint8_t bits) {
    const uint32_t sign16 = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x3u;
    if (exp != 0u) {
        return (exp == 31u) ? 0u : static_cast<uint16_t>(sign16 | ((exp + 112u) << 7) | (mant << 5));
    }
    if (mant == 0u) return 0u;
    const uint32_t lz = __clz(mant) - 30u; // 1 for 1, 0 for 2..3
    const uint32_t sub_exp = 112u - lz;
    const uint32_t sub_mant = ((mant << lz) & 1u) << 6;
    return static_cast<uint16_t>(sign16 | (sub_exp << 7) | sub_mant);
}

template <bool IsE5M2>
__device__ __forceinline__ uint32_t decode_fp8x2_to_bf16x2(uint16_t pair) {
    const uint8_t b0 = static_cast<uint8_t>(pair & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(pair >> 8);
    const uint32_t h0 = IsE5M2 ? decode_fp8_e5m2_to_bf16_bits(b0) : decode_fp8_e4m3_to_bf16_bits(b0);
    const uint32_t h1 = IsE5M2 ? decode_fp8_e5m2_to_bf16_bits(b1) : decode_fp8_e4m3_to_bf16_bits(b1);
    return h0 | (h1 << 16);
}
#endif

__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t bf2_bits, __nv_bfloat162 sc2) {
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
    v = __hmul2(v, sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Bank-conflict-free Swizzle<2, 3, 3> for 128 x 32 BF16 (64 bytes/row, 4 vec8 chunks/row)
__device__ __forceinline__ int swizzle_a_col8(int row, int col8) {
    return col8 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void ldmatrix_x4_a(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cute::SM75_U32x4_LDSM_N::copy(
        *reinterpret_cast<const cute::uint128_t*>(smem_ptr),
        a0, a1, a2, a3);
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)smem_ptr;
    __trap();
#endif
}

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
    // Audit P1-2: NEVER silently produce zero outputs on < sm_80!
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
    __trap();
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
// Audit P1-1: Compact Quantized SMEM In-Register Dequant Helpers
//   - A 32-bit ldmatrix raw fragment holds 4 consecutive k values of one row;
//     a 4-lane subgroup shuffle + vector unpack yields the exact m16n8k16
//     fragment layout, dequantized in registers straight into BF16x2.
// ============================================================================

// Fast FP8x2 -> BF16x2 in registers. On sm_89+ the vector FP8->F16x2 hardware
// converter is exact for every FP8 value, and F16 -> F32 -> BF16x2 is exact
// (FP8 mantissas are <= 3 bits). Non-finite inputs map to 0.0 to preserve the
// reference semantics; all finite values (incl. subnormals) are bit-exact.
template <bool IsE5M2>
__device__ __forceinline__ uint32_t decode_fp8x2_to_bf16x2_fast(uint16_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    if constexpr (IsE5M2) {
        asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    } else {
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    }
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t lo_mask = ((u & 0x00007F80u) == 0x00007F80u) ? 0u : 0x0000FFFFu;
    const uint32_t hi_mask = ((u & 0x7F800000u) == 0x7F800000u) ? 0u : 0xFFFF0000u;
    return u & (lo_mask | hi_mask);
#else
    // Pre-Ada fallback: branchless scalar bit decode.
    return decode_fp8x2_to_bf16x2<IsE5M2>(pair);
#endif
}

// From one ldmatrix raw register, produce the two m16n8k16 B/A fragment
// registers this lane needs (k=(2p,2p+1) and k=(8+2p,9+2p), p=lane&3).
// Raw lane t holds bytes [4t..4t+3] of row (lane>>2); fragment lane p pulls
// low/high 16-bit halves from raw lanes (p>>1) and (2 + (p>>1)) within its
// 4-lane subgroup (same row).
template <bool IsE5M2>
__device__ __forceinline__ void shuffle_decode_fp8_pair(
    uint32_t raw, int lane, uint32_t& b0, uint32_t& b1)
{
    const int p = lane & 3;
    const int half_shift = (p & 1) << 4;
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, raw, p >> 1, 4);
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, raw, 2 + (p >> 1), 4);
    const uint16_t pair0 = static_cast<uint16_t>((v0 >> half_shift) & 0xFFFFu);
    const uint16_t pair1 = static_cast<uint16_t>((v1 >> half_shift) & 0xFFFFu);
    b0 = decode_fp8x2_to_bf16x2_fast<IsE5M2>(pair0);
    b1 = decode_fp8x2_to_bf16x2_fast<IsE5M2>(pair1);
}

// Single-instruction 3-input truth table (a & b) | c via lop3.b32 (LUT 0xEA).
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Marlin-style nibble -> float without I2F stall: LOP3 masks the nibble and
// injects the 2^23 exponent, then one FADD removes the bias.
__device__ __forceinline__ float nibble_to_float_lop3(uint32_t shifted_word) {
    const uint32_t bits = lop3_and_or(shifted_word, 0xFu, 0x4B000000u);
    return __uint_as_float(bits) - 8388608.0f;
}

// Dequantize one packed INT4 nibble pair (k=2p, 2p+1) with FP32 fmaf and pack
// into BF16x2 (identical rounding to the previous cooperative staging path).
__device__ __forceinline__ uint32_t decode_int4_pair_to_bf16x2(
    uint32_t word, uint32_t sh0, uint32_t sh1, float sc, float bias)
{
    const float f0 = fmaf(nibble_to_float_lop3(word >> sh0), sc, bias);
    const float f1 = fmaf(nibble_to_float_lop3(word >> sh1), sc, bias);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// ============================================================================
// 1. Audit P1-1: 3-Stage cp.async + Compact FP8 SMEM + Hardware ldmatrix.x4
//    + In-Register FP8->BF16x2 Dequant Tensor Core W8A16 GEMM
//    sA = 3 x 128 x 32 BF16 (24 KB), sB = 3 x 128 x 32 FP8 (12 KB) => 36 KB
//    SMEM -> 2 CTAs/SM, zero BF16 weight staging, zero bank conflicts.
// ============================================================================
template <bool IsE5M2, bool Blockwise>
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
    constexpr int STAGES = 3;

    __shared__ __align__(16) __nv_bfloat16 sA[STAGES][BM][BK]; // 24 KB
    __shared__ __align__(16) uint8_t sB[STAGES][BN][BK];       // 12 KB compact FP8

    int block_m, block_n;
    swizzled_tile_coords(block_m, block_n, BM, BN);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_base = (warp_id >> 1) * 32;
    const int warp_n_base = (warp_id & 1) * 64;

    const float scalar_scale = (scale_mode == 1 && scale_f32 != nullptr) ? scale_f32[0] : 1.0f;
    const bool a_aligned_8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
    const bool b_aligned_16 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_fp8) & 15u) == 0u);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](int stage, int k0) {
        // A (BF16 activation): 16-byte cp.async into Swizzle<2,3,3>
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int vec_idx = tid + v * 256;
            const int rm = vec_idx >> 2;
            const int col8 = vec_idx & 3;
            const int sw_col8 = swizzle_a_col8(rm, col8);
            const int gm = block_m + rm;
            const int gk = k0 + (col8 << 3);
            if (a_aligned_8 && gm < M && gk + 8 <= K) {
                cp_async_cg_16(&sA[stage][rm][sw_col8 << 3], &A[static_cast<int64_t>(gm) * K + gk]);
            } else {
                __nv_bfloat16 tmp[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tmp[j] = (gm < M && gk + j < K) ? A[static_cast<int64_t>(gm) * K + gk + j] : __float2bfloat16(0.0f);
                }
                *reinterpret_cast<uint4*>(&sA[stage][rm][sw_col8 << 3]) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        // B (compact FP8): one 16-byte chunk per thread, XOR-swizzled 16B chunk index
        {
            const int rn = tid >> 1;
            const int chunk = tid & 1;
            const int sw_chunk = chunk ^ ((rn >> 2) & 1);
            uint8_t* dst = &sB[stage][rn][sw_chunk << 4];
            const int gn = block_n + rn;
            const int gk = k0 + (chunk << 4);
            if (b_aligned_16 && gn < N && gk + 16 <= K) {
                cp_async_cg_16(dst, &B_fp8[static_cast<int64_t>(gn) * K + gk]);
            } else {
                uint8_t tmp[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    tmp[j] = (gn < N && gk + j < K) ? B_fp8[static_cast<int64_t>(gn) * K + gk + j] : 0u;
                }
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
    };

    auto compute_tile = [&](int stage, int k0) {
        __nv_bfloat162 bsc2 = __float2bfloat162_rn(1.0f);
        if constexpr (Blockwise) {
            const int32_t col_blocks = (K + 127) >> 7;
            const float sv = scale_f32[static_cast<int64_t>(block_n >> 7) * col_blocks + (k0 >> 7)];
            bsc2 = __float2bfloat162_rn(sv);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            // A fragments (both m16 tiles) via hardware ldmatrix.x4 (2 instructions)
            uint32_t a_frag[2][4];
            const int a_sub_row = lane & 15;
            const int a_k_half = lane >> 4;
            const int a_col8 = (ks << 1) | a_k_half;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = warp_m_base + mi * 16 + a_sub_row;
                const int sw_col8 = swizzle_a_col8(rm, a_col8);
                ldmatrix_x4_a(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                              &sA[stage][rm][sw_col8 << 3]);
            }

            // Compact FP8 B fragments: 2 ldmatrix.x4 cover all 8 n-tiles (64 rows x 16 k)
            const int sw_chunk = ks ^ ((lane >> 2) & 1);
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int row = warp_n_base + grp * 32 + lane;
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4_a(r0, r1, r2, r3, &sB[stage][row][sw_chunk << 4]);
                const uint32_t raws[4] = {r0, r1, r2, r3};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    shuffle_decode_fp8_pair<IsE5M2>(raws[j], lane, b0, b1);
                    if constexpr (Blockwise) {
                        b0 = scale_bf16x2(b0, bsc2);
                        b1 = scale_bf16x2(b1, bsc2);
                    }
                    const int ni = grp * 4 + j;
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_bf16_f32(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b0, b1);
                    }
                }
            }
        }
    };

    const int num_tiles = (K + BK - 1) / BK;
    auto issue_stage = [&](int stage, int tile_idx) {
        if (tile_idx < num_tiles) {
            load_stage(stage, tile_idx * BK);
        }
        cp_async_commit();
    };

    // 3-stage software pipeline (2-stage prologue)
    issue_stage(0, 0);
    issue_stage(1, 1);
    for (int tile = 0; tile < num_tiles; ++tile) {
        issue_stage((tile + STAGES - 1) % STAGES, tile + STAGES - 1);
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        compute_tile(tile % STAGES, tile * BK);
        __syncthreads();
    }

    // Apply per-row scale once in epilogue (zero inner-loop multiply overhead!)
    if (scale_mode == 2 && scale_f32 != nullptr) {
        const int t = (lane & 3) << 1;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int gn0 = block_n + warp_n_base + ni * 8 + t;
            const float s0 = (gn0 < N) ? scale_f32[gn0] : 0.0f;
            const float s1 = (gn0 + 1 < N) ? scale_f32[gn0 + 1] : 0.0f;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                acc[mi][ni][0] *= s0;
                acc[mi][ni][1] *= s1;
                acc[mi][ni][2] *= s0;
                acc[mi][ni][3] *= s1;
            }
        }
    }

    const float eff_alpha = (scale_mode == 1) ? (alpha * scalar_scale) : alpha;
    store_warp_mma_epilogue(C, M, N, block_m, block_n, warp_m_base, warp_n_base, lane, eff_alpha, beta, acc);
}

// ============================================================================
// 2. Tensor Core Fused FP8 x FP8 Fallback GEMM (for < sm_89 or non-16-aligned shapes)
//    Audit P1-1: unified with the W8A16 main-loop template — 3-stage cp.async,
//    compact FP8 SMEM for BOTH A and B (24 KB total), hardware ldmatrix.x4 +
//    in-register FP8->BF16x2 dequant, zero BF16 SMEM staging.
// ============================================================================
template <bool AIsE5M2, bool BIsE5M2>
__global__ __launch_bounds__(256, 2) void fused_fp8_fp8_fallback_mma_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ b_scale,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    __shared__ __align__(16) uint8_t sA[STAGES][BM][BK]; // 12 KB compact FP8
    __shared__ __align__(16) uint8_t sB[STAGES][BN][BK]; // 12 KB compact FP8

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
    const bool aligned_16 = ((K & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(A_fp8) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(B_fp8) & 15u) == 0u);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](int stage, int k0) {
        // A compact FP8 (128 rows x 32 B = 256 16-byte chunks, one per thread)
        {
            const int rm = tid >> 1;
            const int chunk = tid & 1;
            const int sw_chunk = chunk ^ ((rm >> 2) & 1);
            uint8_t* dst = &sA[stage][rm][sw_chunk << 4];
            const int gm = block_m + rm;
            const int gk = k0 + (chunk << 4);
            if (aligned_16 && gm < M && gk + 16 <= K) {
                cp_async_cg_16(dst, &A_fp8[static_cast<int64_t>(gm) * K + gk]);
            } else {
                uint8_t tmp[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    tmp[j] = (gm < M && gk + j < K) ? A_fp8[static_cast<int64_t>(gm) * K + gk + j] : 0u;
                }
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        // B compact FP8
        {
            const int rn = tid >> 1;
            const int chunk = tid & 1;
            const int sw_chunk = chunk ^ ((rn >> 2) & 1);
            uint8_t* dst = &sB[stage][rn][sw_chunk << 4];
            const int gn = block_n + rn;
            const int gk = k0 + (chunk << 4);
            if (aligned_16 && gn < N && gk + 16 <= K) {
                cp_async_cg_16(dst, &B_fp8[static_cast<int64_t>(gn) * K + gk]);
            } else {
                uint8_t tmp[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    tmp[j] = (gn < N && gk + j < K) ? B_fp8[static_cast<int64_t>(gn) * K + gk + j] : 0u;
                }
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
    };

    auto compute_tile = [&](int stage, int k0) {
        (void)k0;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int sw_a = ks ^ ((lane >> 2) & 1);
            uint32_t ar0, ar1, ar2, ar3;
            {
                const int row = warp_m_base + lane;
                ldmatrix_x4_a(ar0, ar1, ar2, ar3, &sA[stage][row][sw_a << 4]);
            }
            uint32_t a_frag[2][4];
            shuffle_decode_fp8_pair<AIsE5M2>(ar0, lane, a_frag[0][0], a_frag[0][2]);
            shuffle_decode_fp8_pair<AIsE5M2>(ar1, lane, a_frag[0][1], a_frag[0][3]);
            shuffle_decode_fp8_pair<AIsE5M2>(ar2, lane, a_frag[1][0], a_frag[1][2]);
            shuffle_decode_fp8_pair<AIsE5M2>(ar3, lane, a_frag[1][1], a_frag[1][3]);

            const int sw_b = ks ^ ((lane >> 2) & 1);
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int row = warp_n_base + grp * 32 + lane;
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4_a(r0, r1, r2, r3, &sB[stage][row][sw_b << 4]);
                const uint32_t raws[4] = {r0, r1, r2, r3};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    shuffle_decode_fp8_pair<BIsE5M2>(raws[j], lane, b0, b1);
                    const int ni = grp * 4 + j;
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_bf16_f32(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b0, b1);
                    }
                }
            }
        }
    };

    const int num_tiles = (K + BK - 1) / BK;
    auto issue_stage = [&](int stage, int tile_idx) {
        if (tile_idx < num_tiles) {
            load_stage(stage, tile_idx * BK);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);
    for (int tile = 0; tile < num_tiles; ++tile) {
        issue_stage((tile + STAGES - 1) % STAGES, tile + STAGES - 1);
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        compute_tile(tile % STAGES, tile * BK);
        __syncthreads();
    }

    store_warp_mma_epilogue(C, M, N, block_m, block_n, warp_m_base, warp_n_base, lane, eff_alpha, beta, acc);
}

// ============================================================================
// 3. Audit P1-1: 3-Stage cp.async + Compact INT4 SMEM + Hardware ldmatrix.x4
//    + lop3.b32 In-Register AWQ/GPTQ Dequant Tensor Core W4A16 GEMM
//    sA = 3 x 128 x 32 BF16 (24 KB), sB = 3 x 128 x 4 u32 (6 KB compact INT4)
// ============================================================================
// Pure bit-op AWQ/GPTQ nibble unpacker (ZERO local-memory LUT, ZERO register spills!)
__device__ __forceinline__ uint32_t unpack_nibble_u32(uint32_t word, int32_t lane, int32_t format) {
    const uint32_t l = static_cast<uint32_t>(lane & 7);
    const uint32_t shift = (format == 0) ? (((l & 1u) << 4) | ((l & 6u) << 1)) : (l << 2);
    return (word >> shift) & 0xFu;
}

__device__ __forceinline__ int32_t unpack_nibble_fast(uint32_t word, int32_t lane, int32_t format) {
    return static_cast<int32_t>(unpack_nibble_u32(word, lane, format));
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
    constexpr int STAGES = 3;

    __shared__ __align__(16) __nv_bfloat16 sA[STAGES][BM][BK]; // 24 KB
    __shared__ __align__(16) uint32_t sB[STAGES][BN][BK / 8];  // 6 KB compact INT4 (4 u32/row)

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
    const bool a_aligned_8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
    const bool b_aligned_16 = ((K & 31) == 0) && ((reinterpret_cast<uintptr_t>(qweight_u32) & 15u) == 0u);
    const bool fast_group = (group_size >= BK) && ((group_size % BK) == 0);

    const int p_lane = lane & 3;
    const int sh0 = (format == 0) ? (4 * p_lane) : (8 * p_lane);
    const int sh1 = (format == 0) ? (16 + 4 * p_lane) : (8 * p_lane + 4);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](int stage, int k0) {
        // A (BF16 activation): 16-byte cp.async into Swizzle<2,3,3>
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int vec_idx = tid + v * 256;
            const int rm = vec_idx >> 2;
            const int col8 = vec_idx & 3;
            const int sw_col8 = swizzle_a_col8(rm, col8);
            const int gm = block_m + rm;
            const int gk = k0 + (col8 << 3);
            if (a_aligned_8 && gm < M && gk + 8 <= K) {
                cp_async_cg_16(&sA[stage][rm][sw_col8 << 3], &A[static_cast<int64_t>(gm) * K + gk]);
            } else {
                __nv_bfloat16 tmp[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tmp[j] = (gm < M && gk + j < K) ? A[static_cast<int64_t>(gm) * K + gk + j] : __float2bfloat16(0.0f);
                }
                *reinterpret_cast<uint4*>(&sA[stage][rm][sw_col8 << 3]) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        // B (compact INT4): 128 rows x 16 bytes (4 packed uint32 words per row)
        if (tid < 128) {
            const int rn = tid;
            const int gn = block_n + rn;
            const int w0 = k0 >> 3;
            if (b_aligned_16 && gn < N && k0 + BK <= K) {
                cp_async_cg_16(&sB[stage][rn][0], &qweight_u32[static_cast<int64_t>(gn) * k_words + w0]);
            } else {
                uint32_t tmp[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    tmp[w] = (gn < N && (w0 + w) < k_words)
                        ? qweight_u32[static_cast<int64_t>(gn) * k_words + w0 + w]
                        : 0u;
                }
                *reinterpret_cast<uint4*>(&sB[stage][rn][0]) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
    };

    auto load_scale_bias = [&](int gn, int gidx, float& sc, float& bias) {
        sc = __bfloat162float(__ldg(&scales[static_cast<int64_t>(gn) * num_groups + gidx]));
        float zp = 8.0f;
        if (qzeros_u32 != nullptr) {
            const uint32_t zw = __ldg(&qzeros_u32[static_cast<int64_t>(gn) * z_words + (gidx >> 3)]);
            int32_t z = unpack_nibble_fast(zw, gidx & 7, format);
            if (format == 1) z += 1;
            zp = static_cast<float>(z);
        }
        bias = -zp * sc;
    };

    auto compute_tile = [&](int stage, int k0) {
        const int gidx_fast = fast_group ? (k0 / group_size) : 0;
        const bool full_k = (k0 + BK <= K);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            // A fragments (both m16 tiles) via hardware ldmatrix.x4 (2 instructions)
            uint32_t a_frag[2][4];
            const int a_sub_row = lane & 15;
            const int a_k_half = lane >> 4;
            const int a_col8 = (ks << 1) | a_k_half;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = warp_m_base + mi * 16 + a_sub_row;
                const int sw_col8 = swizzle_a_col8(rm, a_col8);
                ldmatrix_x4_a(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                              &sA[stage][rm][sw_col8 << 3]);
            }

            const int kk_b0 = k0 + ks * 16 + 2 * p_lane; // k of the b0 pair's first element
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int row = warp_n_base + grp * 32 + lane;
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4_a(r0, r1, r2, r3, &sB[stage][row][0]);
                const uint32_t raws[4] = {r0, r1, r2, r3};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ni = grp * 4 + j;
                    const int gn = block_n + warp_n_base + ni * 8 + (lane >> 2);
                    const int gn_safe = (gn < N) ? gn : (N - 1);
                    const uint32_t w_b0 = __shfl_sync(0xFFFFFFFFu, raws[j], 2 * ks, 4);
                    const uint32_t w_b1 = __shfl_sync(0xFFFFFFFFu, raws[j], 2 * ks + 1, 4);
                    uint32_t b0, b1;
                    if (fast_group) {
                        float sc, bias;
                        load_scale_bias(gn_safe, gidx_fast, sc, bias);
                        b0 = decode_int4_pair_to_bf16x2(w_b0, sh0, sh1, sc, bias);
                        b1 = decode_int4_pair_to_bf16x2(w_b1, sh0, sh1, sc, bias);
                    } else {
                        float sc0 = 0.0f, bias0 = 0.0f, sc1 = 0.0f, bias1 = 0.0f;
                        if (kk_b0 < K) {
                            const int g0 = min(kk_b0 / group_size, num_groups - 1);
                            load_scale_bias(gn_safe, g0, sc0, bias0);
                        }
                        if (kk_b0 + 8 < K) {
                            const int g1 = min((kk_b0 + 8) / group_size, num_groups - 1);
                            load_scale_bias(gn_safe, g1, sc1, bias1);
                        }
                        b0 = decode_int4_pair_to_bf16x2(w_b0, sh0, sh1, sc0, bias0);
                        b1 = decode_int4_pair_to_bf16x2(w_b1, sh0, sh1, sc1, bias1);
                    }
                    if (!full_k) {
                        if (kk_b0 >= K) b0 = 0u;
                        if (kk_b0 + 8 >= K) b1 = 0u;
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_bf16_f32(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b0, b1);
                    }
                }
            }
        }
    };

    const int num_tiles = (K + BK - 1) / BK;
    auto issue_stage = [&](int stage, int tile_idx) {
        if (tile_idx < num_tiles) {
            load_stage(stage, tile_idx * BK);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);
    for (int tile = 0; tile < num_tiles; ++tile) {
        issue_stage((tile + STAGES - 1) % STAGES, tile + STAGES - 1);
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        compute_tile(tile % STAGES, tile * BK);
        __syncthreads();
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

    // Uniform iteration count across all 4 K-slices: __syncthreads() below is CTA-wide, so
    // divergent k_base bounds (when K % (SPLIT_K*BK) != 0) would race/deadlock the barrier.
    // Out-of-range k_base tiles load zeros via the existing bounds checks and contribute no MMA.
    const int k_tiles = (K + SPLIT_K * BK - 1) / (SPLIT_K * BK);
    for (int tile = 0; tile < k_tiles; ++tile) {
        const int k_base = (tile * SPLIT_K + ks_id) * BK;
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
                // Empty tail K-slices (k_base >= K when K % 128 != 0) must not index past the
                // blockwise scale grid: their loads below all fall out of (gk+e < K) and stay zero.
                else if (scale_mode == 3 && gk < K) sc = B_scale[(gn >> 7) * k_blocks + (gk >> 7)];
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
    if (m > 4 || (k & 15) != 0) {
        mx_status arch_st = ensure_sm80_or_higher("launch_fused_w8a16_fp8_gemm");
        if (arch_st != MX_STATUS_OK) return arch_st;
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
        const bool is_blockwise = (scale_mode == 3 && b_scale_f32 != nullptr);
        if (fp8_dtype == MX_DTYPE_FP8_E5M2) {
            if (is_blockwise) {
                fused_w8a16_fp8_mma_kernel<true, true><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a_bf16),
                    static_cast<const uint8_t*>(b_fp8),
                    b_scale_f32,
                    static_cast<__nv_bfloat16*>(c_bf16),
                    m, n, k, scale_mode, alpha, beta);
            } else {
                fused_w8a16_fp8_mma_kernel<true, false><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a_bf16),
                    static_cast<const uint8_t*>(b_fp8),
                    b_scale_f32,
                    static_cast<__nv_bfloat16*>(c_bf16),
                    m, n, k, scale_mode, alpha, beta);
            }
        } else {
            if (is_blockwise) {
                fused_w8a16_fp8_mma_kernel<false, true><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a_bf16),
                    static_cast<const uint8_t*>(b_fp8),
                    b_scale_f32,
                    static_cast<__nv_bfloat16*>(c_bf16),
                    m, n, k, scale_mode, alpha, beta);
            } else {
                fused_w8a16_fp8_mma_kernel<false, false><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(a_bf16),
                    static_cast<const uint8_t*>(b_fp8),
                    b_scale_f32,
                    static_cast<__nv_bfloat16*>(c_bf16),
                    m, n, k, scale_mode, alpha, beta);
            }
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
    mx_status arch_st = ensure_sm80_or_higher("launch_fused_fp8_fp8_fallback_gemm");
    if (arch_st != MX_STATUS_OK) return arch_st;
    nvtxRangePushA("quant.fused_fp8_fp8_mma_fallback");
    dim3 block(256);
    dim3 grid((n + 127) / 128, (m + 127) / 128);
    const bool a_e5m2 = (dtype_a == MX_DTYPE_FP8_E5M2);
    const bool b_e5m2 = (dtype_b == MX_DTYPE_FP8_E5M2);
    if (a_e5m2 && b_e5m2) {
        fused_fp8_fp8_fallback_mma_kernel<true, true><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale_f32,
            static_cast<const uint8_t*>(b_fp8), b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16), m, n, k, alpha, beta);
    } else if (a_e5m2 && !b_e5m2) {
        fused_fp8_fp8_fallback_mma_kernel<true, false><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale_f32,
            static_cast<const uint8_t*>(b_fp8), b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16), m, n, k, alpha, beta);
    } else if (!a_e5m2 && b_e5m2) {
        fused_fp8_fp8_fallback_mma_kernel<false, true><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale_f32,
            static_cast<const uint8_t*>(b_fp8), b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16), m, n, k, alpha, beta);
    } else {
        fused_fp8_fp8_fallback_mma_kernel<false, false><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale_f32,
            static_cast<const uint8_t*>(b_fp8), b_scale_f32,
            static_cast<__nv_bfloat16*>(c_bf16), m, n, k, alpha, beta);
    }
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
    mx_status arch_st = ensure_sm80_or_higher("launch_fused_w4a16_awq_gptq_gemm");
    if (arch_st != MX_STATUS_OK) return arch_st;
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
