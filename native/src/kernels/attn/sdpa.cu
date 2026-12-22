/*
 * Kernel: Deterministic Scaled Dot-Product Attention (SDPA)
 *   - Variant 1 (K-15 reference): sdpa_online_warp_kernel (FP32 & BF16, head_dim <= 256)
 *   - Variant 2 (P-08 #2, sm_80+/sm_89): sdpa_flash_mma_bf16_kernel
 *       FlashAttention-2 style BF16 Tensor Core kernel using mma.sync.aligned.m16n8k16
 *       with FP32 accumulation, Q/O/softmax 100% in registers, 16 KiB smem/block.
 *
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-31, P-06, P-08 #2
 * Reference: OpenMOSS/MOSS-Image comfyui/moss-image/model.py:20-25
 *
 * Math:
 *   Q, K, V, Out: [seq_len, num_heads, head_dim] (non-causal joint attention)
 *   scale = 1 / sqrt(head_dim)
 *   Out[s, h, :] = sum_t softmax_t( (Q[s,h,:] . K[t,h,:]) * scale ) * V[t,h,:]
 *
 * DType policy (N-01, N-02):
 *   Input/Output: FP32 or BF16; dot products, softmax, and output accumulation strictly in FP32.
 * Determinism (N-03):
 *   100% deterministic (one block per (q_tile, head); sequential KV tiles; zero atomicAdd).
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cfloat>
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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// 4-lane group reduction (lanes 4*g + 0..3 hold one row in mma.sync m16n8k16)
__device__ __forceinline__ float quad_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
    return val;
}

__device__ __forceinline__ float quad_reduce_sum(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    return val;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t pack_raw_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t lo, hi;
    memcpy(&lo, &a, sizeof(lo));
    memcpy(&hi, &b, sizeof(hi));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

/*
 * FlashAttention-2 BF16 Tensor Core kernel for head_dim == 128 (sm_80+ / sm_89).
 *   Grid:  (ceil(seq_len / 64), num_heads)
 *   Block: 128 threads (4 warps; each warp handles 16 query rows x 128 head_dim)
 *   KV tile: Bc = 32 rows; s_K[32][128] + s_V[32][128] = 16 KiB shared memory.
 */
__global__ __launch_bounds__(128) void sdpa_flash_mma_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int seq_len,
    int num_heads,
    float inv_sqrt_d,
    const int32_t* __restrict__ valid_seq_len_ptr) {
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int D = 128;

    const int eff_kv_len = (valid_seq_len_ptr != nullptr)
        ? max(1, min(seq_len, *valid_seq_len_ptr))
        : seq_len;

    const int q_tile_start = blockIdx.x * Br;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;       // 0..127
    const int wid = tid >> 5;          // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7 (row offset within 16-row warp tile)
    const int lane_in_grp = lane & 3;  // 0..3 (col pair offset)

    const size_t stride_s = static_cast<size_t>(num_heads) * D;
    const size_t head_off = static_cast<size_t>(head) * D;

    // Load warp's 16x128 Q tile directly into registers (8 k-tiles of 16x16)
    const int q_r0 = q_tile_start + wid * 16 + group_id;
    const int q_r1 = q_r0 + 8;

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int c0 = kt * 16 + lane_in_grp * 2;
        const int c1 = c0 + 8;
        if (q_r0 < seq_len) {
            const __nv_bfloat16* qr0 = q + static_cast<size_t>(q_r0) * stride_s + head_off;
            q_frag[kt][0] = pack_raw_bf16x2(qr0[c0], qr0[c0 + 1]);
            q_frag[kt][2] = pack_raw_bf16x2(qr0[c1], qr0[c1 + 1]);
        } else {
            q_frag[kt][0] = 0u;
            q_frag[kt][2] = 0u;
        }
        if (q_r1 < seq_len) {
            const __nv_bfloat16* qr1 = q + static_cast<size_t>(q_r1) * stride_s + head_off;
            q_frag[kt][1] = pack_raw_bf16x2(qr1[c0], qr1[c0 + 1]);
            q_frag[kt][3] = pack_raw_bf16x2(qr1[c1], qr1[c1 + 1]);
        } else {
            q_frag[kt][1] = 0u;
            q_frag[kt][3] = 0u;
        }
    }

    // Output accumulator in FP32 registers: 16 n-tiles of 16x8 = 16x128
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    float m_r0 = -FLT_MAX;
    float m_r1 = -FLT_MAX;
    float l_r0 = 0.0f;
    float l_r1 = 0.0f;

    // Pad stride by +8 bf16s (16 bytes) to reduce bank conflicts while keeping 16-byte alignment
    constexpr int kSmemStride = D + 8;
    __shared__ __nv_bfloat16 s_K[Bc][kSmemStride];
    __shared__ __nv_bfloat16 s_V[Bc][kSmemStride];

    for (int kv_start = 0; kv_start < eff_kv_len; kv_start += Bc) {
        // Cooperative load K[Bc, 128] and V[Bc, 128] into shared memory
        // 128 threads * 32 elems = 4096 bf16s (each thread loads 4 uint4 = 32 bf16s)
        for (int idx = tid; idx < Bc * (D / 8); idx += 128) {
            const int r = idx / (D / 8);
            const int c8 = (idx % (D / 8)) * 8;
            const int g_row = kv_start + r;
            if (g_row < eff_kv_len) {
                const uint4 kv_k = *reinterpret_cast<const uint4*>(
                    k + static_cast<size_t>(g_row) * stride_s + head_off + c8);
                const uint4 kv_v = *reinterpret_cast<const uint4*>(
                    v + static_cast<size_t>(g_row) * stride_s + head_off + c8);
                *reinterpret_cast<uint4*>(&s_K[r][c8]) = kv_k;
                *reinterpret_cast<uint4*>(&s_V[r][c8]) = kv_v;
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_K[r][c8]) = zero;
                *reinterpret_cast<uint4*>(&s_V[r][c8]) = zero;
            }
        }
        __syncthreads();

        // 1) Compute S[16, 32] = Q_warp[16, 128] @ K_tile^T[128, 32] in 4 n-tiles of 16x8
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
            const int k_row = nt * 8 + group_id; // col of B^T = row of s_K
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int c0 = kt * 16 + lane_in_grp * 2;
                const int c1 = c0 + 8;
                const uint32_t b0 = pack_raw_bf16x2(s_K[k_row][c0], s_K[k_row][c0 + 1]);
                const uint32_t b1 = pack_raw_bf16x2(s_K[k_row][c1], s_K[k_row][c1 + 1]);
                mma_m16n8k16_bf16_f32(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        // 2) Scale, mask out-of-bounds KV columns, and compute online softmax in registers
        float tile_max_r0 = -FLT_MAX;
        float tile_max_r1 = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = kv_start + nt * 8 + lane_in_grp * 2;
            const int col1 = col0 + 1;
            s_acc[nt][0] = (col0 < eff_kv_len) ? (s_acc[nt][0] * inv_sqrt_d) : -FLT_MAX;
            s_acc[nt][1] = (col1 < eff_kv_len) ? (s_acc[nt][1] * inv_sqrt_d) : -FLT_MAX;
            s_acc[nt][2] = (col0 < eff_kv_len) ? (s_acc[nt][2] * inv_sqrt_d) : -FLT_MAX;
            s_acc[nt][3] = (col1 < eff_kv_len) ? (s_acc[nt][3] * inv_sqrt_d) : -FLT_MAX;
            tile_max_r0 = fmaxf(tile_max_r0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_max_r1 = fmaxf(tile_max_r1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        tile_max_r0 = quad_reduce_max(tile_max_r0);
        tile_max_r1 = quad_reduce_max(tile_max_r1);

        const float m_new_r0 = fmaxf(m_r0, tile_max_r0);
        const float m_new_r1 = fmaxf(m_r1, tile_max_r1);
        const float alpha_r0 = (m_r0 == -FLT_MAX) ? 0.0f : expf(m_r0 - m_new_r0);
        const float alpha_r1 = (m_r1 == -FLT_MAX) ? 0.0f : expf(m_r1 - m_new_r1);

        // Rescale running output accumulator O_acc
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_r0;
            o_acc[nt][1] *= alpha_r0;
            o_acc[nt][2] *= alpha_r1;
            o_acc[nt][3] *= alpha_r1;
        }

        // Exponentiate scores -> P_frag (2 k-tiles of 16x16 in exact m16n8k16 A-layout!)
        float row_sum_r0 = 0.0f;
        float row_sum_r1 = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;

            const float p00 = (s_acc[nt0][0] > -1e30f) ? expf(s_acc[nt0][0] - m_new_r0) : 0.0f;
            const float p01 = (s_acc[nt0][1] > -1e30f) ? expf(s_acc[nt0][1] - m_new_r0) : 0.0f;
            const float p10 = (s_acc[nt0][2] > -1e30f) ? expf(s_acc[nt0][2] - m_new_r1) : 0.0f;
            const float p11 = (s_acc[nt0][3] > -1e30f) ? expf(s_acc[nt0][3] - m_new_r1) : 0.0f;

            const float p20 = (s_acc[nt1][0] > -1e30f) ? expf(s_acc[nt1][0] - m_new_r0) : 0.0f;
            const float p21 = (s_acc[nt1][1] > -1e30f) ? expf(s_acc[nt1][1] - m_new_r0) : 0.0f;
            const float p30 = (s_acc[nt1][2] > -1e30f) ? expf(s_acc[nt1][2] - m_new_r1) : 0.0f;
            const float p31 = (s_acc[nt1][3] > -1e30f) ? expf(s_acc[nt1][3] - m_new_r1) : 0.0f;

            row_sum_r0 += (p00 + p01) + (p20 + p21);
            row_sum_r1 += (p10 + p11) + (p30 + p31);

            p_frag[kt][0] = pack_bf16x2(p00, p01);
            p_frag[kt][1] = pack_bf16x2(p10, p11);
            p_frag[kt][2] = pack_bf16x2(p20, p21);
            p_frag[kt][3] = pack_bf16x2(p30, p31);
        }

        row_sum_r0 = quad_reduce_sum(row_sum_r0);
        row_sum_r1 = quad_reduce_sum(row_sum_r1);
        l_r0 = l_r0 * alpha_r0 + row_sum_r0;
        l_r1 = l_r1 * alpha_r1 + row_sum_r1;
        m_r0 = m_new_r0;
        m_r1 = m_new_r1;

        // 3) O_acc[16, 128] += P[16, 32] @ V_tile[32, 128]
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int v_col = nt * 8 + group_id;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int vr0 = kt * 16 + lane_in_grp * 2;
                const int vr1 = vr0 + 8;
                const uint32_t b0 = pack_raw_bf16x2(s_V[vr0][v_col], s_V[vr0 + 1][v_col]);
                const uint32_t b1 = pack_raw_bf16x2(s_V[vr1][v_col], s_V[vr1 + 1][v_col]);
                mma_m16n8k16_bf16_f32(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                    b0, b1,
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Finalize & write normalized BF16 output
    const float inv_l0 = 1.0f / l_r0;
    const float inv_l1 = 1.0f / l_r1;
    if (q_r0 < seq_len) {
        __nv_bfloat16* or0 = out + static_cast<size_t>(q_r0) * stride_s + head_off;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int col = nt * 8 + lane_in_grp * 2;
            or0[col]     = __float2bfloat16(o_acc[nt][0] * inv_l0);
            or0[col + 1] = __float2bfloat16(o_acc[nt][1] * inv_l0);
        }
    }
    if (q_r1 < seq_len) {
        __nv_bfloat16* or1 = out + static_cast<size_t>(q_r1) * stride_s + head_off;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int col = nt * 8 + lane_in_grp * 2;
            or1[col]     = __float2bfloat16(o_acc[nt][2] * inv_l1);
            or1[col + 1] = __float2bfloat16(o_acc[nt][3] * inv_l1);
        }
    }
}

// K-15 Naive-correct reference kernel (FP32 & general head_dim <= 256)
template <typename T, int MAX_ELEMS_PER_LANE>
__global__ __launch_bounds__(128) void sdpa_online_warp_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim,
    float inv_sqrt_d,
    const int32_t* __restrict__ valid_seq_len_ptr) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total_rows = seq_len * num_heads;
    if (global_warp >= total_rows) return;

    const int eff_kv_len = (valid_seq_len_ptr != nullptr)
        ? max(1, min(seq_len, *valid_seq_len_ptr))
        : seq_len;

    const int h = global_warp % num_heads;
    const int s_q = global_warp / num_heads;

    const size_t q_base = (static_cast<size_t>(s_q) * num_heads + h) * head_dim;

    float q_reg[MAX_ELEMS_PER_LANE];
    float acc[MAX_ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? to_f32(q[q_base + d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int s_k = 0; s_k < eff_kv_len; ++s_k) {
        const size_t kv_base = (static_cast<size_t>(s_k) * num_heads + h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                dot += q_reg[i] * to_f32(k[kv_base + d]);
            }
        }
        dot = warp_reduce_sum(dot);
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * inv_sqrt_d;

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + p * to_f32(v[kv_base + d]);
            }
        }
    }

    const float inv_l = 1.0f / l_i;
    #pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            out[q_base + d] = from_f32<T>(acc[i] * inv_l);
        }
    }
}

} // namespace

mx_status launch_sdpa(
    cudaStream_t stream,
    int32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    const int32_t* valid_seq_len_ptr) noexcept {
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
        q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_sdpa (head_dim must be 1..256)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // P-08 #2 + Audit D13: Dispatch FlashAttention-2 BF16 Tensor Core kernel with dynamic key-padding mask
    if (dtype == MX_DTYPE_BF16 && head_dim == 128) {
        nvtxRangePushA("attn.sdpa.flash_mma_bf16_d128");
        const dim3 grid(static_cast<unsigned int>((seq_len + 63) / 64), static_cast<unsigned int>(num_heads));
        const dim3 block(128);
        sdpa_flash_mma_bf16_d128_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            seq_len, num_heads, inv_sqrt_d, valid_seq_len_ptr);
        cudaError_t err = cudaGetLastError();
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "sdpa_flash_mma_bf16_d128_kernel");
    }

    nvtxRangePushA("attn.sdpa.ref_online");
    const int total_warps = seq_len * num_heads;
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;
    const dim3 grid(static_cast<unsigned int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);

    if (dtype == MX_DTYPE_F32) {
        if (head_dim <= 128) {
            sdpa_online_warp_kernel<float, 4><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d, valid_seq_len_ptr);
        } else {
            sdpa_online_warp_kernel<float, 8><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d, valid_seq_len_ptr);
        }
    } else if (dtype == MX_DTYPE_BF16) {
        if (head_dim <= 128) {
            sdpa_online_warp_kernel<__nv_bfloat16, 4><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d, valid_seq_len_ptr);
        } else {
            sdpa_online_warp_kernel<__nv_bfloat16, 8><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_heads, head_dim, inv_sqrt_d, valid_seq_len_ptr);
        }
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for sdpa");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "sdpa_online_warp_kernel");
}

namespace {

template <typename T, int kElemsPerLane>
__global__ __launch_bounds__(128) void gqa_sdpa_online_warp_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int is_causal,
    float inv_sqrt_d) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = seq_len * num_q_heads;
    if (warp_id >= total_warps) return;

    const int q_h = warp_id % num_q_heads;
    const int s = warp_id / num_q_heads;
    const int kv_h = q_h / (num_q_heads / num_kv_heads);
    const int t_end = is_causal ? (s + 1) : seq_len;

    const size_t q_off = (static_cast<size_t>(s) * num_q_heads + q_h) * head_dim;
    float q_reg[kElemsPerLane];
    float acc[kElemsPerLane];
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? to_f32(q[q_off + d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int t = 0; t < t_end; ++t) {
        const size_t kv_off = (static_cast<size_t>(t) * num_kv_heads + kv_h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                dot += q_reg[i] * to_f32(k[kv_off + d]);
            }
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * inv_sqrt_d;

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane + i * 32;
            const float vv = (d < head_dim) ? to_f32(v[kv_off + d]) : 0.0f;
            acc[i] = acc[i] * alpha + p * vv;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            out[q_off + d] = from_f32<T>(acc[i] * inv_l);
        }
    }
}

} // namespace

mx_status launch_gqa_sdpa(
    cudaStream_t stream,
    int32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t seq_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_causal) noexcept {
    if (seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || head_dim > 256 ||
        q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        mx::detail::set_last_error("invalid arguments to launch_gqa_sdpa");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    nvtxRangePushA("attn.gqa_sdpa");
    const int total_warps = seq_len * num_q_heads;
    constexpr int kWarpsPerBlock = 4;
    const dim3 grid(static_cast<unsigned int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kWarpsPerBlock * 32);

    if (dtype == MX_DTYPE_BF16) {
        if (head_dim <= 128) {
            gqa_sdpa_online_warp_kernel<__nv_bfloat16, 4><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_q_heads, num_kv_heads, head_dim, is_causal, inv_sqrt_d);
        } else {
            gqa_sdpa_online_warp_kernel<__nv_bfloat16, 8><<<grid, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                seq_len, num_q_heads, num_kv_heads, head_dim, is_causal, inv_sqrt_d);
        }
    } else if (dtype == MX_DTYPE_F32) {
        if (head_dim <= 128) {
            gqa_sdpa_online_warp_kernel<float, 4><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_q_heads, num_kv_heads, head_dim, is_causal, inv_sqrt_d);
        } else {
            gqa_sdpa_online_warp_kernel<float, 8><<<grid, block, 0, stream>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                seq_len, num_q_heads, num_kv_heads, head_dim, is_causal, inv_sqrt_d);
        }
    } else {
        nvtxRangePop();
        mx::detail::set_last_error("unsupported dtype for gqa_sdpa");
        return MX_ERR_UNSUPPORTED;
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "gqa_sdpa_online_warp_kernel");
}

} // namespace mx::kernels
