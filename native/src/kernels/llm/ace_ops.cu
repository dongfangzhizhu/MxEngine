/*
 * Kernel: ACE-Music-V1-Flash language model ops (Qwen3.5 hybrid layers at 2048/1024 hidden)
 * Refs: docs/model-spec/ace-music.md §3 (FlashLM), ADR-0005, AGENTS.md N-01/N-02/N-03, C-18
 *
 * Ops (all parameterized by shapes; no model-specific constants beyond the shared Qwen35 head layout):
 *   1) embed_bf16_kernel:        BF16 embedding lookup (explicit ids or arange + base)
 *   2) state_inject_kernel:      FlashLM looped-state injection:
 *                                  write  = bf16(projection_out * scale)
 *                                  anchor = float(write), norm = sum(anchor^2) + eps
 *                                  value  = float(bf16(src * decay))   (src = initial if first else x)
 *                                  x'     = bf16(value - (value.anchor)/norm * anchor) + write
 *   3) conv1d_k4_silu_state_kernel: causal depthwise conv1d (k=4) + SiLU with 3-token BF16 state
 *   4) deltanet_state_kernel:    Gated DeltaNet (16 heads x 128) FP32 recurrence with FP32 state in/out
 *   5) gqa_attn_cache_kernel:    Gated GQA (8 Q / 2 KV / head_dim 256 / RoPE 64, split-half) with KV cache
 *
 * DType policy: inputs/outputs BF16, all reductions and transcendental math in FP32.
 * Determinism: no atomics; every output element is produced by a fixed reduction order.
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace mx::kernels {

namespace {

__device__ __forceinline__ float ace_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ---------------------------------------------------------------------------------------
// 1) BF16 embedding lookup
// ---------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void embed_bf16_kernel(
    const int32_t* __restrict__ ids,       // nullable -> ids[s] = base + s
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int seq_len,
    int dim,
    int vocab_size,
    int base) {
    const size_t total = static_cast<size_t>(seq_len) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int s = static_cast<int>(idx / static_cast<size_t>(dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(dim));
    int id = ids ? ids[s] : (base + s);
    if (id < 0 || id >= vocab_size) id = 0;
    out[idx] = table[static_cast<size_t>(id) * dim + c];
}

// ---------------------------------------------------------------------------------------
// 2) FlashLM state injection
// ---------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void state_inject_kernel(
    const __nv_bfloat16* __restrict__ x,          // [rows, hidden] in/out
    const __nv_bfloat16* __restrict__ initial,    // [rows, hidden] (used when first)
    const __nv_bfloat16* __restrict__ write_raw,  // [rows, hidden] projection output
    const __nv_bfloat16* __restrict__ scale,      // [hidden]
    const __nv_bfloat16* __restrict__ decay,      // [hidden]
    __nv_bfloat16* __restrict__ out,              // [rows, hidden]
    int rows,
    int hidden,
    int first,
    float eps) {
    extern __shared__ float smem[];
    float* s_write = smem;                 // [hidden] float(write_bf16)
    float* s_value = smem + hidden;        // [hidden] float(value_bf16)
    float* s_red = smem + 2 * hidden;      // [64] block reduction scratch

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * hidden;

    float sq = 0.0f;
    float dot = 0.0f;
    for (int c = tid; c < hidden; c += blockDim.x) {
        const __nv_bfloat16 w_bf = __float2bfloat16(__bfloat162float(write_raw[base + c]) * __bfloat162float(scale[c]));
        const float w = __bfloat162float(w_bf);
        const __nv_bfloat16 src = first ? initial[base + c] : x[base + c];
        const __nv_bfloat16 v_bf = __float2bfloat16(__bfloat162float(src) * __bfloat162float(decay[c]));
        const float v = __bfloat162float(v_bf);
        s_write[c] = w;
        s_value[c] = v;
        sq += w * w;
        dot += v * w;
    }
    sq = ace_warp_sum(sq);
    dot = ace_warp_sum(dot);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_red[wid] = sq;
        s_red[8 + wid] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_sq = 0.0f;
        float tot_dot = 0.0f;
        for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) {
            tot_sq += s_red[w];
            tot_dot += s_red[8 + w];
        }
        s_red[16] = tot_dot / (tot_sq + eps);
    }
    __syncthreads();
    const float proj = s_red[16];
    for (int c = tid; c < hidden; c += blockDim.x) {
        const float w = s_write[c];
        const float v = s_value[c];
        const __nv_bfloat16 proj_bf = __float2bfloat16(v - proj * w);
        out[base + c] = __float2bfloat16(__bfloat162float(proj_bf) + w);
    }
}

// ---------------------------------------------------------------------------------------
// 3) Causal depthwise conv1d (k=4) + SiLU with state [channels, 3]
// ---------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void conv1d_k4_silu_state_kernel(
    const __nv_bfloat16* __restrict__ x,      // [seq, channels]
    const __nv_bfloat16* __restrict__ weight, // [channels, 4]
    __nv_bfloat16* __restrict__ state,        // [channels, 3] oldest..newest
    __nv_bfloat16* __restrict__ out,          // [seq, channels]
    int seq_len,
    int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    float v0 = __bfloat162float(state[static_cast<size_t>(c) * 3 + 0]);
    float v1 = __bfloat162float(state[static_cast<size_t>(c) * 3 + 1]);
    float v2 = __bfloat162float(state[static_cast<size_t>(c) * 3 + 2]);
    const float w0 = __bfloat162float(weight[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(weight[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(weight[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(weight[static_cast<size_t>(c) * 4 + 3]);

    for (int t = 0; t < seq_len; ++t) {
        const float xt = __bfloat162float(x[static_cast<size_t>(t) * channels + c]);
        const float acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * xt;
        // conv output is rounded to BF16 before SiLU (matches bf16 conv + F.silu)
        const float conv_bf = __bfloat162float(__float2bfloat16(acc));
        const float silu = conv_bf / (1.0f + expf(-conv_bf));
        out[static_cast<size_t>(t) * channels + c] = __float2bfloat16(silu);
        v0 = v1;
        v1 = v2;
        v2 = xt;
    }

    state[static_cast<size_t>(c) * 3 + 0] = __float2bfloat16(v0);
    state[static_cast<size_t>(c) * 3 + 1] = __float2bfloat16(v1);
    state[static_cast<size_t>(c) * 3 + 2] = __float2bfloat16(v2);
}

// ---------------------------------------------------------------------------------------
// 4) Gated DeltaNet (16 heads x 128, no GQA repeat) with FP32 state [16, 128, 128]
// ---------------------------------------------------------------------------------------
__global__ __launch_bounds__(128) void deltanet_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [seq, 6144] = [Q(2048), K(2048), V(2048)]
    const __nv_bfloat16* __restrict__ z_gate,   // [seq, 2048] = [seq, 16, 128]
    const __nv_bfloat16* __restrict__ a_in,     // [seq, 16]
    const __nv_bfloat16* __restrict__ b_in,     // [seq, 16]
    const __nv_bfloat16* __restrict__ a_log,    // [16]
    const __nv_bfloat16* __restrict__ dt_bias,  // [16]
    const __nv_bfloat16* __restrict__ norm_w,   // [128]
    float* __restrict__ state,                  // [16, 128, 128] (i, j) layout: state[(h*128 + i)*128 + j]
    __nv_bfloat16* __restrict__ out,            // [seq, 2048]
    int seq_len) {
    constexpr int D = 128;
    constexpr int KEY_DIM = 2048;
    constexpr int VALUE_DIM = 2048;
    constexpr int CONV_DIM = 6144;
    constexpr float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)

    const int h = blockIdx.x;   // 0..15
    const int j = threadIdx.x;  // 0..127

    float S[D];
    const float* state_head = state + static_cast<size_t>(h) * D * D;
    #pragma unroll 4
    for (int i = 0; i < D; ++i) {
        S[i] = state_head[i * D + j];
    }

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_red[8];
    __shared__ float s_scalar[2];
    const int lane = j & 31;
    const int wid = j >> 5;
    const float neg_exp_a = -expf(__bfloat162float(a_log[h]));
    const float dt_b = __bfloat162float(dt_bias[h]);
    const float nw = __bfloat162float(norm_w[j]);

    for (int t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<size_t>(t) * CONV_DIM;
        const float q_raw = __bfloat162float(qkv_t[h * D + j]);
        const float k_raw = __bfloat162float(qkv_t[KEY_DIM + h * D + j]);
        const float v_t = __bfloat162float(qkv_t[2 * KEY_DIM + h * D + j]);

        // F.normalize in BF16 then cast to FP32 (matches reference ordering)
        float q_sq = ace_warp_sum(q_raw * q_raw);
        float k_sq = ace_warp_sum(k_raw * k_raw);
        if (lane == 0) {
            s_red[wid] = q_sq;
            s_red[4 + wid] = k_sq;
        }
        __syncthreads();
        if (wid == 0) {
            float tq = (lane < 4) ? s_red[lane] : 0.0f;
            float tk = (lane < 4) ? s_red[4 + lane] : 0.0f;
            tq = ace_warp_sum(tq);
            tk = ace_warp_sum(tk);
            if (lane == 0) {
                s_scalar[0] = fmaxf(sqrtf(tq), 1e-12f);
                s_scalar[1] = fmaxf(sqrtf(tk), 1e-12f);
            }
        }
        __syncthreads();
        const float q_norm_bf = __bfloat162float(__float2bfloat16(s_scalar[0]));
        const float k_norm_bf = __bfloat162float(__float2bfloat16(s_scalar[1]));
        // F.normalize on BF16 tensors computes the norm in FP32, rounds it to BF16,
        // then performs the BF16 division (FP32 math rounded back to BF16).
        const float q_bf = __bfloat162float(__float2bfloat16(__fdiv_rn(q_raw, q_norm_bf)));
        const float k_bf = __bfloat162float(__float2bfloat16(__fdiv_rn(k_raw, k_norm_bf)));
        s_q[j] = q_bf * inv_sqrt_d;
        s_k[j] = k_bf;
        __syncthreads();

        const float a_val = __bfloat162float(a_in[static_cast<size_t>(t) * 16 + h]) + dt_b;
        const float softplus_a = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(neg_exp_a * softplus_a);
        const float b_val = __bfloat162float(b_in[static_cast<size_t>(t) * 16 + h]);
        // beta = b.sigmoid() is a BF16 tensor op: round the sigmoid result to BF16 before FP32 use.
        const float beta = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < D; ++i) {
            S[i] *= decay;
            kv_mem += S[i] * s_k[i];
        }
        const float delta = (v_t - kv_mem) * beta;

        float o_val = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < D; ++i) {
            S[i] += s_k[i] * delta;
            o_val += S[i] * s_q[i];
        }

        // Delta-rule output is cast to BF16 before the gated RMSNorm (add=False)
        const float o_bf = __bfloat162float(__float2bfloat16(o_val));
        float o_sq = ace_warp_sum(o_bf * o_bf);
        if (lane == 0) s_red[wid] = o_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = ace_warp_sum(tot);
            if (lane == 0) s_scalar[0] = rsqrtf(tot / static_cast<float>(D) + 1e-6f);
        }
        __syncthreads();
        const float normed = __bfloat162float(__float2bfloat16(o_bf * s_scalar[0] * nw));
        const float z_val = __bfloat162float(z_gate[static_cast<size_t>(t) * VALUE_DIM + h * D + j]);
        const float silu_z = __bfloat162float(__float2bfloat16(z_val / (1.0f + expf(-z_val))));
        out[static_cast<size_t>(t) * VALUE_DIM + h * D + j] = __float2bfloat16(normed * silu_z);
        __syncthreads();
    }

    float* state_out = state + static_cast<size_t>(h) * D * D;
    #pragma unroll 4
    for (int i = 0; i < D; ++i) {
        state_out[i * D + j] = S[i];
    }
}

// ---------------------------------------------------------------------------------------
// 5) Gated GQA with KV cache: K/V write (norm + partial split-half RoPE) and attention
// ---------------------------------------------------------------------------------------
constexpr int GQA_H_Q = 8;
constexpr int GQA_H_KV = 2;
constexpr int GQA_D = 256;
constexpr int GQA_ROPE = 64;
constexpr float GQA_THETA = 10000000.0f;
constexpr float GQA_INV_SQRT_D = 0.0625f; // 1 / sqrt(256)

__device__ __forceinline__ void gqa_rope_pair(float a, float b, int pos, int lane, float* out_a, float* out_b) {
    // split-half pair (lane, lane + 32) inside the first 64 dims
    const float freq = 1.0f / powf(GQA_THETA, static_cast<float>(lane * 2) / static_cast<float>(GQA_ROPE));
    const float ph = static_cast<float>(pos) * freq;
    const float sn = sinf(ph);
    const float cs = cosf(ph);
    *out_a = a * cs - b * sn;
    *out_b = b * cs + a * sn;
}

__global__ __launch_bounds__(128) void gqa_kv_write_kernel(
    const __nv_bfloat16* __restrict__ k_in,      // [seq, H_KV * D]
    const __nv_bfloat16* __restrict__ v_in,      // [seq, H_KV * D]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [D]
    __nv_bfloat16* __restrict__ k_cache,         // [capacity, H_KV, D]
    __nv_bfloat16* __restrict__ v_cache,         // [capacity, H_KV, D]
    int seq_len,
    int start_pos,
    int capacity,
    const int32_t* __restrict__ pos_buf) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 4 + wid;
    if (g_warp >= seq_len * GQA_H_KV) return;

    const int kvh = g_warp % GQA_H_KV;
    const int s = g_warp / GQA_H_KV;
    const int base = pos_buf ? *pos_buf : start_pos;
    const int pos = base + s;
    if (pos >= capacity) return;

    const __nv_bfloat16* k_src = k_in + static_cast<size_t>(s) * (GQA_H_KV * GQA_D) + kvh * GQA_D;
    const __nv_bfloat16* v_src = v_in + static_cast<size_t>(s) * (GQA_H_KV * GQA_D) + kvh * GQA_D;
    __nv_bfloat16* k_dst = k_cache + (static_cast<size_t>(pos) * GQA_H_KV + kvh) * GQA_D;
    __nv_bfloat16* v_dst = v_cache + (static_cast<size_t>(pos) * GQA_H_KV + kvh) * GQA_D;

    float k_reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        k_reg[i] = __bfloat162float(k_src[d]);
        sq += k_reg[i] * k_reg[i];
    }
    sq = ace_warp_sum(sq);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / static_cast<float>(GQA_D) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        const float scale_bf = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(k_norm_w[d])));
        k_reg[i] = __bfloat162float(__float2bfloat16(k_reg[i] * inv_rms * scale_bf));
    }
    float r0, r1;
    gqa_rope_pair(k_reg[0], k_reg[1], pos, lane, &r0, &r1);
    k_reg[0] = r0;
    k_reg[1] = r1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        k_dst[d] = __float2bfloat16(k_reg[i]);
        v_dst[d] = v_src[d];
    }
}

__global__ __launch_bounds__(128) void gqa_attn_cache_kernel(
    const __nv_bfloat16* __restrict__ q_and_gate, // [seq, H_Q, 2*D]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [D]
    const __nv_bfloat16* __restrict__ k_cache,    // [capacity, H_KV, D]
    const __nv_bfloat16* __restrict__ v_cache,    // [capacity, H_KV, D]
    __nv_bfloat16* __restrict__ out,              // [seq, H_Q, D]
    __nv_bfloat16* __restrict__ q_rot_out,        // nullable [seq, H_Q, D]
    int seq_len,
    int start_pos,
    int causal,
    const int32_t* __restrict__ pos_buf) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 4 + wid;
    if (g_warp >= seq_len * GQA_H_Q) return;

    const int h = g_warp % GQA_H_Q;
    const int s = g_warp / GQA_H_Q;
    const int base = pos_buf ? *pos_buf : start_pos;
    const int pos = base + s;
    const int kvh = h >> 2; // 4 Q heads per KV head
    const int num_kv = causal ? (pos + 1) : (base + seq_len);

    const __nv_bfloat16* q_ptr = q_and_gate + (static_cast<size_t>(s) * GQA_H_Q + h) * (2 * GQA_D);
    const __nv_bfloat16* g_ptr = q_ptr + GQA_D;

    float q_reg[8];
    float g_reg[8];
    float acc[8];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = __bfloat162float(q_ptr[d]);
        g_reg[i] = __bfloat162float(g_ptr[d]);
        q_sq += q_reg[i] * q_reg[i];
        acc[i] = 0.0f;
    }
    q_sq = ace_warp_sum(q_sq);
    const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, q_sq, 0) / static_cast<float>(GQA_D) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        const float scale_bf = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(q_norm_w[d])));
        q_reg[i] = __bfloat162float(__float2bfloat16(q_reg[i] * inv_rms * scale_bf));
    }
    {
        float r0, r1;
        gqa_rope_pair(q_reg[0], q_reg[1], pos, lane, &r0, &r1);
        q_reg[0] = __bfloat162float(__float2bfloat16(r0));
        q_reg[1] = __bfloat162float(__float2bfloat16(r1));
    }
    if (q_rot_out != nullptr) {
        __nv_bfloat16* qr_ptr = q_rot_out + (static_cast<size_t>(s) * GQA_H_Q + h) * GQA_D;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qr_ptr[lane + i * 32] = __float2bfloat16(q_reg[i]);
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    for (int kp = 0; kp < num_kv; ++kp) {
        const __nv_bfloat16* k_ptr = k_cache + (static_cast<size_t>(kp) * GQA_H_KV + kvh) * GQA_D;
        const __nv_bfloat16* v_ptr = v_cache + (static_cast<size_t>(kp) * GQA_H_KV + kvh) * GQA_D;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            dot += q_reg[i] * __bfloat162float(k_ptr[d]);
        }
        dot = ace_warp_sum(dot);
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * GQA_INV_SQRT_D;
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            acc[i] = acc[i] * alpha + p * __bfloat162float(v_ptr[d]);
        }
    }

    const float inv_l = 1.0f / l_i;
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * GQA_H_Q + h) * GQA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        const float attn_bf = __bfloat162float(__float2bfloat16(acc[i] * inv_l));
        const float sig_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-g_reg[i]))));
        o_ptr[d] = __float2bfloat16(attn_bf * sig_g);
    }
}

} // namespace

mx_status launch_embed_bf16(
    cudaStream_t stream,
    const int32_t* ids,
    const void* table,
    void* out,
    int32_t seq_len,
    int32_t dim,
    int32_t vocab_size,
    int32_t base) noexcept {
    if (seq_len <= 0 || dim <= 0 || vocab_size <= 0 || !table || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.embed_bf16");
    const size_t total = static_cast<size_t>(seq_len) * dim;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    embed_bf16_kernel<<<grid, 256, 0, stream>>>(
        ids, static_cast<const __nv_bfloat16*>(table), static_cast<__nv_bfloat16*>(out),
        seq_len, dim, vocab_size, base);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "embed_bf16_kernel");
}

mx_status launch_state_inject(
    cudaStream_t stream,
    const void* x,
    const void* initial,
    const void* write_raw,
    const void* scale,
    const void* decay,
    void* out,
    int32_t rows,
    int32_t hidden,
    int32_t first,
    float eps) noexcept {
    if (rows <= 0 || hidden <= 0 || !x || !write_raw || !scale || !decay || !out) return MX_ERR_INVALID_ARGUMENT;
    if (first && !initial) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.state_inject");
    const size_t smem = (static_cast<size_t>(hidden) * 2 + 64) * sizeof(float);
    state_inject_kernel<<<static_cast<unsigned int>(rows), 256, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(initial),
        static_cast<const __nv_bfloat16*>(write_raw), static_cast<const __nv_bfloat16*>(scale),
        static_cast<const __nv_bfloat16*>(decay), static_cast<__nv_bfloat16*>(out),
        rows, hidden, first, eps);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "state_inject_kernel");
}

mx_status launch_conv1d_k4_silu_state(
    cudaStream_t stream,
    const void* x,
    const void* weight,
    void* state,
    void* out,
    int32_t seq_len,
    int32_t channels) noexcept {
    if (seq_len <= 0 || channels <= 0 || !x || !weight || !state || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.conv1d_k4_silu_state");
    const dim3 grid(static_cast<unsigned int>((channels + 255) / 256));
    conv1d_k4_silu_state_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(state), static_cast<__nv_bfloat16*>(out), seq_len, channels);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "conv1d_k4_silu_state_kernel");
}

mx_status launch_deltanet_state(
    cudaStream_t stream,
    const void* qkv_conv,
    const void* z_gate,
    const void* a_in,
    const void* b_in,
    const void* a_log,
    const void* dt_bias,
    const void* norm_w,
    float* state,
    void* out,
    int32_t seq_len) noexcept {
    if (seq_len <= 0 || !qkv_conv || !z_gate || !a_in || !b_in || !a_log || !dt_bias || !norm_w || !state || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.deltanet_state");
    deltanet_state_kernel<<<16, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_conv), static_cast<const __nv_bfloat16*>(z_gate),
        static_cast<const __nv_bfloat16*>(a_in), static_cast<const __nv_bfloat16*>(b_in),
        static_cast<const __nv_bfloat16*>(a_log), static_cast<const __nv_bfloat16*>(dt_bias),
        static_cast<const __nv_bfloat16*>(norm_w), state, static_cast<__nv_bfloat16*>(out), seq_len);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "deltanet_state_kernel");
}

mx_status launch_gqa_attn_cache(
    cudaStream_t stream,
    const void* q_and_gate,
    const void* k_in,
    const void* v_in,
    const void* q_norm_w,
    const void* k_norm_w,
    void* k_cache,
    void* v_cache,
    void* out,
    void* q_rot_out,
    int32_t seq_len,
    int32_t start_pos,
    int32_t capacity,
    int32_t causal,
    const int32_t* pos_buf) noexcept {
    if (seq_len <= 0 || start_pos < 0 || capacity <= 0 ||
        (!pos_buf && start_pos + seq_len > capacity) ||
        !q_and_gate || !k_in || !v_in || !q_norm_w || !k_norm_w || !k_cache || !v_cache || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.gqa_attn_cache");
    {
        const int kv_warps = seq_len * GQA_H_KV;
        const dim3 grid(static_cast<unsigned int>((kv_warps + 3) / 4));
        gqa_kv_write_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
            static_cast<const __nv_bfloat16*>(k_norm_w), static_cast<__nv_bfloat16*>(k_cache),
            static_cast<__nv_bfloat16*>(v_cache), seq_len, start_pos, capacity, pos_buf);
    }
    {
        const int attn_warps = seq_len * GQA_H_Q;
        const dim3 grid(static_cast<unsigned int>((attn_warps + 3) / 4));
        gqa_attn_cache_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_and_gate), static_cast<const __nv_bfloat16*>(q_norm_w),
            static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
            static_cast<__nv_bfloat16*>(out), static_cast<__nv_bfloat16*>(q_rot_out),
            seq_len, start_pos, causal, pos_buf);
    }
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "gqa_attn_cache_kernel");
}

// ---------------------------------------------------------------------------------------
// 6) BF16 logits GEMV: out[row] = bf16(dot_f32(x[k], table[row, k]))
//    Used for the LM head (embed_tokens rows, possibly a slice of the full table).
// ---------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void logits_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [k]
    const __nv_bfloat16* __restrict__ table,  // [rows, k]
    __nv_bfloat16* __restrict__ out,          // [rows]
    int rows,
    int k) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* t = table + static_cast<size_t>(row) * k;
    float acc = 0.0f;
    for (int i = tid; i < k; i += 256) {
        acc += __bfloat162float(x[i]) * __bfloat162float(t[i]);
    }
    acc = ace_warp_sum(acc);
    __shared__ float s_w[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = ace_warp_sum(tot);
        if (lane == 0) out[row] = __float2bfloat16(tot);
    }
}

mx_status launch_logits_gemv_bf16(
    cudaStream_t stream,
    const void* x,
    const void* table,
    void* out,
    int32_t rows,
    int32_t k) noexcept {
    if (rows <= 0 || k <= 0 || !x || !table || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.logits_gemv_bf16");
    logits_gemv_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(table),
        static_cast<__nv_bfloat16*>(out), rows, k);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "logits_gemv_bf16_kernel");
}

} // namespace mx::kernels
