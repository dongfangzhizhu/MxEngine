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
#include <cstdio>
#include <cuda_fp8.h>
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
    // Reference computes F.silu(gate) * up on BF16 tensors: SiLU is rounded to BF16
    // before the multiply, and the product is rounded again.
    const __nv_bfloat16 silu_bf = from_f32<T>(g / (1.0f + expf(-g)));
    const float silu_g = to_f32(silu_bf);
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

__device__ __forceinline__ float warp_sum_q35(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Qwen3.5 zero-centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + weight)
__global__ __launch_bounds__(256) void rmsnorm_unit_offset_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int hidden_dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * hidden_dim;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * hidden_dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += 256) {
        const float v = __bfloat162float(xr[i]);
        sq += v * v;
    }
    sq = warp_sum_q35(sq);
    __shared__ float s_w[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_q35(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int i = threadIdx.x; i < hidden_dim; i += 256) {
        // PyTorch evaluates RMSNorm(add=True) as F.rms_norm(x, (weight + 1.0).to(bf16), eps):
        // the (weight + 1) scale is rounded to BF16 before the FP32 multiply.
        const __nv_bfloat16 scale_bf = __float2bfloat16(1.0f + __bfloat162float(weight[i]));
        const float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(scale_bf);
        yr[i] = __float2bfloat16(v);
    }
}

// Int8 embedding lookup (row-wise scale; caller follows with FWHT-256 if convrot=true)
__global__ __launch_bounds__(256) void embed_lookup_i8_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const int8_t* __restrict__ weight_i8,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ out,
    int seq_len,
    int hidden_dim,
    int vocab_size) {
    const size_t total = static_cast<size_t>(seq_len) * hidden_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int s = static_cast<int>(idx / static_cast<size_t>(hidden_dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(hidden_dim));
    int tid = token_ids[s];
    if (tid < 0 || tid >= vocab_size) tid = 0;

    const float val = static_cast<float>(weight_i8[static_cast<size_t>(tid) * hidden_dim + c]) * weight_scale[tid];
    out[idx] = __float2bfloat16(val);
}

/*
 * Qwen3.5 Gated DeltaNet linear_attn recurrence + per-head gated RMSNorm (V-01, N-01, N-03).
 *   Grid:  32 blocks (one per value head h = 0..31; Q/K have 16 heads repeated 2x)
 *   Block: 128 threads (thread j owns state column S[0..127][j] in FP32)
 *   Inputs:
 *     qkv_conv: BF16 [seq, 8192] = [Q(2048), K(2048), V(4096)]
 *     z_gate:   BF16 [seq, 4096] = [seq, 32, 128]
 *     a_in:     BF16 [seq, 32]
 *     b_in:     BF16 [seq, 32]
 *     A_log:    F32  [32]
 *     dt_bias:  BF16 [32]
 *     norm_w:   F32  [128]
 *   Output:
 *     out:      BF16 [seq, 4096]
 */
__global__ __launch_bounds__(128) void gated_deltanet_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int seq_len) {
    constexpr int D = 128;
    const int h = blockIdx.x;    // 0..31
    const int qk_h = h >> 1;     // 0..15 (2x GQA repeat)
    const int j = threadIdx.x;   // 0..127

    float S[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) S[i] = 0.0f;

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_tmp[4];
    const int lane = j & 31;
    const int wid = j >> 5;
    const float neg_exp_a = -expf(a_log[h]);
    const float dt_b = __bfloat162float(dt_bias[h]);
    const float nw = norm_w[j];
    constexpr float inv_sqrt_d = 1.0f / 11.3137085f; // 1 / sqrt(128)

    for (int t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<size_t>(t) * 8192;
        const float q_raw = __bfloat162float(qkv_t[qk_h * D + j]);
        const float k_raw = __bfloat162float(qkv_t[2048 + qk_h * D + j]);
        const float v_t   = __bfloat162float(qkv_t[4096 + h * D + j]);

        // L2-normalize Q and K per head (FP32)
        float q_sq = warp_sum_q35(q_raw * q_raw);
        if (lane == 0) s_tmp[wid] = q_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? s_tmp[lane] : 0.0f;
            tot = warp_sum_q35(tot);
            if (lane == 0) s_tmp[0] = rsqrtf(tot + 1e-6f) * inv_sqrt_d;
        }
        __syncthreads();
        s_q[j] = q_raw * s_tmp[0];
        __syncthreads();

        float k_sq = warp_sum_q35(k_raw * k_raw);
        if (lane == 0) s_tmp[wid] = k_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? s_tmp[lane] : 0.0f;
            tot = warp_sum_q35(tot);
            if (lane == 0) s_tmp[0] = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        s_k[j] = k_raw * s_tmp[0];
        __syncthreads();

        // Decay & beta
        const float a_val = __bfloat162float(a_in[t * 32 + h]) + dt_b;
        const float softplus_a = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(neg_exp_a * softplus_a);
        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(b_in[t * 32 + h])));

        // S = decay * S; kv_mem_j = sum_i S[i][j] * k[i]
        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < D; ++i) {
            S[i] *= decay;
            kv_mem += S[i] * s_k[i];
        }
        const float delta = (v_t - kv_mem) * beta;

        // S[i][j] += k[i] * delta; o_j = sum_i S[i][j] * q[i]
        float o_val = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < D; ++i) {
            S[i] += s_k[i] * delta;
            o_val += S[i] * s_q[i];
        }

        // Per-head RMSNorm(o) * silu(z)
        float o_sq = warp_sum_q35(o_val * o_val);
        if (lane == 0) s_tmp[wid] = o_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 4) ? s_tmp[lane] : 0.0f;
            tot = warp_sum_q35(tot);
            if (lane == 0) s_tmp[0] = rsqrtf(tot / static_cast<float>(D) + 1e-6f);
        }
        __syncthreads();
        const float z_val = __bfloat162float(z_gate[static_cast<size_t>(t) * 4096 + h * D + j]);
        const float silu_z = z_val / (1.0f + expf(-z_val));
        out[static_cast<size_t>(t) * 4096 + h * D + j] = __float2bfloat16(o_val * s_tmp[0] * nw * silu_z);
        __syncthreads();
    }
}

/*
 * Qwen3.5 self_attn: Causal GQA (16 Q heads, 4 KV heads, head_dim = 256, partial RoPE = 64)
 * with fused Q/K unit-offset RMSNorm and output gating (q_proj outputs [Q, gate] interleaved per head).
 *   Grid: (seq_len * 16) warps via 4 warps/block -> one warp per (query_pos, head)
 */
__global__ __launch_bounds__(128) void qwen35_causal_gqa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_and_gate, // [seq, 8192] = [seq, 16, 2, 256]
    const __nv_bfloat16* __restrict__ k_all,      // [seq, 1024] = [seq, 4, 256]
    const __nv_bfloat16* __restrict__ v_all,      // [seq, 1024] = [seq, 4, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,   // [256]
    __nv_bfloat16* __restrict__ out,              // [seq, 4096]
    int seq_len) {
    constexpr int H_Q = 16;
    constexpr int H_KV = 4;
    constexpr int D = 256;
    constexpr int ROPE_D = 64;
    constexpr float inv_sqrt_d = 1.0f / 16.0f; // 1 / sqrt(256)

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 4 + wid;
    if (g_warp >= seq_len * H_Q) return;

    const int h = g_warp % H_Q;
    const int sq = g_warp / H_Q;
    const int kv_h = h >> 2; // 4 Q heads per KV head

    const __nv_bfloat16* q_ptr = q_and_gate + (static_cast<size_t>(sq) * H_Q + h) * (2 * D);
    const __nv_bfloat16* g_ptr = q_ptr + D;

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
    q_sq = warp_sum_q35(q_sq);
    const float q_inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, q_sq, 0) / static_cast<float>(D) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = q_reg[i] * q_inv_rms * (1.0f + __bfloat162float(q_norm_w[d]));
    }

    // Apply 1D partial RoPE on first 64 dims (i=0 -> d=0..31, i=1 -> d=32..63)
    {
        const float freq = 1.0f / powf(10000000.0f, static_cast<float>(lane * 2) / static_cast<float>(ROPE_D));
        const float ph = static_cast<float>(sq) * freq;
        const float sn = sinf(ph);
        const float cs = cosf(ph);
        const float a = q_reg[0];
        const float b = q_reg[1];
        q_reg[0] = a * cs - b * sn;
        q_reg[1] = b * cs + a * sn;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    // Causal loop: sk = 0 .. sq
    for (int sk = 0; sk <= sq; ++sk) {
        const __nv_bfloat16* k_ptr = k_all + (static_cast<size_t>(sk) * H_KV + kv_h) * D;
        const __nv_bfloat16* v_ptr = v_all + (static_cast<size_t>(sk) * H_KV + kv_h) * D;

        float k_reg[8];
        float k_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            k_reg[i] = __bfloat162float(k_ptr[d]);
            k_sq += k_reg[i] * k_reg[i];
        }
        k_sq = warp_sum_q35(k_sq);
        const float k_inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, k_sq, 0) / static_cast<float>(D) + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            k_reg[i] = k_reg[i] * k_inv_rms * (1.0f + __bfloat162float(k_norm_w[d]));
        }
        {
            const float freq = 1.0f / powf(10000000.0f, static_cast<float>(lane * 2) / static_cast<float>(ROPE_D));
            const float ph = static_cast<float>(sk) * freq;
            const float sn = sinf(ph);
            const float cs = cosf(ph);
            const float a = k_reg[0];
            const float b = k_reg[1];
            k_reg[0] = a * cs - b * sn;
            k_reg[1] = b * cs + a * sn;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += q_reg[i] * k_reg[i];
        dot = warp_sum_q35(dot);
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * inv_sqrt_d;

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
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(sq) * H_Q + h) * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        const float sig_g = 1.0f / (1.0f + expf(-g_reg[i]));
        o_ptr[d] = __float2bfloat16(acc[i] * inv_l * sig_g);
    }
}

} // namespace

mx_status launch_rmsnorm_unit_offset(
    cudaStream_t stream,
    const void* x,
    const void* weight,
    void* y,
    int32_t rows,
    int32_t hidden_dim,
    float eps) noexcept {
    if (rows <= 0 || hidden_dim <= 0 || !x || !weight || !y) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("llm.rmsnorm_unit_offset");
    rmsnorm_unit_offset_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(y), rows, hidden_dim, eps);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "rmsnorm_unit_offset_bf16_kernel");
}

mx_status launch_embed_lookup_i8(
    cudaStream_t stream,
    const int32_t* token_ids,
    const int8_t* weight_i8,
    const float* weight_scale,
    void* out,
    int32_t seq_len,
    int32_t hidden_dim,
    int32_t vocab_size) noexcept {
    if (seq_len <= 0 || hidden_dim <= 0 || vocab_size <= 0 || !token_ids || !weight_i8 || !weight_scale || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("llm.embed_lookup_i8");
    const size_t total = static_cast<size_t>(seq_len) * hidden_dim;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    embed_lookup_i8_bf16_kernel<<<grid, 256, 0, stream>>>(
        token_ids, weight_i8, weight_scale, static_cast<__nv_bfloat16*>(out), seq_len, hidden_dim, vocab_size);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "embed_lookup_i8_bf16_kernel");
}

mx_status launch_gated_deltanet(
    cudaStream_t stream,
    const void* qkv_conv,
    const void* z_gate,
    const void* a_in,
    const void* b_in,
    const float* a_log,
    const void* dt_bias,
    const float* norm_w,
    void* out,
    int32_t seq_len) noexcept {
    if (seq_len <= 0 || !qkv_conv || !z_gate || !a_in || !b_in || !a_log || !dt_bias || !norm_w || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("llm.gated_deltanet");
    gated_deltanet_bf16_kernel<<<32, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_conv),
        static_cast<const __nv_bfloat16*>(z_gate),
        static_cast<const __nv_bfloat16*>(a_in),
        static_cast<const __nv_bfloat16*>(b_in),
        a_log,
        static_cast<const __nv_bfloat16*>(dt_bias),
        norm_w,
        static_cast<__nv_bfloat16*>(out),
        seq_len);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "gated_deltanet_bf16_kernel");
}

mx_status launch_qwen35_causal_gqa(
    cudaStream_t stream,
    const void* q_and_gate,
    const void* k_all,
    const void* v_all,
    const void* q_norm_w,
    const void* k_norm_w,
    void* out,
    int32_t seq_len) noexcept {
    if (seq_len <= 0 || !q_and_gate || !k_all || !v_all || !q_norm_w || !k_norm_w || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("llm.qwen35_causal_gqa");
    const int total_warps = seq_len * 16;
    const dim3 grid(static_cast<unsigned int>((total_warps + 3) / 4));
    qwen35_causal_gqa_bf16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_and_gate),
        static_cast<const __nv_bfloat16*>(k_all),
        static_cast<const __nv_bfloat16*>(v_all),
        static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        static_cast<__nv_bfloat16*>(out),
        seq_len);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "qwen35_causal_gqa_bf16_kernel");
}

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
