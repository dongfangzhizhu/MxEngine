#include "kernels/mx_kernels.hpp"
#include "core/mx_internal.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace mx::kernels {

namespace {

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x3)));
}

__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    int32_t rows,
    int32_t hidden_dim,
    float eps)
{
    int32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * hidden_dim;
    __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * hidden_dim;

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (int32_t c = threadIdx.x; c < hidden_dim; c += blockDim.x) {
        float v = __bfloat162float(x_row[c]);
        local_sum += v;
        local_sq += v * v;
    }

    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(mask, local_sum, offset);
        local_sq += __shfl_down_sync(mask, local_sq, offset);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sum[warp] = local_sum;
        s_sq[warp] = local_sq;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float mean = 0.0f;
    float rstd = 1.0f;
    if (warp == 0) {
        float sum = (lane < num_warps) ? s_sum[lane] : 0.0f;
        float sq = (lane < num_warps) ? s_sq[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(mask, sum, offset);
            sq += __shfl_down_sync(mask, sq, offset);
        }
        if (lane == 0) {
            float m = sum / static_cast<float>(hidden_dim);
            float var = fmaxf(0.0f, sq / static_cast<float>(hidden_dim) - m * m);
            s_sum[0] = m;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    mean = s_sum[0];
    rstd = s_sq[0];

    for (int32_t c = threadIdx.x; c < hidden_dim; c += blockDim.x) {
        float v = (__bfloat162float(x_row[c]) - mean) * rstd;
        if (weight != nullptr) v *= __bfloat162float(weight[c]);
        if (bias != nullptr) v += __bfloat162float(bias[c]);
        if (scale != nullptr) v *= (1.0f + __bfloat162float(scale[c]));
        if (shift != nullptr) v += __bfloat162float(shift[c]);
        y_row[c] = __float2bfloat16(v);
    }
}

__global__ void gelu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int64_t count)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        y[i] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[i])));
    }
}

__global__ void geglu_pair_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t count)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float va = gelu_tanh_f32(__bfloat162float(a[i]));
        float vb = __bfloat162float(b[i]);
        out[i] = __float2bfloat16(va * vb);
    }
}

__global__ void conv1d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [C_in, L_in]
    const __nv_bfloat16* __restrict__ w,      // [C_out, C_in, K]
    const __nv_bfloat16* __restrict__ bias,   // [C_out] nullable
    __nv_bfloat16* __restrict__ y,            // [C_out, L_out]
    int32_t c_in,
    int32_t c_out,
    int32_t l_in,
    int32_t l_out,
    int32_t k,
    int32_t stride,
    int32_t pad,
    int32_t dilation,
    int32_t apply_gelu)
{
    int32_t o_pos = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t oc = blockIdx.y;
    if (o_pos >= l_out || oc >= c_out) return;

    float acc = bias ? __bfloat162float(bias[oc]) : 0.0f;
    const __nv_bfloat16* w_oc = w + static_cast<int64_t>(oc) * c_in * k;

    for (int32_t ic = 0; ic < c_in; ++ic) {
        const __nv_bfloat16* x_ic = x + static_cast<int64_t>(ic) * l_in;
        const __nv_bfloat16* w_row = w_oc + static_cast<int64_t>(ic) * k;
        for (int32_t ki = 0; ki < k; ++ki) {
            int32_t in_pos = o_pos * stride - pad + ki * dilation;
            if (in_pos >= 0 && in_pos < l_in) {
                acc += __bfloat162float(x_ic[in_pos]) * __bfloat162float(w_row[ki]);
            }
        }
    }
    if (apply_gelu) acc = gelu_tanh_f32(acc);
    y[static_cast<int64_t>(oc) * l_out + o_pos] = __float2bfloat16(acc);
}

__global__ void conv1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t c_in,
    int32_t c_out,
    int32_t l_in,
    int32_t l_out,
    int32_t k,
    int32_t stride,
    int32_t pad,
    int32_t dilation,
    int32_t apply_gelu)
{
    int32_t o_pos = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t oc = blockIdx.y;
    if (o_pos >= l_out || oc >= c_out) return;

    float acc = bias ? bias[oc] : 0.0f;
    const float* w_oc = w + static_cast<int64_t>(oc) * c_in * k;
    for (int32_t ic = 0; ic < c_in; ++ic) {
        const float* x_ic = x + static_cast<int64_t>(ic) * l_in;
        const float* w_row = w_oc + static_cast<int64_t>(ic) * k;
        for (int32_t ki = 0; ki < k; ++ki) {
            int32_t in_pos = o_pos * stride - pad + ki * dilation;
            if (in_pos >= 0 && in_pos < l_in) {
                acc += x_ic[in_pos] * w_row[ki];
            }
        }
    }
    if (apply_gelu) acc = gelu_tanh_f32(acc);
    y[static_cast<int64_t>(oc) * l_out + o_pos] = acc;
}

// Audit P1-04: Shared-memory KV-tiled, 4-warp online-softmax multi-head cross-attention.
// Eliminates per-KV-token double __syncthreads() (16x fewer barriers) and shares each [TILE_KV, head_dim]
// K/V tile across TILE_Q=4 query tokens in parallel warps (4x global K/V memory traffic reduction).
// Q: [seq_q, num_heads, head_dim], K/V: [seq_kv, num_heads, head_dim], Out: [seq_q, num_heads, head_dim]
// Optional bias: [num_heads, seq_q, seq_kv] FP32
constexpr int kCrossAttnTileQ = 4;
constexpr int kCrossAttnTileKV = 16;
constexpr int kCrossAttnMaxDimPerLane = 8; // supports head_dim up to 256 (8 * 32)

__global__ void cross_attn_bf16_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ attn_bias,
    __nv_bfloat16* __restrict__ out,
    int32_t seq_q,
    int32_t seq_kv,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float scale)
{
    // 4 warps = 128 threads; each warp owns one query row qi = blockIdx.x * 4 + warp
    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qi = blockIdx.x * kCrossAttnTileQ + warp;
    const int32_t h = blockIdx.y;
    if (h >= num_heads) return;

    // GQA: group query heads over shared KV heads (num_kv_heads == num_heads => MHA).
    const int32_t kv_heads = (num_kv_heads > 0) ? num_kv_heads : num_heads;
    const int32_t group = num_heads / kv_heads;
    const int32_t kv_h = h / (group > 0 ? group : 1);
    const int32_t stride_tok = num_heads * head_dim;
    const int32_t stride_kv = kv_heads * head_dim;
    const int32_t smem_stride = head_dim + 4; // bank-conflict padding

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* s_k = smem;
    __nv_bfloat16* s_v = smem + kCrossAttnTileKV * smem_stride;

    // Load this warp's query vector into registers once
    float q_reg[kCrossAttnMaxDimPerLane];
    float o_reg[kCrossAttnMaxDimPerLane];
    const bool valid_q = (qi < seq_q);
    const __nv_bfloat16* q_vec = valid_q ? (q + static_cast<int64_t>(qi) * stride_tok + h * head_dim) : nullptr;
    const int32_t iters = (head_dim + 31) >> 5;
    for (int32_t r = 0; r < iters; ++r) {
        int32_t d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim) ? __bfloat162float(q_vec[d]) : 0.0f;
        o_reg[r] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    constexpr unsigned kFullMask = 0xffffffffu;

    for (int32_t kv_base = 0; kv_base < seq_kv; kv_base += kCrossAttnTileKV) {
        const int32_t tile_len = min(kCrossAttnTileKV, seq_kv - kv_base);
        const int32_t total_load = tile_len * head_dim;

        // Cooperative coalesced load of K and V tile into shared memory (1 barrier per 16 KV tokens)
        for (int32_t idx = tid; idx < total_load; idx += blockDim.x) {
            int32_t tk = idx / head_dim;
            int32_t d = idx - tk * head_dim;
            int64_t g_off = static_cast<int64_t>(kv_base + tk) * stride_kv + kv_h * head_dim + d;
            s_k[tk * smem_stride + d] = k[g_off];
            s_v[tk * smem_stride + d] = v[g_off];
        }
        __syncthreads();

        if (valid_q) {
            for (int32_t tk = 0; tk < tile_len; ++tk) {
                const __nv_bfloat16* k_row = s_k + tk * smem_stride;
                const __nv_bfloat16* v_row = s_v + tk * smem_stride;

                float dot = 0.0f;
                for (int32_t r = 0; r < iters; ++r) {
                    int32_t d = r * 32 + lane;
                    if (d < head_dim) {
                        dot += q_reg[r] * __bfloat162float(k_row[d]);
                    }
                }
                // Pure warp-level reduction (zero __syncthreads!)
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(kFullMask, dot, off);
                }
                dot *= scale;
                if (attn_bias != nullptr) {
                    dot += attn_bias[(static_cast<int64_t>(h) * seq_q + qi) * seq_kv + (kv_base + tk)];
                }

                float m_new = fmaxf(m_i, dot);
                float exp_old = expf(m_i - m_new);
                float exp_cur = expf(dot - m_new);
                l_i = l_i * exp_old + exp_cur;
                for (int32_t r = 0; r < iters; ++r) {
                    int32_t d = r * 32 + lane;
                    if (d < head_dim) {
                        o_reg[r] = o_reg[r] * exp_old + exp_cur * __bfloat162float(v_row[d]);
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* out_vec = out + static_cast<int64_t>(qi) * stride_tok + h * head_dim;
        for (int32_t r = 0; r < iters; ++r) {
            int32_t d = r * 32 + lane;
            if (d < head_dim) {
                out_vec[d] = __float2bfloat16(o_reg[r] * inv_l);
            }
        }
    }
}

// BigVGAN Snake activation: y = x + (1/alpha) * sin^2(alpha * x), x: [C, L], alpha: [C]
__global__ void snake_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ y,
    int32_t channels,
    int32_t length)
{
    int32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t c = blockIdx.y;
    if (pos >= length || c >= channels) return;
    int64_t idx = static_cast<int64_t>(c) * length + pos;
    float a = alpha[c];
    float v = x[idx];
    float s = sinf(a * v);
    y[idx] = v + (fabsf(a) > 1e-8f ? (s * s / a) : 0.0f);
}

// GGUF Q4_K_M super-block (256 elements = 144 bytes):
// [0..1]   f16 d
// [2..3]   f16 dmin
// [4..15]  uint8 scales[12] (packed 6-bit scales & mins for 8 sub-blocks of 32)
// [16..143] uint8 qs[128] (4-bit quants, 4 pairs of 32 low/high nibbles)
__global__ void dequant_q4_k_m_bf16_kernel(
    const uint8_t* __restrict__ blocks,
    __nv_bfloat16* __restrict__ out,
    int64_t num_blocks)
{
    int64_t b = blockIdx.x;
    int32_t tid = threadIdx.x; // 0..255
    if (b >= num_blocks || tid >= 256) return;

    const uint8_t* blk = blocks + b * 144;
    uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    uint16_t dmin_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float dmin = __half2float(*reinterpret_cast<const __half*>(&dmin_bits));

    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;

    int32_t group64 = tid >> 6;         // 0..3
    int32_t within64 = tid & 63;        // 0..63
    int32_t sub = group64 * 2 + (within64 >= 32 ? 1 : 0); // 0..7
    int32_t q_byte_idx = group64 * 32 + (within64 & 31);
    uint8_t q_byte = qs[q_byte_idx];
    int32_t q_val = (within64 < 32) ? (q_byte & 0x0F) : ((q_byte >> 4) & 0x0F);

    uint8_t sc_q = 0, m_q = 0;
    if (sub < 4) {
        sc_q = sc[sub] & 63;
        m_q = sc[sub + 4] & 63;
    } else {
        sc_q = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4);
        m_q = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
    }

    float val = d * static_cast<float>(sc_q) * static_cast<float>(q_val) - dmin * static_cast<float>(m_q);
    out[b * 256 + tid] = __float2bfloat16(val);
}

// Audit P1-04: Shared-memory 2D spatial-tiled Causal 3D Conv (16x16 output tile + halo cached in smem).
// Cuts redundant global reads by up to kh*kw (9x for 3x3x3 causal video convolutions).
constexpr int kConv3dTileW = 16;
constexpr int kConv3dTileH = 16;

__global__ void conv3d_causal_bf16_tiled_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int32_t c_in,
    int32_t c_out,
    int32_t t_len,
    int32_t h,
    int32_t w_dim,
    int32_t kt,
    int32_t kh,
    int32_t kw,
    int32_t pad_h,
    int32_t pad_w)
{
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t tile_x0 = blockIdx.x * kConv3dTileW;
    const int32_t tile_y0 = blockIdx.y * kConv3dTileH;
    const int32_t ox = tile_x0 + tx;
    const int32_t oy = tile_y0 + ty;
    const int32_t z = blockIdx.z;
    const int32_t oc = z / t_len;
    const int32_t t = z - oc * t_len;
    if (oc >= c_out || t >= t_len) return;

    const int32_t sh_w = kConv3dTileW + kw - 1;
    const int32_t sh_h = kConv3dTileH + kh - 1;
    const int32_t sh_total = sh_w * sh_h;
    const int32_t tid = ty * kConv3dTileW + tx;

    extern __shared__ __nv_bfloat16 s_tile[];

    const int32_t hw = h * w_dim;
    const int64_t k_spatial = static_cast<int64_t>(kh) * kw;
    const int64_t k_vol = static_cast<int64_t>(kt) * k_spatial;
    const int64_t x_thw = static_cast<int64_t>(t_len) * hw;
    const __nv_bfloat16* w_oc = w + static_cast<int64_t>(oc) * c_in * k_vol;

    float acc = bias ? __bfloat162float(bias[oc]) : 0.0f;

    for (int32_t ic = 0; ic < c_in; ++ic) {
        const __nv_bfloat16* x_ic = x + static_cast<int64_t>(ic) * x_thw;
        const __nv_bfloat16* w_ic = w_oc + static_cast<int64_t>(ic) * k_vol;
        for (int32_t dt = 0; dt < kt; ++dt) {
            const int32_t it = t - (kt - 1) + dt;
            if (it < 0) continue; // causal zero-pad
            const __nv_bfloat16* x_t = x_ic + static_cast<int64_t>(it) * hw;
            const __nv_bfloat16* w_t = w_ic + static_cast<int64_t>(dt) * k_spatial;

            // Cooperatively stage (16 + kh - 1) x (16 + kw - 1) spatial patch into shared memory
            for (int32_t idx = tid; idx < sh_total; idx += kConv3dTileW * kConv3dTileH) {
                int32_t sy = idx / sh_w;
                int32_t sx = idx - sy * sh_w;
                int32_t iy = tile_y0 - pad_h + sy;
                int32_t ix = tile_x0 - pad_w + sx;
                if (iy >= 0 && iy < h && ix >= 0 && ix < w_dim) {
                    s_tile[idx] = x_t[iy * w_dim + ix];
                } else {
                    s_tile[idx] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            if (oy < h && ox < w_dim) {
                for (int32_t dy = 0; dy < kh; ++dy) {
                    const __nv_bfloat16* s_row = s_tile + (ty + dy) * sh_w + tx;
                    const __nv_bfloat16* w_row = w_t + dy * kw;
                    for (int32_t dx = 0; dx < kw; ++dx) {
                        acc += __bfloat162float(s_row[dx]) * __bfloat162float(w_row[dx]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (oy < h && ox < w_dim) {
        y[(static_cast<int64_t>(oc) * t_len + t) * hw + oy * w_dim + ox] = __float2bfloat16(acc);
    }
}

// Fallback causal 3D Conv for oversized kernels (kh/kw > 7 or c_out*t_len > 65535).
__global__ void conv3d_causal_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int32_t c_in,
    int32_t c_out,
    int32_t t_len,
    int32_t h,
    int32_t w_dim,
    int32_t kt,
    int32_t kh,
    int32_t kw,
    int32_t pad_h,
    int32_t pad_w)
{
    int32_t hw = h * w_dim;
    int32_t idx_hw = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t t = blockIdx.y;
    int32_t oc = blockIdx.z;
    if (idx_hw >= hw || t >= t_len || oc >= c_out) return;

    int32_t oy = idx_hw / w_dim;
    int32_t ox = idx_hw % w_dim;

    float acc = bias ? __bfloat162float(bias[oc]) : 0.0f;
    int64_t k_spatial = static_cast<int64_t>(kh) * kw;
    int64_t k_vol = static_cast<int64_t>(kt) * k_spatial;
    int64_t x_thw = static_cast<int64_t>(t_len) * hw;

    const __nv_bfloat16* w_oc = w + static_cast<int64_t>(oc) * c_in * k_vol;

    for (int32_t ic = 0; ic < c_in; ++ic) {
        const __nv_bfloat16* x_ic = x + static_cast<int64_t>(ic) * x_thw;
        const __nv_bfloat16* w_ic = w_oc + static_cast<int64_t>(ic) * k_vol;
        for (int32_t dt = 0; dt < kt; ++dt) {
            int32_t it = t - (kt - 1) + dt;
            if (it < 0) continue; // causal zero-pad
            const __nv_bfloat16* x_t = x_ic + static_cast<int64_t>(it) * hw;
            const __nv_bfloat16* w_t = w_ic + static_cast<int64_t>(dt) * k_spatial;
            for (int32_t dy = 0; dy < kh; ++dy) {
                int32_t iy = oy - pad_h + dy;
                if (iy < 0 || iy >= h) continue;
                for (int32_t dx = 0; dx < kw; ++dx) {
                    int32_t ix = ox - pad_w + dx;
                    if (ix < 0 || ix >= w_dim) continue;
                    acc += __bfloat162float(x_t[iy * w_dim + ix]) * __bfloat162float(w_t[dy * kw + dx]);
                }
            }
        }
    }
    y[(static_cast<int64_t>(oc) * t_len + t) * hw + idx_hw] = __float2bfloat16(acc);
}

} // namespace

mx_status launch_layernorm_bf16(
    cudaStream_t stream, const void* x, const void* weight, const void* bias,
    const void* shift, const void* scale, void* y,
    int32_t rows, int32_t hidden_dim, float eps) noexcept
{
    int threads = 256;
    if (hidden_dim <= 128) threads = 128;
    else if (hidden_dim >= 1024) threads = 512;
    layernorm_bf16_kernel<<<rows, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<__nv_bfloat16*>(y),
        rows, hidden_dim, eps);
    return mx::detail::map_cuda_error(cudaGetLastError(), "layernorm_bf16_kernel");
}

mx_status launch_gelu_bf16(cudaStream_t stream, const void* x, void* y, int64_t count) noexcept {
    int threads = 256;
    int blocks = static_cast<int>((count + threads - 1) / threads);
    gelu_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), count);
    return mx::detail::map_cuda_error(cudaGetLastError(), "gelu_bf16_kernel");
}

mx_status launch_geglu_pair_bf16(
    cudaStream_t stream, const void* a, const void* b, void* out, int64_t count) noexcept
{
    int threads = 256;
    int blocks = static_cast<int>((count + threads - 1) / threads);
    geglu_pair_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        count);
    return mx::detail::map_cuda_error(cudaGetLastError(), "geglu_pair_bf16_kernel");
}

mx_status launch_conv1d(
    cudaStream_t stream, int32_t dtype,
    const void* x, const void* w, const void* bias, void* y,
    int32_t c_in, int32_t c_out, int32_t l_in, int32_t k,
    int32_t stride, int32_t pad, int32_t dilation, int32_t apply_gelu) noexcept
{
    int32_t l_out = (l_in + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    if (l_out <= 0) return MX_ERR_INVALID_ARGUMENT;
    dim3 block(256, 1, 1);
    dim3 grid((l_out + 255) / 256, c_out, 1);
    if (dtype == MX_DTYPE_BF16) {
        conv1d_bf16_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(w),
            static_cast<const __nv_bfloat16*>(bias),
            static_cast<__nv_bfloat16*>(y),
            c_in, c_out, l_in, l_out, k, stride, pad, dilation, apply_gelu);
    } else if (dtype == MX_DTYPE_F32) {
        conv1d_f32_kernel<<<grid, block, 0, stream>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(w),
            static_cast<const float*>(bias),
            static_cast<float*>(y),
            c_in, c_out, l_in, l_out, k, stride, pad, dilation, apply_gelu);
    } else {
        return MX_ERR_UNSUPPORTED;
    }
    return mx::detail::map_cuda_error(cudaGetLastError(), "conv1d_kernel");
}

mx_status launch_cross_attn_bf16(
    cudaStream_t stream, const void* q, const void* k, const void* v,
    const float* attn_bias, void* out,
    int32_t seq_q, int32_t seq_kv, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, float scale) noexcept
{
    const int32_t kv_heads = num_kv_heads > 0 ? num_kv_heads : num_heads;
    if (head_dim <= 0 || head_dim > 256 || seq_q <= 0 || seq_kv <= 0 || num_heads <= 0 ||
        kv_heads <= 0 || kv_heads > num_heads || (num_heads % kv_heads) != 0) {
        return MX_ERR_UNSUPPORTED;
    }
    dim3 grid((seq_q + kCrossAttnTileQ - 1) / kCrossAttnTileQ, num_heads, 1);
    dim3 block(kCrossAttnTileQ * 32, 1, 1); // 4 warps = 128 threads
    const size_t smem_bytes = static_cast<size_t>(2 * kCrossAttnTileKV * (head_dim + 4)) * sizeof(__nv_bfloat16);
    cross_attn_bf16_tiled_kernel<<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        attn_bias,
        static_cast<__nv_bfloat16*>(out),
        seq_q, seq_kv, num_heads, kv_heads, head_dim, scale);
    return mx::detail::map_cuda_error(cudaGetLastError(), "cross_attn_bf16_tiled_kernel");
}

mx_status launch_snake_f32(
    cudaStream_t stream, const float* x, const float* alpha, float* y,
    int32_t channels, int32_t length) noexcept
{
    dim3 block(256, 1, 1);
    dim3 grid((length + 255) / 256, channels, 1);
    snake_f32_kernel<<<grid, block, 0, stream>>>(x, alpha, y, channels, length);
    return mx::detail::map_cuda_error(cudaGetLastError(), "snake_f32_kernel");
}

mx_status launch_dequant_q4_k_m_bf16(
    cudaStream_t stream, const uint8_t* blocks, void* out, int64_t num_blocks) noexcept
{
    if (num_blocks <= 0) return MX_ERR_INVALID_ARGUMENT;
    dequant_q4_k_m_bf16_kernel<<<static_cast<uint32_t>(num_blocks), 256, 0, stream>>>(
        blocks, static_cast<__nv_bfloat16*>(out), num_blocks);
    return mx::detail::map_cuda_error(cudaGetLastError(), "dequant_q4_k_m_bf16_kernel");
}

mx_status launch_conv3d_causal_bf16(
    cudaStream_t stream, const void* x, const void* w, const void* bias, void* y,
    int32_t c_in, int32_t c_out, int32_t t_len, int32_t h, int32_t w_dim,
    int32_t kt, int32_t kh, int32_t kw, int32_t pad_h, int32_t pad_w) noexcept
{
    const int64_t z_dim = static_cast<int64_t>(c_out) * t_len;
    if (kh <= 7 && kw <= 7 && z_dim > 0 && z_dim <= 65535) {
        dim3 block(kConv3dTileW, kConv3dTileH, 1);
        dim3 grid((w_dim + kConv3dTileW - 1) / kConv3dTileW,
                  (h + kConv3dTileH - 1) / kConv3dTileH,
                  static_cast<uint32_t>(z_dim));
        const size_t smem_bytes = static_cast<size_t>((kConv3dTileW + kw - 1) * (kConv3dTileH + kh - 1)) * sizeof(__nv_bfloat16);
        conv3d_causal_bf16_tiled_kernel<<<grid, block, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(w),
            static_cast<const __nv_bfloat16*>(bias),
            static_cast<__nv_bfloat16*>(y),
            c_in, c_out, t_len, h, w_dim, kt, kh, kw, pad_h, pad_w);
        return mx::detail::map_cuda_error(cudaGetLastError(), "conv3d_causal_bf16_tiled_kernel");
    }

    int32_t hw = h * w_dim;
    dim3 block(256, 1, 1);
    dim3 grid((hw + 255) / 256, t_len, c_out);
    conv3d_causal_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(y),
        c_in, c_out, t_len, h, w_dim, kt, kh, kw, pad_h, pad_w);
    return mx::detail::map_cuda_error(cudaGetLastError(), "conv3d_causal_bf16_kernel");
}

namespace {

// Audit D10: Causal 3D im2col for a single temporal output slice t_idx -> col [K_col, H*W] BF16
// where K_col = c_in * kt * kh * kw. Enables cuBLASLt BF16 Tensor Core GEMM across all c_out
// simultaneously (reading input ONCE per temporal slice instead of c_out times!).
__global__ void im2col_conv3d_causal_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ col,
    int32_t c_in,
    int32_t t_len,
    int32_t t_idx,
    int32_t h,
    int32_t w_dim,
    int32_t kt,
    int32_t kh,
    int32_t kw,
    int32_t pad_h,
    int32_t pad_w)
{
    const int32_t hw = h * w_dim;
    const int32_t k_spatial = kh * kw;
    const int32_t k_vol = kt * k_spatial;
    const int32_t k_col = c_in * k_vol;
    const int64_t total = static_cast<int64_t>(k_col) * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t k_row = static_cast<int32_t>(idx / hw);
    const int32_t pos = static_cast<int32_t>(idx - static_cast<int64_t>(k_row) * hw);
    const int32_t oy = pos / w_dim;
    const int32_t ox = pos - oy * w_dim;

    const int32_t ic = k_row / k_vol;
    int32_t rem = k_row - ic * k_vol;
    const int32_t dt = rem / k_spatial;
    rem -= dt * k_spatial;
    const int32_t dy = rem / kw;
    const int32_t dx = rem - dy * kw;

    const int32_t it = t_idx - (kt - 1) + dt;
    const int32_t iy = oy - pad_h + dy;
    const int32_t ix = ox - pad_w + dx;
    if (it >= 0 && it < t_len && iy >= 0 && iy < h && ix >= 0 && ix < w_dim) {
        col[idx] = x[((static_cast<int64_t>(ic) * t_len + it) * h + iy) * w_dim + ix];
    } else {
        col[idx] = __float2bfloat16(0.0f);
    }
}

__global__ void add_bias_bf16_chw_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int32_t c_out,
    int32_t hw)
{
    const int64_t total = static_cast<int64_t>(c_out) * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t oc = static_cast<int32_t>(idx / hw);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[oc]));
}

__global__ void scale_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    float scale,
    int64_t count)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * scale);
    }
}

} // namespace

mx_status launch_im2col_conv3d_causal_bf16(
    cudaStream_t stream, const void* x_bf16, void* col_bf16,
    int32_t c_in, int32_t t_len, int32_t t_idx, int32_t h, int32_t w_dim,
    int32_t kt, int32_t kh, int32_t kw, int32_t pad_h, int32_t pad_w) noexcept
{
    const int64_t total = static_cast<int64_t>(c_in) * kt * kh * kw * h * w_dim;
    if (total <= 0) return MX_ERR_INVALID_ARGUMENT;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    im2col_conv3d_causal_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<__nv_bfloat16*>(col_bf16),
        c_in, t_len, t_idx, h, w_dim, kt, kh, kw, pad_h, pad_w);
    return mx::detail::map_cuda_error(cudaGetLastError(), "im2col_conv3d_causal_bf16_kernel");
}

mx_status launch_add_bias_bf16_chw(
    cudaStream_t stream, void* y_bf16, const void* bias_bf16,
    int32_t c_out, int32_t hw) noexcept
{
    const int64_t total = static_cast<int64_t>(c_out) * hw;
    if (total <= 0) return MX_STATUS_OK;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    add_bias_bf16_chw_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16),
        c_out, hw);
    return mx::detail::map_cuda_error(cudaGetLastError(), "add_bias_bf16_chw_kernel");
}

mx_status launch_scale_bf16(
    cudaStream_t stream, const void* src_bf16, void* dst_bf16,
    float scale, int64_t count) noexcept
{
    if (count <= 0) return MX_STATUS_OK;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    scale_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_bfloat16*>(dst_bf16),
        scale, count);
    return mx::detail::map_cuda_error(cudaGetLastError(), "scale_bf16_kernel");
}

} // namespace mx::kernels
