/*
 * Kernel: FLUX.2 VAE Decoder Ops (FP32, K-15 naive-correct reference)
 * Refs: AGENTS.md K-09, K-10, K-11, K-12, K-15, N-01, N-02, N-03, A-15, A-31, V-08
 *
 * Ops:
 *   1) vae_bn_unpatchify: [128, H, W] -> BN denorm -> 2x2 unpatchify -> [32, 2H, 2W]
 *   2) groupnorm_nchw:    GroupNorm(num_groups, eps=1e-6) + optional SiLU on [C, H, W]
 *   3) conv2d_nchw:       Conv2d (k=1 p=0 or k=3 p=1, s=1) + bias on [C_in, H, W] -> [C_out, H, W]
 *   4) upsample_2x_nchw:  Nearest-neighbor 2x spatial upsample [C, H, W] -> [C, 2H, 2W]
 *   5) nchw_to_nhwc_rgb:  Convert NCHW [-1, 1] -> NHWC [0, 1] clamped sRGB (A-15)
 *
 * DType policy (N-01, N-02, V-08):
 *   FP32 throughout (matching OpenMOSS official torch_dtype={"vae": torch.float32}).
 * Determinism (N-03):
 *   100% deterministic (zero atomicAdd).
 */

#include "kernels/mx_kernels.hpp"

#include <nvtx3/nvToolsExt.h>

#include <cfloat>
#include <cmath>

namespace mx::kernels {

namespace {

__global__ __launch_bounds__(256) void vae_bn_unpatchify_kernel(
    const float* __restrict__ x_tokens, // [H*W, 128] or [128, H, W] (layout_tokens=1 if [H*W, 128])
    const float* __restrict__ bn_mean,  // [128]
    const float* __restrict__ bn_var,   // [128]
    float* __restrict__ out_nchw,       // [32, 2*H, 2*W]
    int H,
    int W,
    float bn_eps,
    int layout_tokens) {
    const int total = 128 * H * W;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int w = idx % W;
    const int tmp = idx / W;
    const int h = tmp % H;
    const int c128 = tmp / H; // 0..127 = c32*4 + py*2 + px

    const float raw = layout_tokens
        ? x_tokens[(h * W + w) * 128 + c128]
        : x_tokens[(c128 * H + h) * W + w];

    const float val = raw * sqrtf(bn_var[c128] + bn_eps) + bn_mean[c128];

    const int c32 = c128 >> 2;
    const int sub = c128 & 3;
    const int py = sub >> 1;
    const int px = sub & 1;

    const int out_h = h * 2 + py;
    const int out_w = w * 2 + px;
    out_nchw[(c32 * (2 * H) + out_h) * (2 * W) + out_w] = val;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// One block (256 threads) per group
__global__ __launch_bounds__(256) void groupnorm_nchw_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C,
    int H,
    int W,
    int num_groups,
    float eps,
    int apply_silu) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;

    const int c_per_g = C / num_groups;
    const int hw = H * W;
    const int group_elems = c_per_g * hw;
    const int c_start = g * c_per_g;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_elems; i += 256) {
        const int c = c_start + (i / hw);
        const int s = i % hw;
        const float v = x[static_cast<size_t>(c) * hw + s];
        sum += v;
        sum_sq += v * v;
    }

    sum = warp_sum(sum);
    sum_sq = warp_sum(sum_sq);

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_sum[wid] = sum;
        s_sq[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float ts = (lane < 8) ? s_sum[lane] : 0.0f;
        float tq = (lane < 8) ? s_sq[lane] : 0.0f;
        ts = warp_sum(ts);
        tq = warp_sum(tq);
        if (lane == 0) {
            const float mean = ts / static_cast<float>(group_elems);
            const float var = fmaxf(0.0f, tq / static_cast<float>(group_elems) - mean * mean);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (int i = threadIdx.x; i < group_elems; i += 256) {
        const int c = c_start + (i / hw);
        const int s = i % hw;
        const size_t idx = static_cast<size_t>(c) * hw + s;
        float v = (x[idx] - mean) * inv_std * weight[c] + bias[c];
        if (apply_silu) {
            v = v / (1.0f + expf(-v));
        }
        y[idx] = v;
    }
}

// Channel-wise spatial RMSNorm (Wan 2.1 / Qwen-Image 2.1 VAE RMS_norm):
// One block (128 threads) per spatial pixel p in [0, H*W).
// y[c, p] = silu_if(x[c, p] / sqrt(mean_c(x[:, p]^2) + eps) * weight[c] + bias[c])
__global__ __launch_bounds__(128) void rmsnorm_nchw_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C,
    int hw,
    float eps,
    int apply_silu) {
    const int p = blockIdx.x;
    if (p >= hw) return;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += 128) {
        const float v = x[static_cast<size_t>(c) * hw + p];
        sum_sq += v * v;
    }
    sum_sq = warp_sum(sum_sq);

    __shared__ float s_sq[4];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_sq[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        float tq = (lane < 4) ? s_sq[lane] : 0.0f;
        tq = warp_sum(tq);
        if (lane == 0) {
            s_sq[0] = rsqrtf(tq / static_cast<float>(C) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_sq[0];
    for (int c = threadIdx.x; c < C; c += 128) {
        const size_t idx = static_cast<size_t>(c) * hw + p;
        float v = x[idx] * inv_rms * weight[c] + bias[c];
        if (apply_silu) {
            v = v / (1.0f + expf(-v));
        }
        y[idx] = v;
    }
}

__global__ __launch_bounds__(256) void conv2d_nchw_kernel(
    const float* __restrict__ x,      // [C_in, H, W]
    const float* __restrict__ weight, // [C_out, C_in, K, K]
    const float* __restrict__ bias,   // [C_out] (nullable)
    float* __restrict__ y,            // [C_out, H, W]
    int c_in,
    int c_out,
    int H,
    int W,
    int ksize,
    int pad) {
    const size_t hw = static_cast<size_t>(H) * W;
    const size_t total = static_cast<size_t>(c_out) * hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int oc = static_cast<int>(idx / hw);
    const int rem = static_cast<int>(idx % hw);
    const int oh = rem / W;
    const int ow = rem % W;

    float acc = bias ? bias[oc] : 0.0f;
    const float* w_oc = weight + static_cast<size_t>(oc) * c_in * ksize * ksize;

    if (ksize == 1 && pad == 0) {
        for (int ic = 0; ic < c_in; ++ic) {
            acc += x[static_cast<size_t>(ic) * hw + rem] * w_oc[ic];
        }
    } else {
        for (int ic = 0; ic < c_in; ++ic) {
            const float* x_ic = x + static_cast<size_t>(ic) * hw;
            const float* w_ic = w_oc + static_cast<size_t>(ic) * ksize * ksize;
            for (int kh = 0; kh < ksize; ++kh) {
                const int ih = oh + kh - pad;
                if (ih < 0 || ih >= H) continue;
                for (int kw = 0; kw < ksize; ++kw) {
                    const int iw = ow + kw - pad;
                    if (iw < 0 || iw >= W) continue;
                    acc += x_ic[ih * W + iw] * w_ic[kh * ksize + kw];
                }
            }
        }
    }
    y[idx] = acc;
}

__global__ __launch_bounds__(256) void upsample_nearest2x_nchw_kernel(
    const float* __restrict__ x, // [C, H, W]
    float* __restrict__ y,       // [C, 2H, 2W]
    int C,
    int H,
    int W) {
    const int out_h = H * 2;
    const int out_w = W * 2;
    const size_t out_hw = static_cast<size_t>(out_h) * out_w;
    const size_t total = static_cast<size_t>(C) * out_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx / out_hw);
    const int rem = static_cast<int>(idx % out_hw);
    const int oy = rem / out_w;
    const int ox = rem % out_w;
    const int iy = oy >> 1;
    const int ix = ox >> 1;
    y[idx] = x[(static_cast<size_t>(c) * H + iy) * W + ix];
}

__global__ __launch_bounds__(256) void upsample_nearest2x_nchw_u16_kernel(
    const uint16_t* __restrict__ x, // [C, H, W] BF16/F16
    uint16_t* __restrict__ y,       // [C, 2H, 2W] BF16/F16
    int C,
    int H,
    int W) {
    const int out_h = H * 2;
    const int out_w = W * 2;
    const size_t out_hw = static_cast<size_t>(out_h) * out_w;
    const size_t total = static_cast<size_t>(C) * out_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx / out_hw);
    const int rem = static_cast<int>(idx % out_hw);
    const int oy = rem / out_w;
    const int ox = rem % out_w;
    const int iy = oy >> 1;
    const int ix = ox >> 1;
    y[idx] = x[(static_cast<size_t>(c) * H + iy) * W + ix];
}

__global__ __launch_bounds__(256) void nchw_to_nhwc_rgb01_kernel(
    const float* __restrict__ x_nchw, // [3, H, W] in [-1, 1]
    float* __restrict__ y_nhwc,       // [H, W, 3] in [0, 1]
    int H,
    int W) {
    const size_t hw = static_cast<size_t>(H) * W;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= hw) return;

    for (int c = 0; c < 3; ++c) {
        float v = (x_nchw[static_cast<size_t>(c) * hw + idx] + 1.0f) * 0.5f;
        v = fminf(1.0f, fmaxf(0.0f, v));
        y_nhwc[idx * 3 + c] = v;
    }
}

// Single-head spatial self-attention for VAE mid_block (arbitrary C, e.g. 384 or 512)
// Input Q, K, V: [C, S] (NCHW flattened spatially, S = H * W), Output: [C, S]
__global__ __launch_bounds__(256) void vae_spatial_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int C,
    int S,
    float inv_sqrt_c) {
    const int sq = blockIdx.x;
    if (sq >= S) return;

    // Step 1: compute max score over all sk
    // Each thread handles a subset of channels for dot products? Simpler & exact:
    // Use 1 block per query position sq; each thread computes scores for sk = tid, tid+256, ...
    // Wait: S can be 1024..4096. Online softmax per channel thread is clean and O(1) shared mem!
    // One thread per channel c (up to 512 threads -> 256 threads with 2 channels/thread).
    // Better: compute score(sq, sk) collaboratively in shared memory for each sk!
    __shared__ float s_partial[8];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    // Support up to C = 2048 (8 channels/thread in a 256-thread block: covers FLUX 512, Qwen2.1 768/1152, etc.)
    const int n_chunks = (C + 255) >> 8;
    float q_reg[8];
    float acc[8];
#pragma unroll
    for (int k_it = 0; k_it < 8; ++k_it) {
        const int c = threadIdx.x + (k_it << 8);
        q_reg[k_it] = (c < C) ? q[static_cast<size_t>(c) * S + sq] : 0.0f;
        acc[k_it] = 0.0f;
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    for (int sk = 0; sk < S; ++sk) {
        float dot = 0.0f;
        for (int k_it = 0; k_it < n_chunks; ++k_it) {
            const int c = threadIdx.x + (k_it << 8);
            if (c < C) dot += q_reg[k_it] * k[static_cast<size_t>(c) * S + sk];
        }

        dot = warp_sum(dot);
        if (lane == 0) s_partial[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float total = (lane < 8) ? s_partial[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) s_partial[0] = total * inv_sqrt_c;
        }
        __syncthreads();

        const float score = s_partial[0];
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int k_it = 0; k_it < n_chunks; ++k_it) {
            const int c = threadIdx.x + (k_it << 8);
            if (c < C) {
                acc[k_it] = acc[k_it] * alpha + p * v[static_cast<size_t>(c) * S + sk];
            }
        }
    }

    const float inv_l = 1.0f / l_i;
    for (int k_it = 0; k_it < n_chunks; ++k_it) {
        const int c = threadIdx.x + (k_it << 8);
        if (c < C) out[static_cast<size_t>(c) * S + sq] = acc[k_it] * inv_l;
    }
}

// Wan 2.2 / Qwen-Image 2.1 residual VAE stage shortcut (T=1 single-frame):
// mode 0 = AvgDown2D: [c_in, h_in, w_in] -> [c_out, h_in/fs, w_in/fs]
// mode 1 = DupUp2D:   [c_in, h_in, w_in] -> [c_out, h_in*fs, w_in*fs] (first_chunk keeps sub_t = factor_t - 1)
__global__ __launch_bounds__(256) void vae_res_shortcut_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int mode,
    int c_in,
    int c_out,
    int h_in,
    int w_in,
    int factor_s,
    int factor_t) {
    const int h_out = (mode == 0) ? (h_in / factor_s) : (h_in * factor_s);
    const int w_out = (mode == 0) ? (w_in / factor_s) : (w_in * factor_s);
    const size_t out_hw = static_cast<size_t>(h_out) * w_out;
    const size_t in_hw = static_cast<size_t>(h_in) * w_in;
    const size_t total = static_cast<size_t>(c_out) * out_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int oc = static_cast<int>(idx / out_hw);
    const int rem = static_cast<int>(idx % out_hw);
    const int oy = rem / w_out;
    const int ox = rem % w_out;
    const int fs2 = factor_s * factor_s;
    const int factor = factor_t * fs2;

    if (mode == 0) {
        // AvgDown3D (T=1, causal pad_t = factor_t - 1 zeros before frame 0)
        const int group_size = (c_in * factor) / c_out;
        float sum = 0.0f;
        const int base_flat = oc * group_size;
        for (int g = 0; g < group_size; ++g) {
            const int flat = base_flat + g;
            const int ic = flat / factor;
            const int r = flat % factor;
            const int sub_t = r / fs2;
            if (factor_t == 2 && sub_t == 0) {
                continue; // zero-padded temporal slot
            }
            const int sr = r % fs2;
            const int sy = sr / factor_s;
            const int sx = sr % factor_s;
            sum += x[static_cast<size_t>(ic) * in_hw + (oy * factor_s + sy) * w_in + (ox * factor_s + sx)];
        }
        y[idx] = sum / static_cast<float>(group_size);
    } else {
        // DupUp3D (T=1, first_chunk keeps sub_t = factor_t - 1)
        const int repeats = (c_out * factor) / c_in;
        const int ih = oy / factor_s;
        const int sy = oy % factor_s;
        const int iw = ox / factor_s;
        const int sx = ox % factor_s;
        const int sub_t = factor_t - 1;
        const int flat = ((oc * factor_t + sub_t) * factor_s + sy) * factor_s + sx;
        const int ic = flat / repeats;
        y[idx] = x[static_cast<size_t>(ic) * in_hw + ih * w_in + iw];
    }
}

__global__ __launch_bounds__(256) void im2col_nchw_k3p1_strip_kernel(
    const float* __restrict__ x,      // [C_in, H, W]
    float* __restrict__ col_out,      // [C_in * K*K, strip_h * W]
    int c_in,
    int h,
    int w,
    int h_start,
    int strip_h,
    int ksize,
    int pad) {
    const size_t strip_hw = static_cast<size_t>(strip_h) * w;
    const size_t kk = static_cast<size_t>(ksize) * ksize;
    const size_t k_dim = static_cast<size_t>(c_in) * kk;
    const size_t total = k_dim * strip_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t col_pos = idx % strip_hw;
    const size_t k_idx = idx / strip_hw;
    const int ow = static_cast<int>(col_pos % static_cast<size_t>(w));
    const int oh = h_start + static_cast<int>(col_pos / static_cast<size_t>(w));

    const int ci = static_cast<int>(k_idx / kk);
    const int k_rem = static_cast<int>(k_idx % kk);
    const int ky = k_rem / ksize;
    const int kx = k_rem % ksize;

    const int ih = oh + ky - pad;
    const int iw = ow + kx - pad;
    float val = 0.0f;
    if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
        val = x[(static_cast<size_t>(ci) * h + ih) * w + iw];
    }
    col_out[idx] = val;
}

__global__ __launch_bounds__(256) void add_bias_nchw_kernel(
    float* __restrict__ y,           // [C_out, H, W]
    const float* __restrict__ bias,  // [C_out]
    int c_out,
    int h,
    int w) {
    const size_t hw = static_cast<size_t>(h) * w;
    const size_t total = static_cast<size_t>(c_out) * hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int co = static_cast<int>(idx / hw);
    y[idx] += bias[co];
}

__global__ __launch_bounds__(256) void row_softmax_f32_kernel(
    float* __restrict__ x, // [rows, cols] in-place
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    float* xr = x + static_cast<size_t>(row) * cols;
    float local_max = -FLT_MAX;
    for (int c = threadIdx.x; c < cols; c += 256) {
        local_max = fmaxf(local_max, xr[c]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_w[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_w[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) s_w[0] = m;
    }
    __syncthreads();
    const float row_max = s_w[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) {
        const float e = expf(xr[c] - row_max);
        xr[c] = e;
        local_sum += e;
    }
    local_sum = warp_sum(local_sum);
    if (lane == 0) s_w[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_w[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_w[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv_sum = s_w[0];
    for (int c = threadIdx.x; c < cols; c += 256) {
        xr[c] *= inv_sum;
    }
}

__global__ __launch_bounds__(256) void nhwc_rgb01_to_nchw_neg11_kernel(
    const float* __restrict__ x_nhwc, // [H, W, 3] in [0, 1]
    float* __restrict__ y_nchw,       // [3, H, W] in [-1, 1]
    int h,
    int w) {
    const size_t hw = static_cast<size_t>(h) * w;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= hw) return;
    y_nchw[0 * hw + idx] = x_nhwc[idx * 3 + 0] * 2.0f - 1.0f;
    y_nchw[1 * hw + idx] = x_nhwc[idx * 3 + 1] * 2.0f - 1.0f;
    y_nchw[2 * hw + idx] = x_nhwc[idx * 3 + 2] * 2.0f - 1.0f;
}

// Diffusers AutoencoderKL Downsample2D: F.pad(x, (0, 1, 0, 1)) then Conv2d(k=3, stride=2, pad=0)
__global__ __launch_bounds__(256) void im2col_nchw_k3s2_asym_kernel(
    const float* __restrict__ x,      // [C_in, H_in, W_in]
    float* __restrict__ col_out,      // [C_in * 9, strip_h_out * W_out]
    int c_in,
    int h_in,
    int w_in,
    int h_out_start,
    int strip_h_out,
    int pad) {
    const int w_out = w_in >> 1;
    const size_t strip_hw = static_cast<size_t>(strip_h_out) * w_out;
    const size_t k_dim = static_cast<size_t>(c_in) * 9;
    const size_t total = k_dim * strip_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t col_pos = idx % strip_hw;
    const size_t k_idx = idx / strip_hw;
    const int ow = static_cast<int>(col_pos % static_cast<size_t>(w_out));
    const int oh = h_out_start + static_cast<int>(col_pos / static_cast<size_t>(w_out));

    const int ci = static_cast<int>(k_idx / 9);
    const int k_rem = static_cast<int>(k_idx % 9);
    const int ky = k_rem / 3;
    const int kx = k_rem % 3;

    const int ih = oh * 2 + ky - pad; // pad=0: asym (0,1,0,1) for VAE; pad=1: symmetric padding=1 for UNet Conv2d(k=3,s=2,p=1)
    const int iw = ow * 2 + kx - pad;
    float val = 0.0f;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
        val = x[(static_cast<size_t>(ci) * h_in + ih) * w_in + iw];
    }
    col_out[idx] = val;
}

// Takes first 32 mean channels of [64, 2*lh, 2*lw] -> 2x2 patchify -> BN normalize -> [lh*lw, 128]
__global__ __launch_bounds__(256) void vae_patchify_bn_norm_kernel(
    const float* __restrict__ x_nchw_64,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    float* __restrict__ out_tokens,
    int lh,
    int lw,
    float bn_eps) {
    const int total = 128 * lh * lw;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c128 = idx % 128;
    const int tok = idx / 128;
    const int h = tok / lw;
    const int w = tok % lw;

    const int c32 = c128 >> 2;
    const int sub = c128 & 3;
    const int py = sub >> 1;
    const int px = sub & 1;

    const int in_h = h * 2 + py;
    const int in_w = w * 2 + px;
    const float raw = x_nchw_64[(static_cast<size_t>(c32) * (2 * lh) + in_h) * (2 * lw) + in_w];
    out_tokens[idx] = (raw - bn_mean[c128]) * rsqrtf(bn_var[c128] + bn_eps);
}

} // namespace

mx_status launch_nhwc_rgb01_to_nchw_neg11(
    cudaStream_t stream,
    const float* x_nhwc,
    float* y_nchw,
    int32_t h,
    int32_t w) noexcept {
    if (h <= 0 || w <= 0 || !x_nhwc || !y_nchw) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.nhwc_to_nchw");
    const size_t hw = static_cast<size_t>(h) * w;
    const dim3 grid(static_cast<unsigned int>((hw + 255) / 256));
    nhwc_rgb01_to_nchw_neg11_kernel<<<grid, 256, 0, stream>>>(x_nhwc, y_nchw, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "nhwc_rgb01_to_nchw_neg11_kernel");
}

mx_status launch_im2col_nchw_k3s2_asym(
    cudaStream_t stream,
    const float* x,
    float* col_out,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t h_out_start,
    int32_t strip_h_out,
    int32_t pad) noexcept {
    if (c_in <= 0 || h_in <= 0 || w_in <= 0 || strip_h_out <= 0 || !x || !col_out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.im2col_k3s2");
    const size_t total = static_cast<size_t>(c_in) * 9 * strip_h_out * (w_in >> 1);
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    im2col_nchw_k3s2_asym_kernel<<<grid, 256, 0, stream>>>(x, col_out, c_in, h_in, w_in, h_out_start, strip_h_out, pad);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "im2col_nchw_k3s2_asym_kernel");
}

mx_status launch_vae_patchify_bn_norm(
    cudaStream_t stream,
    const float* x_nchw_64,
    const float* bn_mean,
    const float* bn_var,
    float* out_tokens,
    int32_t lh,
    int32_t lw,
    float bn_eps) noexcept {
    if (lh <= 0 || lw <= 0 || !x_nchw_64 || !bn_mean || !bn_var || !out_tokens) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.patchify_bn_norm");
    const size_t total = static_cast<size_t>(128) * lh * lw;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    vae_patchify_bn_norm_kernel<<<grid, 256, 0, stream>>>(x_nchw_64, bn_mean, bn_var, out_tokens, lh, lw, bn_eps);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "vae_patchify_bn_norm_kernel");
}

mx_status launch_row_softmax_f32(
    cudaStream_t stream,
    float* x,
    int32_t rows,
    int32_t cols) noexcept {
    if (rows <= 0 || cols <= 0 || !x) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.row_softmax_f32");
    row_softmax_f32_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(x, rows, cols);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "row_softmax_f32_kernel");
}

mx_status launch_im2col_nchw_strip(
    cudaStream_t stream,
    const float* x,
    float* col_out,
    int32_t c_in,
    int32_t h,
    int32_t w,
    int32_t h_start,
    int32_t strip_h,
    int32_t ksize,
    int32_t pad) noexcept {
    if (c_in <= 0 || h <= 0 || w <= 0 || strip_h <= 0 || ksize <= 0 || pad < 0 || !x || !col_out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("vae.im2col");
    const size_t total = static_cast<size_t>(c_in) * ksize * ksize * strip_h * w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    im2col_nchw_k3p1_strip_kernel<<<grid, 256, 0, stream>>>(x, col_out, c_in, h, w, h_start, strip_h, ksize, pad);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "im2col_nchw_strip_kernel");
}

mx_status launch_add_bias_nchw(
    cudaStream_t stream,
    float* y,
    const float* bias,
    int32_t c_out,
    int32_t h,
    int32_t w) noexcept {
    if (c_out <= 0 || h <= 0 || w <= 0 || !y || !bias) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.add_bias_nchw");
    const size_t total = static_cast<size_t>(c_out) * h * w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    add_bias_nchw_kernel<<<grid, 256, 0, stream>>>(y, bias, c_out, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "add_bias_nchw_kernel");
}

mx_status launch_vae_bn_unpatchify(
    cudaStream_t stream,
    const float* x,
    const float* bn_mean,
    const float* bn_var,
    float* out_nchw,
    int32_t h,
    int32_t w,
    float bn_eps,
    int32_t layout_tokens) noexcept {
    if (h <= 0 || w <= 0 || !x || !bn_mean || !bn_var || !out_nchw) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.bn_unpatchify");
    const int total = 128 * h * w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    vae_bn_unpatchify_kernel<<<grid, 256, 0, stream>>>(x, bn_mean, bn_var, out_nchw, h, w, bn_eps, layout_tokens);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "vae_bn_unpatchify_kernel");
}

mx_status launch_groupnorm_nchw(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t num_groups,
    float eps,
    int32_t apply_silu) noexcept {
    if (c <= 0 || h <= 0 || w <= 0 || num_groups < 0 || !x || !weight || !bias || !y) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (num_groups == 0) {
        nvtxRangePushA(apply_silu ? "vae.rmsnorm_silu" : "vae.rmsnorm");
        const int hw = h * w;
        rmsnorm_nchw_kernel<<<static_cast<unsigned int>(hw), 128, 0, stream>>>(
            x, weight, bias, y, c, hw, eps, apply_silu);
        cudaError_t err = cudaGetLastError();
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "rmsnorm_nchw_kernel");
    }
    if ((c % num_groups) != 0) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA(apply_silu ? "vae.groupnorm_silu" : "vae.groupnorm");
    groupnorm_nchw_kernel<<<static_cast<unsigned int>(num_groups), 256, 0, stream>>>(
        x, weight, bias, y, c, h, w, num_groups, eps, apply_silu);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "groupnorm_nchw_kernel");
}

mx_status launch_conv2d_nchw(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t c_in,
    int32_t c_out,
    int32_t h,
    int32_t w,
    int32_t ksize,
    int32_t pad) noexcept {
    if (c_in <= 0 || c_out <= 0 || h <= 0 || w <= 0 || ksize <= 0 || pad < 0 || !x || !weight || !y) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("vae.conv2d_nchw");
    const size_t total = static_cast<size_t>(c_out) * h * w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    conv2d_nchw_kernel<<<grid, 256, 0, stream>>>(x, weight, bias, y, c_in, c_out, h, w, ksize, pad);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "conv2d_nchw_kernel");
}

mx_status launch_upsample_2x_nchw(
    cudaStream_t stream,
    const float* x,
    float* y,
    int32_t c,
    int32_t h,
    int32_t w) noexcept {
    if (c <= 0 || h <= 0 || w <= 0 || !x || !y) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.upsample_2x");
    const size_t total = static_cast<size_t>(c) * (2 * h) * (2 * w);
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    upsample_nearest2x_nchw_kernel<<<grid, 256, 0, stream>>>(x, y, c, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "upsample_nearest2x_nchw_kernel");
}

mx_status launch_upsample_2x_nchw_bf16(
    cudaStream_t stream,
    const void* x,
    void* y,
    int32_t c,
    int32_t h,
    int32_t w) noexcept {
    if (c <= 0 || h <= 0 || w <= 0 || !x || !y) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.upsample_2x_bf16");
    const size_t total = static_cast<size_t>(c) * (2 * h) * (2 * w);
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    upsample_nearest2x_nchw_u16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), c, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "upsample_nearest2x_nchw_u16_kernel");
}

mx_status launch_vae_spatial_attn(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int32_t c,
    int32_t spatial_len) noexcept {
    if (c <= 0 || c > 2048 || spatial_len <= 0 || !q || !k || !v || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.spatial_attn");
    const float inv_sqrt_c = 1.0f / std::sqrt(static_cast<float>(c));
    vae_spatial_attn_kernel<<<static_cast<unsigned int>(spatial_len), 256, 0, stream>>>(
        q, k, v, out, c, spatial_len, inv_sqrt_c);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "vae_spatial_attn_kernel");
}

mx_status launch_vae_res_shortcut(
    cudaStream_t stream,
    const float* x,
    float* y,
    int32_t mode,
    int32_t c_in,
    int32_t c_out,
    int32_t h_in,
    int32_t w_in,
    int32_t factor_s,
    int32_t factor_t) noexcept {
    if ((mode != 0 && mode != 1) || c_in <= 0 || c_out <= 0 || h_in <= 0 || w_in <= 0 ||
        (factor_s != 1 && factor_s != 2) || (factor_t != 1 && factor_t != 2) || !x || !y) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    const int32_t factor = factor_t * factor_s * factor_s;
    if (mode == 0 && ((h_in % factor_s) != 0 || (w_in % factor_s) != 0 || ((c_in * factor) % c_out) != 0)) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (mode == 1 && (((c_out * factor) % c_in) != 0)) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    const int32_t h_out = (mode == 0) ? (h_in / factor_s) : (h_in * factor_s);
    const int32_t w_out = (mode == 0) ? (w_in / factor_s) : (w_in * factor_s);
    const size_t total = static_cast<size_t>(c_out) * h_out * w_out;
    nvtxRangePushA(mode == 0 ? "vae.avg_down_2d" : "vae.dup_up_2d");
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    vae_res_shortcut_kernel<<<grid, 256, 0, stream>>>(x, y, mode, c_in, c_out, h_in, w_in, factor_s, factor_t);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "vae_res_shortcut_kernel");
}

mx_status launch_nchw_to_nhwc_rgb01(
    cudaStream_t stream,
    const float* x_nchw,
    float* y_nhwc,
    int32_t h,
    int32_t w) noexcept {
    if (h <= 0 || w <= 0 || !x_nchw || !y_nhwc) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("vae.nchw_to_nhwc_rgb01");
    const size_t hw = static_cast<size_t>(h) * w;
    const dim3 grid(static_cast<unsigned int>((hw + 255) / 256));
    nchw_to_nhwc_rgb01_kernel<<<grid, 256, 0, stream>>>(x_nchw, y_nhwc, h, w);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "nchw_to_nhwc_rgb01_kernel");
}

} // namespace mx::kernels
