/*
 * L-op & L-block (M0 Spike 2) Verification Suite
 * Refs: AGENTS.md K-15, N-01, N-02, N-05, A-24, A-29, §7.2 (L-op, L-block)
 *
 * Tests every DiT block kernel against exact FP64 CPU reference, then compiles a complete
 * 15-op MOSS-Image DiT Block (model.py:93-103) into a single CUDA Graph Plan and verifies
 * cosine similarity & relative L2 error against FP64 CPU reference.
 */

#include "mxengine/mx_abi.h"
#include "mx_abi_v2_test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int fail(const char* msg, mx_status st = MX_STATUS_OK) {
    std::fprintf(stderr, "FAIL: %s (status=%d, err=%s)\n", msg, static_cast<int>(st), mx_last_error());
    return 1;
}

struct Metrics {
    double rel_l2;
    double cosine;
    double max_abs;
};

Metrics compute_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, n_got = 0.0, n_ref = 0.0, err_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i];
        const double r = ref[i];
        const double d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        err_sq += d * d;
        dot += g * r;
        n_got += g * g;
        n_ref += r * r;
    }
    const double rel_l2 = std::sqrt(err_sq / (n_ref > 0.0 ? n_ref : 1.0));
    const double cosine = dot / (std::sqrt(n_got) * std::sqrt(n_ref) + 1e-18);
    return {rel_l2, cosine, max_abs};
}

// Exact CPU FP64 reference helpers matching OpenMOSS/MOSS-Image model.py
void cpu_rmsnorm(
    const std::vector<float>& x, const std::vector<float>& w,
    const std::vector<float>* shift, const std::vector<float>* scale,
    std::vector<float>& y, int rows, int dim, double eps) {
    y.resize(static_cast<size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double v = x[static_cast<size_t>(r) * dim + c];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / dim + eps);
        for (int c = 0; c < dim; ++c) {
            double v = x[static_cast<size_t>(r) * dim + c] * inv * w[c];
            if (shift && scale) {
                v = v * (1.0 + (*scale)[c]) + (*shift)[c];
            }
            y[static_cast<size_t>(r) * dim + c] = static_cast<float>(v);
        }
    }
}

void cpu_matmul_nt(
    const std::vector<float>& a, const std::vector<float>& b_nk,
    std::vector<float>& c, int M, int N, int K) {
    c.assign(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(a[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(b_nk[static_cast<size_t>(n) * K + k]);
            }
            c[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

void cpu_situ(const std::vector<float>& ug, std::vector<float>& out, int rows, int ffn_dim) {
    out.resize(static_cast<size_t>(rows) * ffn_dim);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < ffn_dim; ++j) {
            const double h = ug[static_cast<size_t>(r) * (2 * ffn_dim) + j];
            const double g = ug[static_cast<size_t>(r) * (2 * ffn_dim) + ffn_dim + j];
            const double sig = 1.0 / (1.0 + std::exp(-g));
            const double val = (4.0 * std::tanh(g / 4.0) * sig) * (25.0 * std::tanh(h / 25.0));
            out[static_cast<size_t>(r) * ffn_dim + j] = static_cast<float>(val);
        }
    }
}

void cpu_rope(
    const std::vector<float>& x, const std::vector<float>& rope,
    std::vector<float>& out, int seq, int heads, int hdim) {
    const int half = hdim / 2;
    out.resize(x.size());
    for (int s = 0; s < seq; ++s) {
        for (int h = 0; h < heads; ++h) {
            const size_t xb = (static_cast<size_t>(s) * heads + h) * hdim;
            const size_t rb = static_cast<size_t>(s) * hdim;
            for (int d = 0; d < half; ++d) {
                const double sn = rope[rb + d];
                const double cs = rope[rb + half + d];
                const double a = x[xb + d];
                const double b = x[xb + half + d];
                out[xb + d] = static_cast<float>(a * cs - b * sn);
                out[xb + half + d] = static_cast<float>(b * cs + a * sn);
            }
        }
    }
}

void cpu_sdpa(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    std::vector<float>& out, int seq, int heads, int hdim) {
    out.assign(q.size(), 0.0f);
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(hdim));
    std::vector<double> scores(seq);
    for (int h = 0; h < heads; ++h) {
        for (int sq = 0; sq < seq; ++sq) {
            double max_s = -1e300;
            for (int sk = 0; sk < seq; ++sk) {
                double dot = 0.0;
                for (int d = 0; d < hdim; ++d) {
                    dot += static_cast<double>(q[(static_cast<size_t>(sq) * heads + h) * hdim + d]) *
                           static_cast<double>(k[(static_cast<size_t>(sk) * heads + h) * hdim + d]);
                }
                scores[sk] = dot * inv_sqrt;
                if (scores[sk] > max_s) max_s = scores[sk];
            }
            double sum_exp = 0.0;
            for (int sk = 0; sk < seq; ++sk) {
                scores[sk] = std::exp(scores[sk] - max_s);
                sum_exp += scores[sk];
            }
            for (int d = 0; d < hdim; ++d) {
                double acc = 0.0;
                for (int sk = 0; sk < seq; ++sk) {
                    acc += (scores[sk] / sum_exp) * v[(static_cast<size_t>(sk) * heads + h) * hdim + d];
                }
                out[(static_cast<size_t>(sq) * heads + h) * hdim + d] = static_cast<float>(acc);
            }
        }
    }
}

void cpu_fwht256(std::vector<float>& x) {
    const size_t groups = x.size() / 256;
    for (size_t g = 0; g < groups; ++g) {
        double buf[256];
        for (int i = 0; i < 256; ++i) buf[i] = x[g * 256 + i];
        for (int stride = 1; stride < 256; stride <<= 2) {
            for (int i = 0; i < 256; i += (stride << 2)) {
                for (int j = 0; j < stride; ++j) {
                    const double a = buf[i + j];
                    const double b = buf[i + j + stride];
                    const double c = buf[i + j + 2 * stride];
                    const double d = buf[i + j + 3 * stride];
                    const double hs = 0.5 * (a + b + c + d);
                    buf[i + j]              = hs - d;
                    buf[i + j + stride]     = hs - c;
                    buf[i + j + 2 * stride] = hs - b;
                    buf[i + j + 3 * stride] = hs - a;
                }
            }
        }
        for (int i = 0; i < 256; ++i) x[g * 256 + i] = static_cast<float>(buf[i]);
    }
}

// Build MOSS-Image 4D RoPE table matching model.py:106-134
std::vector<float> build_moss_rope(int height, int width, int text_len, int head_dim) {
    const int num_bands = head_dim / 8;
    std::vector<double> bands(num_bands);
    for (int i = 0; i < num_bands; ++i) {
        bands[i] = 1.0 / std::pow(10000.0, static_cast<double>(i) / num_bands);
    }
    const int seq = height * width + text_len;
    std::vector<float> rope(static_cast<size_t>(seq) * head_dim);
    const int half = head_dim / 2;

    for (int idx = 0; idx < seq; ++idx) {
        double coords[4];
        if (idx < height * width) {
            const int ih = idx / width;
            const int iw = idx % width;
            coords[0] = 0.0;
            coords[1] = static_cast<double>(text_len);
            coords[2] = static_cast<double>(ih) - (height - 1) * 0.5;
            coords[3] = static_cast<double>(iw) - (width - 1) * 0.5;
        } else {
            coords[0] = 0.0;
            coords[1] = static_cast<double>(idx - height * width);
            coords[2] = 0.0;
            coords[3] = 0.0;
        }
        for (int ax = 0; ax < 4; ++ax) {
            for (int b = 0; b < num_bands; ++b) {
                const double ph = coords[ax] * bands[b];
                const int col = ax * num_bands + b;
                rope[static_cast<size_t>(idx) * head_dim + col] = static_cast<float>(std::sin(ph));
                rope[static_cast<size_t>(idx) * head_dim + half + col] = static_cast<float>(std::cos(ph));
            }
        }
    }
    return rope;
}

mx_buf alloc_and_upload(mx_ctx ctx, mx_mem_pool pool, const void* src, size_t bytes) {
    mx_buf b = nullptr;
    if (mx_buf_alloc(ctx, pool, bytes, &b) != MX_STATUS_OK) return nullptr;
    if (src != nullptr && mx_buf_copy_h2d_async(ctx, b, src, bytes, 0) != MX_STATUS_OK) {
        mx_buf_free(ctx, b);
        return nullptr;
    }
    return b;
}

int test_fwht256_and_dequant(mx_ctx ctx) {
    constexpr int rows = 7;
    constexpr int cols = 512; // 2 groups of 256
    std::vector<float> h_x(rows * cols);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.037f);

    std::vector<float> ref_rot = h_x;
    cpu_fwht256(ref_rot);

    mx_buf d_x = alloc_and_upload(ctx, MX_POOL_ACTIVATION, h_x.data(), h_x.size() * sizeof(float));
    mx_buf d_rot = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, h_x.size() * sizeof(float));
    mx_buf d_inv = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, h_x.size() * sizeof(float));

    // Also test rowwise int8 dequant
    std::vector<int8_t> h_wi8(rows * cols);
    std::vector<float> h_sc(rows);
    std::vector<float> ref_dq(rows * cols);
    for (int r = 0; r < rows; ++r) {
        h_sc[r] = 0.01f * (r + 1);
        for (int c = 0; c < cols; ++c) {
            h_wi8[r * cols + c] = static_cast<int8_t>(((r * 13 + c * 7) % 251) - 125);
            ref_dq[r * cols + c] = static_cast<float>(h_wi8[r * cols + c]) * h_sc[r];
        }
    }
    mx_buf d_wi8 = alloc_and_upload(ctx, MX_POOL_WEIGHT, h_wi8.data(), h_wi8.size());
    mx_buf d_sc = alloc_and_upload(ctx, MX_POOL_WEIGHT, h_sc.data(), h_sc.size() * sizeof(float));
    mx_buf d_dq = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, ref_dq.size() * sizeof(float));

    mx_plan plan = nullptr;
    mx_status st = mx_plan_create(ctx, &plan);
    if (st != MX_STATUS_OK) return fail("fwht plan_create", st);

    mx_fwht256_desc f1{sizeof(mx_fwht256_desc), MX_ABI_VERSION, MX_DTYPE_F32, rows, cols, 0, d_x, d_rot, {}};
    mx_fwht256_desc f2{sizeof(mx_fwht256_desc), MX_ABI_VERSION, MX_DTYPE_F32, rows, cols, 0, d_rot, d_inv, {}};
    mx_dequant_i8_desc dq{sizeof(mx_dequant_i8_desc), MX_ABI_VERSION, MX_DTYPE_F32, rows, cols, 0, d_wi8, d_sc, d_dq, {}};

    if ((st = mx_plan_add_fwht256(plan, &f1)) != MX_STATUS_OK) return fail("add_fwht1", st);
    if ((st = mx_plan_add_fwht256(plan, &f2)) != MX_STATUS_OK) return fail("add_fwht2", st);
    if ((st = mx_plan_add_dequant_i8(plan, &dq)) != MX_STATUS_OK) return fail("add_dequant", st);
    if ((st = mx_plan_compile(plan, 1)) != MX_STATUS_OK) return fail("fwht compile", st);
    if ((st = mx_plan_run(plan)) != MX_STATUS_OK) return fail("fwht run", st);

    std::vector<float> got_rot(h_x.size()), got_inv(h_x.size()), got_dq(ref_dq.size());
    mx_buf_copy_d2h_async(ctx, got_rot.data(), d_rot, got_rot.size() * sizeof(float), 0);
    mx_buf_copy_d2h_async(ctx, got_inv.data(), d_inv, got_inv.size() * sizeof(float), 0);
    mx_buf_copy_d2h_async(ctx, got_dq.data(), d_dq, got_dq.size() * sizeof(float), 0);
    mx_ctx_sync(ctx);

    Metrics m_rot = compute_metrics(got_rot, ref_rot);
    Metrics m_inv = compute_metrics(got_inv, h_x);
    Metrics m_dq = compute_metrics(got_dq, ref_dq);
    std::printf("L-op FWHT256: rel_l2=%.3e, involutivity=%.3e | DequantI8: rel_l2=%.3e\n",
                m_rot.rel_l2, m_inv.rel_l2, m_dq.rel_l2);

    mx_plan_destroy(plan);
    mx_buf_free(ctx, d_dq); mx_buf_free(ctx, d_sc); mx_buf_free(ctx, d_wi8);
    mx_buf_free(ctx, d_inv); mx_buf_free(ctx, d_rot); mx_buf_free(ctx, d_x);

    if (m_rot.rel_l2 > 1e-5 || m_inv.rel_l2 > 1e-5 || m_dq.rel_l2 > 1e-5) {
        return fail("FWHT256 or DequantI8 exceeded 1e-5 tolerance");
    }
    return 0;
}

// Complete 15-op MOSS-Image DiT Block test (M0 Spike 2)
int test_dit_single_block(mx_ctx ctx) {
    // Representative non-power-of-two sequence length (4x4 image + 13 text = 29 tokens), head_dim=128
    constexpr int H = 4, W = 4, text_len = 13;
    constexpr int seq = H * W + text_len; // 29
    constexpr int heads = 4;
    constexpr int head_dim = 128;
    constexpr int dim = heads * head_dim; // 512
    constexpr int ffn_dim = 1024;
    constexpr float eps = 1e-6f;

    auto gen = [](size_t n, float freq, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i + 1) * freq) * scale;
        return v;
    };

    std::vector<float> x = gen(seq * dim, 0.013f, 0.5f);
    std::vector<float> norm1_w = gen(dim, 0.021f, 0.2f); for (auto& v : norm1_w) v += 1.0f;
    std::vector<float> norm2_w = gen(dim, 0.029f, 0.2f); for (auto& v : norm2_w) v += 1.0f;
    std::vector<float> q_norm_w = gen(head_dim, 0.031f, 0.1f); for (auto& v : q_norm_w) v += 1.0f;
    std::vector<float> k_norm_w = gen(head_dim, 0.037f, 0.1f); for (auto& v : k_norm_w) v += 1.0f;
    std::vector<float> shift_a = gen(dim, 0.011f, 0.05f);
    std::vector<float> scale_a = gen(dim, 0.017f, 0.05f);
    std::vector<float> gate_a  = gen(dim, 0.019f, 0.25f);
    std::vector<float> shift_f = gen(dim, 0.023f, 0.05f);
    std::vector<float> scale_f = gen(dim, 0.027f, 0.05f);
    std::vector<float> gate_f  = gen(dim, 0.033f, 0.25f);
    std::vector<float> w_qkv = gen(3 * dim * dim, 0.007f, 0.04f);
    std::vector<float> w_o   = gen(dim * dim, 0.009f, 0.04f);
    std::vector<float> w_ug  = gen(2 * ffn_dim * dim, 0.005f, 0.04f);
    std::vector<float> w_dn  = gen(dim * ffn_dim, 0.006f, 0.04f);
    std::vector<float> rope  = build_moss_rope(H, W, text_len, head_dim);

    // Exact FP64 CPU reference of OpenMOSS/MOSS-Image model.py:93-103
    std::vector<float> c_y1, c_qkv, c_q(seq * dim), c_k(seq * dim), c_v(seq * dim);
    cpu_rmsnorm(x, norm1_w, &shift_a, &scale_a, c_y1, seq, dim, eps);
    cpu_matmul_nt(c_y1, w_qkv, c_qkv, seq, 3 * dim, dim);
    for (int s = 0; s < seq; ++s) {
        for (int j = 0; j < dim; ++j) {
            c_q[s * dim + j] = c_qkv[s * 3 * dim + j];
            c_k[s * dim + j] = c_qkv[s * 3 * dim + dim + j];
            c_v[s * dim + j] = c_qkv[s * 3 * dim + 2 * dim + j];
        }
    }
    std::vector<float> c_qn, c_kn, c_qr, c_kr, c_attn, c_o;
    cpu_rmsnorm(c_q, q_norm_w, nullptr, nullptr, c_qn, seq * heads, head_dim, eps);
    cpu_rmsnorm(c_k, k_norm_w, nullptr, nullptr, c_kn, seq * heads, head_dim, eps);
    cpu_rope(c_qn, rope, c_qr, seq, heads, head_dim);
    cpu_rope(c_kn, rope, c_kr, seq, heads, head_dim);
    cpu_sdpa(c_qr, c_kr, c_v, c_attn, seq, heads, head_dim);
    cpu_matmul_nt(c_attn, w_o, c_o, seq, dim, dim);

    std::vector<float> c_x1(seq * dim);
    for (int s = 0; s < seq; ++s)
        for (int j = 0; j < dim; ++j)
            c_x1[s * dim + j] = static_cast<float>(static_cast<double>(x[s * dim + j]) + static_cast<double>(c_o[s * dim + j]) * gate_a[j]);

    std::vector<float> c_y2, c_ug, c_act, c_dn, c_out(seq * dim);
    cpu_rmsnorm(c_x1, norm2_w, &shift_f, &scale_f, c_y2, seq, dim, eps);
    cpu_matmul_nt(c_y2, w_ug, c_ug, seq, 2 * ffn_dim, dim);
    cpu_situ(c_ug, c_act, seq, ffn_dim);
    cpu_matmul_nt(c_act, w_dn, c_dn, seq, dim, ffn_dim);
    for (int s = 0; s < seq; ++s)
        for (int j = 0; j < dim; ++j)
            c_out[s * dim + j] = static_cast<float>(static_cast<double>(c_x1[s * dim + j]) + static_cast<double>(c_dn[s * dim + j]) * gate_f[j]);

    // Upload GPU buffers
    std::vector<mx_buf> all_bufs;
    auto mk = [&](mx_mem_pool pool, const std::vector<float>& v, bool upload = true) {
        mx_buf b = alloc_and_upload(ctx, pool, upload ? v.data() : nullptr, v.size() * sizeof(float));
        all_bufs.push_back(b);
        return b;
    };
    auto mk_sz = [&](mx_mem_pool pool, size_t elems) {
        mx_buf b = alloc_and_upload(ctx, pool, nullptr, elems * sizeof(float));
        all_bufs.push_back(b);
        return b;
    };

    mx_buf d_x = mk(MX_POOL_ACTIVATION, x);
    mx_buf d_norm1_w = mk(MX_POOL_WEIGHT, norm1_w);
    mx_buf d_norm2_w = mk(MX_POOL_WEIGHT, norm2_w);
    mx_buf d_qn_w = mk(MX_POOL_WEIGHT, q_norm_w);
    mx_buf d_kn_w = mk(MX_POOL_WEIGHT, k_norm_w);
    mx_buf d_shift_a = mk(MX_POOL_ACTIVATION, shift_a);
    mx_buf d_scale_a = mk(MX_POOL_ACTIVATION, scale_a);
    mx_buf d_gate_a  = mk(MX_POOL_ACTIVATION, gate_a);
    mx_buf d_shift_f = mk(MX_POOL_ACTIVATION, shift_f);
    mx_buf d_scale_f = mk(MX_POOL_ACTIVATION, scale_f);
    mx_buf d_gate_f  = mk(MX_POOL_ACTIVATION, gate_f);
    mx_buf d_w_qkv = mk(MX_POOL_WEIGHT, w_qkv);
    mx_buf d_w_o   = mk(MX_POOL_WEIGHT, w_o);
    mx_buf d_w_ug  = mk(MX_POOL_WEIGHT, w_ug);
    mx_buf d_w_dn  = mk(MX_POOL_WEIGHT, w_dn);
    mx_buf d_rope  = mk(MX_POOL_ACTIVATION, rope);

    mx_buf d_y1 = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_qkv = mk_sz(MX_POOL_ACTIVATION, seq * 3 * dim);
    mx_buf d_q = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_k = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_v = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_qn = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_kn = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_qr = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_kr = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_attn = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_o = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_x1 = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_y2 = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_ug = mk_sz(MX_POOL_ACTIVATION, seq * 2 * ffn_dim);
    mx_buf d_act = mk_sz(MX_POOL_ACTIVATION, seq * ffn_dim);
    mx_buf d_dn = mk_sz(MX_POOL_ACTIVATION, seq * dim);
    mx_buf d_out = mk_sz(MX_POOL_ACTIVATION, seq * dim);

    mx_plan plan = nullptr;
    mx_status st = mx_plan_create(ctx, &plan);
    if (st != MX_STATUS_OK) return fail("block plan_create", st);

    // Build all 15 ops of MOSS-Image DiT _Block into a single Plan (segment 0)
    mx_rmsnorm_desc op1{sizeof(mx_rmsnorm_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, dim, 0, eps, 0, d_x, d_norm1_w, d_shift_a, d_scale_a, d_y1, {}};
    mx_gemm_desc op2{sizeof(mx_gemm_desc), MX_ABI_VERSION, seq, 3 * dim, dim, MX_DTYPE_F32, MX_DTYPE_F32, MX_DTYPE_F32, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_y1, d_w_qkv, d_qkv, {}};
    mx_split_qkv_desc op3{sizeof(mx_split_qkv_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, dim, 0, d_qkv, d_q, d_k, d_v, {}};
    mx_rmsnorm_desc op4{sizeof(mx_rmsnorm_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq * heads, head_dim, 0, eps, 0, d_q, d_qn_w, nullptr, nullptr, d_qn, {}};
    mx_rmsnorm_desc op5{sizeof(mx_rmsnorm_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq * heads, head_dim, 0, eps, 0, d_k, d_kn_w, nullptr, nullptr, d_kn, {}};
    mx_rope_desc op6{sizeof(mx_rope_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, heads, head_dim, 0, 0, d_qn, d_rope, d_qr, {}};
    mx_rope_desc op7{sizeof(mx_rope_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, heads, head_dim, 0, 0, d_kn, d_rope, d_kr, {}};
    mx_sdpa_desc op8{sizeof(mx_sdpa_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, heads, head_dim, 0, 0, d_qr, d_kr, d_v, d_attn, {}};
    mx_gemm_desc op9{sizeof(mx_gemm_desc), MX_ABI_VERSION, seq, dim, dim, MX_DTYPE_F32, MX_DTYPE_F32, MX_DTYPE_F32, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_attn, d_w_o, d_o, {}};
    mx_residual_gate_desc op10{sizeof(mx_residual_gate_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, dim, 0, d_x, d_o, d_gate_a, d_x1, {}};
    mx_rmsnorm_desc op11{sizeof(mx_rmsnorm_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, dim, 0, eps, 0, d_x1, d_norm2_w, d_shift_f, d_scale_f, d_y2, {}};
    mx_gemm_desc op12{sizeof(mx_gemm_desc), MX_ABI_VERSION, seq, 2 * ffn_dim, dim, MX_DTYPE_F32, MX_DTYPE_F32, MX_DTYPE_F32, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_y2, d_w_ug, d_ug, {}};
    mx_situ_desc op13{sizeof(mx_situ_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, ffn_dim, 0, d_ug, d_act, {}};
    mx_gemm_desc op14{sizeof(mx_gemm_desc), MX_ABI_VERSION, seq, dim, ffn_dim, MX_DTYPE_F32, MX_DTYPE_F32, MX_DTYPE_F32, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_act, d_w_dn, d_dn, {}};
    mx_residual_gate_desc op15{sizeof(mx_residual_gate_desc), MX_ABI_VERSION, MX_DTYPE_F32, seq, dim, 0, d_x1, d_dn, d_gate_f, d_out, {}};

    if ((st = mx_plan_add_rmsnorm(plan, &op1)) != MX_STATUS_OK) return fail("op1", st);
    if ((st = mx_plan_add_gemm(plan, &op2)) != MX_STATUS_OK) return fail("op2", st);
    if ((st = mx_plan_add_split_qkv(plan, &op3)) != MX_STATUS_OK) return fail("op3", st);
    if ((st = mx_plan_add_rmsnorm(plan, &op4)) != MX_STATUS_OK) return fail("op4", st);
    if ((st = mx_plan_add_rmsnorm(plan, &op5)) != MX_STATUS_OK) return fail("op5", st);
    if ((st = mx_plan_add_rope(plan, &op6)) != MX_STATUS_OK) return fail("op6", st);
    if ((st = mx_plan_add_rope(plan, &op7)) != MX_STATUS_OK) return fail("op7", st);
    if ((st = mx_plan_add_sdpa(plan, &op8)) != MX_STATUS_OK) return fail("op8", st);
    if ((st = mx_plan_add_gemm(plan, &op9)) != MX_STATUS_OK) return fail("op9", st);
    if ((st = mx_plan_add_residual_gate(plan, &op10)) != MX_STATUS_OK) return fail("op10", st);
    if ((st = mx_plan_add_rmsnorm(plan, &op11)) != MX_STATUS_OK) return fail("op11", st);
    if ((st = mx_plan_add_gemm(plan, &op12)) != MX_STATUS_OK) return fail("op12", st);
    if ((st = mx_plan_add_situ(plan, &op13)) != MX_STATUS_OK) return fail("op13", st);
    if ((st = mx_plan_add_gemm(plan, &op14)) != MX_STATUS_OK) return fail("op14", st);
    if ((st = mx_plan_add_residual_gate(plan, &op15)) != MX_STATUS_OK) return fail("op15", st);

    if ((st = mx_plan_compile(plan, /*enable_cuda_graph=*/1)) != MX_STATUS_OK) return fail("block compile", st);

    mx_plan_info pinfo{sizeof(mx_plan_info), MX_ABI_VERSION, 0, 0, 0, 0, 0, {}};
    mx_plan_get_info(plan, &pinfo);

    if ((st = mx_plan_run(plan)) != MX_STATUS_OK) return fail("block run", st);

    std::vector<float> got_out(seq * dim);
    mx_buf_copy_d2h_async(ctx, got_out.data(), d_out, got_out.size() * sizeof(float), 0);
    mx_ctx_sync(ctx);

    Metrics m = compute_metrics(got_out, c_out);
    std::printf("L-block DiT (15 ops, cuda_graph=%u): cosine=%.8f, rel_l2=%.3e, max_abs=%.3e (threshold cos>=0.999)\n",
                pinfo.using_cuda_graph, m.cosine, m.rel_l2, m.max_abs);

    mx_plan_destroy(plan);
    for (mx_buf b : all_bufs) mx_buf_free(ctx, b);

    if (pinfo.using_cuda_graph != 1u) return fail("expected CUDA Graph capture for 15-op DiT block");
    if (m.cosine < 0.9999 || m.rel_l2 > 1e-4) return fail("DiT single-block accuracy failed");
    return 0;
}

uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

int test_convrot_int8_linear_bf16(mx_ctx ctx) {
    constexpr int M = 29;
    constexpr int K = 512; // 2 groups of 256
    constexpr int N = 256;

    std::vector<float> h_x(M * K), h_w(N * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i + 1) * 0.017f) * 0.7f;
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = std::cos(static_cast<float>(i + 1) * 0.013f) * 0.3f;

    // Ground truth Y = X @ W^T
    std::vector<float> ref_y;
    cpu_matmul_nt(h_x, h_w, ref_y, M, N, K);

    // Offline weight preparation (matching int8-convrot checkpoint creation):
    // W_rot = FWHT256(W), then symmetric per-row absmax int8 quantization
    std::vector<float> w_rot = h_w;
    cpu_fwht256(w_rot);
    std::vector<int8_t> w_i8(N * K);
    std::vector<float> w_scale(N);
    for (int n = 0; n < N; ++n) {
        float max_abs = 1e-8f;
        for (int k = 0; k < K; ++k) {
            float a = std::fabs(w_rot[n * K + k]);
            if (a > max_abs) max_abs = a;
        }
        float sc = max_abs / 127.0f;
        w_scale[n] = sc;
        for (int k = 0; k < K; ++k) {
            int q = static_cast<int>(std::lround(w_rot[n * K + k] / sc));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            w_i8[n * K + k] = static_cast<int8_t>(q);
        }
    }

    // Upload X as BF16
    std::vector<uint16_t> h_x_bf16(M * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x_bf16[i] = f32_to_bf16_rne(h_x[i]);

    mx_buf d_x = alloc_and_upload(ctx, MX_POOL_ACTIVATION, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t));
    mx_buf d_x_rot = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, h_x_bf16.size() * sizeof(uint16_t));
    mx_buf d_wi8 = alloc_and_upload(ctx, MX_POOL_WEIGHT, w_i8.data(), w_i8.size());
    mx_buf d_sc = alloc_and_upload(ctx, MX_POOL_WEIGHT, w_scale.data(), w_scale.size() * sizeof(float));
    mx_buf d_w_dq = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(N) * K * sizeof(uint16_t));
    mx_buf d_y = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(M) * N * sizeof(uint16_t));

    mx_plan plan = nullptr;
    mx_status st = mx_plan_create(ctx, &plan);
    if (st != MX_STATUS_OK) return fail("convrot plan_create", st);

    mx_fwht256_desc op_rot{sizeof(mx_fwht256_desc), MX_ABI_VERSION, MX_DTYPE_BF16, M, K, 0, d_x, d_x_rot, {}};
    mx_dequant_i8_desc op_dq{sizeof(mx_dequant_i8_desc), MX_ABI_VERSION, MX_DTYPE_BF16, N, K, 0, d_wi8, d_sc, d_w_dq, {}};
    mx_gemm_desc op_mm{sizeof(mx_gemm_desc), MX_ABI_VERSION, M, N, K, MX_DTYPE_BF16, MX_DTYPE_BF16, MX_DTYPE_BF16, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_x_rot, d_w_dq, d_y, {}};

    if ((st = mx_plan_add_fwht256(plan, &op_rot)) != MX_STATUS_OK) return fail("convrot add_fwht", st);
    if ((st = mx_plan_add_dequant_i8(plan, &op_dq)) != MX_STATUS_OK) return fail("convrot add_dq", st);
    if ((st = mx_plan_add_gemm(plan, &op_mm)) != MX_STATUS_OK) return fail("convrot add_gemm", st);
    if ((st = mx_plan_compile(plan, 1)) != MX_STATUS_OK) return fail("convrot compile", st);
    if ((st = mx_plan_run(plan)) != MX_STATUS_OK) return fail("convrot run", st);

    std::vector<uint16_t> got_bf16(M * N);
    mx_buf_copy_d2h_async(ctx, got_bf16.data(), d_y, got_bf16.size() * sizeof(uint16_t), 0);
    mx_ctx_sync(ctx);

    std::vector<float> got_f32(M * N);
    for (size_t i = 0; i < got_bf16.size(); ++i) got_f32[i] = bf16_to_f32(got_bf16[i]);

    Metrics m = compute_metrics(got_f32, ref_y);
    std::printf("L-op Int8-ConvRot BF16 Linear: cosine=%.8f, rel_l2=%.3e (threshold cos>=0.999)\n",
                m.cosine, m.rel_l2);

    mx_plan_destroy(plan);
    mx_buf_free(ctx, d_y); mx_buf_free(ctx, d_w_dq); mx_buf_free(ctx, d_sc);
    mx_buf_free(ctx, d_wi8); mx_buf_free(ctx, d_x_rot); mx_buf_free(ctx, d_x);

    if (m.cosine < 0.999) return fail("Int8-ConvRot BF16 linear cosine < 0.999");

    // Now test the fused W8A8 INT8 Tensor Core path (P-08 #1, P-06) against the exact same ref_y!
    mx_buf d_x_i8 = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(M) * K);
    mx_buf d_x_sc = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(M) * sizeof(float));
    mx_buf d_c_i32 = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(M) * N * sizeof(int32_t));
    mx_buf d_y_w8a8 = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, static_cast<size_t>(M) * N * sizeof(uint16_t));
    mx_buf d_x2 = alloc_and_upload(ctx, MX_POOL_ACTIVATION, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t));
    mx_buf d_wi8_2 = alloc_and_upload(ctx, MX_POOL_WEIGHT, w_i8.data(), w_i8.size());
    mx_buf d_sc_2 = alloc_and_upload(ctx, MX_POOL_WEIGHT, w_scale.data(), w_scale.size() * sizeof(float));

    mx_plan w8plan = nullptr;
    if ((st = mx_plan_create(ctx, &w8plan)) != MX_STATUS_OK) return fail("w8a8 plan_create", st);
    mx_fwht256_quant_i8_desc op_fq{sizeof(mx_fwht256_quant_i8_desc), MX_ABI_VERSION, MX_DTYPE_BF16, M, K, 0, d_x2, d_x_i8, d_x_sc, {}};
    mx_gemm_desc op_i8mm{sizeof(mx_gemm_desc), MX_ABI_VERSION, M, N, K, MX_DTYPE_I8, MX_DTYPE_I8, MX_DTYPE_I32, 0, 1, MX_QUANT_NONE, 0, 1.0f, 0.0f, d_x_i8, d_wi8_2, d_c_i32, {}};
    mx_dequant_i32_desc op_dq32{sizeof(mx_dequant_i32_desc), MX_ABI_VERSION, MX_DTYPE_BF16, M, N, 0, d_c_i32, d_x_sc, d_sc_2, d_y_w8a8, {}};

    if ((st = mx_plan_add_fwht256_quant_i8(w8plan, &op_fq)) != MX_STATUS_OK) return fail("w8a8 add_fq", st);
    if ((st = mx_plan_add_gemm(w8plan, &op_i8mm)) != MX_STATUS_OK) return fail("w8a8 add_i8mm", st);
    if ((st = mx_plan_add_dequant_i32(w8plan, &op_dq32)) != MX_STATUS_OK) return fail("w8a8 add_dq32", st);
    if ((st = mx_plan_compile(w8plan, 1)) != MX_STATUS_OK) return fail("w8a8 compile", st);
    if ((st = mx_plan_run(w8plan)) != MX_STATUS_OK) return fail("w8a8 run", st);

    std::vector<uint16_t> got_w8_bf16(M * N);
    mx_buf_copy_d2h_async(ctx, got_w8_bf16.data(), d_y_w8a8, got_w8_bf16.size() * sizeof(uint16_t), 0);
    mx_ctx_sync(ctx);

    std::vector<float> got_w8_f32(M * N);
    for (size_t i = 0; i < got_w8_bf16.size(); ++i) got_w8_f32[i] = bf16_to_f32(got_w8_bf16[i]);

    Metrics mw8 = compute_metrics(got_w8_f32, ref_y);
    std::printf("L-op W8A8-INT8 TensorCore ConvRot: cosine=%.8f, rel_l2=%.3e (threshold cos>=0.999)\n",
                mw8.cosine, mw8.rel_l2);

    mx_plan_destroy(w8plan);
    mx_buf_free(ctx, d_sc_2); mx_buf_free(ctx, d_wi8_2); mx_buf_free(ctx, d_x2);
    mx_buf_free(ctx, d_y_w8a8); mx_buf_free(ctx, d_c_i32); mx_buf_free(ctx, d_x_sc); mx_buf_free(ctx, d_x_i8);

    if (mw8.cosine < 0.999) return fail("W8A8-INT8 ConvRot linear cosine < 0.999");
    return 0;
}

int test_flash_sdpa_bf16(mx_ctx ctx) {
    // Non-multiple of Br=64 and Bc=32 to thoroughly exercise boundary masking!
    constexpr int seq = 77;
    constexpr int heads = 4;
    constexpr int hdim = 128;
    const size_t total = static_cast<size_t>(seq) * heads * hdim;

    std::vector<float> h_q(total), h_k(total), h_v(total);
    std::vector<uint16_t> q_bf(total), k_bf(total), v_bf(total);
    for (size_t i = 0; i < total; ++i) {
        h_q[i] = std::sin(static_cast<float>(i + 1) * 0.011f) * 0.8f;
        h_k[i] = std::cos(static_cast<float>(i + 1) * 0.017f) * 0.8f;
        h_v[i] = std::sin(static_cast<float>(i + 1) * 0.023f) * 0.6f;
        q_bf[i] = f32_to_bf16_rne(h_q[i]);
        k_bf[i] = f32_to_bf16_rne(h_k[i]);
        v_bf[i] = f32_to_bf16_rne(h_v[i]);
        // Quantize CPU reference inputs to BF16 so we measure kernel math error cleanly
        h_q[i] = bf16_to_f32(q_bf[i]);
        h_k[i] = bf16_to_f32(k_bf[i]);
        h_v[i] = bf16_to_f32(v_bf[i]);
    }

    std::vector<float> ref_out;
    cpu_sdpa(h_q, h_k, h_v, ref_out, seq, heads, hdim);

    mx_buf d_q = alloc_and_upload(ctx, MX_POOL_ACTIVATION, q_bf.data(), total * sizeof(uint16_t));
    mx_buf d_k = alloc_and_upload(ctx, MX_POOL_ACTIVATION, k_bf.data(), total * sizeof(uint16_t));
    mx_buf d_v = alloc_and_upload(ctx, MX_POOL_ACTIVATION, v_bf.data(), total * sizeof(uint16_t));
    mx_buf d_o = alloc_and_upload(ctx, MX_POOL_ACTIVATION, nullptr, total * sizeof(uint16_t));

    mx_plan plan = nullptr;
    mx_status st = mx_plan_create(ctx, &plan);
    if (st != MX_STATUS_OK) return fail("flash_sdpa plan_create", st);

    mx_sdpa_desc sd{sizeof(mx_sdpa_desc), MX_ABI_VERSION, MX_DTYPE_BF16, seq, heads, hdim, 0, 0, d_q, d_k, d_v, d_o, {}};
    if ((st = mx_plan_add_sdpa(plan, &sd)) != MX_STATUS_OK) return fail("flash_sdpa add", st);
    if ((st = mx_plan_compile(plan, 1)) != MX_STATUS_OK) return fail("flash_sdpa compile", st);
    if ((st = mx_plan_run(plan)) != MX_STATUS_OK) return fail("flash_sdpa run", st);

    std::vector<uint16_t> got_bf(total);
    mx_buf_copy_d2h_async(ctx, got_bf.data(), d_o, total * sizeof(uint16_t), 0);
    mx_ctx_sync(ctx);

    std::vector<float> got_f32(total);
    for (size_t i = 0; i < total; ++i) got_f32[i] = bf16_to_f32(got_bf[i]);

    Metrics m = compute_metrics(got_f32, ref_out);
    std::printf("L-op FlashAttention-2 MMA BF16 (seq=%d, H=%d, D=%d): cosine=%.8f, rel_l2=%.3e, max_abs=%.3e (threshold cos>=0.9999)\n",
                seq, heads, hdim, m.cosine, m.rel_l2, m.max_abs);

    mx_plan_destroy(plan);
    mx_buf_free(ctx, d_o); mx_buf_free(ctx, d_v); mx_buf_free(ctx, d_k); mx_buf_free(ctx, d_q);

    if (m.cosine < 0.9999) return fail("FlashAttention-2 BF16 cosine < 0.9999");
    return 0;
}

} // namespace

int main() {
    mx_ctx_options opts{};
    opts.struct_size = sizeof(mx_ctx_options);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;
    opts.vram_budget_bytes = 512ULL * 1024ULL * 1024ULL;

    mx_ctx ctx = nullptr;
    mx_status st = mx_ctx_create(&opts, &ctx);
    if (st != MX_STATUS_OK || ctx == nullptr) return fail("mx_ctx_create", st);

    int rc = test_fwht256_and_dequant(ctx);
    if (rc == 0) rc = test_dit_single_block(ctx);
    if (rc == 0) rc = test_convrot_int8_linear_bf16(ctx);
    if (rc == 0) rc = test_flash_sdpa_bf16(ctx);

    mx_ctx_destroy(ctx);
    return rc;
}
