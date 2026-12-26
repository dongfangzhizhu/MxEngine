#include "mxengine/mx_abi.h"
#include "mx_abi_v2_test_helpers.hpp"
// P0-3 residual: native regression test reads ctx buffer pointers/storage to drive auxiliary CUDA streams.
#include "core/mx_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int fail(const char* msg, mx_status st) {
    std::fprintf(stderr, "FAIL: %s (status=%d, err=%s)\n", msg, static_cast<int>(st), mx_last_error());
    return 1;
}

// Blocks an auxiliary CUDA stream long enough that the work queued behind it is still pending
// when the owning buffers are freed on the compute stream (deterministic cross-stream race window).
// Portable busy-wait (no <thread>/pthread linkage required); the callback runs on a CUDA driver thread.
static void aux_stream_stall_callback(void*) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (std::chrono::steady_clock::now() < deadline) {
    }
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static int g_custom_op_calls = 0;
static mx_status test_custom_op_callback(void* /*cuda_stream*/, const void* user_data, uint32_t num_buffers, void* const* device_ptrs) {
    if (user_data == nullptr || num_buffers != 1 || device_ptrs[0] == nullptr) return MX_ERR_INVALID_ARGUMENT;
    int32_t tag = 0;
    std::memcpy(&tag, user_data, sizeof(tag));
    if (tag != 0x5A5A1234) return MX_ERR_INVALID_ARGUMENT;
    ++g_custom_op_calls;
    return MX_STATUS_OK;
}

int main() {
    if (mx_abi_version() != MX_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch: got %u expected %u\n", mx_abi_version(), MX_ABI_VERSION);
        return 1;
    }

    mx_device_info info{};
    info.struct_size = sizeof(mx_device_info);
    info.abi_version = MX_ABI_VERSION;
    mx_status st = mx_device_query(0, &info);
    if (st != MX_STATUS_OK) return fail("mx_device_query", st);

    std::printf("Device 0: %s (sm_%d%d), VRAM=%llu MiB, CUDA runtime=%d, cuBLASLt=%d\n",
                info.device_name,
                info.compute_major,
                info.compute_minor,
                static_cast<unsigned long long>(info.total_vram_bytes / (1024ULL * 1024ULL)),
                info.cuda_runtime_version,
                info.cublas_version);

    mx_ctx_options opts{};
    opts.struct_size = sizeof(mx_ctx_options);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;
    opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB explicit budget for test

    mx_ctx ctx = nullptr;
    st = mx_ctx_create(&opts, &ctx);
    if (st != MX_STATUS_OK || ctx == nullptr) return fail("mx_ctx_create", st);

    // 1. Verify WDDM-safe budget guard (A-23)
    mx_buf oom_buf = nullptr;
    st = mx_buf_alloc(ctx, MX_POOL_WEIGHT, 512ULL * 1024ULL * 1024ULL, &oom_buf);
    if (st != MX_ERR_RESOURCE_EXHAUSTED || oom_buf != nullptr) {
        std::fprintf(stderr, "FAIL: expected MX_ERR_RESOURCE_EXHAUSTED for over-budget alloc\n");
        mx_ctx_destroy(ctx);
        return 1;
    }

    // 2. Spike 1: Row-major FP32 GEMM via Plan + CUDA Graph + CPU reference verification (N-01, A-24, A-29)
    constexpr int M = 64;
    constexpr int K = 128;
    constexpr int N = 48;
    std::vector<float> h_a(M * K);
    std::vector<float> h_b(K * N);
    std::vector<float> h_c(M * N, 0.0f);
    std::vector<float> ref_c(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) h_a[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (int i = 0; i < K * N; ++i) h_b[i] = std::cos(static_cast<float>(i) * 0.017f);

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(h_a[m * K + k]) * static_cast<double>(h_b[k * N + n]);
            }
            ref_c[m * N + n] = static_cast<float>(acc);
        }
    }

    mx_buf d_a = nullptr, d_b = nullptr, d_c = nullptr;
    st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * K * sizeof(float), &d_a);
    if (st != MX_STATUS_OK) return fail("alloc d_a", st);
    st = mx_buf_alloc(ctx, MX_POOL_WEIGHT, K * N * sizeof(float), &d_b);
    if (st != MX_STATUS_OK) return fail("alloc d_b", st);
    st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * N * sizeof(float), &d_c);
    if (st != MX_STATUS_OK) return fail("alloc d_c", st);

    st = mx_buf_copy_h2d_async(ctx, d_a, h_a.data(), M * K * sizeof(float), 0);
    if (st != MX_STATUS_OK) return fail("h2d A", st);
    st = mx_buf_copy_h2d_async(ctx, d_b, h_b.data(), K * N * sizeof(float), 0);
    if (st != MX_STATUS_OK) return fail("h2d B", st);

    mx_plan plan = nullptr;
    st = mx_plan_create(ctx, &plan);
    if (st != MX_STATUS_OK) return fail("mx_plan_create", st);

    mx_gemm_desc gd{};
    gd.struct_size = sizeof(mx_gemm_desc);
    gd.abi_version = MX_ABI_VERSION;
    gd.m = M;
    gd.n = N;
    gd.k = K;
    gd.dtype_a = MX_DTYPE_F32;
    gd.dtype_b = MX_DTYPE_F32;
    gd.dtype_c = MX_DTYPE_F32;
    gd.trans_a = 0;
    gd.trans_b = 0;
    gd.quant_scheme = MX_QUANT_NONE;
    gd.segment_id = 0;
    gd.alpha = 1.0f;
    gd.beta = 0.0f;
    gd.a = d_a;
    gd.b = d_b;
    gd.c = d_c;

    st = mx_plan_add_gemm(plan, &gd);
    if (st != MX_STATUS_OK) return fail("mx_plan_add_gemm", st);

    st = mx_plan_compile(plan, /*enable_cuda_graph=*/1);
    if (st != MX_STATUS_OK) return fail("mx_plan_compile", st);

    mx_plan_info pinfo{};
    pinfo.struct_size = sizeof(mx_plan_info);
    pinfo.abi_version = MX_ABI_VERSION;
    st = mx_plan_get_info(plan, &pinfo);
    if (st != MX_STATUS_OK) return fail("mx_plan_get_info", st);

    // Check hot-path zero-allocation (A-22, C-09)
    mx_mem_stats stats_before{};
    stats_before.struct_size = sizeof(mx_mem_stats);
    stats_before.abi_version = MX_ABI_VERSION;
    st = mx_ctx_mem_stats(ctx, &stats_before);
    if (st != MX_STATUS_OK) return fail("mem_stats before", st);

    for (int iter = 0; iter < 5; ++iter) {
        st = mx_plan_run(plan);
        if (st != MX_STATUS_OK) return fail("mx_plan_run", st);
    }

    mx_mem_stats stats_after{};
    stats_after.struct_size = sizeof(mx_mem_stats);
    stats_after.abi_version = MX_ABI_VERSION;
    st = mx_ctx_mem_stats(ctx, &stats_after);
    if (st != MX_STATUS_OK) return fail("mem_stats after", st);

    if (stats_after.total_alloc_calls != stats_before.total_alloc_calls) {
        std::fprintf(stderr, "FAIL: hot-path allocation detected during mx_plan_run!\n");
        return 1;
    }

    st = mx_buf_copy_d2h_async(ctx, h_c.data(), d_c, M * N * sizeof(float), 0);
    if (st != MX_STATUS_OK) return fail("d2h C", st);
    st = mx_ctx_sync(ctx);
    if (st != MX_STATUS_OK) return fail("mx_ctx_sync", st);

    float max_abs_err = 0.0f;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (int i = 0; i < M * N; ++i) {
        const float diff = std::fabs(h_c[i] - ref_c[i]);
        if (diff > max_abs_err) max_abs_err = diff;
        err_sq += static_cast<double>(diff) * static_cast<double>(diff);
        ref_sq += static_cast<double>(ref_c[i]) * static_cast<double>(ref_c[i]);
    }
    const float rel_l2_err = static_cast<float>(std::sqrt(err_sq / (ref_sq > 0.0 ? ref_sq : 1.0)));

    std::printf("Spike 1 GEMM: cuda_graph=%u, ops=%u, rel_l2_err=%.3e, max_abs_err=%.3e (threshold <= 1e-5)\n",
                pinfo.using_cuda_graph, pinfo.op_count, rel_l2_err, max_abs_err);
    if (rel_l2_err > 1e-5f) {
        std::fprintf(stderr, "FAIL: GEMM accuracy exceeded tolerance (%.3e > 1e-5)\n", rel_l2_err);
        return 1;
    }

    mx_plan_destroy(plan);
    mx_buf_free(ctx, d_c);
    mx_buf_free(ctx, d_b);
    mx_buf_free(ctx, d_a);

    // 3. Audit P1-04: Tiled Cross-Attention BF16 vs FP32 CPU reference
    {
        constexpr int seq_q = 7, seq_kv = 21, heads = 2, hd = 64;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<uint16_t> h_q(seq_q * heads * hd), h_k(seq_kv * heads * hd), h_v(seq_kv * heads * hd), h_out(seq_q * heads * hd);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.07f) * 0.5f);
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.05f) * 0.5f);
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.11f) * 0.5f);

        mx_buf dq = nullptr, dk = nullptr, dv = nullptr, dout = nullptr;
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_q.size() * 2, &dq)) != MX_STATUS_OK) return fail("alloc dq", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_k.size() * 2, &dk)) != MX_STATUS_OK) return fail("alloc dk", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_v.size() * 2, &dv)) != MX_STATUS_OK) return fail("alloc dv", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_out.size() * 2, &dout)) != MX_STATUS_OK) return fail("alloc dout", st);
        mx_buf_copy_h2d_async(ctx, dq, h_q.data(), h_q.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dk, h_k.data(), h_k.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dv, h_v.data(), h_v.size() * 2, 0);

        mx_plan ca_plan = nullptr;
        if ((st = mx_plan_create(ctx, &ca_plan)) != MX_STATUS_OK) return fail("ca_plan_create", st);
        mx_cross_attn_desc ca{};
        ca.struct_size = sizeof(ca);
        ca.abi_version = MX_ABI_VERSION;
        ca.dtype = MX_DTYPE_BF16;
        ca.seq_q = seq_q;
        ca.seq_kv = seq_kv;
        ca.num_heads = heads;
        ca.head_dim = hd;
        ca.scale = scale;
        ca.q = dq; ca.k = dk; ca.v = dv; ca.out = dout;
        if ((st = mx_plan_add_cross_attn(ca_plan, &ca)) != MX_STATUS_OK) return fail("add_cross_attn", st);
        if ((st = mx_plan_compile(ca_plan, 1)) != MX_STATUS_OK) return fail("compile_cross_attn", st);
        if ((st = mx_plan_run(ca_plan)) != MX_STATUS_OK) return fail("run_cross_attn", st);
        mx_buf_copy_d2h_async(ctx, h_out.data(), dout, h_out.size() * 2, 0);
        mx_ctx_sync(ctx);

        float max_err = 0.0f;
        for (int qi = 0; qi < seq_q; ++qi) {
            for (int h = 0; h < heads; ++h) {
                std::vector<float> scores(seq_kv, 0.0f);
                float mx_s = -1e30f;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        dot += bf16_to_f32(h_q[(qi * heads + h) * hd + d]) * bf16_to_f32(h_k[(ki * heads + h) * hd + d]);
                    }
                    scores[ki] = dot * scale;
                    if (scores[ki] > mx_s) mx_s = scores[ki];
                }
                float sum_e = 0.0f;
                for (int ki = 0; ki < seq_kv; ++ki) { scores[ki] = std::exp(scores[ki] - mx_s); sum_e += scores[ki]; }
                for (int d = 0; d < hd; ++d) {
                    float ref = 0.0f;
                    for (int ki = 0; ki < seq_kv; ++ki) {
                        ref += (scores[ki] / sum_e) * bf16_to_f32(h_v[(ki * heads + h) * hd + d]);
                    }
                    float got = bf16_to_f32(h_out[(qi * heads + h) * hd + d]);
                    float err = std::fabs(got - ref);
                    if (err > max_err) max_err = err;
                }
            }
        }
        std::printf("Tiled CrossAttn BF16: max_abs_err=%.3e (threshold <= 2e-2)\n", max_err);
        mx_plan_destroy(ca_plan);
        mx_buf_free(ctx, dout); mx_buf_free(ctx, dv); mx_buf_free(ctx, dk); mx_buf_free(ctx, dq);
        if (max_err > 2e-2f) return fail("tiled cross_attn accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 3b. GQA Cross-Attention BF16 (num_kv_heads < num_heads) + additive F32 attn_bias vs FP32 CPU reference
    {
        constexpr int seq_q = 5, seq_kv = 9, heads = 4, kv_heads = 2, hd = 32;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<uint16_t> h_q(seq_q * heads * hd), h_k(seq_kv * kv_heads * hd), h_v(seq_kv * kv_heads * hd), h_out(seq_q * heads * hd);
        std::vector<float> h_bias(heads * seq_q * seq_kv);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.07f) * 0.5f);
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.05f) * 0.5f);
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.11f) * 0.5f);
        for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = (i % 3 == 0) ? -1.5f : 0.25f * static_cast<float>(i % 5);

        mx_buf dq = nullptr, dk = nullptr, dv = nullptr, dbias = nullptr, dout = nullptr;
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_q.size() * 2, &dq)) != MX_STATUS_OK) return fail("alloc gqa dq", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_k.size() * 2, &dk)) != MX_STATUS_OK) return fail("alloc gqa dk", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_v.size() * 2, &dv)) != MX_STATUS_OK) return fail("alloc gqa dv", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_bias.size() * sizeof(float), &dbias)) != MX_STATUS_OK) return fail("alloc gqa dbias", st);
        if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, h_out.size() * 2, &dout)) != MX_STATUS_OK) return fail("alloc gqa dout", st);
        mx_buf_copy_h2d_async(ctx, dq, h_q.data(), h_q.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dk, h_k.data(), h_k.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dv, h_v.data(), h_v.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dbias, h_bias.data(), h_bias.size() * sizeof(float), 0);

        mx_plan gqa_plan = nullptr;
        if ((st = mx_plan_create(ctx, &gqa_plan)) != MX_STATUS_OK) return fail("gqa_plan_create", st);
        mx_cross_attn_desc ca{};
        ca.struct_size = sizeof(ca);
        ca.abi_version = MX_ABI_VERSION;
        ca.dtype = MX_DTYPE_BF16;
        ca.seq_q = seq_q;
        ca.seq_kv = seq_kv;
        ca.num_heads = heads;
        ca.num_kv_heads = kv_heads;
        ca.head_dim = hd;
        ca.scale = scale;
        ca.attn_bias = dbias;
        ca.q = dq; ca.k = dk; ca.v = dv; ca.out = dout;
        if ((st = mx_plan_add_cross_attn(gqa_plan, &ca)) != MX_STATUS_OK) return fail("add_gqa_cross_attn", st);
        if ((st = mx_plan_compile(gqa_plan, 1)) != MX_STATUS_OK) return fail("compile_gqa_cross_attn", st);
        if ((st = mx_plan_run(gqa_plan)) != MX_STATUS_OK) return fail("run_gqa_cross_attn", st);
        mx_buf_copy_d2h_async(ctx, h_out.data(), dout, h_out.size() * 2, 0);
        mx_ctx_sync(ctx);

        const int group = heads / kv_heads;
        float max_err = 0.0f;
        for (int qi = 0; qi < seq_q; ++qi) {
            for (int h = 0; h < heads; ++h) {
                const int kh = h / group;
                std::vector<float> scores(seq_kv, 0.0f);
                float mx_s = -1e30f;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        dot += bf16_to_f32(h_q[(qi * heads + h) * hd + d]) * bf16_to_f32(h_k[(ki * kv_heads + kh) * hd + d]);
                    }
                    scores[ki] = dot * scale + h_bias[(h * seq_q + qi) * seq_kv + ki];
                    if (scores[ki] > mx_s) mx_s = scores[ki];
                }
                float sum_e = 0.0f;
                for (int ki = 0; ki < seq_kv; ++ki) { scores[ki] = std::exp(scores[ki] - mx_s); sum_e += scores[ki]; }
                for (int d = 0; d < hd; ++d) {
                    float ref = 0.0f;
                    for (int ki = 0; ki < seq_kv; ++ki) {
                        ref += (scores[ki] / sum_e) * bf16_to_f32(h_v[(ki * kv_heads + kh) * hd + d]);
                    }
                    float got = bf16_to_f32(h_out[(qi * heads + h) * hd + d]);
                    float err = std::fabs(got - ref);
                    if (err > max_err) max_err = err;
                }
            }
        }
        std::printf("Tiled GQA CrossAttn BF16 + attn_bias: max_abs_err=%.3e (threshold <= 2e-2)\n", max_err);
        mx_plan_destroy(gqa_plan);
        mx_buf_free(ctx, dout); mx_buf_free(ctx, dbias); mx_buf_free(ctx, dv); mx_buf_free(ctx, dk); mx_buf_free(ctx, dq);
        if (max_err > 2e-2f) return fail("tiled GQA cross_attn accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 3c. GQA geometry validation: num_kv_heads must divide num_heads
    {
        mx_plan bad_plan = nullptr;
        if ((st = mx_plan_create(ctx, &bad_plan)) != MX_STATUS_OK) return fail("bad_plan_create", st);
        mx_cross_attn_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.abi_version = MX_ABI_VERSION;
        bad.dtype = MX_DTYPE_BF16;
        bad.seq_q = 2; bad.seq_kv = 2; bad.num_heads = 4; bad.num_kv_heads = 3; bad.head_dim = 8;
        bad.scale = 0.5f;
        st = mx_plan_add_cross_attn(bad_plan, &bad);
        mx_plan_destroy(bad_plan);
        if (st == MX_STATUS_OK) return fail("gqa geometry validation expected rejection", MX_ERR_INTERNAL_BUG);
        std::printf("GQA CrossAttn invalid num_kv_heads rejected: status=%d\n", static_cast<int>(st));
    }

    // 4. Audit P1-04: Spatial-Tiled Causal Conv3d BF16 vs FP32 CPU reference
    {
        constexpr int ci = 3, co = 4, T = 3, H = 19, W = 18, kt = 2, kh = 3, kw = 3, ph = 1, pw = 1;
        std::vector<uint16_t> hx(ci * T * H * W), hw(co * ci * kt * kh * kw), hb(co), hy(co * T * H * W);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.03f) * 0.3f);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.09f) * 0.2f);
        for (int i = 0; i < co; ++i) hb[i] = f32_to_bf16(0.05f * static_cast<float>(i));

        mx_buf dx = nullptr, dw = nullptr, db = nullptr, dy = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hx.size() * 2, &dx);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hw.size() * 2, &dw);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hb.size() * 2, &db);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hy.size() * 2, &dy);
        mx_buf_copy_h2d_async(ctx, dx, hx.data(), hx.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dw, hw.data(), hw.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, db, hb.data(), hb.size() * 2, 0);

        mx_plan c3_plan = nullptr;
        mx_plan_create(ctx, &c3_plan);
        mx_conv3d_causal_desc c3{};
        c3.struct_size = sizeof(c3);
        c3.abi_version = MX_ABI_VERSION;
        c3.c_in = ci; c3.c_out = co; c3.t_len = T; c3.h = H; c3.w = W;
        c3.kt = kt; c3.kh = kh; c3.kw = kw; c3.pad_h = ph; c3.pad_w = pw;
        c3.x = dx; c3.weight = dw; c3.bias = db; c3.y = dy;
        if ((st = mx_plan_add_conv3d_causal(c3_plan, &c3)) != MX_STATUS_OK) return fail("add_conv3d", st);
        if ((st = mx_plan_compile(c3_plan, 1)) != MX_STATUS_OK) return fail("compile_conv3d", st);
        if ((st = mx_plan_run(c3_plan)) != MX_STATUS_OK) return fail("run_conv3d", st);
        mx_buf_copy_d2h_async(ctx, hy.data(), dy, hy.size() * 2, 0);
        mx_ctx_sync(ctx);

        float max_err = 0.0f;
        for (int oc = 0; oc < co; ++oc) {
            for (int t = 0; t < T; ++t) {
                for (int oy = 0; oy < H; ++oy) {
                    for (int ox = 0; ox < W; ++ox) {
                        float acc = bf16_to_f32(hb[oc]);
                        for (int ic = 0; ic < ci; ++ic) {
                            for (int dt = 0; dt < kt; ++dt) {
                                int it = t - (kt - 1) + dt;
                                if (it < 0) continue;
                                for (int dyi = 0; dyi < kh; ++dyi) {
                                    int iy = oy - ph + dyi;
                                    if (iy < 0 || iy >= H) continue;
                                    for (int dxi = 0; dxi < kw; ++dxi) {
                                        int ix = ox - pw + dxi;
                                        if (ix < 0 || ix >= W) continue;
                                        float xv = bf16_to_f32(hx[((ic * T + it) * H + iy) * W + ix]);
                                        float wv = bf16_to_f32(hw[((((oc * ci + ic) * kt + dt) * kh + dyi) * kw) + dxi]);
                                        acc += xv * wv;
                                    }
                                }
                            }
                        }
                        float got = bf16_to_f32(hy[((oc * T + t) * H + oy) * W + ox]);
                        float err = std::fabs(got - acc);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }
        std::printf("Spatial-Tiled Causal Conv3d BF16: max_abs_err=%.3e (threshold <= 2e-2)\n", max_err);
        mx_plan_destroy(c3_plan);
        mx_buf_free(ctx, dy); mx_buf_free(ctx, db); mx_buf_free(ctx, dw); mx_buf_free(ctx, dx);
        if (max_err > 2e-2f) return fail("tiled conv3d_causal accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 5. Audit P2-02: Custom Op Registry registration + compiled Plan invocation
    {
        if ((st = mx_register_custom_op("smoke.test_tag_op", test_custom_op_callback)) != MX_STATUS_OK) {
            return fail("mx_register_custom_op", st);
        }
        mx_buf d_dummy = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 256, &d_dummy);
        mx_plan cop_plan = nullptr;
        mx_plan_create(ctx, &cop_plan);
        int32_t tag = 0x5A5A1234;
        mx_custom_op_desc cdesc{};
        cdesc.struct_size = sizeof(cdesc);
        cdesc.abi_version = MX_ABI_VERSION;
        cdesc.op_name = "smoke.test_tag_op";
        cdesc.segment_id = 0;
        cdesc.num_buffers = 1;
        cdesc.buffers[0] = d_dummy;
        cdesc.user_data = &tag;
        cdesc.user_data_size = sizeof(tag);
        if ((st = mx_plan_add_custom_op(cop_plan, &cdesc)) != MX_STATUS_OK) return fail("mx_plan_add_custom_op", st);
        if ((st = mx_plan_compile(cop_plan, 0)) != MX_STATUS_OK) return fail("compile custom_op plan", st);
        g_custom_op_calls = 0;
        if ((st = mx_plan_run(cop_plan)) != MX_STATUS_OK) return fail("run custom_op plan", st);
        mx_plan_destroy(cop_plan);
        mx_buf_free(ctx, d_dummy);
        if (g_custom_op_calls != 1) {
            std::fprintf(stderr, "FAIL: expected custom_op callback to run once, ran %d times\n", g_custom_op_calls);
            return 1;
        }
        std::printf("Custom Op Registry (P2-02): PASSED (callback invoked=%d)\n", g_custom_op_calls);
    }

    // 6. Audit D04: Real PTX module loading + CUDA Graph execution via cuLaunchKernel
    {
        static const char kScaleAddPtx[] =
            ".version 7.0\n"
            ".target sm_80\n"
            ".address_size 64\n"
            ".visible .entry scale_add_f32(\n"
            "    .param .u64 p_in,\n"
            "    .param .u64 p_out,\n"
            "    .param .f32 p_scale,\n"
            "    .param .u32 p_n\n"
            ")\n"
            "{\n"
            "    .reg .pred %p<2>;\n"
            "    .reg .b32 %r<5>;\n"
            "    .reg .f32 %f<4>;\n"
            "    .reg .b64 %rd<7>;\n"
            "    ld.param.u64 %rd1, [p_in];\n"
            "    ld.param.u64 %rd2, [p_out];\n"
            "    ld.param.f32 %f1, [p_scale];\n"
            "    ld.param.u32 %r1, [p_n];\n"
            "    mov.u32 %r2, %ctaid.x;\n"
            "    mov.u32 %r3, %ntid.x;\n"
            "    mov.u32 %r4, %tid.x;\n"
            "    mad.lo.u32 %r2, %r2, %r3, %r4;\n"
            "    setp.ge.u32 %p1, %r2, %r1;\n"
            "    @%p1 bra DONE;\n"
            "    mul.wide.u32 %rd3, %r2, 4;\n"
            "    add.s64 %rd4, %rd1, %rd3;\n"
            "    add.s64 %rd5, %rd2, %rd3;\n"
            "    ld.global.f32 %f2, [%rd4];\n"
            "    fma.rn.f32 %f3, %f2, %f1, 1.5;\n"
            "    st.global.f32 [%rd5], %f3;\n"
            "DONE:\n"
            "    ret;\n"
            "}\n";

        if ((st = mx_ptx_module_load(ctx, "smoke_ptx", kScaleAddPtx, std::strlen(kScaleAddPtx))) != MX_STATUS_OK) {
            return fail("mx_ptx_module_load", st);
        }
        constexpr uint32_t N = 64;
        std::vector<float> hin(N), hout(N, 0.0f);
        for (uint32_t i = 0; i < N; ++i) hin[i] = static_cast<float>(i) * 0.25f;
        mx_buf din = nullptr, dout = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, N * sizeof(float), &din);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, N * sizeof(float), &dout);
        mx_buf_copy_h2d_async(ctx, din, hin.data(), N * sizeof(float), 0);

        struct ScalarPack { float scale; uint32_t n; } pack{ 2.5f, N };
        mx_plan ptx_plan = nullptr;
        mx_plan_create(ctx, &ptx_plan);
        mx_ptx_kernel_desc pdesc{};
        pdesc.struct_size = sizeof(pdesc);
        pdesc.abi_version = MX_ABI_VERSION;
        pdesc.module_id = "smoke_ptx";
        pdesc.kernel_name = "scale_add_f32";
        pdesc.grid_x = 1; pdesc.grid_y = 1; pdesc.grid_z = 1;
        pdesc.block_x = 64; pdesc.block_y = 1; pdesc.block_z = 1;
        pdesc.num_buffers = 2;
        pdesc.buffers[0] = din;
        pdesc.buffers[1] = dout;
        pdesc.scalar_args = &pack;
        pdesc.scalar_arg_count = 2;
        pdesc.scalar_arg_sizes[0] = sizeof(float);
        pdesc.scalar_arg_sizes[1] = sizeof(uint32_t);

        if ((st = mx_plan_add_ptx_kernel(ptx_plan, &pdesc)) != MX_STATUS_OK) return fail("mx_plan_add_ptx_kernel", st);
        if ((st = mx_plan_compile(ptx_plan, 1)) != MX_STATUS_OK) return fail("compile ptx plan", st);
        if ((st = mx_plan_run(ptx_plan)) != MX_STATUS_OK) return fail("run ptx plan", st);
        mx_buf_copy_d2h_async(ctx, hout.data(), dout, N * sizeof(float), 0);
        mx_ctx_sync(ctx);

        float max_err = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            float ref = hin[i] * 2.5f + 1.5f;
            float err = std::fabs(hout[i] - ref);
            if (err > max_err) max_err = err;
        }
        mx_plan_destroy(ptx_plan);
        mx_buf_free(ctx, dout);
        mx_buf_free(ctx, din);
        std::printf("PTX Module Kernel Launch in CUDA Graph (D04): max_abs_err=%.3e\n", max_err);
        if (max_err > 1e-5f) return fail("ptx kernel accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 7. Audit D13: Dynamic Key-Padding-Masked FlashAttention-2 BF16 exact equivalence vs unpadded seq
    {
        constexpr int valid_seq = 19, padded_seq = 64, heads = 2, hd = 128;
        std::vector<uint16_t> hq(padded_seq * heads * hd, 0), hk(padded_seq * heads * hd, 0), hv(padded_seq * heads * hd, 0);
        for (int i = 0; i < valid_seq * heads * hd; ++i) {
            hq[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.03f) * 0.4f);
            hk[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.05f) * 0.4f);
            hv[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.07f) * 0.4f);
        }
        // Fill garbage in padded tail (19..63) to prove masking ignores it 100%!
        for (int i = valid_seq * heads * hd; i < padded_seq * heads * hd; ++i) {
            hk[i] = f32_to_bf16(5.0f);
            hv[i] = f32_to_bf16(-5.0f);
        }

        mx_buf dq = nullptr, dk = nullptr, dv = nullptr, dout_m = nullptr, dvalid = nullptr;
        mx_buf dq_u = nullptr, dk_u = nullptr, dv_u = nullptr, dout_u = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hq.size() * 2, &dq);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hk.size() * 2, &dk);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hv.size() * 2, &dv);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, hq.size() * 2, &dout_m);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(int32_t), &dvalid);

        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, valid_seq * heads * hd * 2, &dq_u);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, valid_seq * heads * hd * 2, &dk_u);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, valid_seq * heads * hd * 2, &dv_u);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, valid_seq * heads * hd * 2, &dout_u);

        int32_t vlen = valid_seq;
        mx_buf_copy_h2d_async(ctx, dq, hq.data(), hq.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dk, hk.data(), hk.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dv, hv.data(), hv.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dvalid, &vlen, sizeof(int32_t), 0);

        mx_buf_copy_h2d_async(ctx, dq_u, hq.data(), valid_seq * heads * hd * 2, 0);
        mx_buf_copy_h2d_async(ctx, dk_u, hk.data(), valid_seq * heads * hd * 2, 0);
        mx_buf_copy_h2d_async(ctx, dv_u, hv.data(), valid_seq * heads * hd * 2, 0);

        mx_plan pm = nullptr, pu = nullptr;
        mx_plan_create(ctx, &pm);
        mx_sdpa_masked_desc md{};
        md.struct_size = sizeof(md); md.abi_version = MX_ABI_VERSION;
        md.dtype = MX_DTYPE_BF16; md.seq_len = padded_seq; md.num_heads = heads; md.head_dim = hd;
        md.q = dq; md.k = dk; md.v = dv; md.valid_seq_len_i32 = dvalid; md.out = dout_m;
        if ((st = mx_plan_add_sdpa_masked(pm, &md)) != MX_STATUS_OK) return fail("add_sdpa_masked", st);
        if ((st = mx_plan_compile(pm, 1)) != MX_STATUS_OK) return fail("compile sdpa_masked", st);
        if ((st = mx_plan_run(pm)) != MX_STATUS_OK) return fail("run sdpa_masked", st);

        mx_plan_create(ctx, &pu);
        mx_sdpa_desc ud{};
        ud.struct_size = sizeof(ud); ud.abi_version = MX_ABI_VERSION;
        ud.dtype = MX_DTYPE_BF16; ud.seq_len = valid_seq; ud.num_heads = heads; ud.head_dim = hd;
        ud.q = dq_u; ud.k = dk_u; ud.v = dv_u; ud.out = dout_u;
        mx_plan_add_sdpa(pu, &ud);
        mx_plan_compile(pu, 1);
        mx_plan_run(pu);

        std::vector<uint16_t> out_m(valid_seq * heads * hd), out_u(valid_seq * heads * hd);
        mx_buf_copy_d2h_async(ctx, out_m.data(), dout_m, out_m.size() * 2, 0);
        mx_buf_copy_d2h_async(ctx, out_u.data(), dout_u, out_u.size() * 2, 0);
        mx_ctx_sync(ctx);

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_m.size(); ++i) {
            float d = std::fabs(bf16_to_f32(out_m[i]) - bf16_to_f32(out_u[i]));
            if (d > max_diff) max_diff = d;
        }
        mx_plan_destroy(pm); mx_plan_destroy(pu);
        mx_buf_free(ctx, dout_u); mx_buf_free(ctx, dv_u); mx_buf_free(ctx, dk_u); mx_buf_free(ctx, dq_u);
        mx_buf_free(ctx, dvalid); mx_buf_free(ctx, dout_m); mx_buf_free(ctx, dv); mx_buf_free(ctx, dk); mx_buf_free(ctx, dq);
        std::printf("Masked FlashAttention-2 BF16 (valid=19 in bucket=64 vs unpadded=19, D13): max_diff=%.3e\n", max_diff);
        if (max_diff > 1e-3f) return fail("masked sdpa equivalence", MX_ERR_INTERNAL_BUG);
    }

    // 8. Audit F02: Native FP8 E4M3 & E5M2 dequant + FP8-weight BF16-activation GEMM inside CUDA Graph
    {
        // E4M3FN encoding: 0x38 = 1.0, 0x40 = 2.0, 0xBC = -1.5; E5M2 encoding: 0x3C = 1.0, 0x40 = 2.0, 0xBE = -1.5
        constexpr int M = 2, N = 4, K = 4;
        std::vector<uint8_t> b_e4m3(N * K, 0x00);
        for (int i = 0; i < N; ++i) b_e4m3[i * K + i] = 0x40; // 2.0 * I
        std::vector<uint16_t> a_bf16(M * K);
        for (int i = 0; i < M * K; ++i) a_bf16[i] = f32_to_bf16(static_cast<float>(i + 1) * 0.5f);
        std::vector<uint8_t> e5m2_vec = { 0x3C, 0x40, 0xBE, 0x00 }; // 1.0, 2.0, -1.5, 0.0

        mx_buf da = nullptr, db = nullptr, dc = nullptr, de5 = nullptr, de5_out = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, a_bf16.size() * 2, &da);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, b_e4m3.size(), &db);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * N * 2, &dc);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, e5m2_vec.size(), &de5);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, e5m2_vec.size() * 2, &de5_out);
        mx_buf_copy_h2d_async(ctx, da, a_bf16.data(), a_bf16.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, db, b_e4m3.data(), b_e4m3.size(), 0);
        mx_buf_copy_h2d_async(ctx, de5, e5m2_vec.data(), e5m2_vec.size(), 0);

        mx_plan fp8_plan = nullptr;
        mx_plan_create(ctx, &fp8_plan);
        mx_gemm_desc gd{};
        gd.struct_size = sizeof(gd); gd.abi_version = MX_ABI_VERSION;
        gd.m = M; gd.n = N; gd.k = K;
        gd.dtype_a = MX_DTYPE_BF16; gd.dtype_b = MX_DTYPE_FP8_E4M3; gd.dtype_c = MX_DTYPE_BF16;
        gd.trans_a = 0; gd.trans_b = 1; gd.alpha = 1.0f; gd.beta = 0.0f;
        gd.a = da; gd.b = db; gd.c = dc;
        if ((st = mx_plan_add_gemm(fp8_plan, &gd)) != MX_STATUS_OK) return fail("add fp8 gemm", st);

        mx_dequant_fp8_desc fd{};
        fd.struct_size = sizeof(fd); fd.abi_version = MX_ABI_VERSION;
        fd.fp8_dtype = MX_DTYPE_FP8_E5M2; fd.scale_mode = 0; fd.rows = 1; fd.cols = 4;
        fd.src_fp8 = de5; fd.out_bf16 = de5_out;
        if ((st = mx_plan_add_dequant_fp8(fp8_plan, &fd)) != MX_STATUS_OK) return fail("add dequant_fp8", st);
        if ((st = mx_plan_compile(fp8_plan, 1)) != MX_STATUS_OK) return fail("compile fp8 plan", st);
        if ((st = mx_plan_run(fp8_plan)) != MX_STATUS_OK) return fail("run fp8 plan", st);

        std::vector<uint16_t> hc(M * N), he5(4);
        mx_buf_copy_d2h_async(ctx, hc.data(), dc, hc.size() * 2, 0);
        mx_buf_copy_d2h_async(ctx, he5.data(), de5_out, he5.size() * 2, 0);
        mx_ctx_sync(ctx);

        float max_err = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            float exp = static_cast<float>(i + 1); // (i+1)*0.5 * 2.0
            max_err = std::fmax(max_err, std::fabs(bf16_to_f32(hc[i]) - exp));
        }
        const float exp_e5[4] = { 1.0f, 2.0f, -1.5f, 0.0f };
        for (int i = 0; i < 4; ++i) max_err = std::fmax(max_err, std::fabs(bf16_to_f32(he5[i]) - exp_e5[i]));
        mx_plan_destroy(fp8_plan);
        mx_buf_free(ctx, de5_out); mx_buf_free(ctx, de5); mx_buf_free(ctx, dc); mx_buf_free(ctx, db); mx_buf_free(ctx, da);
        std::printf("FP8 E4M3 GEMM + FP8 E5M2 Dequant (F02, cuda_graph=1): max_err=%.3e\n", max_err);
        if (max_err > 1e-2f) return fail("fp8 accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 9. Audit F05: Community GGUF Q8_0, Q4_0, Q5_K, Q6_K dequantization kernels
    {
        // Q8_0 block: fp16 d=0.5 (0x3800) + int8 qs[j] = j - 16
        uint8_t q8_blk[34] = {};
        q8_blk[0] = 0x00; q8_blk[1] = 0x38; // 0.5f in fp16
        for (int j = 0; j < 32; ++j) q8_blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));

        // Q4_0 block: fp16 d=1.0 (0x3C00) + nibbles: low=10 (+2), high=6 (-2)
        uint8_t q4_blk[18] = {};
        q4_blk[0] = 0x00; q4_blk[1] = 0x3C; // 1.0f in fp16
        for (int j = 0; j < 16; ++j) q4_blk[2 + j] = static_cast<uint8_t>((6 << 4) | 10);

        mx_buf dq8 = nullptr, dq4 = nullptr, do8 = nullptr, do4 = nullptr;
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(q8_blk), &dq8);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(q4_blk), &dq4);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 32 * 2, &do8);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 32 * 2, &do4);
        mx_buf_copy_h2d_async(ctx, dq8, q8_blk, sizeof(q8_blk), 0);
        mx_buf_copy_h2d_async(ctx, dq4, q4_blk, sizeof(q4_blk), 0);

        mx_plan gp = nullptr;
        mx_plan_create(ctx, &gp);
        mx_dequant_gguf_desc g8{};
        g8.struct_size = sizeof(g8); g8.abi_version = MX_ABI_VERSION;
        g8.ggml_type = 8; g8.num_blocks = 1; g8.blocks = dq8; g8.out_bf16 = do8;
        mx_dequant_gguf_desc g4{};
        g4.struct_size = sizeof(g4); g4.abi_version = MX_ABI_VERSION;
        g4.ggml_type = 2; g4.num_blocks = 1; g4.blocks = dq4; g4.out_bf16 = do4;
        if ((st = mx_plan_add_dequant_gguf(gp, &g8)) != MX_STATUS_OK) return fail("add dequant_gguf q8_0", st);
        if ((st = mx_plan_add_dequant_gguf(gp, &g4)) != MX_STATUS_OK) return fail("add dequant_gguf q4_0", st);
        if ((st = mx_plan_compile(gp, 1)) != MX_STATUS_OK) return fail("compile gguf plan", st);
        if ((st = mx_plan_run(gp)) != MX_STATUS_OK) return fail("run gguf plan", st);

        std::vector<uint16_t> h8(32), h4(32);
        mx_buf_copy_d2h_async(ctx, h8.data(), do8, 64, 0);
        mx_buf_copy_d2h_async(ctx, h4.data(), do4, 64, 0);
        mx_ctx_sync(ctx);

        float max_err = 0.0f;
        for (int j = 0; j < 32; ++j) {
            max_err = std::fmax(max_err, std::fabs(bf16_to_f32(h8[j]) - 0.5f * static_cast<float>(j - 16)));
            max_err = std::fmax(max_err, std::fabs(bf16_to_f32(h4[j]) - (j < 16 ? 2.0f : -2.0f)));
        }
        mx_plan_destroy(gp);
        mx_buf_free(ctx, do4); mx_buf_free(ctx, do8); mx_buf_free(ctx, dq4); mx_buf_free(ctx, dq8);
        std::printf("Community GGUF Dequant Q8_0 + Q4_0 (F05): max_err=%.3e\n", max_err);
        if (max_err > 1e-2f) return fail("gguf dequant accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 10. Audit F06: Wan 2.1 causal 2x temporal pixel-unshuffle ([2C, T=3, H=2, W=2] -> [C, T=5, H=2, W=2])
    {
        constexpr int C = 2, Tin = 3, Tout = 5, H = 2, W = 2;
        std::vector<uint16_t> xin(2 * C * Tin * H * W);
        for (size_t i = 0; i < xin.size(); ++i) xin[i] = static_cast<uint16_t>(100 + i);
        mx_buf dx = nullptr, dy = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, xin.size() * 2, &dx);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, C * Tout * H * W * 2, &dy);
        mx_buf_copy_h2d_async(ctx, dx, xin.data(), xin.size() * 2, 0);

        mx_plan tp = nullptr;
        mx_plan_create(ctx, &tp);
        mx_time_unshuffle_2x_desc td{};
        td.struct_size = sizeof(td); td.abi_version = MX_ABI_VERSION;
        td.c_out = C; td.t_in = Tin; td.h = H; td.w = W; td.x = dx; td.y = dy;
        if ((st = mx_plan_add_time_unshuffle_2x(tp, &td)) != MX_STATUS_OK) return fail("add time_unshuffle_2x", st);
        if ((st = mx_plan_compile(tp, 1)) != MX_STATUS_OK) return fail("compile time_unshuffle_2x", st);
        if ((st = mx_plan_run(tp)) != MX_STATUS_OK) return fail("run time_unshuffle_2x", st);

        std::vector<uint16_t> yout(C * Tout * H * W);
        mx_buf_copy_d2h_async(ctx, yout.data(), dy, yout.size() * 2, 0);
        mx_ctx_sync(ctx);
        // Verify frame 0 comes from (slot=0, t=0), frame 1 from (slot=0, t=1), frame 2 from (slot=1, t=1)
        bool ok = (yout[0] == xin[0]) &&
                  (yout[1 * H * W] == xin[1 * H * W]) &&
                  (yout[2 * H * W] == xin[(C * Tin + 1) * H * W]);
        mx_plan_destroy(tp); mx_buf_free(ctx, dy); mx_buf_free(ctx, dx);
        std::printf("Wan 2.1 Causal 2x Temporal Unshuffle (F06): %s\n", ok ? "PASSED" : "FAILED");
        if (!ok) return fail("time_unshuffle_2x mismatch", MX_ERR_INTERNAL_BUG);
    }

    // 11. Audit G02: Native Ada/Hopper FP8 Tensor Core GEMM (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> BF16 via cuBLASLt)
    //     + Dynamic BF16->FP8 E4M3 quantization + 128x128 Blockwise FP8 dequant + GGUF Q3_K/Q2_K + BitsAndBytes NF4
    {
        constexpr int M = 64, N = 64, K = 64;
        std::vector<uint16_t> ha_bf16(M * K);
        std::vector<uint8_t> hb_fp8(N * K, 0x38u); // FP8 E4M3 1.0 = 0x38
        for (int i = 0; i < M * K; ++i) {
            float v = (static_cast<float>((i % 7) - 3)) * 0.5f;
            ha_bf16[i] = f32_to_bf16(v);
        }
        float b_scale_val = 2.0f;

        mx_buf da_bf16 = nullptr, da_fp8 = nullptr, da_scale = nullptr;
        mx_buf db_fp8 = nullptr, db_scale = nullptr, dc_bf16 = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * K * 2, &da_bf16);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * K, &da_fp8);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float), &da_scale);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, N * K, &db_fp8);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(float), &db_scale);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * N * 2, &dc_bf16);

        mx_buf_copy_h2d_async(ctx, da_bf16, ha_bf16.data(), M * K * 2, 0);
        mx_buf_copy_h2d_async(ctx, db_fp8, hb_fp8.data(), N * K, 0);
        mx_buf_copy_h2d_async(ctx, db_scale, &b_scale_val, sizeof(float), 0);
        mx_buf_memset_zero_async(ctx, dc_bf16, M * N * 2);

        mx_plan fp8_tc_plan = nullptr;
        mx_plan_create(ctx, &fp8_tc_plan);

        mx_quant_fp8_desc qd{};
        qd.struct_size = sizeof(qd); qd.abi_version = MX_ABI_VERSION;
        qd.rows = M; qd.cols = K; qd.src_bf16 = da_bf16; qd.out_fp8 = da_fp8; qd.out_scale_f32 = da_scale;
        if ((st = mx_plan_add_quant_fp8(fp8_tc_plan, &qd)) != MX_STATUS_OK) return fail("add quant_fp8", st);

        mx_fp8_gemm_desc fd{};
        fd.struct_size = sizeof(fd); fd.abi_version = MX_ABI_VERSION;
        fd.dtype_a = MX_DTYPE_FP8_E4M3; fd.dtype_b = MX_DTYPE_FP8_E4M3; fd.dtype_c = MX_DTYPE_BF16;
        fd.m = M; fd.n = N; fd.k = K; fd.alpha = 1.0f; fd.beta = 0.0f; fd.fast_accum = 1;
        fd.a = da_fp8; fd.b = db_fp8; fd.c = dc_bf16; fd.a_scale_f32 = da_scale; fd.b_scale_f32 = db_scale;
        if ((st = mx_plan_add_fp8_gemm(fp8_tc_plan, &fd)) != MX_STATUS_OK) return fail("add fp8_gemm", st);
        if ((st = mx_plan_compile(fp8_tc_plan, 1)) != MX_STATUS_OK) return fail("compile fp8_tc_plan", st);
        if ((st = mx_plan_run(fp8_tc_plan)) != MX_STATUS_OK) return fail("run fp8_tc_plan", st);

        std::vector<uint16_t> hc(M * N);
        mx_buf_copy_d2h_async(ctx, hc.data(), dc_bf16, M * N * 2, 0);
        mx_ctx_sync(ctx);

        float max_rel = 0.0f;
        for (int r = 0; r < M; ++r) {
            float row_sum = 0.0f;
            for (int kk = 0; kk < K; ++kk) row_sum += bf16_to_f32(ha_bf16[r * K + kk]);
            float ref = row_sum * b_scale_val;
            float got = bf16_to_f32(hc[r * N]);
            float err = std::fabs(got - ref) / std::fmax(std::fabs(ref), 1.0f);
            if (err > max_rel) max_rel = err;
        }
        mx_plan_info fp8_info{};
        fp8_info.struct_size = sizeof(fp8_info); fp8_info.abi_version = MX_ABI_VERSION;
        mx_plan_get_info(fp8_tc_plan, &fp8_info);
        mx_plan_destroy(fp8_tc_plan);
        mx_buf_free(ctx, dc_bf16); mx_buf_free(ctx, db_scale); mx_buf_free(ctx, db_fp8);
        mx_buf_free(ctx, da_scale); mx_buf_free(ctx, da_fp8); mx_buf_free(ctx, da_bf16);
        std::printf("Native Ada/Hopper FP8 Tensor Core GEMM (G02, cuda_graph=%u): max_rel_err=%.3e\n",
            fp8_info.using_cuda_graph, max_rel);
        if (max_rel > 0.08f) return fail("native fp8 tc gemm accuracy", MX_ERR_INTERNAL_BUG);

        // 128x128 Blockwise FP8 (scale_mode = 3) on 256x256 matrix (2x2 blocks of 128x128)
        constexpr int BR = 256, BC = 256;
        std::vector<uint8_t> bw_fp8(BR * BC, 0x38u); // 1.0 in E4M3
        float bw_scales[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        mx_buf dbw = nullptr, dbs = nullptr, dbo = nullptr;
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, bw_fp8.size(), &dbw);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(bw_scales), &dbs);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, BR * BC * 2, &dbo);
        mx_buf_copy_h2d_async(ctx, dbw, bw_fp8.data(), bw_fp8.size(), 0);
        mx_buf_copy_h2d_async(ctx, dbs, bw_scales, sizeof(bw_scales), 0);

        // NF4 block (64 elems = 36 bytes: absmax=2.0f, all nibbles = 0xF0 -> even=0 (-1.0), odd=15 (+1.0))
        uint8_t nf4_blk[36] = {};
        float nf4_absmax = 2.0f;
        std::memcpy(nf4_blk, &nf4_absmax, sizeof(float));
        for (int j = 0; j < 32; ++j) nf4_blk[4 + j] = 0xF0u;
        mx_buf dnf4 = nullptr, dnf4_out = nullptr;
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(nf4_blk), &dnf4);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 64 * 2, &dnf4_out);
        mx_buf_copy_h2d_async(ctx, dnf4, nf4_blk, sizeof(nf4_blk), 0);

        mx_plan bwp = nullptr;
        mx_plan_create(ctx, &bwp);
        mx_dequant_fp8_desc bwd{};
        bwd.struct_size = sizeof(bwd); bwd.abi_version = MX_ABI_VERSION;
        bwd.fp8_dtype = MX_DTYPE_FP8_E4M3; bwd.scale_mode = 3;
        bwd.rows = BR; bwd.cols = BC; bwd.src_fp8 = dbw; bwd.scale_f32 = dbs; bwd.out_bf16 = dbo;
        mx_dequant_gguf_desc nf4d{};
        nf4d.struct_size = sizeof(nf4d); nf4d.abi_version = MX_ABI_VERSION;
        nf4d.ggml_type = 100; nf4d.num_blocks = 1; nf4d.blocks = dnf4; nf4d.out_bf16 = dnf4_out;
        if ((st = mx_plan_add_dequant_fp8(bwp, &bwd)) != MX_STATUS_OK) return fail("add blockwise fp8", st);
        if ((st = mx_plan_add_dequant_gguf(bwp, &nf4d)) != MX_STATUS_OK) return fail("add nf4 dequant", st);
        if ((st = mx_plan_compile(bwp, 1)) != MX_STATUS_OK) return fail("compile bw/nf4 plan", st);
        if ((st = mx_plan_run(bwp)) != MX_STATUS_OK) return fail("run bw/nf4 plan", st);

        std::vector<uint16_t> hbw(BR * BC), hnf4(64);
        mx_buf_copy_d2h_async(ctx, hbw.data(), dbo, BR * BC * 2, 0);
        mx_buf_copy_d2h_async(ctx, hnf4.data(), dnf4_out, 64 * 2, 0);
        mx_ctx_sync(ctx);
        bool bw_ok = (std::fabs(bf16_to_f32(hbw[0]) - 1.0f) < 1e-3f) &&
                     (std::fabs(bf16_to_f32(hbw[128]) - 2.0f) < 1e-3f) &&
                     (std::fabs(bf16_to_f32(hbw[128 * BC]) - 3.0f) < 1e-3f) &&
                     (std::fabs(bf16_to_f32(hbw[128 * BC + 128]) - 4.0f) < 1e-3f);
        bool nf4_ok = (std::fabs(bf16_to_f32(hnf4[0]) - (-2.0f)) < 1e-3f) &&
                      (std::fabs(bf16_to_f32(hnf4[1]) - 2.0f) < 1e-3f);
        mx_plan_destroy(bwp);
        mx_buf_free(ctx, dnf4_out); mx_buf_free(ctx, dnf4);
        mx_buf_free(ctx, dbo); mx_buf_free(ctx, dbs); mx_buf_free(ctx, dbw);
        std::printf("128x128 Blockwise FP8 + BitsAndBytes NF4 (G02): bw=%s nf4=%s\n",
            bw_ok ? "PASSED" : "FAILED", nf4_ok ? "PASSED" : "FAILED");
        if (!bw_ok || !nf4_ok) return fail("blockwise fp8 / nf4 accuracy", MX_ERR_INTERNAL_BUG);
    }

    // 13) Audit H04: Fused register-level W8A16 128x128 Blockwise FP8 GEMM + Non-16-aligned FP8 auto-dispatch + W4A16 AWQ/GPTQ GEMM
    {
        auto f32_to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0; std::memcpy(&u, &x, sizeof(u)); return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16; float f = 0; std::memcpy(&f, &u, sizeof(f)); return f;
        };

        // 13a) Fused W8A16 128x128 Blockwise FP8 GEMM (zero temp BF16 weight VRAM!) with unaligned M=5, N=130, K=136
        constexpr int M = 5, N = 130, K = 136;
        std::vector<uint16_t> ha(M * K, f32_to_bf16(1.0f));
        std::vector<uint8_t> hb_fp8(N * K, 0x38u); // 1.0 in E4M3
        // 2x2 blocks of 128x128: row_blk0=[1.0, 2.0], row_blk1=[3.0, 4.0]
        float bw_scales[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        mx_buf da = nullptr, db = nullptr, ds = nullptr, dc = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, ha.size() * 2, &da);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hb_fp8.size(), &db);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(bw_scales), &ds);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, M * N * 2, &dc);
        mx_buf_copy_h2d_async(ctx, da, ha.data(), ha.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, db, hb_fp8.data(), hb_fp8.size(), 0);
        mx_buf_copy_h2d_async(ctx, ds, bw_scales, sizeof(bw_scales), 0);

        // 13b) Non-16-aligned Fp8Gemm auto-dispatch fallback (M=5, N=7, K=9 -> must NOT return MX_ERR_UNSUPPORTED!)
        std::vector<uint8_t> ha_u(5 * 9, 0x38u), hb_u(7 * 9, 0x40u); // 1.0 and 2.0 in E4M3
        mx_buf dau = nullptr, dbu = nullptr, dcu = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, ha_u.size(), &dau);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hb_u.size(), &dbu);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 5 * 7 * 2, &dcu);
        mx_buf_copy_h2d_async(ctx, dau, ha_u.data(), ha_u.size(), 0);
        mx_buf_copy_h2d_async(ctx, dbu, hb_u.data(), hb_u.size(), 0);

        // 13c) Fused W4A16 AWQ & GPTQ INT4 GEMM (M=4, N=8, K=128, group_size=128)
        // All nibbles = 10, default zero=8 -> (10 - 8) * 0.5 = 1.0 per element -> dot(ones[128], ones[128]) = 128.0
        std::vector<uint16_t> ha4(4 * 128, f32_to_bf16(1.0f));
        std::vector<uint32_t> hqw(8 * 16, 0xAAAAAAAAu);
        std::vector<uint16_t> hsc(8 * 1, f32_to_bf16(0.5f));
        mx_buf da4 = nullptr, dqw = nullptr, dsc = nullptr, dc_awq = nullptr, dc_gptq = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, ha4.size() * 2, &da4);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hqw.size() * 4, &dqw);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, hsc.size() * 2, &dsc);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 4 * 8 * 2, &dc_awq);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 4 * 8 * 2, &dc_gptq);
        mx_buf_copy_h2d_async(ctx, da4, ha4.data(), ha4.size() * 2, 0);
        mx_buf_copy_h2d_async(ctx, dqw, hqw.data(), hqw.size() * 4, 0);
        mx_buf_copy_h2d_async(ctx, dsc, hsc.data(), hsc.size() * 2, 0);

        mx_plan p = nullptr;
        mx_plan_create(ctx, &p);
        mx_fused_w8a16_fp8_gemm_desc d_w8{};
        d_w8.struct_size = sizeof(d_w8); d_w8.abi_version = MX_ABI_VERSION;
        d_w8.fp8_dtype = MX_DTYPE_FP8_E4M3; d_w8.scale_mode = 3;
        d_w8.m = M; d_w8.n = N; d_w8.k = K; d_w8.alpha = 1.0f; d_w8.beta = 0.0f;
        d_w8.a_bf16 = da; d_w8.b_fp8 = db; d_w8.b_scale_f32 = ds; d_w8.c_bf16 = dc;

        mx_fp8_gemm_desc d_unaligned{};
        d_unaligned.struct_size = sizeof(d_unaligned); d_unaligned.abi_version = MX_ABI_VERSION;
        d_unaligned.dtype_a = MX_DTYPE_FP8_E4M3; d_unaligned.dtype_b = MX_DTYPE_FP8_E4M3; d_unaligned.dtype_c = MX_DTYPE_BF16;
        d_unaligned.m = 5; d_unaligned.n = 7; d_unaligned.k = 9; d_unaligned.alpha = 1.0f; d_unaligned.beta = 0.0f;
        d_unaligned.a = dau; d_unaligned.b = dbu; d_unaligned.c = dcu;

        mx_w4a16_gemm_desc d_awq{};
        d_awq.struct_size = sizeof(d_awq); d_awq.abi_version = MX_ABI_VERSION;
        d_awq.format = 0; d_awq.group_size = 128; d_awq.m = 4; d_awq.n = 8; d_awq.k = 128;
        d_awq.a_bf16 = da4; d_awq.qweight_u32 = dqw; d_awq.scales_bf16 = dsc; d_awq.c_bf16 = dc_awq;

        mx_w4a16_gemm_desc d_gptq = d_awq;
        d_gptq.format = 1; d_gptq.c_bf16 = dc_gptq;

        if ((st = mx_plan_add_fused_w8a16_fp8_gemm(p, &d_w8)) != MX_STATUS_OK) return fail("add fused w8a16", st);
        if ((st = mx_plan_add_fp8_gemm(p, &d_unaligned)) != MX_STATUS_OK) return fail("add unaligned fp8 fallback", st);
        if ((st = mx_plan_add_w4a16_gemm(p, &d_awq)) != MX_STATUS_OK) return fail("add w4a16 awq", st);
        if ((st = mx_plan_add_w4a16_gemm(p, &d_gptq)) != MX_STATUS_OK) return fail("add w4a16 gptq", st);
        if ((st = mx_plan_compile(p, 1)) != MX_STATUS_OK) return fail("compile H04 fused quant plan", st);
        if ((st = mx_plan_run(p)) != MX_STATUS_OK) return fail("run H04 fused quant plan", st);

        std::vector<uint16_t> hc(M * N), hcu(5 * 7), hawq(4 * 8), hgptq(4 * 8);
        mx_buf_copy_d2h_async(ctx, hc.data(), dc, hc.size() * 2, 0);
        mx_buf_copy_d2h_async(ctx, hcu.data(), dcu, hcu.size() * 2, 0);
        mx_buf_copy_d2h_async(ctx, hawq.data(), dc_awq, hawq.size() * 2, 0);
        mx_buf_copy_d2h_async(ctx, hgptq.data(), dc_gptq, hgptq.size() * 2, 0);
        mx_ctx_sync(ctx);

        // Expected: col0 (n<128) = 128*1.0 + 8*2.0 = 144.0; col128 (n>=128) = 128*3.0 + 8*4.0 = 416.0
        bool w8_ok = (std::fabs(bf16_to_f32(hc[0]) - 144.0f) <= 2.0f) &&
                     (std::fabs(bf16_to_f32(hc[128]) - 416.0f) <= 4.0f);
        bool unaligned_ok = (std::fabs(bf16_to_f32(hcu[0]) - 18.0f) <= 0.25f);
        bool w4_ok = (std::fabs(bf16_to_f32(hawq[0]) - 128.0f) <= 1.0f) &&
                     (std::fabs(bf16_to_f32(hgptq[0]) - 128.0f) <= 1.0f);

        mx_plan_destroy(p);
        mx_buf_free(ctx, dc_gptq); mx_buf_free(ctx, dc_awq); mx_buf_free(ctx, dsc); mx_buf_free(ctx, dqw); mx_buf_free(ctx, da4);
        mx_buf_free(ctx, dcu); mx_buf_free(ctx, dbu); mx_buf_free(ctx, dau);
        mx_buf_free(ctx, dc); mx_buf_free(ctx, ds); mx_buf_free(ctx, db); mx_buf_free(ctx, da);

        std::printf("Fused W8A16 Blockwise FP8 + Unaligned Fallback + W4A16 AWQ/GPTQ (H04/I01 MMA): w8=%s unaligned=%s w4=%s\n",
            w8_ok ? "PASSED" : "FAILED", unaligned_ok ? "PASSED" : "FAILED", w4_ok ? "PASSED" : "FAILED");
        if (!w8_ok || !unaligned_ok || !w4_ok) return fail("H04 fused quant GEMM", MX_ERR_INTERNAL_BUG);

        // Audit I01: Measure real 4096x4096x4096 Tensor Core MMA TFLOPS on GPU!
        constexpr int BM = 4096, BN = 4096, BK = 4096;
        mx_buf dA4k = nullptr, dBfp8_4k = nullptr, dS_4k = nullptr, dC_4k = nullptr, dQw_4k = nullptr, dSc_4k = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, static_cast<uint64_t>(BM) * BK * 2, &dA4k);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(BN) * BK, &dBfp8_4k);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(BN / 128) * (BK / 128) * sizeof(float), &dS_4k);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, static_cast<uint64_t>(BM) * BN * 2, &dC_4k);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(BN) * (BK / 8) * sizeof(uint32_t), &dQw_4k);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(BN) * (BK / 128) * 2, &dSc_4k);

        mx_plan pW8 = nullptr, pW4 = nullptr;
        mx_plan_create(ctx, &pW8);
        mx_fused_w8a16_fp8_gemm_desc bW8{};
        bW8.struct_size = sizeof(bW8); bW8.abi_version = MX_ABI_VERSION;
        bW8.fp8_dtype = MX_DTYPE_FP8_E4M3; bW8.scale_mode = 3;
        bW8.m = BM; bW8.n = BN; bW8.k = BK; bW8.alpha = 1.0f; bW8.beta = 0.0f;
        bW8.a_bf16 = dA4k; bW8.b_fp8 = dBfp8_4k; bW8.b_scale_f32 = dS_4k; bW8.c_bf16 = dC_4k;
        mx_plan_add_fused_w8a16_fp8_gemm(pW8, &bW8);
        mx_plan_compile(pW8, 1);

        mx_plan_create(ctx, &pW4);
        mx_w4a16_gemm_desc bW4{};
        bW4.struct_size = sizeof(bW4); bW4.abi_version = MX_ABI_VERSION;
        bW4.format = 0; bW4.group_size = 128; bW4.m = BM; bW4.n = BN; bW4.k = BK;
        bW4.a_bf16 = dA4k; bW4.qweight_u32 = dQw_4k; bW4.scales_bf16 = dSc_4k; bW4.c_bf16 = dC_4k;
        mx_plan_add_w4a16_gemm(pW4, &bW4);
        mx_plan_compile(pW4, 1);

        for (int i = 0; i < 3; ++i) { mx_plan_run(pW8); mx_plan_run(pW4); }
        mx_ctx_sync(ctx);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 20; ++i) mx_plan_run(pW8);
        mx_ctx_sync(ctx);
        auto t1 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 20; ++i) mx_plan_run(pW4);
        mx_ctx_sync(ctx);
        auto t2 = std::chrono::high_resolution_clock::now();

        const double flops = 2.0 * BM * BN * BK;
        const double ms_w8 = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
        const double ms_w4 = std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0;
        const double tf_w8 = (flops / (ms_w8 * 1e-3)) / 1e12;
        const double tf_w4 = (flops / (ms_w4 * 1e-3)) / 1e12;
        std::printf("I01 Tensor Core MMA 4096^3: W8A16-Blockwise-FP8=%.3f ms (%.1f TFLOPS) | W4A16-AWQ=%.3f ms (%.1f TFLOPS)\n",
            ms_w8, tf_w8, ms_w4, tf_w4);

        mx_plan_destroy(pW4); mx_plan_destroy(pW8);
        mx_buf_free(ctx, dSc_4k); mx_buf_free(ctx, dQw_4k); mx_buf_free(ctx, dC_4k);
        mx_buf_free(ctx, dS_4k); mx_buf_free(ctx, dBfp8_4k); mx_buf_free(ctx, dA4k);
    }

    // 14) Audit H03 + H02: Dual-stream zero-host-block offload prefetch + Multi-GPU P2P/NCCL AllReduce
    {
        std::vector<float> h_src(1024);
        for (int i = 0; i < 1024; ++i) h_src[i] = static_cast<float>(i + 1);
        mx_buf d_a = nullptr, d_b = nullptr;
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, 1024 * sizeof(float), &d_a);
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, 1024 * sizeof(float), &d_b);

        if ((st = mx_ctx_prefetch_h2d_async(ctx, d_a, h_src.data(), 1024 * sizeof(float))) != MX_STATUS_OK) return fail("prefetch a", st);
        if ((st = mx_ctx_prefetch_h2d_async(ctx, d_b, h_src.data(), 1024 * sizeof(float))) != MX_STATUS_OK) return fail("prefetch b", st);
        if ((st = mx_ctx_compute_wait_h2d(ctx)) != MX_STATUS_OK) return fail("compute_wait_h2d", st);
        if ((st = mx_ctx_h2d_wait_compute(ctx)) != MX_STATUS_OK) return fail("h2d_wait_compute", st);
        mx_ctx_sync(ctx);

        int32_t devs[2] = { 0, 0 };
        mx_comm comm = nullptr;
        if ((st = mx_comm_create(2, devs, &comm)) != MX_STATUS_OK) return fail("mx_comm_create", st);
        char backend[32] = {};
        mx_comm_get_backend(comm, backend, sizeof(backend));
        mx_buf bufs[2] = { d_a, d_b };
        if ((st = mx_comm_all_reduce_f32(comm, 2, bufs, 1024)) != MX_STATUS_OK) return fail("mx_comm_all_reduce_f32", st);
        std::vector<float> h_out(1024);
        mx_buf_copy_d2h_async(ctx, h_out.data(), d_b, 1024 * sizeof(float), 0);
        mx_ctx_sync(ctx);
        bool comm_ok = (std::fabs(h_out[0] - 2.0f) < 1e-4f && std::fabs(h_out[1023] - 2048.0f) < 1e-3f);
        // P0-3: d_a/d_b now have record_stream entries for the comm stream. Destroying the comm marks its
        // liveness token dead before cudaStreamDestroy; freeing the buffers afterwards must skip the stale
        // handle without touching libcudart (Linux CUDA 13 segfaults on cudaEventRecord with a destroyed
        // stream handle instead of returning cudaErrorInvalidResourceHandle).
        mx_comm_destroy(comm);
        mx_buf_free(ctx, d_b); mx_buf_free(ctx, d_a);
        std::printf("Dual-Stream Offload Prefetch + Multi-GPU Comm AllReduce (H03, backend=%s): %s\n",
            backend, comm_ok ? "PASSED" : "FAILED");
        if (!comm_ok) return fail("H03 dual-stream / comm allreduce", MX_ERR_INTERNAL_BUG);
    }

    // 15) Audit P0-3 residual: cross-stream record_stream() safety for the async memory pool
    {
        void* s_compute_v = nullptr;
        void* s_aux_v = nullptr;
        if ((st = mx_ctx_get_stream(ctx, MX_STREAM_COMPUTE, &s_compute_v)) != MX_STATUS_OK) return fail("xs get compute stream", st);
        if ((st = mx_ctx_get_stream(ctx, MX_STREAM_H2D_COPY, &s_aux_v)) != MX_STATUS_OK) return fail("xs get aux stream", st);
        cudaStream_t s_compute = static_cast<cudaStream_t>(s_compute_v);
        cudaStream_t s_aux = static_cast<cudaStream_t>(s_aux_v);
        if (s_aux == nullptr || s_aux == s_compute) {
            return fail("xs aux stream must be distinct from compute stream", MX_ERR_INTERNAL_BUG);
        }

        constexpr uint64_t kPoolBytes = 64ULL * 1024ULL; // 64 KiB: tiny VRAM footprint
        const size_t kWords = static_cast<size_t>(kPoolBytes / sizeof(uint32_t));
        std::vector<uint32_t> h_pat1(kWords), h_pat2(kWords), h_pat3(kWords), h_read(kWords, 0u);
        for (size_t i = 0; i < kWords; ++i) {
            h_pat1[i] = 0xC0DE0000u ^ static_cast<uint32_t>(i * 2654435761u);
            h_pat2[i] = 0xA5A50000u ^ static_cast<uint32_t>(i);
            h_pat3[i] = 0x5A5A0000u ^ static_cast<uint32_t>(i * 40503u);
        }

        // (a) Second-stream use + free while the second stream still has pending work.
        {
            mx_buf d_src = nullptr, d_dst = nullptr, d_keep = nullptr;
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &d_src)) != MX_STATUS_OK) return fail("xs alloc d_src", st);
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &d_dst)) != MX_STATUS_OK) return fail("xs alloc d_dst", st);
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &d_keep)) != MX_STATUS_OK) return fail("xs alloc d_keep", st);
            if ((st = mx_buf_copy_h2d_async(ctx, d_src, h_pat1.data(), kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs h2d d_src", st);

            cudaEvent_t bridge = nullptr;
            if (cudaEventCreateWithFlags(&bridge, cudaEventDisableTiming) != cudaSuccess) {
                return fail("xs cudaEventCreate(bridge)", MX_ERR_CUDA_RECOVERABLE);
            }
            // Order s_aux after the compute stream's H2D fill, then stall s_aux in a host callback so the
            // D2D copies below are guaranteed to still be pending when the buffers are freed on compute.
            if (cudaEventRecord(bridge, s_compute) != cudaSuccess ||
                cudaStreamWaitEvent(s_aux, bridge, 0) != cudaSuccess ||
                cudaLaunchHostFunc(s_aux, aux_stream_stall_callback, nullptr) != cudaSuccess) {
                cudaEventDestroy(bridge);
                return fail("xs aux stream preamble", MX_ERR_CUDA_RECOVERABLE);
            }
            cudaEventDestroy(bridge);

            // Public record_stream C ABI: all three buffers are used by s_aux (distinct from compute stream).
            if ((st = mx_buf_record_stream(ctx, d_src, s_aux_v)) != MX_STATUS_OK) return fail("xs record_stream d_src", st);
            if ((st = mx_buf_record_stream(ctx, d_dst, s_aux_v)) != MX_STATUS_OK) return fail("xs record_stream d_dst", st);
            if ((st = mx_buf_record_stream(ctx, d_keep, s_aux_v)) != MX_STATUS_OK) return fail("xs record_stream d_keep", st);
            for (int rep = 0; rep < 8; ++rep) {
                if (cudaMemcpyAsync(d_dst->ptr, d_src->ptr, static_cast<size_t>(kPoolBytes), cudaMemcpyDeviceToDevice, s_aux) != cudaSuccess) {
                    return fail("xs aux stream D2D copy", MX_ERR_CUDA_RECOVERABLE);
                }
            }
            // Known-pattern copy produced by the second stream (survives; read back after sync below).
            if (cudaMemcpyAsync(d_keep->ptr, d_src->ptr, static_cast<size_t>(kPoolBytes), cudaMemcpyDeviceToDevice, s_aux) != cudaSuccess) {
                return fail("xs aux stream D2D copy keep", MX_ERR_CUDA_RECOVERABLE);
            }

            // Free on compute stream while s_aux still has pending work: mx_buf_free must make the compute
            // stream wait for s_aux before the pooled blocks can be recycled.
            if ((st = mx_buf_free(ctx, d_dst)) != MX_STATUS_OK) return fail("xs free d_dst", st);
            if ((st = mx_buf_free(ctx, d_src)) != MX_STATUS_OK) return fail("xs free d_src", st);

            // Re-allocate (pool reuses the just-freed blocks) and overwrite with fresh patterns on compute.
            mx_buf d_reuse1 = nullptr, d_reuse2 = nullptr;
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &d_reuse1)) != MX_STATUS_OK) return fail("xs alloc reuse1", st);
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &d_reuse2)) != MX_STATUS_OK) return fail("xs alloc reuse2", st);
            if ((st = mx_buf_copy_h2d_async(ctx, d_reuse1, h_pat2.data(), kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs h2d reuse1", st);
            if ((st = mx_buf_copy_h2d_async(ctx, d_reuse2, h_pat3.data(), kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs h2d reuse2", st);
            if ((st = mx_ctx_sync(ctx)) != MX_STATUS_OK) return fail("xs sync after free", st);
            // With record_stream honored, compute_stream only completes after the recorded aux stream drained.
            if (cudaStreamQuery(s_aux) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaStreamSynchronize(s_aux); // drain before bailing out so teardown is clean
                return fail("xs compute stream did not wait for recorded aux stream before pool reuse", MX_ERR_INTERNAL_BUG);
            }

            // Read back the known pattern produced by the second stream and compare after sync.
            std::fill(h_read.begin(), h_read.end(), 0u);
            if ((st = mx_buf_copy_d2h_async(ctx, h_read.data(), d_keep, kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs d2h keep", st);
            if ((st = mx_ctx_sync(ctx)) != MX_STATUS_OK) return fail("xs sync d2h keep", st);
            const bool keep_ok = (std::memcmp(h_read.data(), h_pat1.data(), static_cast<size_t>(kPoolBytes)) == 0);

            std::fill(h_read.begin(), h_read.end(), 0u);
            if ((st = mx_buf_copy_d2h_async(ctx, h_read.data(), d_reuse1, kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs d2h reuse1", st);
            if ((st = mx_ctx_sync(ctx)) != MX_STATUS_OK) return fail("xs sync d2h reuse1", st);
            const bool reuse1_ok = (std::memcmp(h_read.data(), h_pat2.data(), static_cast<size_t>(kPoolBytes)) == 0);
            std::fill(h_read.begin(), h_read.end(), 0u);
            if ((st = mx_buf_copy_d2h_async(ctx, h_read.data(), d_reuse2, kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs d2h reuse2", st);
            if ((st = mx_ctx_sync(ctx)) != MX_STATUS_OK) return fail("xs sync d2h reuse2", st);
            const bool reuse2_ok = (std::memcmp(h_read.data(), h_pat3.data(), static_cast<size_t>(kPoolBytes)) == 0);

            if ((st = mx_buf_free(ctx, d_keep)) != MX_STATUS_OK) return fail("xs free d_keep", st);

            if ((st = mx_buf_free(ctx, d_reuse2)) != MX_STATUS_OK) return fail("xs free reuse2", st);
            if ((st = mx_buf_free(ctx, d_reuse1)) != MX_STATUS_OK) return fail("xs free reuse1", st);
            if (!keep_ok || !reuse1_ok || !reuse2_ok) {
                return fail("xs cross-stream pooled reuse corrupted data (record_stream not honored)", MX_ERR_INTERNAL_BUG);
            }
            if (cudaGetLastError() != cudaSuccess) return fail("xs CUDA error after (a)", MX_ERR_CUDA_RECOVERABLE);
            std::printf("Cross-Stream Pool Record/Free (P0-3a): PASSED (aux stream drained before reuse, data isolated)\n");
        }

        // (b) Repeated release/re-allocate of the same size keeps contents intact and CUDA error-free.
        {
            if ((st = mx_ctx_trim_pool(ctx, 0)) != MX_STATUS_OK) return fail("xs pre-b trim", st);
            bool loop_ok = true;
            for (int it = 0; it < 32 && loop_ok; ++it) {
                mx_buf b = nullptr;
                if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, kPoolBytes, &b)) != MX_STATUS_OK) return fail("xs reuse-loop alloc", st);
                std::vector<uint32_t> h_in(kWords), h_out(kWords, 0u);
                for (size_t i = 0; i < kWords; ++i) {
                    h_in[i] = (0x01000000u * static_cast<uint32_t>(it + 1)) ^ static_cast<uint32_t>(i * 7u);
                }
                if ((st = mx_buf_copy_h2d_async(ctx, b, h_in.data(), kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs reuse-loop h2d", st);
                if ((st = mx_buf_copy_d2h_async(ctx, h_out.data(), b, kPoolBytes, 0)) != MX_STATUS_OK) return fail("xs reuse-loop d2h", st);
                if ((st = mx_ctx_sync(ctx)) != MX_STATUS_OK) return fail("xs reuse-loop sync", st);
                if (std::memcmp(h_in.data(), h_out.data(), static_cast<size_t>(kPoolBytes)) != 0) loop_ok = false;
                if ((st = mx_buf_free(ctx, b)) != MX_STATUS_OK) return fail("xs reuse-loop free", st);
            }
            if (!loop_ok) return fail("xs pooled reuse loop corrupted data", MX_ERR_INTERNAL_BUG);
            if (cudaGetLastError() != cudaSuccess) return fail("xs CUDA error after (b)", MX_ERR_CUDA_RECOVERABLE);
            std::printf("Pooled Release/Re-Alloc 32x (P0-3b): PASSED\n");
        }

        // (c) Lightweight trim path: free pooled blocks, trim to 0, then confirm allocation still works.
        {
            mx_buf t1 = nullptr, t2 = nullptr, t3 = nullptr;
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 1024ULL * 1024ULL, &t1)) != MX_STATUS_OK) return fail("xs trim alloc t1", st);
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 1024ULL * 1024ULL, &t2)) != MX_STATUS_OK) return fail("xs trim alloc t2", st);
            if ((st = mx_buf_free(ctx, t1)) != MX_STATUS_OK) return fail("xs trim free t1", st);
            if ((st = mx_buf_free(ctx, t2)) != MX_STATUS_OK) return fail("xs trim free t2", st);
            if ((st = mx_ctx_trim_pool(ctx, 0)) != MX_STATUS_OK) return fail("xs mx_ctx_trim_pool", st);
            if ((st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, 1024ULL * 1024ULL, &t3)) != MX_STATUS_OK) return fail("xs post-trim alloc", st);
            if ((st = mx_buf_free(ctx, t3)) != MX_STATUS_OK) return fail("xs post-trim free", st);
            if (cudaGetLastError() != cudaSuccess) return fail("xs CUDA error after (c)", MX_ERR_CUDA_RECOVERABLE);
            std::printf("Pool Trim Path (P0-3c): PASSED (alloc after trim to 0)\n");
        }
    }

    // 16) Audit A-11 residual: Public ABI device capability query contract (mx_query_device_caps)
    {
        mx_device_caps caps{};
        caps.struct_size = sizeof(caps);
        caps.abi_version = MX_ABI_VERSION;
        st = mx_query_device_caps(0, &caps);
        const uint32_t required_flags = MX_CAP_TENSOR_CORE | MX_CAP_BF16 | MX_CAP_MEMPOOL | MX_CAP_UVA;
        const bool valid_ok =
            (st == MX_STATUS_OK) &&
            (caps.device_index == 0) &&
            (caps.compute_major >= 8) &&
            (caps.sm_count > 0) &&
            ((caps.capability_flags & required_flags) == required_flags);

        mx_device_caps small_caps{};
        small_caps.struct_size = static_cast<uint32_t>(sizeof(mx_device_caps) - 1);
        small_caps.abi_version = MX_ABI_VERSION;
        const mx_status st_small = mx_query_device_caps(0, &small_caps);

        mx_device_caps bad_abi_caps{};
        bad_abi_caps.struct_size = sizeof(bad_abi_caps);
        bad_abi_caps.abi_version = MX_ABI_VERSION + 1u;
        const mx_status st_bad_abi = mx_query_device_caps(0, &bad_abi_caps);

        const mx_status st_null = mx_query_device_caps(0, nullptr);

        mx_device_caps range_caps{};
        range_caps.struct_size = sizeof(range_caps);
        range_caps.abi_version = MX_ABI_VERSION;
        const mx_status st_range = mx_query_device_caps(999, &range_caps);

        const bool contract_ok =
            valid_ok &&
            (st_small == MX_ERR_ABI_MISMATCH) &&
            (st_bad_abi == MX_ERR_ABI_MISMATCH) &&
            (st_null == MX_ERR_INVALID_ARGUMENT) &&
            (st_range == MX_ERR_INVALID_ARGUMENT);

        std::printf("Device Capability Query ABI (A-11): %s (sm_%d%d, sm_count=%d, flags=0x%x, small=%d, bad_abi=%d, null=%d, range=%d)\n",
            contract_ok ? "PASSED" : "FAILED",
            caps.compute_major, caps.compute_minor, caps.sm_count,
            static_cast<unsigned>(caps.capability_flags),
            static_cast<int>(st_small), static_cast<int>(st_bad_abi),
            static_cast<int>(st_null), static_cast<int>(st_range));
        if (!contract_ok) return fail("mx_query_device_caps contract", MX_ERR_INTERNAL_BUG);
    }

    // 17) Audit P0-3 residual: MX_POOL_WEIGHT stream-ordered block cache
    //     (pooled reuse, budget-linked eviction, trim, IPC-export exclusion)
    {
        mx_ctx_options wopts{};
        wopts.struct_size = sizeof(wopts);
        wopts.abi_version = MX_ABI_VERSION;
        wopts.device_index = 0;
        wopts.vram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
        mx_ctx wctx = nullptr;
        if ((st = mx_ctx_create(&wopts, &wctx)) != MX_STATUS_OK) return fail("wpool ctx create", st);

        constexpr uint64_t kSmall = 2ULL * 1024ULL * 1024ULL;
        const size_t nSmall = static_cast<size_t>(kSmall / sizeof(uint32_t));
        std::vector<uint32_t> patA(nSmall), patB(nSmall), readBack(nSmall, 0u);
        for (size_t i = 0; i < nSmall; ++i) {
            patA[i] = 0x11110000u ^ static_cast<uint32_t>(i * 2654435761u);
            patB[i] = 0x22220000u ^ static_cast<uint32_t>(i * 40503u + 7u);
        }

        // (a) free + re-alloc same size returns the exact cached block (no cudaMalloc) with data isolation.
        {
            mx_buf wa = nullptr, wb = nullptr;
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &wa)) != MX_STATUS_OK) return fail("wpool alloc A", st);
            const void* const ptrA = wa->ptr;
            if ((st = mx_buf_copy_h2d_async(wctx, wa, patA.data(), kSmall, 0)) != MX_STATUS_OK) return fail("wpool h2d A", st);
            if ((st = mx_buf_free(wctx, wa)) != MX_STATUS_OK) return fail("wpool free A", st);
            const bool cached = wctx->weight_cached_bytes == kSmall;
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &wb)) != MX_STATUS_OK) return fail("wpool alloc B", st);
            const bool reused = wb->ptr == ptrA;
            const bool released_from_cache = wctx->weight_cached_bytes == 0;
            if ((st = mx_buf_copy_h2d_async(wctx, wb, patB.data(), kSmall, 0)) != MX_STATUS_OK) return fail("wpool h2d B", st);
            if ((st = mx_buf_copy_d2h_async(wctx, readBack.data(), wb, kSmall, 0)) != MX_STATUS_OK) return fail("wpool d2h B", st);
            if ((st = mx_ctx_sync(wctx)) != MX_STATUS_OK) return fail("wpool sync B", st);
            const bool isolated = std::memcmp(readBack.data(), patB.data(), static_cast<size_t>(kSmall)) == 0;
            if ((st = mx_buf_free(wctx, wb)) != MX_STATUS_OK) return fail("wpool free B", st);

            mx_mem_stats stats{};
            stats.struct_size = sizeof(stats);
            stats.abi_version = MX_ABI_VERSION;
            if ((st = mx_ctx_mem_stats(wctx, &stats)) != MX_STATUS_OK) return fail("wpool mem stats", st);
            const bool live_ok = stats.weight_current_bytes == 0;
            if (!cached || !reused || !released_from_cache || !isolated || !live_ok) {
                std::fprintf(stderr,
                    "wpool(a) cached=%d reused=%d released=%d isolated=%d live=%llu\n",
                    cached ? 1 : 0, reused ? 1 : 0, released_from_cache ? 1 : 0, isolated ? 1 : 0,
                    static_cast<unsigned long long>(stats.weight_current_bytes));
                return fail("weight pool cache reuse semantics", MX_ERR_INTERNAL_BUG);
            }
            std::printf("Weight Pool Cache Reuse (P0-3d): PASSED (pointer reused, data isolated, live bytes=%llu)\n",
                static_cast<unsigned long long>(stats.weight_current_bytes));
        }

        // (b) budget pressure evicts idle cached weight blocks instead of failing spuriously.
        {
            if ((st = mx_ctx_trim_pool(wctx, 0)) != MX_STATUS_OK) return fail("wpool pre-b trim", st);
            constexpr uint64_t k32 = 32ULL * 1024ULL * 1024ULL;
            constexpr uint64_t k24 = 24ULL * 1024ULL * 1024ULL;
            constexpr uint64_t k16 = 16ULL * 1024ULL * 1024ULL;
            mx_buf cacheBlk = nullptr, live = nullptr, need = nullptr;
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, k32, &cacheBlk)) != MX_STATUS_OK) return fail("wpool alloc 32M", st);
            if ((st = mx_buf_free(wctx, cacheBlk)) != MX_STATUS_OK) return fail("wpool free 32M", st);
            if (wctx->weight_cached_bytes != k32) return fail("wpool 32M not cached", MX_ERR_INTERNAL_BUG);
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, k24, &live)) != MX_STATUS_OK) return fail("wpool alloc 24M", st);
            // live 24M + cached 32M = 56M <= 64M budget, so the cache must still be intact here.
            if (wctx->weight_cached_bytes != k32) return fail("wpool cache evicted too early", MX_ERR_INTERNAL_BUG);
            // 56M + 16M = 72M > 64M budget: must evict the idle 32M cached block and succeed.
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, k16, &need)) != MX_STATUS_OK) return fail("wpool alloc 16M under pressure", st);
            if (wctx->weight_cached_bytes != 0) return fail("wpool cached bytes after eviction", MX_ERR_INTERNAL_BUG);
            if ((st = mx_buf_free(wctx, live)) != MX_STATUS_OK) return fail("wpool free 24M", st);
            if ((st = mx_buf_free(wctx, need)) != MX_STATUS_OK) return fail("wpool free 16M", st);
            // Idle 24M + 16M are cached again; trim must return them and allocation still works afterwards.
            const uint64_t cachedAfterFree = wctx->weight_cached_bytes;
            if ((st = mx_ctx_trim_pool(wctx, 0)) != MX_STATUS_OK) return fail("wpool trim 0", st);
            if (wctx->weight_cached_bytes != 0 || cachedAfterFree == 0) return fail("wpool trim did not flush cache", MX_ERR_INTERNAL_BUG);
            mx_buf afterTrim = nullptr;
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &afterTrim)) != MX_STATUS_OK) return fail("wpool alloc after trim", st);
            if ((st = mx_buf_free(wctx, afterTrim)) != MX_STATUS_OK) return fail("wpool free after trim", st);
            std::printf("Weight Pool Budget Eviction + Trim (P0-3e): PASSED (evicted 32 MiB cache under pressure, trim flushed %llu B)\n",
                static_cast<unsigned long long>(cachedAfterFree));
        }

        // (c) IPC-exported weight blocks are never returned to the block cache (peer may still map them).
        {
            mx_buf wa = nullptr, wb = nullptr, wc = nullptr;
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &wa)) != MX_STATUS_OK) return fail("wpool ipc alloc A", st);
            const void* const ptrA = wa->ptr;
            if ((st = mx_buf_free(wctx, wa)) != MX_STATUS_OK) return fail("wpool ipc free A", st);
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &wb)) != MX_STATUS_OK) return fail("wpool ipc alloc B", st);
            if (wb->ptr != ptrA) return fail("wpool ipc expected cached reuse", MX_ERR_INTERNAL_BUG);
            mx_ipc_mem_handle handle{};
            st = mx_buf_export_ipc_handle(wctx, wb, &handle);
            if (st != MX_STATUS_OK) return fail("wpool export ipc handle", st);
            if (wb->storage == nullptr || !wb->storage->ipc_exported) return fail("wpool exported flag not set", MX_ERR_INTERNAL_BUG);
            if ((st = mx_buf_free(wctx, wb)) != MX_STATUS_OK) return fail("wpool ipc free B", st);
            if (wctx->weight_cached_bytes != 0) return fail("wpool exported block must not be cached", MX_ERR_INTERNAL_BUG);
            if ((st = mx_buf_alloc(wctx, MX_POOL_WEIGHT, kSmall, &wc)) != MX_STATUS_OK) return fail("wpool ipc alloc C", st);
            if ((st = mx_buf_free(wctx, wc)) != MX_STATUS_OK) return fail("wpool ipc free C", st);
            std::printf("Weight Pool IPC Export Exclusion (P0-3f): PASSED (exported block released, not cached)\n");
        }

        if (cudaGetLastError() != cudaSuccess) return fail("wpool CUDA error after section 17", MX_ERR_CUDA_RECOVERABLE);
        mx_ctx_destroy(wctx);
    }

    mx_ctx_destroy(ctx);
    return 0;
}
