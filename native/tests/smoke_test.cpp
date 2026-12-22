#include "mxengine/mx_abi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int fail(const char* msg, mx_status st) {
    std::fprintf(stderr, "FAIL: %s (status=%d, err=%s)\n", msg, static_cast<int>(st), mx_last_error());
    return 1;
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

    mx_ctx_destroy(ctx);
    return 0;
}
