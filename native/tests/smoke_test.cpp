#include "mxengine/mx_abi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int fail(const char* msg, mx_status st) {
    std::fprintf(stderr, "FAIL: %s (status=%d, err=%s)\n", msg, static_cast<int>(st), mx_last_error());
    return 1;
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
    mx_ctx_destroy(ctx);
    return 0;
}
