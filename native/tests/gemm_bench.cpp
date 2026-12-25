#include "mxengine/mx_abi.h"
#include "mx_abi_v2_test_helpers.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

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

static double bench_plan_ms(mx_ctx ctx, mx_plan plan, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        if (mx_plan_run(plan) != MX_STATUS_OK) return -1.0;
    }
    mx_ctx_sync(ctx);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (mx_plan_run(plan) != MX_STATUS_OK) return -1.0;
    }
    mx_ctx_sync(ctx);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

int main() {
    mx_device_info info{};
    info.struct_size = sizeof(mx_device_info);
    info.abi_version = MX_ABI_VERSION;
    if (mx_device_query(0, &info) != MX_STATUS_OK) {
        std::fprintf(stderr, "mx_device_query failed: %s\n", mx_last_error());
        return 1;
    }
    std::printf("=== MxEngine P1-1 Quantized GEMM Benchmark on %s (sm_%d%d) ===\n",
                info.device_name, info.compute_major, info.compute_minor);

    mx_ctx_options opts{};
    opts.struct_size = sizeof(mx_ctx_options);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;
    opts.vram_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    mx_ctx ctx = nullptr;
    if (mx_ctx_create(&opts, &ctx) != MX_STATUS_OK) {
        std::fprintf(stderr, "mx_ctx_create failed: %s\n", mx_last_error());
        return 1;
    }

    constexpr int N = 4096;
    constexpr int K = 4096;
    constexpr int MAX_M = 1024;

    mx_buf d_a_bf16 = nullptr, d_a_fp8 = nullptr, d_b_bf16 = nullptr, d_b_fp8 = nullptr;
    mx_buf d_b_scale_block = nullptr, d_a_scale = nullptr, d_b_scale = nullptr, d_c_bf16 = nullptr;
    mx_buf_alloc(ctx, MX_POOL_ACTIVATION, static_cast<uint64_t>(MAX_M) * K * 2, &d_a_bf16);
    mx_buf_alloc(ctx, MX_POOL_ACTIVATION, static_cast<uint64_t>(MAX_M) * K, &d_a_fp8);
    mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(N) * K * 2, &d_b_bf16);
    mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(N) * K, &d_b_fp8);
    mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(N / 128) * (K / 128) * sizeof(float), &d_b_scale_block);
    mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float), &d_a_scale);
    mx_buf_alloc(ctx, MX_POOL_WEIGHT, sizeof(float), &d_b_scale);
    mx_buf_alloc(ctx, MX_POOL_ACTIVATION, static_cast<uint64_t>(MAX_M) * N * 2, &d_c_bf16);

    std::vector<uint16_t> h_a_bf16(MAX_M * K, f32_to_bf16(0.25f));
    std::vector<uint8_t> h_a_fp8(MAX_M * K, 0x30); // FP8 E4M3 0.5
    std::vector<uint16_t> h_b_bf16(N * K, f32_to_bf16(0.5f));
    std::vector<uint8_t> h_b_fp8(N * K, 0x38); // FP8 E4M3 1.0
    std::vector<float> h_b_scale_block((N / 128) * (K / 128), 0.5f);
    float one_f = 1.0f;

    mx_buf_copy_h2d_async(ctx, d_a_bf16, h_a_bf16.data(), h_a_bf16.size() * 2, 0);
    mx_buf_copy_h2d_async(ctx, d_a_fp8, h_a_fp8.data(), h_a_fp8.size(), 0);
    mx_buf_copy_h2d_async(ctx, d_b_bf16, h_b_bf16.data(), h_b_bf16.size() * 2, 0);
    mx_buf_copy_h2d_async(ctx, d_b_fp8, h_b_fp8.data(), h_b_fp8.size(), 0);
    mx_buf_copy_h2d_async(ctx, d_b_scale_block, h_b_scale_block.data(), h_b_scale_block.size() * sizeof(float), 0);
    mx_buf_copy_h2d_async(ctx, d_a_scale, &one_f, sizeof(float), 0);
    mx_buf_copy_h2d_async(ctx, d_b_scale, &one_f, sizeof(float), 0);
    mx_ctx_sync(ctx);

    const int ms[3] = { 1, 16, 1024 };
    double m1024_bf16_tflops = 0.0;
    double m1024_fp8_tflops = 0.0;
    double m1_decode_gbps = 0.0;

    for (int m : ms) {
        // 1. cuBLASLt BF16 baseline
        mx_plan p_bf16 = nullptr;
        mx_plan_create(ctx, &p_bf16);
        mx_gemm_desc gd{};
        gd.struct_size = sizeof(gd); gd.abi_version = MX_ABI_VERSION;
        gd.m = m; gd.n = N; gd.k = K;
        gd.dtype_a = MX_DTYPE_BF16; gd.dtype_b = MX_DTYPE_BF16; gd.dtype_c = MX_DTYPE_BF16;
        gd.trans_a = 0; gd.trans_b = 1; gd.alpha = 1.0f; gd.beta = 0.0f;
        gd.a = d_a_bf16; gd.b = d_b_bf16; gd.c = d_c_bf16;
        mx_plan_add_gemm(p_bf16, &gd);
        mx_plan_compile(p_bf16, 1);
        double bf16_ms = bench_plan_ms(ctx, p_bf16, 30, 100);
        double bf16_tflops = (2.0 * m * N * K) / (bf16_ms * 1e9);
        mx_plan_destroy(p_bf16);

        // 2. Fused W8A16 Blockwise FP8 (Decode GEMV for M=1, Split-K for M=16, MMA for M=1024)
        mx_plan p_w8 = nullptr;
        mx_plan_create(ctx, &p_w8);
        mx_fused_w8a16_fp8_gemm_desc wd{};
        wd.struct_size = sizeof(wd); wd.abi_version = MX_ABI_VERSION;
        wd.m = m; wd.n = N; wd.k = K;
        wd.fp8_dtype = MX_DTYPE_FP8_E4M3; wd.scale_mode = 3;
        wd.alpha = 1.0f; wd.beta = 0.0f;
        wd.a_bf16 = d_a_bf16; wd.b_fp8 = d_b_fp8; wd.b_scale_f32 = d_b_scale_block; wd.c_bf16 = d_c_bf16;
        mx_plan_add_fused_w8a16_fp8_gemm(p_w8, &wd);
        mx_plan_compile(p_w8, 1);
        double w8_ms = bench_plan_ms(ctx, p_w8, 30, 100);
        double w8_tflops = (2.0 * m * N * K) / (w8_ms * 1e9);
        double bytes_moved = static_cast<double>(N) * K + static_cast<double>(m) * K * 2.0 + static_cast<double>(m) * N * 2.0;
        double w8_gbps = bytes_moved / (w8_ms * 1e6);

        // Verify numerical accuracy (4096 * 0.25 * 1.0 * 0.5 = 512.0)
        std::vector<uint16_t> h_out(m * N);
        mx_buf_copy_d2h_async(ctx, h_out.data(), d_c_bf16, h_out.size() * 2, 0);
        mx_ctx_sync(ctx);
        float c0 = bf16_to_f32(h_out[0]);
        float cLast = bf16_to_f32(h_out.back());
        if (std::fabs(c0 - 512.0f) > 2.0f || std::fabs(cLast - 512.0f) > 2.0f) {
            std::fprintf(stderr, "FAIL: W8A16 M=%d accuracy mismatch c0=%.2f cLast=%.2f (expected 512.0)\n", m, c0, cLast);
            return 2;
        }
        mx_plan_destroy(p_w8);

        // 3. Native cuBLASLt FP8xFP8 Tensor Core (for M >= 16)
        double fp8_ms = 0.0, fp8_tflops = 0.0;
        if (m >= 16) {
            mx_plan p_fp8 = nullptr;
            mx_plan_create(ctx, &p_fp8);
            mx_fp8_gemm_desc fd{};
            fd.struct_size = sizeof(fd); fd.abi_version = MX_ABI_VERSION;
            fd.m = m; fd.n = N; fd.k = K;
            fd.dtype_a = MX_DTYPE_FP8_E4M3; fd.dtype_b = MX_DTYPE_FP8_E4M3; fd.dtype_c = MX_DTYPE_BF16;
            fd.alpha = 1.0f; fd.beta = 0.0f; fd.fast_accum = 1;
            fd.a = d_a_fp8; fd.b = d_b_fp8; fd.c = d_c_bf16;
            fd.a_scale_f32 = d_a_scale; fd.b_scale_f32 = d_b_scale;
            mx_plan_add_fp8_gemm(p_fp8, &fd);
            mx_plan_compile(p_fp8, 1);
            fp8_ms = bench_plan_ms(ctx, p_fp8, 30, 100);
            fp8_tflops = (2.0 * m * N * K) / (fp8_ms * 1e9);
            mx_plan_destroy(p_fp8);
        }

        if (m == 1) m1_decode_gbps = w8_gbps;
        if (m == 1024) {
            m1024_bf16_tflops = bf16_tflops;
            m1024_fp8_tflops = fp8_tflops;
        }

        std::printf("M=%4d N=%d K=%d | cuBLASLt BF16: %6.3f ms (%6.2f TFLOPS) | W8A16 FP8: %6.3f ms (%6.2f TFLOPS, %6.1f GB/s) | Native FP8 TC: %6.3f ms (%6.2f TFLOPS)\n",
                    m, N, K, bf16_ms, bf16_tflops, w8_ms, w8_tflops, w8_gbps, fp8_ms, fp8_tflops);
    }

    // Cold-L2 M=1 Decode DRAM bandwidth verification (cycles across 8 x 16 MiB = 128 MiB > RTX 4090 72 MiB L2!)
    constexpr int RING_SLOTS = 8;
    std::vector<mx_buf> ring_b(RING_SLOTS, nullptr);
    mx_plan p_cold = nullptr;
    mx_plan_create(ctx, &p_cold);
    for (int s = 0; s < RING_SLOTS; ++s) {
        mx_buf_alloc(ctx, MX_POOL_WEIGHT, static_cast<uint64_t>(N) * K, &ring_b[s]);
        mx_buf_copy_h2d_async(ctx, ring_b[s], h_b_fp8.data(), h_b_fp8.size(), 0);
        mx_fused_w8a16_fp8_gemm_desc wd{};
        wd.struct_size = sizeof(wd); wd.abi_version = MX_ABI_VERSION;
        wd.m = 1; wd.n = N; wd.k = K;
        wd.fp8_dtype = MX_DTYPE_FP8_E4M3; wd.scale_mode = 3;
        wd.alpha = 1.0f; wd.beta = 0.0f;
        wd.a_bf16 = d_a_bf16; wd.b_fp8 = ring_b[s]; wd.b_scale_f32 = d_b_scale_block; wd.c_bf16 = d_c_bf16;
        mx_plan_add_fused_w8a16_fp8_gemm(p_cold, &wd);
    }
    mx_ctx_sync(ctx);
    mx_plan_compile(p_cold, 1);
    double cold_ring_ms = bench_plan_ms(ctx, p_cold, 10, 50);
    double cold_single_ms = cold_ring_ms / static_cast<double>(RING_SLOTS);
    double cold_bytes = static_cast<double>(N) * K + static_cast<double>(K) * 2.0 + static_cast<double>(N) * 2.0;
    double m1_cold_gbps = cold_bytes / (cold_single_ms * 1e6);
    mx_plan_destroy(p_cold);
    for (int s = 0; s < RING_SLOTS; ++s) mx_buf_free(ctx, ring_b[s]);

    double speedup = m1024_bf16_tflops > 0.0 ? (m1024_fp8_tflops / m1024_bf16_tflops) : 0.0;
    double bw_util_pct = (m1_cold_gbps / 1008.0) * 100.0; // RTX 4090 theoretical 1008 GB/s DRAM (cold L2!)
    std::printf("\n=== P1-1 Hard Acceptance Gates Summary ===\n");
    std::printf("M=1024 Native FP8 TC / BF16 speedup       : %.2fx (gate >= 1.30x) -> %s\n", speedup, speedup >= 1.30 ? "PASS" : "FAIL");
    std::printf("M=1    Decode W8A16 (warm L2)             : %.1f GB/s\n", m1_decode_gbps);
    std::printf("M=1    Decode W8A16 DRAM BW (cold 128MiB) : %.1f GB/s (%.1f%% of 1008 GB/s; gate >= 65.0%%) -> %s\n",
                m1_cold_gbps, bw_util_pct, bw_util_pct >= 65.0 ? "PASS" : "FAIL");

    mx_buf_free(ctx, d_a_bf16); mx_buf_free(ctx, d_a_fp8);
    mx_buf_free(ctx, d_b_bf16); mx_buf_free(ctx, d_b_fp8);
    mx_buf_free(ctx, d_b_scale_block); mx_buf_free(ctx, d_a_scale);
    mx_buf_free(ctx, d_b_scale); mx_buf_free(ctx, d_c_bf16);
    mx_ctx_destroy(ctx);

    return (speedup >= 1.30 && bw_util_pct >= 65.0) ? 0 : 3;
}
