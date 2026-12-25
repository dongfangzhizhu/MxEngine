// Audit P1-1: Reproducible 17-case randomized quantized GEMM numerical accuracy gate.
//
// Drives the public C ABI v2 (mx_plan_add_linear via mx_abi_v2_test_helpers.hpp)
// and compares every output element against an FP32 CPU reference that reproduces
// the exact quantized weight decode semantics of fused_quant_gemm.cu:
//   - W8A16 FP8 E4M3/E5M2 with scale_mode 0/1/2/3 (scalar / per-row / 128x128 blockwise)
//   - W4A16 AWQ/GPTQ INT4 with group_size 16/32/64/128, qzeros (zeros/nozeros), tail-K
//   - FP8xFP8 E4M3/E5M2 combinations via cuBLASLt FP8 Tensor Core or fused fallback
//
// Deterministic xorshift64 PRNG (fixed per-case seeds) => zero nondeterminism.
// Registered in CTest as `mxengine_quant_gemm_accuracy_test`.
#include "mxengine/mx_abi.h"
#include "mx_abi_v2_test_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    // [0, 1)
    float uniform() { return static_cast<float>(next() >> 11) * (1.0f / 9007199254740992.0f); }
};

uint64_t case_seed(int idx) {
    return 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(idx + 1) * 0xBF58476D1CE4E5B9ULL);
}

// OCP FP8 decode, matching fused_quant_gemm.cu (NaN/Inf encodings map to 0).
float decode_fp8(uint8_t bits, bool e5m2) {
    const uint32_t sign = (bits & 0x80u) ? 1u : 0u;
    const float sgn = sign ? -1.0f : 1.0f;
    if (e5m2) {
        const uint32_t exp = (bits >> 2) & 0x1Fu;
        const uint32_t mant = bits & 0x3u;
        if (exp == 31u) return 0.0f;
        if (exp == 0u) return sgn * (static_cast<float>(mant) * 1.52587890625e-5f); // mant * 2^-16
        return sgn * (1.0f + static_cast<float>(mant) * 0.25f) * std::ldexp(1.0f, static_cast<int>(exp) - 15);
    }
    const uint32_t abs_b = bits & 0x7Fu;
    const uint32_t exp = abs_b >> 3;
    const uint32_t mant = abs_b & 0x7u;
    if (abs_b == 0x7Fu) return 0.0f;
    if (exp == 0u) return sgn * (static_cast<float>(mant) * 0.001953125f); // mant * 2^-9
    return sgn * (1.0f + static_cast<float>(mant) * 0.125f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
}

// All finite FP8 encodings with |value| <= 4.0; uniform sampling exercises
// normal + subnormal values while keeping accumulator magnitudes bounded.
std::vector<uint8_t> fp8_codebook(bool e5m2) {
    std::vector<uint8_t> codes;
    for (int b = 0; b < 256; ++b) {
        const uint8_t bits = static_cast<uint8_t>(b);
        const bool nonfinite = e5m2 ? (((bits >> 2) & 0x1Fu) == 31u) : ((bits & 0x7Fu) == 0x7Fu);
        if (!nonfinite && std::fabs(decode_fp8(bits, e5m2)) <= 4.0f) codes.push_back(bits);
    }
    return codes;
}

uint8_t rand_fp8(Rng& rng, const std::vector<uint8_t>& cb) {
    return cb[static_cast<size_t>(rng.next() % cb.size())];
}

uint32_t pack_int4_word(const uint32_t* nibbles8, int format) {
    uint32_t w = 0;
    for (int l = 0; l < 8; ++l) {
        const uint32_t shift = (format == 0) ? (((static_cast<uint32_t>(l) & 1u) << 4) |
                                                ((static_cast<uint32_t>(l) & 6u) << 1))
                                             : (static_cast<uint32_t>(l) << 2);
        w |= (nibbles8[l] & 0xFu) << shift;
    }
    return w;
}

uint32_t pack_zp_word(const uint32_t* z8, int format) {
    return pack_int4_word(z8, format);
}

uint32_t unpack_zp_nibble(uint32_t word, int lane, int format) {
    const uint32_t l = static_cast<uint32_t>(lane & 7);
    const uint32_t shift = (format == 0) ? (((l & 1u) << 4) | ((l & 6u) << 1)) : (l << 2);
    return (word >> shift) & 0xFu;
}

struct CtxGuard {
    mx_ctx ctx = nullptr;
    std::vector<mx_buf> bufs;

    ~CtxGuard() {
        for (mx_buf b : bufs) mx_buf_free(ctx, b);
        if (ctx != nullptr) mx_ctx_destroy(ctx);
    }

    mx_status alloc(int32_t pool, uint64_t bytes, mx_buf& out) {
        const mx_status st = mx_buf_alloc(ctx, pool, bytes > 0 ? bytes : 1ULL, &out);
        if (st == MX_STATUS_OK) bufs.push_back(out);
        return st;
    }
    mx_status release_all() {
        mx_status first = MX_STATUS_OK;
        for (mx_buf b : bufs) {
            const mx_status st = mx_buf_free(ctx, b);
            if (st != MX_STATUS_OK && first == MX_STATUS_OK) first = st;
        }
        bufs.clear();
        return first;
    }
};

mx_status create_ctx(CtxGuard& g) {
    mx_ctx_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;
    opts.vram_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    return mx_ctx_create(&opts, &g.ctx);
}

#define CHECK_OK(call, label) do { \
    const mx_status _st = (call); \
    if (_st != MX_STATUS_OK) { \
        std::printf("ABI ERROR [%s]: status=%d err=%s\n", (label), static_cast<int>(_st), mx_last_error()); \
        return 1; \
    } \
} while (0)

int compare_and_report(const char* name, int m, int n, int k,
                       const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    double max_abs = 0.0, max_rel = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    bool tol_ok = true;
    const size_t count = got.size();
    for (size_t i = 0; i < count; ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = ref[i];
        const double e = std::fabs(g - r);
        max_abs = std::max(max_abs, e);
        if (std::fabs(r) > 1e-6) max_rel = std::max(max_rel, e / std::fabs(r));
        if (e > 0.05 + 0.02 * std::fabs(r)) tol_ok = false;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double cos = (ng > 0.0 && nr > 0.0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : 1.0;
    const bool ok = tol_ok && (cos >= 0.999);
    std::printf("%-46s %3dx%3dx%3d | max_abs=%9.6f max_rel=%8.5f cos=%8.6f -> %s\n",
                name, m, n, k, max_abs, max_rel, cos, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ----------------------------------------------------------------------------
// Family 1: W8A16 FP8 (BF16 activation x FP8 weight)
// ----------------------------------------------------------------------------
int run_w8a16(int idx, const char* name, int m, int n, int k,
              bool e5m2, int scale_mode) {
    Rng rng(case_seed(idx));
    const auto cb = fp8_codebook(e5m2);
    const size_t a_elems = static_cast<size_t>(m) * k;
    const size_t b_elems = static_cast<size_t>(n) * k;
    const size_t c_elems = static_cast<size_t>(m) * n;

    std::vector<uint16_t> h_a(a_elems);
    std::vector<uint8_t> h_b(b_elems);
    for (size_t i = 0; i < a_elems; ++i) h_a[i] = f32_to_bf16(rng.uniform() * 2.0f - 1.0f);
    for (size_t i = 0; i < b_elems; ++i) h_b[i] = rand_fp8(rng, cb);

    const int n_blocks = (n + 127) / 128;
    const int k_blocks = (k + 127) / 128;
    std::vector<float> h_scale;
    if (scale_mode == 1) {
        h_scale = { 0.5f };
    } else if (scale_mode == 2) {
        h_scale.resize(n);
        for (int j = 0; j < n; ++j) h_scale[j] = ((j % 5) + 1) * 0.25f;
    } else if (scale_mode == 3) {
        h_scale.resize(static_cast<size_t>(n_blocks) * k_blocks);
        for (int i = 0; i < n_blocks * k_blocks; ++i) h_scale[i] = ((i % 4) + 1) * 0.25f;
    }

    CtxGuard g;
    CHECK_OK(create_ctx(g), "ctx_create");
    mx_buf d_a = nullptr, d_b = nullptr, d_sc = nullptr, d_c = nullptr;
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, a_elems * 2, d_a), "alloc a");
    CHECK_OK(g.alloc(MX_POOL_WEIGHT, b_elems, d_b), "alloc b");
    if (!h_scale.empty()) CHECK_OK(g.alloc(MX_POOL_WEIGHT, h_scale.size() * sizeof(float), d_sc), "alloc scale");
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, c_elems * 2, d_c), "alloc c");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_a, h_a.data(), a_elems * 2, 0), "copy a");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_b, h_b.data(), b_elems, 0), "copy b");
    if (!h_scale.empty())
        CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_sc, h_scale.data(), h_scale.size() * sizeof(float), 0), "copy scale");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync h2d");

    mx_plan plan = nullptr;
    CHECK_OK(mx_plan_create(g.ctx, &plan), "plan_create");
    mx_fused_w8a16_fp8_gemm_desc wd{};
    wd.struct_size = sizeof(wd);
    wd.abi_version = MX_ABI_VERSION;
    wd.fp8_dtype = e5m2 ? MX_DTYPE_FP8_E5M2 : MX_DTYPE_FP8_E4M3;
    wd.scale_mode = scale_mode;
    wd.m = m; wd.n = n; wd.k = k;
    wd.alpha = 1.0f; wd.beta = 0.0f;
    wd.a_bf16 = d_a; wd.b_fp8 = d_b;
    wd.b_scale_f32 = d_sc; wd.c_bf16 = d_c;
    CHECK_OK(mx_plan_add_fused_w8a16_fp8_gemm(plan, &wd), "add_fused_w8a16_fp8_gemm");
    CHECK_OK(mx_plan_compile(plan, 0), "plan_compile");
    CHECK_OK(mx_plan_run(plan), "plan_run");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync run");

    std::vector<uint16_t> h_c(c_elems);
    CHECK_OK(mx_buf_copy_d2h_async(g.ctx, h_c.data(), d_c, c_elems * 2, 0), "copy d2h");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync d2h");

    // FP32 CPU reference (BF16-rounded A and exact FP8 weights/scales)
    std::vector<double> ref(c_elems, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            const uint8_t* b_row = h_b.data() + static_cast<size_t>(j) * k;
            const uint16_t* a_row = h_a.data() + static_cast<size_t>(i) * k;
            for (int p = 0; p < k; ++p) {
                float sc = 1.0f;
                if (scale_mode == 1) sc = h_scale[0];
                else if (scale_mode == 2) sc = h_scale[j];
                else if (scale_mode == 3) sc = h_scale[(j >> 7) * k_blocks + (p >> 7)];
                const double w = decode_fp8(b_row[p], e5m2) * static_cast<double>(sc);
                acc += static_cast<double>(bf16_to_f32(a_row[p])) * w;
            }
            ref[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    const int rc = compare_and_report(name, m, n, k, h_c, ref);
    CHECK_OK(mx_plan_destroy(plan), "plan_destroy");
    CHECK_OK(g.release_all(), "buf_free");
    mx_ctx to_destroy = g.ctx;
    g.ctx = nullptr;
    CHECK_OK(mx_ctx_destroy(to_destroy), "ctx_destroy");
    return rc;
}

// ----------------------------------------------------------------------------
// Family 2: W4A16 AWQ / GPTQ INT4
// ----------------------------------------------------------------------------
int run_w4a16(int idx, const char* name, int m, int n, int k,
              int format, int group_size, bool with_zeros) {
    Rng rng(case_seed(idx));
    const size_t a_elems = static_cast<size_t>(m) * k;
    const size_t k_words = static_cast<size_t>(k) / 8;
    const size_t qw_elems = static_cast<size_t>(n) * k_words;
    const int num_groups = (k + group_size - 1) / group_size;
    const size_t z_words = (static_cast<size_t>(num_groups) + 7) / 8;
    const size_t sc_elems = static_cast<size_t>(n) * num_groups;
    const size_t c_elems = static_cast<size_t>(m) * n;

    std::vector<uint16_t> h_a(a_elems);
    for (size_t i = 0; i < a_elems; ++i) h_a[i] = f32_to_bf16(rng.uniform() * 2.0f - 1.0f);

    // Quantized weight matrix: nibble = zp + q, dequant = (nibble - zp) * scale.
    std::vector<uint32_t> h_qw(qw_elems, 0);
    std::vector<uint16_t> h_sc(sc_elems);
    std::vector<uint32_t> h_qz(with_zeros ? static_cast<size_t>(n) * z_words : 1, 0);

    for (int j = 0; j < n; ++j) {
        for (int grp = 0; grp < num_groups; ++grp) {
            const float sc = static_cast<float>(((j + grp) % 4) + 1) * 0.0625f; // k/16, exact in BF16
            h_sc[static_cast<size_t>(j) * num_groups + grp] = f32_to_bf16(sc);
        }
        // Zero points chosen in [2, 13] so nibble = zp + q stays in [0, 15].
        uint32_t zp_groups[64];
        for (int grp = 0; grp < num_groups; ++grp) {
            zp_groups[grp] = 2u + static_cast<uint32_t>(rng.next() % 12u);
        }
        if (with_zeros) {
            for (size_t w = 0; w < z_words; ++w) {
                uint32_t z8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (int e = 0; e < 8; ++e) {
                    const int grp = static_cast<int>(w) * 8 + e;
                    if (grp < num_groups) {
                        const uint32_t stored = (format == 1) ? ((zp_groups[grp] - 1u) & 0xFu) : (zp_groups[grp] & 0xFu);
                        z8[e] = stored;
                    }
                }
                h_qz[static_cast<size_t>(j) * z_words + w] = pack_zp_word(z8, format);
            }
        }
        for (size_t w = 0; w < k_words; ++w) {
            uint32_t nib[8];
            for (int e = 0; e < 8; ++e) {
                const int p = static_cast<int>(w) * 8 + e;
                const int grp = std::min(p / group_size, num_groups - 1);
                const uint32_t zp = with_zeros ? zp_groups[grp] : 8u;
                const uint32_t q = static_cast<uint32_t>(rng.next() % 16u);
                // Clamp to [0, 15] around zp.
                const int32_t delta = static_cast<int32_t>(q) - 8;
                nib[e] = static_cast<uint32_t>(std::max(0, std::min(15, static_cast<int>(zp) + delta)));
            }
            h_qw[static_cast<size_t>(j) * k_words + w] = pack_int4_word(nib, format);
        }
    }

    CtxGuard g;
    CHECK_OK(create_ctx(g), "ctx_create");
    mx_buf d_a = nullptr, d_qw = nullptr, d_sc = nullptr, d_qz = nullptr, d_c = nullptr;
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, a_elems * 2, d_a), "alloc a");
    CHECK_OK(g.alloc(MX_POOL_WEIGHT, qw_elems * sizeof(uint32_t), d_qw), "alloc qweight");
    CHECK_OK(g.alloc(MX_POOL_WEIGHT, sc_elems * 2, d_sc), "alloc scales");
    if (with_zeros) CHECK_OK(g.alloc(MX_POOL_WEIGHT, h_qz.size() * sizeof(uint32_t), d_qz), "alloc qzeros");
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, c_elems * 2, d_c), "alloc c");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_a, h_a.data(), a_elems * 2, 0), "copy a");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_qw, h_qw.data(), qw_elems * sizeof(uint32_t), 0), "copy qweight");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_sc, h_sc.data(), sc_elems * 2, 0), "copy scales");
    if (with_zeros)
        CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_qz, h_qz.data(), h_qz.size() * sizeof(uint32_t), 0), "copy qzeros");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync h2d");

    mx_plan plan = nullptr;
    CHECK_OK(mx_plan_create(g.ctx, &plan), "plan_create");
    mx_w4a16_gemm_desc wd{};
    wd.struct_size = sizeof(wd);
    wd.abi_version = MX_ABI_VERSION;
    wd.format = format;
    wd.group_size = group_size;
    wd.m = m; wd.n = n; wd.k = k;
    wd.a_bf16 = d_a; wd.qweight_u32 = d_qw;
    wd.scales_bf16 = d_sc; wd.qzeros_u32 = d_qz; wd.c_bf16 = d_c;
    CHECK_OK(mx_plan_add_w4a16_gemm(plan, &wd), "add_w4a16_gemm");
    CHECK_OK(mx_plan_compile(plan, 0), "plan_compile");
    CHECK_OK(mx_plan_run(plan), "plan_run");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync run");

    std::vector<uint16_t> h_c(c_elems);
    CHECK_OK(mx_buf_copy_d2h_async(g.ctx, h_c.data(), d_c, c_elems * 2, 0), "copy d2h");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync d2h");

    std::vector<double> ref(c_elems, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                const int grp = std::min(p / group_size, num_groups - 1);
                const float sc = bf16_to_f32(h_sc[static_cast<size_t>(j) * num_groups + grp]);
                uint32_t zp = 8u;
                if (with_zeros) {
                    const uint32_t zw = h_qz[static_cast<size_t>(j) * z_words + (grp >> 3)];
                    zp = unpack_zp_nibble(zw, grp & 7, format);
                    if (format == 1) zp += 1u;
                }
                const uint32_t word = h_qw[static_cast<size_t>(j) * k_words + (p >> 3)];
                const uint32_t l = static_cast<uint32_t>(p & 7);
                const uint32_t shift = (format == 0) ? (((l & 1u) << 4) | ((l & 6u) << 1)) : (l << 2);
                const float nib = static_cast<float>((word >> shift) & 0xFu);
                // Kernel uses fmaf(nib, sc, -zp*sc) then BF16 rounding for B.
                const double w = static_cast<double>(round_bf16(std::fma(nib, sc, -static_cast<float>(zp) * sc)));
                acc += static_cast<double>(bf16_to_f32(h_a[static_cast<size_t>(i) * k + p])) * w;
            }
            ref[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    const int rc = compare_and_report(name, m, n, k, h_c, ref);
    CHECK_OK(mx_plan_destroy(plan), "plan_destroy");
    CHECK_OK(g.release_all(), "buf_free");
    mx_ctx to_destroy = g.ctx;
    g.ctx = nullptr;
    CHECK_OK(mx_ctx_destroy(to_destroy), "ctx_destroy");
    return rc;
}

// ----------------------------------------------------------------------------
// Family 3: FP8 x FP8 (cuBLASLt native FP8 TC or fused FP8 fallback)
// ----------------------------------------------------------------------------
int run_fp8_fp8(int idx, const char* name, int m, int n, int k,
                bool a_e5m2, bool b_e5m2, float a_scale, float b_scale) {
    Rng rng(case_seed(idx));
    const auto cb_a = fp8_codebook(a_e5m2);
    const auto cb_b = fp8_codebook(b_e5m2);
    const size_t a_elems = static_cast<size_t>(m) * k;
    const size_t b_elems = static_cast<size_t>(n) * k;
    const size_t c_elems = static_cast<size_t>(m) * n;

    std::vector<uint8_t> h_a(a_elems), h_b(b_elems);
    for (size_t i = 0; i < a_elems; ++i) h_a[i] = rand_fp8(rng, cb_a);
    for (size_t i = 0; i < b_elems; ++i) h_b[i] = rand_fp8(rng, cb_b);

    CtxGuard g;
    CHECK_OK(create_ctx(g), "ctx_create");
    mx_buf d_a = nullptr, d_b = nullptr, d_c = nullptr, d_sa = nullptr, d_sb = nullptr;
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, a_elems, d_a), "alloc a");
    CHECK_OK(g.alloc(MX_POOL_WEIGHT, b_elems, d_b), "alloc b");
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, c_elems * 2, d_c), "alloc c");
    CHECK_OK(g.alloc(MX_POOL_ACTIVATION, sizeof(float), d_sa), "alloc a_scale");
    CHECK_OK(g.alloc(MX_POOL_WEIGHT, sizeof(float), d_sb), "alloc b_scale");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_a, h_a.data(), a_elems, 0), "copy a");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_b, h_b.data(), b_elems, 0), "copy b");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_sa, &a_scale, sizeof(float), 0), "copy a_scale");
    CHECK_OK(mx_buf_copy_h2d_async(g.ctx, d_sb, &b_scale, sizeof(float), 0), "copy b_scale");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync h2d");

    mx_plan plan = nullptr;
    CHECK_OK(mx_plan_create(g.ctx, &plan), "plan_create");
    mx_fp8_gemm_desc fd{};
    fd.struct_size = sizeof(fd);
    fd.abi_version = MX_ABI_VERSION;
    fd.dtype_a = a_e5m2 ? MX_DTYPE_FP8_E5M2 : MX_DTYPE_FP8_E4M3;
    fd.dtype_b = b_e5m2 ? MX_DTYPE_FP8_E5M2 : MX_DTYPE_FP8_E4M3;
    fd.dtype_c = MX_DTYPE_BF16;
    fd.m = m; fd.n = n; fd.k = k;
    fd.alpha = 1.0f; fd.beta = 0.0f; fd.fast_accum = 0;
    fd.a = d_a; fd.b = d_b; fd.c = d_c;
    fd.a_scale_f32 = d_sa; fd.b_scale_f32 = d_sb;
    CHECK_OK(mx_plan_add_fp8_gemm(plan, &fd), "add_fp8_gemm");
    CHECK_OK(mx_plan_compile(plan, 0), "plan_compile");
    CHECK_OK(mx_plan_run(plan), "plan_run");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync run");

    std::vector<uint16_t> h_c(c_elems);
    CHECK_OK(mx_buf_copy_d2h_async(g.ctx, h_c.data(), d_c, c_elems * 2, 0), "copy d2h");
    CHECK_OK(mx_ctx_sync(g.ctx), "sync d2h");

    std::vector<double> ref(c_elems, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            const uint8_t* a_row = h_a.data() + static_cast<size_t>(i) * k;
            const uint8_t* b_row = h_b.data() + static_cast<size_t>(j) * k;
            for (int p = 0; p < k; ++p) {
                acc += static_cast<double>(decode_fp8(a_row[p], a_e5m2)) *
                       static_cast<double>(decode_fp8(b_row[p], b_e5m2));
            }
            ref[static_cast<size_t>(i) * n + j] = acc * static_cast<double>(a_scale) * static_cast<double>(b_scale);
        }
    }
    const int rc = compare_and_report(name, m, n, k, h_c, ref);
    CHECK_OK(mx_plan_destroy(plan), "plan_destroy");
    CHECK_OK(g.release_all(), "buf_free");
    mx_ctx to_destroy = g.ctx;
    g.ctx = nullptr;
    CHECK_OK(mx_ctx_destroy(to_destroy), "ctx_destroy");
    return rc;
}

struct Case {
    int (*fn)();
};

} // namespace

int main() {
    mx_device_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MX_ABI_VERSION;
    CHECK_OK(mx_device_query(0, &info), "mx_device_query");
    std::printf("=== MxEngine P1-1 Quantized GEMM 17-Case Accuracy Gate on %s (sm_%d%d) ===\n",
                info.device_name, info.compute_major, info.compute_minor);

    // 8 W8A16 + 6 W4A16 + 3 FP8xFP8 = 17 deterministic cases.
    const Case cases[17] = {
        // W8A16: E4M3/E5M2 x scalar/per-row/blockwise, GEMV / split-K / MMA paths
        { []() { return run_w8a16(0,  "W8A16_E4M3_Scalar_M1x64x256_GEMV",       1,  64, 256, false, 1); } },
        { []() { return run_w8a16(1,  "W8A16_E5M2_PerRow_M3x96x192_GEMV",       3,  96, 192, true,  2); } },
        { []() { return run_w8a16(2,  "W8A16_E4M3_Blockwise_M2x260x256_GEMV",   2, 260, 256, false, 3); } },
        { []() { return run_w8a16(3,  "W8A16_E4M3_Blockwise_M17x19x32_MMA",    17,  19,  32, false, 3); } },
        // K=300 is not a multiple of SPLIT_K*BK=128: regression for the CTA __syncthreads()
        // barrier race fixed in fused_w8a16_fp8_small_m_splitk_kernel (Batch 14).
        { []() { return run_w8a16(4,  "W8A16_E5M2_Scalar_M8x48x300_SplitK",     8,  48, 300, true,  1); } },
        { []() { return run_w8a16(5,  "W8A16_E4M3_PerRow_M130x260x300_MMA",   130, 260, 300, false, 2); } },
        { []() { return run_w8a16(6,  "W8A16_E5M2_Blockwise_M130x260x300_MMA",130, 260, 300, true,  3); } },
        // W4A16: AWQ/GPTQ x group_size 16/32/64/128 x zeros/nozeros x tail-K
        { []() { return run_w4a16(7,  "W4A16_AWQ_G32_NoZeros_M1x64x128",        1,  64, 128, 0, 32, false); } },
        { []() { return run_w4a16(8,  "W4A16_AWQ_G64_Zeros_M3x96x256",          3,  96, 256, 0, 64, true); } },
        { []() { return run_w4a16(9,  "W4A16_GPTQ_G128_NoZeros_M17x19x256",    17,  19, 256, 1, 128, false); } },
        { []() { return run_w4a16(10, "W4A16_GPTQ_G32_Zeros_M130x260x296",    130, 260, 296, 1, 32, true); } },
        { []() { return run_w4a16(11, "W4A16_AWQ_G16_Zeros_M33x65x144",        33,  65, 144, 0, 16, true); } },
        { []() { return run_w4a16(12, "W4A16_GPTQ_G64_NoZeros_TailK_296",     130, 260, 296, 1, 64, false); } },
        // FP8xFP8: E4M3xE4M3, E5M2xE5M2, E5M2xE4M3 (native TC + fused fallback)
        { []() { return run_fp8_fp8(13, "FP8xE4M3xE4M3_M64x80x128_TC",         64,  80, 128, false, false, 0.5f, 1.25f); } },
        { []() { return run_fp8_fp8(14, "FP8xE5M2xE5M2_M17x19x300_Fallback",   17,  19, 300, true,  true,  0.75f, 0.5f); } },
        { []() { return run_fp8_fp8(15, "FP8xE5M2xE4M3_M32x64x256_TC",         32,  64, 256, true,  false, 1.25f, 0.5f); } },
        // Blockwise split-K tail: K=300 leaves empty K-slices whose scale indexing must stay in
        // bounds (Batch 14 guard in fused_w8a16_fp8_small_m_splitk_kernel).
        { []() { return run_w8a16(16, "W8A16_E4M3_Blockwise_M8x48x300_SplitK",   8,  48, 300, false, 3); } },
    };

    int failed = 0;
    for (int i = 0; i < 17; ++i) {
        if (cases[i].fn() != 0) ++failed;
    }
    std::printf("QUANT_GEMM_ACCURACY_TEST: %d/17 PASSED, %d FAILED\n", 17 - failed, failed);

    return failed == 0 ? 0 : 1;
}
