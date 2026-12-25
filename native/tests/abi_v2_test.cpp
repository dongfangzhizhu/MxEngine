// Audit P1-2 (L0 C ABI v2, MX_ABI_VERSION 0.10): contract test for the 11 typed op-family
// entry points — built-in primitive value checks through the typed families, plus negative paths
// (family/payload ABI mismatch, unknown variant, quant.kind/variant conflict, quant.segment_id
// mismatch, compiled-plan rejection, reserved "mx." namespace on custom ops).
// Included in native CI via ctest as `mxengine_abi_v2_test`.
#include "mxengine/mx_abi.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s (st=%d err=%s)\n", msg, (int)st, mx_last_error()); ++g_fails; } } while (0)

int main() {
    mx_status st = MX_STATUS_OK;
    mx_ctx_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;
    opts.vram_budget_bytes = 128ULL * 1024ULL * 1024ULL;
    mx_ctx ctx = nullptr;
    st = mx_ctx_create(&opts, &ctx);
    if (st != MX_STATUS_OK || ctx == nullptr) {
        std::printf("ctx create failed %d %s\n", (int)st, mx_last_error());
        return 2;
    }

    // 1) Layout family -> built-in transpose_2d (typed path, no CustomOpRegistry)
    {
        const int rows = 2, cols = 3;
        std::vector<float> h_in = { 1, 2, 3, 4, 5, 6 };
        std::vector<float> h_out(rows * cols, 0.0f);
        mx_buf d_in = nullptr, d_out = nullptr;
        st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * rows * cols, &d_in);
        CHECK(st == MX_STATUS_OK, "alloc in");
        st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * rows * cols, &d_out);
        CHECK(st == MX_STATUS_OK, "alloc out");
        st = mx_buf_copy_h2d_async(ctx, d_in, h_in.data(), sizeof(float) * rows * cols, 0);
        mx_ctx_sync(ctx);

        mx_layout_desc ld{};
        ld.struct_size = sizeof(ld);
        ld.abi_version = MX_ABI_VERSION;
        ld.variant = MX_LAYOUT_TRANSPOSE_2D;
        ld.segment_id = 0;
        ld.u.transpose_2d.struct_size = sizeof(ld.u.transpose_2d);
        ld.u.transpose_2d.abi_version = MX_ABI_VERSION;
        ld.u.transpose_2d.in_dtype = MX_DTYPE_F32;
        ld.u.transpose_2d.out_dtype = MX_DTYPE_F32;
        ld.u.transpose_2d.rows = rows;
        ld.u.transpose_2d.cols = cols;
        ld.u.transpose_2d.x = d_in;
        ld.u.transpose_2d.out = d_out;

        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        st = mx_plan_add_layout(plan, &ld);
        CHECK(st == MX_STATUS_OK, "add_layout transpose_2d");
        if (st == MX_STATUS_OK) {
            st = mx_plan_compile(plan, 0);
            CHECK(st == MX_STATUS_OK, "compile transpose");
            st = mx_plan_run(plan);
            CHECK(st == MX_STATUS_OK, "run transpose");
            mx_ctx_sync(ctx);
            st = mx_buf_copy_d2h_async(ctx, h_out.data(), d_out, sizeof(float) * rows * cols, 0);
            mx_ctx_sync(ctx);
            bool ok = true;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    if (std::fabs(h_out[c * rows + r] - h_in[r * cols + c]) > 1e-6f) ok = false;
                }
            }
            if (!ok) {
                std::printf("transpose out:");
                for (float v : h_out) std::printf(" %g", v);
                std::printf("\n");
            }
            CHECK(ok, "transpose_2d values");
        }
        mx_plan_destroy(plan);
        mx_buf_free(ctx, d_in);
        mx_buf_free(ctx, d_out);
    }

    // 2) Activation family -> built-in quick_gelu (mx_elem_unary_desc payload)
    {
        const int n = 8;
        std::vector<float> h_in(n);
        for (int i = 0; i < n; ++i) h_in[i] = -1.0f + 0.25f * i;
        std::vector<float> h_out(n, 0.0f);
        mx_buf d_in = nullptr, d_out = nullptr;
        st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * n, &d_in);
        st = mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * n, &d_out);
        st = mx_buf_copy_h2d_async(ctx, d_in, h_in.data(), sizeof(float) * n, 0);
        mx_ctx_sync(ctx);

        mx_activation_desc ad{};
        ad.struct_size = sizeof(ad);
        ad.abi_version = MX_ABI_VERSION;
        ad.variant = MX_ACTIVATION_QUICK_GELU;
        ad.u.unary.struct_size = sizeof(ad.u.unary);
        ad.u.unary.abi_version = MX_ABI_VERSION;
        ad.u.unary.dtype = MX_DTYPE_F32;
        ad.u.unary.count = n;
        ad.u.unary.x = d_in;
        ad.u.unary.out = d_out;

        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        st = mx_plan_add_activation(plan, &ad);
        CHECK(st == MX_STATUS_OK, "add_activation quick_gelu");
        if (st == MX_STATUS_OK) {
            st = mx_plan_compile(plan, 0);
            CHECK(st == MX_STATUS_OK, "compile qg");
            st = mx_plan_run(plan);
            CHECK(st == MX_STATUS_OK, "run qg");
            mx_ctx_sync(ctx);
            st = mx_buf_copy_d2h_async(ctx, h_out.data(), d_out, sizeof(float) * n, 0);
            mx_ctx_sync(ctx);
            bool ok = true;
            for (int i = 0; i < n; ++i) {
                const float ref = h_in[i] / (1.0f + std::exp(-1.702f * h_in[i]));
                if (std::fabs(h_out[i] - ref) > 1e-5f) ok = false;
            }
            CHECK(ok, "quick_gelu values");
        }
        mx_plan_destroy(plan);
        mx_buf_free(ctx, d_in);
        mx_buf_free(ctx, d_out);
    }

    // 3) Binary family -> elem_binary_nd (3 buffers)
    {
        const int n = 4;
        std::vector<float> ha(n, 1.0f), hb(n, 2.0f), hc(n, 0.0f);
        mx_buf da = nullptr, db = nullptr, dc = nullptr;
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * n, &da);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * n, &db);
        mx_buf_alloc(ctx, MX_POOL_ACTIVATION, sizeof(float) * n, &dc);
        mx_buf_copy_h2d_async(ctx, da, ha.data(), sizeof(float) * n, 0);
        mx_buf_copy_h2d_async(ctx, db, hb.data(), sizeof(float) * n, 0);
        mx_ctx_sync(ctx);

        mx_binary_desc bd{};
        bd.struct_size = sizeof(bd);
        bd.abi_version = MX_ABI_VERSION;
        bd.variant = MX_BINARY_ELEM_ND;
        bd.u.elem_nd.struct_size = sizeof(bd.u.elem_nd);
        bd.u.elem_nd.abi_version = MX_ABI_VERSION;
        bd.u.elem_nd.dtype = MX_DTYPE_F32;
        bd.u.elem_nd.op_code = 0;
        bd.u.elem_nd.rank = 1;
        bd.u.elem_nd.a = da;
        bd.u.elem_nd.b = db;
        bd.u.elem_nd.out = dc;
        bd.u.elem_nd.a_shape[0] = n;
        bd.u.elem_nd.b_shape[0] = n;
        bd.u.elem_nd.out_shape[0] = n;

        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_STATUS_OK, "add_binary elem_nd");
        if (st == MX_STATUS_OK) {
            st = mx_plan_compile(plan, 0);
            CHECK(st == MX_STATUS_OK, "compile elem_nd");
            st = mx_plan_run(plan);
            CHECK(st == MX_STATUS_OK, "run elem_nd");
            mx_ctx_sync(ctx);
            st = mx_buf_copy_d2h_async(ctx, hc.data(), dc, sizeof(float) * n, 0);
            mx_ctx_sync(ctx);
            bool ok = true;
            for (int i = 0; i < n; ++i) if (std::fabs(hc[i] - 3.0f) > 1e-6f) ok = false;
            CHECK(ok, "elem_nd values");
        }
        mx_plan_destroy(plan);
        mx_buf_free(ctx, da); mx_buf_free(ctx, db); mx_buf_free(ctx, dc);
    }

    // 4) Linear family header/quant validation paths
    {
        mx_linear_desc l{};
        l.struct_size = sizeof(l);
        l.abi_version = MX_ABI_VERSION;
        l.variant = MX_LINEAR_DENSE;
        l.quant.struct_size = sizeof(l.quant);
        l.quant.abi_version = MX_ABI_VERSION;
        l.quant.kind = MX_QSCHEME_NONE;
        l.u.dense.struct_size = sizeof(l.u.dense);
        l.u.dense.abi_version = MX_ABI_VERSION;
        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "linear dense null buffers -> INVALID_ARGUMENT");
        l.quant.kind = MX_QSCHEME_FP8_E4M3;
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "linear dense quant kind mismatch -> INVALID_ARGUMENT");
        l.quant.kind = MX_QSCHEME_NONE;
        l.quant.struct_size = 4;
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_ABI_MISMATCH, "linear quant struct_size mismatch -> ABI_MISMATCH");
        l.quant.struct_size = sizeof(l.quant);
        l.quant.segment_id = 2;
        l.segment_id = 1;
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "linear quant segment_id mismatch -> INVALID_ARGUMENT");
        l.quant.segment_id = 0;
        l.variant = 12345;
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "linear unknown variant -> INVALID_ARGUMENT");
        l.variant = MX_LINEAR_DENSE;
        l.abi_version = 1;
        st = mx_plan_add_linear(plan, &l);
        CHECK(st == MX_ERR_ABI_MISMATCH, "linear abi mismatch -> ABI_MISMATCH");
        mx_plan_destroy(plan);
    }

    // 5) Reserved "mx." namespace for custom ops
    {
        mx_custom_op_fn cb = [](void*, const void*, uint32_t, void* const*) -> mx_status { return MX_STATUS_OK; };
        st = mx_register_custom_op("mx.primitive.copy", cb);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "register mx.primitive.copy rejected");
        st = mx_register_custom_op("mx.foo", cb);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "register mx.foo rejected");
        st = mx_register_custom_op("vendor.ext_ok", cb);
        CHECK(st == MX_STATUS_OK, "register vendor.ext_ok accepted");
        st = mx_register_custom_op("m", cb);
        CHECK(st == MX_STATUS_OK, "register 'm' accepted");

        mx_custom_op_desc cd{};
        cd.struct_size = sizeof(cd);
        cd.abi_version = MX_ABI_VERSION;
        cd.op_name = "mx.primitive.copy";
        cd.num_buffers = 0;
        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        st = mx_plan_add_custom_op(plan, &cd);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "add_custom_op mx.* rejected");
        mx_plan_destroy(plan);
    }

    
    // 6) ABI v2 family header/payload/unknown-variant matrix (binary + layout families)
    {
        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);

        mx_binary_desc bd{};
        bd.struct_size = sizeof(bd);
        bd.abi_version = MX_ABI_VERSION;
        bd.variant = MX_BINARY_ADD_RESIDUAL;
        bd.u.elem.struct_size = sizeof(bd.u.elem);
        bd.u.elem.abi_version = MX_ABI_VERSION;
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "binary null buffers -> INVALID_ARGUMENT");

        bd.abi_version = 9;
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_ERR_ABI_MISMATCH, "binary family abi mismatch -> ABI_MISMATCH");
        bd.abi_version = MX_ABI_VERSION;

        bd.u.elem.abi_version = 9;
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_ERR_ABI_MISMATCH, "binary payload abi mismatch -> ABI_MISMATCH");
        bd.u.elem.abi_version = MX_ABI_VERSION;

        bd.u.elem.struct_size = 4;
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_ERR_ABI_MISMATCH, "binary payload struct_size mismatch -> ABI_MISMATCH");
        bd.u.elem.struct_size = sizeof(bd.u.elem);

        bd.variant = 4242;
        st = mx_plan_add_binary(plan, &bd);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "binary unknown variant -> INVALID_ARGUMENT");

        mx_layout_desc ld{};
        ld.struct_size = sizeof(ld);
        ld.abi_version = MX_ABI_VERSION;
        ld.variant = MX_LAYOUT_TRANSPOSE_2D;
        ld.u.transpose_2d.struct_size = sizeof(ld.u.transpose_2d);
        ld.u.transpose_2d.abi_version = MX_ABI_VERSION;
        ld.u.transpose_2d.in_dtype = MX_DTYPE_F32;
        ld.u.transpose_2d.out_dtype = MX_DTYPE_F32;
        ld.u.transpose_2d.rows = 2;
        ld.u.transpose_2d.cols = 2;
        st = mx_plan_add_layout(plan, &ld);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "layout null buffers -> INVALID_ARGUMENT");
        ld.struct_size = 8;
        st = mx_plan_add_layout(plan, &ld);
        CHECK(st == MX_ERR_ABI_MISMATCH, "layout family struct_size mismatch -> ABI_MISMATCH");

        st = mx_plan_add_activation(plan, nullptr);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "activation null desc -> INVALID_ARGUMENT");
        st = mx_plan_add_embedding(nullptr, nullptr);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "embedding null plan/desc -> INVALID_ARGUMENT");

        st = mx_plan_compile(plan, 0);
        CHECK(st == MX_STATUS_OK, "compile empty plan for compiled-state check");
        mx_activation_desc ad{};
        ad.struct_size = sizeof(ad);
        ad.abi_version = MX_ABI_VERSION;
        ad.variant = MX_ACTIVATION_SILU;
        ad.u.unary.struct_size = sizeof(ad.u.unary);
        ad.u.unary.abi_version = MX_ABI_VERSION;
        st = mx_plan_add_activation(plan, &ad);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "add op to compiled plan -> INVALID_ARGUMENT");
        mx_plan_destroy(plan);
    }

    // 6b) Activation family: quick_gelu rejects unsupported dtypes at plan-build time
    {
        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        mx_activation_desc ad{};
        ad.struct_size = sizeof(ad);
        ad.abi_version = MX_ABI_VERSION;
        ad.variant = MX_ACTIVATION_QUICK_GELU;
        ad.u.unary.struct_size = sizeof(ad.u.unary);
        ad.u.unary.abi_version = MX_ABI_VERSION;
        ad.u.unary.dtype = MX_DTYPE_F16;
        ad.u.unary.count = 4;
        st = mx_plan_add_activation(plan, &ad);
        CHECK(st == MX_ERR_UNSUPPORTED, "quick_gelu f16 -> UNSUPPORTED");
        ad.u.unary.dtype = MX_DTYPE_F32;
        st = mx_plan_add_activation(plan, &ad);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "quick_gelu null buffers -> INVALID_ARGUMENT");
        mx_plan_destroy(plan);
    }

    // 7) Reserved "mx." namespace rejected on custom_op_add even if previously registered-like name
    {
        mx_plan plan = nullptr;
        st = mx_plan_create(ctx, &plan);
        mx_custom_op_desc cd{};
        cd.struct_size = sizeof(cd);
        cd.abi_version = MX_ABI_VERSION;
        cd.op_name = "mx.primitive.softmax";
        cd.num_buffers = 0;
        st = mx_plan_add_custom_op(plan, &cd);
        CHECK(st == MX_ERR_INVALID_ARGUMENT, "add_custom_op mx.primitive.softmax rejected");
        cd.op_name = "unregistered.vendor.op";
        st = mx_plan_add_custom_op(plan, &cd);
        CHECK(st == MX_ERR_UNSUPPORTED, "add_custom_op unregistered -> UNSUPPORTED");
        mx_plan_destroy(plan);
    }

    mx_ctx_destroy(ctx);
    if (g_fails == 0) {
        std::printf("ABI_V2_TEST: ALL PASSED\n");
        return 0;
    }
    std::printf("ABI_V2_TEST: %d FAILURES\n", g_fails);
    return 1;
}
