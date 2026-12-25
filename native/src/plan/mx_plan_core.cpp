#include "plan/mx_plan_internal.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::PlanSegment;
using mx::plan::execute_ops_eager;
using mx::plan::execute_ops_range;
using mx::plan::map_cuda_dtype;

extern "C" {

MX_API mx_status mx_plan_create(mx_ctx ctx, mx_plan* out_plan) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || out_plan == nullptr) {
        mx::detail::set_last_error("ctx or out_plan is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_plan = nullptr;
    mx_plan_t* plan = new (std::nothrow) mx_plan_t();
    if (plan == nullptr) {
        mx::detail::set_last_error("host allocation failed for mx_plan_t");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    plan->ctx = ctx;
    *out_plan = plan;
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_compile(mx_plan plan, int32_t enable_cuda_graph) {
    mx::detail::set_last_error("");
    if (plan == nullptr) {
        mx::detail::set_last_error("plan is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (plan->compiled) {
        mx::detail::set_last_error("plan already compiled");
        return MX_ERR_INVALID_ARGUMENT;
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(plan->ctx->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) return st;
    // Batch 14 (C-11 error attribution): discard any pending legacy CUDA error left by unrelated
    // prior operations in the process so the eager warm-up / capture validation below only reports
    // failures produced by this plan (a stale status otherwise surfaces as e.g. op 0 status 5).
    (void)cudaGetLastError();

    bool has_gemm = false;
    uint64_t max_im2col_bytes = 0;
    constexpr uint64_t kMaxIm2ColBudget = 256ULL * 1024ULL * 1024ULL;
    const bool supports_native_fp8_tc =
        (plan->ctx->compute_major > 8) || (plan->ctx->compute_major == 8 && plan->ctx->compute_minor >= 9);
    for (auto& op : plan->ops) {
        if (op.kind == PlanOpKind::Fp8Gemm) {
            op.gemm_native_fp8_tc = supports_native_fp8_tc &&
                                    (op.fp8_gemm.m % 16 == 0) &&
                                    (op.fp8_gemm.n % 16 == 0) &&
                                    (op.fp8_gemm.k % 16 == 0);
            if (op.gemm_native_fp8_tc) {
                has_gemm = true;
            } else {
                // Audit H04: seamless multi-tier auto-dispatch to fused register-level FP8 kernel on <sm_89 or unaligned shapes (zero crash!)
                op.gemm_fused_fp8_fallback = true;
            }
        } else if (op.kind == PlanOpKind::Gemm) {
            const bool a_is_fp8 = (op.gemm.dtype_a == MX_DTYPE_FP8_E4M3 || op.gemm.dtype_a == MX_DTYPE_FP8_E5M2);
            const bool b_is_fp8 = (op.gemm.dtype_b == MX_DTYPE_FP8_E4M3 || op.gemm.dtype_b == MX_DTYPE_FP8_E5M2);
            if (a_is_fp8 && b_is_fp8) {
                if (supports_native_fp8_tc && op.gemm.trans_a == 0 && op.gemm.trans_b != 0 &&
                    (op.gemm.m % 16 == 0) && (op.gemm.n % 16 == 0) && (op.gemm.k % 16 == 0)) {
                    op.gemm_native_fp8_tc = true;
                    has_gemm = true;
                } else {
                    op.gemm_fused_fp8_fallback = true;
                }
            } else if (b_is_fp8 && op.gemm.dtype_a == MX_DTYPE_BF16 && op.gemm.dtype_c == MX_DTYPE_BF16 &&
                       op.gemm.trans_a == 0 && op.gemm.trans_b != 0) {
                // Audit H04: Mixed-precision W8A16 (BF16 x FP8) routes directly to register-fused W8A16 kernel — ZERO temporary BF16 weight VRAM!
                op.gemm_b_fp8_dequant = true;
            } else {
                has_gemm = true;
            }
        } else if (op.kind == PlanOpKind::Conv2d && op.conv2d.ksize > 0 && op.conv2d.pad >= 0) {
            has_gemm = true;
            if (op.conv2d.ksize == 1 && op.conv2d.pad == 0) {
                op.conv_strip_h = op.conv2d.h;
                op.conv_use_gemm = true;
            } else {
                const uint64_t kk = static_cast<uint64_t>(op.conv2d.ksize) * static_cast<uint64_t>(op.conv2d.ksize);
                const uint64_t row_bytes = static_cast<uint64_t>(op.conv2d.c_in) * kk *
                                           static_cast<uint64_t>(op.conv2d.w) * sizeof(float);
                int32_t strip_h = op.conv2d.h;
                while (strip_h > 1 &&
                       ((static_cast<uint64_t>(strip_h) * row_bytes > kMaxIm2ColBudget) ||
                        (op.conv2d.h % strip_h) != 0)) {
                    --strip_h;
                }
                if ((op.conv2d.h % strip_h) == 0 && static_cast<uint64_t>(strip_h) * row_bytes <= kMaxIm2ColBudget) {
                    op.conv_strip_h = strip_h;
                    op.conv_use_gemm = true;
                    const uint64_t needed = static_cast<uint64_t>(strip_h) * row_bytes;
                    if (needed > max_im2col_bytes) max_im2col_bytes = needed;
                }
            }
        } else if (op.kind == PlanOpKind::Conv2dS2) {
            has_gemm = true;
            const int32_t h_out = op.conv2d.h >> 1;
            const int32_t w_out = op.conv2d.w >> 1;
            const uint64_t row_bytes = static_cast<uint64_t>(op.conv2d.c_in) * 9ULL *
                                       static_cast<uint64_t>(w_out) * sizeof(float);
            int32_t strip_h = h_out;
            while (strip_h > 1 && static_cast<uint64_t>(strip_h) * row_bytes > kMaxIm2ColBudget) {
                if ((strip_h & 1) == 0) strip_h >>= 1;
                else break;
            }
            op.conv_strip_h = strip_h;
            op.conv_use_gemm = true;
            const uint64_t needed = static_cast<uint64_t>(strip_h) * row_bytes;
            if (needed > max_im2col_bytes) max_im2col_bytes = needed;
        } else if (op.kind == PlanOpKind::Conv3dCausal) {
            // Audit D10: evaluate im2col + cuBLASLt BF16 Tensor Core eligibility per temporal slice
            const uint64_t k_col = static_cast<uint64_t>(op.conv3d_causal.c_in) *
                                   static_cast<uint64_t>(op.conv3d_causal.kt) *
                                   static_cast<uint64_t>(op.conv3d_causal.kh) *
                                   static_cast<uint64_t>(op.conv3d_causal.kw);
            const uint64_t hw = static_cast<uint64_t>(op.conv3d_causal.h) *
                                static_cast<uint64_t>(op.conv3d_causal.w);
            const uint64_t needed = k_col * hw * 2ULL; // BF16
            if (needed > 0 && needed <= kMaxIm2ColBudget) {
                has_gemm = true;
                op.conv_use_gemm = true;
                if (needed > max_im2col_bytes) max_im2col_bytes = needed;
            }
        } else if (op.kind == PlanOpKind::VaeAttn && op.vae_attn.spatial_len >= 256) {
            has_gemm = true;
            int32_t bq = 512;
            if (bq > op.vae_attn.spatial_len) bq = op.vae_attn.spatial_len;
            while (bq > 1 && (op.vae_attn.spatial_len % bq) != 0) bq >>= 1;
            const uint64_t needed = static_cast<uint64_t>(bq) * static_cast<uint64_t>(op.vae_attn.spatial_len) * sizeof(float);
            if (needed <= kMaxIm2ColBudget) {
                op.attn_chunk_q = bq;
                op.attn_use_gemm = true;
                if (needed > max_im2col_bytes) max_im2col_bytes = needed;
            }
        }
    }

    constexpr uint64_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
    if (has_gemm) {
        st = mx_buf_alloc(plan->ctx, MX_POOL_ACTIVATION, kWorkspaceBytes, &plan->workspace_buf);
        if (st != MX_STATUS_OK) return st;
        plan->workspace_bytes = kWorkspaceBytes;
    }
    if (max_im2col_bytes > 0) {
        st = mx_buf_alloc(plan->ctx, MX_POOL_ACTIVATION, max_im2col_bytes, &plan->conv_im2col_buf);
        if (st != MX_STATUS_OK) return st;
        plan->conv_im2col_bytes = max_im2col_bytes;
    }

    std::set<int32_t> segments;
    for (auto& op : plan->ops) {
        segments.insert(op.segment_id);
        if (op.kind == PlanOpKind::Conv2d && op.conv_use_gemm) {
            // TF32 Tensor Core GEMM for NCHW Conv2d: Y_strip^T [strip_h*w, c_out] = Col^T [strip_h*w, K] @ W^T [K, c_out]
            const uint64_t m_cm = static_cast<uint64_t>(op.conv_strip_h) * static_cast<uint64_t>(op.conv2d.w);
            const uint64_t n_cm = static_cast<uint64_t>(op.conv2d.c_out);
            const uint64_t k_cm = static_cast<uint64_t>(op.conv2d.c_in) *
                                  static_cast<uint64_t>(op.conv2d.ksize) * static_cast<uint64_t>(op.conv2d.ksize);
            const int64_t ldc = static_cast<int64_t>(op.conv2d.h) * static_cast<int64_t>(op.conv2d.w);

            cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d op_desc");
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

            cst = cublasLtMatrixLayoutCreate(&op.layout_a, CUDA_R_32F, m_cm, k_cm, static_cast<int64_t>(m_cm));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d layout_a");
            cst = cublasLtMatrixLayoutCreate(&op.layout_b, CUDA_R_32F, k_cm, n_cm, static_cast<int64_t>(k_cm));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d layout_b");
            cst = cublasLtMatrixLayoutCreate(&op.layout_c, CUDA_R_32F, m_cm, n_cm, ldc);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d layout_c");

            cublasLtMatmulPreference_t pref = nullptr;
            cst = cublasLtMatmulPreferenceCreate(&pref);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d pref");
            const size_t ws = static_cast<size_t>(plan->workspace_bytes);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cst = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc,
                op.layout_a, op.layout_b, op.layout_c, op.layout_c,
                pref, 1, &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (cst != CUBLAS_STATUS_SUCCESS || returned == 0) {
                op.destroy();
                op.conv_use_gemm = false;
            } else {
                op.algo = heur.algo;
                op.has_algo = true;
            }
            continue;
        }
        if (op.kind == PlanOpKind::Conv3dCausal && op.conv_use_gemm) {
            // Audit D10: BF16 Tensor Core GEMM for causal 3D Conv:
            // Y_t^T [H*W, c_out] (ld = T*H*W) = Col^T [H*W, K_col] @ W^T [K_col, c_out]
            const uint64_t m_cm = static_cast<uint64_t>(op.conv3d_causal.h) * static_cast<uint64_t>(op.conv3d_causal.w);
            const uint64_t n_cm = static_cast<uint64_t>(op.conv3d_causal.c_out);
            const uint64_t k_cm = static_cast<uint64_t>(op.conv3d_causal.c_in) *
                                  static_cast<uint64_t>(op.conv3d_causal.kt) *
                                  static_cast<uint64_t>(op.conv3d_causal.kh) *
                                  static_cast<uint64_t>(op.conv3d_causal.kw);
            const int64_t ldc = static_cast<int64_t>(op.conv3d_causal.t_len) * static_cast<int64_t>(m_cm);

            cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv3d op_desc");
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            cublasLtMatrixLayoutCreate(&op.layout_a, CUDA_R_16BF, m_cm, k_cm, static_cast<int64_t>(m_cm));
            cublasLtMatrixLayoutCreate(&op.layout_b, CUDA_R_16BF, k_cm, n_cm, static_cast<int64_t>(k_cm));
            cublasLtMatrixLayoutCreate(&op.layout_c, CUDA_R_16BF, m_cm, n_cm, ldc);

            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            const size_t ws = static_cast<size_t>(plan->workspace_bytes);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cst = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc,
                op.layout_a, op.layout_b, op.layout_c, op.layout_c,
                pref, 1, &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (cst != CUBLAS_STATUS_SUCCESS || returned == 0) {
                op.destroy();
                op.conv_use_gemm = false;
            } else {
                op.algo = heur.algo;
                op.has_algo = true;
            }
            continue;
        }
        if (op.kind == PlanOpKind::Conv2dS2) {
            const int32_t h_out = op.conv2d.h >> 1;
            const int32_t w_out = op.conv2d.w >> 1;
            const uint64_t m_cm = static_cast<uint64_t>(op.conv_strip_h) * static_cast<uint64_t>(w_out);
            const uint64_t n_cm = static_cast<uint64_t>(op.conv2d.c_out);
            const uint64_t k_cm = static_cast<uint64_t>(op.conv2d.c_in) * 9ULL;
            const int64_t ldc = static_cast<int64_t>(h_out) * static_cast<int64_t>(w_out);

            cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "conv2d_s2 op_desc");
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            cublasLtMatrixLayoutCreate(&op.layout_a, CUDA_R_32F, m_cm, k_cm, static_cast<int64_t>(m_cm));
            cublasLtMatrixLayoutCreate(&op.layout_b, CUDA_R_32F, k_cm, n_cm, static_cast<int64_t>(k_cm));
            cublasLtMatrixLayoutCreate(&op.layout_c, CUDA_R_32F, m_cm, n_cm, ldc);

            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            const size_t ws = static_cast<size_t>(plan->workspace_bytes);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cst = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc, op.layout_a, op.layout_b, op.layout_c, op.layout_c,
                pref, 1, &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (cst != CUBLAS_STATUS_SUCCESS || returned == 0) {
                return mx::detail::map_cublas_error(
                    cst != CUBLAS_STATUS_SUCCESS ? cst : CUBLAS_STATUS_NOT_SUPPORTED, "conv2d_s2 heuristic");
            }
            op.algo = heur.algo;
            op.has_algo = true;
            continue;
        }
        if (op.kind == PlanOpKind::VaeAttn && op.attn_use_gemm) {
            const uint64_t L = static_cast<uint64_t>(op.vae_attn.spatial_len);
            const uint64_t C = static_cast<uint64_t>(op.vae_attn.c);
            const uint64_t bq = static_cast<uint64_t>(op.attn_chunk_q);
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasOperation_t op_t = CUBLAS_OP_T;
            const size_t ws = static_cast<size_t>(plan->workspace_bytes);

            // GEMM 1: S^T [L, bq] = K^T [L, C] (OP_N, ld=L) @ Q_chunk [C, bq] (OP_T of [bq, C] with ld=L)
            cublasLtMatmulDescCreate(&op.op_desc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t));
            cublasLtMatrixLayoutCreate(&op.layout_a, CUDA_R_32F, L, C, static_cast<int64_t>(L));
            cublasLtMatrixLayoutCreate(&op.layout_b, CUDA_R_32F, bq, C, static_cast<int64_t>(L));
            cublasLtMatrixLayoutCreate(&op.layout_c, CUDA_R_32F, L, bq, static_cast<int64_t>(L));

            // GEMM 2: Out_chunk^T [bq, C] (ld=L) = S [bq, L] (OP_T of [L, bq] with ld=L) @ V^T [L, C] (OP_N, ld=L)
            cublasLtMatmulDescCreate(&op.op_desc2, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(op.op_desc2, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            cublasLtMatmulDescSetAttribute(op.op_desc2, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            cublasLtMatrixLayoutCreate(&op.layout_a2, CUDA_R_32F, L, bq, static_cast<int64_t>(L));
            cublasLtMatrixLayoutCreate(&op.layout_b2, CUDA_R_32F, L, C, static_cast<int64_t>(L));
            cublasLtMatrixLayoutCreate(&op.layout_c2, CUDA_R_32F, bq, C, static_cast<int64_t>(L));

            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t h1{}, h2{};
            int r1 = 0, r2 = 0;
            cublasStatus_t s1 = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc, op.layout_a, op.layout_b, op.layout_c, op.layout_c, pref, 1, &h1, &r1);
            cublasStatus_t s2 = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc2, op.layout_a2, op.layout_b2, op.layout_c2, op.layout_c2, pref, 1, &h2, &r2);
            cublasLtMatmulPreferenceDestroy(pref);
            if (s1 != CUBLAS_STATUS_SUCCESS || r1 == 0 || s2 != CUBLAS_STATUS_SUCCESS || r2 == 0) {
                op.destroy();
                op.attn_use_gemm = false;
            } else {
                op.algo = h1.algo;
                op.algo2 = h2.algo;
                op.has_algo = true;
            }
            continue;
        }
        if (op.kind == PlanOpKind::Fp8Gemm) {
            if (op.gemm_fused_fp8_fallback) {
                continue; // Routed cleanly to fused register-level FP8 kernel (zero cuBLASLt descriptor needed)
            }
            // Native Ada/Hopper FP8 Tensor Core GEMM (CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2, zero BF16 dequant, Audit G02)
            cudaDataType_t dt_a{}, dt_b{}, dt_c{};
            if (!map_cuda_dtype(op.fp8_gemm.dtype_a, &dt_a) ||
                !map_cuda_dtype(op.fp8_gemm.dtype_b, &dt_b) ||
                !map_cuda_dtype(op.fp8_gemm.dtype_c, &dt_c)) {
                mx::detail::set_last_error("unsupported Fp8Gemm dtype");
                return MX_ERR_UNSUPPORTED;
            }
            cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.DescCreate");
            cublasOperation_t op_a_col = CUBLAS_OP_T; // weight B[N, K] transposed in col-major
            cublasOperation_t op_b_col = CUBLAS_OP_N; // activation A[M, K] non-transposed in col-major
            cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_col, sizeof(op_a_col));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.TRANSA");
            cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_col, sizeof(op_b_col));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.TRANSB");
            if (op.fp8_gemm.fast_accum != 0) {
                int8_t fast_accum = 1;
                cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
            }
            if (op.fp8_gemm.b_scale_f32 != nullptr) {
                const void* scale_a_col = op.fp8_gemm.b_scale_f32->ptr;
                cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_col, sizeof(scale_a_col));
                if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.A_SCALE");
            }
            if (op.fp8_gemm.a_scale_f32 != nullptr) {
                const void* scale_b_col = op.fp8_gemm.a_scale_f32->ptr;
                cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_col, sizeof(scale_b_col));
                if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.B_SCALE");
            }
            const uint64_t m = static_cast<uint64_t>(op.fp8_gemm.m);
            const uint64_t n = static_cast<uint64_t>(op.fp8_gemm.n);
            const uint64_t k = static_cast<uint64_t>(op.fp8_gemm.k);
            cst = cublasLtMatrixLayoutCreate(&op.layout_b, dt_b, k, n, static_cast<int64_t>(k));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.layout_b");
            cst = cublasLtMatrixLayoutCreate(&op.layout_a, dt_a, k, m, static_cast<int64_t>(k));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.layout_a");
            cst = cublasLtMatrixLayoutCreate(&op.layout_c, dt_c, n, m, static_cast<int64_t>(n));
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.layout_c");

            cublasLtMatmulPreference_t pref = nullptr;
            cst = cublasLtMatmulPreferenceCreate(&pref);
            if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "Fp8Gemm.pref");
            const size_t ws = static_cast<size_t>(plan->workspace_bytes);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cst = cublasLtMatmulAlgoGetHeuristic(
                plan->ctx->cublas_lt, op.op_desc, op.layout_b, op.layout_a, op.layout_c, op.layout_c, pref, 1, &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (cst != CUBLAS_STATUS_SUCCESS || returned == 0) {
                // Audit H04: cuBLASLt heuristic unavailable for this shape -> fall back cleanly to fused FP8 kernel
                op.destroy();
                op.gemm_native_fp8_tc = false;
                op.gemm_fused_fp8_fallback = true;
                continue;
            }
            op.algo = heur.algo;
            op.has_algo = true;
            continue;
        }
        if (op.kind != PlanOpKind::Gemm) continue;
        if (op.gemm_b_fp8_dequant || op.gemm_fused_fp8_fallback) continue; // Routed directly to fused register-level FP8 kernel (H04)

        cudaDataType_t dt_a{}, dt_b{}, dt_c{};
        const int32_t eff_dt_b = op.gemm_b_fp8_dequant ? MX_DTYPE_BF16 : op.gemm.dtype_b;
        if (!map_cuda_dtype(op.gemm.dtype_a, &dt_a) ||
            !map_cuda_dtype(eff_dt_b, &dt_b) ||
            !map_cuda_dtype(op.gemm.dtype_c, &dt_c)) {
            mx::detail::set_last_error("unsupported GEMM dtype");
            return MX_ERR_UNSUPPORTED;
        }

        // N-01: FP32 accumulate for float paths; INT32 accumulate for native W8A8 INT8 Tensor Cores (P-08 #1)
        const bool is_i8_gemm = (op.gemm.dtype_a == MX_DTYPE_I8 && op.gemm.dtype_b == MX_DTYPE_I8 && op.gemm.dtype_c == MX_DTYPE_I32);
        const cublasComputeType_t compute_type = is_i8_gemm
            ? CUBLAS_COMPUTE_32I
            : ((op.gemm.dtype_a == MX_DTYPE_F32 && op.gemm.dtype_b == MX_DTYPE_F32)
                ? CUBLAS_COMPUTE_32F_PEDANTIC
                : CUBLAS_COMPUTE_32F);
        const cudaDataType_t scale_type = is_i8_gemm ? CUDA_R_32I : CUDA_R_32F;
        cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, compute_type, scale_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatmulDescCreate");
        }

        cublasOperation_t op_a_col = op.gemm.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b_col = op.gemm.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_col, sizeof(op_a_col));
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "TRANSA");
        cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_col, sizeof(op_b_col));
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "TRANSB");

        const uint64_t b_rows = op.gemm.trans_b ? static_cast<uint64_t>(op.gemm.k) : static_cast<uint64_t>(op.gemm.n);
        const uint64_t b_cols = op.gemm.trans_b ? static_cast<uint64_t>(op.gemm.n) : static_cast<uint64_t>(op.gemm.k);
        const uint64_t a_rows = op.gemm.trans_a ? static_cast<uint64_t>(op.gemm.m) : static_cast<uint64_t>(op.gemm.k);
        const uint64_t a_cols = op.gemm.trans_a ? static_cast<uint64_t>(op.gemm.k) : static_cast<uint64_t>(op.gemm.m);

        cst = cublasLtMatrixLayoutCreate(&op.layout_b, dt_b, b_rows, b_cols, static_cast<int64_t>(b_rows));
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "layout_b");
        cst = cublasLtMatrixLayoutCreate(&op.layout_a, dt_a, a_rows, a_cols, static_cast<int64_t>(a_rows));
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "layout_a");
        cst = cublasLtMatrixLayoutCreate(
            &op.layout_c, dt_c,
            static_cast<uint64_t>(op.gemm.n),
            static_cast<uint64_t>(op.gemm.m),
            static_cast<int64_t>(op.gemm.n));
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "layout_c");

        cublasLtMatmulPreference_t pref = nullptr;
        cst = cublasLtMatmulPreferenceCreate(&pref);
        if (cst != CUBLAS_STATUS_SUCCESS) return mx::detail::map_cublas_error(cst, "pref_create");
        const size_t ws = static_cast<size_t>(plan->workspace_bytes);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned_results = 0;
        cst = cublasLtMatmulAlgoGetHeuristic(
            plan->ctx->cublas_lt, op.op_desc,
            op.layout_b, op.layout_a, op.layout_c, op.layout_c,
            pref, 1, &heur, &returned_results);
        cublasLtMatmulPreferenceDestroy(pref);
        if (cst != CUBLAS_STATUS_SUCCESS || returned_results == 0) {
            return mx::detail::map_cublas_error(
                cst != CUBLAS_STATUS_SUCCESS ? cst : CUBLAS_STATUS_NOT_SUPPORTED,
                "cublasLtMatmulAlgoGetHeuristic");
        }
        op.algo = heur.algo;
        op.has_algo = true;
    }

    // AGENTS.md A-27: Partition plan ops into contiguous execution segments by segment_id!
    plan->segments.clear();
    for (size_t i = 0; i < plan->ops.size(); ) {
        const int32_t seg_id = plan->ops[i].segment_id;
        size_t j = i + 1;
        while (j < plan->ops.size() && plan->ops[j].segment_id == seg_id) {
            ++j;
        }
        PlanSegment seg{};
        seg.segment_id = seg_id;
        seg.op_begin = i;
        seg.op_end = j;
        plan->segments.push_back(seg);
        i = j;
    }

    plan->segment_count = static_cast<uint32_t>(segments.size());
    plan->using_cuda_graph = false;

    if (enable_cuda_graph != 0 && !plan->ops.empty()) {
        // Warm up kernels & cuBLASLt handles once before stream capture
        st = execute_ops_eager(plan);
        if (st != MX_STATUS_OK) return st;
        st = mx::detail::map_cuda_error(cudaStreamSynchronize(plan->ctx->compute_stream), "pre-capture sync");
        if (st != MX_STATUS_OK) return st;

        // Fast path: capture all static segments into ONE unified cudaGraphExec_t (1 instantiate, 1 launch per step!)
        bool whole_captured = false;
        if (cudaStreamBeginCapture(plan->ctx->compute_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            mx_status exec_st = execute_ops_eager(plan);
            cudaError_t end_err = cudaStreamEndCapture(plan->ctx->compute_stream, &plan->graph);
            if (exec_st == MX_STATUS_OK && end_err == cudaSuccess && plan->graph != nullptr) {
                if (cudaGraphInstantiate(&plan->graph_exec, plan->graph, 0) == cudaSuccess && plan->graph_exec != nullptr) {
                    whole_captured = true;
                    plan->using_cuda_graph = true;
                } else {
                    cudaGraphDestroy(plan->graph);
                    plan->graph = nullptr;
                    plan->graph_exec = nullptr;
                }
            } else if (plan->graph != nullptr) {
                cudaGraphDestroy(plan->graph);
                plan->graph = nullptr;
            }
        }

        // A-27 Fallback: if whole-plan capture fails (e.g. a dynamic segment), capture each PlanSegment independently
        // so static segments still run as CUDA Graphs while dynamic segments cleanly run eager!
        if (!whole_captured) {
            bool any_captured = false;
            for (auto& seg : plan->segments) {
                cudaError_t cap_err = cudaStreamBeginCapture(plan->ctx->compute_stream, cudaStreamCaptureModeThreadLocal);
                if (cap_err != cudaSuccess) continue;
                mx_status exec_st = execute_ops_range(plan, seg.op_begin, seg.op_end);
                cudaError_t end_err = cudaStreamEndCapture(plan->ctx->compute_stream, &seg.graph);
                if (exec_st != MX_STATUS_OK || end_err != cudaSuccess || seg.graph == nullptr) {
                    if (seg.graph != nullptr) {
                        cudaGraphDestroy(seg.graph);
                        seg.graph = nullptr;
                    }
                    continue;
                }
                cudaError_t inst_err = cudaGraphInstantiate(&seg.graph_exec, seg.graph, 0);
                if (inst_err != cudaSuccess || seg.graph_exec == nullptr) {
                    cudaGraphDestroy(seg.graph);
                    seg.graph = nullptr;
                    seg.graph_exec = nullptr;
                    continue;
                }
                seg.using_cuda_graph = true;
                any_captured = true;
            }
            plan->using_cuda_graph = any_captured;
        }
    }

    plan->compiled = true;
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_get_info(mx_plan plan, mx_plan_info* out_info) {
    mx::detail::set_last_error("");
    if (plan == nullptr || out_info == nullptr) {
        mx::detail::set_last_error("plan or out_info is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (out_info->struct_size < sizeof(mx_plan_info) || out_info->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_plan_info struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }
    out_info->op_count = static_cast<uint32_t>(plan->ops.size());
    out_info->segment_count = plan->segment_count;
    out_info->using_cuda_graph = plan->using_cuda_graph ? 1u : 0u;
    out_info->workspace_bytes = plan->workspace_bytes;
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_run(mx_plan plan) {
    mx::detail::set_last_error("");
    if (plan == nullptr || !plan->compiled) {
        mx::detail::set_last_error("plan is null or not compiled");
        return MX_ERR_INVALID_ARGUMENT;
    }
    // Batch 14 (C-11 error attribution): clear any pre-existing legacy CUDA error before running this
    // plan so eager op launchers (which check cudaGetLastError after each launch) attribute only their
    // own launch status. Explicit stream/event syncs still report their own errors.
    (void)cudaGetLastError();
    cudaStream_t stream = plan->ctx->compute_stream;
    // Unified whole-plan CUDA Graph fast path (1 single cudaGraphLaunch per forward pass!)
    if (plan->using_cuda_graph && plan->graph_exec != nullptr) {
        nvtxRangePushA("plan.run.cuda_graph");
        cudaError_t err = cudaGraphLaunch(plan->graph_exec, stream);
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "cudaGraphLaunch");
    }
    // A-27 per-segment execution (mixed segment CUDA Graphs + eager segments)
    if (!plan->segments.empty()) {
        for (const auto& seg : plan->segments) {
            if (seg.using_cuda_graph && seg.graph_exec != nullptr) {
                nvtxRangePushA("plan.segment.cuda_graph");
                cudaError_t err = cudaGraphLaunch(seg.graph_exec, stream);
                nvtxRangePop();
                if (err != cudaSuccess) {
                    return mx::detail::map_cuda_error(err, "cudaGraphLaunch(segment)");
                }
            } else {
                nvtxRangePushA("plan.segment.eager");
                mx_status st = execute_ops_range(plan, seg.op_begin, seg.op_end);
                nvtxRangePop();
                if (st != MX_STATUS_OK) return st;
            }
        }
        return MX_STATUS_OK;
    }
    return execute_ops_eager(plan);
}

MX_API mx_status mx_plan_destroy(mx_plan plan) {
    mx::detail::set_last_error("");
    if (plan == nullptr) return MX_STATUS_OK;
    delete plan;
    return MX_STATUS_OK;
}

} // extern "C"
