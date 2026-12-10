#include "core/mx_internal.hpp"

#include <nvtx3/nvToolsExt.h>

#include <new>
#include <set>
#include <vector>

namespace {

bool map_cuda_dtype(int32_t dt, cudaDataType_t* out_dt) noexcept {
    switch (dt) {
        case MX_DTYPE_F32:  *out_dt = CUDA_R_32F;  return true;
        case MX_DTYPE_F16:  *out_dt = CUDA_R_16F;  return true;
        case MX_DTYPE_BF16: *out_dt = CUDA_R_16BF; return true;
        case MX_DTYPE_I8:   *out_dt = CUDA_R_8I;   return true;
        default:            return false;
    }
}

struct CompiledGemmOp {
    mx_gemm_desc desc{};
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    void destroy() noexcept {
        if (layout_c != nullptr) { cublasLtMatrixLayoutDestroy(layout_c); layout_c = nullptr; }
        if (layout_b != nullptr) { cublasLtMatrixLayoutDestroy(layout_b); layout_b = nullptr; }
        if (layout_a != nullptr) { cublasLtMatrixLayoutDestroy(layout_a); layout_a = nullptr; }
        if (op_desc != nullptr)  { cublasLtMatmulDescDestroy(op_desc);   op_desc = nullptr; }
    }
};

} // namespace

struct mx_plan_t {
    mx_ctx_t* ctx = nullptr;
    std::vector<CompiledGemmOp> ops;
    bool compiled = false;
    bool using_cuda_graph = false;
    uint32_t segment_count = 0;

    mx_buf_t* workspace_buf = nullptr;
    uint64_t workspace_bytes = 0;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    ~mx_plan_t() {
        if (graph_exec != nullptr) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        if (workspace_buf != nullptr && ctx != nullptr) {
            mx_buf_free(ctx, workspace_buf);
            workspace_buf = nullptr;
        }
        for (auto& op : ops) {
            op.destroy();
        }
    }
};

namespace {

mx_status execute_ops_eager(mx_plan_t* plan) noexcept {
    nvtxRangePushA("plan.execute_eager");
    for (const auto& op : plan->ops) {
        nvtxRangePushA("blas.gemm.cublaslt");
        // Row-major C[M, N] = op(A) @ op(B) mapped to column-major cuBLASLt:
        // C^T[N, M] = op(B)^T @ op(A)^T
        const float alpha = op.desc.alpha;
        const float beta = op.desc.beta;
        cublasStatus_t cst = cublasLtMatmul(
            plan->ctx->cublas_lt,
            op.op_desc,
            &alpha,
            op.desc.b->ptr, op.layout_b,
            op.desc.a->ptr, op.layout_a,
            &beta,
            op.desc.c->ptr, op.layout_c,
            op.desc.c->ptr, op.layout_c,
            op.has_algo ? &op.algo : nullptr,
            plan->workspace_buf ? plan->workspace_buf->ptr : nullptr,
            static_cast<size_t>(plan->workspace_bytes),
            plan->ctx->compute_stream);
        nvtxRangePop();
        if (cst != CUBLAS_STATUS_SUCCESS) {
            nvtxRangePop();
            return mx::detail::map_cublas_error(cst, "cublasLtMatmul");
        }
    }
    nvtxRangePop();
    return MX_STATUS_OK;
}

} // namespace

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

MX_API mx_status mx_plan_add_gemm(mx_plan plan, const mx_gemm_desc* desc) {
    mx::detail::set_last_error("");
    if (plan == nullptr || desc == nullptr) {
        mx::detail::set_last_error("plan or desc is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (plan->compiled) {
        mx::detail::set_last_error("cannot add ops to an already compiled plan");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->struct_size < sizeof(mx_gemm_desc) || desc->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_gemm_desc struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }
    if (desc->m <= 0 || desc->n <= 0 || desc->k <= 0 ||
        desc->a == nullptr || desc->b == nullptr || desc->c == nullptr) {
        mx::detail::set_last_error("invalid GEMM dimensions or null buffer");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->quant_scheme != MX_QUANT_NONE) {
        mx::detail::set_last_error("quantized GEMM not yet implemented in Spike 1");
        return MX_ERR_UNSUPPORTED;
    }

    CompiledGemmOp op{};
    op.desc = *desc;
    plan->ops.push_back(op);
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
    if (st != MX_STATUS_OK) {
        return st;
    }

    // Reserve a fixed 32 MiB cuBLASLt workspace in the activation pool (A-18, C-09)
    constexpr uint64_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
    if (!plan->ops.empty()) {
        st = mx_buf_alloc(plan->ctx, MX_POOL_ACTIVATION, kWorkspaceBytes, &plan->workspace_buf);
        if (st != MX_STATUS_OK) {
            return st;
        }
        plan->workspace_bytes = kWorkspaceBytes;
    }

    std::set<int32_t> segments;
    for (auto& op : plan->ops) {
        segments.insert(op.desc.segment_id);

        cudaDataType_t dt_a{}, dt_b{}, dt_c{};
        if (!map_cuda_dtype(op.desc.dtype_a, &dt_a) ||
            !map_cuda_dtype(op.desc.dtype_b, &dt_b) ||
            !map_cuda_dtype(op.desc.dtype_c, &dt_c)) {
            mx::detail::set_last_error("unsupported GEMM dtype");
            return MX_ERR_UNSUPPORTED;
        }

        // N-01: Always accumulate in FP32; use PEDANTIC for pure FP32 to avoid silent TF32 truncation
        const cublasComputeType_t compute_type =
            (op.desc.dtype_a == MX_DTYPE_F32 && op.desc.dtype_b == MX_DTYPE_F32)
                ? CUBLAS_COMPUTE_32F_PEDANTIC
                : CUBLAS_COMPUTE_32F;
        cublasStatus_t cst = cublasLtMatmulDescCreate(&op.op_desc, compute_type, CUDA_R_32F);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatmulDescCreate");
        }

        // Row-major C[M, N] = op(A) @ op(B) => Col-major C^T[N, M] = op(B)^T @ op(A)^T
        cublasOperation_t op_a_col = op.desc.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b_col = op.desc.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_col, sizeof(op_a_col));
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatmulDescSetAttribute(TRANSA)");
        }
        cst = cublasLtMatmulDescSetAttribute(op.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_col, sizeof(op_b_col));
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatmulDescSetAttribute(TRANSB)");
        }

        // In col-major view:
        // B (row-major [K, N] if !trans_b, [N, K] if trans_b) -> col-major [N, K] or [K, N]
        const uint64_t b_rows = op.desc.trans_b ? static_cast<uint64_t>(op.desc.k) : static_cast<uint64_t>(op.desc.n);
        const uint64_t b_cols = op.desc.trans_b ? static_cast<uint64_t>(op.desc.n) : static_cast<uint64_t>(op.desc.k);
        // A (row-major [M, K] if !trans_a, [K, M] if trans_a) -> col-major [K, M] or [M, K]
        const uint64_t a_rows = op.desc.trans_a ? static_cast<uint64_t>(op.desc.m) : static_cast<uint64_t>(op.desc.k);
        const uint64_t a_cols = op.desc.trans_a ? static_cast<uint64_t>(op.desc.k) : static_cast<uint64_t>(op.desc.m);

        cst = cublasLtMatrixLayoutCreate(&op.layout_b, dt_b, b_rows, b_cols, static_cast<int64_t>(b_rows));
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatrixLayoutCreate(B)");
        }
        cst = cublasLtMatrixLayoutCreate(&op.layout_a, dt_a, a_rows, a_cols, static_cast<int64_t>(a_rows));
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatrixLayoutCreate(A)");
        }
        cst = cublasLtMatrixLayoutCreate(
            &op.layout_c, dt_c,
            static_cast<uint64_t>(op.desc.n),
            static_cast<uint64_t>(op.desc.m),
            static_cast<int64_t>(op.desc.n));
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatrixLayoutCreate(C)");
        }

        // Heuristic algorithm selection cached at compile time (K-16)
        cublasLtMatmulPreference_t pref = nullptr;
        cst = cublasLtMatmulPreferenceCreate(&pref);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return mx::detail::map_cublas_error(cst, "cublasLtMatmulPreferenceCreate");
        }
        const size_t ws = static_cast<size_t>(plan->workspace_bytes);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned_results = 0;
        cst = cublasLtMatmulAlgoGetHeuristic(
            plan->ctx->cublas_lt,
            op.op_desc,
            op.layout_b,
            op.layout_a,
            op.layout_c,
            op.layout_c,
            pref,
            1,
            &heur,
            &returned_results);
        cublasLtMatmulPreferenceDestroy(pref);
        if (cst != CUBLAS_STATUS_SUCCESS || returned_results == 0) {
            return mx::detail::map_cublas_error(
                cst != CUBLAS_STATUS_SUCCESS ? cst : CUBLAS_STATUS_NOT_SUPPORTED,
                "cublasLtMatmulAlgoGetHeuristic");
        }
        op.algo = heur.algo;
        op.has_algo = true;
    }

    plan->segment_count = static_cast<uint32_t>(segments.size());
    plan->using_cuda_graph = false;

    // CUDA Graph capture with explicit fallback (AGENTS.md A-29, C-18)
    if (enable_cuda_graph != 0 && !plan->ops.empty()) {
        // Warmup once outside capture so cuBLASLt initializes lazy state
        st = execute_ops_eager(plan);
        if (st == MX_STATUS_OK) {
            st = mx::detail::map_cuda_error(
                cudaStreamSynchronize(plan->ctx->compute_stream),
                "cudaStreamSynchronize(pre-capture)");
        }
        if (st == MX_STATUS_OK) {
            cudaError_t cap_err = cudaStreamBeginCapture(plan->ctx->compute_stream, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                mx_status exec_st = execute_ops_eager(plan);
                cudaError_t end_err = cudaStreamEndCapture(plan->ctx->compute_stream, &plan->graph);
                if (exec_st == MX_STATUS_OK && end_err == cudaSuccess && plan->graph != nullptr) {
                    cudaError_t inst_err = cudaGraphInstantiate(&plan->graph_exec, plan->graph, 0);
                    if (inst_err == cudaSuccess && plan->graph_exec != nullptr) {
                        plan->using_cuda_graph = true;
                    } else {
                        cudaGraphDestroy(plan->graph);
                        plan->graph = nullptr;
                    }
                } else if (plan->graph != nullptr) {
                    cudaGraphDestroy(plan->graph);
                    plan->graph = nullptr;
                }
            }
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
    if (plan->using_cuda_graph && plan->graph_exec != nullptr) {
        nvtxRangePushA("plan.run.cuda_graph");
        cudaError_t err = cudaGraphLaunch(plan->graph_exec, plan->ctx->compute_stream);
        nvtxRangePop();
        return mx::detail::map_cuda_error(err, "cudaGraphLaunch");
    }
    return execute_ops_eager(plan);
}

MX_API mx_status mx_plan_destroy(mx_plan plan) {
    mx::detail::set_last_error("");
    if (plan == nullptr) {
        return MX_STATUS_OK;
    }
    delete plan;
    return MX_STATUS_OK;
}

} // extern "C"
