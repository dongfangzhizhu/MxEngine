#include "core/mx_internal.hpp"
#include "kernels/mx_kernels.hpp"
#include "plan/mx_op_registry.hpp"

#include <nvtx3/nvToolsExt.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <new>
#include <cmath>
#include <set>
#include <string>
#include <vector>

namespace {

bool map_cuda_dtype(int32_t dt, cudaDataType_t* out_dt) noexcept {
    switch (dt) {
        case MX_DTYPE_F32:  *out_dt = CUDA_R_32F;  return true;
        case MX_DTYPE_F16:  *out_dt = CUDA_R_16F;  return true;
        case MX_DTYPE_BF16: *out_dt = CUDA_R_16BF; return true;
        case MX_DTYPE_I8:   *out_dt = CUDA_R_8I;   return true;
        case MX_DTYPE_I32:  *out_dt = CUDA_R_32I;  return true;
        default:            return false;
    }
}

enum class PlanOpKind : int32_t {
    Gemm = 0,
    RmsNorm = 1,
    ResidualGate = 2,
    Situ = 3,
    SplitQkv = 4,
    Rope = 5,
    Sdpa = 6,
    Fwht256 = 7,
    DequantI8 = 8,
    Silu = 9,
    AddBias = 10,
    AddResidual = 11,
    SituPair = 12,
    ConcatSeq = 13,
    VaeUnpatch = 14,
    GroupNorm = 15,
    Conv2d = 16,
    Upsample2x = 17,
    VaeAttn = 18,
    NchwToNhwc = 19,
    Fwht256QuantI8 = 20,
    DequantI32 = 21,
    DequantW4A8 = 22,
    SwigluPair = 23,
    Conv1dK4 = 24,
    RmsNormUnitOffset = 25,
    EmbedI8 = 26,
    DeltaNet = 27,
    Qwen35Gqa = 28,
    NhwcToNchw = 29,
    Conv2dS2 = 30,
    VaePatchify = 31,
    LayerNorm = 32,
    Gelu = 33,
    GegluPair = 34,
    Conv1d = 35,
    CrossAttn = 36,
    Snake = 37,
    DequantQ4KM = 38,
    Conv3dCausal = 39,
    EmbedBf16 = 40,
    StateInject = 41,
    Conv1dK4State = 42,
    DeltaNetState = 43,
    GqaAttnCache = 44,
    LogitsGemvBf16 = 45,
    Fwht256QuantI8RmsNorm = 46,
    Fwht256QuantI8Swiglu = 47,
    ConcatCols = 48,
    SeqFlip = 49,
    FoldedSnake = 50,
    ConvTranspose2d = 51,
    UpsampleNearest = 52,
    CopySubmatrix = 53,
    SplitTranspose = 54,
    PhaseScatter = 55,
    Tanh = 56,
    RopeInterleaved = 57,
    GqaSdpa = 58,
    SvdqInt4DequantBf16 = 59,
    CustomOp = 60,
    PtxKernel = 61,
    SdpaMasked = 62,
};

struct CompiledPlanOp {
    PlanOpKind kind = PlanOpKind::Gemm;
    int32_t segment_id = 0;

    mx_gemm_desc gemm{};
    mx_rmsnorm_desc rmsnorm{};
    mx_residual_gate_desc res_gate{};
    mx_situ_desc situ{};
    mx_split_qkv_desc split_qkv{};
    mx_rope_desc rope{};
    mx_sdpa_desc sdpa{};
    mx_fwht256_desc fwht256{};
    mx_dequant_i8_desc dequant_i8{};
    mx_elem_unary_desc unary{};
    mx_add_bias_desc add_bias{};
    mx_elem_binary_desc binary{};
    mx_concat_seq_desc concat_seq{};
    mx_vae_unpatch_desc vae_unpatch{};
    mx_groupnorm_desc groupnorm{};
    mx_conv2d_desc conv2d{};
    mx_upsample2x_desc upsample2x{};
    mx_vae_attn_desc vae_attn{};
    mx_nchw_to_nhwc_desc nchw_to_nhwc{};
    mx_fwht256_quant_i8_desc fwht_qi8{};
    mx_fwht256_quant_i8_rmsnorm_desc fwht_qi8_rmsnorm{};
    mx_fwht256_quant_i8_swiglu_desc fwht_qi8_swiglu{};
    mx_dequant_i32_desc dequant_i32{};
    mx_dequant_w4a8_desc dequant_w4a8{};
    mx_conv1d_k4_desc conv1d_k4{};
    mx_embed_i8_desc embed_i8{};
    mx_deltanet_desc deltanet{};
    mx_qwen35_gqa_desc qwen35_gqa{};
    mx_layernorm_desc layernorm{};
    mx_conv1d_desc conv1d{};
    mx_cross_attn_desc cross_attn{};
    mx_snake_desc snake{};
    mx_dequant_q4_k_m_desc dequant_q4km{};
    mx_gqa_sdpa_desc gqa_sdpa{};
    mx_svdq_int4_dequant_desc svdq_int4{};
    mx_conv3d_causal_desc conv3d_causal{};
    mx_embed_bf16_desc embed_bf16{};
    mx_state_inject_desc state_inject{};
    mx_conv1d_k4_state_desc conv1d_k4_state{};
    mx_deltanet_state_desc deltanet_state{};
    mx_gqa_attn_cache_desc gqa_attn_cache{};
    mx_logits_gemv_bf16_desc logits_gemv{};
    mx_concat_cols_desc concat_cols{};
    mx_seq_flip_desc seq_flip{};
    mx_folded_snake_desc folded_snake{};
    mx_conv_transpose2d_desc conv_transpose2d{};
    mx_upsample_nearest_desc upsample_nearest{};
    mx_copy_submatrix_desc copy_submatrix{};
    mx_split_transpose_desc split_transpose{};
    mx_phase_scatter_desc phase_scatter{};

    // Audit P2-02: extensible custom op payload bound at plan-build time
    std::string custom_op_name;
    mx_custom_op_fn custom_op_fn = nullptr;
    uint32_t custom_num_buffers = 0;
    std::array<void*, 16> custom_device_ptrs{};
    std::vector<uint8_t> custom_user_data;

    // Audit D04: PTX kernel launch payload bound at plan-build time
    void* ptx_function = nullptr;
    uint32_t ptx_grid[3] = { 1, 1, 1 };
    uint32_t ptx_block[3] = { 1, 1, 1 };
    uint32_t ptx_shared_mem = 0;
    uint32_t ptx_num_buffers = 0;
    std::array<void*, 16> ptx_device_ptrs{};
    uint32_t ptx_scalar_count = 0;
    std::array<uint32_t, 8> ptx_scalar_offsets{};
    std::vector<uint8_t> ptx_scalar_bytes;

    // Audit D13: dynamic key-padding-masked SDPA
    mx_sdpa_masked_desc sdpa_masked{};

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    int32_t conv_strip_h = 0;
    bool conv_use_gemm = false;

    // Second GEMM descriptor set for chunked TF32 VAE spatial attention (P @ V)
    cublasLtMatmulDesc_t op_desc2 = nullptr;
    cublasLtMatrixLayout_t layout_a2 = nullptr;
    cublasLtMatrixLayout_t layout_b2 = nullptr;
    cublasLtMatrixLayout_t layout_c2 = nullptr;
    cublasLtMatmulAlgo_t algo2{};
    int32_t attn_chunk_q = 0;
    bool attn_use_gemm = false;

    void destroy() noexcept {
        if (layout_c2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_c2); layout_c2 = nullptr; }
        if (layout_b2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_b2); layout_b2 = nullptr; }
        if (layout_a2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_a2); layout_a2 = nullptr; }
        if (op_desc2 != nullptr)  { cublasLtMatmulDescDestroy(op_desc2);   op_desc2 = nullptr; }
        if (layout_c != nullptr)  { cublasLtMatrixLayoutDestroy(layout_c);  layout_c = nullptr; }
        if (layout_b != nullptr)  { cublasLtMatrixLayoutDestroy(layout_b);  layout_b = nullptr; }
        if (layout_a != nullptr)  { cublasLtMatrixLayoutDestroy(layout_a);  layout_a = nullptr; }
        if (op_desc != nullptr)   { cublasLtMatmulDescDestroy(op_desc);    op_desc = nullptr; }
    }
};

} // namespace

struct mx_plan_t {
    mx_ctx_t* ctx = nullptr;
    std::vector<CompiledPlanOp> ops;
    bool compiled = false;
    bool using_cuda_graph = false;
    uint32_t segment_count = 0;

    mx_buf_t* workspace_buf = nullptr;
    uint64_t workspace_bytes = 0;
    mx_buf_t* conv_im2col_buf = nullptr;
    uint64_t conv_im2col_bytes = 0;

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
        if (conv_im2col_buf != nullptr && ctx != nullptr) {
            mx_buf_free(ctx, conv_im2col_buf);
            conv_im2col_buf = nullptr;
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
    cudaStream_t stream = plan->ctx->compute_stream;

    for (const auto& op : plan->ops) {
        mx_status st = MX_STATUS_OK;
        switch (op.kind) {
            case PlanOpKind::Gemm: {
                const bool is_i8_gemm = (op.gemm.dtype_a == MX_DTYPE_I8 && op.gemm.dtype_b == MX_DTYPE_I8 && op.gemm.dtype_c == MX_DTYPE_I32);
                nvtxRangePushA(is_i8_gemm ? "blas.gemm.cublaslt_int8" : "blas.gemm.cublaslt");
                const float alpha_f = op.gemm.alpha;
                const float beta_f = op.gemm.beta;
                const int32_t alpha_i = static_cast<int32_t>(op.gemm.alpha);
                const int32_t beta_i = static_cast<int32_t>(op.gemm.beta);
                const void* alpha_ptr = is_i8_gemm ? static_cast<const void*>(&alpha_i) : static_cast<const void*>(&alpha_f);
                const void* beta_ptr = is_i8_gemm ? static_cast<const void*>(&beta_i) : static_cast<const void*>(&beta_f);
                cublasStatus_t cst = cublasLtMatmul(
                    plan->ctx->cublas_lt,
                    op.op_desc,
                    alpha_ptr,
                    op.gemm.b->ptr, op.layout_b,
                    op.gemm.a->ptr, op.layout_a,
                    beta_ptr,
                    op.gemm.c->ptr, op.layout_c,
                    op.gemm.c->ptr, op.layout_c,
                    op.has_algo ? &op.algo : nullptr,
                    plan->workspace_buf ? plan->workspace_buf->ptr : nullptr,
                    static_cast<size_t>(plan->workspace_bytes),
                    stream);
                nvtxRangePop();
                if (cst != CUBLAS_STATUS_SUCCESS) {
                    st = mx::detail::map_cublas_error(cst, "cublasLtMatmul");
                }
                break;
            }
            case PlanOpKind::RmsNorm:
                st = mx::kernels::launch_rmsnorm(
                    stream,
                    op.rmsnorm.dtype,
                    op.rmsnorm.x->ptr,
                    op.rmsnorm.weight->ptr,
                    op.rmsnorm.shift ? op.rmsnorm.shift->ptr : nullptr,
                    op.rmsnorm.scale ? op.rmsnorm.scale->ptr : nullptr,
                    op.rmsnorm.y->ptr,
                    op.rmsnorm.rows,
                    op.rmsnorm.hidden_dim,
                    op.rmsnorm.eps);
                break;
            case PlanOpKind::ResidualGate:
                st = mx::kernels::launch_residual_gate(
                    stream,
                    op.res_gate.dtype,
                    op.res_gate.x->ptr,
                    op.res_gate.residual->ptr,
                    op.res_gate.gate->ptr,
                    op.res_gate.out->ptr,
                    op.res_gate.rows,
                    op.res_gate.hidden_dim);
                break;
            case PlanOpKind::Situ:
                st = mx::kernels::launch_situ(
                    stream,
                    op.situ.dtype,
                    op.situ.up_gate->ptr,
                    op.situ.out->ptr,
                    op.situ.rows,
                    op.situ.ffn_dim);
                break;
            case PlanOpKind::SplitQkv:
                st = mx::kernels::launch_split_qkv(
                    stream,
                    op.split_qkv.dtype,
                    op.split_qkv.qkv->ptr,
                    op.split_qkv.q->ptr,
                    op.split_qkv.k->ptr,
                    op.split_qkv.v->ptr,
                    op.split_qkv.rows,
                    op.split_qkv.dim);
                break;
            case PlanOpKind::Rope:
                st = mx::kernels::launch_rope_apply(
                    stream,
                    op.rope.dtype,
                    op.rope.x->ptr,
                    op.rope.rope_sin_cos->ptr,
                    op.rope.out->ptr,
                    op.rope.seq_len,
                    op.rope.num_heads,
                    op.rope.head_dim);
                break;
            case PlanOpKind::Sdpa:
                st = mx::kernels::launch_sdpa(
                    stream,
                    op.sdpa.dtype,
                    op.sdpa.q->ptr,
                    op.sdpa.k->ptr,
                    op.sdpa.v->ptr,
                    op.sdpa.out->ptr,
                    op.sdpa.seq_len,
                    op.sdpa.num_heads,
                    op.sdpa.head_dim);
                break;
            case PlanOpKind::Fwht256:
                st = mx::kernels::launch_fwht256(
                    stream,
                    op.fwht256.dtype,
                    op.fwht256.x->ptr,
                    op.fwht256.out->ptr,
                    op.fwht256.rows,
                    op.fwht256.cols);
                break;
            case PlanOpKind::DequantI8:
                st = mx::kernels::launch_dequant_i8_rowwise(
                    stream,
                    op.dequant_i8.out_dtype,
                    static_cast<const int8_t*>(op.dequant_i8.weight_i8->ptr),
                    static_cast<const float*>(op.dequant_i8.weight_scale->ptr),
                    op.dequant_i8.out->ptr,
                    op.dequant_i8.rows,
                    op.dequant_i8.cols);
                break;
            case PlanOpKind::Silu:
                st = mx::kernels::launch_silu(stream, op.unary.dtype, op.unary.x->ptr, op.unary.out->ptr, op.unary.count);
                break;
            case PlanOpKind::AddBias:
                st = mx::kernels::launch_add_bias(
                    stream, op.add_bias.dtype, op.add_bias.x->ptr, op.add_bias.bias->ptr,
                    op.add_bias.out->ptr, op.add_bias.rows, op.add_bias.cols);
                break;
            case PlanOpKind::AddResidual:
                st = mx::kernels::launch_add_residual(
                    stream, op.binary.dtype, op.binary.a->ptr, op.binary.b->ptr, op.binary.out->ptr, op.binary.count);
                break;
            case PlanOpKind::SituPair:
                st = mx::kernels::launch_situ_pair(
                    stream, op.binary.dtype, op.binary.a->ptr, op.binary.b->ptr, op.binary.out->ptr, op.binary.count);
                break;
            case PlanOpKind::ConcatSeq:
                st = mx::kernels::launch_concat_seq(
                    stream, op.concat_seq.dtype, op.concat_seq.a->ptr, op.concat_seq.b->ptr,
                    op.concat_seq.out->ptr, op.concat_seq.count_a, op.concat_seq.count_b);
                break;
            case PlanOpKind::VaeUnpatch:
                st = mx::kernels::launch_vae_bn_unpatchify(
                    stream,
                    static_cast<const float*>(op.vae_unpatch.x->ptr),
                    static_cast<const float*>(op.vae_unpatch.bn_mean->ptr),
                    static_cast<const float*>(op.vae_unpatch.bn_var->ptr),
                    static_cast<float*>(op.vae_unpatch.out_nchw->ptr),
                    op.vae_unpatch.h, op.vae_unpatch.w, op.vae_unpatch.bn_eps, op.vae_unpatch.layout_tokens);
                break;
            case PlanOpKind::GroupNorm:
                st = mx::kernels::launch_groupnorm_nchw(
                    stream,
                    static_cast<const float*>(op.groupnorm.x->ptr),
                    static_cast<const float*>(op.groupnorm.weight->ptr),
                    static_cast<const float*>(op.groupnorm.bias->ptr),
                    static_cast<float*>(op.groupnorm.y->ptr),
                    op.groupnorm.c, op.groupnorm.h, op.groupnorm.w,
                    op.groupnorm.num_groups, op.groupnorm.eps, op.groupnorm.apply_silu);
                break;
            case PlanOpKind::Conv2d: {
                if (op.conv_use_gemm) {
                    const int32_t h = op.conv2d.h;
                    const int32_t w = op.conv2d.w;
                    const int32_t strip_h = op.conv_strip_h;
                    const float alpha = 1.0f;
                    const float beta = 0.0f;
                    const float* x_ptr = static_cast<const float*>(op.conv2d.x->ptr);
                    const float* w_ptr = static_cast<const float*>(op.conv2d.weight->ptr);
                    float* y_ptr = static_cast<float*>(op.conv2d.y->ptr);
                    float* col_ptr = plan->conv_im2col_buf ? static_cast<float*>(plan->conv_im2col_buf->ptr) : nullptr;

                    nvtxRangePushA(op.conv2d.ksize == 3 ? "vae.conv2d_k3_tf32" : "vae.conv2d_k1_tf32");
                    for (int32_t h_start = 0; h_start < h; h_start += strip_h) {
                        const void* col_src = nullptr;
                        if (op.conv2d.ksize > 1 || op.conv2d.pad > 0) {
                            st = mx::kernels::launch_im2col_nchw_strip(
                                stream, x_ptr, col_ptr, op.conv2d.c_in, h, w, h_start, strip_h,
                                op.conv2d.ksize, op.conv2d.pad);
                            if (st != MX_STATUS_OK) break;
                            col_src = col_ptr;
                        } else {
                            col_src = x_ptr;
                        }
                        float* y_strip = y_ptr + static_cast<size_t>(h_start) * w;
                        cublasStatus_t cst = cublasLtMatmul(
                            plan->ctx->cublas_lt,
                            op.op_desc,
                            &alpha,
                            col_src, op.layout_a,
                            w_ptr,   op.layout_b,
                            &beta,
                            y_strip, op.layout_c,
                            y_strip, op.layout_c,
                            &op.algo,
                            plan->workspace_buf ? plan->workspace_buf->ptr : nullptr,
                            static_cast<size_t>(plan->workspace_bytes),
                            stream);
                        if (cst != CUBLAS_STATUS_SUCCESS) {
                            st = mx::detail::map_cublas_error(cst, "cublasLtMatmul(Conv2d)");
                            break;
                        }
                    }
                    if (st == MX_STATUS_OK && op.conv2d.bias != nullptr) {
                        st = mx::kernels::launch_add_bias_nchw(
                            stream, y_ptr, static_cast<const float*>(op.conv2d.bias->ptr),
                            op.conv2d.c_out, h, w);
                    }
                    nvtxRangePop();
                } else {
                    st = mx::kernels::launch_conv2d_nchw(
                        stream,
                        static_cast<const float*>(op.conv2d.x->ptr),
                        static_cast<const float*>(op.conv2d.weight->ptr),
                        op.conv2d.bias ? static_cast<const float*>(op.conv2d.bias->ptr) : nullptr,
                        static_cast<float*>(op.conv2d.y->ptr),
                        op.conv2d.c_in, op.conv2d.c_out, op.conv2d.h, op.conv2d.w, op.conv2d.ksize, op.conv2d.pad);
                }
                break;
            }
            case PlanOpKind::Upsample2x:
                if (op.upsample2x.reserved[0] == static_cast<uint64_t>(MX_DTYPE_BF16)) {
                    st = mx::kernels::launch_upsample_2x_nchw_bf16(
                        stream,
                        op.upsample2x.x->ptr,
                        op.upsample2x.y->ptr,
                        op.upsample2x.c, op.upsample2x.h, op.upsample2x.w);
                } else {
                    st = mx::kernels::launch_upsample_2x_nchw(
                        stream,
                        static_cast<const float*>(op.upsample2x.x->ptr),
                        static_cast<float*>(op.upsample2x.y->ptr),
                        op.upsample2x.c, op.upsample2x.h, op.upsample2x.w);
                }
                break;
            case PlanOpKind::VaeAttn: {
                if (op.attn_use_gemm) {
                    const int32_t c = op.vae_attn.c;
                    const int32_t L = op.vae_attn.spatial_len;
                    const int32_t bq = op.attn_chunk_q;
                    const float scale = 1.0f / std::sqrt(static_cast<float>(c));
                    const float one = 1.0f;
                    const float zero = 0.0f;
                    const float* q_ptr = static_cast<const float*>(op.vae_attn.q->ptr);
                    const float* k_ptr = static_cast<const float*>(op.vae_attn.k->ptr);
                    const float* v_ptr = static_cast<const float*>(op.vae_attn.v->ptr);
                    float* out_ptr = static_cast<float*>(op.vae_attn.out->ptr);
                    float* s_buf = static_cast<float*>(plan->conv_im2col_buf->ptr);

                    nvtxRangePushA("vae.spatial_attn_tf32");
                    for (int32_t q_start = 0; q_start < L; q_start += bq) {
                        // GEMM 1: S^T [L, bq] = scale * K^T [L, C] @ Q_chunk [C, bq]
                        cublasStatus_t cst = cublasLtMatmul(
                            plan->ctx->cublas_lt, op.op_desc,
                            &scale, k_ptr, op.layout_a, q_ptr + q_start, op.layout_b,
                            &zero, s_buf, op.layout_c, s_buf, op.layout_c,
                            &op.algo, plan->workspace_buf->ptr, static_cast<size_t>(plan->workspace_bytes), stream);
                        if (cst != CUBLAS_STATUS_SUCCESS) {
                            st = mx::detail::map_cublas_error(cst, "vae_attn QK");
                            break;
                        }
                        st = mx::kernels::launch_row_softmax_f32(stream, s_buf, bq, L);
                        if (st != MX_STATUS_OK) break;
                        // GEMM 2: Out_chunk^T [bq, C] = S [bq, L] @ V^T [L, C]
                        cst = cublasLtMatmul(
                            plan->ctx->cublas_lt, op.op_desc2,
                            &one, s_buf, op.layout_a2, v_ptr, op.layout_b2,
                            &zero, out_ptr + q_start, op.layout_c2, out_ptr + q_start, op.layout_c2,
                            &op.algo2, plan->workspace_buf->ptr, static_cast<size_t>(plan->workspace_bytes), stream);
                        if (cst != CUBLAS_STATUS_SUCCESS) {
                            st = mx::detail::map_cublas_error(cst, "vae_attn PV");
                            break;
                        }
                    }
                    nvtxRangePop();
                } else {
                    st = mx::kernels::launch_vae_spatial_attn(
                        stream,
                        static_cast<const float*>(op.vae_attn.q->ptr),
                        static_cast<const float*>(op.vae_attn.k->ptr),
                        static_cast<const float*>(op.vae_attn.v->ptr),
                        static_cast<float*>(op.vae_attn.out->ptr),
                        op.vae_attn.c, op.vae_attn.spatial_len);
                }
                break;
            }
            case PlanOpKind::NchwToNhwc:
                st = mx::kernels::launch_nchw_to_nhwc_rgb01(
                    stream,
                    static_cast<const float*>(op.nchw_to_nhwc.x_nchw->ptr),
                    static_cast<float*>(op.nchw_to_nhwc.y_nhwc->ptr),
                    op.nchw_to_nhwc.h, op.nchw_to_nhwc.w);
                break;
            case PlanOpKind::Fwht256QuantI8:
                st = mx::kernels::launch_fwht256_quant_i8(
                    stream,
                    op.fwht_qi8.in_dtype,
                    op.fwht_qi8.x->ptr,
                    static_cast<int8_t*>(op.fwht_qi8.out_i8->ptr),
                    static_cast<float*>(op.fwht_qi8.out_scale->ptr),
                    op.fwht_qi8.rows, op.fwht_qi8.cols);
                break;
            case PlanOpKind::Fwht256QuantI8RmsNorm:
                st = mx::kernels::launch_fwht256_quant_i8_rmsnorm(
                    stream,
                    MX_DTYPE_BF16,
                    op.fwht_qi8_rmsnorm.x->ptr,
                    op.fwht_qi8_rmsnorm.norm_weight->ptr,
                    static_cast<int8_t*>(op.fwht_qi8_rmsnorm.out_i8->ptr),
                    static_cast<float*>(op.fwht_qi8_rmsnorm.out_scale->ptr),
                    op.fwht_qi8_rmsnorm.rows, op.fwht_qi8_rmsnorm.cols, op.fwht_qi8_rmsnorm.eps);
                break;
            case PlanOpKind::Fwht256QuantI8Swiglu:
                st = mx::kernels::launch_fwht256_quant_i8_swiglu(
                    stream,
                    MX_DTYPE_BF16,
                    op.fwht_qi8_swiglu.gate->ptr,
                    op.fwht_qi8_swiglu.up->ptr,
                    static_cast<int8_t*>(op.fwht_qi8_swiglu.out_i8->ptr),
                    static_cast<float*>(op.fwht_qi8_swiglu.out_scale->ptr),
                    op.fwht_qi8_swiglu.rows, op.fwht_qi8_swiglu.cols);
                break;
            case PlanOpKind::DequantI32:
                st = mx::kernels::launch_dequant_i32_to_out(
                    stream,
                    op.dequant_i32.out_dtype,
                    static_cast<const int32_t*>(op.dequant_i32.c_i32->ptr),
                    static_cast<const float*>(op.dequant_i32.x_scale->ptr),
                    static_cast<const float*>(op.dequant_i32.w_scale->ptr),
                    op.dequant_i32.out->ptr,
                    op.dequant_i32.rows, op.dequant_i32.cols);
                break;
            case PlanOpKind::DequantW4A8:
                st = mx::kernels::launch_dequant_asym_w4a8(
                    stream,
                    op.dequant_w4a8.out_dtype,
                    static_cast<const uint8_t*>(op.dequant_w4a8.weight_packed->ptr),
                    static_cast<const float*>(op.dequant_w4a8.codebook->ptr),
                    static_cast<const float*>(op.dequant_w4a8.s_channel->ptr),
                    static_cast<const uint8_t*>(op.dequant_w4a8.s_rel_fp8->ptr),
                    op.dequant_w4a8.out->ptr,
                    op.dequant_w4a8.rows, op.dequant_w4a8.cols);
                break;
            case PlanOpKind::SwigluPair:
                st = mx::kernels::launch_swiglu_pair(
                    stream, op.binary.dtype, op.binary.a->ptr, op.binary.b->ptr, op.binary.out->ptr, op.binary.count);
                break;
            case PlanOpKind::Conv1dK4:
                st = mx::kernels::launch_causal_conv1d_k4_silu(
                    stream, op.conv1d_k4.dtype, op.conv1d_k4.x->ptr, op.conv1d_k4.weight->ptr,
                    op.conv1d_k4.out->ptr, op.conv1d_k4.seq_len, op.conv1d_k4.channels);
                break;
            case PlanOpKind::RmsNormUnitOffset:
                st = mx::kernels::launch_rmsnorm_unit_offset(
                    stream, op.rmsnorm.x->ptr, op.rmsnorm.weight->ptr, op.rmsnorm.y->ptr,
                    op.rmsnorm.rows, op.rmsnorm.hidden_dim, op.rmsnorm.eps);
                break;
            case PlanOpKind::EmbedI8:
                st = mx::kernels::launch_embed_lookup_i8(
                    stream,
                    static_cast<const int32_t*>(op.embed_i8.token_ids->ptr),
                    static_cast<const int8_t*>(op.embed_i8.weight_i8->ptr),
                    static_cast<const float*>(op.embed_i8.weight_scale->ptr),
                    op.embed_i8.out->ptr,
                    op.embed_i8.seq_len, op.embed_i8.hidden_dim, op.embed_i8.vocab_size);
                break;
            case PlanOpKind::DeltaNet:
                st = mx::kernels::launch_gated_deltanet(
                    stream,
                    op.deltanet.qkv_conv->ptr, op.deltanet.z_gate->ptr,
                    op.deltanet.a_in->ptr, op.deltanet.b_in->ptr,
                    static_cast<const float*>(op.deltanet.a_log->ptr),
                    op.deltanet.dt_bias->ptr,
                    static_cast<const float*>(op.deltanet.norm_w->ptr),
                    op.deltanet.out->ptr, op.deltanet.seq_len);
                break;
            case PlanOpKind::Qwen35Gqa:
                st = mx::kernels::launch_qwen35_causal_gqa(
                    stream,
                    op.qwen35_gqa.q_and_gate->ptr, op.qwen35_gqa.k_all->ptr, op.qwen35_gqa.v_all->ptr,
                    op.qwen35_gqa.q_norm_w->ptr, op.qwen35_gqa.k_norm_w->ptr,
                    op.qwen35_gqa.out->ptr, op.qwen35_gqa.seq_len);
                break;
            case PlanOpKind::EmbedBf16:
                st = mx::kernels::launch_embed_bf16(
                    stream,
                    op.embed_bf16.ids ? static_cast<const int32_t*>(op.embed_bf16.ids->ptr) : nullptr,
                    op.embed_bf16.table->ptr,
                    op.embed_bf16.out->ptr,
                    op.embed_bf16.seq_len, op.embed_bf16.dim, op.embed_bf16.vocab_size, op.embed_bf16.base);
                break;
            case PlanOpKind::StateInject:
                st = mx::kernels::launch_state_inject(
                    stream,
                    op.state_inject.x->ptr,
                    op.state_inject.initial ? op.state_inject.initial->ptr : nullptr,
                    op.state_inject.write_raw->ptr,
                    op.state_inject.scale->ptr,
                    op.state_inject.decay->ptr,
                    op.state_inject.out->ptr,
                    op.state_inject.rows, op.state_inject.hidden_dim, op.state_inject.first, op.state_inject.eps);
                break;
            case PlanOpKind::Conv1dK4State:
                st = mx::kernels::launch_conv1d_k4_silu_state(
                    stream,
                    op.conv1d_k4_state.x->ptr, op.conv1d_k4_state.weight->ptr,
                    op.conv1d_k4_state.state->ptr, op.conv1d_k4_state.out->ptr,
                    op.conv1d_k4_state.seq_len, op.conv1d_k4_state.channels);
                break;
            case PlanOpKind::DeltaNetState:
                st = mx::kernels::launch_deltanet_state(
                    stream,
                    op.deltanet_state.qkv_conv->ptr, op.deltanet_state.z_gate->ptr,
                    op.deltanet_state.a_in->ptr, op.deltanet_state.b_in->ptr,
                    op.deltanet_state.a_log->ptr, op.deltanet_state.dt_bias->ptr,
                    op.deltanet_state.norm_w->ptr,
                    static_cast<float*>(op.deltanet_state.state->ptr),
                    op.deltanet_state.out->ptr, op.deltanet_state.seq_len);
                break;
            case PlanOpKind::GqaAttnCache:
                st = mx::kernels::launch_gqa_attn_cache(
                    stream,
                    op.gqa_attn_cache.q_and_gate->ptr, op.gqa_attn_cache.k_in->ptr, op.gqa_attn_cache.v_in->ptr,
                    op.gqa_attn_cache.q_norm_w->ptr, op.gqa_attn_cache.k_norm_w->ptr,
                    op.gqa_attn_cache.k_cache->ptr, op.gqa_attn_cache.v_cache->ptr,
                    op.gqa_attn_cache.out->ptr,
                    op.gqa_attn_cache.q_rot_out ? op.gqa_attn_cache.q_rot_out->ptr : nullptr,
                    op.gqa_attn_cache.seq_len, op.gqa_attn_cache.start_pos,
                    op.gqa_attn_cache.capacity, op.gqa_attn_cache.causal,
                    op.gqa_attn_cache.pos_buf ? static_cast<const int32_t*>(op.gqa_attn_cache.pos_buf->ptr)
                                              : nullptr);
                break;
            case PlanOpKind::LogitsGemvBf16:
                st = mx::kernels::launch_logits_gemv_bf16(
                    stream,
                    op.logits_gemv.x->ptr,
                    op.logits_gemv.table->ptr,
                    op.logits_gemv.out->ptr,
                    op.logits_gemv.rows,
                    op.logits_gemv.k);
                break;
            case PlanOpKind::ConcatCols: {
                const void* srcs[4] = {
                    op.concat_cols.src0 ? op.concat_cols.src0->ptr : nullptr,
                    op.concat_cols.src1 ? op.concat_cols.src1->ptr : nullptr,
                    op.concat_cols.src2 ? op.concat_cols.src2->ptr : nullptr,
                    op.concat_cols.src3 ? op.concat_cols.src3->ptr : nullptr,
                };
                st = mx::kernels::launch_concat_cols_bf16(
                    stream, srcs, op.concat_cols.src_cols, op.concat_cols.num_src,
                    op.concat_cols.out->ptr, op.concat_cols.rows, op.concat_cols.total_cols);
                break;
            }
            case PlanOpKind::SeqFlip:
                st = mx::kernels::launch_seq_flip_bf16(
                    stream, op.seq_flip.x->ptr, op.seq_flip.out->ptr,
                    op.seq_flip.seq_len, op.seq_flip.width);
                break;
            case PlanOpKind::FoldedSnake:
                st = mx::kernels::launch_folded_snake_f32(
                    stream,
                    static_cast<const float*>(op.folded_snake.x->ptr),
                    static_cast<const float*>(op.folded_snake.alpha->ptr),
                    static_cast<const float*>(op.folded_snake.inverse_beta->ptr),
                    static_cast<float*>(op.folded_snake.out->ptr),
                    op.folded_snake.channels, op.folded_snake.height, op.folded_snake.width,
                    op.folded_snake.mode);
                break;
            case PlanOpKind::ConvTranspose2d:
                st = mx::kernels::launch_conv_transpose2d_f32(
                    stream,
                    static_cast<const float*>(op.conv_transpose2d.x->ptr),
                    static_cast<const float*>(op.conv_transpose2d.weight->ptr),
                    op.conv_transpose2d.bias ? static_cast<const float*>(op.conv_transpose2d.bias->ptr) : nullptr,
                    static_cast<float*>(op.conv_transpose2d.out->ptr),
                    op.conv_transpose2d.c_in, op.conv_transpose2d.c_out,
                    op.conv_transpose2d.h_in, op.conv_transpose2d.w_in,
                    op.conv_transpose2d.k_h, op.conv_transpose2d.k_w,
                    op.conv_transpose2d.stride_h, op.conv_transpose2d.stride_w,
                    op.conv_transpose2d.pad_h, op.conv_transpose2d.pad_w);
                break;
            case PlanOpKind::UpsampleNearest:
                st = mx::kernels::launch_upsample_nearest_f32(
                    stream,
                    static_cast<const float*>(op.upsample_nearest.x->ptr),
                    static_cast<float*>(op.upsample_nearest.out->ptr),
                    op.upsample_nearest.channels, op.upsample_nearest.h_in, op.upsample_nearest.w_in,
                    op.upsample_nearest.scale_h, op.upsample_nearest.scale_w);
                break;
            case PlanOpKind::CopySubmatrix:
                st = mx::kernels::launch_copy_submatrix_bf16(
                    stream, op.copy_submatrix.src->ptr, op.copy_submatrix.out->ptr,
                    op.copy_submatrix.rows, op.copy_submatrix.cols, op.copy_submatrix.src_stride_cols,
                    op.copy_submatrix.src_row_offset, op.copy_submatrix.src_col_offset);
                break;
            case PlanOpKind::SplitTranspose:
                st = mx::kernels::launch_split_transpose_f32(
                    stream,
                    static_cast<const float*>(op.split_transpose.x->ptr),
                    static_cast<float*>(op.split_transpose.out->ptr),
                    op.split_transpose.outer, op.split_transpose.inner, op.split_transpose.frames);
                break;
            case PlanOpKind::PhaseScatter:
                st = mx::kernels::launch_phase_scatter_f32(
                    stream,
                    static_cast<const float*>(op.phase_scatter.src->ptr),
                    static_cast<float*>(op.phase_scatter.out->ptr),
                    op.phase_scatter.c_out, op.phase_scatter.h_in, op.phase_scatter.w_in,
                    op.phase_scatter.stride_h, op.phase_scatter.stride_w,
                    op.phase_scatter.phase_h, op.phase_scatter.phase_w);
                break;
            case PlanOpKind::NhwcToNchw:
                st = mx::kernels::launch_nhwc_rgb01_to_nchw_neg11(
                    stream,
                    static_cast<const float*>(op.nchw_to_nhwc.x_nchw->ptr),
                    static_cast<float*>(op.nchw_to_nhwc.y_nhwc->ptr),
                    op.nchw_to_nhwc.h, op.nchw_to_nhwc.w);
                break;
            case PlanOpKind::VaePatchify:
                st = mx::kernels::launch_vae_patchify_bn_norm(
                    stream,
                    static_cast<const float*>(op.vae_unpatch.x->ptr),
                    static_cast<const float*>(op.vae_unpatch.bn_mean->ptr),
                    static_cast<const float*>(op.vae_unpatch.bn_var->ptr),
                    static_cast<float*>(op.vae_unpatch.out_nchw->ptr),
                    op.vae_unpatch.h, op.vae_unpatch.w, op.vae_unpatch.bn_eps);
                break;
            case PlanOpKind::Conv2dS2: {
                const int32_t h_in = op.conv2d.h;
                const int32_t w_in = op.conv2d.w;
                const int32_t h_out = h_in >> 1;
                const int32_t w_out = w_in >> 1;
                const int32_t strip_h = op.conv_strip_h;
                const float alpha = 1.0f;
                const float beta = 0.0f;
                const float* x_ptr = static_cast<const float*>(op.conv2d.x->ptr);
                const float* w_ptr = static_cast<const float*>(op.conv2d.weight->ptr);
                float* y_ptr = static_cast<float*>(op.conv2d.y->ptr);
                float* col_ptr = static_cast<float*>(plan->conv_im2col_buf->ptr);

                nvtxRangePushA("vae.conv2d_k3s2_tf32");
                for (int32_t h_start = 0; h_start < h_out; h_start += strip_h) {
                    st = mx::kernels::launch_im2col_nchw_k3s2_asym(
                        stream, x_ptr, col_ptr, op.conv2d.c_in, h_in, w_in, h_start, strip_h);
                    if (st != MX_STATUS_OK) break;
                    float* y_strip = y_ptr + static_cast<size_t>(h_start) * w_out;
                    cublasStatus_t cst = cublasLtMatmul(
                        plan->ctx->cublas_lt, op.op_desc,
                        &alpha, col_ptr, op.layout_a, w_ptr, op.layout_b,
                        &beta, y_strip, op.layout_c, y_strip, op.layout_c,
                        &op.algo, plan->workspace_buf->ptr, static_cast<size_t>(plan->workspace_bytes), stream);
                    if (cst != CUBLAS_STATUS_SUCCESS) {
                        st = mx::detail::map_cublas_error(cst, "cublasLtMatmul(Conv2dS2)");
                        break;
                    }
                }
                if (st == MX_STATUS_OK && op.conv2d.bias != nullptr) {
                    st = mx::kernels::launch_add_bias_nchw(
                        stream, y_ptr, static_cast<const float*>(op.conv2d.bias->ptr),
                        op.conv2d.c_out, h_out, w_out);
                }
                nvtxRangePop();
                break;
            }
            case PlanOpKind::LayerNorm:
                nvtxRangePushA("media.layernorm");
                st = mx::kernels::launch_layernorm_bf16(
                    stream, op.layernorm.x->ptr,
                    op.layernorm.weight ? op.layernorm.weight->ptr : nullptr,
                    op.layernorm.bias ? op.layernorm.bias->ptr : nullptr,
                    op.layernorm.shift ? op.layernorm.shift->ptr : nullptr,
                    op.layernorm.scale ? op.layernorm.scale->ptr : nullptr,
                    op.layernorm.y->ptr,
                    op.layernorm.rows, op.layernorm.hidden_dim, op.layernorm.eps);
                nvtxRangePop();
                break;
            case PlanOpKind::Gelu:
                nvtxRangePushA("media.gelu");
                st = mx::kernels::launch_gelu_bf16(
                    stream, op.unary.x->ptr, op.unary.out->ptr, op.unary.count);
                nvtxRangePop();
                break;
            case PlanOpKind::Tanh:
                nvtxRangePushA("act.tanh");
                st = mx::kernels::launch_tanh(
                    stream, op.unary.dtype, op.unary.x->ptr, op.unary.out->ptr, op.unary.count);
                nvtxRangePop();
                break;
            case PlanOpKind::RopeInterleaved:
                nvtxRangePushA("rope.interleaved");
                st = mx::kernels::launch_rope_interleaved(
                    stream, op.rope.dtype, op.rope.x->ptr,
                    static_cast<const float*>(op.rope.rope_sin_cos->ptr),
                    op.rope.out->ptr, op.rope.seq_len, op.rope.num_heads, op.rope.head_dim);
                nvtxRangePop();
                break;
            case PlanOpKind::GqaSdpa:
                nvtxRangePushA("attn.gqa_sdpa");
                st = mx::kernels::launch_gqa_sdpa(
                    stream, op.gqa_sdpa.dtype,
                    op.gqa_sdpa.q->ptr, op.gqa_sdpa.k->ptr, op.gqa_sdpa.v->ptr, op.gqa_sdpa.out->ptr,
                    op.gqa_sdpa.seq_len, op.gqa_sdpa.num_q_heads, op.gqa_sdpa.num_kv_heads,
                    op.gqa_sdpa.head_dim, op.gqa_sdpa.is_causal);
                nvtxRangePop();
                break;
            case PlanOpKind::SvdqInt4DequantBf16:
                nvtxRangePushA("quant.svdq_int4_dequant_bf16");
                st = mx::kernels::launch_svdq_int4_dequant_bf16(
                    stream,
                    static_cast<const int8_t*>(op.svdq_int4.qweight->ptr),
                    op.svdq_int4.wscales->ptr,
                    op.svdq_int4.smooth_factor ? op.svdq_int4.smooth_factor->ptr : nullptr,
                    op.svdq_int4.out->ptr,
                    op.svdq_int4.rows,
                    op.svdq_int4.cols,
                    op.svdq_int4.group_size);
                nvtxRangePop();
                break;
            case PlanOpKind::GegluPair:
                nvtxRangePushA("media.geglu_pair");
                st = mx::kernels::launch_geglu_pair_bf16(
                    stream, op.binary.a->ptr, op.binary.b->ptr, op.binary.out->ptr, op.binary.count);
                nvtxRangePop();
                break;
            case PlanOpKind::Conv1d:
                nvtxRangePushA("media.conv1d");
                st = mx::kernels::launch_conv1d(
                    stream, op.conv1d.dtype,
                    op.conv1d.x->ptr, op.conv1d.weight->ptr,
                    op.conv1d.bias ? op.conv1d.bias->ptr : nullptr,
                    op.conv1d.y->ptr,
                    op.conv1d.c_in, op.conv1d.c_out, op.conv1d.l_in, op.conv1d.ksize,
                    op.conv1d.stride, op.conv1d.pad, op.conv1d.dilation, op.conv1d.apply_gelu);
                nvtxRangePop();
                break;
            case PlanOpKind::CrossAttn:
                nvtxRangePushA("media.cross_attn");
                st = mx::kernels::launch_cross_attn_bf16(
                    stream, op.cross_attn.q->ptr, op.cross_attn.k->ptr, op.cross_attn.v->ptr,
                    op.cross_attn.attn_bias ? static_cast<const float*>(op.cross_attn.attn_bias->ptr) : nullptr,
                    op.cross_attn.out->ptr,
                    op.cross_attn.seq_q, op.cross_attn.seq_kv,
                    op.cross_attn.num_heads, op.cross_attn.head_dim, op.cross_attn.scale);
                nvtxRangePop();
                break;
            case PlanOpKind::Snake:
                nvtxRangePushA("audio.snake");
                st = mx::kernels::launch_snake_f32(
                    stream,
                    static_cast<const float*>(op.snake.x->ptr),
                    static_cast<const float*>(op.snake.alpha->ptr),
                    static_cast<float*>(op.snake.y->ptr),
                    op.snake.channels, op.snake.length);
                nvtxRangePop();
                break;
            case PlanOpKind::DequantQ4KM:
                nvtxRangePushA("quant.dequant_q4_k_m");
                st = mx::kernels::launch_dequant_q4_k_m_bf16(
                    stream,
                    static_cast<const uint8_t*>(op.dequant_q4km.blocks->ptr),
                    op.dequant_q4km.out->ptr,
                    op.dequant_q4km.num_blocks);
                nvtxRangePop();
                break;
            case PlanOpKind::Conv3dCausal:
                nvtxRangePushA(op.conv_use_gemm ? "video.conv3d_causal.cublaslt_bf16" : "video.conv3d_causal");
                if (op.conv_use_gemm && plan->conv_im2col_buf != nullptr) {
                    // Audit D10: causal 3D im2col + cuBLASLt BF16 Tensor Core GEMM across all c_out simultaneously
                    const int32_t hw = op.conv3d_causal.h * op.conv3d_causal.w;
                    const float alpha = 1.0f;
                    const float beta = 0.0f;
                    auto* y_base = static_cast<uint16_t*>(op.conv3d_causal.y->ptr);
                    for (int32_t t = 0; t < op.conv3d_causal.t_len; ++t) {
                        st = mx::kernels::launch_im2col_conv3d_causal_bf16(
                            stream,
                            op.conv3d_causal.x->ptr,
                            plan->conv_im2col_buf->ptr,
                            op.conv3d_causal.c_in,
                            op.conv3d_causal.t_len,
                            t,
                            op.conv3d_causal.h,
                            op.conv3d_causal.w,
                            op.conv3d_causal.kt,
                            op.conv3d_causal.kh,
                            op.conv3d_causal.kw,
                            op.conv3d_causal.pad_h,
                            op.conv3d_causal.pad_w);
                        if (st != MX_STATUS_OK) break;
                        void* y_slice = static_cast<void*>(y_base + static_cast<int64_t>(t) * hw);
                        cublasStatus_t cst = cublasLtMatmul(
                            plan->ctx->cublas_lt,
                            op.op_desc,
                            &alpha,
                            plan->conv_im2col_buf->ptr, op.layout_a,
                            op.conv3d_causal.weight->ptr, op.layout_b,
                            &beta,
                            y_slice, op.layout_c,
                            y_slice, op.layout_c,
                            op.has_algo ? &op.algo : nullptr,
                            plan->workspace_buf ? plan->workspace_buf->ptr : nullptr,
                            static_cast<size_t>(plan->workspace_bytes),
                            stream);
                        if (cst != CUBLAS_STATUS_SUCCESS) {
                            st = mx::detail::map_cublas_error(cst, "conv3d_causal cublasLtMatmul");
                            break;
                        }
                    }
                    if (st == MX_STATUS_OK && op.conv3d_causal.bias != nullptr) {
                        st = mx::kernels::launch_add_bias_bf16_chw(
                            stream,
                            op.conv3d_causal.y->ptr,
                            op.conv3d_causal.bias->ptr,
                            op.conv3d_causal.c_out,
                            op.conv3d_causal.t_len * hw);
                    }
                } else {
                    st = mx::kernels::launch_conv3d_causal_bf16(
                        stream, op.conv3d_causal.x->ptr, op.conv3d_causal.weight->ptr,
                        op.conv3d_causal.bias ? op.conv3d_causal.bias->ptr : nullptr,
                        op.conv3d_causal.y->ptr,
                        op.conv3d_causal.c_in, op.conv3d_causal.c_out,
                        op.conv3d_causal.t_len, op.conv3d_causal.h, op.conv3d_causal.w,
                        op.conv3d_causal.kt, op.conv3d_causal.kh, op.conv3d_causal.kw,
                        op.conv3d_causal.pad_h, op.conv3d_causal.pad_w);
                }
                nvtxRangePop();
                break;
            case PlanOpKind::CustomOp:
                nvtxRangePushA("plan.custom_op");
                if (op.custom_op_fn == nullptr) {
                    st = MX_ERR_UNSUPPORTED;
                } else {
                    st = op.custom_op_fn(
                        static_cast<void*>(stream),
                        op.custom_user_data.empty() ? nullptr : op.custom_user_data.data(),
                        op.custom_num_buffers,
                        op.custom_device_ptrs.data());
                }
                nvtxRangePop();
                break;
            case PlanOpKind::PtxKernel: {
                nvtxRangePushA("plan.ptx_kernel");
                const auto& drv = mx::platform::get_cuda_driver_api();
                if (!drv.is_ready() || op.ptx_function == nullptr) {
                    st = MX_ERR_UNSUPPORTED;
                } else {
                    std::array<void*, 24> kernel_params{};
                    uint32_t p = 0;
                    for (uint32_t i = 0; i < op.ptx_num_buffers; ++i) {
                        kernel_params[p++] = const_cast<void**>(&op.ptx_device_ptrs[i]);
                    }
                    for (uint32_t i = 0; i < op.ptx_scalar_count; ++i) {
                        kernel_params[p++] = const_cast<uint8_t*>(op.ptx_scalar_bytes.data() + op.ptx_scalar_offsets[i]);
                    }
                    const int32_t cu_res = drv.launch_kernel(
                        op.ptx_function,
                        op.ptx_grid[0], op.ptx_grid[1], op.ptx_grid[2],
                        op.ptx_block[0], op.ptx_block[1], op.ptx_block[2],
                        op.ptx_shared_mem,
                        static_cast<void*>(stream),
                        kernel_params.data(),
                        nullptr);
                    if (cu_res != 0) {
                        char errbuf[128];
                        std::snprintf(errbuf, sizeof(errbuf), "cuLaunchKernel failed with CUresult=%d", cu_res);
                        mx::detail::set_last_error(errbuf);
                        st = MX_ERR_CUDA_RECOVERABLE;
                    }
                }
                nvtxRangePop();
                break;
            }
            case PlanOpKind::SdpaMasked:
                nvtxRangePushA("attn.sdpa_masked");
                st = mx::kernels::launch_sdpa(
                    stream,
                    op.sdpa_masked.dtype,
                    op.sdpa_masked.q->ptr,
                    op.sdpa_masked.k->ptr,
                    op.sdpa_masked.v->ptr,
                    op.sdpa_masked.out->ptr,
                    op.sdpa_masked.seq_len,
                    op.sdpa_masked.num_heads,
                    op.sdpa_masked.head_dim,
                    op.sdpa_masked.valid_seq_len_i32
                        ? static_cast<const int32_t*>(op.sdpa_masked.valid_seq_len_i32->ptr)
                        : nullptr);
                nvtxRangePop();
                break;
        }
        if (st != MX_STATUS_OK) {
            const int idx = static_cast<int>(&op - plan->ops.data());
            const int k1 = idx >= 1 ? static_cast<int>(plan->ops[idx - 1].kind) : -1;
            const int k2 = idx >= 2 ? static_cast<int>(plan->ops[idx - 2].kind) : -1;
            const int k3 = idx >= 3 ? static_cast<int>(plan->ops[idx - 3].kind) : -1;
            char msg[256];
            std::snprintf(msg, sizeof(msg), "plan op %d (kind=%d) failed with status %d rows=%d hidden=%d prev=%d,%d,%d",
                idx, static_cast<int>(op.kind), static_cast<int>(st),
                static_cast<int>(op.kind == PlanOpKind::RmsNormUnitOffset ? op.rmsnorm.rows : -1),
                static_cast<int>(op.kind == PlanOpKind::RmsNormUnitOffset ? op.rmsnorm.hidden_dim : -1),
                k1, k2, k3);
            mx::detail::set_last_error(msg);
            nvtxRangePop();
            return st;
        }
    }

    nvtxRangePop();
    return MX_STATUS_OK;
}

template <typename TDesc>
mx_status validate_plan_add(mx_plan plan, const TDesc* desc, const char* name) noexcept {
    mx::detail::set_last_error("");
    if (plan == nullptr || desc == nullptr) {
        mx::detail::set_last_error("plan or desc is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (plan->compiled) {
        mx::detail::set_last_error("cannot add ops to an already compiled plan");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->struct_size < sizeof(TDesc) || desc->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error(name);
        return MX_ERR_ABI_MISMATCH;
    }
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
    mx_status st = validate_plan_add(plan, desc, "mx_gemm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->m <= 0 || desc->n <= 0 || desc->k <= 0 ||
        desc->a == nullptr || desc->b == nullptr || desc->c == nullptr) {
        mx::detail::set_last_error("invalid GEMM dimensions or null buffer");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->quant_scheme != MX_QUANT_NONE) {
        mx::detail::set_last_error("quantized GEMM direct op not yet enabled; use fwht256 + dequant_i8 + gemm");
        return MX_ERR_UNSUPPORTED;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Gemm;
    op.segment_id = desc->segment_id;
    op.gemm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_rmsnorm(mx_plan plan, const mx_rmsnorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_rmsnorm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->hidden_dim <= 0 || desc->x == nullptr || desc->weight == nullptr || desc->y == nullptr) {
        mx::detail::set_last_error("invalid rmsnorm args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::RmsNorm;
    op.segment_id = desc->segment_id;
    op.rmsnorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_residual_gate(mx_plan plan, const mx_residual_gate_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_residual_gate_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->hidden_dim <= 0 ||
        desc->x == nullptr || desc->residual == nullptr || desc->gate == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid residual_gate args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::ResidualGate;
    op.segment_id = desc->segment_id;
    op.res_gate = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_situ(mx_plan plan, const mx_situ_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_situ_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->ffn_dim <= 0 || desc->up_gate == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid situ args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Situ;
    op.segment_id = desc->segment_id;
    op.situ = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_split_qkv(mx_plan plan, const mx_split_qkv_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_split_qkv_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->dim <= 0 ||
        desc->qkv == nullptr || desc->q == nullptr || desc->k == nullptr || desc->v == nullptr) {
        mx::detail::set_last_error("invalid split_qkv args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SplitQkv;
    op.segment_id = desc->segment_id;
    op.split_qkv = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_rope(mx_plan plan, const mx_rope_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_rope_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0 ||
        desc->x == nullptr || desc->rope_sin_cos == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid rope args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Rope;
    op.segment_id = desc->segment_id;
    op.rope = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_sdpa(mx_plan plan, const mx_sdpa_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_sdpa_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0 ||
        desc->q == nullptr || desc->k == nullptr || desc->v == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid sdpa args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Sdpa;
    op.segment_id = desc->segment_id;
    op.sdpa = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_fwht256(mx_plan plan, const mx_fwht256_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fwht256_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols % 256) != 0 ||
        desc->x == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid fwht256 args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fwht256;
    op.segment_id = desc->segment_id;
    op.fwht256 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_dequant_i8(mx_plan plan, const mx_dequant_i8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_i8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 ||
        desc->weight_i8 == nullptr || desc->weight_scale == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid dequant_i8 args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantI8;
    op.segment_id = desc->segment_id;
    op.dequant_i8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_silu(mx_plan plan, const mx_elem_unary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_unary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count <= 0 || desc->x == nullptr || desc->out == nullptr) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Silu;
    op.segment_id = desc->segment_id;
    op.unary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_add_bias(mx_plan plan, const mx_add_bias_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_add_bias_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || desc->x == nullptr || desc->bias == nullptr || desc->out == nullptr) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::AddBias;
    op.segment_id = desc->segment_id;
    op.add_bias = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_add_residual(mx_plan plan, const mx_elem_binary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count <= 0 || desc->a == nullptr || desc->b == nullptr || desc->out == nullptr) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::AddResidual;
    op.segment_id = desc->segment_id;
    op.binary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_situ_pair(mx_plan plan, const mx_elem_binary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count <= 0 || desc->a == nullptr || desc->b == nullptr || desc->out == nullptr) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SituPair;
    op.segment_id = desc->segment_id;
    op.binary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_concat_seq(mx_plan plan, const mx_concat_seq_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_concat_seq_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count_a <= 0 || desc->count_b <= 0 || desc->a == nullptr || desc->b == nullptr || desc->out == nullptr) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::ConcatSeq;
    op.segment_id = desc->segment_id;
    op.concat_seq = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_vae_unpatchify(mx_plan plan, const mx_vae_unpatch_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_vae_unpatch_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->h <= 0 || desc->w <= 0 || !desc->x || !desc->bn_mean || !desc->bn_var || !desc->out_nchw) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::VaeUnpatch;
    op.segment_id = desc->segment_id;
    op.vae_unpatch = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_groupnorm(mx_plan plan, const mx_groupnorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_groupnorm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c <= 0 || desc->h <= 0 || desc->w <= 0 || desc->num_groups <= 0 || !desc->x || !desc->weight || !desc->bias || !desc->y) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::GroupNorm;
    op.segment_id = desc->segment_id;
    op.groupnorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv2d(mx_plan plan, const mx_conv2d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv2d_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c_in <= 0 || desc->c_out <= 0 || desc->h <= 0 || desc->w <= 0 || !desc->x || !desc->weight || !desc->y) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv2d;
    op.segment_id = desc->segment_id;
    op.conv2d = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_upsample2x(mx_plan plan, const mx_upsample2x_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_upsample2x_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c <= 0 || desc->h <= 0 || desc->w <= 0 || !desc->x || !desc->y) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Upsample2x;
    op.segment_id = desc->segment_id;
    op.upsample2x = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_vae_attn(mx_plan plan, const mx_vae_attn_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_vae_attn_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c <= 0 || desc->spatial_len <= 0 || !desc->q || !desc->k || !desc->v || !desc->out) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::VaeAttn;
    op.segment_id = desc->segment_id;
    op.vae_attn = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_nchw_to_nhwc(mx_plan plan, const mx_nchw_to_nhwc_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_nchw_to_nhwc_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->h <= 0 || desc->w <= 0 || !desc->x_nchw || !desc->y_nhwc) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::NchwToNhwc;
    op.segment_id = desc->segment_id;
    op.nchw_to_nhwc = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_fwht256_quant_i8(mx_plan plan, const mx_fwht256_quant_i8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fwht256_quant_i8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols % 256) != 0 || !desc->x || !desc->out_i8 || !desc->out_scale) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fwht256QuantI8;
    op.segment_id = desc->segment_id;
    op.fwht_qi8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_fwht256_quant_i8_rmsnorm(mx_plan plan, const mx_fwht256_quant_i8_rmsnorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fwht256_quant_i8_rmsnorm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols % 256) != 0 || desc->cols > 8192 ||
        !desc->x || !desc->norm_weight || !desc->out_i8 || !desc->out_scale) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fwht256QuantI8RmsNorm;
    op.segment_id = desc->segment_id;
    op.fwht_qi8_rmsnorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_fwht256_quant_i8_swiglu(mx_plan plan, const mx_fwht256_quant_i8_swiglu_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fwht256_quant_i8_swiglu_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols % 256) != 0 || desc->cols > 8192 ||
        !desc->gate || !desc->up || !desc->out_i8 || !desc->out_scale) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fwht256QuantI8Swiglu;
    op.segment_id = desc->segment_id;
    op.fwht_qi8_swiglu = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_dequant_i32(mx_plan plan, const mx_dequant_i32_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_i32_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || !desc->c_i32 || !desc->x_scale || !desc->w_scale || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantI32;
    op.segment_id = desc->segment_id;
    op.dequant_i32 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_dequant_w4a8(mx_plan plan, const mx_dequant_w4a8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_w4a8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols % 16) != 0 ||
        !desc->weight_packed || !desc->codebook || !desc->s_channel || !desc->s_rel_fp8 || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantW4A8;
    op.segment_id = desc->segment_id;
    op.dequant_w4a8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_swiglu_pair(mx_plan plan, const mx_elem_binary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count <= 0 || !desc->a || !desc->b || !desc->out) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SwigluPair;
    op.segment_id = desc->segment_id;
    op.binary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv1d_k4(mx_plan plan, const mx_conv1d_k4_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv1d_k4_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->channels <= 0 || !desc->x || !desc->weight || !desc->out) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv1dK4;
    op.segment_id = desc->segment_id;
    op.conv1d_k4 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_rmsnorm_unit_offset(mx_plan plan, const mx_rmsnorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_rmsnorm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->hidden_dim <= 0 || !desc->x || !desc->weight || !desc->y) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::RmsNormUnitOffset;
    op.segment_id = desc->segment_id;
    op.rmsnorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_embed_i8(mx_plan plan, const mx_embed_i8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_embed_i8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->hidden_dim <= 0 || desc->vocab_size <= 0 ||
        !desc->token_ids || !desc->weight_i8 || !desc->weight_scale || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::EmbedI8;
    op.segment_id = desc->segment_id;
    op.embed_i8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_deltanet(mx_plan plan, const mx_deltanet_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_deltanet_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || !desc->qkv_conv || !desc->z_gate || !desc->a_in || !desc->b_in ||
        !desc->a_log || !desc->dt_bias || !desc->norm_w || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DeltaNet;
    op.segment_id = desc->segment_id;
    op.deltanet = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_qwen35_gqa(mx_plan plan, const mx_qwen35_gqa_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_qwen35_gqa_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || !desc->q_and_gate || !desc->k_all || !desc->v_all ||
        !desc->q_norm_w || !desc->k_norm_w || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Qwen35Gqa;
    op.segment_id = desc->segment_id;
    op.qwen35_gqa = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_embed_bf16(mx_plan plan, const mx_embed_bf16_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_embed_bf16_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->dim <= 0 || desc->vocab_size <= 0 || !desc->table || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::EmbedBf16;
    op.segment_id = desc->segment_id;
    op.embed_bf16 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_state_inject(mx_plan plan, const mx_state_inject_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_state_inject_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->hidden_dim <= 0 || !desc->x || !desc->write_raw || !desc->scale ||
        !desc->decay || !desc->out || (desc->first && !desc->initial)) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::StateInject;
    op.segment_id = desc->segment_id;
    op.state_inject = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv1d_k4_state(mx_plan plan, const mx_conv1d_k4_state_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv1d_k4_state_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->channels <= 0 || !desc->x || !desc->weight || !desc->state || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv1dK4State;
    op.segment_id = desc->segment_id;
    op.conv1d_k4_state = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_deltanet_state(mx_plan plan, const mx_deltanet_state_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_deltanet_state_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || !desc->qkv_conv || !desc->z_gate || !desc->a_in || !desc->b_in ||
        !desc->a_log || !desc->dt_bias || !desc->norm_w || !desc->state || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DeltaNetState;
    op.segment_id = desc->segment_id;
    op.deltanet_state = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_gqa_attn_cache(mx_plan plan, const mx_gqa_attn_cache_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_gqa_attn_cache_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->start_pos < 0 || desc->capacity <= 0 ||
        (!desc->pos_buf && desc->start_pos + desc->seq_len > desc->capacity) ||
        !desc->q_and_gate || !desc->k_in || !desc->v_in || !desc->q_norm_w || !desc->k_norm_w ||
        !desc->k_cache || !desc->v_cache || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::GqaAttnCache;
    op.segment_id = desc->segment_id;
    op.gqa_attn_cache = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_logits_gemv_bf16(mx_plan plan, const mx_logits_gemv_bf16_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_logits_gemv_bf16_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->k <= 0 || !desc->x || !desc->table || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::LogitsGemvBf16;
    op.segment_id = desc->segment_id;
    op.logits_gemv = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_concat_cols(mx_plan plan, const mx_concat_cols_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_concat_cols_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->total_cols <= 0 || desc->num_src <= 0 || desc->num_src > 4 || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    int32_t sum = 0;
    for (int32_t i = 0; i < desc->num_src; ++i) {
        if (desc->src_cols[i] <= 0) return MX_ERR_INVALID_ARGUMENT;
        sum += desc->src_cols[i];
    }
    if (sum != desc->total_cols) return MX_ERR_INVALID_ARGUMENT;
    if ((desc->num_src > 0 && !desc->src0) || (desc->num_src > 1 && !desc->src1) ||
        (desc->num_src > 2 && !desc->src2) || (desc->num_src > 3 && !desc->src3)) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::ConcatCols;
    op.segment_id = desc->segment_id;
    op.concat_cols = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_seq_flip(mx_plan plan, const mx_seq_flip_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_seq_flip_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->width <= 0 || !desc->x || !desc->out) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SeqFlip;
    op.segment_id = desc->segment_id;
    op.seq_flip = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_folded_snake(mx_plan plan, const mx_folded_snake_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_folded_snake_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->channels <= 0 || desc->height <= 0 || desc->width <= 0 || (desc->mode != 0 && desc->mode != 1) ||
        !desc->x || !desc->alpha || !desc->inverse_beta || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::FoldedSnake;
    op.segment_id = desc->segment_id;
    op.folded_snake = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv_transpose2d(mx_plan plan, const mx_conv_transpose2d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv_transpose2d_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c_in <= 0 || desc->c_out <= 0 || desc->h_in <= 0 || desc->w_in <= 0 ||
        desc->k_h <= 0 || desc->k_w <= 0 || desc->stride_h <= 0 || desc->stride_w <= 0 ||
        desc->pad_h < 0 || desc->pad_w < 0 || !desc->x || !desc->weight || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::ConvTranspose2d;
    op.segment_id = desc->segment_id;
    op.conv_transpose2d = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_upsample_nearest(mx_plan plan, const mx_upsample_nearest_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_upsample_nearest_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->channels <= 0 || desc->h_in <= 0 || desc->w_in <= 0 ||
        desc->scale_h <= 0 || desc->scale_w <= 0 || !desc->x || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::UpsampleNearest;
    op.segment_id = desc->segment_id;
    op.upsample_nearest = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_copy_submatrix(mx_plan plan, const mx_copy_submatrix_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_copy_submatrix_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || desc->src_stride_cols < desc->cols ||
        desc->src_row_offset < 0 || desc->src_col_offset < 0 || !desc->src || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CopySubmatrix;
    op.segment_id = desc->segment_id;
    op.copy_submatrix = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_split_transpose_f32(mx_plan plan, const mx_split_transpose_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_split_transpose_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->outer <= 0 || desc->inner <= 0 || desc->frames <= 0 || !desc->x || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SplitTranspose;
    op.segment_id = desc->segment_id;
    op.split_transpose = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_phase_scatter_f32(mx_plan plan, const mx_phase_scatter_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_phase_scatter_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c_out <= 0 || desc->h_in <= 0 || desc->w_in <= 0 ||
        desc->stride_h <= 0 || desc->stride_w <= 0 ||
        desc->phase_h < 0 || desc->phase_h >= desc->stride_h ||
        desc->phase_w < 0 || desc->phase_w >= desc->stride_w ||
        !desc->src || !desc->out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::PhaseScatter;
    op.segment_id = desc->segment_id;
    op.phase_scatter = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_nhwc_to_nchw(mx_plan plan, const mx_nchw_to_nhwc_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_nchw_to_nhwc_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->h <= 0 || desc->w <= 0 || !desc->x_nchw || !desc->y_nhwc) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::NhwcToNchw;
    op.segment_id = desc->segment_id;
    op.nchw_to_nhwc = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv2d_s2(mx_plan plan, const mx_conv2d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv2d_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->c_in <= 0 || desc->c_out <= 0 || desc->h <= 0 || desc->w <= 0 ||
        (desc->h & 1) != 0 || (desc->w & 1) != 0 || !desc->x || !desc->weight || !desc->y) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv2dS2;
    op.segment_id = desc->segment_id;
    op.conv2d = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_vae_patchify(mx_plan plan, const mx_vae_unpatch_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_vae_unpatch_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->h <= 0 || desc->w <= 0 || !desc->x || !desc->bn_mean || !desc->bn_var || !desc->out_nchw) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::VaePatchify;
    op.segment_id = desc->segment_id;
    op.vae_unpatch = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_sampler_f32_to_bf16(mx_ctx ctx, mx_buf src_f32, mx_buf dst_bf16, int64_t count) {
    if (!ctx || !src_f32 || !dst_bf16 || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    return mx::kernels::launch_f32_to_bf16(
        ctx->compute_stream, static_cast<const float*>(src_f32->ptr), dst_bf16->ptr, count);
}

MX_API mx_status mx_sampler_euler_step(
    mx_ctx ctx, mx_buf x_f32, mx_buf v_cond_bf16, mx_buf v_uncond_bf16,
    float cfg_scale, float dt, int64_t count) {
    if (!ctx || !x_f32 || !v_cond_bf16 || count <= 0) return MX_ERR_INVALID_ARGUMENT;
    return mx::kernels::launch_euler_step_bf16(
        ctx->compute_stream,
        static_cast<float*>(x_f32->ptr),
        v_cond_bf16->ptr,
        v_uncond_bf16 ? v_uncond_bf16->ptr : nullptr,
        cfg_scale, dt, count);
}

MX_API mx_status mx_plan_add_layernorm(mx_plan plan, const mx_layernorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_layernorm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->y || desc->rows <= 0 || desc->hidden_dim <= 0) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::LayerNorm;
    op.segment_id = desc->segment_id;
    op.layernorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_gelu(mx_plan plan, const mx_elem_unary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_unary_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->out || desc->count <= 0) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Gelu;
    op.segment_id = desc->segment_id;
    op.unary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_geglu_pair(mx_plan plan, const mx_elem_binary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_binary_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->a || !desc->b || !desc->out || desc->count <= 0) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::GegluPair;
    op.segment_id = desc->segment_id;
    op.binary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv1d(mx_plan plan, const mx_conv1d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv1d_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->weight || !desc->y || desc->c_in <= 0 || desc->c_out <= 0 || desc->l_in <= 0 || desc->ksize <= 0 || desc->stride <= 0 || desc->dilation <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv1d;
    op.segment_id = desc->segment_id;
    op.conv1d = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_cross_attn(mx_plan plan, const mx_cross_attn_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_cross_attn_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->q || !desc->k || !desc->v || !desc->out || desc->seq_q <= 0 || desc->seq_kv <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CrossAttn;
    op.segment_id = desc->segment_id;
    op.cross_attn = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_snake(mx_plan plan, const mx_snake_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_snake_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->alpha || !desc->y || desc->channels <= 0 || desc->length <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Snake;
    op.segment_id = desc->segment_id;
    op.snake = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_dequant_q4_k_m(mx_plan plan, const mx_dequant_q4_k_m_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_q4_k_m_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->blocks || !desc->out || desc->num_blocks <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantQ4KM;
    op.segment_id = desc->segment_id;
    op.dequant_q4km = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_tanh(mx_plan plan, const mx_elem_unary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_elem_unary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->count <= 0 || !desc->x || !desc->out) return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Tanh;
    op.segment_id = desc->segment_id;
    op.unary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_rope_interleaved(mx_plan plan, const mx_rope_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_rope_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0 || (desc->head_dim & 1) != 0 ||
        !desc->x || !desc->rope_sin_cos || !desc->out)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::RopeInterleaved;
    op.segment_id = desc->segment_id;
    op.rope = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_gqa_sdpa(mx_plan plan, const mx_gqa_sdpa_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_gqa_sdpa_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 ||
        (desc->num_q_heads % desc->num_kv_heads) != 0 || desc->head_dim <= 0 || desc->head_dim > 256 ||
        !desc->q || !desc->k || !desc->v || !desc->out)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::GqaSdpa;
    op.segment_id = desc->segment_id;
    op.gqa_sdpa = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_svdq_int4_dequant_bf16(mx_plan plan, const mx_svdq_int4_dequant_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_svdq_int4_dequant_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->rows <= 0 || desc->cols <= 0 || (desc->cols & 1) != 0 ||
        desc->group_size <= 0 || (desc->cols % desc->group_size) != 0 || (desc->group_size & 1) != 0 ||
        !desc->qweight || !desc->wscales || !desc->out)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SvdqInt4DequantBf16;
    op.segment_id = desc->segment_id;
    op.svdq_int4 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_conv3d_causal(mx_plan plan, const mx_conv3d_causal_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv3d_causal_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->weight || !desc->y || desc->c_in <= 0 || desc->c_out <= 0 || desc->t_len <= 0 || desc->h <= 0 || desc->w <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv3dCausal;
    op.segment_id = desc->segment_id;
    op.conv3d_causal = *desc;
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
    if (st != MX_STATUS_OK) return st;

    bool has_gemm = false;
    uint64_t max_im2col_bytes = 0;
    constexpr uint64_t kMaxIm2ColBudget = 256ULL * 1024ULL * 1024ULL;
    for (auto& op : plan->ops) {
        if (op.kind == PlanOpKind::Gemm) {
            has_gemm = true;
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
        if (op.kind != PlanOpKind::Gemm) continue;

        cudaDataType_t dt_a{}, dt_b{}, dt_c{};
        if (!map_cuda_dtype(op.gemm.dtype_a, &dt_a) ||
            !map_cuda_dtype(op.gemm.dtype_b, &dt_b) ||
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

    plan->segment_count = static_cast<uint32_t>(segments.size());
    plan->using_cuda_graph = false;

    if (enable_cuda_graph != 0 && !plan->ops.empty()) {
        st = execute_ops_eager(plan);
        if (st != MX_STATUS_OK) return st;
        st = mx::detail::map_cuda_error(cudaStreamSynchronize(plan->ctx->compute_stream), "pre-capture sync");
        if (st != MX_STATUS_OK) return st;
        cudaError_t cap_err = cudaStreamBeginCapture(plan->ctx->compute_stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err != cudaSuccess) {
            return mx::detail::map_cuda_error(cap_err, "cudaStreamBeginCapture");
        }
        mx_status exec_st = execute_ops_eager(plan);
        cudaError_t end_err = cudaStreamEndCapture(plan->ctx->compute_stream, &plan->graph);
        if (exec_st != MX_STATUS_OK) return exec_st;
        if (end_err != cudaSuccess) return mx::detail::map_cuda_error(end_err, "cudaStreamEndCapture");
        if (plan->graph == nullptr) {
            mx::detail::set_last_error("cudaStreamEndCapture produced a null graph");
            return MX_ERR_INTERNAL_BUG;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&plan->graph_exec, plan->graph, 0);
        if (inst_err != cudaSuccess || plan->graph_exec == nullptr) {
            cudaGraphDestroy(plan->graph);
            plan->graph = nullptr;
            return mx::detail::map_cuda_error(inst_err != cudaSuccess ? inst_err : cudaErrorInvalidValue,
                "cudaGraphInstantiate");
        }
        plan->using_cuda_graph = true;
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

MX_API mx_status mx_register_custom_op(const char* op_name, mx_custom_op_fn fn) {
    mx::detail::set_last_error("");
    mx_status st = mx::plan::CustomOpRegistry::instance().register_op(op_name, fn);
    if (st != MX_STATUS_OK) {
        mx::detail::set_last_error("mx_register_custom_op failed: invalid op_name or callback");
    }
    return st;
}

MX_API mx_status mx_plan_add_custom_op(mx_plan plan, const mx_custom_op_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_custom_op_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->op_name == nullptr || desc->op_name[0] == '\0' || desc->num_buffers > 16) {
        mx::detail::set_last_error("invalid custom_op_desc op_name or num_buffers > 16");
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_custom_op_fn fn = mx::plan::CustomOpRegistry::instance().lookup(desc->op_name);
    if (fn == nullptr) {
        mx::detail::set_last_error("custom op is not registered");
        return MX_ERR_UNSUPPORTED;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CustomOp;
    op.segment_id = desc->segment_id;
    op.custom_op_name = desc->op_name;
    op.custom_op_fn = fn;
    op.custom_num_buffers = desc->num_buffers;
    for (uint32_t i = 0; i < desc->num_buffers; ++i) {
        op.custom_device_ptrs[i] = desc->buffers[i] ? desc->buffers[i]->ptr : nullptr;
    }
    if (desc->user_data != nullptr && desc->user_data_size > 0) {
        const auto* bytes = static_cast<const uint8_t*>(desc->user_data);
        op.custom_user_data.assign(bytes, bytes + desc->user_data_size);
    }
    plan->ops.push_back(std::move(op));
    return MX_STATUS_OK;
}

MX_API mx_status mx_load_native_op_library(const char* library_path) {
    mx::detail::set_last_error("");
    if (library_path == nullptr || library_path[0] == '\0') {
        mx::detail::set_last_error("library_path is null or empty");
        return MX_ERR_INVALID_ARGUMENT;
    }
    void* lib = mx::platform::dl_open(library_path);
    if (lib == nullptr) {
        mx::detail::set_last_error("failed to load native op library");
        return MX_ERR_INVALID_ARGUMENT;
    }
    auto reg_entry = reinterpret_cast<mx_plugin_register_ops_fn>(
        mx::platform::dl_sym(lib, "mx_plugin_register_ops"));
    if (reg_entry == nullptr) {
        mx::platform::dl_close(lib);
        mx::detail::set_last_error("native op library missing exported symbol 'mx_plugin_register_ops'");
        return MX_ERR_UNSUPPORTED;
    }
    mx_status st = reg_entry(&mx_register_custom_op);
    if (st != MX_STATUS_OK) {
        mx::platform::dl_close(lib);
        return st;
    }
    // Keep library mapped for process lifetime so registered custom op function pointers remain valid.
    static std::mutex s_lib_mu;
    static std::vector<void*> s_loaded_libs;
    std::lock_guard<std::mutex> lock(s_lib_mu);
    s_loaded_libs.push_back(lib);
    return MX_STATUS_OK;
}

MX_API mx_status mx_ptx_module_load(mx_ctx ctx, const char* module_id, const void* ptx_bytes, uint64_t ptx_size) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || module_id == nullptr || module_id[0] == '\0' || ptx_bytes == nullptr || ptx_size == 0) {
        mx::detail::set_last_error("invalid arguments to mx_ptx_module_load");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const auto& drv = mx::platform::get_cuda_driver_api();
    if (!drv.is_ready()) {
        mx::detail::set_last_error("CUDA driver API unavailable for PTX module loading");
        return MX_ERR_UNSUPPORTED;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ptx)");
    if (st != MX_STATUS_OK) return st;

    // Ensure NUL-terminated PTX source buffer
    std::string ptx_src(static_cast<const char*>(ptx_bytes), static_cast<size_t>(ptx_size));
    void* mod = nullptr;
    const int32_t cu_res = drv.module_load_data_ex(&mod, ptx_src.c_str(), 0u, nullptr, nullptr);
    if (cu_res != 0 || mod == nullptr) {
        char errbuf[160];
        std::snprintf(errbuf, sizeof(errbuf), "cuModuleLoadDataEx failed for '%s' (CUresult=%d)", module_id, cu_res);
        mx::detail::set_last_error(errbuf);
        return MX_ERR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(ctx->ptx_mutex);
    auto it = ctx->ptx_modules.find(module_id);
    if (it != ctx->ptx_modules.end() && it->second != nullptr) {
        drv.module_unload(it->second);
    }
    ctx->ptx_modules[module_id] = mod;
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_ptx_kernel(mx_plan plan, const mx_ptx_kernel_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_ptx_kernel_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->module_id == nullptr || desc->module_id[0] == '\0' ||
        desc->kernel_name == nullptr || desc->kernel_name[0] == '\0' ||
        desc->grid_x == 0 || desc->grid_y == 0 || desc->grid_z == 0 ||
        desc->block_x == 0 || desc->block_y == 0 || desc->block_z == 0 ||
        desc->num_buffers > 16 || desc->scalar_arg_count > 8) {
        mx::detail::set_last_error("invalid mx_ptx_kernel_desc arguments");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const auto& drv = mx::platform::get_cuda_driver_api();
    if (!drv.is_ready()) {
        mx::detail::set_last_error("CUDA driver API unavailable");
        return MX_ERR_UNSUPPORTED;
    }

    void* mod = nullptr;
    {
        std::lock_guard<std::mutex> lock(plan->ctx->ptx_mutex);
        auto it = plan->ctx->ptx_modules.find(desc->module_id);
        if (it != plan->ctx->ptx_modules.end()) mod = it->second;
    }
    if (mod == nullptr) {
        mx::detail::set_last_error("PTX module_id not loaded in context");
        return MX_ERR_INVALID_ARGUMENT;
    }

    void* func = nullptr;
    const int32_t cu_res = drv.module_get_function(&func, mod, desc->kernel_name);
    if (cu_res != 0 || func == nullptr) {
        char errbuf[160];
        std::snprintf(errbuf, sizeof(errbuf), "cuModuleGetFunction failed for '%s' (CUresult=%d)", desc->kernel_name, cu_res);
        mx::detail::set_last_error(errbuf);
        return MX_ERR_INVALID_ARGUMENT;
    }

    CompiledPlanOp op{};
    op.kind = PlanOpKind::PtxKernel;
    op.segment_id = desc->segment_id;
    op.ptx_function = func;
    op.ptx_grid[0] = desc->grid_x;
    op.ptx_grid[1] = desc->grid_y;
    op.ptx_grid[2] = desc->grid_z;
    op.ptx_block[0] = desc->block_x;
    op.ptx_block[1] = desc->block_y;
    op.ptx_block[2] = desc->block_z;
    op.ptx_shared_mem = desc->shared_mem_bytes;
    op.ptx_num_buffers = desc->num_buffers;
    for (uint32_t i = 0; i < desc->num_buffers; ++i) {
        op.ptx_device_ptrs[i] = desc->buffers[i] ? desc->buffers[i]->ptr : nullptr;
    }
    op.ptx_scalar_count = desc->scalar_arg_count;
    if (desc->scalar_arg_count > 0) {
        if (desc->scalar_args == nullptr) {
            mx::detail::set_last_error("scalar_args is null when scalar_arg_count > 0");
            return MX_ERR_INVALID_ARGUMENT;
        }
        uint32_t offset = 0;
        for (uint32_t i = 0; i < desc->scalar_arg_count; ++i) {
            const uint32_t sz = desc->scalar_arg_sizes[i];
            if (sz == 0 || sz > 16) {
                mx::detail::set_last_error("invalid scalar_arg_sizes entry (must be 1..16)");
                return MX_ERR_INVALID_ARGUMENT;
            }
            op.ptx_scalar_offsets[i] = offset;
            offset += sz;
        }
        const auto* bytes = static_cast<const uint8_t*>(desc->scalar_args);
        op.ptx_scalar_bytes.assign(bytes, bytes + offset);
    }
    plan->ops.push_back(std::move(op));
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_sdpa_masked(mx_plan plan, const mx_sdpa_masked_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_sdpa_masked_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->seq_len <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0 ||
        desc->q == nullptr || desc->k == nullptr || desc->v == nullptr || desc->out == nullptr) {
        mx::detail::set_last_error("invalid sdpa_masked args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SdpaMasked;
    op.segment_id = desc->segment_id;
    op.sdpa_masked = *desc;
    plan->ops.push_back(std::move(op));
    return MX_STATUS_OK;
}

MX_API mx_status mx_sampler_scale_bf16(mx_ctx ctx, mx_buf src_bf16, mx_buf dst_bf16, float scale, int64_t count) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || src_bf16 == nullptr || dst_bf16 == nullptr || count <= 0) {
        mx::detail::set_last_error("invalid arguments to mx_sampler_scale_bf16");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::kernels::launch_scale_bf16(ctx->compute_stream, src_bf16->ptr, dst_bf16->ptr, scale, count);
}

MX_API mx_status mx_plan_destroy(mx_plan plan) {
    mx::detail::set_last_error("");
    if (plan == nullptr) return MX_STATUS_OK;
    delete plan;
    return MX_STATUS_OK;
}

} // extern "C"
