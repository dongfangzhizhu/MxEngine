#include "plan/mx_plan_internal.hpp"

namespace mx::plan {

mx_status execute_ops_eager(mx_plan_t* plan) noexcept {
    return execute_ops_range(plan, 0, plan ? plan->ops.size() : 0);
}

mx_status execute_ops_range(mx_plan_t* plan, size_t op_begin, size_t op_end) noexcept {
    nvtxRangePushA("plan.execute_range");
    cudaStream_t stream = plan->ctx->compute_stream;
    const size_t limit = op_end < plan->ops.size() ? op_end : plan->ops.size();

    for (size_t op_idx = op_begin; op_idx < limit; ++op_idx) {
        const auto& op = plan->ops[op_idx];
        mx_status st = MX_STATUS_OK;
        switch (op.kind) {
            case PlanOpKind::Gemm: {
                if (op.gemm_fused_fp8_fallback) {
                    st = mx::kernels::launch_fused_fp8_fp8_fallback_gemm(
                        stream,
                        op.gemm.a->ptr, nullptr,
                        op.gemm.b->ptr, nullptr,
                        op.gemm.c->ptr,
                        op.gemm.m, op.gemm.n, op.gemm.k,
                        op.gemm.dtype_a, op.gemm.dtype_b,
                        op.gemm.alpha, op.gemm.beta);
                    break;
                }
                if (op.gemm_b_fp8_dequant) {
                    // Audit H04: true register-fused W8A16 FP8 GEMM (ZERO temp BF16 weight VRAM!)
                    st = mx::kernels::launch_fused_w8a16_fp8_gemm(
                        stream,
                        op.gemm.a->ptr,
                        op.gemm.b->ptr,
                        nullptr,
                        op.gemm.c->ptr,
                        op.gemm.m, op.gemm.n, op.gemm.k,
                        op.gemm.dtype_b, 0,
                        op.gemm.alpha, op.gemm.beta);
                    break;
                }
                const bool is_i8_gemm = (op.gemm.dtype_a == MX_DTYPE_I8 && op.gemm.dtype_b == MX_DTYPE_I8 && op.gemm.dtype_c == MX_DTYPE_I32);
                const void* b_ptr = op.gemm.b->ptr;
                nvtxRangePushA(is_i8_gemm ? "blas.gemm.cublaslt_int8" : (op.gemm_native_fp8_tc ? "blas.gemm.cublaslt_fp8_tc" : "blas.gemm.cublaslt"));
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
                    b_ptr, op.layout_b,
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
            case PlanOpKind::VaeResShortcut:
                st = mx::kernels::launch_vae_res_shortcut(
                    stream,
                    static_cast<const float*>(op.vae_res_shortcut.x->ptr),
                    static_cast<float*>(op.vae_res_shortcut.y->ptr),
                    op.vae_res_shortcut.mode,
                    op.vae_res_shortcut.c_in,
                    op.vae_res_shortcut.c_out,
                    op.vae_res_shortcut.h_in,
                    op.vae_res_shortcut.w_in,
                    op.vae_res_shortcut.factor_s,
                    op.vae_res_shortcut.factor_t);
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
                        stream, x_ptr, col_ptr, op.conv2d.c_in, h_in, w_in, h_start, strip_h, op.conv2d.pad);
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
                    op.cross_attn.num_heads, op.cross_attn.num_kv_heads, op.cross_attn.head_dim, op.cross_attn.scale);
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
            case PlanOpKind::DequantFp8:
                st = mx::kernels::launch_dequant_fp8_to_bf16(
                    stream,
                    op.dequant_fp8.fp8_dtype,
                    op.dequant_fp8.src_fp8->ptr,
                    op.dequant_fp8.scale_f32 ? static_cast<const float*>(op.dequant_fp8.scale_f32->ptr) : nullptr,
                    op.dequant_fp8.out_bf16->ptr,
                    op.dequant_fp8.rows,
                    op.dequant_fp8.cols,
                    op.dequant_fp8.scale_mode);
                break;
            case PlanOpKind::DequantGguf:
                st = mx::kernels::launch_dequant_gguf_bf16(
                    stream,
                    op.dequant_gguf.ggml_type,
                    static_cast<const uint8_t*>(op.dequant_gguf.blocks->ptr),
                    op.dequant_gguf.out_bf16->ptr,
                    op.dequant_gguf.num_blocks);
                break;
            case PlanOpKind::TimeUnshuffle2x:
                st = mx::kernels::launch_wan_time_unshuffle_2x_bf16(
                    stream,
                    op.time_unshuffle_2x.x->ptr,
                    op.time_unshuffle_2x.y->ptr,
                    op.time_unshuffle_2x.c_out,
                    op.time_unshuffle_2x.t_in,
                    op.time_unshuffle_2x.h,
                    op.time_unshuffle_2x.w);
                break;
            case PlanOpKind::Fp8Gemm: {
                if (op.gemm_fused_fp8_fallback) {
                    st = mx::kernels::launch_fused_fp8_fp8_fallback_gemm(
                        stream,
                        op.fp8_gemm.a->ptr,
                        op.fp8_gemm.a_scale_f32 ? static_cast<const float*>(op.fp8_gemm.a_scale_f32->ptr) : nullptr,
                        op.fp8_gemm.b->ptr,
                        op.fp8_gemm.b_scale_f32 ? static_cast<const float*>(op.fp8_gemm.b_scale_f32->ptr) : nullptr,
                        op.fp8_gemm.c->ptr,
                        op.fp8_gemm.m, op.fp8_gemm.n, op.fp8_gemm.k,
                        op.fp8_gemm.dtype_a, op.fp8_gemm.dtype_b,
                        op.fp8_gemm.alpha, op.fp8_gemm.beta);
                    break;
                }
                nvtxRangePushA("blas.gemm.cublaslt_fp8_tc");
                const float alpha_f = op.fp8_gemm.alpha;
                const float beta_f = op.fp8_gemm.beta;
                cublasStatus_t cst = cublasLtMatmul(
                    plan->ctx->cublas_lt,
                    op.op_desc,
                    &alpha_f,
                    op.fp8_gemm.b->ptr, op.layout_b,
                    op.fp8_gemm.a->ptr, op.layout_a,
                    &beta_f,
                    op.fp8_gemm.c->ptr, op.layout_c,
                    op.fp8_gemm.c->ptr, op.layout_c,
                    op.has_algo ? &op.algo : nullptr,
                    plan->workspace_buf ? plan->workspace_buf->ptr : nullptr,
                    static_cast<size_t>(plan->workspace_bytes),
                    stream);
                nvtxRangePop();
                if (cst != CUBLAS_STATUS_SUCCESS) {
                    st = mx::detail::map_cublas_error(cst, "cublasLtMatmul(Fp8TensorCore)");
                }
                break;
            }
            case PlanOpKind::FusedW8A16Fp8Gemm:
                st = mx::kernels::launch_fused_w8a16_fp8_gemm(
                    stream,
                    op.fused_w8a16_fp8.a_bf16->ptr,
                    op.fused_w8a16_fp8.b_fp8->ptr,
                    op.fused_w8a16_fp8.b_scale_f32 ? static_cast<const float*>(op.fused_w8a16_fp8.b_scale_f32->ptr) : nullptr,
                    op.fused_w8a16_fp8.c_bf16->ptr,
                    op.fused_w8a16_fp8.m,
                    op.fused_w8a16_fp8.n,
                    op.fused_w8a16_fp8.k,
                    op.fused_w8a16_fp8.fp8_dtype,
                    op.fused_w8a16_fp8.scale_mode,
                    op.fused_w8a16_fp8.alpha,
                    op.fused_w8a16_fp8.beta);
                break;
            case PlanOpKind::W4A16Gemm:
                st = mx::kernels::launch_fused_w4a16_awq_gptq_gemm(
                    stream,
                    op.w4a16_gemm.a_bf16->ptr,
                    op.w4a16_gemm.qweight_u32->ptr,
                    op.w4a16_gemm.scales_bf16->ptr,
                    op.w4a16_gemm.qzeros_u32 ? op.w4a16_gemm.qzeros_u32->ptr : nullptr,
                    op.w4a16_gemm.c_bf16->ptr,
                    op.w4a16_gemm.m,
                    op.w4a16_gemm.n,
                    op.w4a16_gemm.k,
                    op.w4a16_gemm.group_size,
                    op.w4a16_gemm.format);
                break;
            case PlanOpKind::QuantFp8:
                st = mx::kernels::launch_quant_bf16_to_fp8_e4m3(
                    stream,
                    op.quant_fp8.src_bf16->ptr,
                    op.quant_fp8.out_fp8->ptr,
                    static_cast<float*>(op.quant_fp8.out_scale_f32->ptr),
                    op.quant_fp8.rows,
                    op.quant_fp8.cols);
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

} // namespace mx::plan
