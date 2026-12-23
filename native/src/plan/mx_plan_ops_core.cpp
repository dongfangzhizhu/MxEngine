#include "plan/mx_plan_internal.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::validate_plan_add;

extern "C" {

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

MX_API mx_status mx_plan_add_dequant_fp8(mx_plan plan, const mx_dequant_fp8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_fp8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->src_fp8 || !desc->out_bf16 || desc->rows <= 0 || desc->cols <= 0 ||
        (desc->fp8_dtype != MX_DTYPE_FP8_E4M3 && desc->fp8_dtype != MX_DTYPE_FP8_E5M2)) {
        mx::detail::set_last_error("invalid dequant_fp8 args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantFp8;
    op.segment_id = desc->segment_id;
    op.dequant_fp8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_dequant_gguf(mx_plan plan, const mx_dequant_gguf_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_gguf_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->blocks || !desc->out_bf16 || desc->num_blocks <= 0) {
        mx::detail::set_last_error("invalid dequant_gguf args");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->ggml_type != 2 && desc->ggml_type != 8 && desc->ggml_type != 10 &&
        desc->ggml_type != 11 && desc->ggml_type != 12 && desc->ggml_type != 13 &&
        desc->ggml_type != 14 && desc->ggml_type != 100) {
        mx::detail::set_last_error("unsupported ggml_type for mx_plan_add_dequant_gguf");
        return MX_ERR_UNSUPPORTED;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantGguf;
    op.segment_id = desc->segment_id;
    op.dequant_gguf = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

} // extern "C"
