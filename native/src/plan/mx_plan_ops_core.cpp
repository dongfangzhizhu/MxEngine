#include "plan/mx_plan_internal.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::buf_fits;
using mx::plan::buf_fits_bytes;
using mx::plan::dtype_elem_size;
using mx::plan::mul_i64_safe;
using mx::plan::mul3_i64_safe;
using mx::plan::validate_plan_add;

extern "C" {

MX_API mx_status mx_plan_add_gemm(mx_plan plan, const mx_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_gemm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t mk = 0, kn = 0, mn = 0;
    const size_t sa = dtype_elem_size(desc->dtype_a);
    const size_t sb = dtype_elem_size(desc->dtype_b);
    const size_t sc = dtype_elem_size(desc->dtype_c);
    if (!mul_i64_safe(desc->m, desc->k, &mk) || !mul_i64_safe(desc->k, desc->n, &kn) || !mul_i64_safe(desc->m, desc->n, &mn) ||
        sa == 0 || sb == 0 || sc == 0 ||
        !buf_fits(plan->ctx, desc->a, mk, sa) ||
        !buf_fits(plan->ctx, desc->b, kn, sb) ||
        !buf_fits(plan->ctx, desc->c, mn, sc)) {
        mx::detail::set_last_error("invalid GEMM dimensions, dtype, or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->hidden_dim, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->weight, desc->hidden_dim, es) ||
        !buf_fits(plan->ctx, desc->y, total, es) ||
        (desc->shift && !buf_fits(plan->ctx, desc->shift, desc->hidden_dim, es)) ||
        (desc->scale && !buf_fits(plan->ctx, desc->scale, desc->hidden_dim, es))) {
        mx::detail::set_last_error("invalid rmsnorm args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->hidden_dim, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->residual, total, es) ||
        !buf_fits(plan->ctx, desc->gate, desc->hidden_dim, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("invalid residual_gate args or buffer bounds exceeded");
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
    int64_t out_n = 0, in_n = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->ffn_dim, &out_n) || !mul_i64_safe(out_n, 2, &in_n) || es == 0 ||
        !buf_fits(plan->ctx, desc->up_gate, in_n, es) || !buf_fits(plan->ctx, desc->out, out_n, es)) {
        mx::detail::set_last_error("invalid situ args or buffer bounds exceeded");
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
    int64_t part_n = 0, qkv_n = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->dim, &part_n) || !mul_i64_safe(part_n, 3, &qkv_n) || es == 0 ||
        !buf_fits(plan->ctx, desc->qkv, qkv_n, es) ||
        !buf_fits(plan->ctx, desc->q, part_n, es) ||
        !buf_fits(plan->ctx, desc->k, part_n, es) ||
        !buf_fits(plan->ctx, desc->v, part_n, es)) {
        mx::detail::set_last_error("invalid split_qkv args or buffer bounds exceeded");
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
    int64_t x_n = 0, rope_n = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul3_i64_safe(desc->seq_len, desc->num_heads, desc->head_dim, &x_n) ||
        !mul_i64_safe(desc->seq_len, desc->head_dim, &rope_n) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, x_n, es) ||
        !buf_fits(plan->ctx, desc->rope_sin_cos, rope_n, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, x_n, es)) {
        mx::detail::set_last_error("invalid rope args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul3_i64_safe(desc->seq_len, desc->num_heads, desc->head_dim, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->q, total, es) ||
        !buf_fits(plan->ctx, desc->k, total, es) ||
        !buf_fits(plan->ctx, desc->v, total, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("invalid sdpa args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if ((desc->cols % 256) != 0 || !mul_i64_safe(desc->rows, desc->cols, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) || !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("invalid fwht256 args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if (!mul_i64_safe(desc->rows, desc->cols, &total) || out_es == 0 ||
        !buf_fits(plan->ctx, desc->weight_i8, total, sizeof(int8_t)) ||
        !buf_fits(plan->ctx, desc->weight_scale, desc->rows, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, total, out_es)) {
        mx::detail::set_last_error("invalid dequant_i8 args or buffer bounds exceeded");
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->x, desc->count, es) || !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid silu args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->cols, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->bias, desc->cols, es) ||
        !buf_fits(plan->ctx, desc->out, total, es)) {
        mx::detail::set_last_error("invalid add_bias args or buffer bounds exceeded");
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->a, desc->count, es) ||
        !buf_fits(plan->ctx, desc->b, desc->count, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid add_residual args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->a, desc->count, es) ||
        !buf_fits(plan->ctx, desc->b, desc->count, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid situ_pair args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count_a <= 0 || desc->count_b <= 0 || es == 0 ||
        desc->count_a > INT64_MAX - desc->count_b ||
        !buf_fits(plan->ctx, desc->a, desc->count_a, es) ||
        !buf_fits(plan->ctx, desc->b, desc->count_b, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count_a + desc->count_b, es)) {
        mx::detail::set_last_error("invalid concat_seq args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t in_es = dtype_elem_size(desc->in_dtype);
    if ((desc->cols % 256) != 0 || !mul_i64_safe(desc->rows, desc->cols, &total) || in_es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, in_es) ||
        !buf_fits(plan->ctx, desc->out_i8, total, sizeof(int8_t)) ||
        !buf_fits(plan->ctx, desc->out_scale, desc->rows, sizeof(float))) {
        mx::detail::set_last_error("invalid fwht256_quant_i8 args or buffer bounds exceeded");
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
    int64_t total = 0;
    if ((desc->cols % 256) != 0 || desc->cols > 8192 || !mul_i64_safe(desc->rows, desc->cols, &total) ||
        !buf_fits(plan->ctx, desc->x, total, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->norm_weight, desc->cols, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->out_i8, total, sizeof(int8_t)) ||
        !buf_fits(plan->ctx, desc->out_scale, desc->rows, sizeof(float))) {
        mx::detail::set_last_error("invalid fwht256_quant_i8_rmsnorm args or buffer bounds exceeded");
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
    int64_t total = 0;
    if ((desc->cols % 256) != 0 || desc->cols > 8192 || !mul_i64_safe(desc->rows, desc->cols, &total) ||
        !buf_fits(plan->ctx, desc->gate, total, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->up, total, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->out_i8, total, sizeof(int8_t)) ||
        !buf_fits(plan->ctx, desc->out_scale, desc->rows, sizeof(float))) {
        mx::detail::set_last_error("invalid fwht256_quant_i8_swiglu args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if (!mul_i64_safe(desc->rows, desc->cols, &total) || out_es == 0 ||
        !buf_fits(plan->ctx, desc->c_i32, total, sizeof(int32_t)) ||
        !buf_fits(plan->ctx, desc->x_scale, desc->rows, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->w_scale, desc->cols, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, total, out_es)) {
        mx::detail::set_last_error("invalid dequant_i32 args or buffer bounds exceeded");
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
    int64_t total = 0;
    const size_t out_es = dtype_elem_size(desc->out_dtype);
    if ((desc->cols % 16) != 0 || !mul_i64_safe(desc->rows, desc->cols, &total) || out_es == 0 ||
        !buf_fits(plan->ctx, desc->weight_packed, total / 2, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->codebook, 16, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->s_channel, desc->rows, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->s_rel_fp8, total / 16, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->out, total, out_es)) {
        mx::detail::set_last_error("invalid dequant_w4a8 args or buffer bounds exceeded");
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->a, desc->count, es) ||
        !buf_fits(plan->ctx, desc->b, desc->count, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid swiglu_pair args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::SwigluPair;
    op.segment_id = desc->segment_id;
    op.binary = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_sampler_f32_to_bf16(mx_ctx ctx, mx_buf src_f32, mx_buf dst_bf16, int64_t count) {
    if (!ctx || count <= 0 ||
        !buf_fits(ctx, src_f32, count, sizeof(float)) ||
        !buf_fits(ctx, dst_bf16, count, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid mx_sampler_f32_to_bf16 args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::kernels::launch_f32_to_bf16(
        ctx->compute_stream, static_cast<const float*>(src_f32->ptr), dst_bf16->ptr, count);
}

MX_API mx_status mx_sampler_euler_step(
    mx_ctx ctx, mx_buf x_f32, mx_buf v_cond_bf16, mx_buf v_uncond_bf16,
    float cfg_scale, float dt, int64_t count) {
    if (!ctx || count <= 0 ||
        !buf_fits(ctx, x_f32, count, sizeof(float)) ||
        !buf_fits(ctx, v_cond_bf16, count, sizeof(uint16_t)) ||
        (v_uncond_bf16 && !buf_fits(ctx, v_uncond_bf16, count, sizeof(uint16_t)))) {
        mx::detail::set_last_error("invalid mx_sampler_euler_step args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul_i64_safe(desc->rows, desc->hidden_dim, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, total, es) ||
        !buf_fits(plan->ctx, desc->y, total, es) ||
        (desc->weight && !buf_fits(plan->ctx, desc->weight, desc->hidden_dim, es)) ||
        (desc->bias && !buf_fits(plan->ctx, desc->bias, desc->hidden_dim, es)) ||
        (desc->shift && !buf_fits(plan->ctx, desc->shift, desc->hidden_dim, es)) ||
        (desc->scale && !buf_fits(plan->ctx, desc->scale, desc->hidden_dim, es))) {
        mx::detail::set_last_error("invalid layernorm args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->x, desc->count, es) || !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid gelu args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->a, desc->count, es) ||
        !buf_fits(plan->ctx, desc->b, desc->count, es) ||
        !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid geglu_pair args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t out_elems = 0;
    if (!mul_i64_safe(desc->num_blocks, 256, &out_elems) ||
        !buf_fits(plan->ctx, desc->blocks, desc->num_blocks, 144) ||
        !buf_fits(plan->ctx, desc->out, out_elems, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid dequant_q4_k_m args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    const size_t es = dtype_elem_size(desc->dtype);
    if (desc->count <= 0 || es == 0 ||
        !buf_fits(plan->ctx, desc->x, desc->count, es) || !buf_fits(plan->ctx, desc->out, desc->count, es)) {
        mx::detail::set_last_error("invalid tanh args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t x_n = 0, rope_n = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if ((desc->head_dim & 1) != 0 ||
        !mul3_i64_safe(desc->seq_len, desc->num_heads, desc->head_dim, &x_n) ||
        !mul_i64_safe(desc->seq_len, desc->head_dim, &rope_n) || es == 0 ||
        !buf_fits(plan->ctx, desc->x, x_n, es) ||
        !buf_fits(plan->ctx, desc->rope_sin_cos, rope_n, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, x_n, es)) {
        mx::detail::set_last_error("invalid rope_interleaved args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t q_n = 0, kv_n = 0;
    if (desc->head_dim <= 0 || desc->head_dim > 256 || desc->num_kv_heads <= 0 ||
        (desc->num_q_heads % desc->num_kv_heads) != 0 ||
        !mul3_i64_safe(desc->seq_len, desc->num_q_heads, desc->head_dim, &q_n) ||
        !mul3_i64_safe(desc->seq_len, desc->num_kv_heads, desc->head_dim, &kv_n) ||
        !buf_fits(plan->ctx, desc->q, q_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->k, kv_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->v, kv_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->out, q_n, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid gqa_sdpa args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t total = 0, groups_n = 0;
    if ((desc->cols & 1) != 0 || desc->group_size <= 0 || (desc->cols % desc->group_size) != 0 || (desc->group_size & 1) != 0 ||
        !mul_i64_safe(desc->rows, desc->cols, &total) ||
        !mul_i64_safe(desc->rows, desc->cols / desc->group_size, &groups_n) ||
        !buf_fits(plan->ctx, desc->qweight, total / 2, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->wscales, groups_n, sizeof(uint16_t)) ||
        (desc->smooth_factor && !buf_fits(plan->ctx, desc->smooth_factor, desc->cols, sizeof(uint16_t))) ||
        !buf_fits(plan->ctx, desc->out, total, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid svdq_int4_dequant_bf16 args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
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
    int64_t total = 0;
    const size_t es = dtype_elem_size(desc->dtype);
    if (!mul3_i64_safe(desc->seq_len, desc->num_heads, desc->head_dim, &total) || es == 0 ||
        !buf_fits(plan->ctx, desc->q, total, es) ||
        !buf_fits(plan->ctx, desc->k, total, es) ||
        !buf_fits(plan->ctx, desc->v, total, es) ||
        !buf_fits(plan->ctx, desc->out, total, es) ||
        (desc->valid_seq_len_i32 && !buf_fits(plan->ctx, desc->valid_seq_len_i32, 1, sizeof(int32_t)))) {
        mx::detail::set_last_error("invalid sdpa_masked args or buffer bounds exceeded");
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
    if (ctx == nullptr || count <= 0 ||
        !buf_fits(ctx, src_bf16, count, sizeof(uint16_t)) ||
        !buf_fits(ctx, dst_bf16, count, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid arguments or buffer bounds exceeded in mx_sampler_scale_bf16");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::kernels::launch_scale_bf16(ctx->compute_stream, src_bf16->ptr, dst_bf16->ptr, scale, count);
}

MX_API mx_status mx_plan_add_dequant_fp8(mx_plan plan, const mx_dequant_fp8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_dequant_fp8_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    if ((desc->fp8_dtype != MX_DTYPE_FP8_E4M3 && desc->fp8_dtype != MX_DTYPE_FP8_E5M2) ||
        !mul_i64_safe(desc->rows, desc->cols, &total) ||
        !buf_fits(plan->ctx, desc->src_fp8, total, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->out_bf16, total, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid dequant_fp8 args or buffer bounds exceeded");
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
    size_t block_bytes = 0;
    int64_t elems_per_block = 0;
    switch (desc->ggml_type) {
        case 2:   block_bytes = 18;  elems_per_block = 32;  break; // Q4_0
        case 8:   block_bytes = 34;  elems_per_block = 32;  break; // Q8_0
        case 10:  block_bytes = 84;  elems_per_block = 256; break; // Q2_K
        case 11:  block_bytes = 110; elems_per_block = 256; break; // Q3_K
        case 12:  block_bytes = 144; elems_per_block = 256; break; // Q4_K
        case 13:  block_bytes = 176; elems_per_block = 256; break; // Q5_K
        case 14:  block_bytes = 210; elems_per_block = 256; break; // Q6_K
        case 100: block_bytes = 34;  elems_per_block = 64;  break; // NF4
        default:
            mx::detail::set_last_error("unsupported ggml_type for mx_plan_add_dequant_gguf");
            return MX_ERR_UNSUPPORTED;
    }
    int64_t out_elems = 0;
    if (!mul_i64_safe(desc->num_blocks, elems_per_block, &out_elems) ||
        !buf_fits(plan->ctx, desc->blocks, desc->num_blocks, block_bytes) ||
        !buf_fits(plan->ctx, desc->out_bf16, out_elems, sizeof(uint16_t))) {
        mx::detail::set_last_error("dequant_gguf buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::DequantGguf;
    op.segment_id = desc->segment_id;
    op.dequant_gguf = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

} // extern "C"
