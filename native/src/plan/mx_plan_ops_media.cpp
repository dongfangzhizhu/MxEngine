#include "plan/mx_plan_internal.hpp"
#include "plan/mx_plan_abi_detail.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::buf_fits;
using mx::plan::dtype_elem_size;
using mx::plan::mul_i64_safe;
using mx::plan::mul3_i64_safe;
using mx::plan::mul4_i64_safe;
using mx::plan::validate_plan_add;

namespace mx::plan::abi_detail {

mx_status add_vae_unpatchify(mx_plan plan, const mx_vae_unpatch_desc* desc) {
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

mx_status add_groupnorm(mx_plan plan, const mx_groupnorm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_groupnorm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    if (desc->num_groups < 0 || (desc->num_groups > 0 && (desc->c % desc->num_groups) != 0) ||
        !mul3_i64_safe(desc->c, desc->h, desc->w, &total) ||
        !buf_fits(plan->ctx, desc->x, total, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->weight, desc->c, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->bias, desc->c, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->y, total, sizeof(float))) {
        mx::detail::set_last_error("invalid groupnorm args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::GroupNorm;
    op.segment_id = desc->segment_id;
    op.groupnorm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_conv2d(mx_plan plan, const mx_conv2d_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv2d_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t x_n = 0, y_n = 0, kk = 0, w_n = 0;
    const int32_t k = desc->ksize > 0 ? desc->ksize : 3;
    if (!mul3_i64_safe(desc->c_in, desc->h, desc->w, &x_n) ||
        !mul3_i64_safe(desc->c_out, desc->h, desc->w, &y_n) ||
        !mul_i64_safe(k, k, &kk) ||
        !mul3_i64_safe(desc->c_out, desc->c_in, kk, &w_n) ||
        !buf_fits(plan->ctx, desc->x, x_n, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->weight, w_n, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->y, y_n, sizeof(float)) ||
        (desc->bias && !buf_fits(plan->ctx, desc->bias, desc->c_out, sizeof(float)))) {
        mx::detail::set_last_error("invalid conv2d args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Conv2d;
    op.segment_id = desc->segment_id;
    op.conv2d = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_upsample2x(mx_plan plan, const mx_upsample2x_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_upsample2x_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t in_n = 0, out_n = 0;
    if (!mul3_i64_safe(desc->c, desc->h, desc->w, &in_n) ||
        !mul_i64_safe(in_n, 4, &out_n) ||
        !buf_fits(plan->ctx, desc->x, in_n, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->y, out_n, sizeof(float))) {
        mx::detail::set_last_error("invalid upsample2x args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Upsample2x;
    op.segment_id = desc->segment_id;
    op.upsample2x = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_vae_attn(mx_plan plan, const mx_vae_attn_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_vae_attn_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    if (!mul_i64_safe(desc->c, desc->spatial_len, &total) ||
        !buf_fits(plan->ctx, desc->q, total, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->k, total, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->v, total, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->out, total, sizeof(float))) {
        mx::detail::set_last_error("invalid vae_attn args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::VaeAttn;
    op.segment_id = desc->segment_id;
    op.vae_attn = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_nchw_to_nhwc(mx_plan plan, const mx_nchw_to_nhwc_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_nchw_to_nhwc_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    if (!mul3_i64_safe(3, desc->h, desc->w, &total) ||
        !buf_fits(plan->ctx, desc->x_nchw, total, sizeof(float)) ||
        !buf_fits(plan->ctx, desc->y_nhwc, total, sizeof(float))) {
        mx::detail::set_last_error("invalid nchw_to_nhwc args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::NchwToNhwc;
    op.segment_id = desc->segment_id;
    op.nchw_to_nhwc = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_conv1d_k4(mx_plan plan, const mx_conv1d_k4_desc* desc) {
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

mx_status add_rmsnorm_unit_offset(mx_plan plan, const mx_rmsnorm_desc* desc) {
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

mx_status add_embed_i8(mx_plan plan, const mx_embed_i8_desc* desc) {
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

mx_status add_deltanet(mx_plan plan, const mx_deltanet_desc* desc) {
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

mx_status add_qwen35_gqa(mx_plan plan, const mx_qwen35_gqa_desc* desc) {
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

mx_status add_embed_bf16(mx_plan plan, const mx_embed_bf16_desc* desc) {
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

mx_status add_state_inject(mx_plan plan, const mx_state_inject_desc* desc) {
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

mx_status add_conv1d_k4_state(mx_plan plan, const mx_conv1d_k4_state_desc* desc) {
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

mx_status add_deltanet_state(mx_plan plan, const mx_deltanet_state_desc* desc) {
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

mx_status add_gqa_attn_cache(mx_plan plan, const mx_gqa_attn_cache_desc* desc) {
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

mx_status add_logits_gemv_bf16(mx_plan plan, const mx_logits_gemv_bf16_desc* desc) {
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

mx_status add_concat_cols(mx_plan plan, const mx_concat_cols_desc* desc) {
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

mx_status add_seq_flip(mx_plan plan, const mx_seq_flip_desc* desc) {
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

mx_status add_folded_snake(mx_plan plan, const mx_folded_snake_desc* desc) {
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

mx_status add_conv_transpose2d(mx_plan plan, const mx_conv_transpose2d_desc* desc) {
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

mx_status add_upsample_nearest(mx_plan plan, const mx_upsample_nearest_desc* desc) {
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

mx_status add_copy_submatrix(mx_plan plan, const mx_copy_submatrix_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_copy_submatrix_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t dst_n = 0, src_min = 0, last_row = 0;
    const size_t es = sizeof(uint16_t);
    if (desc->rows <= 0 || desc->cols <= 0 || desc->src_stride_cols < desc->cols ||
        desc->src_row_offset < 0 || desc->src_col_offset < 0 ||
        !mul_i64_safe(desc->rows, desc->cols, &dst_n) ||
        desc->src_row_offset > INT64_MAX - desc->rows ||
        !mul_i64_safe(static_cast<int64_t>(desc->src_row_offset) + desc->rows - 1, desc->src_stride_cols, &last_row) ||
        last_row > INT64_MAX - (static_cast<int64_t>(desc->src_col_offset) + desc->cols) ||
        (src_min = last_row + static_cast<int64_t>(desc->src_col_offset) + desc->cols, false) ||
        !buf_fits(plan->ctx, desc->src, src_min, es) ||
        !buf_fits(plan->ctx, desc->out, dst_n, es)) {
        mx::detail::set_last_error("invalid copy_submatrix args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CopySubmatrix;
    op.segment_id = desc->segment_id;
    op.copy_submatrix = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_split_transpose_f32(mx_plan plan, const mx_split_transpose_desc* desc) {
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

mx_status add_phase_scatter_f32(mx_plan plan, const mx_phase_scatter_desc* desc) {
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

mx_status add_nhwc_to_nchw(mx_plan plan, const mx_nchw_to_nhwc_desc* desc) {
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

mx_status add_conv2d_s2(mx_plan plan, const mx_conv2d_desc* desc) {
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

mx_status add_vae_patchify(mx_plan plan, const mx_vae_unpatch_desc* desc) {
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

mx_status add_conv1d(mx_plan plan, const mx_conv1d_desc* desc) {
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

mx_status add_cross_attn(mx_plan plan, const mx_cross_attn_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_cross_attn_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    const int32_t kv_heads = desc->num_kv_heads > 0 ? desc->num_kv_heads : desc->num_heads;
    if (desc->seq_q <= 0 || desc->seq_kv <= 0 || desc->num_heads <= 0 || desc->head_dim <= 0 ||
        kv_heads <= 0 || kv_heads > desc->num_heads || (desc->num_heads % kv_heads) != 0) {
        mx::detail::set_last_error("invalid cross_attn head geometry (num_heads/num_kv_heads/head_dim)");
        return MX_ERR_INVALID_ARGUMENT;
    }
    int64_t q_n = 0, kv_n = 0, bias_n = 0;
    if (!mul3_i64_safe(desc->seq_q, desc->num_heads, desc->head_dim, &q_n) ||
        !mul3_i64_safe(desc->seq_kv, kv_heads, desc->head_dim, &kv_n) ||
        !buf_fits(plan->ctx, desc->q, q_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->k, kv_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->v, kv_n, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->out, q_n, sizeof(uint16_t)) ||
        (desc->attn_bias &&
         (!mul3_i64_safe(desc->num_heads, desc->seq_q, desc->seq_kv, &bias_n) ||
          !buf_fits(plan->ctx, desc->attn_bias, bias_n, sizeof(float))))) {
        mx::detail::set_last_error("invalid cross_attn args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::CrossAttn;
    op.segment_id = desc->segment_id;
    op.cross_attn = *desc;
    op.cross_attn.num_kv_heads = kv_heads;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_snake(mx_plan plan, const mx_snake_desc* desc) {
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

mx_status add_conv3d_causal(mx_plan plan, const mx_conv3d_causal_desc* desc) {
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

mx_status add_time_unshuffle_2x(mx_plan plan, const mx_time_unshuffle_2x_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_time_unshuffle_2x_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->x || !desc->y || desc->c_out <= 0 || desc->t_in <= 0 || desc->h <= 0 || desc->w <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::TimeUnshuffle2x;
    op.segment_id = desc->segment_id;
    op.time_unshuffle_2x = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_fp8_gemm(mx_plan plan, const mx_fp8_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fp8_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t mk = 0, kn = 0, mn = 0;
    const size_t sc = dtype_elem_size(desc->dtype_c);
    if ((desc->dtype_a != MX_DTYPE_FP8_E4M3 && desc->dtype_a != MX_DTYPE_FP8_E5M2) ||
        (desc->dtype_b != MX_DTYPE_FP8_E4M3 && desc->dtype_b != MX_DTYPE_FP8_E5M2) ||
        sc == 0 || !mul_i64_safe(desc->m, desc->k, &mk) || !mul_i64_safe(desc->k, desc->n, &kn) || !mul_i64_safe(desc->m, desc->n, &mn) ||
        !buf_fits(plan->ctx, desc->a, mk, 1) ||
        !buf_fits(plan->ctx, desc->b, kn, 1) ||
        !buf_fits(plan->ctx, desc->c, mn, sc)) {
        mx::detail::set_last_error("invalid fp8_gemm args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fp8Gemm;
    op.segment_id = desc->segment_id;
    op.fp8_gemm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_quant_fp8(mx_plan plan, const mx_quant_fp8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_quant_fp8_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t total = 0;
    if (!mul_i64_safe(desc->rows, desc->cols, &total) ||
        !buf_fits(plan->ctx, desc->src_bf16, total, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->out_fp8, total, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->out_scale_f32, 1, sizeof(float))) {
        mx::detail::set_last_error("invalid quant_fp8 args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::QuantFp8;
    op.segment_id = desc->segment_id;
    op.quant_fp8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_vae_res_shortcut(mx_plan plan, const mx_vae_res_shortcut_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_vae_res_shortcut_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if ((desc->mode != 0 && desc->mode != 1) || desc->c_in <= 0 || desc->c_out <= 0 ||
        desc->h_in <= 0 || desc->w_in <= 0 || (desc->factor_s != 1 && desc->factor_s != 2) ||
        (desc->factor_t != 1 && desc->factor_t != 2) || !desc->x || !desc->y)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::VaeResShortcut;
    op.segment_id = desc->segment_id;
    op.vae_res_shortcut = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_fused_w8a16_fp8_gemm(mx_plan plan, const mx_fused_w8a16_fp8_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fused_w8a16_fp8_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t mk = 0, kn = 0, mn = 0;
    if ((desc->fp8_dtype != MX_DTYPE_FP8_E4M3 && desc->fp8_dtype != MX_DTYPE_FP8_E5M2) ||
        desc->scale_mode < 0 || desc->scale_mode > 3 || (desc->scale_mode > 0 && !desc->b_scale_f32) ||
        !mul_i64_safe(desc->m, desc->k, &mk) || !mul_i64_safe(desc->k, desc->n, &kn) || !mul_i64_safe(desc->m, desc->n, &mn) ||
        !buf_fits(plan->ctx, desc->a_bf16, mk, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->b_fp8, kn, sizeof(uint8_t)) ||
        !buf_fits(plan->ctx, desc->c_bf16, mn, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid fused_w8a16_fp8_gemm args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::FusedW8A16Fp8Gemm;
    op.segment_id = desc->segment_id;
    op.fused_w8a16_fp8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

mx_status add_w4a16_gemm(mx_plan plan, const mx_w4a16_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_w4a16_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    int64_t mk = 0, mn = 0, qw_u32 = 0;
    if ((desc->k % 8) != 0 || desc->group_size <= 0 || (desc->format != 0 && desc->format != 1) ||
        !mul_i64_safe(desc->m, desc->k, &mk) || !mul_i64_safe(desc->m, desc->n, &mn) ||
        !mul_i64_safe(desc->n, desc->k / 8, &qw_u32) ||
        !buf_fits(plan->ctx, desc->a_bf16, mk, sizeof(uint16_t)) ||
        !buf_fits(plan->ctx, desc->qweight_u32, qw_u32, sizeof(uint32_t)) ||
        !desc->scales_bf16 ||
        !buf_fits(plan->ctx, desc->c_bf16, mn, sizeof(uint16_t))) {
        mx::detail::set_last_error("invalid w4a16_gemm args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::W4A16Gemm;
    op.segment_id = desc->segment_id;
    op.w4a16_gemm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

} // namespace mx::plan::abi_detail

extern "C" {

MX_API mx_status mx_sampler_linear_combine_f32(
    mx_ctx ctx,
    mx_buf dst_f32,
    mx_buf a_f32,
    float wa,
    mx_buf b_f32,
    float wb,
    mx_buf c_f32,
    float wc,
    int64_t count)
{
    mx::detail::set_last_error("");
    if (!ctx || count <= 0 ||
        !buf_fits(ctx, dst_f32, count, sizeof(float)) ||
        !buf_fits(ctx, a_f32, count, sizeof(float)) ||
        (b_f32 && !buf_fits(ctx, b_f32, count, sizeof(float))) ||
        (c_f32 && !buf_fits(ctx, c_f32, count, sizeof(float)))) {
        mx::detail::set_last_error("invalid mx_sampler_linear_combine_f32 args or buffer bounds exceeded");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::kernels::launch_sampler_linear_combine_f32(
        ctx->compute_stream,
        static_cast<float*>(dst_f32->ptr),
        static_cast<const float*>(a_f32->ptr),
        wa,
        b_f32 ? static_cast<const float*>(b_f32->ptr) : nullptr,
        wb,
        c_f32 ? static_cast<const float*>(c_f32->ptr) : nullptr,
        wc,
        count);
}

} // extern "C"
