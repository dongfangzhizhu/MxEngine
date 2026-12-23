#include "plan/mx_plan_internal.hpp"

using mx::plan::CompiledPlanOp;
using mx::plan::PlanOpKind;
using mx::plan::validate_plan_add;

extern "C" {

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
    if (desc->c <= 0 || desc->h <= 0 || desc->w <= 0 || desc->num_groups < 0 || !desc->x || !desc->weight || !desc->bias || !desc->y) return MX_ERR_INVALID_ARGUMENT;
    if (desc->num_groups > 0 && (desc->c % desc->num_groups) != 0) return MX_ERR_INVALID_ARGUMENT;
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

MX_API mx_status mx_plan_add_time_unshuffle_2x(mx_plan plan, const mx_time_unshuffle_2x_desc* desc) {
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

MX_API mx_status mx_plan_add_fp8_gemm(mx_plan plan, const mx_fp8_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fp8_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->a || !desc->b || !desc->c || desc->m <= 0 || desc->n <= 0 || desc->k <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    if ((desc->dtype_a != MX_DTYPE_FP8_E4M3 && desc->dtype_a != MX_DTYPE_FP8_E5M2) ||
        (desc->dtype_b != MX_DTYPE_FP8_E4M3 && desc->dtype_b != MX_DTYPE_FP8_E5M2)) {
        mx::detail::set_last_error("mx_plan_add_fp8_gemm requires FP8_E4M3 or FP8_E5M2 inputs");
        return MX_ERR_INVALID_ARGUMENT;
    }
    CompiledPlanOp op{};
    op.kind = PlanOpKind::Fp8Gemm;
    op.segment_id = desc->segment_id;
    op.fp8_gemm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_quant_fp8(mx_plan plan, const mx_quant_fp8_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_quant_fp8_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->src_bf16 || !desc->out_fp8 || !desc->out_scale_f32 || desc->rows <= 0 || desc->cols <= 0)
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::QuantFp8;
    op.segment_id = desc->segment_id;
    op.quant_fp8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_vae_res_shortcut(mx_plan plan, const mx_vae_res_shortcut_desc* desc) {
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

MX_API mx_status mx_plan_add_fused_w8a16_fp8_gemm(mx_plan plan, const mx_fused_w8a16_fp8_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_fused_w8a16_fp8_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->a_bf16 || !desc->b_fp8 || !desc->c_bf16 || desc->m <= 0 || desc->n <= 0 || desc->k <= 0 ||
        (desc->fp8_dtype != MX_DTYPE_FP8_E4M3 && desc->fp8_dtype != MX_DTYPE_FP8_E5M2) ||
        desc->scale_mode < 0 || desc->scale_mode > 3 || (desc->scale_mode > 0 && !desc->b_scale_f32))
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::FusedW8A16Fp8Gemm;
    op.segment_id = desc->segment_id;
    op.fused_w8a16_fp8 = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

MX_API mx_status mx_plan_add_w4a16_gemm(mx_plan plan, const mx_w4a16_gemm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_w4a16_gemm_desc abi mismatch");
    if (st != MX_STATUS_OK) return st;
    if (!desc->a_bf16 || !desc->qweight_u32 || !desc->scales_bf16 || !desc->c_bf16 ||
        desc->m <= 0 || desc->n <= 0 || desc->k <= 0 || (desc->k % 8) != 0 ||
        desc->group_size <= 0 || (desc->format != 0 && desc->format != 1))
        return MX_ERR_INVALID_ARGUMENT;
    CompiledPlanOp op{};
    op.kind = PlanOpKind::W4A16Gemm;
    op.segment_id = desc->segment_id;
    op.w4a16_gemm = *desc;
    plan->ops.push_back(op);
    return MX_STATUS_OK;
}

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
    if (!ctx || !dst_f32 || !a_f32 || count <= 0) return MX_ERR_INVALID_ARGUMENT;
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
