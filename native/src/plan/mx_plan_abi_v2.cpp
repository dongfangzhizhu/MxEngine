#include "plan/mx_plan_internal.hpp"
#include "plan/mx_plan_abi_detail.hpp"

#include <cstdio>

using mx::plan::validate_plan_add;
using namespace mx::plan::abi_detail;

namespace {

template <typename TDesc>
void set_unknown_variant(const char* family, const TDesc* desc) noexcept {
    char msg[96];
    std::snprintf(msg, sizeof(msg), "unknown %s variant %d", family, static_cast<int>(desc->variant));
    mx::detail::set_last_error(msg);
}

} // namespace

extern "C" {

/* ============================================================================
 * L0 C ABI v2 (Audit P1-2): 11 orthogonal op families.
 *
 * Each family function validates the family header, dispatches on `variant`,
 * copies the typed union payload, overwrites its `segment_id` with the family
 * header's authoritative `segment_id`, and forwards to the internal abi_detail
 * implementation (the exact 0.9 code path, semantics-preserving).
 * ============================================================================ */

MX_API mx_status mx_plan_add_linear(mx_plan plan, const mx_linear_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_linear_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    if (desc->quant.struct_size < sizeof(mx_quant_scheme_desc) || desc->quant.abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_linear_desc.quant ABI mismatch");
        return MX_ERR_ABI_MISMATCH;
    }
    if (desc->quant.segment_id != 0 && desc->quant.segment_id != desc->segment_id) {
        mx::detail::set_last_error("mx_linear_desc.quant.segment_id does not match mx_linear_desc.segment_id");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const int32_t qkind = desc->quant.kind;
    switch (desc->variant) {
        case MX_LINEAR_DENSE: {
            if (qkind != MX_QSCHEME_NONE) {
                mx::detail::set_last_error("mx_linear_desc MX_LINEAR_DENSE requires quant.kind == MX_QSCHEME_NONE");
                return MX_ERR_INVALID_ARGUMENT;
            }
            mx_gemm_desc payload = desc->u.dense;
            payload.segment_id = desc->segment_id;
            return add_gemm(plan, &payload);
        }
        case MX_LINEAR_FP8: {
            if (qkind != MX_QSCHEME_FP8_E4M3 && qkind != MX_QSCHEME_FP8_E5M2) {
                mx::detail::set_last_error("mx_linear_desc MX_LINEAR_FP8 requires quant.kind FP8_E4M3 or FP8_E5M2");
                return MX_ERR_INVALID_ARGUMENT;
            }
            mx_fp8_gemm_desc payload = desc->u.fp8;
            payload.segment_id = desc->segment_id;
            payload.dtype_a = (qkind == MX_QSCHEME_FP8_E4M3) ? MX_DTYPE_FP8_E4M3 : MX_DTYPE_FP8_E5M2;
            payload.a_scale_f32 = desc->quant.scale_a;
            payload.b_scale_f32 = desc->quant.scale_b;
            return add_fp8_gemm(plan, &payload);
        }
        case MX_LINEAR_FUSED_W8A16_FP8: {
            if (qkind != MX_QSCHEME_FP8_E4M3 && qkind != MX_QSCHEME_FP8_E5M2) {
                mx::detail::set_last_error("mx_linear_desc MX_LINEAR_FUSED_W8A16_FP8 requires quant.kind FP8_E4M3 or FP8_E5M2");
                return MX_ERR_INVALID_ARGUMENT;
            }
            mx_fused_w8a16_fp8_gemm_desc payload = desc->u.fused_w8a16_fp8;
            payload.segment_id = desc->segment_id;
            payload.fp8_dtype = (qkind == MX_QSCHEME_FP8_E4M3) ? MX_DTYPE_FP8_E4M3 : MX_DTYPE_FP8_E5M2;
            payload.scale_mode = desc->quant.scale_mode;
            payload.b_scale_f32 = desc->quant.scale_b;
            return add_fused_w8a16_fp8_gemm(plan, &payload);
        }
        case MX_LINEAR_W4A16: {
            if (qkind != MX_QSCHEME_W4A16_AWQ && qkind != MX_QSCHEME_W4A16_GPTQ) {
                mx::detail::set_last_error("mx_linear_desc MX_LINEAR_W4A16 requires quant.kind W4A16_AWQ or W4A16_GPTQ");
                return MX_ERR_INVALID_ARGUMENT;
            }
            mx_w4a16_gemm_desc payload = desc->u.w4a16;
            payload.segment_id = desc->segment_id;
            payload.format = (qkind == MX_QSCHEME_W4A16_GPTQ) ? 1 : 0;
            payload.group_size = desc->quant.group_size;
            payload.scales_bf16 = desc->quant.scales;
            payload.qzeros_u32 = desc->quant.zeros;
            return add_w4a16_gemm(plan, &payload);
        }
        case MX_LINEAR_LOGITS_BF16: {
            if (qkind != MX_QSCHEME_NONE) {
                mx::detail::set_last_error("mx_linear_desc MX_LINEAR_LOGITS_BF16 requires quant.kind == MX_QSCHEME_NONE");
                return MX_ERR_INVALID_ARGUMENT;
            }
            mx_logits_gemv_bf16_desc payload = desc->u.logits_bf16;
            payload.segment_id = desc->segment_id;
            return add_logits_gemv_bf16(plan, &payload);
        }
        default:
            set_unknown_variant("mx_linear_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_conv(mx_plan plan, const mx_conv_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_conv_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_CONV_1D: {
            mx_conv1d_desc payload = desc->u.conv1d;
            payload.segment_id = desc->segment_id;
            return add_conv1d(plan, &payload);
        }
        case MX_CONV_2D: {
            mx_conv2d_desc payload = desc->u.conv2d;
            payload.segment_id = desc->segment_id;
            return add_conv2d(plan, &payload);
        }
        case MX_CONV_2D_S2: {
            mx_conv2d_desc payload = desc->u.conv2d;
            payload.segment_id = desc->segment_id;
            return add_conv2d_s2(plan, &payload);
        }
        case MX_CONV_3D_CAUSAL: {
            mx_conv3d_causal_desc payload = desc->u.conv3d_causal;
            payload.segment_id = desc->segment_id;
            return add_conv3d_causal(plan, &payload);
        }
        case MX_CONV_1D_K4: {
            mx_conv1d_k4_desc payload = desc->u.conv1d_k4;
            payload.segment_id = desc->segment_id;
            return add_conv1d_k4(plan, &payload);
        }
        case MX_CONV_1D_K4_STATEFUL: {
            mx_conv1d_k4_state_desc payload = desc->u.conv1d_k4_state;
            payload.segment_id = desc->segment_id;
            return add_conv1d_k4_state(plan, &payload);
        }
        case MX_CONV_TRANSPOSE2D: {
            mx_conv_transpose2d_desc payload = desc->u.transpose2d;
            payload.segment_id = desc->segment_id;
            return add_conv_transpose2d(plan, &payload);
        }
        default:
            set_unknown_variant("mx_conv_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_norm(mx_plan plan, const mx_norm_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_norm_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_NORM_RMSNORM: {
            mx_rmsnorm_desc payload = desc->u.rmsnorm;
            payload.segment_id = desc->segment_id;
            return add_rmsnorm(plan, &payload);
        }
        case MX_NORM_RMSNORM_UNIT_OFFSET: {
            mx_rmsnorm_desc payload = desc->u.rmsnorm;
            payload.segment_id = desc->segment_id;
            return add_rmsnorm_unit_offset(plan, &payload);
        }
        case MX_NORM_LAYERNORM: {
            mx_layernorm_desc payload = desc->u.layernorm;
            payload.segment_id = desc->segment_id;
            return add_layernorm(plan, &payload);
        }
        case MX_NORM_GROUPNORM: {
            mx_groupnorm_desc payload = desc->u.groupnorm;
            payload.segment_id = desc->segment_id;
            return add_groupnorm(plan, &payload);
        }
        default:
            set_unknown_variant("mx_norm_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_activation(mx_plan plan, const mx_activation_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_activation_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_ACTIVATION_SILU: {
            mx_elem_unary_desc payload = desc->u.unary;
            payload.segment_id = desc->segment_id;
            return add_silu(plan, &payload);
        }
        case MX_ACTIVATION_GELU: {
            mx_elem_unary_desc payload = desc->u.unary;
            payload.segment_id = desc->segment_id;
            return add_gelu(plan, &payload);
        }
        case MX_ACTIVATION_TANH: {
            mx_elem_unary_desc payload = desc->u.unary;
            payload.segment_id = desc->segment_id;
            return add_tanh(plan, &payload);
        }
        case MX_ACTIVATION_QUICK_GELU: {
            mx_elem_unary_desc payload = desc->u.unary;
            payload.segment_id = desc->segment_id;
            return add_builtin_quick_gelu(plan, &payload);
        }
        case MX_ACTIVATION_CAST: {
            mx_cast_desc payload = desc->u.cast;
            payload.segment_id = desc->segment_id;
            return add_builtin_cast(plan, &payload);
        }
        case MX_ACTIVATION_SOFTMAX: {
            mx_softmax_desc payload = desc->u.softmax;
            payload.segment_id = desc->segment_id;
            return add_builtin_softmax(plan, &payload);
        }
        case MX_ACTIVATION_SNAKE: {
            mx_snake_desc payload = desc->u.snake;
            payload.segment_id = desc->segment_id;
            return add_snake(plan, &payload);
        }
        case MX_ACTIVATION_FOLDED_SNAKE: {
            mx_folded_snake_desc payload = desc->u.folded_snake;
            payload.segment_id = desc->segment_id;
            return add_folded_snake(plan, &payload);
        }
        case MX_ACTIVATION_SITU: {
            mx_situ_desc payload = desc->u.situ;
            payload.segment_id = desc->segment_id;
            return add_situ(plan, &payload);
        }
        case MX_ACTIVATION_SITU_PAIR: {
            mx_elem_binary_desc payload = desc->u.pair;
            payload.segment_id = desc->segment_id;
            return add_situ_pair(plan, &payload);
        }
        case MX_ACTIVATION_SWIGLU_PAIR: {
            mx_elem_binary_desc payload = desc->u.pair;
            payload.segment_id = desc->segment_id;
            return add_swiglu_pair(plan, &payload);
        }
        case MX_ACTIVATION_GEGLU_PAIR: {
            mx_elem_binary_desc payload = desc->u.pair;
            payload.segment_id = desc->segment_id;
            return add_geglu_pair(plan, &payload);
        }
        default:
            set_unknown_variant("mx_activation_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_binary(mx_plan plan, const mx_binary_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_binary_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_BINARY_ADD_BIAS: {
            mx_add_bias_desc payload = desc->u.add_bias;
            payload.segment_id = desc->segment_id;
            return add_add_bias(plan, &payload);
        }
        case MX_BINARY_ADD_RESIDUAL: {
            mx_elem_binary_desc payload = desc->u.elem;
            payload.segment_id = desc->segment_id;
            return add_add_residual(plan, &payload);
        }
        case MX_BINARY_RESIDUAL_GATE: {
            mx_residual_gate_desc payload = desc->u.residual_gate;
            payload.segment_id = desc->segment_id;
            return add_residual_gate(plan, &payload);
        }
        case MX_BINARY_BROADCAST_ADD_CH: {
            mx_broadcast_add_ch_desc payload = desc->u.broadcast_add_ch;
            payload.segment_id = desc->segment_id;
            return add_builtin_broadcast_add_ch(plan, &payload);
        }
        case MX_BINARY_ELEM_BC: {
            mx_elem_binary_bc_desc payload = desc->u.elem_bc;
            payload.segment_id = desc->segment_id;
            return add_builtin_elem_binary_bc(plan, &payload);
        }
        case MX_BINARY_ELEM_ND: {
            mx_elem_binary_nd_desc payload = desc->u.elem_nd;
            payload.segment_id = desc->segment_id;
            return add_builtin_elem_binary_nd(plan, &payload);
        }
        default:
            set_unknown_variant("mx_binary_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_attention(mx_plan plan, const mx_attention_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_attention_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_ATTENTION_SDPA: {
            mx_sdpa_desc payload = desc->u.sdpa;
            payload.segment_id = desc->segment_id;
            return add_sdpa(plan, &payload);
        }
        case MX_ATTENTION_SDPA_MASKED: {
            mx_sdpa_masked_desc payload = desc->u.sdpa_masked;
            payload.segment_id = desc->segment_id;
            return add_sdpa_masked(plan, &payload);
        }
        case MX_ATTENTION_GQA_SDPA: {
            mx_gqa_sdpa_desc payload = desc->u.gqa_sdpa;
            payload.segment_id = desc->segment_id;
            return add_gqa_sdpa(plan, &payload);
        }
        case MX_ATTENTION_CROSS_ATTN: {
            mx_cross_attn_desc payload = desc->u.cross_attn;
            payload.segment_id = desc->segment_id;
            return add_cross_attn(plan, &payload);
        }
        case MX_ATTENTION_VAE_ATTN: {
            mx_vae_attn_desc payload = desc->u.vae_attn;
            payload.segment_id = desc->segment_id;
            return add_vae_attn(plan, &payload);
        }
        case MX_ATTENTION_GQA_ATTN_CACHE: {
            mx_gqa_attn_cache_desc payload = desc->u.gqa_attn_cache;
            payload.segment_id = desc->segment_id;
            return add_gqa_attn_cache(plan, &payload);
        }
        case MX_ATTENTION_GQA_FUSED_QNORM: {
            mx_qwen35_gqa_desc payload = desc->u.gqa_fused_qnorm;
            payload.segment_id = desc->segment_id;
            return add_qwen35_gqa(plan, &payload);
        }
        default:
            set_unknown_variant("mx_attention_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_layout(mx_plan plan, const mx_layout_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_layout_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_LAYOUT_TRANSPOSE_2D: {
            mx_transpose_2d_desc payload = desc->u.transpose_2d;
            payload.segment_id = desc->segment_id;
            return add_builtin_transpose_2d(plan, &payload);
        }
        case MX_LAYOUT_PERMUTE: {
            mx_permute_desc payload = desc->u.permute;
            payload.segment_id = desc->segment_id;
            return add_builtin_permute(plan, &payload);
        }
        case MX_LAYOUT_SLICE: {
            mx_slice_desc payload = desc->u.slice;
            payload.segment_id = desc->segment_id;
            return add_builtin_slice(plan, &payload);
        }
        case MX_LAYOUT_COPY: {
            mx_copy_desc payload = desc->u.copy;
            payload.segment_id = desc->segment_id;
            return add_builtin_copy(plan, &payload);
        }
        case MX_LAYOUT_SPLIT_QKV: {
            mx_split_qkv_desc payload = desc->u.split_qkv;
            payload.segment_id = desc->segment_id;
            return add_split_qkv(plan, &payload);
        }
        case MX_LAYOUT_CONCAT_SEQ: {
            mx_concat_seq_desc payload = desc->u.concat_seq;
            payload.segment_id = desc->segment_id;
            return add_concat_seq(plan, &payload);
        }
        case MX_LAYOUT_CONCAT_COLS: {
            mx_concat_cols_desc payload = desc->u.concat_cols;
            payload.segment_id = desc->segment_id;
            return add_concat_cols(plan, &payload);
        }
        case MX_LAYOUT_SEQ_FLIP: {
            mx_seq_flip_desc payload = desc->u.seq_flip;
            payload.segment_id = desc->segment_id;
            return add_seq_flip(plan, &payload);
        }
        case MX_LAYOUT_NCHW_TO_NHWC: {
            mx_nchw_to_nhwc_desc payload = desc->u.nchw_to_nhwc;
            payload.segment_id = desc->segment_id;
            return add_nchw_to_nhwc(plan, &payload);
        }
        case MX_LAYOUT_NHWC_TO_NCHW: {
            mx_nchw_to_nhwc_desc payload = desc->u.nchw_to_nhwc;
            payload.segment_id = desc->segment_id;
            return add_nhwc_to_nchw(plan, &payload);
        }
        case MX_LAYOUT_VAE_PATCHIFY: {
            mx_vae_unpatch_desc payload = desc->u.vae_unpatch;
            payload.segment_id = desc->segment_id;
            return add_vae_patchify(plan, &payload);
        }
        case MX_LAYOUT_VAE_UNPATCHIFY: {
            mx_vae_unpatch_desc payload = desc->u.vae_unpatch;
            payload.segment_id = desc->segment_id;
            return add_vae_unpatchify(plan, &payload);
        }
        case MX_LAYOUT_UPSAMPLE2X: {
            mx_upsample2x_desc payload = desc->u.upsample2x;
            payload.segment_id = desc->segment_id;
            return add_upsample2x(plan, &payload);
        }
        case MX_LAYOUT_UPSAMPLE_NEAREST: {
            mx_upsample_nearest_desc payload = desc->u.upsample_nearest;
            payload.segment_id = desc->segment_id;
            return add_upsample_nearest(plan, &payload);
        }
        case MX_LAYOUT_COPY_SUBMATRIX: {
            mx_copy_submatrix_desc payload = desc->u.copy_submatrix;
            payload.segment_id = desc->segment_id;
            return add_copy_submatrix(plan, &payload);
        }
        case MX_LAYOUT_SPLIT_TRANSPOSE_F32: {
            mx_split_transpose_desc payload = desc->u.split_transpose;
            payload.segment_id = desc->segment_id;
            return add_split_transpose_f32(plan, &payload);
        }
        case MX_LAYOUT_PHASE_SCATTER_F32: {
            mx_phase_scatter_desc payload = desc->u.phase_scatter;
            payload.segment_id = desc->segment_id;
            return add_phase_scatter_f32(plan, &payload);
        }
        case MX_LAYOUT_TIME_UNSHUFFLE_2X: {
            mx_time_unshuffle_2x_desc payload = desc->u.time_unshuffle;
            payload.segment_id = desc->segment_id;
            return add_time_unshuffle_2x(plan, &payload);
        }
        case MX_LAYOUT_RES_SHORTCUT: {
            mx_vae_res_shortcut_desc payload = desc->u.res_shortcut;
            payload.segment_id = desc->segment_id;
            return add_vae_res_shortcut(plan, &payload);
        }
        default:
            set_unknown_variant("mx_layout_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_embedding(mx_plan plan, const mx_embedding_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_embedding_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_EMBED_BF16: {
            mx_embed_bf16_desc payload = desc->u.embed_bf16;
            payload.segment_id = desc->segment_id;
            return add_embed_bf16(plan, &payload);
        }
        case MX_EMBED_I8: {
            mx_embed_i8_desc payload = desc->u.embed_i8;
            payload.segment_id = desc->segment_id;
            return add_embed_i8(plan, &payload);
        }
        case MX_EMBED_ROPE: {
            mx_rope_desc payload = desc->u.rope;
            payload.segment_id = desc->segment_id;
            return add_rope(plan, &payload);
        }
        case MX_EMBED_ROPE_INTERLEAVED: {
            mx_rope_desc payload = desc->u.rope;
            payload.segment_id = desc->segment_id;
            return add_rope_interleaved(plan, &payload);
        }
        case MX_EMBED_SINCOS: {
            mx_sincos_embedding_desc payload = desc->u.sincos;
            payload.segment_id = desc->segment_id;
            return add_builtin_sincos_embedding(plan, &payload);
        }
        default:
            set_unknown_variant("mx_embedding_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_quantize(mx_plan plan, const mx_quantize_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_quantize_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_QUANTIZE_QUANT_FP8: {
            mx_quant_fp8_desc payload = desc->u.quant_fp8;
            payload.segment_id = desc->segment_id;
            return add_quant_fp8(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_I8: {
            mx_dequant_i8_desc payload = desc->u.dequant_i8;
            payload.segment_id = desc->segment_id;
            return add_dequant_i8(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_I32: {
            mx_dequant_i32_desc payload = desc->u.dequant_i32;
            payload.segment_id = desc->segment_id;
            return add_dequant_i32(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_W4A8: {
            mx_dequant_w4a8_desc payload = desc->u.dequant_w4a8;
            payload.segment_id = desc->segment_id;
            return add_dequant_w4a8(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_FP8: {
            mx_dequant_fp8_desc payload = desc->u.dequant_fp8;
            payload.segment_id = desc->segment_id;
            return add_dequant_fp8(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_GGUF: {
            mx_dequant_gguf_desc payload = desc->u.dequant_gguf;
            payload.segment_id = desc->segment_id;
            return add_dequant_gguf(plan, &payload);
        }
        case MX_QUANTIZE_DEQUANT_Q4_K_M: {
            mx_dequant_q4_k_m_desc payload = desc->u.dequant_q4_k_m;
            payload.segment_id = desc->segment_id;
            return add_dequant_q4_k_m(plan, &payload);
        }
        case MX_QUANTIZE_SVDQ_INT4_DEQUANT_BF16: {
            mx_svdq_int4_dequant_desc payload = desc->u.svdq_int4;
            payload.segment_id = desc->segment_id;
            return add_svdq_int4_dequant_bf16(plan, &payload);
        }
        default:
            set_unknown_variant("mx_quantize_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_transform(mx_plan plan, const mx_transform_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_transform_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_TRANSFORM_FWHT256: {
            mx_fwht256_desc payload = desc->u.fwht256;
            payload.segment_id = desc->segment_id;
            return add_fwht256(plan, &payload);
        }
        case MX_TRANSFORM_FWHT256_QUANT_I8: {
            mx_fwht256_quant_i8_desc payload = desc->u.fwht256_quant_i8;
            payload.segment_id = desc->segment_id;
            return add_fwht256_quant_i8(plan, &payload);
        }
        case MX_TRANSFORM_FWHT256_QUANT_I8_RMSNORM: {
            mx_fwht256_quant_i8_rmsnorm_desc payload = desc->u.fwht256_quant_i8_rmsnorm;
            payload.segment_id = desc->segment_id;
            return add_fwht256_quant_i8_rmsnorm(plan, &payload);
        }
        case MX_TRANSFORM_FWHT256_QUANT_I8_SWIGLU: {
            mx_fwht256_quant_i8_swiglu_desc payload = desc->u.fwht256_quant_i8_swiglu;
            payload.segment_id = desc->segment_id;
            return add_fwht256_quant_i8_swiglu(plan, &payload);
        }
        default:
            set_unknown_variant("mx_transform_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

MX_API mx_status mx_plan_add_state(mx_plan plan, const mx_state_desc* desc) {
    mx_status st = validate_plan_add(plan, desc, "mx_state_desc ABI mismatch");
    if (st != MX_STATUS_OK) return st;
    switch (desc->variant) {
        case MX_STATE_STATE_INJECT: {
            mx_state_inject_desc payload = desc->u.state_inject;
            payload.segment_id = desc->segment_id;
            return add_state_inject(plan, &payload);
        }
        case MX_STATE_DELTANET: {
            mx_deltanet_desc payload = desc->u.deltanet;
            payload.segment_id = desc->segment_id;
            return add_deltanet(plan, &payload);
        }
        case MX_STATE_DELTANET_STATEFUL: {
            mx_deltanet_state_desc payload = desc->u.deltanet_state;
            payload.segment_id = desc->segment_id;
            return add_deltanet_state(plan, &payload);
        }
        default:
            set_unknown_variant("mx_state_desc", desc);
            return MX_ERR_INVALID_ARGUMENT;
    }
}

} // extern "C"
