#pragma once

#include "mxengine/mx_abi.h"

// Audit P1-2 (L0 C ABI v2): test-only compatibility shim.
//
// The 69 legacy per-operator mx_plan_add_<op> C exports were removed from mx_abi.h
// and unified into 11 typed families (mx_plan_add_linear/conv/norm/activation/binary/
// attention/layout/embedding/quantize/transform/state). Native tests still express
// their scenarios in terms of the 0.9 per-operator descriptors, so this header maps
// each legacy call site onto the matching family descriptor + variant.
//
// These are inline C++ helper functions (no MX_API, no extern "C"): they are NOT
// part of the public ABI and exist only inside native test translation units.

#define MX_TEST_ADD_ADAPTER(fn_name, family_fn, family_type, variant_value, member_name, desc_type) \
    inline mx_status fn_name(mx_plan plan, const desc_type* desc) { \
        family_type f{}; \
        f.struct_size = sizeof(f); \
        f.abi_version = MX_ABI_VERSION; \
        f.variant = variant_value; \
        if (desc != nullptr) { \
            f.segment_id = desc->segment_id; \
            f.u.member_name = *desc; \
        } \
        return family_fn(plan, &f); \
    }

// ---- Family 1: linear (quantized variants mirror payload fields into the A.34 scheme) ----

inline mx_status mx_plan_add_gemm(mx_plan plan, const mx_gemm_desc* desc) {
    mx_linear_desc f{};
    f.struct_size = sizeof(f);
    f.abi_version = MX_ABI_VERSION;
    f.variant = MX_LINEAR_DENSE;
    f.quant.struct_size = sizeof(f.quant);
    f.quant.abi_version = MX_ABI_VERSION;
    f.quant.kind = MX_QSCHEME_NONE;
    if (desc != nullptr) {
        f.segment_id = desc->segment_id;
        f.quant.segment_id = desc->segment_id;
        f.u.dense = *desc;
    }
    return mx_plan_add_linear(plan, &f);
}

inline mx_status mx_plan_add_fp8_gemm(mx_plan plan, const mx_fp8_gemm_desc* desc) {
    mx_linear_desc f{};
    f.struct_size = sizeof(f);
    f.abi_version = MX_ABI_VERSION;
    f.variant = MX_LINEAR_FP8;
    f.quant.struct_size = sizeof(f.quant);
    f.quant.abi_version = MX_ABI_VERSION;
    f.quant.kind = MX_QSCHEME_FP8_E4M3;
    if (desc != nullptr) {
        f.segment_id = desc->segment_id;
        f.quant.segment_id = desc->segment_id;
        f.u.fp8 = *desc;
        f.quant.kind = (desc->dtype_a == MX_DTYPE_FP8_E5M2) ? MX_QSCHEME_FP8_E5M2 : MX_QSCHEME_FP8_E4M3;
        f.quant.scale_a = desc->a_scale_f32;
        f.quant.scale_b = desc->b_scale_f32;
    }
    return mx_plan_add_linear(plan, &f);
}

inline mx_status mx_plan_add_fused_w8a16_fp8_gemm(mx_plan plan, const mx_fused_w8a16_fp8_gemm_desc* desc) {
    mx_linear_desc f{};
    f.struct_size = sizeof(f);
    f.abi_version = MX_ABI_VERSION;
    f.variant = MX_LINEAR_FUSED_W8A16_FP8;
    f.quant.struct_size = sizeof(f.quant);
    f.quant.abi_version = MX_ABI_VERSION;
    f.quant.kind = MX_QSCHEME_FP8_E4M3;
    if (desc != nullptr) {
        f.segment_id = desc->segment_id;
        f.quant.segment_id = desc->segment_id;
        f.u.fused_w8a16_fp8 = *desc;
        f.quant.kind = (desc->fp8_dtype == MX_DTYPE_FP8_E5M2) ? MX_QSCHEME_FP8_E5M2 : MX_QSCHEME_FP8_E4M3;
        f.quant.scale_mode = desc->scale_mode;
        f.quant.scale_b = desc->b_scale_f32;
    }
    return mx_plan_add_linear(plan, &f);
}

inline mx_status mx_plan_add_w4a16_gemm(mx_plan plan, const mx_w4a16_gemm_desc* desc) {
    mx_linear_desc f{};
    f.struct_size = sizeof(f);
    f.abi_version = MX_ABI_VERSION;
    f.variant = MX_LINEAR_W4A16;
    f.quant.struct_size = sizeof(f.quant);
    f.quant.abi_version = MX_ABI_VERSION;
    f.quant.kind = MX_QSCHEME_W4A16_AWQ;
    if (desc != nullptr) {
        f.segment_id = desc->segment_id;
        f.quant.segment_id = desc->segment_id;
        f.u.w4a16 = *desc;
        f.quant.kind = (desc->format == 1) ? MX_QSCHEME_W4A16_GPTQ : MX_QSCHEME_W4A16_AWQ;
        f.quant.group_size = desc->group_size;
        f.quant.scales = desc->scales_bf16;
        f.quant.zeros = desc->qzeros_u32;
    }
    return mx_plan_add_linear(plan, &f);
}

inline mx_status mx_plan_add_logits_gemv_bf16(mx_plan plan, const mx_logits_gemv_bf16_desc* desc) {
    mx_linear_desc f{};
    f.struct_size = sizeof(f);
    f.abi_version = MX_ABI_VERSION;
    f.variant = MX_LINEAR_LOGITS_BF16;
    f.quant.struct_size = sizeof(f.quant);
    f.quant.abi_version = MX_ABI_VERSION;
    f.quant.kind = MX_QSCHEME_NONE;
    if (desc != nullptr) {
        f.segment_id = desc->segment_id;
        f.quant.segment_id = desc->segment_id;
        f.u.logits_bf16 = *desc;
    }
    return mx_plan_add_linear(plan, &f);
}

// ---- Family 2: conv ----
MX_TEST_ADD_ADAPTER(mx_plan_add_conv1d, mx_plan_add_conv, mx_conv_desc, MX_CONV_1D, conv1d, mx_conv1d_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv2d, mx_plan_add_conv, mx_conv_desc, MX_CONV_2D, conv2d, mx_conv2d_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv2d_s2, mx_plan_add_conv, mx_conv_desc, MX_CONV_2D_S2, conv2d, mx_conv2d_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv3d_causal, mx_plan_add_conv, mx_conv_desc, MX_CONV_3D_CAUSAL, conv3d_causal, mx_conv3d_causal_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv1d_k4, mx_plan_add_conv, mx_conv_desc, MX_CONV_1D_K4, conv1d_k4, mx_conv1d_k4_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv1d_k4_state, mx_plan_add_conv, mx_conv_desc, MX_CONV_1D_K4_STATEFUL, conv1d_k4_state, mx_conv1d_k4_state_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_conv_transpose2d, mx_plan_add_conv, mx_conv_desc, MX_CONV_TRANSPOSE2D, transpose2d, mx_conv_transpose2d_desc)

// ---- Family 3: norm ----
MX_TEST_ADD_ADAPTER(mx_plan_add_rmsnorm, mx_plan_add_norm, mx_norm_desc, MX_NORM_RMSNORM, rmsnorm, mx_rmsnorm_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_rmsnorm_unit_offset, mx_plan_add_norm, mx_norm_desc, MX_NORM_RMSNORM_UNIT_OFFSET, rmsnorm, mx_rmsnorm_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_layernorm, mx_plan_add_norm, mx_norm_desc, MX_NORM_LAYERNORM, layernorm, mx_layernorm_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_groupnorm, mx_plan_add_norm, mx_norm_desc, MX_NORM_GROUPNORM, groupnorm, mx_groupnorm_desc)

// ---- Family 4: activation ----
MX_TEST_ADD_ADAPTER(mx_plan_add_silu, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_SILU, unary, mx_elem_unary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_gelu, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_GELU, unary, mx_elem_unary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_tanh, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_TANH, unary, mx_elem_unary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_snake, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_SNAKE, snake, mx_snake_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_folded_snake, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_FOLDED_SNAKE, folded_snake, mx_folded_snake_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_situ, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_SITU, situ, mx_situ_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_situ_pair, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_SITU_PAIR, pair, mx_elem_binary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_swiglu_pair, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_SWIGLU_PAIR, pair, mx_elem_binary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_geglu_pair, mx_plan_add_activation, mx_activation_desc, MX_ACTIVATION_GEGLU_PAIR, pair, mx_elem_binary_desc)

// ---- Family 5: binary ----
MX_TEST_ADD_ADAPTER(mx_plan_add_add_bias, mx_plan_add_binary, mx_binary_desc, MX_BINARY_ADD_BIAS, add_bias, mx_add_bias_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_add_residual, mx_plan_add_binary, mx_binary_desc, MX_BINARY_ADD_RESIDUAL, elem, mx_elem_binary_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_residual_gate, mx_plan_add_binary, mx_binary_desc, MX_BINARY_RESIDUAL_GATE, residual_gate, mx_residual_gate_desc)

// ---- Family 6: attention ----
MX_TEST_ADD_ADAPTER(mx_plan_add_sdpa, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_SDPA, sdpa, mx_sdpa_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_sdpa_masked, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_SDPA_MASKED, sdpa_masked, mx_sdpa_masked_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_gqa_sdpa, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_GQA_SDPA, gqa_sdpa, mx_gqa_sdpa_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_cross_attn, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_CROSS_ATTN, cross_attn, mx_cross_attn_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_vae_attn, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_VAE_ATTN, vae_attn, mx_vae_attn_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_gqa_attn_cache, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_GQA_ATTN_CACHE, gqa_attn_cache, mx_gqa_attn_cache_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_qwen35_gqa, mx_plan_add_attention, mx_attention_desc, MX_ATTENTION_GQA_FUSED_QNORM, gqa_fused_qnorm, mx_qwen35_gqa_desc)

// ---- Family 7: layout ----
MX_TEST_ADD_ADAPTER(mx_plan_add_split_qkv, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_SPLIT_QKV, split_qkv, mx_split_qkv_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_concat_seq, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_CONCAT_SEQ, concat_seq, mx_concat_seq_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_concat_cols, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_CONCAT_COLS, concat_cols, mx_concat_cols_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_seq_flip, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_SEQ_FLIP, seq_flip, mx_seq_flip_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_nchw_to_nhwc, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_NCHW_TO_NHWC, nchw_to_nhwc, mx_nchw_to_nhwc_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_nhwc_to_nchw, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_NHWC_TO_NCHW, nchw_to_nhwc, mx_nchw_to_nhwc_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_vae_patchify, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_VAE_PATCHIFY, vae_unpatch, mx_vae_unpatch_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_vae_unpatchify, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_VAE_UNPATCHIFY, vae_unpatch, mx_vae_unpatch_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_upsample2x, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_UPSAMPLE2X, upsample2x, mx_upsample2x_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_upsample_nearest, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_UPSAMPLE_NEAREST, upsample_nearest, mx_upsample_nearest_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_copy_submatrix, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_COPY_SUBMATRIX, copy_submatrix, mx_copy_submatrix_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_split_transpose_f32, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_SPLIT_TRANSPOSE_F32, split_transpose, mx_split_transpose_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_phase_scatter_f32, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_PHASE_SCATTER_F32, phase_scatter, mx_phase_scatter_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_time_unshuffle_2x, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_TIME_UNSHUFFLE_2X, time_unshuffle, mx_time_unshuffle_2x_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_vae_res_shortcut, mx_plan_add_layout, mx_layout_desc, MX_LAYOUT_RES_SHORTCUT, res_shortcut, mx_vae_res_shortcut_desc)

// ---- Family 8: embedding ----
MX_TEST_ADD_ADAPTER(mx_plan_add_embed_bf16, mx_plan_add_embedding, mx_embedding_desc, MX_EMBED_BF16, embed_bf16, mx_embed_bf16_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_embed_i8, mx_plan_add_embedding, mx_embedding_desc, MX_EMBED_I8, embed_i8, mx_embed_i8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_rope, mx_plan_add_embedding, mx_embedding_desc, MX_EMBED_ROPE, rope, mx_rope_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_rope_interleaved, mx_plan_add_embedding, mx_embedding_desc, MX_EMBED_ROPE_INTERLEAVED, rope, mx_rope_desc)

// ---- Family 9: quantize ----
MX_TEST_ADD_ADAPTER(mx_plan_add_quant_fp8, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_QUANT_FP8, quant_fp8, mx_quant_fp8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_i8, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_I8, dequant_i8, mx_dequant_i8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_i32, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_I32, dequant_i32, mx_dequant_i32_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_w4a8, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_W4A8, dequant_w4a8, mx_dequant_w4a8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_fp8, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_FP8, dequant_fp8, mx_dequant_fp8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_gguf, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_GGUF, dequant_gguf, mx_dequant_gguf_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_dequant_q4_k_m, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_DEQUANT_Q4_K_M, dequant_q4_k_m, mx_dequant_q4_k_m_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_svdq_int4_dequant_bf16, mx_plan_add_quantize, mx_quantize_desc, MX_QUANTIZE_SVDQ_INT4_DEQUANT_BF16, svdq_int4, mx_svdq_int4_dequant_desc)

// ---- Family 10: transform ----
MX_TEST_ADD_ADAPTER(mx_plan_add_fwht256, mx_plan_add_transform, mx_transform_desc, MX_TRANSFORM_FWHT256, fwht256, mx_fwht256_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_fwht256_quant_i8, mx_plan_add_transform, mx_transform_desc, MX_TRANSFORM_FWHT256_QUANT_I8, fwht256_quant_i8, mx_fwht256_quant_i8_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_fwht256_quant_i8_rmsnorm, mx_plan_add_transform, mx_transform_desc, MX_TRANSFORM_FWHT256_QUANT_I8_RMSNORM, fwht256_quant_i8_rmsnorm, mx_fwht256_quant_i8_rmsnorm_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_fwht256_quant_i8_swiglu, mx_plan_add_transform, mx_transform_desc, MX_TRANSFORM_FWHT256_QUANT_I8_SWIGLU, fwht256_quant_i8_swiglu, mx_fwht256_quant_i8_swiglu_desc)

// ---- Family 11: state ----
MX_TEST_ADD_ADAPTER(mx_plan_add_state_inject, mx_plan_add_state, mx_state_desc, MX_STATE_STATE_INJECT, state_inject, mx_state_inject_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_deltanet, mx_plan_add_state, mx_state_desc, MX_STATE_DELTANET, deltanet, mx_deltanet_desc)
MX_TEST_ADD_ADAPTER(mx_plan_add_deltanet_state, mx_plan_add_state, mx_state_desc, MX_STATE_DELTANET_STATEFUL, deltanet_state, mx_deltanet_state_desc)

#undef MX_TEST_ADD_ADAPTER
