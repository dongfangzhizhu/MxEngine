#pragma once

#include "mxengine/mx_abi.h"

/// Audit P1-2 (L0 C ABI v2): internal entry points behind the 11 public orthogonal
/// op-family functions (mx_plan_add_linear/conv/norm/activation/binary/attention/
/// layout/embedding/quantize/transform/state).
///
/// The former 69 per-operator `MX_API mx_plan_add_<op>` exports of ABI 0.9 are no
/// longer part of the public C ABI. Their validation + CompiledPlanOp lowering code
/// is preserved verbatim in these internal C++ functions (same parameter types and
/// semantics), and is only reachable through the typed family dispatcher.
///
/// The 11 built-in tensor primitives that used to be registered as string keys
/// "mx.primitive.*" in CustomOpRegistry (double track) are now typed internal
/// functions declared below. CustomOpRegistry is reserved for third-party external
/// extensions only (op names must NOT start with "mx.").
namespace mx::plan::abi_detail {

// ---- Former 69 per-operator mx_plan_add_* implementations (internal linkage of ABI) ----

// linear family payloads
mx_status add_gemm(mx_plan plan, const mx_gemm_desc* desc);
mx_status add_fp8_gemm(mx_plan plan, const mx_fp8_gemm_desc* desc);
mx_status add_fused_w8a16_fp8_gemm(mx_plan plan, const mx_fused_w8a16_fp8_gemm_desc* desc);
mx_status add_w4a16_gemm(mx_plan plan, const mx_w4a16_gemm_desc* desc);
mx_status add_logits_gemv_bf16(mx_plan plan, const mx_logits_gemv_bf16_desc* desc);

// conv family payloads
mx_status add_conv1d(mx_plan plan, const mx_conv1d_desc* desc);
mx_status add_conv2d(mx_plan plan, const mx_conv2d_desc* desc);
mx_status add_conv2d_s2(mx_plan plan, const mx_conv2d_desc* desc);
mx_status add_conv3d_causal(mx_plan plan, const mx_conv3d_causal_desc* desc);
mx_status add_conv1d_k4(mx_plan plan, const mx_conv1d_k4_desc* desc);
mx_status add_conv1d_k4_state(mx_plan plan, const mx_conv1d_k4_state_desc* desc);
mx_status add_conv_transpose2d(mx_plan plan, const mx_conv_transpose2d_desc* desc);

// norm family payloads
mx_status add_rmsnorm(mx_plan plan, const mx_rmsnorm_desc* desc);
mx_status add_rmsnorm_unit_offset(mx_plan plan, const mx_rmsnorm_desc* desc);
mx_status add_layernorm(mx_plan plan, const mx_layernorm_desc* desc);
mx_status add_groupnorm(mx_plan plan, const mx_groupnorm_desc* desc);

// activation family payloads
mx_status add_silu(mx_plan plan, const mx_elem_unary_desc* desc);
mx_status add_gelu(mx_plan plan, const mx_elem_unary_desc* desc);
mx_status add_tanh(mx_plan plan, const mx_elem_unary_desc* desc);
mx_status add_snake(mx_plan plan, const mx_snake_desc* desc);
mx_status add_folded_snake(mx_plan plan, const mx_folded_snake_desc* desc);
mx_status add_situ(mx_plan plan, const mx_situ_desc* desc);
mx_status add_situ_pair(mx_plan plan, const mx_elem_binary_desc* desc);
mx_status add_swiglu_pair(mx_plan plan, const mx_elem_binary_desc* desc);
mx_status add_geglu_pair(mx_plan plan, const mx_elem_binary_desc* desc);

// binary family payloads
mx_status add_add_bias(mx_plan plan, const mx_add_bias_desc* desc);
mx_status add_add_residual(mx_plan plan, const mx_elem_binary_desc* desc);
mx_status add_residual_gate(mx_plan plan, const mx_residual_gate_desc* desc);

// attention family payloads
mx_status add_sdpa(mx_plan plan, const mx_sdpa_desc* desc);
mx_status add_sdpa_masked(mx_plan plan, const mx_sdpa_masked_desc* desc);
mx_status add_gqa_sdpa(mx_plan plan, const mx_gqa_sdpa_desc* desc);
mx_status add_cross_attn(mx_plan plan, const mx_cross_attn_desc* desc);
mx_status add_vae_attn(mx_plan plan, const mx_vae_attn_desc* desc);
mx_status add_gqa_attn_cache(mx_plan plan, const mx_gqa_attn_cache_desc* desc);
mx_status add_qwen35_gqa(mx_plan plan, const mx_qwen35_gqa_desc* desc);

// layout family payloads
mx_status add_split_qkv(mx_plan plan, const mx_split_qkv_desc* desc);
mx_status add_concat_seq(mx_plan plan, const mx_concat_seq_desc* desc);
mx_status add_concat_cols(mx_plan plan, const mx_concat_cols_desc* desc);
mx_status add_seq_flip(mx_plan plan, const mx_seq_flip_desc* desc);
mx_status add_nchw_to_nhwc(mx_plan plan, const mx_nchw_to_nhwc_desc* desc);
mx_status add_nhwc_to_nchw(mx_plan plan, const mx_nchw_to_nhwc_desc* desc);
mx_status add_vae_patchify(mx_plan plan, const mx_vae_unpatch_desc* desc);
mx_status add_vae_unpatchify(mx_plan plan, const mx_vae_unpatch_desc* desc);
mx_status add_upsample2x(mx_plan plan, const mx_upsample2x_desc* desc);
mx_status add_upsample_nearest(mx_plan plan, const mx_upsample_nearest_desc* desc);
mx_status add_copy_submatrix(mx_plan plan, const mx_copy_submatrix_desc* desc);
mx_status add_split_transpose_f32(mx_plan plan, const mx_split_transpose_desc* desc);
mx_status add_phase_scatter_f32(mx_plan plan, const mx_phase_scatter_desc* desc);
mx_status add_time_unshuffle_2x(mx_plan plan, const mx_time_unshuffle_2x_desc* desc);
mx_status add_vae_res_shortcut(mx_plan plan, const mx_vae_res_shortcut_desc* desc);

// embedding family payloads
mx_status add_embed_bf16(mx_plan plan, const mx_embed_bf16_desc* desc);
mx_status add_embed_i8(mx_plan plan, const mx_embed_i8_desc* desc);
mx_status add_rope(mx_plan plan, const mx_rope_desc* desc);
mx_status add_rope_interleaved(mx_plan plan, const mx_rope_desc* desc);

// quantize family payloads
mx_status add_quant_fp8(mx_plan plan, const mx_quant_fp8_desc* desc);
mx_status add_dequant_i8(mx_plan plan, const mx_dequant_i8_desc* desc);
mx_status add_dequant_i32(mx_plan plan, const mx_dequant_i32_desc* desc);
mx_status add_dequant_w4a8(mx_plan plan, const mx_dequant_w4a8_desc* desc);
mx_status add_dequant_fp8(mx_plan plan, const mx_dequant_fp8_desc* desc);
mx_status add_dequant_gguf(mx_plan plan, const mx_dequant_gguf_desc* desc);
mx_status add_dequant_q4_k_m(mx_plan plan, const mx_dequant_q4_k_m_desc* desc);
mx_status add_svdq_int4_dequant_bf16(mx_plan plan, const mx_svdq_int4_dequant_desc* desc);

// transform family payloads
mx_status add_fwht256(mx_plan plan, const mx_fwht256_desc* desc);
mx_status add_fwht256_quant_i8(mx_plan plan, const mx_fwht256_quant_i8_desc* desc);
mx_status add_fwht256_quant_i8_rmsnorm(mx_plan plan, const mx_fwht256_quant_i8_rmsnorm_desc* desc);
mx_status add_fwht256_quant_i8_swiglu(mx_plan plan, const mx_fwht256_quant_i8_swiglu_desc* desc);

// state family payloads
mx_status add_state_inject(mx_plan plan, const mx_state_inject_desc* desc);
mx_status add_deltanet(mx_plan plan, const mx_deltanet_desc* desc);
mx_status add_deltanet_state(mx_plan plan, const mx_deltanet_state_desc* desc);

// ---- Typed built-in tensor primitives (replaced "mx.primitive.*" CustomOpRegistry entries) ----
//
// Each function validates its typed descriptor/buffer bounds, packs the internal
// args struct into CompiledPlanOp::custom_user_data and lowers to PlanOpKind::CustomOp
// with custom_op_fn pointing at the corresponding exec_builtin_* kernel thunk.

mx_status add_builtin_transpose_2d(mx_plan plan, const mx_transpose_2d_desc* desc);
mx_status add_builtin_copy(mx_plan plan, const mx_copy_desc* desc);
mx_status add_builtin_cast(mx_plan plan, const mx_cast_desc* desc);
mx_status add_builtin_softmax(mx_plan plan, const mx_softmax_desc* desc);
mx_status add_builtin_permute(mx_plan plan, const mx_permute_desc* desc);
mx_status add_builtin_slice(mx_plan plan, const mx_slice_desc* desc);
mx_status add_builtin_broadcast_add_ch(mx_plan plan, const mx_broadcast_add_ch_desc* desc);
mx_status add_builtin_elem_binary_bc(mx_plan plan, const mx_elem_binary_bc_desc* desc);
mx_status add_builtin_elem_binary_nd(mx_plan plan, const mx_elem_binary_nd_desc* desc);
mx_status add_builtin_sincos_embedding(mx_plan plan, const mx_sincos_embedding_desc* desc);
// MX_ACTIVATION_QUICK_GELU shares the mx_elem_unary_desc payload (u.unary).
mx_status add_builtin_quick_gelu(mx_plan plan, const mx_elem_unary_desc* desc);

} // namespace mx::plan::abi_detail
