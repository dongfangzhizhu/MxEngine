#pragma once

#include "core/mx_internal.hpp"

namespace mx::kernels {

mx_status launch_rmsnorm(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* weight,
    const void* shift,
    const void* scale,
    void* y,
    int32_t rows,
    int32_t hidden_dim,
    float eps) noexcept;

mx_status launch_residual_gate(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* residual,
    const void* gate,
    void* out,
    int32_t rows,
    int32_t hidden_dim) noexcept;

mx_status launch_add_residual(
    cudaStream_t stream,
    int32_t dtype,
    const void* a,
    const void* b,
    void* out,
    int64_t count) noexcept;

mx_status launch_situ_pair(
    cudaStream_t stream,
    int32_t dtype,
    const void* hidden,
    const void* gate,
    void* out,
    int64_t count) noexcept;

mx_status launch_concat_seq(
    cudaStream_t stream,
    int32_t dtype,
    const void* a,
    const void* b,
    void* out,
    int64_t count_a,
    int64_t count_b) noexcept;

mx_status launch_silu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int64_t count) noexcept;

// Audit P0-1: CLIP QuickGELU (x * sigmoid(1.702 * x)) in-graph activation (FP32 math, F32/BF16 I/O).
mx_status launch_quick_gelu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int64_t count) noexcept;

mx_status launch_transpose_2d(
    cudaStream_t stream,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* x,
    void* y,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_broadcast_add_ch(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* bias,
    void* y,
    int32_t channels,
    int32_t hw) noexcept;

mx_status launch_elem_cast(
    cudaStream_t stream,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* src,
    void* dst,
    int64_t count) noexcept;

mx_status launch_elem_binary_bc(
    cudaStream_t stream,
    int32_t dtype,
    const void* a,
    const void* b,
    void* y,
    int32_t rows,
    int32_t cols,
    int32_t op_code,
    int32_t bc_mode) noexcept;

// Audit P0-1: In-graph Diffusers sinusoidal embedding for timestep / ADM time_ids (FP32, flip_sin_to_cos).
mx_status launch_sincos_embedding(
    cudaStream_t stream,
    const void* values,
    void* out,
    int32_t count,
    int32_t dim,
    int32_t flip_sin_to_cos) noexcept;

// Audit P1-4: General N-D primitives for exported DiT / multimodal / MoE graphs (rank <= 8).
mx_status launch_softmax(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* y,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_permute(
    cudaStream_t stream,
    int32_t rank,
    int32_t in_dtype,
    int32_t out_dtype,
    const void* x,
    void* y,
    const int32_t* in_shape,
    const int32_t* perm) noexcept;

mx_status launch_slice(
    cudaStream_t stream,
    int32_t rank,
    int32_t dtype,
    const void* x,
    void* y,
    const int32_t* in_shape,
    const int32_t* out_shape,
    const int32_t* starts,
    const int32_t* steps) noexcept;

mx_status launch_elem_binary_nd(
    cudaStream_t stream,
    int32_t rank,
    int32_t dtype,
    int32_t op_code,
    const void* a,
    const void* b,
    void* y,
    const int32_t* a_shape,
    const int32_t* b_shape,
    const int32_t* out_shape) noexcept;

mx_status launch_add_bias(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* bias,
    void* out,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_situ(
    cudaStream_t stream,
    int32_t dtype,
    const void* up_gate,
    void* out,
    int32_t rows,
    int32_t ffn_dim) noexcept;

mx_status launch_split_qkv(
    cudaStream_t stream,
    int32_t dtype,
    const void* qkv,
    void* q,
    void* k,
    void* v,
    int32_t rows,
    int32_t dim) noexcept;

mx_status launch_rope_apply(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* rope_sin_cos,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim) noexcept;

mx_status launch_sdpa(
    cudaStream_t stream,
    int32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    const int32_t* valid_seq_len_ptr = nullptr) noexcept;

mx_status launch_fwht256(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_fwht256_quant_i8(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* x,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_fwht256_quant_i8_rmsnorm(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* x,
    const void* norm_weight,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols,
    float eps) noexcept;

mx_status launch_fwht256_quant_i8_swiglu(
    cudaStream_t stream,
    int32_t in_dtype,
    const void* gate,
    const void* up,
    int8_t* out_i8,
    float* out_scale,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_dequant_i32_to_out(
    cudaStream_t stream,
    int32_t out_dtype,
    const int32_t* c_i32,
    const float* x_scale,
    const float* w_scale,
    void* out,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_dequant_i8_rowwise(
    cudaStream_t stream,
    int32_t out_dtype,
    const int8_t* weight_i8,
    const float* weight_scale,
    void* out,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_vae_bn_unpatchify(
    cudaStream_t stream,
    const float* x,
    const float* bn_mean,
    const float* bn_var,
    float* out_nchw,
    int32_t h,
    int32_t w,
    float bn_eps,
    int32_t layout_tokens) noexcept;

mx_status launch_groupnorm_nchw(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t num_groups,
    float eps,
    int32_t apply_silu) noexcept;

mx_status launch_conv2d_nchw(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t c_in,
    int32_t c_out,
    int32_t h,
    int32_t w,
    int32_t ksize,
    int32_t pad) noexcept;

mx_status launch_im2col_nchw_strip(
    cudaStream_t stream,
    const float* x,
    float* col_out,
    int32_t c_in,
    int32_t h,
    int32_t w,
    int32_t h_start,
    int32_t strip_h,
    int32_t ksize,
    int32_t pad) noexcept;

mx_status launch_add_bias_nchw(
    cudaStream_t stream,
    float* y,
    const float* bias,
    int32_t c_out,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_row_softmax_f32(
    cudaStream_t stream,
    float* x,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_nhwc_rgb01_to_nchw_neg11(
    cudaStream_t stream,
    const float* x_nhwc,
    float* y_nchw,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_im2col_nchw_k3s2_asym(
    cudaStream_t stream,
    const float* x,
    float* col_out,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t h_out_start,
    int32_t strip_h_out,
    int32_t pad = 0) noexcept;

mx_status launch_vae_patchify_bn_norm(
    cudaStream_t stream,
    const float* x_nchw_64,
    const float* bn_mean,
    const float* bn_var,
    float* out_tokens,
    int32_t lh,
    int32_t lw,
    float bn_eps) noexcept;

mx_status launch_f32_to_bf16(
    cudaStream_t stream,
    const float* src_f32,
    void* dst_bf16,
    int64_t count) noexcept;

mx_status launch_euler_step_bf16(
    cudaStream_t stream,
    float* x_f32,
    const void* v_cond_bf16,
    const void* v_uncond_bf16,
    float cfg_scale,
    float dt,
    int64_t count) noexcept;

mx_status launch_upsample_2x_nchw(
    cudaStream_t stream,
    const float* x,
    float* y,
    int32_t c,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_upsample_2x_nchw_bf16(
    cudaStream_t stream,
    const void* x,
    void* y,
    int32_t c,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_vae_spatial_attn(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int32_t c,
    int32_t spatial_len) noexcept;

mx_status launch_vae_res_shortcut(
    cudaStream_t stream,
    const float* x,
    float* y,
    int32_t mode,
    int32_t c_in,
    int32_t c_out,
    int32_t h_in,
    int32_t w_in,
    int32_t factor_s,
    int32_t factor_t) noexcept;

mx_status launch_nchw_to_nhwc_rgb01(
    cudaStream_t stream,
    const float* x_nchw,
    float* y_nhwc,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_dequant_asym_w4a8(
    cudaStream_t stream,
    int32_t out_dtype,
    const uint8_t* weight_packed,
    const float* codebook,
    const float* s_channel,
    const uint8_t* s_rel_fp8,
    void* out,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_swiglu_pair(
    cudaStream_t stream,
    int32_t dtype,
    const void* gate,
    const void* up,
    void* out,
    int64_t count) noexcept;

mx_status launch_causal_conv1d_k4_silu(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const void* weight,
    void* out,
    int32_t seq_len,
    int32_t channels) noexcept;

mx_status launch_rmsnorm_unit_offset(
    cudaStream_t stream,
    const void* x,
    const void* weight,
    void* y,
    int32_t rows,
    int32_t hidden_dim,
    float eps) noexcept;

mx_status launch_embed_lookup_i8(
    cudaStream_t stream,
    const int32_t* token_ids,
    const int8_t* weight_i8,
    const float* weight_scale,
    void* out,
    int32_t seq_len,
    int32_t hidden_dim,
    int32_t vocab_size) noexcept;

mx_status launch_gated_deltanet(
    cudaStream_t stream,
    const void* qkv_conv,
    const void* z_gate,
    const void* a_in,
    const void* b_in,
    const float* a_log,
    const void* dt_bias,
    const float* norm_w,
    void* out,
    int32_t seq_len) noexcept;

mx_status launch_qwen35_causal_gqa(
    cudaStream_t stream,
    const void* q_and_gate,
    const void* k_all,
    const void* v_all,
    const void* q_norm_w,
    const void* k_norm_w,
    void* out,
    int32_t seq_len) noexcept;

mx_status launch_layernorm_bf16(
    cudaStream_t stream, const void* x, const void* weight, const void* bias,
    const void* shift, const void* scale, void* y,
    int32_t rows, int32_t hidden_dim, float eps) noexcept;

mx_status launch_gelu_bf16(cudaStream_t stream, const void* x, void* y, int64_t count) noexcept;

mx_status launch_geglu_pair_bf16(
    cudaStream_t stream, const void* a, const void* b, void* out, int64_t count) noexcept;

mx_status launch_conv1d(
    cudaStream_t stream, int32_t dtype,
    const void* x, const void* w, const void* bias, void* y,
    int32_t c_in, int32_t c_out, int32_t l_in, int32_t k,
    int32_t stride, int32_t pad, int32_t dilation, int32_t apply_gelu) noexcept;

mx_status launch_cross_attn_bf16(
    cudaStream_t stream, const void* q, const void* k, const void* v,
    const float* attn_bias, void* out,
    int32_t seq_q, int32_t seq_kv, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, float scale) noexcept;

mx_status launch_snake_f32(
    cudaStream_t stream, const float* x, const float* alpha, float* y,
    int32_t channels, int32_t length) noexcept;

mx_status launch_dequant_q4_k_m_bf16(
    cudaStream_t stream, const uint8_t* blocks, void* out, int64_t num_blocks) noexcept;

mx_status launch_conv3d_causal_bf16(
    cudaStream_t stream, const void* x, const void* w, const void* bias, void* y,
    int32_t c_in, int32_t c_out, int32_t t_len, int32_t h, int32_t w_dim,
    int32_t kt, int32_t kh, int32_t kw, int32_t pad_h, int32_t pad_w) noexcept;

mx_status launch_embed_bf16(
    cudaStream_t stream,
    const int32_t* ids,
    const void* table,
    void* out,
    int32_t seq_len,
    int32_t dim,
    int32_t vocab_size,
    int32_t base) noexcept;

mx_status launch_state_inject(
    cudaStream_t stream,
    const void* x,
    const void* initial,
    const void* write_raw,
    const void* scale,
    const void* decay,
    void* out,
    int32_t rows,
    int32_t hidden,
    int32_t first,
    float eps) noexcept;

mx_status launch_conv1d_k4_silu_state(
    cudaStream_t stream,
    const void* x,
    const void* weight,
    void* state,
    void* out,
    int32_t seq_len,
    int32_t channels) noexcept;

mx_status launch_deltanet_state(
    cudaStream_t stream,
    const void* qkv_conv,
    const void* z_gate,
    const void* a_in,
    const void* b_in,
    const void* a_log,
    const void* dt_bias,
    const void* norm_w,
    float* state,
    void* out,
    int32_t seq_len) noexcept;

mx_status launch_gqa_attn_cache(
    cudaStream_t stream,
    const void* q_and_gate,
    const void* k_in,
    const void* v_in,
    const void* q_norm_w,
    const void* k_norm_w,
    void* k_cache,
    void* v_cache,
    void* out,
    void* q_rot_out,
    int32_t seq_len,
    int32_t start_pos,
    int32_t capacity,
    int32_t causal,
    const int32_t* pos_buf) noexcept;

mx_status launch_logits_gemv_bf16(
    cudaStream_t stream,
    const void* x,
    const void* table,
    void* out,
    int32_t rows,
    int32_t k) noexcept;

// ACE-Music DiT / VAE auxiliary kernels
mx_status launch_concat_cols_bf16(
    cudaStream_t stream,
    const void* const* srcs,
    const int32_t* src_cols,
    int32_t num_src,
    void* out,
    int32_t rows,
    int32_t total_cols) noexcept;

mx_status launch_seq_flip_bf16(
    cudaStream_t stream,
    const void* x,
    void* out,
    int32_t seq_len,
    int32_t width) noexcept;

mx_status launch_folded_snake_f32(
    cudaStream_t stream,
    const float* x,
    const float* alpha,
    const float* inverse_beta,
    float* out,
    int32_t channels,
    int32_t height,
    int32_t width,
    int32_t mode) noexcept;

mx_status launch_conv_transpose2d_f32(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int32_t c_in,
    int32_t c_out,
    int32_t h_in,
    int32_t w_in,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_h,
    int32_t pad_w) noexcept;

mx_status launch_upsample_nearest_f32(
    cudaStream_t stream,
    const float* x,
    float* out,
    int32_t channels,
    int32_t h_in,
    int32_t w_in,
    int32_t scale_h,
    int32_t scale_w) noexcept;

mx_status launch_copy_submatrix_bf16(
    cudaStream_t stream,
    const void* src,
    void* out,
    int32_t rows,
    int32_t cols,
    int32_t src_stride_cols,
    int32_t src_row_offset,
    int32_t src_col_offset) noexcept;

mx_status launch_split_transpose_f32(
    cudaStream_t stream,
    const float* x,
    float* out,
    int32_t outer,
    int32_t inner,
    int32_t frames) noexcept;

mx_status launch_phase_scatter_f32(
    cudaStream_t stream,
    const float* src,
    float* out,
    int32_t c_out,
    int32_t h_in,
    int32_t w_in,
    int32_t stride_h,
    int32_t stride_w,
    int32_t phase_h,
    int32_t phase_w) noexcept;

mx_status launch_tanh(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    void* out,
    int64_t count) noexcept;

mx_status launch_rope_interleaved(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
    const float* rope_cos_sin,
    void* out,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim) noexcept;

mx_status launch_gqa_sdpa(
    cudaStream_t stream,
    int32_t dtype,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t seq_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_causal) noexcept;

mx_status launch_svdq_int4_dequant_bf16(
    cudaStream_t stream,
    const int8_t* qweight,
    const void* wscales_bf16,
    const void* smooth_factor_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t cols,
    int32_t group_size) noexcept;

mx_status launch_im2col_conv3d_causal_bf16(
    cudaStream_t stream,
    const void* x_bf16,
    void* col_bf16,
    int32_t c_in,
    int32_t t_len,
    int32_t t_idx,
    int32_t h,
    int32_t w_dim,
    int32_t kt,
    int32_t kh,
    int32_t kw,
    int32_t pad_h,
    int32_t pad_w) noexcept;

mx_status launch_add_bias_bf16_chw(
    cudaStream_t stream,
    void* y_bf16,
    const void* bias_bf16,
    int32_t c_out,
    int32_t hw) noexcept;

mx_status launch_dequant_fp8_to_bf16(
    cudaStream_t stream,
    int32_t fp8_dtype,
    const void* src_fp8,
    const float* scale_f32,
    void* out_bf16,
    int32_t rows,
    int32_t cols,
    int32_t scale_mode) noexcept;

mx_status launch_dequant_gguf_bf16(
    cudaStream_t stream,
    int32_t ggml_type,
    const uint8_t* blocks,
    void* out_bf16,
    int64_t num_blocks) noexcept;

mx_status launch_wan_time_unshuffle_2x_bf16(
    cudaStream_t stream,
    const void* x_bf16,
    void* y_bf16,
    int32_t c_out,
    int32_t t_in,
    int32_t h,
    int32_t w) noexcept;

mx_status launch_scale_bf16(
    cudaStream_t stream,
    const void* src_bf16,
    void* dst_bf16,
    float scale,
    int64_t count) noexcept;

mx_status launch_quant_bf16_to_fp8_e4m3(
    cudaStream_t stream,
    const void* src_bf16,
    void* out_fp8,
    float* out_scale_f32,
    int32_t rows,
    int32_t cols) noexcept;

mx_status launch_fused_w8a16_fp8_gemm(
    cudaStream_t stream,
    const void* a_bf16,
    const void* b_fp8,
    const float* b_scale_f32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t fp8_dtype,
    int32_t scale_mode,
    float alpha,
    float beta) noexcept;

mx_status launch_fused_fp8_fp8_fallback_gemm(
    cudaStream_t stream,
    const void* a_fp8,
    const float* a_scale_f32,
    const void* b_fp8,
    const float* b_scale_f32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t dtype_a,
    int32_t dtype_b,
    float alpha,
    float beta) noexcept;

mx_status launch_fused_w4a16_awq_gptq_gemm(
    cudaStream_t stream,
    const void* a_bf16,
    const void* qweight_u32,
    const void* scales_bf16,
    const void* qzeros_u32,
    void* c_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t format) noexcept;

mx_status launch_add_inplace_f32(
    cudaStream_t stream,
    float* dst,
    const float* src,
    int64_t count) noexcept;

mx_status launch_copy_bytes(
    cudaStream_t stream,
    const void* src,
    void* dst,
    uint64_t bytes) noexcept;

mx_status launch_sampler_linear_combine_f32(
    cudaStream_t stream,
    float* dst_f32,
    const float* a_f32,
    float wa,
    const float* b_f32,
    float wb,
    const float* c_f32,
    float wc,
    int64_t count) noexcept;

} // namespace mx::kernels
