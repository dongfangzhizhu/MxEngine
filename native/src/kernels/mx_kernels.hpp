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
    int32_t head_dim) noexcept;

mx_status launch_fwht256(
    cudaStream_t stream,
    int32_t dtype,
    const void* x,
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

} // namespace mx::kernels
