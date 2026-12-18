/*
 * Kernel: ACE-Music-V1-Flash DiT / audio VAE auxiliary ops
 * Refs: docs/model-spec/ace-music.md §5 (DiT prepare/forward), §7 (audio VAE decoder), ADR-0005
 *
 * Ops:
 *   1) concat_cols_bf16_kernel:   column-wise concat of up to 4 BF16 [rows, cols_k] matrices
 *   2) seq_flip_bf16_kernel:      reverse rows of a BF16 [seq_len, width] matrix
 *   3) folded_snake_f32_kernel:   y = sin(x * alpha)^2 * inv_beta + x (channelwise or last-dim)
 *   4) conv_transpose2d_f32_kernel: PyTorch ConvTranspose2d (F32, groups=1, gather form)
 *   5) upsample_nearest_f32_kernel: nearest-neighbor upsample with independent (sh, sw)
 *
 * DType policy: BF16 for DiT glue, FP32 for VAE. Deterministic (no atomics).
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

#include <cmath>
#include <cstdint>

namespace mx::kernels {

namespace {

__global__ __launch_bounds__(256) void concat_cols_bf16_kernel(
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    int c0, int c1, int c2, int c3,
    int num_src,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int total_cols) {
    const size_t total = static_cast<size_t>(rows) * total_cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(total_cols));
    const int c = static_cast<int>(idx % static_cast<size_t>(total_cols));
    const __nv_bfloat16* srcs[4] = {s0, s1, s2, s3};
    const int cols[4] = {c0, c1, c2, c3};
    int off = 0;
    for (int k = 0; k < num_src; ++k) {
        if (c < off + cols[k]) {
            out[idx] = srcs[k][static_cast<size_t>(r) * cols[k] + (c - off)];
            return;
        }
        off += cols[k];
    }
}

__global__ __launch_bounds__(256) void seq_flip_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int seq_len,
    int width) {
    const size_t total = static_cast<size_t>(seq_len) * width;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(width));
    const int c = static_cast<int>(idx % static_cast<size_t>(width));
    out[idx] = x[static_cast<size_t>(seq_len - 1 - r) * width + c];
}

// mode 0: channelwise (alpha[C], broadcast over H,W); mode 1: last-dim (alpha[W], broadcast over C,H)
__global__ __launch_bounds__(256) void folded_snake_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    const float* __restrict__ inverse_beta,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int mode) {
    const size_t hw = static_cast<size_t>(height) * width;
    const size_t total = static_cast<size_t>(channels) * hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / hw);
    const int w = static_cast<int>(idx % hw) % width;
    const int p = (mode == 0) ? c : w;
    const float xv = x[idx];
    const float s = sinf(xv * alpha[p]);
    out[idx] = s * s * inverse_beta[p] + xv;
}

// PyTorch ConvTranspose2d (groups=1): weight [c_in, c_out, k_h, k_w]
__global__ __launch_bounds__(256) void conv_transpose2d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int c_in,
    int c_out,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w) {
    const int h_out = h_in * stride_h;
    const int w_out = w_in * stride_w;
    const size_t hw_out = static_cast<size_t>(h_out) * w_out;
    const size_t total = static_cast<size_t>(c_out) * hw_out;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx / hw_out);
    const size_t rem = idx % hw_out;
    const int oh = static_cast<int>(rem / w_out);
    const int ow = static_cast<int>(rem % w_out);

    float acc = bias ? bias[oc] : 0.0f;
    const size_t in_hw = static_cast<size_t>(h_in) * w_in;
    for (int kh = 0; kh < k_h; ++kh) {
        const int t_h = oh + pad_h - kh;
        if (t_h < 0 || (t_h % stride_h) != 0) continue;
        const int ih = t_h / stride_h;
        if (ih >= h_in) continue;
        for (int kw = 0; kw < k_w; ++kw) {
            const int t_w = ow + pad_w - kw;
            if (t_w < 0 || (t_w % stride_w) != 0) continue;
            const int iw = t_w / stride_w;
            if (iw >= w_in) continue;
            const size_t x_off = static_cast<size_t>(ih) * w_in + iw;
            const size_t w_off = static_cast<size_t>(oc) * k_h * k_w + kh * k_w + kw;
            const size_t w_stride = static_cast<size_t>(c_out) * k_h * k_w;
            for (int ic = 0; ic < c_in; ++ic) {
                acc += x[static_cast<size_t>(ic) * in_hw + x_off] *
                       weight[static_cast<size_t>(ic) * w_stride + w_off];
            }
        }
    }
    out[idx] = acc;
}

__global__ __launch_bounds__(256) void upsample_nearest_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int channels,
    int h_in,
    int w_in,
    int scale_h,
    int scale_w) {
    const int h_out = h_in * scale_h;
    const int w_out = w_in * scale_w;
    const size_t hw_out = static_cast<size_t>(h_out) * w_out;
    const size_t total = static_cast<size_t>(channels) * hw_out;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / hw_out);
    const size_t rem = idx % hw_out;
    const int oh = static_cast<int>(rem / w_out);
    const int ow = static_cast<int>(rem % w_out);
    const int ih = oh / scale_h;
    const int iw = ow / scale_w;
    out[idx] = x[(static_cast<size_t>(c) * h_in + ih) * w_in + iw];
}

__global__ __launch_bounds__(256) void copy_submatrix_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols,
    int src_stride_cols,
    int src_row_offset,
    int src_col_offset) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(cols));
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));
    out[idx] = src[static_cast<size_t>(r + src_row_offset) * src_stride_cols + (c + src_col_offset)];
}

// [outer*inner, frames] -> [outer, frames, inner]: out[c, t, k] = x[(c*inner + k)*frames + t]
__global__ __launch_bounds__(256) void split_transpose_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int outer,
    int inner,
    int frames) {
    const size_t total = static_cast<size_t>(outer) * frames * inner;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t tf = static_cast<size_t>(frames) * inner;
    const int c = static_cast<int>(idx / tf);
    const size_t rem = idx % tf;
    const int t = static_cast<int>(rem / inner);
    const int k = static_cast<int>(rem % inner);
    out[idx] = x[(static_cast<size_t>(c) * inner + k) * frames + t];
}

// Phase scatter for ConvTranspose2d: src [c_out, h_in, w_in] -> out [c_out, h_in*sh, w_in*sw]
__global__ __launch_bounds__(256) void phase_scatter_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ out,
    int c_out,
    int h_in,
    int w_in,
    int stride_h,
    int stride_w,
    int phase_h,
    int phase_w) {
    const size_t in_hw = static_cast<size_t>(h_in) * w_in;
    const size_t total = static_cast<size_t>(c_out) * in_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx / in_hw);
    const size_t rem = idx % in_hw;
    const int qh = static_cast<int>(rem / w_in);
    const int qw = static_cast<int>(rem % w_in);
    const int h_out = h_in * stride_h;
    const int w_out = w_in * stride_w;
    const int oh = qh * stride_h + phase_h;
    const int ow = qw * stride_w + phase_w;
    out[(static_cast<size_t>(oc) * h_out + oh) * w_out + ow] = src[idx];
}

} // namespace

mx_status launch_copy_submatrix_bf16(
    cudaStream_t stream,
    const void* src,
    void* out,
    int32_t rows,
    int32_t cols,
    int32_t src_stride_cols,
    int32_t src_row_offset,
    int32_t src_col_offset) noexcept {
    if (rows <= 0 || cols <= 0 || src_stride_cols < cols || src_row_offset < 0 || src_col_offset < 0 || !src || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.copy_submatrix_bf16");
    const size_t total = static_cast<size_t>(rows) * cols;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    copy_submatrix_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(out),
        rows, cols, src_stride_cols, src_row_offset, src_col_offset);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "copy_submatrix_bf16_kernel");
}

mx_status launch_split_transpose_f32(
    cudaStream_t stream,
    const float* x,
    float* out,
    int32_t outer,
    int32_t inner,
    int32_t frames) noexcept {
    if (outer <= 0 || inner <= 0 || frames <= 0 || !x || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.split_transpose_f32");
    const size_t total = static_cast<size_t>(outer) * inner * frames;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    split_transpose_f32_kernel<<<grid, 256, 0, stream>>>(x, out, outer, inner, frames);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "split_transpose_f32_kernel");
}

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
    int32_t phase_w) noexcept {
    if (c_out <= 0 || h_in <= 0 || w_in <= 0 || stride_h <= 0 || stride_w <= 0 ||
        phase_h < 0 || phase_h >= stride_h || phase_w < 0 || phase_w >= stride_w || !src || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.phase_scatter_f32");
    const size_t total = static_cast<size_t>(c_out) * h_in * w_in;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    phase_scatter_f32_kernel<<<grid, 256, 0, stream>>>(
        src, out, c_out, h_in, w_in, stride_h, stride_w, phase_h, phase_w);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "phase_scatter_f32_kernel");
}

mx_status launch_concat_cols_bf16(
    cudaStream_t stream,
    const void* const* srcs,
    const int32_t* src_cols,
    int32_t num_src,
    void* out,
    int32_t rows,
    int32_t total_cols) noexcept {
    if (rows <= 0 || total_cols <= 0 || num_src <= 0 || num_src > 4 || !srcs || !src_cols || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    int sum = 0;
    for (int i = 0; i < num_src; ++i) {
        if (!srcs[i] || src_cols[i] <= 0) return MX_ERR_INVALID_ARGUMENT;
        sum += src_cols[i];
    }
    if (sum != total_cols) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.concat_cols_bf16");
    const size_t total = static_cast<size_t>(rows) * total_cols;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    const int c0 = src_cols[0];
    const int c1 = num_src > 1 ? src_cols[1] : 0;
    const int c2 = num_src > 2 ? src_cols[2] : 0;
    const int c3 = num_src > 3 ? src_cols[3] : 0;
    concat_cols_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(srcs[0]),
        num_src > 1 ? static_cast<const __nv_bfloat16*>(srcs[1]) : nullptr,
        num_src > 2 ? static_cast<const __nv_bfloat16*>(srcs[2]) : nullptr,
        num_src > 3 ? static_cast<const __nv_bfloat16*>(srcs[3]) : nullptr,
        c0, c1, c2, c3, num_src, static_cast<__nv_bfloat16*>(out), rows, total_cols);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "concat_cols_bf16_kernel");
}

mx_status launch_seq_flip_bf16(
    cudaStream_t stream,
    const void* x,
    void* out,
    int32_t seq_len,
    int32_t width) noexcept {
    if (seq_len <= 0 || width <= 0 || !x || !out) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("ace.seq_flip_bf16");
    const size_t total = static_cast<size_t>(seq_len) * width;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    seq_flip_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), seq_len, width);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "seq_flip_bf16_kernel");
}

mx_status launch_folded_snake_f32(
    cudaStream_t stream,
    const float* x,
    const float* alpha,
    const float* inverse_beta,
    float* out,
    int32_t channels,
    int32_t height,
    int32_t width,
    int32_t mode) noexcept {
    if (channels <= 0 || height <= 0 || width <= 0 || (mode != 0 && mode != 1) || !x || !alpha || !inverse_beta || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.folded_snake_f32");
    const size_t total = static_cast<size_t>(channels) * height * width;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    folded_snake_f32_kernel<<<grid, 256, 0, stream>>>(x, alpha, inverse_beta, out, channels, height, width, mode);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "folded_snake_f32_kernel");
}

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
    int32_t pad_w) noexcept {
    if (c_in <= 0 || c_out <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0 ||
        stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || !x || !weight || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.conv_transpose2d_f32");
    const int h_out = h_in * stride_h;
    const int w_out = w_in * stride_w;
    const size_t total = static_cast<size_t>(c_out) * h_out * w_out;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    conv_transpose2d_f32_kernel<<<grid, 256, 0, stream>>>(
        x, weight, bias, out, c_in, c_out, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h, pad_w);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "conv_transpose2d_f32_kernel");
}

mx_status launch_upsample_nearest_f32(
    cudaStream_t stream,
    const float* x,
    float* out,
    int32_t channels,
    int32_t h_in,
    int32_t w_in,
    int32_t scale_h,
    int32_t scale_w) noexcept {
    if (channels <= 0 || h_in <= 0 || w_in <= 0 || scale_h <= 0 || scale_w <= 0 || !x || !out) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    nvtxRangePushA("ace.upsample_nearest_f32");
    const size_t total = static_cast<size_t>(channels) * h_in * scale_h * w_in * scale_w;
    const dim3 grid(static_cast<unsigned int>((total + 255) / 256));
    upsample_nearest_f32_kernel<<<grid, 256, 0, stream>>>(x, out, channels, h_in, w_in, scale_h, scale_w);
    const cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "upsample_nearest_f32_kernel");
}

} // namespace mx::kernels
