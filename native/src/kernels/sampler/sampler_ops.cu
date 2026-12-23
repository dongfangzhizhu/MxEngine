/*
 * Kernel: GPU Sampler Hot-Path Ops (FP32 <-> BF16 cast + Fused CFG + Euler Step)
 * Refs: AGENTS.md C-09, N-01, N-03, A-31, V-07, V-09
 *
 * Eliminates all per-step D2H/H2D latent copies and CPU loops during diffusion sampling.
 * Determinism (N-03): 100% elementwise deterministic (zero atomicAdd).
 */

#include "kernels/mx_kernels.hpp"

#include <cuda_bf16.h>
#include <nvtx3/nvToolsExt.h>

namespace mx::kernels {

namespace {

__global__ __launch_bounds__(256) void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ __launch_bounds__(256) void euler_step_bf16_kernel(
    float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ v_cond,
    const __nv_bfloat16* __restrict__ v_uncond, // nullable when cfg == 1.0
    float cfg_scale,
    float dt,
    size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float vc = __bfloat162float(v_cond[idx]);
    float v = vc;
    if (v_uncond != nullptr) {
        const float vu = __bfloat162float(v_uncond[idx]);
        v = vu + cfg_scale * (vc - vu);
    }
    x_f32[idx] += v * dt;
}

} // namespace

mx_status launch_f32_to_bf16(
    cudaStream_t stream,
    const float* src_f32,
    void* dst_bf16,
    int64_t count) noexcept {
    if (count <= 0 || !src_f32 || !dst_bf16) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("sampler.f32_to_bf16");
    const size_t n = static_cast<size_t>(count);
    const dim3 grid(static_cast<unsigned int>((n + 255) / 256));
    f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(src_f32, static_cast<__nv_bfloat16*>(dst_bf16), n);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "f32_to_bf16_kernel");
}

mx_status launch_euler_step_bf16(
    cudaStream_t stream,
    float* x_f32,
    const void* v_cond_bf16,
    const void* v_uncond_bf16,
    float cfg_scale,
    float dt,
    int64_t count) noexcept {
    if (count <= 0 || !x_f32 || !v_cond_bf16) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("sampler.euler_step_bf16");
    const size_t n = static_cast<size_t>(count);
    const dim3 grid(static_cast<unsigned int>((n + 255) / 256));
    euler_step_bf16_kernel<<<grid, 256, 0, stream>>>(
        x_f32,
        static_cast<const __nv_bfloat16*>(v_cond_bf16),
        static_cast<const __nv_bfloat16*>(v_uncond_bf16),
        cfg_scale,
        dt,
        n);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "euler_step_bf16_kernel");
}

namespace {

__global__ __launch_bounds__(256) void linear_combine_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ a,
    float wa,
    const float* __restrict__ b,
    float wb,
    const float* __restrict__ c,
    float wc,
    size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float acc = wa * a[idx];
    if (b != nullptr) acc += wb * b[idx];
    if (c != nullptr) acc += wc * c[idx];
    dst[idx] = acc;
}

} // namespace

mx_status launch_sampler_linear_combine_f32(
    cudaStream_t stream,
    float* dst_f32,
    const float* a_f32,
    float wa,
    const float* b_f32,
    float wb,
    const float* c_f32,
    float wc,
    int64_t count) noexcept {
    if (count <= 0 || !dst_f32 || !a_f32) return MX_ERR_INVALID_ARGUMENT;
    nvtxRangePushA("sampler.linear_combine_f32");
    const size_t n = static_cast<size_t>(count);
    const dim3 grid(static_cast<unsigned int>((n + 255) / 256));
    linear_combine_f32_kernel<<<grid, 256, 0, stream>>>(dst_f32, a_f32, wa, b_f32, wb, c_f32, wc, n);
    cudaError_t err = cudaGetLastError();
    nvtxRangePop();
    return mx::detail::map_cuda_error(err, "linear_combine_f32_kernel");
}

} // namespace mx::kernels
