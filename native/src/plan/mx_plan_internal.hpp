#pragma once

#include "core/mx_internal.hpp"
#include "kernels/mx_kernels.hpp"
#include "plan/mx_op_registry.hpp"

#include <nvtx3/nvToolsExt.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <set>
#include <string>
#include <vector>

namespace mx::plan {

inline bool map_cuda_dtype(int32_t dt, cudaDataType_t* out_dt) noexcept {
    switch (dt) {
        case MX_DTYPE_F32:      *out_dt = CUDA_R_32F;     return true;
        case MX_DTYPE_F16:      *out_dt = CUDA_R_16F;     return true;
        case MX_DTYPE_BF16:     *out_dt = CUDA_R_16BF;    return true;
        case MX_DTYPE_I8:       *out_dt = CUDA_R_8I;      return true;
        case MX_DTYPE_I32:      *out_dt = CUDA_R_32I;     return true;
        case MX_DTYPE_FP8_E4M3: *out_dt = CUDA_R_8F_E4M3; return true;
        case MX_DTYPE_FP8_E5M2: *out_dt = CUDA_R_8F_E5M2; return true;
        default:                return false;
    }
}

enum class PlanOpKind : int32_t {
    Gemm = 0,
    RmsNorm = 1,
    ResidualGate = 2,
    Situ = 3,
    SplitQkv = 4,
    Rope = 5,
    Sdpa = 6,
    Fwht256 = 7,
    DequantI8 = 8,
    Silu = 9,
    AddBias = 10,
    AddResidual = 11,
    SituPair = 12,
    ConcatSeq = 13,
    VaeUnpatch = 14,
    GroupNorm = 15,
    Conv2d = 16,
    Upsample2x = 17,
    VaeAttn = 18,
    NchwToNhwc = 19,
    Fwht256QuantI8 = 20,
    DequantI32 = 21,
    DequantW4A8 = 22,
    SwigluPair = 23,
    Conv1dK4 = 24,
    RmsNormUnitOffset = 25,
    EmbedI8 = 26,
    DeltaNet = 27,
    Qwen35Gqa = 28,
    NhwcToNchw = 29,
    Conv2dS2 = 30,
    VaePatchify = 31,
    LayerNorm = 32,
    Gelu = 33,
    GegluPair = 34,
    Conv1d = 35,
    CrossAttn = 36,
    Snake = 37,
    DequantQ4KM = 38,
    Conv3dCausal = 39,
    EmbedBf16 = 40,
    StateInject = 41,
    Conv1dK4State = 42,
    DeltaNetState = 43,
    GqaAttnCache = 44,
    LogitsGemvBf16 = 45,
    Fwht256QuantI8RmsNorm = 46,
    Fwht256QuantI8Swiglu = 47,
    ConcatCols = 48,
    SeqFlip = 49,
    FoldedSnake = 50,
    ConvTranspose2d = 51,
    UpsampleNearest = 52,
    CopySubmatrix = 53,
    SplitTranspose = 54,
    PhaseScatter = 55,
    Tanh = 56,
    RopeInterleaved = 57,
    GqaSdpa = 58,
    SvdqInt4DequantBf16 = 59,
    CustomOp = 60,
    PtxKernel = 61,
    SdpaMasked = 62,
    DequantFp8 = 63,
    DequantGguf = 64,
    TimeUnshuffle2x = 65,
    Fp8Gemm = 66,
    QuantFp8 = 67,
    VaeResShortcut = 68,
    FusedW8A16Fp8Gemm = 69,
    W4A16Gemm = 70,
};

struct CompiledPlanOp {
    PlanOpKind kind = PlanOpKind::Gemm;
    int32_t segment_id = 0;

    mx_gemm_desc gemm{};
    mx_rmsnorm_desc rmsnorm{};
    mx_residual_gate_desc res_gate{};
    mx_situ_desc situ{};
    mx_split_qkv_desc split_qkv{};
    mx_rope_desc rope{};
    mx_sdpa_desc sdpa{};
    mx_fwht256_desc fwht256{};
    mx_dequant_i8_desc dequant_i8{};
    mx_elem_unary_desc unary{};
    mx_add_bias_desc add_bias{};
    mx_elem_binary_desc binary{};
    mx_concat_seq_desc concat_seq{};
    mx_vae_unpatch_desc vae_unpatch{};
    mx_groupnorm_desc groupnorm{};
    mx_conv2d_desc conv2d{};
    mx_upsample2x_desc upsample2x{};
    mx_vae_attn_desc vae_attn{};
    mx_vae_res_shortcut_desc vae_res_shortcut{};
    mx_nchw_to_nhwc_desc nchw_to_nhwc{};
    mx_fwht256_quant_i8_desc fwht_qi8{};
    mx_fwht256_quant_i8_rmsnorm_desc fwht_qi8_rmsnorm{};
    mx_fwht256_quant_i8_swiglu_desc fwht_qi8_swiglu{};
    mx_dequant_i32_desc dequant_i32{};
    mx_dequant_w4a8_desc dequant_w4a8{};
    mx_conv1d_k4_desc conv1d_k4{};
    mx_embed_i8_desc embed_i8{};
    mx_deltanet_desc deltanet{};
    mx_qwen35_gqa_desc qwen35_gqa{};
    mx_layernorm_desc layernorm{};
    mx_conv1d_desc conv1d{};
    mx_cross_attn_desc cross_attn{};
    mx_snake_desc snake{};
    mx_dequant_q4_k_m_desc dequant_q4km{};
    mx_gqa_sdpa_desc gqa_sdpa{};
    mx_svdq_int4_dequant_desc svdq_int4{};
    mx_conv3d_causal_desc conv3d_causal{};
    mx_embed_bf16_desc embed_bf16{};
    mx_state_inject_desc state_inject{};
    mx_conv1d_k4_state_desc conv1d_k4_state{};
    mx_deltanet_state_desc deltanet_state{};
    mx_gqa_attn_cache_desc gqa_attn_cache{};
    mx_logits_gemv_bf16_desc logits_gemv{};
    mx_concat_cols_desc concat_cols{};
    mx_seq_flip_desc seq_flip{};
    mx_folded_snake_desc folded_snake{};
    mx_conv_transpose2d_desc conv_transpose2d{};
    mx_upsample_nearest_desc upsample_nearest{};
    mx_copy_submatrix_desc copy_submatrix{};
    mx_split_transpose_desc split_transpose{};
    mx_phase_scatter_desc phase_scatter{};

    // Audit P2-02: extensible custom op payload bound at plan-build time
    std::string custom_op_name;
    mx_custom_op_fn custom_op_fn = nullptr;
    uint32_t custom_num_buffers = 0;
    std::array<void*, 16> custom_device_ptrs{};
    std::vector<uint8_t> custom_user_data;

    // Audit D04: PTX kernel launch payload bound at plan-build time
    void* ptx_function = nullptr;
    uint32_t ptx_grid[3] = { 1, 1, 1 };
    uint32_t ptx_block[3] = { 1, 1, 1 };
    uint32_t ptx_shared_mem = 0;
    uint32_t ptx_num_buffers = 0;
    std::array<void*, 16> ptx_device_ptrs{};
    uint32_t ptx_scalar_count = 0;
    std::array<uint32_t, 8> ptx_scalar_offsets{};
    std::vector<uint8_t> ptx_scalar_bytes;

    // Audit D13: dynamic key-padding-masked SDPA
    mx_sdpa_masked_desc sdpa_masked{};

    // Audit F02, F05, F06, G02: native Ada/Hopper FP8 Tensor Core GEMM, blockwise FP8, community GGUF/NF4, and Wan 2.1 temporal unshuffle
    mx_dequant_fp8_desc dequant_fp8{};
    mx_dequant_gguf_desc dequant_gguf{};
    mx_time_unshuffle_2x_desc time_unshuffle_2x{};
    mx_fp8_gemm_desc fp8_gemm{};
    mx_quant_fp8_desc quant_fp8{};
    mx_fused_w8a16_fp8_gemm_desc fused_w8a16_fp8{};
    mx_w4a16_gemm_desc w4a16_gemm{};
    bool gemm_fused_fp8_fallback = false;
    bool gemm_b_fp8_dequant = false;
    bool gemm_native_fp8_tc = false;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    int32_t conv_strip_h = 0;
    bool conv_use_gemm = false;

    // Second GEMM descriptor set for chunked TF32 VAE spatial attention (P @ V)
    cublasLtMatmulDesc_t op_desc2 = nullptr;
    cublasLtMatrixLayout_t layout_a2 = nullptr;
    cublasLtMatrixLayout_t layout_b2 = nullptr;
    cublasLtMatrixLayout_t layout_c2 = nullptr;
    cublasLtMatmulAlgo_t algo2{};
    int32_t attn_chunk_q = 0;
    bool attn_use_gemm = false;

    void destroy() noexcept {
        if (layout_c2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_c2); layout_c2 = nullptr; }
        if (layout_b2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_b2); layout_b2 = nullptr; }
        if (layout_a2 != nullptr) { cublasLtMatrixLayoutDestroy(layout_a2); layout_a2 = nullptr; }
        if (op_desc2 != nullptr)  { cublasLtMatmulDescDestroy(op_desc2);   op_desc2 = nullptr; }
        if (layout_c != nullptr)  { cublasLtMatrixLayoutDestroy(layout_c);  layout_c = nullptr; }
        if (layout_b != nullptr)  { cublasLtMatrixLayoutDestroy(layout_b);  layout_b = nullptr; }
        if (layout_a != nullptr)  { cublasLtMatrixLayoutDestroy(layout_a);  layout_a = nullptr; }
        if (op_desc != nullptr)   { cublasLtMatmulDescDestroy(op_desc);    op_desc = nullptr; }
    }
};

// AGENTS.md A-27: Contiguous execution segment supporting per-segment CUDA Graph capture & eager fallback
struct PlanSegment {
    int32_t segment_id = 0;
    size_t op_begin = 0;
    size_t op_end = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool using_cuda_graph = false;
};

} // namespace mx::plan

struct mx_plan_t {
    mx_ctx_t* ctx = nullptr;
    std::vector<mx::plan::CompiledPlanOp> ops;
    std::vector<mx::plan::PlanSegment> segments;
    bool compiled = false;
    bool using_cuda_graph = false;
    uint32_t segment_count = 0;

    mx_buf_t* workspace_buf = nullptr;
    uint64_t workspace_bytes = 0;
    mx_buf_t* conv_im2col_buf = nullptr;
    uint64_t conv_im2col_bytes = 0;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    ~mx_plan_t() {
        for (auto& seg : segments) {
            if (seg.graph_exec != nullptr) {
                cudaGraphExecDestroy(seg.graph_exec);
                seg.graph_exec = nullptr;
            }
            if (seg.graph != nullptr) {
                cudaGraphDestroy(seg.graph);
                seg.graph = nullptr;
            }
        }
        segments.clear();
        if (graph_exec != nullptr) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        if (conv_im2col_buf != nullptr && ctx != nullptr) {
            mx_buf_free(ctx, conv_im2col_buf);
            conv_im2col_buf = nullptr;
        }
        if (workspace_buf != nullptr && ctx != nullptr) {
            mx_buf_free(ctx, workspace_buf);
            workspace_buf = nullptr;
        }
        for (auto& op : ops) {
            op.destroy();
        }
    }
};

namespace mx::plan {

inline size_t dtype_elem_size(int32_t dt) noexcept {
    switch (dt) {
        case MX_DTYPE_I8:
        case MX_DTYPE_U8:
        case MX_DTYPE_FP8_E4M3:
        case MX_DTYPE_FP8_E5M2: return 1;
        case MX_DTYPE_F16:
        case MX_DTYPE_BF16:     return 2;
        case MX_DTYPE_F32:
        case MX_DTYPE_I32:      return 4;
        case MX_DTYPE_I64:      return 8;
        default:                return 0;
    }
}

inline bool mul_i64_safe(int64_t a, int64_t b, int64_t* out) noexcept {
    if (a <= 0 || b <= 0) return false;
    if (static_cast<uint64_t>(a) > static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(b)) return false;
    *out = a * b;
    return true;
}

inline bool mul3_i64_safe(int64_t a, int64_t b, int64_t c, int64_t* out) noexcept {
    int64_t ab = 0;
    return mul_i64_safe(a, b, &ab) && mul_i64_safe(ab, c, out);
}

inline bool mul4_i64_safe(int64_t a, int64_t b, int64_t c, int64_t d, int64_t* out) noexcept {
    int64_t abc = 0;
    return mul3_i64_safe(a, b, c, &abc) && mul_i64_safe(abc, d, out);
}

/// P0-2: Overflow-safe device buffer bounds check using division against exact requested_bytes (never 256B padded tail).
inline bool buf_fits(mx_ctx ctx, mx_buf b, int64_t elems, size_t elem_size) noexcept {
    if (!b || !b->ptr || elems <= 0 || elem_size == 0) return false;
    if (ctx != nullptr && b->owner != ctx) return false;
    if (b->pool == MX_POOL_PINNED_STAGING) return false;
    const uint64_t logical_bytes = b->requested_bytes > 0 ? b->requested_bytes : b->size_bytes;
    return static_cast<uint64_t>(elems) <= logical_bytes / elem_size;
}

inline bool buf_fits_bytes(mx_ctx ctx, mx_buf b, uint64_t bytes) noexcept {
    if (!b || !b->ptr || bytes == 0) return false;
    if (ctx != nullptr && b->owner != ctx) return false;
    if (b->pool == MX_POOL_PINNED_STAGING) return false;
    const uint64_t logical_bytes = b->requested_bytes > 0 ? b->requested_bytes : b->size_bytes;
    return bytes <= logical_bytes;
}

template <typename TDesc>
mx_status validate_plan_add(mx_plan plan, const TDesc* desc, const char* name) noexcept {
    mx::detail::set_last_error("");
    if (plan == nullptr || desc == nullptr) {
        mx::detail::set_last_error("plan or desc is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (plan->compiled) {
        mx::detail::set_last_error("cannot add ops to an already compiled plan");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (desc->struct_size < sizeof(TDesc) || desc->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error(name);
        return MX_ERR_ABI_MISMATCH;
    }
    return MX_STATUS_OK;
}


mx_status execute_ops_range(mx_plan_t* plan, size_t op_begin, size_t op_end) noexcept;
mx_status execute_ops_eager(mx_plan_t* plan) noexcept;

} // namespace mx::plan
