#ifndef MXENGINE_MX_ABI_H
#define MXENGINE_MX_ABI_H

/*
 * MxEngine L0 Public C ABI (v0.2 - pre-F-ABI-1 freeze)
 * Protected header (AGENTS.md §15.2, C-07, C-12, A-06..A-13).
 *
 * Rules:
 *  - Pure C ABI (extern "C"), no C++ types or exceptions across boundary.
 *  - All structs are fixed-layout, blittable, starting with struct_size + abi_version.
 *  - Enum values are never reordered or reused; only appended.
 */

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #if defined(MX_NATIVE_EXPORTS)
    #define MX_API __declspec(dllexport)
  #else
    #define MX_API __declspec(dllimport)
  #endif
#else
  #define MX_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MX_ABI_VERSION_MAJOR 0u
#define MX_ABI_VERSION_MINOR 9u
#define MX_ABI_VERSION ((MX_ABI_VERSION_MAJOR << 16u) | MX_ABI_VERSION_MINOR)

#define MX_MAX_RANK 8

/* Error codes (AGENTS.md A-07, A-09, §10.1) */
typedef enum mx_status {
    MX_STATUS_OK                 = 0,
    MX_ERR_INVALID_ARGUMENT      = 1,
    MX_ERR_UNSUPPORTED           = 2,
    MX_ERR_RESOURCE_EXHAUSTED    = 3,
    MX_ERR_DATA_CORRUPT          = 4,
    MX_ERR_CUDA_RECOVERABLE      = 5,
    MX_ERR_CUDA_STICKY           = 6,
    MX_ERR_INTERNAL_BUG          = 7,
    MX_ERR_ABI_MISMATCH          = 8,
    MX_STATUS_MAX                = 0x7FFFFFFF
} mx_status;

/* DType enum (AGENTS.md A-13) */
typedef enum mx_dtype {
    MX_DTYPE_UNKNOWN             = 0,
    MX_DTYPE_F32                 = 1,
    MX_DTYPE_F16                 = 2,
    MX_DTYPE_BF16                = 3,
    MX_DTYPE_I8                  = 4,
    MX_DTYPE_U8                  = 5,
    MX_DTYPE_I32                 = 6,
    MX_DTYPE_I64                 = 7,
    MX_DTYPE_FP8_E4M3            = 8,
    MX_DTYPE_FP8_E5M2            = 9,
    MX_DTYPE_FP4_E2M1            = 10,
    MX_DTYPE_BLOCK_QUANT         = 11,
    MX_DTYPE_MAX                 = 0x7FFFFFFF
} mx_dtype;

/* Memory layout enum (AGENTS.md A-09, A-15) */
typedef enum mx_layout {
    MX_LAYOUT_CONTIGUOUS         = 0,
    MX_LAYOUT_STRIDED            = 1,
    MX_LAYOUT_NHWC               = 2,
    MX_LAYOUT_NCHW               = 3,
    MX_LAYOUT_MAX                = 0x7FFFFFFF
} mx_layout;

/* Quantization scheme enum (AGENTS.md A-34, ADR-0001) */
typedef enum mx_quant_scheme {
    MX_QUANT_NONE                = 0,
    MX_QUANT_INT8_CONVROT        = 1,
    MX_QUANT_ASYM_W4A8_INT8      = 2,
    MX_QUANT_MAX                 = 0x7FFFFFFF
} mx_quant_scheme;

/* Three-pool memory allocator categories (AGENTS.md A-18) */
typedef enum mx_mem_pool {
    MX_POOL_WEIGHT               = 0,
    MX_POOL_ACTIVATION           = 1,
    MX_POOL_PINNED_STAGING       = 2,
    MX_POOL_MAX                  = 0x7FFFFFFF
} mx_mem_pool;

/* Opaque handles (AGENTS.md A-06, A-10) */
typedef struct mx_ctx_t* mx_ctx;
typedef struct mx_buf_t* mx_buf;
typedef struct mx_plan_t* mx_plan;

/* Context creation options (C-12) */
typedef struct mx_ctx_options {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  device_index;
    uint32_t flags;
    uint64_t vram_budget_bytes;   /* 0 = query device total minus safety margin */
    uint64_t reserved[4];
} mx_ctx_options;

/* Device & runtime info for startup self-check (AGENTS.md §10.3, C-12) */
typedef struct mx_device_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  device_index;
    int32_t  compute_major;
    int32_t  compute_minor;
    int32_t  cuda_driver_version;
    int32_t  cuda_runtime_version;
    int32_t  cublas_version;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    char     device_name[128];
    uint64_t reserved[4];
} mx_device_info;

/* Memory allocator observability snapshot (AGENTS.md A-22, A-23, C-12) */
typedef struct mx_mem_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vram_budget_bytes;
    uint64_t weight_current_bytes;
    uint64_t weight_peak_bytes;
    uint64_t activation_current_bytes;
    uint64_t activation_peak_bytes;
    uint64_t pinned_current_bytes;
    uint64_t pinned_peak_bytes;
    uint64_t total_alloc_calls;
    uint64_t total_free_calls;
    uint64_t reserved[4];
} mx_mem_stats;

/* Arbitrary-rank tensor descriptor (AGENTS.md A-12, C-12) */
typedef struct mx_tensor_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;               /* mx_dtype */
    int32_t  layout;              /* mx_layout */
    int32_t  rank;                /* 0..MX_MAX_RANK */
    int32_t  quant_scheme;        /* mx_quant_scheme */
    int64_t  dims[MX_MAX_RANK];
    int64_t  strides[MX_MAX_RANK];
    uint64_t reserved[4];
} mx_tensor_desc;

/* Row-major GEMM op descriptor: C[M, N] = alpha * op(A) @ op(B) + beta * C (C-12, N-01) */
typedef struct mx_gemm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  m;
    int32_t  n;
    int32_t  k;
    int32_t  dtype_a;             /* mx_dtype */
    int32_t  dtype_b;             /* mx_dtype */
    int32_t  dtype_c;             /* mx_dtype */
    int32_t  trans_a;             /* 0 = N, 1 = T */
    int32_t  trans_b;             /* 0 = N, 1 = T */
    int32_t  quant_scheme;        /* mx_quant_scheme */
    int32_t  segment_id;          /* Plan segment index (A-27) */
    float    alpha;
    float    beta;
    mx_buf   a;
    mx_buf   b;
    mx_buf   c;
    uint64_t reserved[4];
} mx_gemm_desc;

/* Compiled Plan metadata (AGENTS.md A-29, C-12, C-18) */
typedef struct mx_plan_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t op_count;
    uint32_t segment_count;
    uint32_t using_cuda_graph;    /* 1 if CUDA Graph captured, 0 if fallback */
    uint32_t reserved_u32;
    uint64_t workspace_bytes;
    uint64_t reserved[4];
} mx_plan_info;

/* ABI version query (AGENTS.md A-08) */
MX_API uint32_t mx_abi_version(void);

/* Thread-local last error string (AGENTS.md A-07). Never returns NULL. */
MX_API const char* mx_last_error(void);

/* Device query without creating a full context (AGENTS.md §10.3) */
MX_API mx_status mx_device_query(int32_t device_index, mx_device_info* out_info);

/* Context lifecycle (AGENTS.md A-06, A-10) */
MX_API mx_status mx_ctx_create(const mx_ctx_options* options, mx_ctx* out_ctx);
MX_API mx_status mx_ctx_destroy(mx_ctx ctx);
MX_API mx_status mx_ctx_sync(mx_ctx ctx);
MX_API mx_status mx_ctx_mem_stats(mx_ctx ctx, mx_mem_stats* out_stats);

/* Three-pool buffer management (AGENTS.md A-18, A-22, A-23) */
MX_API mx_status mx_buf_alloc(mx_ctx ctx, int32_t pool, uint64_t bytes, mx_buf* out_buf);
MX_API mx_status mx_buf_free(mx_ctx ctx, mx_buf buf);
MX_API mx_status mx_buf_slice(mx_ctx ctx, mx_buf parent, uint64_t offset_bytes, uint64_t size_bytes, mx_buf* out_view);
MX_API mx_status mx_buf_host_ptr(mx_buf buf, void** out_ptr);
MX_API mx_status mx_buf_copy_h2d_async(mx_ctx ctx, mx_buf dst_device, const void* src_host, uint64_t bytes, uint64_t dst_offset);
MX_API mx_status mx_buf_copy_d2h_async(mx_ctx ctx, void* dst_host, mx_buf src_device, uint64_t bytes, uint64_t src_offset);

/* Plan op descriptors for M0 Spike 2 & M1 DiT Block (C-12) */
typedef struct mx_rmsnorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  hidden_dim;
    int32_t  segment_id;
    float    eps;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   shift;               /* nullable */
    mx_buf   scale;               /* nullable */
    mx_buf   y;
    uint64_t reserved[4];
} mx_rmsnorm_desc;

typedef struct mx_residual_gate_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  hidden_dim;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   residual;
    mx_buf   gate;
    mx_buf   out;
    uint64_t reserved[4];
} mx_residual_gate_desc;

typedef struct mx_situ_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  ffn_dim;
    int32_t  segment_id;
    mx_buf   up_gate;
    mx_buf   out;
    uint64_t reserved[4];
} mx_situ_desc;

typedef struct mx_split_qkv_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  dim;
    int32_t  segment_id;
    mx_buf   qkv;
    mx_buf   q;
    mx_buf   k;
    mx_buf   v;
    uint64_t reserved[4];
} mx_split_qkv_desc;

typedef struct mx_rope_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_len;
    int32_t  num_heads;
    int32_t  head_dim;
    int32_t  segment_id;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   rope_sin_cos;        /* F32 [seq_len, head_dim] */
    mx_buf   out;
    uint64_t reserved[4];
} mx_rope_desc;

typedef struct mx_sdpa_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_len;
    int32_t  num_heads;
    int32_t  head_dim;
    int32_t  segment_id;
    uint32_t reserved_u32;
    mx_buf   q;
    mx_buf   k;
    mx_buf   v;
    mx_buf   out;
    uint64_t reserved[4];
} mx_sdpa_desc;

typedef struct mx_fwht256_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_fwht256_desc;

typedef struct mx_dequant_i8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  out_dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   weight_i8;
    mx_buf   weight_scale;        /* F32 [rows] */
    mx_buf   out;
    uint64_t reserved[4];
} mx_dequant_i8_desc;

typedef struct mx_elem_unary_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  segment_id;
    int64_t  count;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_elem_unary_desc;

typedef struct mx_add_bias_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   bias;
    mx_buf   out;
    uint64_t reserved[4];
} mx_add_bias_desc;

typedef struct mx_elem_binary_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  segment_id;
    int64_t  count;
    mx_buf   a;
    mx_buf   b;
    mx_buf   out;
    uint64_t reserved[4];
} mx_elem_binary_desc;

typedef struct mx_concat_seq_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  segment_id;
    int64_t  count_a;
    int64_t  count_b;
    mx_buf   a;
    mx_buf   b;
    mx_buf   out;
    uint64_t reserved[4];
} mx_concat_seq_desc;

/* Plan lifecycle: build -> compile (with CUDA Graph capture) -> run (AGENTS.md A-24..A-31) */
MX_API mx_status mx_plan_create(mx_ctx ctx, mx_plan* out_plan);
MX_API mx_status mx_plan_add_gemm(mx_plan plan, const mx_gemm_desc* desc);
MX_API mx_status mx_plan_add_rmsnorm(mx_plan plan, const mx_rmsnorm_desc* desc);
MX_API mx_status mx_plan_add_residual_gate(mx_plan plan, const mx_residual_gate_desc* desc);
MX_API mx_status mx_plan_add_situ(mx_plan plan, const mx_situ_desc* desc);
MX_API mx_status mx_plan_add_split_qkv(mx_plan plan, const mx_split_qkv_desc* desc);
MX_API mx_status mx_plan_add_rope(mx_plan plan, const mx_rope_desc* desc);
MX_API mx_status mx_plan_add_sdpa(mx_plan plan, const mx_sdpa_desc* desc);
MX_API mx_status mx_plan_add_fwht256(mx_plan plan, const mx_fwht256_desc* desc);
MX_API mx_status mx_plan_add_dequant_i8(mx_plan plan, const mx_dequant_i8_desc* desc);
MX_API mx_status mx_plan_add_silu(mx_plan plan, const mx_elem_unary_desc* desc);
MX_API mx_status mx_plan_add_add_bias(mx_plan plan, const mx_add_bias_desc* desc);
MX_API mx_status mx_plan_add_add_residual(mx_plan plan, const mx_elem_binary_desc* desc);
MX_API mx_status mx_plan_add_situ_pair(mx_plan plan, const mx_elem_binary_desc* desc);
/* VAE decoder Plan op descriptors (FP32, AGENTS.md V-08, C-12) */
typedef struct mx_vae_unpatch_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  h;
    int32_t  w;
    int32_t  layout_tokens;       /* 1 if [H*W, 128], 0 if [128, H, W] */
    int32_t  segment_id;
    float    bn_eps;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   bn_mean;
    mx_buf   bn_var;
    mx_buf   out_nchw;
    uint64_t reserved[4];
} mx_vae_unpatch_desc;

typedef struct mx_groupnorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c;
    int32_t  h;
    int32_t  w;
    int32_t  num_groups;
    int32_t  apply_silu;
    int32_t  segment_id;
    float    eps;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   bias;
    mx_buf   y;
    uint64_t reserved[4];
} mx_groupnorm_desc;

typedef struct mx_conv2d_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c_in;
    int32_t  c_out;
    int32_t  h;
    int32_t  w;
    int32_t  ksize;               /* 1 or 3 */
    int32_t  pad;                 /* 0 or 1 */
    int32_t  segment_id;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   bias;                /* nullable */
    mx_buf   y;
    uint64_t reserved[4];
} mx_conv2d_desc;

typedef struct mx_upsample2x_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c;
    int32_t  h;
    int32_t  w;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   y;
    uint64_t reserved[4];
} mx_upsample2x_desc;

typedef struct mx_vae_attn_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c;
    int32_t  spatial_len;
    int32_t  segment_id;
    uint32_t reserved_u32;
    mx_buf   q;
    mx_buf   k;
    mx_buf   v;
    mx_buf   out;
    uint64_t reserved[4];
} mx_vae_attn_desc;

typedef struct mx_nchw_to_nhwc_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  h;
    int32_t  w;
    int32_t  segment_id;
    uint32_t reserved_u32;
    mx_buf   x_nchw;
    mx_buf   y_nhwc;
    uint64_t reserved[4];
} mx_nchw_to_nhwc_desc;

MX_API mx_status mx_plan_add_concat_seq(mx_plan plan, const mx_concat_seq_desc* desc);
MX_API mx_status mx_plan_add_vae_unpatchify(mx_plan plan, const mx_vae_unpatch_desc* desc);
MX_API mx_status mx_plan_add_groupnorm(mx_plan plan, const mx_groupnorm_desc* desc);
MX_API mx_status mx_plan_add_conv2d(mx_plan plan, const mx_conv2d_desc* desc);
MX_API mx_status mx_plan_add_upsample2x(mx_plan plan, const mx_upsample2x_desc* desc);
MX_API mx_status mx_plan_add_vae_attn(mx_plan plan, const mx_vae_attn_desc* desc);
/* W8A8 Int8-ConvRot fused rotation+quant and I32 dequant epilogue descriptors (P-08 #1, C-12) */
typedef struct mx_fwht256_quant_i8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  in_dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   out_i8;
    mx_buf   out_scale;           /* F32 [rows] */
    uint64_t reserved[4];
} mx_fwht256_quant_i8_desc;

typedef struct mx_fwht256_quant_i8_rmsnorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    float    eps;
    mx_buf   x;                   /* BF16 [rows, cols] */
    mx_buf   norm_weight;         /* BF16 [cols], raw zero-centered weight (1+weight) */
    mx_buf   out_i8;
    mx_buf   out_scale;           /* F32 [rows] */
    uint64_t reserved[4];
} mx_fwht256_quant_i8_rmsnorm_desc;

typedef struct mx_fwht256_quant_i8_swiglu_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   gate;                /* BF16 [rows, cols] */
    mx_buf   up;                  /* BF16 [rows, cols] */
    mx_buf   out_i8;
    mx_buf   out_scale;           /* F32 [rows] */
    uint64_t reserved[4];
} mx_fwht256_quant_i8_swiglu_desc;

typedef struct mx_dequant_i32_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  out_dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   c_i32;
    mx_buf   x_scale;             /* F32 [rows] */
    mx_buf   w_scale;             /* F32 [cols] */
    mx_buf   out;
    uint64_t reserved[4];
} mx_dequant_i32_desc;

MX_API mx_status mx_plan_add_nchw_to_nhwc(mx_plan plan, const mx_nchw_to_nhwc_desc* desc);
MX_API mx_status mx_plan_add_fwht256_quant_i8(mx_plan plan, const mx_fwht256_quant_i8_desc* desc);
MX_API mx_status mx_plan_add_fwht256_quant_i8_rmsnorm(mx_plan plan, const mx_fwht256_quant_i8_rmsnorm_desc* desc);
MX_API mx_status mx_plan_add_fwht256_quant_i8_swiglu(mx_plan plan, const mx_fwht256_quant_i8_swiglu_desc* desc);
/* Qwen3.5-9B Text Encoder Plan op descriptors (C-12, V-01, V-10) */
typedef struct mx_dequant_w4a8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  out_dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    mx_buf   weight_packed;       /* I8/U8 [rows, cols/2] */
    mx_buf   codebook;            /* F32 [16] */
    mx_buf   s_channel;           /* F32 [rows] */
    mx_buf   s_rel_fp8;           /* F8_E4M3 [rows, cols/16] */
    mx_buf   out;
    uint64_t reserved[4];
} mx_dequant_w4a8_desc;

typedef struct mx_conv1d_k4_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_len;
    int32_t  channels;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   out;
    uint64_t reserved[4];
} mx_conv1d_k4_desc;

typedef struct mx_embed_i8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  hidden_dim;
    int32_t  vocab_size;
    int32_t  segment_id;
    mx_buf   token_ids;           /* I32 [seq_len] */
    mx_buf   weight_i8;           /* I8 [vocab_size, hidden_dim] */
    mx_buf   weight_scale;        /* F32 [vocab_size] */
    mx_buf   out;                 /* BF16 [seq_len, hidden_dim] */
    uint64_t reserved[4];
} mx_embed_i8_desc;

typedef struct mx_deltanet_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  segment_id;
    mx_buf   qkv_conv;
    mx_buf   z_gate;
    mx_buf   a_in;
    mx_buf   b_in;
    mx_buf   a_log;
    mx_buf   dt_bias;
    mx_buf   norm_w;
    mx_buf   out;
    uint64_t reserved[4];
} mx_deltanet_desc;

typedef struct mx_qwen35_gqa_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  segment_id;
    mx_buf   q_and_gate;
    mx_buf   k_all;
    mx_buf   v_all;
    mx_buf   q_norm_w;
    mx_buf   k_norm_w;
    mx_buf   out;
    uint64_t reserved[4];
} mx_qwen35_gqa_desc;

/* ABI v0.10 ACE-Music language model op descriptors */
typedef struct mx_embed_bf16_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  dim;
    int32_t  vocab_size;
    int32_t  base;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   ids;                 /* nullable I32 [seq_len]; null -> base + s */
    mx_buf   table;               /* BF16 [vocab_size, dim] */
    mx_buf   out;                 /* BF16 [seq_len, dim] */
    uint64_t reserved[4];
} mx_embed_bf16_desc;

typedef struct mx_state_inject_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  hidden_dim;
    int32_t  first;
    int32_t  segment_id;
    float    eps;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   initial;             /* nullable when first == 0 */
    mx_buf   write_raw;
    mx_buf   scale;
    mx_buf   decay;
    mx_buf   out;
    uint64_t reserved[4];
} mx_state_inject_desc;

typedef struct mx_conv1d_k4_state_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  channels;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   state;               /* BF16 [channels, 3] in/out */
    mx_buf   out;
    uint64_t reserved[4];
} mx_conv1d_k4_state_desc;

typedef struct mx_deltanet_state_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  segment_id;
    mx_buf   qkv_conv;
    mx_buf   z_gate;
    mx_buf   a_in;
    mx_buf   b_in;
    mx_buf   a_log;
    mx_buf   dt_bias;
    mx_buf   norm_w;
    mx_buf   state;               /* F32 [16, 128, 128] in/out */
    mx_buf   out;
    uint64_t reserved[4];
} mx_deltanet_state_desc;

typedef struct mx_gqa_attn_cache_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  start_pos;
    int32_t  capacity;
    int32_t  causal;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   q_and_gate;
    mx_buf   k_in;
    mx_buf   v_in;
    mx_buf   q_norm_w;
    mx_buf   k_norm_w;
    mx_buf   k_cache;
    mx_buf   v_cache;
    mx_buf   out;
    mx_buf   pos_buf;             /* nullable I32[1]: device-side start position override */
    mx_buf   q_rot_out;           /* nullable BF16 [seq, H_Q, D]: post-norm + post-RoPE query */
    uint64_t reserved[4];
} mx_gqa_attn_cache_desc;

/* ABI v0.10 ACE-Music DiT / VAE auxiliary op descriptors */
typedef struct mx_concat_cols_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  total_cols;
    int32_t  num_src;
    int32_t  segment_id;
    int32_t  src_cols[4];
    int32_t  reserved_i32;
    mx_buf   src0;
    mx_buf   src1;
    mx_buf   src2;
    mx_buf   src3;
    mx_buf   out;                 /* BF16 [rows, total_cols] */
    uint64_t reserved[4];
} mx_concat_cols_desc;

typedef struct mx_seq_flip_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  seq_len;
    int32_t  width;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;                   /* BF16 [seq_len, width] */
    mx_buf   out;                 /* BF16 [seq_len, width] */
    uint64_t reserved[4];
} mx_seq_flip_desc;

typedef struct mx_folded_snake_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  channels;
    int32_t  height;
    int32_t  width;
    int32_t  mode;                /* 0 = channelwise (alpha[C]), 1 = last-dim (alpha[W]) */
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;                   /* F32 [channels, height, width] */
    mx_buf   alpha;               /* F32 [C] or [W] */
    mx_buf   inverse_beta;        /* F32 [C] or [W] */
    mx_buf   out;                 /* F32 [channels, height, width] */
    uint64_t reserved[4];
} mx_folded_snake_desc;

typedef struct mx_conv_transpose2d_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c_in;
    int32_t  c_out;
    int32_t  h_in;
    int32_t  w_in;
    int32_t  k_h;
    int32_t  k_w;
    int32_t  stride_h;
    int32_t  stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;                   /* F32 [c_in, h_in, w_in] */
    mx_buf   weight;              /* F32 [c_in, c_out, k_h, k_w] */
    mx_buf   bias;                /* nullable F32 [c_out] */
    mx_buf   out;                 /* F32 [c_out, h_in*stride_h, w_in*stride_w] */
    uint64_t reserved[4];
} mx_conv_transpose2d_desc;

typedef struct mx_upsample_nearest_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  channels;
    int32_t  h_in;
    int32_t  w_in;
    int32_t  scale_h;
    int32_t  scale_w;
    int32_t  segment_id;
    mx_buf   x;                   /* F32 [channels, h_in, w_in] */
    mx_buf   out;                 /* F32 [channels, h_in*scale_h, w_in*scale_w] */
    uint64_t reserved[4];
} mx_upsample_nearest_desc;

typedef struct mx_copy_submatrix_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  cols;
    int32_t  src_stride_cols;
    int32_t  src_row_offset;
    int32_t  src_col_offset;
    int32_t  segment_id;
    mx_buf   src;                 /* BF16 [src_rows, src_stride_cols] */
    mx_buf   out;                 /* BF16 [rows, cols] */
    uint64_t reserved[4];
} mx_copy_submatrix_desc;

/* ACE audio VAE bottleneck reshape: [outer*inner, frames] -> [outer, frames, inner] F32. */
typedef struct mx_split_transpose_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  outer;
    int32_t  inner;
    int32_t  frames;
    int32_t  segment_id;
    mx_buf   x;                   /* F32 [outer*inner, frames] */
    mx_buf   out;                 /* F32 [outer, frames, inner] */
    uint64_t reserved[4];
} mx_split_transpose_desc;

/* ACE audio VAE transposed-conv phase scatter: [c_out, h_in, w_in] -> [c_out, h_in*sh, w_in*sw]. */
typedef struct mx_phase_scatter_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c_out;
    int32_t  h_in;
    int32_t  w_in;
    int32_t  stride_h;
    int32_t  stride_w;
    int32_t  phase_h;
    int32_t  phase_w;
    int32_t  segment_id;
    mx_buf   src;                 /* F32 [c_out, h_in, w_in] */
    mx_buf   out;                 /* F32 [c_out, h_in*stride_h, w_in*stride_w] */
    uint64_t reserved[4];
} mx_phase_scatter_desc;

typedef struct mx_logits_gemv_bf16_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  k;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;                   /* BF16 [k] */
    mx_buf   table;               /* BF16 [rows, k] (slice allowed) */
    mx_buf   out;                 /* BF16 [rows] (slice allowed) */
    uint64_t reserved[4];
} mx_logits_gemv_bf16_desc;

MX_API mx_status mx_plan_add_dequant_i32(mx_plan plan, const mx_dequant_i32_desc* desc);
MX_API mx_status mx_plan_add_dequant_w4a8(mx_plan plan, const mx_dequant_w4a8_desc* desc);
MX_API mx_status mx_plan_add_swiglu_pair(mx_plan plan, const mx_elem_binary_desc* desc);
MX_API mx_status mx_plan_add_conv1d_k4(mx_plan plan, const mx_conv1d_k4_desc* desc);
MX_API mx_status mx_plan_add_rmsnorm_unit_offset(mx_plan plan, const mx_rmsnorm_desc* desc);
MX_API mx_status mx_plan_add_embed_i8(mx_plan plan, const mx_embed_i8_desc* desc);
MX_API mx_status mx_plan_add_deltanet(mx_plan plan, const mx_deltanet_desc* desc);
MX_API mx_status mx_plan_add_qwen35_gqa(mx_plan plan, const mx_qwen35_gqa_desc* desc);
MX_API mx_status mx_plan_add_embed_bf16(mx_plan plan, const mx_embed_bf16_desc* desc);
MX_API mx_status mx_plan_add_state_inject(mx_plan plan, const mx_state_inject_desc* desc);
MX_API mx_status mx_plan_add_conv1d_k4_state(mx_plan plan, const mx_conv1d_k4_state_desc* desc);
MX_API mx_status mx_plan_add_deltanet_state(mx_plan plan, const mx_deltanet_state_desc* desc);
MX_API mx_status mx_plan_add_gqa_attn_cache(mx_plan plan, const mx_gqa_attn_cache_desc* desc);
MX_API mx_status mx_plan_add_logits_gemv_bf16(mx_plan plan, const mx_logits_gemv_bf16_desc* desc);
MX_API mx_status mx_plan_add_concat_cols(mx_plan plan, const mx_concat_cols_desc* desc);
MX_API mx_status mx_plan_add_seq_flip(mx_plan plan, const mx_seq_flip_desc* desc);
MX_API mx_status mx_plan_add_folded_snake(mx_plan plan, const mx_folded_snake_desc* desc);
MX_API mx_status mx_plan_add_conv_transpose2d(mx_plan plan, const mx_conv_transpose2d_desc* desc);
MX_API mx_status mx_plan_add_upsample_nearest(mx_plan plan, const mx_upsample_nearest_desc* desc);
MX_API mx_status mx_plan_add_copy_submatrix(mx_plan plan, const mx_copy_submatrix_desc* desc);
MX_API mx_status mx_plan_add_split_transpose_f32(mx_plan plan, const mx_split_transpose_desc* desc);
MX_API mx_status mx_plan_add_phase_scatter_f32(mx_plan plan, const mx_phase_scatter_desc* desc);
MX_API mx_status mx_plan_add_nhwc_to_nchw(mx_plan plan, const mx_nchw_to_nhwc_desc* desc);
MX_API mx_status mx_plan_add_conv2d_s2(mx_plan plan, const mx_conv2d_desc* desc);
MX_API mx_status mx_plan_add_vae_patchify(mx_plan plan, const mx_vae_unpatch_desc* desc);

/* ABI v0.9 Video/Audio & GGUF Plan op descriptors (LongCat-Avatar & MiniMax-H3) */
typedef struct mx_layernorm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  rows;
    int32_t  hidden_dim;
    int32_t  segment_id;
    float    eps;
    uint32_t reserved_u32;
    mx_buf   x;
    mx_buf   weight;              /* nullable */
    mx_buf   bias;                /* nullable */
    mx_buf   shift;               /* nullable */
    mx_buf   scale;               /* nullable */
    mx_buf   y;
    uint64_t reserved[4];
} mx_layernorm_desc;

typedef struct mx_conv1d_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;               /* BF16 or F32 */
    int32_t  c_in;
    int32_t  c_out;
    int32_t  l_in;
    int32_t  ksize;
    int32_t  stride;
    int32_t  pad;
    int32_t  dilation;
    int32_t  apply_gelu;
    int32_t  segment_id;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   bias;                /* nullable */
    mx_buf   y;
    uint64_t reserved[4];
} mx_conv1d_desc;

typedef struct mx_cross_attn_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_q;
    int32_t  seq_kv;
    int32_t  num_heads;
    int32_t  head_dim;
    int32_t  segment_id;
    float    scale;
    uint32_t reserved_u32;
    mx_buf   q;
    mx_buf   k;
    mx_buf   v;
    mx_buf   attn_bias;           /* nullable F32 [num_heads, seq_q, seq_kv] */
    mx_buf   out;
    uint64_t reserved[4];
} mx_cross_attn_desc;

typedef struct mx_snake_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  channels;
    int32_t  length;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;
    mx_buf   alpha;
    mx_buf   y;
    uint64_t reserved[4];
} mx_snake_desc;

typedef struct mx_dequant_q4_k_m_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t  num_blocks;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   blocks;              /* U8 [num_blocks * 144] */
    mx_buf   out;                 /* BF16 [num_blocks * 256] */
    uint64_t reserved[4];
} mx_dequant_q4_k_m_desc;

typedef struct mx_conv3d_causal_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c_in;
    int32_t  c_out;
    int32_t  t_len;
    int32_t  h;
    int32_t  w;
    int32_t  kt;
    int32_t  kh;
    int32_t  kw;
    int32_t  pad_h;
    int32_t  pad_w;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;
    mx_buf   weight;
    mx_buf   bias;                /* nullable */
    mx_buf   y;
    uint64_t reserved[4];
} mx_conv3d_causal_desc;

MX_API mx_status mx_plan_add_layernorm(mx_plan plan, const mx_layernorm_desc* desc);
MX_API mx_status mx_plan_add_gelu(mx_plan plan, const mx_elem_unary_desc* desc);
MX_API mx_status mx_plan_add_geglu_pair(mx_plan plan, const mx_elem_binary_desc* desc);
MX_API mx_status mx_plan_add_conv1d(mx_plan plan, const mx_conv1d_desc* desc);
MX_API mx_status mx_plan_add_cross_attn(mx_plan plan, const mx_cross_attn_desc* desc);
MX_API mx_status mx_plan_add_snake(mx_plan plan, const mx_snake_desc* desc);
MX_API mx_status mx_plan_add_dequant_q4_k_m(mx_plan plan, const mx_dequant_q4_k_m_desc* desc);
MX_API mx_status mx_plan_add_conv3d_causal(mx_plan plan, const mx_conv3d_causal_desc* desc);

typedef struct mx_gqa_sdpa_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_len;
    int32_t  num_q_heads;
    int32_t  num_kv_heads;
    int32_t  head_dim;
    int32_t  is_causal;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   q;                   /* [seq_len, num_q_heads, head_dim] */
    mx_buf   k;                   /* [seq_len, num_kv_heads, head_dim] */
    mx_buf   v;                   /* [seq_len, num_kv_heads, head_dim] */
    mx_buf   out;                 /* [seq_len, num_q_heads, head_dim] */
    uint64_t reserved[4];
} mx_gqa_sdpa_desc;

typedef struct mx_svdq_int4_dequant_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;                /* N (out_features) */
    int32_t  cols;                /* K (in_features, even and multiple of group_size) */
    int32_t  group_size;          /* typically 64 */
    int32_t  segment_id;
    mx_buf   qweight;             /* I8 [rows, cols/2] packed signed 4-bit nibbles */
    mx_buf   wscales;             /* BF16 [cols/group_size, rows] */
    mx_buf   smooth_factor;       /* nullable BF16 [cols] (divides dequantized weight) */
    mx_buf   out;                 /* BF16 [rows, cols] */
    uint64_t reserved[4];
} mx_svdq_int4_dequant_desc;

MX_API mx_status mx_plan_add_tanh(mx_plan plan, const mx_elem_unary_desc* desc);
MX_API mx_status mx_plan_add_rope_interleaved(mx_plan plan, const mx_rope_desc* desc);
MX_API mx_status mx_plan_add_gqa_sdpa(mx_plan plan, const mx_gqa_sdpa_desc* desc);
MX_API mx_status mx_plan_add_svdq_int4_dequant_bf16(mx_plan plan, const mx_svdq_int4_dequant_desc* desc);

MX_API mx_status mx_plan_compile(mx_plan plan, int32_t enable_cuda_graph);
MX_API mx_status mx_plan_get_info(mx_plan plan, mx_plan_info* out_info);
MX_API mx_status mx_plan_run(mx_plan plan);
MX_API mx_status mx_plan_destroy(mx_plan plan);

/* Direct GPU sampler hot-path ops on context stream (zero allocations, C-09) */
MX_API mx_status mx_sampler_f32_to_bf16(mx_ctx ctx, mx_buf src_f32, mx_buf dst_bf16, int64_t count);
MX_API mx_status mx_sampler_euler_step(
    mx_ctx ctx, mx_buf x_f32, mx_buf v_cond_bf16, mx_buf v_uncond_bf16,
    float cfg_scale, float dt, int64_t count);

/* Extensible Custom Op Registry C ABI (Audit P2-02, strictly additive per AGENTS.md A-08) */
typedef mx_status (*mx_custom_op_fn)(
    void* cuda_stream,
    const void* user_data,
    uint32_t num_buffers,
    void* const* device_ptrs);

typedef struct mx_custom_op_desc {
    uint32_t    struct_size;
    uint32_t    abi_version;
    const char* op_name;
    int32_t     segment_id;
    uint32_t    num_buffers;      /* up to 16 device buffer bindings */
    mx_buf      buffers[16];
    const void* user_data;        /* optional host payload copied into the compiled plan */
    uint64_t    user_data_size;
    uint64_t    reserved[4];
} mx_custom_op_desc;

MX_API mx_status mx_register_custom_op(const char* op_name, mx_custom_op_fn fn);
MX_API mx_status mx_plan_add_custom_op(mx_plan plan, const mx_custom_op_desc* desc);

/* Plugin Native Op Library Loader (Audit D03): loads .dll/.so via platform dlopen and calls
 *   extern "C" mx_status mx_plugin_register_ops(mx_status (*register_fn)(const char*, mx_custom_op_fn)); */
typedef mx_status (*mx_register_custom_op_fn)(const char* op_name, mx_custom_op_fn fn);
typedef mx_status (*mx_plugin_register_ops_fn)(mx_register_custom_op_fn register_fn);
MX_API mx_status mx_load_native_op_library(const char* library_path);

/* Plugin PTX Module & Kernel Launch C ABI (Audit D04, runs inside compiled Plans & CUDA Graphs) */
typedef struct mx_ptx_kernel_desc {
    uint32_t    struct_size;
    uint32_t    abi_version;
    const char* module_id;
    const char* kernel_name;
    uint32_t    grid_x;
    uint32_t    grid_y;
    uint32_t    grid_z;
    uint32_t    block_x;
    uint32_t    block_y;
    uint32_t    block_z;
    uint32_t    shared_mem_bytes;
    int32_t     segment_id;
    uint32_t    num_buffers;       /* up to 16 device buffer pointers passed as leading kernel args */
    mx_buf      buffers[16];
    const void* scalar_args;       /* optional packed trailing 32-bit/64-bit scalar arg bytes */
    uint32_t    scalar_arg_count;  /* number of scalar args (up to 8) */
    uint32_t    scalar_arg_sizes[8]; /* byte size of each scalar arg (4 or 8) */
    uint64_t    reserved[4];
} mx_ptx_kernel_desc;

MX_API mx_status mx_ptx_module_load(mx_ctx ctx, const char* module_id, const void* ptx_bytes, uint64_t ptx_size);
MX_API mx_status mx_plan_add_ptx_kernel(mx_plan plan, const mx_ptx_kernel_desc* desc);

/* Dynamic Key-Padding-Masked FlashAttention-2 SDPA (Audit D13):
 * masks keys at index >= *valid_seq_len_i32 (4-byte device int32) to -INF inside bucketed CUDA Graphs. */
typedef struct mx_sdpa_masked_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype;
    int32_t  seq_len;
    int32_t  num_heads;
    int32_t  head_dim;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   q;
    mx_buf   k;
    mx_buf   v;
    mx_buf   valid_seq_len_i32;   /* nullable; device int32 scalar */
    mx_buf   out;
    uint64_t reserved[4];
} mx_sdpa_masked_desc;

MX_API mx_status mx_plan_add_sdpa_masked(mx_plan plan, const mx_sdpa_masked_desc* desc);

/* Device-to-device async copy & pure-GPU BF16 scaling (Audit D07, C-09) */
MX_API mx_status mx_buf_copy_d2d_async(mx_ctx ctx, mx_buf dst_device, mx_buf src_device, uint64_t bytes);
MX_API mx_status mx_sampler_scale_bf16(mx_ctx ctx, mx_buf src_bf16, mx_buf dst_bf16, float scale, int64_t count);

/* Native FP8 E4M3 / E5M2 dequantization to BF16 (Audit F02, G02, strictly additive A-08) */
typedef struct mx_dequant_fp8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  fp8_dtype;           /* MX_DTYPE_FP8_E4M3 or MX_DTYPE_FP8_E5M2 */
    int32_t  scale_mode;          /* 0=none, 1=scalar F32[1], 2=per-row F32[rows], 3=128x128 blockwise F32[ceil(rows/128)*ceil(cols/128)] */
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   src_fp8;             /* U8 [rows, cols] */
    mx_buf   scale_f32;           /* nullable F32 */
    mx_buf   out_bf16;            /* BF16 [rows, cols] */
    uint64_t reserved[4];
} mx_dequant_fp8_desc;

/* Unified GGUF & NF4 community dequantization (Q4_0=2, Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, NF4=100, Audit F05, G02) */
typedef struct mx_dequant_gguf_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  ggml_type;
    int32_t  segment_id;
    int64_t  num_blocks;
    mx_buf   blocks;              /* U8 quantized super-blocks */
    mx_buf   out_bf16;            /* BF16 dequantized weights */
    uint64_t reserved[4];
} mx_dequant_gguf_desc;

/* Wan 2.1 causal 2x temporal pixel-unshuffle: [2*C, T_in, H, W] -> [C, 2*T_in - 1, H, W] BF16 (Audit F06) */
typedef struct mx_time_unshuffle_2x_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  c_out;
    int32_t  t_in;
    int32_t  h;
    int32_t  w;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   x;                   /* BF16 [2*c_out, t_in, h, w] */
    mx_buf   y;                   /* BF16 [c_out, 2*t_in - 1, h, w] */
    uint64_t reserved[4];
} mx_time_unshuffle_2x_desc;

/* Native Ada/Hopper FP8 Tensor Core GEMM (CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2 via cuBLASLt, Audit G02):
 * Computes row-major C[m, n] = alpha * (A_fp8[m, k] * a_scale) @ (B_fp8[n, k] * b_scale)^T + beta * C[m, n]
 * directly on hardware FP8 Tensor Cores with zero BF16 weight dequantization on sm_89+. */
typedef struct mx_fp8_gemm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  dtype_a;             /* MX_DTYPE_FP8_E4M3 or MX_DTYPE_FP8_E5M2 */
    int32_t  dtype_b;             /* MX_DTYPE_FP8_E4M3 or MX_DTYPE_FP8_E5M2 */
    int32_t  dtype_c;             /* MX_DTYPE_BF16, MX_DTYPE_F16, or MX_DTYPE_F32 */
    int32_t  m;
    int32_t  n;
    int32_t  k;
    float    alpha;
    float    beta;
    int32_t  fast_accum;          /* 1 = enable Ada/Hopper CUBLASLT_MATMUL_DESC_FAST_ACCUM */
    int32_t  segment_id;
    mx_buf   a;                   /* FP8 [m, k] */
    mx_buf   b;                   /* FP8 [n, k] (transposed in matmul) */
    mx_buf   c;                   /* BF16/F16/F32 [m, n] */
    mx_buf   a_scale_f32;         /* nullable device F32[1] dequant scale for A */
    mx_buf   b_scale_f32;         /* nullable device F32[1] dequant scale for B */
    uint64_t reserved[4];
} mx_fp8_gemm_desc;

/* Dynamic BF16 -> OCP FP8 E4M3FN per-tensor absmax quantization (outputs FP8 + device F32[1] dequant scale, Audit G02) */
typedef struct mx_quant_fp8_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  rows;
    int32_t  cols;
    int32_t  segment_id;
    int32_t  reserved_i32;
    mx_buf   src_bf16;            /* BF16 [rows, cols] */
    mx_buf   out_fp8;             /* FP8_E4M3 [rows, cols] */
    mx_buf   out_scale_f32;       /* F32[1] = absmax / 448.0f (for cuBLASLt A/B_SCALE_POINTER) */
    uint64_t reserved[4];
} mx_quant_fp8_desc;

MX_API mx_status mx_plan_add_dequant_fp8(mx_plan plan, const mx_dequant_fp8_desc* desc);
MX_API mx_status mx_plan_add_dequant_gguf(mx_plan plan, const mx_dequant_gguf_desc* desc);
MX_API mx_status mx_plan_add_time_unshuffle_2x(mx_plan plan, const mx_time_unshuffle_2x_desc* desc);
MX_API mx_status mx_plan_add_fp8_gemm(mx_plan plan, const mx_fp8_gemm_desc* desc);
MX_API mx_status mx_plan_add_quant_fp8(mx_plan plan, const mx_quant_fp8_desc* desc);

/* Wan 2.2 / Qwen-Image 2.1 residual VAE stage shortcut (mode 0 = AvgDown2D, mode 1 = DupUp2D, T=1 image fast-path) */
typedef struct mx_vae_res_shortcut_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  mode;                /* 0 = AvgDown2D, 1 = DupUp2D */
    int32_t  c_in;
    int32_t  c_out;
    int32_t  h_in;
    int32_t  w_in;
    int32_t  factor_s;            /* 1 or 2 */
    int32_t  factor_t;            /* 1 or 2 */
    int32_t  segment_id;
    mx_buf   x;                   /* F32 [c_in, h_in, w_in] */
    mx_buf   y;                   /* F32 [c_out, h_out, w_out] */
    uint64_t reserved[4];
} mx_vae_res_shortcut_desc;

MX_API mx_status mx_plan_add_vae_res_shortcut(mx_plan plan, const mx_vae_res_shortcut_desc* desc);

/* Async GPU zero-fill (zero host allocation) & general FP32 sampler linear combination (Audit G04, G05) */
MX_API mx_status mx_buf_memset_zero_async(mx_ctx ctx, mx_buf dst_device, uint64_t bytes);
MX_API mx_status mx_sampler_linear_combine_f32(
    mx_ctx ctx,
    mx_buf dst_f32,
    mx_buf a_f32,
    float wa,
    mx_buf b_f32,
    float wb,
    mx_buf c_f32,
    float wc,
    int64_t count);

/* Fused register-level W8A16 FP8 GEMM (zero temp BF16 weight VRAM, supports 128x128 blockwise FP8, all SM arches; Audit H04) */
typedef struct mx_fused_w8a16_fp8_gemm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  fp8_dtype;           /* MX_DTYPE_FP8_E4M3 or MX_DTYPE_FP8_E5M2 */
    int32_t  scale_mode;          /* 0=none, 1=scalar, 2=per-row, 3=128x128 blockwise */
    int32_t  m;
    int32_t  n;
    int32_t  k;
    int32_t  segment_id;
    float    alpha;
    float    beta;
    mx_buf   a_bf16;              /* BF16 [m, k] */
    mx_buf   b_fp8;               /* FP8  [n, k] */
    mx_buf   b_scale_f32;         /* nullable F32 scales */
    mx_buf   c_bf16;              /* BF16 [m, n] */
    uint64_t reserved[4];
} mx_fused_w8a16_fp8_gemm_desc;

/* Fused register-level W4A16 AWQ & GPTQ INT4 GEMM (zero temp BF16 weight VRAM; Audit H04) */
typedef struct mx_w4a16_gemm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  format;              /* 0 = AWQ, 1 = GPTQ */
    int32_t  group_size;          /* e.g. 32, 64, 128 */
    int32_t  m;
    int32_t  n;
    int32_t  k;                   /* multiple of 8 */
    int32_t  segment_id;
    mx_buf   a_bf16;              /* BF16 [m, k] */
    mx_buf   qweight_u32;         /* U32  [n, k / 8] */
    mx_buf   scales_bf16;         /* BF16 [n, ceil(k / group_size)] */
    mx_buf   qzeros_u32;          /* nullable U32 [n, ceil(num_groups / 8)] */
    mx_buf   c_bf16;              /* BF16 [m, n] */
    uint64_t reserved[4];
} mx_w4a16_gemm_desc;

MX_API mx_status mx_plan_add_fused_w8a16_fp8_gemm(mx_plan plan, const mx_fused_w8a16_fp8_gemm_desc* desc);
MX_API mx_status mx_plan_add_w4a16_gemm(mx_plan plan, const mx_w4a16_gemm_desc* desc);

/* Dual-stream zero-host-block offload prefetch & GPU-side stream event sync (Audit H03) */
MX_API mx_status mx_ctx_prefetch_h2d_async(mx_ctx ctx, mx_buf dst_device, const void* src_host, uint64_t bytes);
MX_API mx_status mx_ctx_compute_wait_h2d(mx_ctx ctx);
MX_API mx_status mx_ctx_h2d_wait_compute(mx_ctx ctx);

/* CUDA IPC zero-copy cross-process GPU memory sharing (Audit H02) */
typedef struct mx_ipc_mem_handle {
    uint8_t bytes[64];            /* matches CUDA_IPC_HANDLE_SIZE (64 bytes) */
} mx_ipc_mem_handle;

MX_API mx_status mx_buf_export_ipc_handle(mx_ctx ctx, mx_buf buf, mx_ipc_mem_handle* out_handle);
MX_API mx_status mx_buf_import_ipc_handle(mx_ctx ctx, const mx_ipc_mem_handle* handle, uint64_t size_bytes, mx_buf* out_view);

/* Multi-GPU Collective Communication Group (NCCL on Linux + CUDA P2P fallback; Audit H03, J03) */
typedef struct mx_comm_t* mx_comm;
typedef struct mx_event_t* mx_event;

MX_API mx_status mx_comm_create(int32_t num_devices, const int32_t* device_indices, mx_comm* out_comm);
MX_API void      mx_comm_destroy(mx_comm comm);
MX_API mx_status mx_comm_get_backend(mx_comm comm, char* out_name, uint32_t cap);
MX_API mx_status mx_comm_copy_peer_async(mx_comm comm, int32_t dst_rank, mx_buf dst_buf, int32_t src_rank, mx_buf src_buf, uint64_t bytes);
MX_API mx_status mx_comm_all_reduce_f32(mx_comm comm, int32_t num_ranks, mx_buf* rank_bufs, int64_t count);

/* Explicit zero-host-block GPU cross-stream / cross-device CUDA Event primitives (Audit J03) */
MX_API mx_status mx_event_create(mx_ctx ctx, mx_event* out_event);
MX_API mx_status mx_event_destroy(mx_ctx ctx, mx_event ev);
MX_API mx_status mx_ctx_record_event(mx_ctx ctx, mx_event ev);
MX_API mx_status mx_ctx_wait_event(mx_ctx ctx, mx_event ev);
MX_API mx_status mx_comm_record_event(mx_comm comm, int32_t rank, mx_event ev);
MX_API mx_status mx_comm_wait_event(mx_comm comm, int32_t rank, mx_event ev);

/* Native authenticated AEAD weight decrypt straight to VRAM using audited OS crypto (Windows CNG AES-256-GCM / OpenSSL 3; Audit H08, I03) */
MX_API mx_status mx_buf_upload_encrypted_aead(
    mx_ctx ctx,
    mx_buf dst_device,
    int32_t alg,                  /* 0 = AES-256-GCM (CNG/OpenSSL 3), 1 = ChaCha20-Poly1305 (OpenSSL 3) */
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16);

MX_API mx_status mx_buf_upload_encrypted_chacha20(
    mx_ctx ctx,
    mx_buf dst_device,
    const uint8_t* ciphertext,
    uint64_t bytes,
    const uint8_t* key32,
    const uint8_t* nonce12,
    const uint8_t* tag16);

/* Audited constant-time Ed25519 signature verification via OS OpenSSL 3 EVP_PKEY_ED25519 (Audit I03) */
MX_API mx_status mx_crypto_ed25519_verify(
    const uint8_t* pubkey32,
    const uint8_t* msg,
    uint64_t msg_len,
    const uint8_t* sig64,
    int32_t* out_valid);

/* ============================================================================
 * Audit P0-3 / A-11: Device capability query & stream-ordered allocation controls
 * (strictly additive per A-08; no existing enum values or ABI version changed)
 * ============================================================================ */
#define MX_CAP_FP8           (1u << 0)
#define MX_CAP_BF16          (1u << 1)
#define MX_CAP_TENSOR_CORE   (1u << 2)
#define MX_CAP_MEMPOOL       (1u << 3)
#define MX_CAP_UVA           (1u << 4)
#define MX_CAP_FP16          (1u << 5)
#define MX_CAP_IPC           (1u << 6)
#define MX_CAP_TF32          (1u << 7)

typedef struct mx_device_caps {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  device_index;
    int32_t  compute_major;
    int32_t  compute_minor;
    int32_t  sm_count;
    int32_t  max_threads_per_sm;
    int32_t  max_shared_memory_per_block;
    int32_t  max_shared_memory_per_sm;
    int32_t  l2_cache_size;
    uint32_t capability_flags;
    int32_t  memory_clock_khz;
    int32_t  memory_bus_width_bits;
    uint64_t memory_bandwidth_bytes_per_sec;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    uint64_t reserved[4];
} mx_device_caps;

/* Context stream kinds for mx_ctx_get_stream / mx_buf_record_stream (P0-3) */
#define MX_STREAM_COMPUTE   0
#define MX_STREAM_H2D_COPY  1

MX_API mx_status mx_query_device_caps(int32_t device_index, mx_device_caps* out_caps);
MX_API mx_status mx_ctx_get_stream(mx_ctx ctx, int32_t stream_kind, void** out_stream);
MX_API mx_status mx_buf_record_stream(mx_ctx ctx, mx_buf buf, void* cuda_stream);
MX_API mx_status mx_ctx_trim_pool(mx_ctx ctx, uint64_t min_keep_bytes);

#ifdef __cplusplus
}
#endif

#endif /* MXENGINE_MX_ABI_H */
