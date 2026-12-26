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
#define MX_ABI_VERSION_MINOR 10u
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
    int32_t  num_kv_heads;        /* 0 or negative => num_heads; GQA KV head count otherwise (divides num_heads) */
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



/* ============================================================================
 * Audit P1-2 — L0 C ABI v2 (MX_ABI_VERSION 0.10): 11 orthogonal op families.
 *
 * The former 71 per-operator mx_plan_add_* exports and the string-keyed
 * "mx.primitive.*" CustomOpRegistry double track are unified into 11 strongly
 * typed descriptor families plus the two escape hatches that stay public:
 *   - mx_plan_add_custom_op  : third-party external extensions via CustomOpRegistry
 *   - mx_plan_add_ptx_kernel : raw PTX kernel launch escape hatch
 *
 * Every family descriptor is laid out as:
 *     { uint32 struct_size; uint32 abi_version; int32 variant; int32 segment_id;
 *       [family-specific fields] union { ...payloads... } u; }
 * The variant payload structs below are the exact byte-for-byte layouts used by
 * the 0.9 ABI, so the migration is semantics-preserving (zero numerical drift).
 * CustomOpRegistry must NOT be used for engine built-ins anymore.
 * ============================================================================ */

/* A-34: unified quantization scheme descriptor shared by quantized primitives.
 * kind selects the scheme; the remaining fields parameterize it. When a family
 * descriptor embeds a scheme, this descriptor is authoritative for the
 * quantization parameters (scale buffers, group size, format, scale mode). */
typedef enum mx_quant_scheme_kind {
    MX_QSCHEME_NONE              = 0,
    MX_QSCHEME_FP8_E4M3          = 1,
    MX_QSCHEME_FP8_E5M2          = 2,
    MX_QSCHEME_INT8_CONVROT      = 3,
    MX_QSCHEME_ASYM_W4A8_INT8    = 4,
    MX_QSCHEME_W4A16_AWQ         = 5,
    MX_QSCHEME_W4A16_GPTQ        = 6,
    MX_QSCHEME_W8A16_FP8         = 7,
    MX_QSCHEME_Q4_K_M            = 8,
    MX_QSCHEME_GGUF              = 9,
    MX_QSCHEME_SVDQ_INT4         = 10,
    MX_QSCHEME_MAX               = 0x7FFFFFFF
} mx_quant_scheme_kind;

typedef struct mx_quant_scheme_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  kind;                /* mx_quant_scheme_kind */
    int32_t  group_size;          /* 0 = per-tensor/per-row */
    int32_t  scale_mode;          /* 0=none, 1=scalar, 2=per-row, 3=blockwise */
    int32_t  format;              /* vendor format id (AWQ=0, GPTQ=1, ggml_type, ...) */
    int32_t  segment_id;          /* must equal the owning descriptor segment_id */
    int32_t  reserved_i32;
    mx_buf   scales;              /* primary scale tensor (nullable) */
    mx_buf   scale_a;             /* nullable */
    mx_buf   scale_b;             /* nullable */
    mx_buf   zeros;               /* nullable (AWQ/GPTQ zero points) */
    uint64_t reserved[4];
} mx_quant_scheme_desc;

/* ---- Typed payloads for built-in tensor primitives (formerly "mx.primitive.*") ---- */

typedef struct mx_transpose_2d_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  in_dtype;
    int32_t  out_dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  reserved_i32;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_transpose_2d_desc;

typedef struct mx_copy_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  reserved_i32;
    uint64_t bytes;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_copy_desc;

typedef struct mx_cast_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  in_dtype;
    int32_t  out_dtype;
    int32_t  reserved_i32;
    int64_t  count;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_cast_desc;

typedef struct mx_softmax_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  reserved_i32;
    int32_t  reserved_i32_2;
    mx_buf   x;
    mx_buf   out;
    uint64_t reserved[4];
} mx_softmax_desc;

typedef struct mx_permute_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  in_dtype;
    int32_t  out_dtype;
    int32_t  rank;
    int32_t  reserved_i32;
    int32_t  reserved_i32_2;
    mx_buf   x;
    mx_buf   out;
    int32_t  in_shape[8];
    int32_t  perm[8];
    uint64_t reserved[4];
} mx_permute_desc;

typedef struct mx_slice_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;
    int32_t  rank;
    int32_t  reserved_i32;
    int32_t  reserved_i32_2;
    int32_t  reserved_i32_3;
    mx_buf   x;
    mx_buf   out;
    int32_t  in_shape[8];
    int32_t  out_shape[8];
    int32_t  starts[8];
    int32_t  steps[8];
    uint64_t reserved[4];
} mx_slice_desc;

typedef struct mx_broadcast_add_ch_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;
    int32_t  channels;
    int32_t  hw;
    int32_t  reserved_i32;
    int32_t  reserved_i32_2;
    mx_buf   x;
    mx_buf   bias;
    mx_buf   out;
    uint64_t reserved[4];
} mx_broadcast_add_ch_desc;

typedef struct mx_elem_binary_bc_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;
    int32_t  rows;
    int32_t  cols;
    int32_t  op_code;             /* 0=add, 1=sub, 2=mul, 3=div */
    int32_t  bc_mode;             /* 0=same, 1=row(C), 2=col(R), 3=scalar */
    mx_buf   a;
    mx_buf   b;
    mx_buf   out;
    uint64_t reserved[4];
} mx_elem_binary_bc_desc;

typedef struct mx_elem_binary_nd_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;
    int32_t  op_code;             /* 0=add, 1=sub, 2=mul, 3=div */
    int32_t  rank;                /* 1..8 */
    int32_t  reserved_i32;
    int32_t  reserved_i32_2;
    mx_buf   a;
    mx_buf   b;
    mx_buf   out;
    int32_t  a_shape[8];
    int32_t  b_shape[8];
    int32_t  out_shape[8];
    uint64_t reserved[4];
} mx_elem_binary_nd_desc;

typedef struct mx_sincos_embedding_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  segment_id;
    int32_t  dtype;               /* MX_DTYPE_F32 */
    int32_t  count;
    int32_t  dim;
    int32_t  flip_sin_to_cos;     /* 0 or 1 */
    int32_t  reserved_i32;
    mx_buf   x;                   /* F32 [count] positions */
    mx_buf   out;                 /* F32 [count, dim] */
    uint64_t reserved[4];
} mx_sincos_embedding_desc;

/* ---- Family 1: linear (dense / FP8 / fused W8A16-FP8 / W4A16 / BF16 logits GEMV) ---- */
typedef enum mx_linear_variant {
    MX_LINEAR_DENSE            = 0,   /* payload: u.dense       (quant.kind must be MX_QSCHEME_NONE) */
    MX_LINEAR_FP8              = 1,   /* payload: u.fp8         (quant.kind FP8_E4M3/E5M2 authoritative) */
    MX_LINEAR_FUSED_W8A16_FP8  = 2,   /* payload: u.fused_w8a16_fp8 (quant.kind FP8_E4M3/E5M2) */
    MX_LINEAR_W4A16            = 3,   /* payload: u.w4a16       (quant.kind W4A16_AWQ/GPTQ) */
    MX_LINEAR_LOGITS_BF16      = 4,   /* payload: u.logits_bf16 (quant.kind must be MX_QSCHEME_NONE) */
    MX_LINEAR_VARIANT_MAX      = 0x7FFFFFFF
} mx_linear_variant;

typedef struct mx_linear_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_linear_variant */
    int32_t  segment_id;          /* authoritative plan segment */
    mx_quant_scheme_desc quant;   /* A-34 unified quant scheme (authoritative when variant is quantized) */
    union {
        mx_gemm_desc dense;
        mx_fp8_gemm_desc fp8;
        mx_fused_w8a16_fp8_gemm_desc fused_w8a16_fp8;
        mx_w4a16_gemm_desc w4a16;
        mx_logits_gemv_bf16_desc logits_bf16;
    } u;
} mx_linear_desc;

/* ---- Family 2: conv ---- */
typedef enum mx_conv_variant {
    MX_CONV_1D             = 0,
    MX_CONV_2D             = 1,
    MX_CONV_2D_S2          = 2,
    MX_CONV_3D_CAUSAL      = 3,
    MX_CONV_1D_K4          = 4,
    MX_CONV_1D_K4_STATEFUL = 5,
    MX_CONV_TRANSPOSE2D    = 6,
    MX_CONV_VARIANT_MAX    = 0x7FFFFFFF
} mx_conv_variant;

typedef struct mx_conv_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_conv_variant */
    int32_t  segment_id;
    union {
        mx_conv1d_desc conv1d;
        mx_conv2d_desc conv2d;
        mx_conv3d_causal_desc conv3d_causal;
        mx_conv1d_k4_desc conv1d_k4;
        mx_conv1d_k4_state_desc conv1d_k4_state;
        mx_conv_transpose2d_desc transpose2d;
    } u;
} mx_conv_desc;

/* ---- Family 3: norm ---- */
typedef enum mx_norm_variant {
    MX_NORM_RMSNORM            = 0,
    MX_NORM_RMSNORM_UNIT_OFFSET = 1,
    MX_NORM_LAYERNORM          = 2,
    MX_NORM_GROUPNORM          = 3,
    MX_NORM_VARIANT_MAX        = 0x7FFFFFFF
} mx_norm_variant;

typedef struct mx_norm_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_norm_variant */
    int32_t  segment_id;
    union {
        mx_rmsnorm_desc rmsnorm;
        mx_layernorm_desc layernorm;
        mx_groupnorm_desc groupnorm;
    } u;
} mx_norm_desc;

/* ---- Family 4: activation / unary / elementwise-pair ---- */
typedef enum mx_activation_variant {
    MX_ACTIVATION_SILU         = 0,
    MX_ACTIVATION_GELU         = 1,
    MX_ACTIVATION_TANH         = 2,
    MX_ACTIVATION_QUICK_GELU   = 3,   /* payload u.unary; dtype bf16|f32 only */
    MX_ACTIVATION_CAST         = 4,
    MX_ACTIVATION_SOFTMAX      = 5,
    MX_ACTIVATION_SNAKE        = 6,
    MX_ACTIVATION_FOLDED_SNAKE = 7,
    MX_ACTIVATION_SITU         = 8,
    MX_ACTIVATION_SITU_PAIR    = 9,
    MX_ACTIVATION_SWIGLU_PAIR  = 10,
    MX_ACTIVATION_GEGLU_PAIR   = 11,
    MX_ACTIVATION_VARIANT_MAX  = 0x7FFFFFFF
} mx_activation_variant;

typedef struct mx_activation_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_activation_variant */
    int32_t  segment_id;
    union {
        mx_elem_unary_desc unary;
        mx_cast_desc cast;
        mx_softmax_desc softmax;
        mx_snake_desc snake;
        mx_folded_snake_desc folded_snake;
        mx_situ_desc situ;
        mx_elem_binary_desc pair;
    } u;
} mx_activation_desc;

/* ---- Family 5: binary (bias/residual/gate/broadcast elementwise) ---- */
typedef enum mx_binary_variant {
    MX_BINARY_ADD_BIAS          = 0,
    MX_BINARY_ADD_RESIDUAL      = 1,
    MX_BINARY_RESIDUAL_GATE     = 2,
    MX_BINARY_BROADCAST_ADD_CH  = 3,
    MX_BINARY_ELEM_BC           = 4,
    MX_BINARY_ELEM_ND           = 5,
    MX_BINARY_VARIANT_MAX       = 0x7FFFFFFF
} mx_binary_variant;

typedef struct mx_binary_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_binary_variant */
    int32_t  segment_id;
    union {
        mx_add_bias_desc add_bias;
        mx_elem_binary_desc elem;
        mx_residual_gate_desc residual_gate;
        mx_broadcast_add_ch_desc broadcast_add_ch;
        mx_elem_binary_bc_desc elem_bc;
        mx_elem_binary_nd_desc elem_nd;
    } u;
} mx_binary_desc;

/* ---- Family 6: attention ---- */
typedef enum mx_attention_variant {
    MX_ATTENTION_SDPA           = 0,
    MX_ATTENTION_SDPA_MASKED    = 1,
    MX_ATTENTION_GQA_SDPA       = 2,
    MX_ATTENTION_CROSS_ATTN     = 3,
    MX_ATTENTION_VAE_ATTN       = 4,
    MX_ATTENTION_GQA_ATTN_CACHE = 5,
    MX_ATTENTION_GQA_FUSED_QNORM = 6,
    MX_ATTENTION_VARIANT_MAX    = 0x7FFFFFFF
} mx_attention_variant;

typedef struct mx_attention_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_attention_variant */
    int32_t  segment_id;
    union {
        mx_sdpa_desc sdpa;
        mx_sdpa_masked_desc sdpa_masked;
        mx_gqa_sdpa_desc gqa_sdpa;
        mx_cross_attn_desc cross_attn;
        mx_vae_attn_desc vae_attn;
        mx_gqa_attn_cache_desc gqa_attn_cache;
        mx_qwen35_gqa_desc gqa_fused_qnorm;
    } u;
} mx_attention_desc;

/* ---- Family 7: layout / shape / reshape / resize ---- */
typedef enum mx_layout_variant {
    MX_LAYOUT_TRANSPOSE_2D      = 0,
    MX_LAYOUT_PERMUTE           = 1,
    MX_LAYOUT_SLICE             = 2,
    MX_LAYOUT_COPY              = 3,
    MX_LAYOUT_SPLIT_QKV         = 4,
    MX_LAYOUT_CONCAT_SEQ        = 5,
    MX_LAYOUT_CONCAT_COLS       = 6,
    MX_LAYOUT_SEQ_FLIP          = 7,
    MX_LAYOUT_NCHW_TO_NHWC      = 8,
    MX_LAYOUT_NHWC_TO_NCHW      = 9,
    MX_LAYOUT_VAE_PATCHIFY      = 10,
    MX_LAYOUT_VAE_UNPATCHIFY    = 11,
    MX_LAYOUT_UPSAMPLE2X        = 12,
    MX_LAYOUT_UPSAMPLE_NEAREST  = 13,
    MX_LAYOUT_COPY_SUBMATRIX    = 14,
    MX_LAYOUT_SPLIT_TRANSPOSE_F32 = 15,
    MX_LAYOUT_PHASE_SCATTER_F32 = 16,
    MX_LAYOUT_TIME_UNSHUFFLE_2X = 17,
    MX_LAYOUT_RES_SHORTCUT      = 18,
    MX_LAYOUT_VARIANT_MAX       = 0x7FFFFFFF
} mx_layout_variant;

typedef struct mx_layout_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_layout_variant */
    int32_t  segment_id;
    union {
        mx_transpose_2d_desc transpose_2d;
        mx_permute_desc permute;
        mx_slice_desc slice;
        mx_copy_desc copy;
        mx_split_qkv_desc split_qkv;
        mx_concat_seq_desc concat_seq;
        mx_concat_cols_desc concat_cols;
        mx_seq_flip_desc seq_flip;
        mx_nchw_to_nhwc_desc nchw_to_nhwc;
        mx_vae_unpatch_desc vae_unpatch;
        mx_upsample2x_desc upsample2x;
        mx_upsample_nearest_desc upsample_nearest;
        mx_copy_submatrix_desc copy_submatrix;
        mx_split_transpose_desc split_transpose;
        mx_phase_scatter_desc phase_scatter;
        mx_time_unshuffle_2x_desc time_unshuffle;
        mx_vae_res_shortcut_desc res_shortcut;
    } u;
} mx_layout_desc;

/* ---- Family 8: embedding (token embedding / positional encoding / RoPE) ---- */
typedef enum mx_embedding_variant {
    MX_EMBED_BF16          = 0,
    MX_EMBED_I8            = 1,
    MX_EMBED_ROPE          = 2,
    MX_EMBED_ROPE_INTERLEAVED = 3,
    MX_EMBED_SINCOS        = 4,
    MX_EMBED_VARIANT_MAX   = 0x7FFFFFFF
} mx_embedding_variant;

typedef struct mx_embedding_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_embedding_variant */
    int32_t  segment_id;
    union {
        mx_embed_bf16_desc embed_bf16;
        mx_embed_i8_desc embed_i8;
        mx_rope_desc rope;
        mx_sincos_embedding_desc sincos;
    } u;
} mx_embedding_desc;

/* ---- Family 9: quantize / dequantize ---- */
typedef enum mx_quantize_variant {
    MX_QUANTIZE_QUANT_FP8            = 0,
    MX_QUANTIZE_DEQUANT_I8           = 1,
    MX_QUANTIZE_DEQUANT_I32          = 2,
    MX_QUANTIZE_DEQUANT_W4A8         = 3,
    MX_QUANTIZE_DEQUANT_FP8          = 4,
    MX_QUANTIZE_DEQUANT_GGUF         = 5,
    MX_QUANTIZE_DEQUANT_Q4_K_M       = 6,
    MX_QUANTIZE_SVDQ_INT4_DEQUANT_BF16 = 7,
    MX_QUANTIZE_VARIANT_MAX          = 0x7FFFFFFF
} mx_quantize_variant;

typedef struct mx_quantize_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_quantize_variant */
    int32_t  segment_id;
    union {
        mx_quant_fp8_desc quant_fp8;
        mx_dequant_i8_desc dequant_i8;
        mx_dequant_i32_desc dequant_i32;
        mx_dequant_w4a8_desc dequant_w4a8;
        mx_dequant_fp8_desc dequant_fp8;
        mx_dequant_gguf_desc dequant_gguf;
        mx_dequant_q4_k_m_desc dequant_q4_k_m;
        mx_svdq_int4_dequant_desc svdq_int4;
    } u;
} mx_quantize_desc;

/* ---- Family 10: transform (FWHT / ConvRot fused transforms) ---- */
typedef enum mx_transform_variant {
    MX_TRANSFORM_FWHT256                  = 0,
    MX_TRANSFORM_FWHT256_QUANT_I8         = 1,
    MX_TRANSFORM_FWHT256_QUANT_I8_RMSNORM = 2,
    MX_TRANSFORM_FWHT256_QUANT_I8_SWIGLU  = 3,
    MX_TRANSFORM_VARIANT_MAX              = 0x7FFFFFFF
} mx_transform_variant;

typedef struct mx_transform_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_transform_variant */
    int32_t  segment_id;
    union {
        mx_fwht256_desc fwht256;
        mx_fwht256_quant_i8_desc fwht256_quant_i8;
        mx_fwht256_quant_i8_rmsnorm_desc fwht256_quant_i8_rmsnorm;
        mx_fwht256_quant_i8_swiglu_desc fwht256_quant_i8_swiglu;
    } u;
} mx_transform_desc;

/* ---- Family 11: state (persistent recurrent / injected state) ---- */
typedef enum mx_state_variant {
    MX_STATE_STATE_INJECT      = 0,
    MX_STATE_DELTANET          = 1,
    MX_STATE_DELTANET_STATEFUL = 2,
    MX_STATE_VARIANT_MAX       = 0x7FFFFFFF
} mx_state_variant;

typedef struct mx_state_desc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  variant;             /* mx_state_variant */
    int32_t  segment_id;
    union {
        mx_state_inject_desc state_inject;
        mx_deltanet_desc deltanet;
        mx_deltanet_state_desc deltanet_state;
    } u;
} mx_state_desc;

/* L0 ABI v2 plan primitive entry points (11 orthogonal families, replacing 71 legacy exports) */
MX_API mx_status mx_plan_add_linear(mx_plan plan, const mx_linear_desc* desc);
MX_API mx_status mx_plan_add_conv(mx_plan plan, const mx_conv_desc* desc);
MX_API mx_status mx_plan_add_norm(mx_plan plan, const mx_norm_desc* desc);
MX_API mx_status mx_plan_add_activation(mx_plan plan, const mx_activation_desc* desc);
MX_API mx_status mx_plan_add_binary(mx_plan plan, const mx_binary_desc* desc);
MX_API mx_status mx_plan_add_attention(mx_plan plan, const mx_attention_desc* desc);
MX_API mx_status mx_plan_add_layout(mx_plan plan, const mx_layout_desc* desc);
MX_API mx_status mx_plan_add_embedding(mx_plan plan, const mx_embedding_desc* desc);
MX_API mx_status mx_plan_add_quantize(mx_plan plan, const mx_quantize_desc* desc);
MX_API mx_status mx_plan_add_transform(mx_plan plan, const mx_transform_desc* desc);
MX_API mx_status mx_plan_add_state(mx_plan plan, const mx_state_desc* desc);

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
/* P0-3: Record a caller-owned CUDA stream against the buffer's stored allocation so its eventual
 * release (mx_buf_free) orders after work queued on that stream. The caller must keep the stream
 * alive until the buffer is freed at least once after this call; runtime-owned streams (e.g. mx_comm
 * streams) are tracked with an explicit liveness token and may be destroyed before buffer release. */
MX_API mx_status mx_buf_record_stream(mx_ctx ctx, mx_buf buf, void* cuda_stream);
MX_API mx_status mx_ctx_trim_pool(mx_ctx ctx, uint64_t min_keep_bytes);

#ifdef __cplusplus
}
#endif

#endif /* MXENGINE_MX_ABI_H */
