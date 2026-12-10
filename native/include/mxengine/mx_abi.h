#ifndef MXENGINE_MX_ABI_H
#define MXENGINE_MX_ABI_H

/*
 * MxEngine L0 Public C ABI (v0.1 - pre-F-ABI-1 freeze)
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
#define MX_ABI_VERSION_MINOR 1u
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

/* Opaque handles (AGENTS.md A-06, A-10) */
typedef struct mx_ctx_t* mx_ctx;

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

/* ABI version query (AGENTS.md A-08) */
MX_API uint32_t mx_abi_version(void);

/* Thread-local last error string (AGENTS.md A-07). Never returns NULL. */
MX_API const char* mx_last_error(void);

/* Device query without creating a full context (AGENTS.md §10.3) */
MX_API mx_status mx_device_query(int32_t device_index, mx_device_info* out_info);

/* Context lifecycle (AGENTS.md A-06, A-10) */
MX_API mx_status mx_ctx_create(const mx_ctx_options* options, mx_ctx* out_ctx);
MX_API mx_status mx_ctx_destroy(mx_ctx ctx);

#ifdef __cplusplus
}
#endif

#endif /* MXENGINE_MX_ABI_H */
