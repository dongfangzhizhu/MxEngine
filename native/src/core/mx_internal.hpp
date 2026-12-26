#pragma once

#include "mxengine/mx_abi.h"
#include "platform/mx_platform.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct mx_storage_t;

// P0-3: Explicit liveness token for auxiliary streams owned by the runtime (e.g. mx_comm_t streams).
// Linux CUDA 13 segfaults inside libcudart when cudaEventRecord is called with a destroyed stream
// handle (Windows returns cudaErrorInvalidResourceHandle), so destruction is signaled out-of-band
// before cudaStreamDestroy instead of relying on runtime handle validation.
struct mx_stream_liveness_t {
    std::atomic<bool> alive{true};
};

// P0-3: An auxiliary stream (plus the device it belongs to) recorded against a storage.
struct mx_recorded_stream_t {
    int32_t device_index = 0;
    cudaStream_t stream = nullptr;
    std::shared_ptr<mx_stream_liveness_t> liveness; // null for caller-owned streams (untracked lifetime)
};

namespace mx::detail {

void set_last_error(const char* msg) noexcept;
mx_status map_cuda_error(cudaError_t err, const char* context) noexcept;
mx_status map_cublas_error(cublasStatus_t err, const char* context) noexcept;

// P0-3: PyTorch-style record_stream() tracking for stream-ordered pooled allocations.
// stream_device_index is the CUDA device that owns `stream` (defaults to ctx->device_index when < 0).
// Multi-GPU comm streams may live on a different device than the buffer's owner context; tracking the
// device lets sync_recorded_streams() drain foreign streams without mixing device-bound CUDA events.
mx_status record_stream_on_storage(mx_ctx_t* ctx, mx_storage_t* storage, cudaStream_t stream,
                                   int32_t stream_device_index = -1,
                                   std::shared_ptr<mx_stream_liveness_t> liveness = nullptr) noexcept;
mx_status sync_recorded_streams(mx_ctx_t* ctx, mx_storage_t* storage) noexcept;

// P0-3: Reclaims idle cached MX_POOL_WEIGHT blocks above `min_keep_bytes` back to the CUDA driver
// (stream-synchronized before cudaFree). Used by mx_ctx_trim_pool / mx_ctx_destroy.
mx_status trim_weight_cache(mx_ctx_t* ctx, uint64_t min_keep_bytes) noexcept;

} // namespace mx::detail

// P0-3: A freed MX_POOL_WEIGHT block retained for stream-ordered reuse without cudaMalloc/cudaFree.
struct mx_weight_cache_block_t {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};

// P0-3: An auxiliary stream (plus the device it belongs to) recorded against a storage.

// P0-3: Intrusive atomic-refcounted backing storage shared by a base mx_buf_t and all mx_buf_slice views.
// Guarantees zero GPU Use-After-Free even if a parent buffer is freed before its child slices.
struct mx_storage_t {
    mx_ctx_t* owner = nullptr;
    int32_t pool = MX_POOL_ACTIVATION;
    uint64_t aligned_bytes = 0;
    void* base_ptr = nullptr;
    bool from_mempool = false;
    bool is_ipc_import = false;
    bool ipc_exported = false; // P0-3: exported via cudaIpcGetMemHandle -> never returned to the weight cache
    std::atomic<uint32_t> refcount{1};
    // Auxiliary streams (other than compute_stream) that have touched this storage since last release.
    std::vector<mx_recorded_stream_t> recorded_streams; // guarded by owner->alloc_mutex
};

struct mx_buf_t {
    mx_ctx_t* owner = nullptr;
    mx_storage_t* storage = nullptr; // P0-3: refcounted backing storage (shared across parent and all slices)
    int32_t pool = MX_POOL_ACTIVATION;
    uint64_t size_bytes = 0;      // 256-byte aligned physical allocation size (or slice byte size)
    uint64_t requested_bytes = 0; // P0-2: exact caller-requested logical byte size for strict bounds validation
    void* ptr = nullptr;          // device ptr for WEIGHT/ACTIVATION, pinned host ptr for PINNED_STAGING
    bool is_view = false;         // true for zero-copy slices created by mx_buf_slice (A-19)
    bool is_ipc_import = false;   // true for CUDA IPC imported device views (H02)
};

struct mx_ctx_t {
    int32_t device_index = 0;
    int32_t compute_major = 0;
    int32_t compute_minor = 0;
    uint64_t vram_budget_bytes = 0;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t h2d_copy_stream = nullptr; // Dedicated async offload H2D stream (Audit H03)
    cudaMemPool_t activation_mempool = nullptr; // P0-3: Per-context stream-ordered async memory pool (zero hot-path cudaMalloc sync!)
    bool has_mempool = false;
    uint64_t release_threshold_bytes = 0;       // P0-3: Budget-linked cudaMemPoolAttrReleaseThreshold (also bounds the weight cache)
    uint64_t weight_trim_countdown = 0;
    std::mutex stream_sync_mutex;               // serializes shared release_sync_event record/wait pairs
    cudaEvent_t release_sync_event = nullptr;   // P0-3: cross-stream event used before cudaFreeAsync
    cudaEvent_t h2d_done_event = nullptr;
    cudaEvent_t compute_done_event = nullptr;
    void* h2d_pinned_ring[2] = { nullptr, nullptr }; // Double-buffered non-pageable pinned ring slots (H03)
    cudaEvent_t h2d_slot_events[2] = { nullptr, nullptr };
    uint64_t h2d_ring_slot_bytes = 0;
    uint32_t h2d_ring_cursor = 0;
    std::mutex h2d_mutex;
    cublasLtHandle_t cublas_lt = nullptr;

    std::mutex alloc_mutex;
    uint64_t weight_current_bytes = 0;
    uint64_t weight_peak_bytes = 0;
    uint64_t weight_cached_bytes = 0;           // P0-3: idle cached weight blocks still held by this context (counted against VRAM budget)
    uint64_t weight_cache_cap_bytes = 0;        // P0-3: max cached weight bytes (budget-linked, see mx_ctx_create)
    std::vector<mx_weight_cache_block_t> weight_cache; // guarded by alloc_mutex; cudaMalloc-backed blocks only
    uint64_t activation_current_bytes = 0;
    uint64_t activation_peak_bytes = 0;
    uint64_t pinned_current_bytes = 0;
    uint64_t pinned_peak_bytes = 0;
    uint64_t total_alloc_calls = 0;
    uint64_t total_free_calls = 0;

    // Audit D04: loaded PTX CUDA driver modules keyed by module_id
    std::mutex ptx_mutex;
    std::unordered_map<std::string, void*> ptx_modules;

    ~mx_ctx_t() {
        const auto& drv = mx::platform::get_cuda_driver_api();
        if (drv.module_unload != nullptr) {
            cudaSetDevice(device_index);
            for (auto& kv : ptx_modules) {
                if (kv.second != nullptr) {
                    drv.module_unload(kv.second);
                }
            }
            ptx_modules.clear();
        }
        if (cublas_lt != nullptr) {
            cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
        }
        cudaSetDevice(device_index);
        for (int i = 0; i < 2; ++i) {
            if (h2d_slot_events[i] != nullptr) {
                cudaEventDestroy(h2d_slot_events[i]);
                h2d_slot_events[i] = nullptr;
            }
            if (h2d_pinned_ring[i] != nullptr) {
                cudaFreeHost(h2d_pinned_ring[i]);
                h2d_pinned_ring[i] = nullptr;
            }
        }
        if (h2d_done_event != nullptr) {
            cudaEventDestroy(h2d_done_event);
            h2d_done_event = nullptr;
        }
        if (compute_done_event != nullptr) {
            cudaEventDestroy(compute_done_event);
            compute_done_event = nullptr;
        }
        if (release_sync_event != nullptr) {
            cudaEventDestroy(release_sync_event);
            release_sync_event = nullptr;
        }
        if (compute_stream != nullptr) {
            cudaStreamSynchronize(compute_stream);
        }
        cudaSetDevice(device_index);
        for (const mx_weight_cache_block_t& blk : weight_cache) {
            if (blk.ptr != nullptr) {
                (void)cudaFree(blk.ptr);
            }
        }
        weight_cache.clear();
        weight_cached_bytes = 0;
        if (activation_mempool != nullptr) {
            cudaMemPoolDestroy(activation_mempool);
            activation_mempool = nullptr;
            has_mempool = false;
        }
        if (h2d_copy_stream != nullptr) {
            cudaStreamDestroy(h2d_copy_stream);
            h2d_copy_stream = nullptr;
        }
        if (compute_stream != nullptr) {
            cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
    }
};
