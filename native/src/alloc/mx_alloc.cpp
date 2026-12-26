#include "core/mx_internal.hpp"

#include <new>

namespace mx::detail {

// P0-3: Reclaim idle cached MX_POOL_WEIGHT blocks above `min_keep_bytes` back to the CUDA driver.
// Callers must arrange stream quiescence for the cached blocks (mx_ctx_trim_pool syncs compute_stream;
// mx_ctx_t destructor syncs before teardown; allocation failure path calls this after stream work only
// touched freed storage, never the idle cache). cudaFree itself is device-synchronous.
mx_status trim_weight_cache(mx_ctx_t* ctx, uint64_t min_keep_bytes) noexcept {
    if (ctx == nullptr) return MX_ERR_INVALID_ARGUMENT;
    std::vector<void*> evict;
    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        uint64_t remaining = ctx->weight_cached_bytes;
        while (!ctx->weight_cache.empty() && remaining > min_keep_bytes) {
            mx_weight_cache_block_t blk = ctx->weight_cache.back();
            ctx->weight_cache.pop_back();
            ctx->weight_cached_bytes -= blk.bytes;
            remaining -= blk.bytes;
            if (blk.ptr != nullptr) evict.push_back(blk.ptr);
        }
    }
    if (evict.empty()) return MX_STATUS_OK;
    mx_status st = map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(weight_trim)");
    if (st != MX_STATUS_OK) return st;
    cudaError_t first_err = cudaSuccess;
    for (void* p : evict) {
        cudaError_t err = cudaFree(p);
        if (err != cudaSuccess && first_err == cudaSuccess) first_err = err;
    }
    if (first_err != cudaSuccess) {
        (void)cudaGetLastError();
        return map_cuda_error(first_err, "cudaFree(weight_trim)");
    }
    return MX_STATUS_OK;
}

} // namespace mx::detail

extern "C" {

MX_API mx_status mx_buf_alloc(mx_ctx ctx, int32_t pool, uint64_t bytes, mx_buf* out_buf) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || out_buf == nullptr || bytes == 0) {
        mx::detail::set_last_error("invalid arguments to mx_buf_alloc");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_buf = nullptr;
    if (pool != MX_POOL_WEIGHT && pool != MX_POOL_ACTIVATION && pool != MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("unknown mx_mem_pool");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes > UINT64_MAX - 255ULL) {
        mx::detail::set_last_error("allocation size overflow");
        return MX_ERR_INVALID_ARGUMENT;
    }

    // Align up to 256 bytes for Tensor Core / cuBLASLt alignment (K-14)
    const uint64_t aligned_bytes = (bytes + 255ULL) & ~255ULL;

    // P0-3: Reservation-First Accounting under alloc_mutex eliminates TOCTOU VRAM budget races completely!
    auto rollback_reservation = [&]() noexcept {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        if (pool == MX_POOL_WEIGHT) {
            ctx->weight_current_bytes -= aligned_bytes;
        } else if (pool == MX_POOL_ACTIVATION) {
            ctx->activation_current_bytes -= aligned_bytes;
        } else {
            ctx->pinned_current_bytes -= aligned_bytes;
        }
    };

    // P0-3: Reservation-First Accounting under alloc_mutex eliminates TOCTOU VRAM budget races!
    // Cached idle weight blocks still occupy VRAM, so they are counted against the budget and
    // reclaimed (cudaFree) on pressure before reporting RESOURCE_EXHAUSTED.
    for (;;) {
        std::vector<void*> evict;
        {
            std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
            if (pool == MX_POOL_WEIGHT || pool == MX_POOL_ACTIVATION) {
                const uint64_t current_vram =
                    ctx->weight_current_bytes + ctx->activation_current_bytes + ctx->weight_cached_bytes;
                // Overflow-safe WDDM budget check BEFORE reserving (AGENTS.md A-21, A-23)
                if (aligned_bytes > ctx->vram_budget_bytes) {
                    mx::detail::set_last_error("VRAM budget exceeded (WDDM-safe atomic pre-reservation)");
                    return MX_ERR_RESOURCE_EXHAUSTED;
                }
                if (current_vram > ctx->vram_budget_bytes - aligned_bytes) {
                    const uint64_t need = current_vram - (ctx->vram_budget_bytes - aligned_bytes);
                    uint64_t reclaimed = 0;
                    while (!ctx->weight_cache.empty() && reclaimed < need) {
                        mx_weight_cache_block_t blk = ctx->weight_cache.back();
                        ctx->weight_cache.pop_back();
                        ctx->weight_cached_bytes -= blk.bytes;
                        reclaimed += blk.bytes;
                        if (blk.ptr != nullptr) evict.push_back(blk.ptr);
                    }
                    if (evict.empty()) {
                        mx::detail::set_last_error("VRAM budget exceeded (WDDM-safe atomic pre-reservation)");
                        return MX_ERR_RESOURCE_EXHAUSTED;
                    }
                } else {
                    if (pool == MX_POOL_WEIGHT) {
                        ctx->weight_current_bytes += aligned_bytes;
                        if (ctx->weight_current_bytes > ctx->weight_peak_bytes) {
                            ctx->weight_peak_bytes = ctx->weight_current_bytes;
                        }
                    } else {
                        ctx->activation_current_bytes += aligned_bytes;
                        if (ctx->activation_current_bytes > ctx->activation_peak_bytes) {
                            ctx->activation_peak_bytes = ctx->activation_current_bytes;
                        }
                    }
                    break;
                }
            } else {
                ctx->pinned_current_bytes += aligned_bytes;
                if (ctx->pinned_current_bytes > ctx->pinned_peak_bytes) {
                    ctx->pinned_peak_bytes = ctx->pinned_current_bytes;
                }
                break;
            }
        }
        // Release evicted cached weight blocks outside alloc_mutex (cudaFree is device-synchronous).
        if (!evict.empty()) {
            (void)cudaSetDevice(ctx->device_index);
            for (void* p : evict) {
                if (cudaFree(p) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        }
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        rollback_reservation();
        return st;
    }

    void* ptr = nullptr;
    bool used_mempool = false;

    if (pool == MX_POOL_PINNED_STAGING) {
        st = mx::detail::map_cuda_error(cudaMallocHost(&ptr, static_cast<size_t>(aligned_bytes)), "cudaMallocHost");
    } else if (pool == MX_POOL_WEIGHT) {
        // P0-3: Stream-ordered weight block cache reuse. A block was only cached after its recorded
        // auxiliary streams were drained (event wait on compute_stream), so reuse on compute_stream
        // is ordered and requires no cudaMalloc / implicit device sync.
        {
            std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
            for (size_t i = 0; i < ctx->weight_cache.size(); ++i) {
                if (ctx->weight_cache[i].bytes == aligned_bytes) {
                    ptr = ctx->weight_cache[i].ptr;
                    ctx->weight_cache[i] = ctx->weight_cache.back();
                    ctx->weight_cache.pop_back();
                    ctx->weight_cached_bytes -= aligned_bytes;
                    break;
                }
            }
        }
        if (ptr != nullptr) {
            st = MX_STATUS_OK;
        } else {
            cudaError_t cerr = cudaMalloc(&ptr, static_cast<size_t>(aligned_bytes));
            if (cerr == cudaErrorMemoryAllocation) {
                // Reclaim idle cached weight blocks + activation pool pages and retry once so large
                // weight arenas / hot-swaps do not fail spuriously under WDDM pressure.
                (void)mx::detail::trim_weight_cache(ctx, 0);
                if (ctx->has_mempool && ctx->activation_mempool != nullptr) {
                    (void)cudaStreamSynchronize(ctx->compute_stream);
                    (void)cudaMemPoolTrimTo(ctx->activation_mempool, 0);
                }
                cerr = cudaMalloc(&ptr, static_cast<size_t>(aligned_bytes));
            }
            st = mx::detail::map_cuda_error(cerr, "cudaMalloc(weight)");
        }
    } else {
        cudaMemPool_t target_pool = ctx->has_mempool ? ctx->activation_mempool : nullptr;
        if (target_pool != nullptr) {
            // P0-3: Stream-ordered async pooled allocation (zero implicit device sync on reuse!)
            cudaError_t perr = cudaMallocFromPoolAsync(&ptr, static_cast<size_t>(aligned_bytes), target_pool, ctx->compute_stream);
            if (perr == cudaSuccess) {
                used_mempool = true;
                st = MX_STATUS_OK;
            } else {
                // Reclaim idle cached pages (stream-ordered sync + trim) and retry once before failing
                (void)cudaStreamSynchronize(ctx->compute_stream);
                (void)cudaMemPoolTrimTo(target_pool, 0);
                perr = cudaMallocFromPoolAsync(&ptr, static_cast<size_t>(aligned_bytes), target_pool, ctx->compute_stream);
                if (perr == cudaSuccess) {
                    used_mempool = true;
                    st = MX_STATUS_OK;
                } else {
                    st = mx::detail::map_cuda_error(perr, "cudaMallocFromPoolAsync");
                }
            }
        } else {
            cudaError_t cerr = cudaMalloc(&ptr, static_cast<size_t>(aligned_bytes));
            if (cerr == cudaErrorMemoryAllocation) {
                // Reclaim idle cached weight blocks so activation allocation succeeds without spurious OOM
                (void)mx::detail::trim_weight_cache(ctx, 0);
                cerr = cudaMalloc(&ptr, static_cast<size_t>(aligned_bytes));
            }
            st = mx::detail::map_cuda_error(cerr, "cudaMalloc");
        }
    }
    if (st != MX_STATUS_OK) {
        rollback_reservation();
        return st;
    }

    mx_storage_t* storage = new (std::nothrow) mx_storage_t();
    mx_buf_t* buf = new (std::nothrow) mx_buf_t();
    if (storage == nullptr || buf == nullptr) {
        delete storage;
        delete buf;
        if (pool == MX_POOL_PINNED_STAGING) {
            cudaFreeHost(ptr);
        } else if (used_mempool) {
            cudaFreeAsync(ptr, ctx->compute_stream);
        } else {
            cudaFree(ptr);
        }
        rollback_reservation();
        mx::detail::set_last_error("host allocation failed for mx_buf_t / mx_storage_t");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }

    storage->owner = ctx;
    storage->pool = pool;
    storage->aligned_bytes = aligned_bytes;
    storage->base_ptr = ptr;
    storage->from_mempool = used_mempool;
    storage->is_ipc_import = false;
    storage->refcount.store(1u, std::memory_order_relaxed);

    buf->owner = ctx;
    buf->storage = storage;
    buf->pool = pool;
    buf->size_bytes = aligned_bytes;
    buf->requested_bytes = bytes;
    buf->ptr = ptr;

    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        ctx->total_alloc_calls++;
    }

    *out_buf = buf;
    return MX_STATUS_OK;
}

MX_API mx_status mx_buf_free(mx_ctx ctx, mx_buf buf) {
    mx::detail::set_last_error("");
    if (buf == nullptr) {
        return MX_STATUS_OK;
    }
    if (ctx == nullptr || buf->owner != ctx) {
        mx::detail::set_last_error("buffer does not belong to context");
        return MX_ERR_INVALID_ARGUMENT;
    }

    mx_storage_t* storage = buf->storage;
    const bool is_ipc = buf->is_ipc_import;
    void* raw_ptr = buf->ptr;
    delete buf;

    if (storage == nullptr) {
        if (is_ipc) {
            mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ipc_close)");
            if (st == MX_STATUS_OK && raw_ptr != nullptr) {
                st = mx::detail::map_cuda_error(cudaIpcCloseMemHandle(raw_ptr), "cudaIpcCloseMemHandle");
            }
            return st;
        }
        return MX_STATUS_OK;
    }

    // P0-3: Only free underlying GPU storage when the LAST reference (parent + all slices) is released!
    const uint32_t prev = storage->refcount.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev > 1u) {
        return MX_STATUS_OK;
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice");
    if (st == MX_STATUS_OK && storage->base_ptr != nullptr) {
        if (storage->is_ipc_import) {
            st = mx::detail::map_cuda_error(cudaIpcCloseMemHandle(storage->base_ptr), "cudaIpcCloseMemHandle");
        } else if (storage->pool == MX_POOL_PINNED_STAGING) {
            st = mx::detail::map_cuda_error(cudaFreeHost(storage->base_ptr), "cudaFreeHost");
        } else if (storage->from_mempool) {
            // P0-3: Ensure all auxiliary streams that touched this storage finish before returning
            // the block to the pool; prevents silent cross-stream reuse data corruption.
            st = mx::detail::sync_recorded_streams(ctx, storage);
            if (st == MX_STATUS_OK) {
                st = mx::detail::map_cuda_error(cudaFreeAsync(storage->base_ptr, ctx->compute_stream), "cudaFreeAsync");
            }
        } else if (storage->pool == MX_POOL_WEIGHT && !storage->ipc_exported) {
            // P0-3: Stream-ordered weight block cache. Drain recorded auxiliary streams first, then keep
            // the cudaMalloc-backed block for reuse (no cudaFree/cudaMalloc on weight reload / LoRA swap).
            // Blocks exported via cudaIpcGetMemHandle are never cached (peer process may still map them).
            st = mx::detail::sync_recorded_streams(ctx, storage);
            if (st == MX_STATUS_OK) {
                bool cached = false;
                {
                    std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
                    if (ctx->weight_cached_bytes <= ctx->weight_cache_cap_bytes &&
                        storage->aligned_bytes <= ctx->weight_cache_cap_bytes - ctx->weight_cached_bytes) {
                        ctx->weight_cache.push_back(mx_weight_cache_block_t{storage->base_ptr, storage->aligned_bytes});
                        ctx->weight_cached_bytes += storage->aligned_bytes;
                        cached = true;
                    }
                }
                if (!cached) {
                    st = mx::detail::map_cuda_error(cudaFree(storage->base_ptr), "cudaFree");
                }
            }
        } else {
            st = mx::detail::map_cuda_error(cudaFree(storage->base_ptr), "cudaFree");
        }
    }

    bool should_trim = false;
    if (!storage->is_ipc_import) {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        ctx->total_free_calls++;
        if (storage->pool == MX_POOL_WEIGHT) {
            ctx->weight_current_bytes -= storage->aligned_bytes;
        } else if (storage->pool == MX_POOL_ACTIVATION) {
            ctx->activation_current_bytes -= storage->aligned_bytes;
            // Smooth budget-linked trim: reclaim idle pool pages only when activation pressure is low.
            if (ctx->activation_mempool != nullptr &&
                ctx->activation_current_bytes < ctx->release_threshold_bytes / 2ULL &&
                (++ctx->weight_trim_countdown % 128ULL) == 0ULL) {
                should_trim = true;
            }
        } else {
            ctx->pinned_current_bytes -= storage->aligned_bytes;
        }
    }
    if (should_trim) {
        (void)cudaMemPoolTrimTo(ctx->activation_mempool, static_cast<size_t>(ctx->release_threshold_bytes));
    }

    delete storage;
    return st;
}

MX_API mx_status mx_buf_record_stream(mx_ctx ctx, mx_buf buf, void* cuda_stream) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || buf == nullptr || cuda_stream == nullptr) {
        mx::detail::set_last_error("invalid arguments to mx_buf_record_stream");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (buf->owner != ctx || buf->storage == nullptr) {
        mx::detail::set_last_error("buffer does not belong to context");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::detail::record_stream_on_storage(ctx, buf->storage, static_cast<cudaStream_t>(cuda_stream));
}

MX_API mx_status mx_buf_host_ptr(mx_buf buf, void** out_ptr) {
    mx::detail::set_last_error("");
    if (buf == nullptr || out_ptr == nullptr) {
        mx::detail::set_last_error("buf or out_ptr is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (buf->pool != MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("mx_buf_host_ptr is only valid for MX_POOL_PINNED_STAGING");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_ptr = buf->ptr;
    return MX_STATUS_OK;
}

MX_API mx_status mx_buf_slice(mx_ctx ctx, mx_buf parent, uint64_t offset_bytes, uint64_t size_bytes, mx_buf* out_view) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || parent == nullptr || out_view == nullptr || size_bytes == 0) {
        mx::detail::set_last_error("invalid arguments to mx_buf_slice");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_view = nullptr;
    if (parent->owner != ctx) {
        mx::detail::set_last_error("parent buffer does not belong to context");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const uint64_t parent_limit = parent->requested_bytes > 0 ? parent->requested_bytes : parent->size_bytes;
    if (offset_bytes > parent_limit || size_bytes > parent_limit - offset_bytes) {
        mx::detail::set_last_error("slice exceeds parent buffer bounds");
        return MX_ERR_INVALID_ARGUMENT;
    }

    mx_buf_t* view = new (std::nothrow) mx_buf_t();
    if (view == nullptr) {
        mx::detail::set_last_error("host allocation failed for mx_buf_t view");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    // P0-3: Retain refcount on shared mx_storage_t so freeing parent before child slice NEVER causes GPU UAF!
    if (parent->storage != nullptr) {
        parent->storage->refcount.fetch_add(1u, std::memory_order_relaxed);
    }
    view->owner = ctx;
    view->storage = parent->storage;
    view->pool = parent->pool;
    view->size_bytes = size_bytes;
    view->requested_bytes = size_bytes;
    view->ptr = static_cast<uint8_t*>(parent->ptr) + offset_bytes;
    view->is_view = true;
    view->is_ipc_import = parent->is_ipc_import;
    *out_view = view;
    return MX_STATUS_OK;
}

// Audit H02: CUDA IPC zero-copy cross-process GPU memory handle export/import
MX_API mx_status mx_buf_export_ipc_handle(mx_ctx ctx, mx_buf buf, mx_ipc_mem_handle* out_handle) {
    mx::detail::set_last_error("");
    if (!ctx || !buf || !out_handle) return MX_ERR_INVALID_ARGUMENT;
    if (buf->owner != ctx || buf->pool == MX_POOL_PINNED_STAGING || buf->is_view || !buf->ptr ||
        (buf->storage != nullptr && buf->storage->from_mempool)) {
        mx::detail::set_last_error("mx_buf_export_ipc_handle requires a non-mempool base device buffer belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ipc_export)");
    if (st != MX_STATUS_OK) return st;
    static_assert(sizeof(cudaIpcMemHandle_t) == sizeof(out_handle->bytes), "CUDA IPC handle size mismatch");
    cudaIpcMemHandle_t raw{};
    st = mx::detail::map_cuda_error(cudaIpcGetMemHandle(&raw, buf->ptr), "cudaIpcGetMemHandle");
    if (st != MX_STATUS_OK) return st;
    std::memcpy(out_handle->bytes, &raw, sizeof(raw));
    if (buf->storage != nullptr) {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        buf->storage->ipc_exported = true;
    }
    return MX_STATUS_OK;
}

MX_API mx_status mx_buf_import_ipc_handle(mx_ctx ctx, const mx_ipc_mem_handle* handle, uint64_t size_bytes, mx_buf* out_view) {
    mx::detail::set_last_error("");
    if (!ctx || !handle || !out_view || size_bytes == 0) return MX_ERR_INVALID_ARGUMENT;
    *out_view = nullptr;
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ipc_import)");
    if (st != MX_STATUS_OK) return st;
    cudaIpcMemHandle_t raw{};
    std::memcpy(&raw, handle->bytes, sizeof(raw));
    void* dev_ptr = nullptr;
    st = mx::detail::map_cuda_error(
        cudaIpcOpenMemHandle(&dev_ptr, raw, cudaIpcMemLazyEnablePeerAccess),
        "cudaIpcOpenMemHandle");
    if (st != MX_STATUS_OK) return st;
    mx_storage_t* storage = new (std::nothrow) mx_storage_t();
    mx_buf_t* view = new (std::nothrow) mx_buf_t();
    if (!storage || !view) {
        delete storage;
        delete view;
        cudaIpcCloseMemHandle(dev_ptr);
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    storage->owner = ctx;
    storage->pool = MX_POOL_ACTIVATION;
    storage->aligned_bytes = size_bytes;
    storage->base_ptr = dev_ptr;
    storage->is_ipc_import = true;
    storage->refcount.store(1u, std::memory_order_relaxed);
    view->owner = ctx;
    view->storage = storage;
    view->pool = MX_POOL_ACTIVATION;
    view->size_bytes = size_bytes;
    view->requested_bytes = size_bytes;
    view->ptr = dev_ptr;
    view->is_view = true;
    view->is_ipc_import = true;
    *out_view = view;
    return MX_STATUS_OK;
}

MX_API mx_status mx_buf_copy_h2d_async(
    mx_ctx ctx,
    mx_buf dst_device,
    const void* src_host,
    uint64_t bytes,
    uint64_t dst_offset) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || dst_device == nullptr || src_host == nullptr) {
        mx::detail::set_last_error("null argument to mx_buf_copy_h2d_async");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (dst_device->owner != ctx || dst_device->pool == MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("dst_device must be a device buffer belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (dst_offset > dst_device->size_bytes || bytes > dst_device->size_bytes - dst_offset) {
        mx::detail::set_last_error("H2D copy exceeds destination buffer size");
        return MX_ERR_INVALID_ARGUMENT;
    }
    uint8_t* dst_ptr = static_cast<uint8_t*>(dst_device->ptr) + dst_offset;
    return mx::detail::map_cuda_error(
        cudaMemcpyAsync(dst_ptr, src_host, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, ctx->compute_stream),
        "cudaMemcpyAsync(H2D)");
}

MX_API mx_status mx_buf_copy_d2h_async(
    mx_ctx ctx,
    void* dst_host,
    mx_buf src_device,
    uint64_t bytes,
    uint64_t src_offset) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || dst_host == nullptr || src_device == nullptr) {
        mx::detail::set_last_error("null argument to mx_buf_copy_d2h_async");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (src_device->owner != ctx || src_device->pool == MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("src_device must be a device buffer belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (src_offset + bytes > src_device->size_bytes) {
        mx::detail::set_last_error("D2H copy exceeds source buffer size");
        return MX_ERR_INVALID_ARGUMENT;
    }
    const uint8_t* src_ptr = static_cast<const uint8_t*>(src_device->ptr) + src_offset;
    return mx::detail::map_cuda_error(
        cudaMemcpyAsync(dst_host, src_ptr, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, ctx->compute_stream),
        "cudaMemcpyAsync(D2H)");
}

MX_API mx_status mx_buf_copy_d2d_async(
    mx_ctx ctx,
    mx_buf dst_device,
    mx_buf src_device,
    uint64_t bytes) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || dst_device == nullptr || src_device == nullptr) {
        mx::detail::set_last_error("null argument to mx_buf_copy_d2d_async");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (dst_device->owner != ctx || src_device->owner != ctx ||
        dst_device->pool == MX_POOL_PINNED_STAGING || src_device->pool == MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("D2D copy requires device buffers belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes > dst_device->size_bytes || bytes > src_device->size_bytes) {
        mx::detail::set_last_error("D2D copy exceeds buffer bounds");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::detail::map_cuda_error(
        cudaMemcpyAsync(dst_device->ptr, src_device->ptr, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, ctx->compute_stream),
        "cudaMemcpyAsync(D2D)");
}

MX_API mx_status mx_buf_memset_zero_async(mx_ctx ctx, mx_buf dst_device, uint64_t bytes) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || dst_device == nullptr) {
        mx::detail::set_last_error("null argument to mx_buf_memset_zero_async");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (dst_device->owner != ctx || dst_device->pool == MX_POOL_PINNED_STAGING) {
        mx::detail::set_last_error("memset requires a device buffer belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes > dst_device->size_bytes) {
        mx::detail::set_last_error("memset exceeds buffer bounds");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes == 0) return MX_STATUS_OK;
    return mx::detail::map_cuda_error(
        cudaMemsetAsync(dst_device->ptr, 0, static_cast<size_t>(bytes), ctx->compute_stream),
        "cudaMemsetAsync(zero)");
}

} // extern "C"
