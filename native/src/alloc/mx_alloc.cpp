#include "core/mx_internal.hpp"

#include <new>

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

    // Align up to 256 bytes for Tensor Core / cuBLASLt alignment (K-14)
    const uint64_t aligned_bytes = (bytes + 255ULL) & ~255ULL;

    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        if (pool == MX_POOL_WEIGHT || pool == MX_POOL_ACTIVATION) {
            const uint64_t current_vram = ctx->weight_current_bytes + ctx->activation_current_bytes;
            // Enforce self-managed VRAM budget before cudaMalloc (AGENTS.md A-21, A-23 WDDM guard)
            if (current_vram + aligned_bytes > ctx->vram_budget_bytes) {
                mx::detail::set_last_error("VRAM budget exceeded (WDDM-safe pre-check)");
                return MX_ERR_RESOURCE_EXHAUSTED;
            }
        }
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }

    void* ptr = nullptr;
    if (pool == MX_POOL_PINNED_STAGING) {
        st = mx::detail::map_cuda_error(cudaMallocHost(&ptr, static_cast<size_t>(aligned_bytes)), "cudaMallocHost");
    } else {
        st = mx::detail::map_cuda_error(cudaMalloc(&ptr, static_cast<size_t>(aligned_bytes)), "cudaMalloc");
    }
    if (st != MX_STATUS_OK) {
        return st;
    }

    mx_buf_t* buf = new (std::nothrow) mx_buf_t();
    if (buf == nullptr) {
        if (pool == MX_POOL_PINNED_STAGING) {
            cudaFreeHost(ptr);
        } else {
            cudaFree(ptr);
        }
        mx::detail::set_last_error("host allocation failed for mx_buf_t");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }

    buf->owner = ctx;
    buf->pool = pool;
    buf->size_bytes = aligned_bytes;
    buf->ptr = ptr;

    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        ctx->total_alloc_calls++;
        if (pool == MX_POOL_WEIGHT) {
            ctx->weight_current_bytes += aligned_bytes;
            if (ctx->weight_current_bytes > ctx->weight_peak_bytes) {
                ctx->weight_peak_bytes = ctx->weight_current_bytes;
            }
        } else if (pool == MX_POOL_ACTIVATION) {
            ctx->activation_current_bytes += aligned_bytes;
            if (ctx->activation_current_bytes > ctx->activation_peak_bytes) {
                ctx->activation_peak_bytes = ctx->activation_current_bytes;
            }
        } else {
            ctx->pinned_current_bytes += aligned_bytes;
            if (ctx->pinned_current_bytes > ctx->pinned_peak_bytes) {
                ctx->pinned_peak_bytes = ctx->pinned_current_bytes;
            }
        }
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

    if (buf->is_ipc_import) {
        mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ipc_close)");
        if (st == MX_STATUS_OK && buf->ptr != nullptr) {
            st = mx::detail::map_cuda_error(cudaIpcCloseMemHandle(buf->ptr), "cudaIpcCloseMemHandle");
        }
        delete buf;
        return st;
    }

    if (buf->is_view) {
        delete buf;
        return MX_STATUS_OK;
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }

    if (buf->ptr != nullptr) {
        if (buf->pool == MX_POOL_PINNED_STAGING) {
            st = mx::detail::map_cuda_error(cudaFreeHost(buf->ptr), "cudaFreeHost");
        } else {
            st = mx::detail::map_cuda_error(cudaFree(buf->ptr), "cudaFree");
        }
    }

    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        ctx->total_free_calls++;
        if (buf->pool == MX_POOL_WEIGHT) {
            ctx->weight_current_bytes -= buf->size_bytes;
        } else if (buf->pool == MX_POOL_ACTIVATION) {
            ctx->activation_current_bytes -= buf->size_bytes;
        } else {
            ctx->pinned_current_bytes -= buf->size_bytes;
        }
    }

    delete buf;
    return st;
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
    if (offset_bytes + size_bytes > parent->size_bytes) {
        mx::detail::set_last_error("slice exceeds parent buffer bounds");
        return MX_ERR_INVALID_ARGUMENT;
    }

    mx_buf_t* view = new (std::nothrow) mx_buf_t();
    if (view == nullptr) {
        mx::detail::set_last_error("host allocation failed for mx_buf_t view");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    view->owner = ctx;
    view->pool = parent->pool;
    view->size_bytes = size_bytes;
    view->ptr = static_cast<uint8_t*>(parent->ptr) + offset_bytes;
    view->is_view = true;
    *out_view = view;
    return MX_STATUS_OK;
}

// Audit H02: CUDA IPC zero-copy cross-process GPU memory handle export/import
MX_API mx_status mx_buf_export_ipc_handle(mx_ctx ctx, mx_buf buf, mx_ipc_mem_handle* out_handle) {
    mx::detail::set_last_error("");
    if (!ctx || !buf || !out_handle) return MX_ERR_INVALID_ARGUMENT;
    if (buf->owner != ctx || buf->pool == MX_POOL_PINNED_STAGING || buf->is_view || !buf->ptr) {
        mx::detail::set_last_error("mx_buf_export_ipc_handle requires a base device buffer belonging to ctx");
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ipc_export)");
    if (st != MX_STATUS_OK) return st;
    static_assert(sizeof(cudaIpcMemHandle_t) == sizeof(out_handle->bytes), "CUDA IPC handle size mismatch");
    cudaIpcMemHandle_t raw{};
    st = mx::detail::map_cuda_error(cudaIpcGetMemHandle(&raw, buf->ptr), "cudaIpcGetMemHandle");
    if (st != MX_STATUS_OK) return st;
    std::memcpy(out_handle->bytes, &raw, sizeof(raw));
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
    mx_buf_t* view = new (std::nothrow) mx_buf_t();
    if (!view) {
        cudaIpcCloseMemHandle(dev_ptr);
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    view->owner = ctx;
    view->pool = MX_POOL_ACTIVATION;
    view->size_bytes = size_bytes;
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
    if (dst_offset + bytes > dst_device->size_bytes) {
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
