#include "core/mx_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

namespace {
thread_local std::string g_last_error;
} // namespace

namespace mx::detail {

void set_last_error(const char* msg) noexcept {
    try {
        g_last_error = msg ? msg : "";
    } catch (...) {
        // Never allow C++ exceptions to cross C ABI boundary (C-07)
    }
}

mx_status map_cuda_error(cudaError_t err, const char* context) noexcept {
    if (err == cudaSuccess) {
        return MX_STATUS_OK;
    }
    char buf[512];
    std::snprintf(
        buf, sizeof(buf), "%s: CUDA error %d (%s)",
        context, static_cast<int>(err), cudaGetErrorString(err));
    set_last_error(buf);

    switch (err) {
        case cudaErrorMemoryAllocation:
            return MX_ERR_RESOURCE_EXHAUSTED;
        case cudaErrorInvalidValue:
        case cudaErrorInvalidDevice:
            return MX_ERR_INVALID_ARGUMENT;
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorLaunchFailure:
        case cudaErrorECCUncorrectable:
            return MX_ERR_CUDA_STICKY;
        default:
            return MX_ERR_CUDA_RECOVERABLE;
    }
}

mx_status map_cublas_error(cublasStatus_t err, const char* context) noexcept {
    if (err == CUBLAS_STATUS_SUCCESS) {
        return MX_STATUS_OK;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: cuBLASLt error %d", context, static_cast<int>(err));
    set_last_error(buf);
    switch (err) {
        case CUBLAS_STATUS_INVALID_VALUE:
            return MX_ERR_INVALID_ARGUMENT;
        case CUBLAS_STATUS_NOT_SUPPORTED:
            return MX_ERR_UNSUPPORTED;
        case CUBLAS_STATUS_ALLOC_FAILED:
            return MX_ERR_RESOURCE_EXHAUSTED;
        default:
            return MX_ERR_CUDA_RECOVERABLE;
    }
}

mx_status record_stream_on_storage(mx_ctx_t* ctx, mx_storage_t* storage, cudaStream_t stream,
                                   int32_t stream_device_index,
                                   std::shared_ptr<mx_stream_liveness_t> liveness) noexcept {
    if (ctx == nullptr || storage == nullptr || stream == nullptr) return MX_ERR_INVALID_ARGUMENT;
    if (stream == ctx->compute_stream) return MX_STATUS_OK; // compute_stream is the release stream
    const int32_t stream_device = stream_device_index >= 0 ? stream_device_index : ctx->device_index;
    std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
    for (mx_recorded_stream_t& existing : storage->recorded_streams) {
        if (existing.stream == stream && existing.device_index == stream_device) {
            // P0-3: Bind the runtime-owned stream's liveness token if an earlier untracked entry exists.
            if (existing.liveness == nullptr && liveness != nullptr) existing.liveness = std::move(liveness);
            return MX_STATUS_OK;
        }
    }
    storage->recorded_streams.push_back(mx_recorded_stream_t{stream_device, stream, std::move(liveness)});
    return MX_STATUS_OK;
}

mx_status sync_recorded_streams(mx_ctx_t* ctx, mx_storage_t* storage) noexcept {
    if (ctx == nullptr || storage == nullptr) return MX_ERR_INVALID_ARGUMENT;
    std::vector<mx_recorded_stream_t> streams;
    {
        std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
        if (storage->recorded_streams.empty()) return MX_STATUS_OK;
        streams.swap(storage->recorded_streams);
    }
    // P0-3: Before cudaFreeAsync(base_ptr, compute_stream), ensure every auxiliary stream that
    // touched this storage has completed its work. Uses a reusable event + stream wait (no device sync).
    int32_t saved_device = -1;
    std::lock_guard<std::mutex> evLock(ctx->stream_sync_mutex);
    for (const mx_recorded_stream_t& rec : streams) {
        cudaStream_t s = rec.stream;
        if (s == nullptr || s == ctx->compute_stream) continue;
        // P0-3: Skip runtime-owned streams already destroyed by their owner (e.g. mx_comm_destroy).
        // Linux CUDA 13 segfaults on a destroyed stream handle instead of returning an error, so this
        // explicit token check must happen before any CUDA call.
        if (rec.liveness != nullptr && !rec.liveness->alive.load(std::memory_order_acquire)) continue;
        if (rec.device_index != ctx->device_index) {
            // Cross-device peer stream (e.g. mx_comm_copy_peer_async): ctx->release_sync_event is bound to
            // the owner context's device, so drain the foreign stream on its own device instead.
            if (saved_device < 0) {
                if (cudaGetDevice(&saved_device) != cudaSuccess) saved_device = ctx->device_index;
            }
            cudaError_t derr = cudaSetDevice(rec.device_index);
            if (derr != cudaSuccess) {
                (void)cudaSetDevice(ctx->device_index);
                return map_cuda_error(derr, "cudaSetDevice(record_stream)");
            }
            derr = cudaStreamSynchronize(s);
            if (derr != cudaSuccess) {
                (void)cudaSetDevice(ctx->device_index);
                return map_cuda_error(derr, "cudaStreamSynchronize(record_stream)");
            }
            continue;
        }
        cudaError_t err = cudaEventRecord(ctx->release_sync_event, s);
        if (err == cudaErrorInvalidResourceHandle) {
            // P0-3: Fallback for untracked caller-owned streams destroyed before release (Windows returns
            // this error; runtime-owned streams are skipped via the liveness token above on all platforms).
            (void)cudaGetLastError();
            continue;
        }
        if (err != cudaSuccess) {
            if (saved_device >= 0) (void)cudaSetDevice(saved_device);
            return map_cuda_error(err, "cudaEventRecord(record_stream)");
        }
        err = cudaStreamWaitEvent(ctx->compute_stream, ctx->release_sync_event, 0);
        if (err != cudaSuccess) {
            if (saved_device >= 0) (void)cudaSetDevice(saved_device);
            return map_cuda_error(err, "cudaStreamWaitEvent(record_stream)");
        }
    }
    if (saved_device >= 0) {
        (void)cudaSetDevice(saved_device);
    }
    return MX_STATUS_OK;
}

} // namespace mx::detail

extern "C" {

MX_API uint32_t mx_abi_version(void) {
    return MX_ABI_VERSION;
}

MX_API const char* mx_last_error(void) {
    return g_last_error.c_str();
}

MX_API mx_status mx_device_query(int32_t device_index, mx_device_info* out_info) {
    mx::detail::set_last_error("");
    if (out_info == nullptr) {
        mx::detail::set_last_error("out_info is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (out_info->struct_size < sizeof(mx_device_info) || out_info->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_device_info struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }

    int device_count = 0;
    mx_status st = mx::detail::map_cuda_error(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (st != MX_STATUS_OK) {
        return st;
    }
    if (device_index < 0 || device_index >= device_count) {
        mx::detail::set_last_error("device_index out of range");
        return MX_ERR_INVALID_ARGUMENT;
    }

    cudaDeviceProp prop{};
    st = mx::detail::map_cuda_error(cudaGetDeviceProperties(&prop, device_index), "cudaGetDeviceProperties");
    if (st != MX_STATUS_OK) {
        return st;
    }

    int driver_ver = 0;
    int runtime_ver = 0;
    st = mx::detail::map_cuda_error(cudaDriverGetVersion(&driver_ver), "cudaDriverGetVersion");
    if (st != MX_STATUS_OK) {
        return st;
    }
    st = mx::detail::map_cuda_error(cudaRuntimeGetVersion(&runtime_ver), "cudaRuntimeGetVersion");
    if (st != MX_STATUS_OK) {
        return st;
    }

    st = mx::detail::map_cuda_error(cudaSetDevice(device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    st = mx::detail::map_cuda_error(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    if (st != MX_STATUS_OK) {
        return st;
    }

    out_info->device_index = device_index;
    out_info->compute_major = prop.major;
    out_info->compute_minor = prop.minor;
    out_info->cuda_driver_version = driver_ver;
    out_info->cuda_runtime_version = runtime_ver;
    out_info->cublas_version = static_cast<int32_t>(cublasLtGetVersion());
    out_info->total_vram_bytes = static_cast<uint64_t>(total_bytes);
    out_info->free_vram_bytes = static_cast<uint64_t>(free_bytes);
    std::memset(out_info->device_name, 0, sizeof(out_info->device_name));
    const size_t name_len = std::strlen(prop.name);
    const size_t copy_len = name_len < (sizeof(out_info->device_name) - 1)
        ? name_len
        : (sizeof(out_info->device_name) - 1);
    std::memcpy(out_info->device_name, prop.name, copy_len);
    return MX_STATUS_OK;
}

/* Audit A-11: hardware capability query for dynamic kernel dispatch & graph compiler */
MX_API mx_status mx_query_device_caps(int32_t device_index, mx_device_caps* out_caps) {
    mx::detail::set_last_error("");
    if (out_caps == nullptr) {
        mx::detail::set_last_error("out_caps is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (out_caps->struct_size < sizeof(mx_device_caps) || out_caps->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_device_caps struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }
    int device_count = 0;
    mx_status st = mx::detail::map_cuda_error(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (st != MX_STATUS_OK) return st;
    if (device_index < 0 || device_index >= device_count) {
        mx::detail::set_last_error("device_index out of range");
        return MX_ERR_INVALID_ARGUMENT;
    }
    cudaDeviceProp prop{};
    st = mx::detail::map_cuda_error(cudaGetDeviceProperties(&prop, device_index), "cudaGetDeviceProperties");
    if (st != MX_STATUS_OK) return st;

    st = mx::detail::map_cuda_error(cudaSetDevice(device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) return st;
    size_t free_bytes = 0, total_bytes = 0;
    st = mx::detail::map_cuda_error(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    if (st != MX_STATUS_OK) return st;

    int mempool_supported = 0;
    (void)cudaDeviceGetAttribute(&mempool_supported, cudaDevAttrMemoryPoolsSupported, device_index);

    uint32_t caps = 0;
    const int sm = prop.major * 10 + prop.minor;
    if (sm >= 80 || prop.major >= 9) caps |= MX_CAP_TENSOR_CORE;
    if (sm >= 80 || prop.major >= 9) caps |= MX_CAP_BF16;
    if (sm >= 80 || prop.major >= 9) caps |= MX_CAP_FP8;
    if (sm >= 53) caps |= MX_CAP_FP16;
    if (mempool_supported != 0) caps |= MX_CAP_MEMPOOL;
    if (prop.unifiedAddressing != 0) caps |= MX_CAP_UVA;
    if (sm >= 70) caps |= MX_CAP_IPC;
    if (prop.major >= 8) caps |= MX_CAP_TF32;

    int memory_clock_khz = 0;
    (void)cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device_index);

    out_caps->device_index = device_index;
    out_caps->compute_major = prop.major;
    out_caps->compute_minor = prop.minor;
    out_caps->sm_count = prop.multiProcessorCount;
    out_caps->max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    out_caps->max_shared_memory_per_block = static_cast<int32_t>(prop.sharedMemPerBlock);
    out_caps->max_shared_memory_per_sm = static_cast<int32_t>(prop.sharedMemPerMultiprocessor);
    out_caps->l2_cache_size = static_cast<int32_t>(prop.l2CacheSize);
    out_caps->capability_flags = caps;
    out_caps->memory_clock_khz = memory_clock_khz;
    out_caps->memory_bus_width_bits = prop.memoryBusWidth;
    out_caps->memory_bandwidth_bytes_per_sec =
        static_cast<uint64_t>(memory_clock_khz) * 1000ULL *
        static_cast<uint64_t>(prop.memoryBusWidth) / 8ULL;
    out_caps->total_vram_bytes = static_cast<uint64_t>(total_bytes);
    out_caps->free_vram_bytes = static_cast<uint64_t>(free_bytes);
    std::memset(out_caps->reserved, 0, sizeof(out_caps->reserved));
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_create(const mx_ctx_options* options, mx_ctx* out_ctx) {
    mx::detail::set_last_error("");
    if (options == nullptr || out_ctx == nullptr) {
        mx::detail::set_last_error("options or out_ctx is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    if (options->struct_size < sizeof(mx_ctx_options) || options->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_ctx_options struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }

    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(options->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    st = mx::detail::map_cuda_error(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    if (st != MX_STATUS_OK) {
        return st;
    }

    mx_ctx_t* ctx = new (std::nothrow) mx_ctx_t();
    if (ctx == nullptr) {
        mx::detail::set_last_error("host allocation failed for mx_ctx_t");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    ctx->device_index = options->device_index;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, options->device_index) == cudaSuccess) {
        ctx->compute_major = prop.major;
        ctx->compute_minor = prop.minor;
    }
    // Default WDDM-safe budget: 90% of total VRAM if caller passes 0 (AGENTS.md A-23)
    ctx->vram_budget_bytes = options->vram_budget_bytes > 0
        ? options->vram_budget_bytes
        : static_cast<uint64_t>((total_bytes * 9ULL) / 10ULL);

    st = mx::detail::map_cuda_error(
        cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags(compute)");
    if (st != MX_STATUS_OK) {
        delete ctx;
        return st;
    }

    st = mx::detail::map_cuda_error(
        cudaStreamCreateWithFlags(&ctx->h2d_copy_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags(h2d_copy)");
    if (st != MX_STATUS_OK) {
        delete ctx;
        return st;
    }

    st = mx::detail::map_cuda_error(
        cudaEventCreateWithFlags(&ctx->h2d_done_event, cudaEventDisableTiming), "cudaEventCreate(h2d_done)");
    if (st != MX_STATUS_OK) { delete ctx; return st; }

    st = mx::detail::map_cuda_error(
        cudaEventCreateWithFlags(&ctx->compute_done_event, cudaEventDisableTiming), "cudaEventCreate(compute_done)");
    if (st != MX_STATUS_OK) { delete ctx; return st; }

    st = mx::detail::map_cuda_error(
        cudaEventCreateWithFlags(&ctx->release_sync_event, cudaEventDisableTiming), "cudaEventCreate(release_sync)");
    if (st != MX_STATUS_OK) { delete ctx; return st; }

    for (int i = 0; i < 2; ++i) {
        st = mx::detail::map_cuda_error(
            cudaEventCreateWithFlags(&ctx->h2d_slot_events[i], cudaEventDisableTiming), "cudaEventCreate(h2d_slot)");
        if (st != MX_STATUS_OK) { delete ctx; return st; }
    }

    cublasStatus_t cst = cublasLtCreate(&ctx->cublas_lt);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return mx::detail::map_cublas_error(cst, "cublasLtCreate");
    }

    // P0-3: Per-context CUDA stream-ordered memory pools with a budget-linked ReleaseThreshold.
    // UINT64_MAX pins every freed page in the pool forever, causing spurious OOM for cuBLASLt
    // workspace / NCCL / peer processes. Keep ~25% of the VRAM budget as a fast reuse cache and
    // return the remainder to the CUDA driver; mx_ctx_trim_pool / allocation failure can trim to 0.
    ctx->release_threshold_bytes = std::max<uint64_t>(64ULL * 1024ULL * 1024ULL, ctx->vram_budget_bytes / 4ULL);
    if (ctx->release_threshold_bytes > ctx->vram_budget_bytes) {
        ctx->release_threshold_bytes = ctx->vram_budget_bytes;
    }
    // P0-3: MX_POOL_WEIGHT uses a bounded stream-ordered host-side block cache instead of a
    // cudaMemPool: mx_buf_export_ipc_handle requires cudaMalloc-backed pointers (probing
    // cudaIpcGetMemHandle on mempool allocations poisons CUDA 13 / WDDM contexts). Freed weight
    // blocks are kept for reuse (no cudaFree/cudaMalloc on weight reload / LoRA swap) up to the
    // budget-linked cache cap, counted against the VRAM budget, evicted on pressure and trimmed by
    // mx_ctx_trim_pool / mx_ctx_destroy.
    ctx->weight_cache_cap_bytes = ctx->release_threshold_bytes;
    int mempool_supported = 0;
    if (cudaDeviceGetAttribute(&mempool_supported, cudaDevAttrMemoryPoolsSupported, options->device_index) == cudaSuccess &&
        mempool_supported != 0) {
        cudaMemPoolProps pool_props{};
        pool_props.allocType = cudaMemAllocationTypePinned;
        pool_props.handleTypes = cudaMemHandleTypeNone;
        pool_props.location.type = cudaMemLocationTypeDevice;
        pool_props.location.id = options->device_index;
        if (cudaMemPoolCreate(&ctx->activation_mempool, &pool_props) == cudaSuccess && ctx->activation_mempool != nullptr) {
            (void)cudaMemPoolSetAttribute(ctx->activation_mempool, cudaMemPoolAttrReleaseThreshold, &ctx->release_threshold_bytes);
            ctx->has_mempool = true;
        }
    }

    *out_ctx = ctx;
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_destroy(mx_ctx ctx) {
    mx::detail::set_last_error("");
    if (ctx == nullptr) {
        return MX_STATUS_OK;
    }
    delete ctx;
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_sync(mx_ctx ctx) {
    mx::detail::set_last_error("");
    if (ctx == nullptr) {
        mx::detail::set_last_error("ctx is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    return mx::detail::map_cuda_error(cudaStreamSynchronize(ctx->compute_stream), "cudaStreamSynchronize");
}

MX_API mx_status mx_ctx_mem_stats(mx_ctx ctx, mx_mem_stats* out_stats) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || out_stats == nullptr) {
        mx::detail::set_last_error("ctx or out_stats is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (out_stats->struct_size < sizeof(mx_mem_stats) || out_stats->abi_version != MX_ABI_VERSION) {
        mx::detail::set_last_error("mx_mem_stats struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }

    std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
    out_stats->vram_budget_bytes = ctx->vram_budget_bytes;
    out_stats->weight_current_bytes = ctx->weight_current_bytes;
    out_stats->weight_peak_bytes = ctx->weight_peak_bytes;
    out_stats->activation_current_bytes = ctx->activation_current_bytes;
    out_stats->activation_peak_bytes = ctx->activation_peak_bytes;
    out_stats->pinned_current_bytes = ctx->pinned_current_bytes;
    out_stats->pinned_peak_bytes = ctx->pinned_peak_bytes;
    out_stats->total_alloc_calls = ctx->total_alloc_calls;
    out_stats->total_free_calls = ctx->total_free_calls;
    return MX_STATUS_OK;
}

// Audit H03: Dual-stream zero-host-block async H2D prefetch using double-buffered pinned ring slots.
// Copies directly from mmap / host pointer into non-pageable pinned ring buffer -> cudaMemcpyAsync on h2d_copy_stream
// -> records GPU event h2d_done_event. NEVER calls cudaDeviceSynchronize or stalls compute_stream!
MX_API mx_status mx_ctx_prefetch_h2d_async(mx_ctx ctx, mx_buf dst_device, const void* src_host, uint64_t bytes) {
    mx::detail::set_last_error("");
    if (!ctx || !dst_device || !src_host || bytes == 0) return MX_ERR_INVALID_ARGUMENT;
    if (dst_device->owner != ctx || dst_device->pool == MX_POOL_PINNED_STAGING || bytes > dst_device->size_bytes) {
        return MX_ERR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(ctx->h2d_mutex);
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(prefetch)");
    if (st != MX_STATUS_OK) return st;

    // Lazily allocate 2 x 8 MiB double-buffered pinned ring slots (zero cost if offload unused)
    constexpr uint64_t kSlotBytes = 8ULL * 1024ULL * 1024ULL;
    if (ctx->h2d_pinned_ring[0] == nullptr) {
        for (int i = 0; i < 2; ++i) {
            st = mx::detail::map_cuda_error(
                cudaHostAlloc(&ctx->h2d_pinned_ring[i], static_cast<size_t>(kSlotBytes), cudaHostAllocDefault),
                "cudaHostAlloc(h2d_ring)");
            if (st != MX_STATUS_OK) return st;
        }
        ctx->h2d_ring_slot_bytes = kSlotBytes;
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src_host);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst_device->ptr);
    uint64_t off = 0;
    while (off < bytes) {
        const uint64_t chunk = (bytes - off < ctx->h2d_ring_slot_bytes) ? (bytes - off) : ctx->h2d_ring_slot_bytes;
        const uint32_t slot = ctx->h2d_ring_cursor & 1u;
        ctx->h2d_ring_cursor++;

        // Only synchronize the specific recycled ring slot (not compute_stream!)
        st = mx::detail::map_cuda_error(cudaEventSynchronize(ctx->h2d_slot_events[slot]), "cudaEventSynchronize(h2d_slot)");
        if (st != MX_STATUS_OK) return st;

        std::memcpy(ctx->h2d_pinned_ring[slot], src_bytes + off, static_cast<size_t>(chunk));
        // P0-3: Track the auxiliary H2D stream so cudaFreeAsync never recycles dst_device
        // before this asynchronous copy has completed.
        st = mx::detail::record_stream_on_storage(ctx, dst_device->storage, ctx->h2d_copy_stream);
        if (st != MX_STATUS_OK) return st;
        st = mx::detail::map_cuda_error(
            cudaMemcpyAsync(dst_bytes + off, ctx->h2d_pinned_ring[slot], static_cast<size_t>(chunk),
                            cudaMemcpyHostToDevice, ctx->h2d_copy_stream),
            "cudaMemcpyAsync(h2d_ring)");
        if (st != MX_STATUS_OK) return st;

        st = mx::detail::map_cuda_error(cudaEventRecord(ctx->h2d_slot_events[slot], ctx->h2d_copy_stream), "cudaEventRecord(h2d_slot)");
        if (st != MX_STATUS_OK) return st;

        off += chunk;
    }
    return mx::detail::map_cuda_error(cudaEventRecord(ctx->h2d_done_event, ctx->h2d_copy_stream), "cudaEventRecord(h2d_done)");
}

MX_API mx_status mx_ctx_compute_wait_h2d(mx_ctx ctx) {
    mx::detail::set_last_error("");
    if (!ctx) return MX_ERR_INVALID_ARGUMENT;
    return mx::detail::map_cuda_error(
        cudaStreamWaitEvent(ctx->compute_stream, ctx->h2d_done_event, 0),
        "cudaStreamWaitEvent(compute_wait_h2d)");
}

MX_API mx_status mx_ctx_h2d_wait_compute(mx_ctx ctx) {
    mx::detail::set_last_error("");
    if (!ctx) return MX_ERR_INVALID_ARGUMENT;
    mx_status st = mx::detail::map_cuda_error(
        cudaEventRecord(ctx->compute_done_event, ctx->compute_stream),
        "cudaEventRecord(compute_done)");
    if (st != MX_STATUS_OK) return st;
    return mx::detail::map_cuda_error(
        cudaStreamWaitEvent(ctx->h2d_copy_stream, ctx->compute_done_event, 0),
        "cudaStreamWaitEvent(h2d_wait_compute)");
}

MX_API mx_status mx_ctx_get_stream(mx_ctx ctx, int32_t stream_kind, void** out_stream) {
    mx::detail::set_last_error("");
    if (ctx == nullptr || out_stream == nullptr) return MX_ERR_INVALID_ARGUMENT;
    switch (stream_kind) {
        case MX_STREAM_COMPUTE:  *out_stream = ctx->compute_stream; break;
        case MX_STREAM_H2D_COPY: *out_stream = ctx->h2d_copy_stream; break;
        default:
            mx::detail::set_last_error("unknown MX stream kind");
            return MX_ERR_INVALID_ARGUMENT;
    }
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_trim_pool(mx_ctx ctx, uint64_t min_keep_bytes) {
    mx::detail::set_last_error("");
    if (ctx == nullptr) return MX_ERR_INVALID_ARGUMENT;
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(trim)");
    if (st != MX_STATUS_OK) return st;
    // cudaMemPoolTrimTo is a stream-ordered operation: synchronize compute_stream first so all
    // cudaFreeAsync calls are visible before reclaiming idle pages back to the CUDA driver.
    st = mx::detail::map_cuda_error(cudaStreamSynchronize(ctx->compute_stream), "cudaStreamSynchronize(trim)");
    if (st != MX_STATUS_OK) return st;
    if (ctx->activation_mempool != nullptr) {
        st = mx::detail::map_cuda_error(cudaMemPoolTrimTo(ctx->activation_mempool, static_cast<size_t>(min_keep_bytes)), "cudaMemPoolTrimTo(activation)");
        if (st != MX_STATUS_OK) return st;
    }
    // P0-3: trim idle cached weight blocks (cudaFree) down to the caller-provided retention budget.
    return mx::detail::trim_weight_cache(ctx, min_keep_bytes);
}

} // extern "C"
