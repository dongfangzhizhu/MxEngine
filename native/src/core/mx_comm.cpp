#include "core/mx_internal.hpp"
#include "kernels/mx_kernels.hpp"

#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

// Minimal dynamic NCCL ABI declarations (zero link-time dependency, AGENTS.md C-04; Audit H03)
typedef struct ncclComm* ncclComm_t;
typedef int ncclResult_t;
constexpr int kNcclSuccess = 0;
constexpr int kNcclFloat32 = 7;
constexpr int kNcclSum = 0;

using FnNcclCommInitAll = ncclResult_t (*)(ncclComm_t* comms, int ndev, const int* devlist);
using FnNcclCommDestroy = ncclResult_t (*)(ncclComm_t comm);
using FnNcclAllReduce = ncclResult_t (*)(const void* sendbuff, void* recvbuff, size_t count, int datatype, int op, ncclComm_t comm, cudaStream_t stream);
using FnNcclGroupStart = ncclResult_t (*)();
using FnNcclGroupEnd = ncclResult_t (*)();

struct NcclRuntime {
    bool loaded = false;
    FnNcclCommInitAll comm_init_all = nullptr;
    FnNcclCommDestroy comm_destroy = nullptr;
    FnNcclAllReduce all_reduce = nullptr;
    FnNcclGroupStart group_start = nullptr;
    FnNcclGroupEnd group_end = nullptr;
};

const NcclRuntime& get_nccl_runtime() noexcept {
    static NcclRuntime rt = []() {
        NcclRuntime r{};
#if !defined(_WIN32)
        void* handle = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = dlopen("libnccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (handle) {
            r.comm_init_all = reinterpret_cast<FnNcclCommInitAll>(dlsym(handle, "ncclCommInitAll"));
            r.comm_destroy = reinterpret_cast<FnNcclCommDestroy>(dlsym(handle, "ncclCommDestroy"));
            r.all_reduce = reinterpret_cast<FnNcclAllReduce>(dlsym(handle, "ncclAllReduce"));
            r.group_start = reinterpret_cast<FnNcclGroupStart>(dlsym(handle, "ncclGroupStart"));
            r.group_end = reinterpret_cast<FnNcclGroupEnd>(dlsym(handle, "ncclGroupEnd"));
            r.loaded = (r.comm_init_all && r.comm_destroy && r.all_reduce && r.group_start && r.group_end);
        }
#endif
        return r;
    }();
    return rt;
}

// P0-3: Record a comm-owned auxiliary stream against the buffer's owning context storage so the async
// memory pool waits for in-flight comm work before recycling the allocation at mx_buf_free time.
// stream_device is the device that owns `stream` (comm streams live on a single rank's device; buffers
// read/written across P2P may be owned by a context on a different device). The stream's liveness token
// is shared with mx_comm_t so buffer release after mx_comm_destroy skips the destroyed handle without
// calling into libcudart (Linux CUDA 13 segfaults on destroyed stream handles).
void record_comm_stream_on_buf(mx_buf buf, cudaStream_t stream, int32_t stream_device,
                               const std::shared_ptr<mx_stream_liveness_t>& liveness) noexcept {
    if (buf == nullptr || buf->owner == nullptr || buf->storage == nullptr) return;
    (void)mx::detail::record_stream_on_storage(buf->owner, buf->storage, stream, stream_device, liveness);
}

} // namespace

struct mx_comm_t {
    std::vector<int32_t> device_indices;
    std::vector<cudaStream_t> streams;
    std::vector<std::shared_ptr<mx_stream_liveness_t>> stream_liveness;
    std::vector<ncclComm_t> nccl_comms;
    bool using_nccl = false;
    bool p2p_enabled = false;

    ~mx_comm_t() {
        const auto& nccl = get_nccl_runtime();
        if (using_nccl && nccl.comm_destroy) {
            for (ncclComm_t c : nccl_comms) {
                if (c) nccl.comm_destroy(c);
            }
        }
        for (size_t i = 0; i < streams.size(); ++i) {
            if (streams[i]) {
                cudaSetDevice(device_indices[i]);
                // P0-3: Drain in-flight comm work before destroying the stream. Buffers touched by a comm
                // stream keep a record_stream entry pointing at this handle; synchronizing here guarantees
                // that once the handle is destroyed (and stale records are skipped on free) no comm work
                // can still be pending on the buffer. Mark the liveness token dead before destroying the
                // handle so later mx_buf_free never passes a destroyed stream to libcudart.
                (void)cudaStreamSynchronize(streams[i]);
                if (i < stream_liveness.size() && stream_liveness[i]) {
                    stream_liveness[i]->alive.store(false, std::memory_order_release);
                }
                (void)cudaStreamDestroy(streams[i]);
            }
        }
    }
};

extern "C" {

MX_API mx_status mx_comm_create(int32_t num_devices, const int32_t* device_indices, mx_comm* out_comm) {
    mx::detail::set_last_error("");
    if (out_comm == nullptr || device_indices == nullptr || num_devices <= 0 || num_devices > 16) {
        mx::detail::set_last_error("mx_comm_create: invalid num_devices or null pointer");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_comm = nullptr;

    int total_gpus = 0;
    mx_status st = mx::detail::map_cuda_error(cudaGetDeviceCount(&total_gpus), "cudaGetDeviceCount");
    if (st != MX_STATUS_OK) return st;

    for (int32_t i = 0; i < num_devices; ++i) {
        if (device_indices[i] < 0 || device_indices[i] >= total_gpus) {
            mx::detail::set_last_error("mx_comm_create: device index out of range");
            return MX_ERR_INVALID_ARGUMENT;
        }
    }

    mx_comm_t* comm = new (std::nothrow) mx_comm_t();
    if (!comm) {
        mx::detail::set_last_error("mx_comm_create: out of host memory");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    comm->device_indices.assign(device_indices, device_indices + num_devices);
    comm->streams.resize(static_cast<size_t>(num_devices), nullptr);
    comm->stream_liveness.resize(static_cast<size_t>(num_devices));

    for (int32_t i = 0; i < num_devices; ++i) {
        st = mx::detail::map_cuda_error(cudaSetDevice(comm->device_indices[i]), "cudaSetDevice(comm)");
        if (st != MX_STATUS_OK) { delete comm; return st; }
        st = mx::detail::map_cuda_error(
            cudaStreamCreateWithFlags(&comm->streams[i], cudaStreamNonBlocking), "cudaStreamCreate(comm)");
        if (st != MX_STATUS_OK) { delete comm; return st; }
        comm->stream_liveness[i] = std::make_shared<mx_stream_liveness_t>();
    }

    // Enable hardware CUDA Peer-to-Peer across all distinct device pairs
    bool all_p2p = (num_devices > 1);
    for (int32_t i = 0; i < num_devices; ++i) {
        cudaSetDevice(comm->device_indices[i]);
        for (int32_t j = 0; j < num_devices; ++j) {
            if (comm->device_indices[i] == comm->device_indices[j]) continue;
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, comm->device_indices[i], comm->device_indices[j]) == cudaSuccess && can_access) {
                cudaError_t perr = cudaDeviceEnablePeerAccess(comm->device_indices[j], 0);
                if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
                    all_p2p = false;
                }
                if (perr == cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError(); // clear sticky benign status
                }
            } else {
                all_p2p = false;
            }
        }
    }
    comm->p2p_enabled = all_p2p;

    // On Linux with multi-GPU distinct devices, prefer NCCL when libnccl.so.2 is available
    bool distinct_devices = (num_devices > 1);
    for (int32_t i = 0; i < num_devices && distinct_devices; ++i) {
        for (int32_t j = i + 1; j < num_devices; ++j) {
            if (comm->device_indices[i] == comm->device_indices[j]) distinct_devices = false;
        }
    }
    const auto& nccl = get_nccl_runtime();
    if (distinct_devices && nccl.loaded) {
        comm->nccl_comms.resize(static_cast<size_t>(num_devices), nullptr);
        if (nccl.comm_init_all(comm->nccl_comms.data(), num_devices, comm->device_indices.data()) == kNcclSuccess) {
            comm->using_nccl = true;
        } else {
            comm->nccl_comms.clear();
        }
    }

    *out_comm = comm;
    return MX_STATUS_OK;
}

MX_API void mx_comm_destroy(mx_comm comm) {
    delete comm;
}

MX_API mx_status mx_comm_get_backend(mx_comm comm, char* out_name, uint32_t cap) {
    if (!comm || !out_name || cap == 0) return MX_ERR_INVALID_ARGUMENT;
    const char* name = comm->using_nccl ? "nccl" : (comm->p2p_enabled ? "cuda_p2p" : "cuda_peer_staged");
    std::snprintf(out_name, cap, "%s", name);
    return MX_STATUS_OK;
}

MX_API mx_status mx_comm_copy_peer_async(
    mx_comm comm,
    int32_t dst_rank,
    mx_buf dst_buf,
    int32_t src_rank,
    mx_buf src_buf,
    uint64_t bytes)
{
    mx::detail::set_last_error("");
    if (!comm || !dst_buf || !src_buf || bytes == 0 ||
        dst_rank < 0 || dst_rank >= static_cast<int32_t>(comm->device_indices.size()) ||
        src_rank < 0 || src_rank >= static_cast<int32_t>(comm->device_indices.size())) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (bytes > dst_buf->size_bytes || bytes > src_buf->size_bytes) return MX_ERR_INVALID_ARGUMENT;
    const int32_t dst_dev = comm->device_indices[dst_rank];
    const int32_t src_dev = comm->device_indices[src_rank];
    // P0-3: comm->streams[dst_rank] is a distinct stream from every ctx->compute_stream; record it on
    // both buffers (dst is written, src is read by the peer copy) before enqueuing the async copy.
    record_comm_stream_on_buf(dst_buf, comm->streams[dst_rank], dst_dev, comm->stream_liveness[dst_rank]);
    record_comm_stream_on_buf(src_buf, comm->streams[dst_rank], dst_dev, comm->stream_liveness[dst_rank]);
    cudaError_t err = cudaMemcpyPeerAsync(
        dst_buf->ptr, dst_dev,
        src_buf->ptr, src_dev,
        static_cast<size_t>(bytes),
        comm->streams[dst_rank]);
    return mx::detail::map_cuda_error(err, "cudaMemcpyPeerAsync");
}

MX_API mx_status mx_comm_all_reduce_f32(
    mx_comm comm,
    int32_t num_ranks,
    mx_buf* rank_bufs,
    int64_t count)
{
    mx::detail::set_last_error("");
    if (!comm || !rank_bufs || count <= 0 || num_ranks != static_cast<int32_t>(comm->device_indices.size())) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(float);
    for (int32_t r = 0; r < num_ranks; ++r) {
        if (!rank_bufs[r] || rank_bufs[r]->size_bytes < bytes) return MX_ERR_INVALID_ARGUMENT;
    }
    if (num_ranks == 1) return MX_STATUS_OK;

    // Fast path 1: real NCCL ncclAllReduce on Linux multi-GPU
    const auto& nccl = get_nccl_runtime();
    if (comm->using_nccl && nccl.loaded) {
        if (nccl.group_start() != kNcclSuccess) return MX_ERR_CUDA_RECOVERABLE;
        for (int32_t r = 0; r < num_ranks; ++r) {
            cudaSetDevice(comm->device_indices[r]);
            record_comm_stream_on_buf(rank_bufs[r], comm->streams[r], comm->device_indices[r], comm->stream_liveness[r]);
            if (nccl.all_reduce(
                    rank_bufs[r]->ptr, rank_bufs[r]->ptr,
                    static_cast<size_t>(count), kNcclFloat32, kNcclSum,
                    comm->nccl_comms[r], comm->streams[r]) != kNcclSuccess) {
                nccl.group_end();
                mx::detail::set_last_error("ncclAllReduce failed");
                return MX_ERR_CUDA_RECOVERABLE;
            }
        }
        if (nccl.group_end() != kNcclSuccess) return MX_ERR_CUDA_RECOVERABLE;
        for (int32_t r = 0; r < num_ranks; ++r) {
            cudaSetDevice(comm->device_indices[r]);
            mx_status st = mx::detail::map_cuda_error(cudaStreamSynchronize(comm->streams[r]), "ncclAllReduce sync");
            if (st != MX_STATUS_OK) return st;
        }
        return MX_STATUS_OK;
    }

    // Fast path 2: CUDA Peer-to-Peer reduce to rank 0 + P2P broadcast to ranks 1..N-1 (works on Windows & Linux!)
    const int32_t root_dev = comm->device_indices[0];
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(root_dev), "cudaSetDevice(root)");
    if (st != MX_STATUS_OK) return st;

    // P0-3: all reduce/broadcast peer copies and the add kernel run on comm->streams[0] (root device),
    // which is a distinct stream from the buffers' owner compute streams: record it on every rank buffer.
    for (int32_t r = 0; r < num_ranks; ++r) {
        record_comm_stream_on_buf(rank_bufs[r], comm->streams[0], root_dev, comm->stream_liveness[0]);
    }

    float* tmp_peer = nullptr;
    st = mx::detail::map_cuda_error(cudaMalloc(&tmp_peer, static_cast<size_t>(bytes)), "cudaMalloc(p2p_tmp)");
    if (st != MX_STATUS_OK) return st;

    for (int32_t r = 1; r < num_ranks; ++r) {
        st = mx::detail::map_cuda_error(
            cudaMemcpyPeerAsync(
                tmp_peer, root_dev,
                rank_bufs[r]->ptr, comm->device_indices[r],
                static_cast<size_t>(bytes), comm->streams[0]),
            "cudaMemcpyPeerAsync(reduce)");
        if (st != MX_STATUS_OK) { cudaFree(tmp_peer); return st; }

        st = mx::kernels::launch_add_inplace_f32(
            comm->streams[0],
            static_cast<float*>(rank_bufs[0]->ptr),
            tmp_peer,
            count);
        if (st != MX_STATUS_OK) { cudaFree(tmp_peer); return st; }
    }

    for (int32_t r = 1; r < num_ranks; ++r) {
        st = mx::detail::map_cuda_error(
            cudaMemcpyPeerAsync(
                rank_bufs[r]->ptr, comm->device_indices[r],
                rank_bufs[0]->ptr, root_dev,
                static_cast<size_t>(bytes), comm->streams[0]),
            "cudaMemcpyPeerAsync(bcast)");
        if (st != MX_STATUS_OK) { cudaFree(tmp_peer); return st; }
    }

    st = mx::detail::map_cuda_error(cudaStreamSynchronize(comm->streams[0]), "p2p_allreduce_sync");
    cudaFree(tmp_peer);
    return st;
}

struct mx_event_t {
    int32_t device_index = 0;
    cudaEvent_t event = nullptr;
};

MX_API mx_status mx_event_create(mx_ctx ctx, mx_event* out_event)
{
    mx::detail::set_last_error("");
    if (!ctx || !out_event) return MX_ERR_INVALID_ARGUMENT;
    *out_event = nullptr;
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(event_create)");
    if (st != MX_STATUS_OK) return st;
    cudaEvent_t ev = nullptr;
    st = mx::detail::map_cuda_error(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    if (st != MX_STATUS_OK) return st;
    auto* wrap = new (std::nothrow) mx_event_t();
    if (!wrap) {
        cudaEventDestroy(ev);
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    wrap->device_index = ctx->device_index;
    wrap->event = ev;
    *out_event = wrap;
    return MX_STATUS_OK;
}

MX_API mx_status mx_event_destroy(mx_ctx ctx, mx_event ev)
{
    if (!ev) return MX_STATUS_OK;
    int32_t dev = ctx ? ctx->device_index : ev->device_index;
    cudaSetDevice(dev);
    if (ev->event) cudaEventDestroy(ev->event);
    delete ev;
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_record_event(mx_ctx ctx, mx_event ev)
{
    mx::detail::set_last_error("");
    if (!ctx || !ev || !ev->event) return MX_ERR_INVALID_ARGUMENT;
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ctx_record_event)");
    if (st != MX_STATUS_OK) return st;
    return mx::detail::map_cuda_error(cudaEventRecord(ev->event, ctx->compute_stream), "cudaEventRecord(ctx)");
}

MX_API mx_status mx_ctx_wait_event(mx_ctx ctx, mx_event ev)
{
    mx::detail::set_last_error("");
    if (!ctx || !ev || !ev->event) return MX_ERR_INVALID_ARGUMENT;
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(ctx->device_index), "cudaSetDevice(ctx_wait_event)");
    if (st != MX_STATUS_OK) return st;
    return mx::detail::map_cuda_error(cudaStreamWaitEvent(ctx->compute_stream, ev->event, 0), "cudaStreamWaitEvent(ctx)");
}

MX_API mx_status mx_comm_record_event(mx_comm comm, int32_t rank, mx_event ev)
{
    mx::detail::set_last_error("");
    if (!comm || !ev || !ev->event || rank < 0 || rank >= static_cast<int32_t>(comm->device_indices.size())) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(comm->device_indices[rank]), "cudaSetDevice(comm_record_event)");
    if (st != MX_STATUS_OK) return st;
    return mx::detail::map_cuda_error(cudaEventRecord(ev->event, comm->streams[rank]), "cudaEventRecord(comm)");
}

MX_API mx_status mx_comm_wait_event(mx_comm comm, int32_t rank, mx_event ev)
{
    mx::detail::set_last_error("");
    if (!comm || !ev || !ev->event || rank < 0 || rank >= static_cast<int32_t>(comm->device_indices.size())) {
        return MX_ERR_INVALID_ARGUMENT;
    }
    mx_status st = mx::detail::map_cuda_error(cudaSetDevice(comm->device_indices[rank]), "cudaSetDevice(comm_wait_event)");
    if (st != MX_STATUS_OK) return st;
    return mx::detail::map_cuda_error(cudaStreamWaitEvent(comm->streams[rank], ev->event, 0), "cudaStreamWaitEvent(comm)");
}

} // extern "C"
