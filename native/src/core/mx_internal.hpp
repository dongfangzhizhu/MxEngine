#pragma once

#include "mxengine/mx_abi.h"
#include "platform/mx_platform.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mx::detail {

void set_last_error(const char* msg) noexcept;
mx_status map_cuda_error(cudaError_t err, const char* context) noexcept;
mx_status map_cublas_error(cublasStatus_t err, const char* context) noexcept;

} // namespace mx::detail

struct mx_buf_t {
    mx_ctx_t* owner = nullptr;
    int32_t pool = MX_POOL_ACTIVATION;
    uint64_t size_bytes = 0;
    void* ptr = nullptr; // device ptr for WEIGHT/ACTIVATION, pinned host ptr for PINNED_STAGING
    bool is_view = false; // true for zero-copy slices created by mx_buf_slice (A-19)
    bool is_ipc_import = false; // true for CUDA IPC imported device views (H02)
};

struct mx_ctx_t {
    int32_t device_index = 0;
    int32_t compute_major = 0;
    int32_t compute_minor = 0;
    uint64_t vram_budget_bytes = 0;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t h2d_copy_stream = nullptr; // Dedicated async offload H2D stream (Audit H03)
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
