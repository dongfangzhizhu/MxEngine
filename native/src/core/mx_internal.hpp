#pragma once

#include "mxengine/mx_abi.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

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
};

struct mx_ctx_t {
    int32_t device_index = 0;
    uint64_t vram_budget_bytes = 0;
    cudaStream_t compute_stream = nullptr;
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

    ~mx_ctx_t() {
        if (cublas_lt != nullptr) {
            cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
        }
        if (compute_stream != nullptr) {
            cudaSetDevice(device_index);
            cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
    }
};
