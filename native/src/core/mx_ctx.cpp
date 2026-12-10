#include "mxengine/mx_abi.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <new>
#include <string>

namespace {

thread_local std::string g_last_error;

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

} // namespace

struct mx_ctx_t {
    int32_t device_index = 0;
    uint64_t vram_budget_bytes = 0;
    cudaStream_t compute_stream = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;

    ~mx_ctx_t() {
        // Best-effort RAII cleanup (K-13)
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

extern "C" {

MX_API uint32_t mx_abi_version(void) {
    return MX_ABI_VERSION;
}

MX_API const char* mx_last_error(void) {
    return g_last_error.c_str();
}

MX_API mx_status mx_device_query(int32_t device_index, mx_device_info* out_info) {
    set_last_error("");
    if (out_info == nullptr) {
        set_last_error("out_info is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    if (out_info->struct_size < sizeof(mx_device_info) || out_info->abi_version != MX_ABI_VERSION) {
        set_last_error("mx_device_info struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }

    int device_count = 0;
    mx_status st = map_cuda_error(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (st != MX_STATUS_OK) {
        return st;
    }
    if (device_index < 0 || device_index >= device_count) {
        set_last_error("device_index out of range");
        return MX_ERR_INVALID_ARGUMENT;
    }

    cudaDeviceProp prop{};
    st = map_cuda_error(cudaGetDeviceProperties(&prop, device_index), "cudaGetDeviceProperties");
    if (st != MX_STATUS_OK) {
        return st;
    }

    int driver_ver = 0;
    int runtime_ver = 0;
    st = map_cuda_error(cudaDriverGetVersion(&driver_ver), "cudaDriverGetVersion");
    if (st != MX_STATUS_OK) {
        return st;
    }
    st = map_cuda_error(cudaRuntimeGetVersion(&runtime_ver), "cudaRuntimeGetVersion");
    if (st != MX_STATUS_OK) {
        return st;
    }

    st = map_cuda_error(cudaSetDevice(device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    st = map_cuda_error(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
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

MX_API mx_status mx_ctx_create(const mx_ctx_options* options, mx_ctx* out_ctx) {
    set_last_error("");
    if (options == nullptr || out_ctx == nullptr) {
        set_last_error("options or out_ctx is null");
        return MX_ERR_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    if (options->struct_size < sizeof(mx_ctx_options) || options->abi_version != MX_ABI_VERSION) {
        set_last_error("mx_ctx_options struct_size or abi_version mismatch");
        return MX_ERR_ABI_MISMATCH;
    }

    mx_status st = map_cuda_error(cudaSetDevice(options->device_index), "cudaSetDevice");
    if (st != MX_STATUS_OK) {
        return st;
    }

    mx_ctx_t* ctx = new (std::nothrow) mx_ctx_t();
    if (ctx == nullptr) {
        set_last_error("host allocation failed for mx_ctx_t");
        return MX_ERR_RESOURCE_EXHAUSTED;
    }
    ctx->device_index = options->device_index;
    ctx->vram_budget_bytes = options->vram_budget_bytes;

    // Explicit non-blocking stream (C-09, K-11)
    st = map_cuda_error(
        cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags");
    if (st != MX_STATUS_OK) {
        delete ctx;
        return st;
    }

    cublasStatus_t cst = cublasLtCreate(&ctx->cublas_lt);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "cublasLtCreate failed: %d", static_cast<int>(cst));
        set_last_error(buf);
        delete ctx;
        return MX_ERR_INTERNAL_BUG;
    }

    *out_ctx = ctx;
    return MX_STATUS_OK;
}

MX_API mx_status mx_ctx_destroy(mx_ctx ctx) {
    set_last_error("");
    if (ctx == nullptr) {
        return MX_STATUS_OK;
    }
    delete ctx;
    return MX_STATUS_OK;
}

} // extern "C"
