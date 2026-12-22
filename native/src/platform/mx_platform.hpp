#pragma once

#include <cstdint>

namespace mx::platform {

uint32_t platform_layer_version() noexcept;

/// OS-isolated dynamic library loading (AGENTS.md C-23, Audit D03/D04).
void* dl_open(const char* path) noexcept;
void* dl_sym(void* handle, const char* symbol_name) noexcept;
void dl_close(void* handle) noexcept;

/// Minimal dynamic CUDA Driver API surface for PTX module loading & kernel launch
/// loaded at runtime from nvcuda.dll / libcuda.so.1 without extra link dependencies (Audit D04).
struct CudaDriverApi {
    using CuResult = int32_t;
    using CuModule = void*;
    using CuFunction = void*;
    using CuStream = void*;

    using FnModuleLoadDataEx = CuResult (*)(CuModule* module, const void* image, unsigned int numOptions, void* options, void** optionValues);
    using FnModuleGetFunction = CuResult (*)(CuFunction* hfunc, CuModule hmod, const char* name);
    using FnModuleUnload = CuResult (*)(CuModule hmod);
    using FnLaunchKernel = CuResult (*)(
        CuFunction f,
        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
        unsigned int sharedMemBytes, CuStream hStream,
        void** kernelParams, void** extra);

    FnModuleLoadDataEx module_load_data_ex = nullptr;
    FnModuleGetFunction module_get_function = nullptr;
    FnModuleUnload module_unload = nullptr;
    FnLaunchKernel launch_kernel = nullptr;

    bool is_ready() const noexcept {
        return module_load_data_ex != nullptr &&
               module_get_function != nullptr &&
               module_unload != nullptr &&
               launch_kernel != nullptr;
    }
};

const CudaDriverApi& get_cuda_driver_api() noexcept;

} // namespace mx::platform
