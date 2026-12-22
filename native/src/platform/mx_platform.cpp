// Platform-specific native helpers boundary (AGENTS.md C-23).
// All OS-specific syscalls (LoadLibrary/dlopen, CUDA driver lookup, etc.) live ONLY under native/src/platform/.

#include "platform/mx_platform.hpp"

#include <mutex>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace mx::platform {

uint32_t platform_layer_version() noexcept {
    return 2u;
}

void* dl_open(const char* path) noexcept {
    if (path == nullptr || path[0] == '\0') return nullptr;
#if defined(_WIN32)
    return static_cast<void*>(LoadLibraryA(path));
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

void* dl_sym(void* handle, const char* symbol_name) noexcept {
    if (handle == nullptr || symbol_name == nullptr) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), symbol_name));
#else
    return dlsym(handle, symbol_name);
#endif
}

void dl_close(void* handle) noexcept {
    if (handle == nullptr) return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

const CudaDriverApi& get_cuda_driver_api() noexcept {
    static CudaDriverApi api{};
    static std::once_flag once;
    std::call_once(once, []() noexcept {
#if defined(_WIN32)
        void* lib = dl_open("nvcuda.dll");
#else
        void* lib = dl_open("libcuda.so.1");
        if (lib == nullptr) lib = dl_open("libcuda.so");
#endif
        if (lib == nullptr) return;
        api.module_load_data_ex = reinterpret_cast<CudaDriverApi::FnModuleLoadDataEx>(dl_sym(lib, "cuModuleLoadDataEx"));
        api.module_get_function = reinterpret_cast<CudaDriverApi::FnModuleGetFunction>(dl_sym(lib, "cuModuleGetFunction"));
        api.module_unload = reinterpret_cast<CudaDriverApi::FnModuleUnload>(dl_sym(lib, "cuModuleUnload"));
        api.launch_kernel = reinterpret_cast<CudaDriverApi::FnLaunchKernel>(dl_sym(lib, "cuLaunchKernel"));
    });
    return api;
}

} // namespace mx::platform
