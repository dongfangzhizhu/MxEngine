#include "mxengine/mx_abi.h"

#include <cstdio>
#include <cstring>

int main() {
    if (mx_abi_version() != MX_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch: got %u expected %u\n",
                     mx_abi_version(), MX_ABI_VERSION);
        return 1;
    }

    mx_device_info info{};
    info.struct_size = sizeof(mx_device_info);
    info.abi_version = MX_ABI_VERSION;

    mx_status st = mx_device_query(0, &info);
    if (st != MX_STATUS_OK) {
        std::fprintf(stderr, "mx_device_query(0) failed: %d (%s)\n",
                     static_cast<int>(st), mx_last_error());
        return 2;
    }

    std::printf("Device 0: %s (sm_%d%d), VRAM=%llu MiB, CUDA runtime=%d, cuBLASLt=%d\n",
                info.device_name,
                info.compute_major,
                info.compute_minor,
                static_cast<unsigned long long>(info.total_vram_bytes / (1024ULL * 1024ULL)),
                info.cuda_runtime_version,
                info.cublas_version);

    mx_ctx_options opts{};
    opts.struct_size = sizeof(mx_ctx_options);
    opts.abi_version = MX_ABI_VERSION;
    opts.device_index = 0;

    mx_ctx ctx = nullptr;
    st = mx_ctx_create(&opts, &ctx);
    if (st != MX_STATUS_OK || ctx == nullptr) {
        std::fprintf(stderr, "mx_ctx_create failed: %d (%s)\n",
                     static_cast<int>(st), mx_last_error());
        return 3;
    }

    st = mx_ctx_destroy(ctx);
    if (st != MX_STATUS_OK) {
        std::fprintf(stderr, "mx_ctx_destroy failed: %d (%s)\n",
                     static_cast<int>(st), mx_last_error());
        return 4;
    }

    return 0;
}
