// Platform-specific native helpers boundary (AGENTS.md C-23).
// All OS-specific syscalls (mmap / CreateFileMapping, etc.) live under native/src/platform/.

#include <cstdint>

namespace mx::platform {

uint32_t platform_layer_version() noexcept {
    return 1u;
}

} // namespace mx::platform
