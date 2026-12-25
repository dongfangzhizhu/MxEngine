cmake_minimum_required(VERSION 3.25)

option(MX_BUILD_LIBSODIUM_ONLY "Build only static mx_libsodium (for cross-architecture CI verification without CUDA)" OFF)

if(MX_BUILD_LIBSODIUM_ONLY)
  project(mxengine_native
    VERSION 0.1.0
    LANGUAGES C
  )
else()
  project(mxengine_native
    VERSION 0.1.0
    LANGUAGES C CXX CUDA
  )

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  # Configurable target GPU architectures (AGENTS.md §1.2, §12.1, Audit P1-06):
  # Defaults to multi-arch fatbin covering Ampere (80/86), Ada (89), and Hopper (90).
  set(MX_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "Target CUDA SM architectures (semicolon-separated)")
  set(CMAKE_CUDA_ARCHITECTURES "${MX_CUDA_ARCHITECTURES}")

  find_package(CUDAToolkit REQUIRED)
endif()

include(FetchContent)

# Audit P1-3 / AGENTS.md C-06: Offline-first dependency resolution.
# Automatically resolves pre-cached local source directories from MXENGINE_DEPS_CACHE_DIR (CMake var or env)
# or existing _deps caches before ever touching the network; MX_OFFLINE_BUILD=ON enforces strict zero-network configure.
option(MX_OFFLINE_BUILD "Disallow network downloads during CMake FetchContent (AGENTS.md C-06)" OFF)
set(MXENGINE_DEPS_CACHE_DIR "" CACHE PATH "Optional local cache directory containing pre-fetched libsodium/ and cutlass/ source trees")
if(NOT MXENGINE_DEPS_CACHE_DIR AND DEFINED ENV{MXENGINE_DEPS_CACHE_DIR})
  set(MXENGINE_DEPS_CACHE_DIR "$ENV{MXENGINE_DEPS_CACHE_DIR}")
endif()
if(DEFINED ENV{MXENGINE_OFFLINE} AND "$ENV{MXENGINE_OFFLINE}" STREQUAL "1")
  set(MX_OFFLINE_BUILD ON)
endif()

macro(mx_try_resolve_offline_dep DEP_NAME UPPER_NAME)
  if(NOT FETCHCONTENT_SOURCE_DIR_${UPPER_NAME})
    foreach(_cand
      "${MXENGINE_DEPS_CACHE_DIR}/${DEP_NAME}"
      "${MXENGINE_DEPS_CACHE_DIR}/${DEP_NAME}-src"
      "${CMAKE_BINARY_DIR}/_deps/${DEP_NAME}-src"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/${DEP_NAME}")
      if(_cand AND EXISTS "${_cand}")
        set(FETCHCONTENT_SOURCE_DIR_${UPPER_NAME} "${_cand}" CACHE PATH "Offline source dir for ${DEP_NAME}" FORCE)
        set(FETCHCONTENT_UPDATES_DISCONNECTED_${UPPER_NAME} ON)
        message(STATUS "[MxEngine Offline Cache] Using local ${DEP_NAME} at ${_cand}")
        break()
      endif()
    endforeach()
  endif()
  if(MX_OFFLINE_BUILD AND NOT FETCHCONTENT_SOURCE_DIR_${UPPER_NAME})
    message(FATAL_ERROR
      "MX_OFFLINE_BUILD=ON requires local '${DEP_NAME}' source tree. Set -DMXENGINE_DEPS_CACHE_DIR=<dir> or -DFETCHCONTENT_SOURCE_DIR_${UPPER_NAME}=<dir>.")
  endif()
endmacro()

if(MX_OFFLINE_BUILD)
  set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)
endif()

mx_try_resolve_offline_dep(libsodium LIBSODIUM)
if(NOT MX_BUILD_LIBSODIUM_ONLY)
  mx_try_resolve_offline_dep(cutlass CUTLASS)
endif()

# Audit P1-1: Fetch third-party dependencies via SHA256-pinned FetchContent (ZERO vendored 605K-line source trees in Git).
# Offline / CI cache builds may pass -DFETCHCONTENT_SOURCE_DIR_LIBSODIUM=<dir> and -DFETCHCONTENT_SOURCE_DIR_CUTLASS=<dir>.
set(MX_LIBSODIUM_URL "https://github.com/jedisct1/libsodium/releases/download/1.0.20-RELEASE/libsodium-1.0.20.tar.gz" CACHE STRING "libsodium 1.0.20 source archive URL")
set(MX_LIBSODIUM_SHA256 "ebb65ef6ca439333c2bb41a0c1990587288da07f6c7fd07cb3a18cc18d30ce19")

FetchContent_Declare(
  libsodium
  URL "${MX_LIBSODIUM_URL}"
  URL_HASH "SHA256=${MX_LIBSODIUM_SHA256}"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(libsodium)

set(MX_LIBSODIUM_SRC_ROOT "${libsodium_SOURCE_DIR}/src/libsodium")
if(NOT EXISTS "${MX_LIBSODIUM_SRC_ROOT}/include/sodium.h")
  set(MX_LIBSODIUM_SRC_ROOT "${libsodium_SOURCE_DIR}/src")
endif()

set(VERSION "1.0.20")
set(SODIUM_LIBRARY_VERSION_MAJOR 26)
set(SODIUM_LIBRARY_VERSION_MINOR 2)
set(SODIUM_LIBRARY_MINIMAL_DEF "")
if(EXISTS "${MX_LIBSODIUM_SRC_ROOT}/include/sodium/version.h.in")
  configure_file(
    "${MX_LIBSODIUM_SRC_ROOT}/include/sodium/version.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated_sodium/sodium/version.h"
    @ONLY
  )
endif()

# Audit P1-1: Architecture-aware SIMD flags (x86_64/AMD64 vs ARM64/aarch64) so Linux ARM64 (Jetson/GH200) compiles with zero errors!
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" MX_SYSTEM_PROCESSOR_LOWER)
if(MX_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64|i[3-6]86|x86)$")
  set(MX_TARGET_IS_X86 TRUE)
else()
  set(MX_TARGET_IS_X86 FALSE)
endif()

# Audit J04 & P1-1: Static libsodium 1.0.20 (ISC license, registered in docs/licenses/ledger.md)
# Zero runtime DLL loading, zero DLL hijacking, identical Ed25519 + ChaCha20-Poly1305 + AES-256-GCM on Windows x64, Linux x86_64, and Linux ARM64!
file(GLOB_RECURSE MX_LIBSODIUM_SOURCES CONFIGURE_DEPENDS
  "${MX_LIBSODIUM_SRC_ROOT}/*.c"
)
add_library(mx_libsodium STATIC ${MX_LIBSODIUM_SOURCES})
target_include_directories(mx_libsodium
  PUBLIC
    "${CMAKE_CURRENT_BINARY_DIR}/generated_sodium"
    "${CMAKE_CURRENT_BINARY_DIR}/generated_sodium/sodium"
    "${MX_LIBSODIUM_SRC_ROOT}/include"
    "${MX_LIBSODIUM_SRC_ROOT}/include/sodium"
)
target_compile_definitions(mx_libsodium
  PUBLIC
    SODIUM_STATIC=1
  PRIVATE
    CONFIGURED=1
    NATIVE_LITTLE_ENDIAN=1
    $<$<NOT:$<BOOL:${WIN32}>>:HAVE_PTHREAD=1>
)
if(MX_TARGET_IS_X86)
  target_compile_definitions(mx_libsodium PRIVATE
    HAVE_WMMINTRIN_H=1
    HAVE_EMMINTRIN_H=1
    HAVE_PMMINTRIN_H=1
    HAVE_TMMINTRIN_H=1
    HAVE_SMMINTRIN_H=1
    HAVE_AVXINTRIN_H=1
    $<$<NOT:$<BOOL:${WIN32}>>:HAVE_CPUID=1>
  )
  if(NOT WIN32)
    set_source_files_properties(
      "${MX_LIBSODIUM_SRC_ROOT}/sodium/runtime.c"
      PROPERTIES COMPILE_DEFINITIONS "HAVE_AVX_ASM=1"
    )
  endif()
  target_compile_options(mx_libsodium PRIVATE
    $<$<C_COMPILER_ID:MSVC>:/w>
    $<$<NOT:$<C_COMPILER_ID:MSVC>>:-w -maes -mpclmul -msse4.1 -mssse3 -mavx>
  )
else()
  # ARM64 / non-x86: portable constant-time C implementation, zero x86-only flags/intrinsics
  target_compile_options(mx_libsodium PRIVATE
    $<$<C_COMPILER_ID:MSVC>:/w>
    $<$<NOT:$<C_COMPILER_ID:MSVC>>:-w>
  )
endif()
set_target_properties(mx_libsodium PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_VISIBILITY_PRESET hidden
)

if(MX_BUILD_LIBSODIUM_ONLY)
  return()
endif()

# Audit P1-1: Header-only NVIDIA CUTLASS 3.6.0 (BSD-3-Clause) fetched via SHA256-pinned FetchContent (zero vendored source in Git)
set(MX_CUTLASS_URL "https://github.com/NVIDIA/cutlass/archive/refs/tags/v3.6.0.tar.gz" CACHE STRING "NVIDIA CUTLASS v3.6.0 source archive URL")
set(MX_CUTLASS_SHA256 "7576f3437b90d0de5923560ccecebaa1357e5d72f36c0a59ad77c959c9790010")

FetchContent_Declare(
  cutlass
  URL "${MX_CUTLASS_URL}"
  URL_HASH "SHA256=${MX_CUTLASS_SHA256}"
  SOURCE_SUBDIR include
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(cutlass)

add_library(mxengine_native SHARED
  src/core/mx_ctx.cpp
  src/core/mx_comm.cpp
  src/core/mx_secure_weights.cpp
  src/alloc/mx_alloc.cpp
  src/plan/mx_plan_core.cpp
  src/plan/mx_plan_execute.cpp
  src/plan/mx_plan_ops_core.cpp
  src/plan/mx_plan_ops_media.cpp
  src/plan/mx_plan_abi_v2.cpp
  src/plan/mx_plan_extensions.cpp
  src/platform/mx_platform.cpp
  src/kernels/norm/rmsnorm.cu
  src/kernels/act/situ.cu
  src/kernels/act/elementwise.cu
  src/kernels/act/primitive_ops.cu
  src/kernels/rope/rope4d.cu
  src/kernels/attn/sdpa.cu
  src/kernels/quant/convrot_int8.cu
  src/kernels/quant/fp8_gguf_ops.cu
  src/kernels/quant/fused_quant_gemm.cu
  src/kernels/vae/vae_ops.cu
  src/kernels/llm/qwen35_ops.cu
  src/kernels/llm/ace_ops.cu
  src/kernels/llm/ace_dit_ops.cu
  src/kernels/sampler/sampler_ops.cu
  src/kernels/media/video_audio_ops.cu
)

target_include_directories(mxengine_native
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(mxengine_native SYSTEM PRIVATE
  ${cutlass_SOURCE_DIR}/include
)

target_compile_definitions(mxengine_native
  PRIVATE
    MX_NATIVE_EXPORTS=1
)

# K-17: Retain -lineinfo in Release for ncu source correlation; NEVER enable global -use_fast_math
target_compile_options(mxengine_native PRIVATE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4 /WX /utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall -Wextra -Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>
)

target_link_libraries(mxengine_native PRIVATE
  mx_libsodium
  CUDA::cudart
  CUDA::cublasLt
  $<$<BOOL:${WIN32}>:bcrypt>
)

if(TARGET CUDA::nvtx3)
  target_link_libraries(mxengine_native PRIVATE CUDA::nvtx3)
elseif(TARGET CUDA::nvToolsExt)
  target_link_libraries(mxengine_native PRIVATE CUDA::nvToolsExt)
endif()

# Output predictable library name across platforms
set_target_properties(mxengine_native PROPERTIES
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

# Native smoke test (L-op / L0 self-check)
enable_testing()
add_executable(mxengine_native_smoke
  tests/smoke_test.cpp
)
target_link_libraries(mxengine_native_smoke PRIVATE mxengine_native CUDA::cudart)
# P0-3 residual: smoke test drives auxiliary CUDA streams directly against ctx buffer pointers.
target_include_directories(mxengine_native_smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)
add_test(NAME mxengine_native_smoke COMMAND mxengine_native_smoke)

add_executable(mxengine_dit_block_test
  tests/dit_block_test.cpp
)
target_link_libraries(mxengine_dit_block_test PRIVATE mxengine_native)
add_test(NAME mxengine_dit_block_test COMMAND mxengine_dit_block_test)

# Audit P1-2: L0 C ABI v2 typed op-family dispatch + negative-path contract test
add_executable(mxengine_abi_v2_test
  tests/abi_v2_test.cpp
)
target_link_libraries(mxengine_abi_v2_test PRIVATE mxengine_native)
add_test(NAME mxengine_abi_v2_test COMMAND mxengine_abi_v2_test)

# Audit P1-1: Reproducible FP8/W8A16 GEMM throughput & M=1 decode bandwidth benchmark
add_executable(mxengine_gemm_bench
  tests/gemm_bench.cpp
)
target_link_libraries(mxengine_gemm_bench PRIVATE mxengine_native)

# Audit P1-1: Reproducible 17-case randomized quantized GEMM numerical accuracy gate
add_executable(mxengine_quant_gemm_accuracy_test
  tests/quant_gemm_accuracy_test.cpp
)
target_link_libraries(mxengine_quant_gemm_accuracy_test PRIVATE mxengine_native)
add_test(NAME mxengine_quant_gemm_accuracy_test COMMAND mxengine_quant_gemm_accuracy_test)
