cmake_minimum_required(VERSION 3.25)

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

# Audit J04: Static libsodium 1.0.20 (ISC license, registered in docs/licenses/ledger.md)
# Zero runtime DLL loading, zero DLL hijacking, 100% identical Ed25519 + ChaCha20-Poly1305 + AES-256-GCM on Windows & Linux!
file(GLOB_RECURSE MX_LIBSODIUM_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libsodium/src/*.c"
)
add_library(mx_libsodium STATIC ${MX_LIBSODIUM_SOURCES})
target_include_directories(mx_libsodium
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libsodium/src/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libsodium/src/include/sodium"
)
target_compile_definitions(mx_libsodium
  PUBLIC
    SODIUM_STATIC=1
  PRIVATE
    CONFIGURED=1
    NATIVE_LITTLE_ENDIAN=1
    HAVE_WMMINTRIN_H=1
    HAVE_EMMINTRIN_H=1
    HAVE_PMMINTRIN_H=1
    HAVE_TMMINTRIN_H=1
    HAVE_SMMINTRIN_H=1
    HAVE_AVXINTRIN_H=1
    $<$<NOT:$<BOOL:${WIN32}>>:HAVE_PTHREAD=1>
    $<$<NOT:$<BOOL:${WIN32}>>:HAVE_CPUID=1>
)
if(NOT WIN32)
  set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libsodium/src/sodium/runtime.c"
    PROPERTIES COMPILE_DEFINITIONS "HAVE_AVX_ASM=1"
  )
endif()
target_compile_options(mx_libsodium PRIVATE
  $<$<C_COMPILER_ID:MSVC>:/w>
  $<$<NOT:$<C_COMPILER_ID:MSVC>>:-w -maes -mpclmul -msse4.1 -mssse3 -mavx>
)
set_target_properties(mx_libsodium PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_VISIBILITY_PRESET hidden
)

add_library(mxengine_native SHARED
  src/core/mx_ctx.cpp
  src/core/mx_comm.cpp
  src/core/mx_secure_weights.cpp
  src/alloc/mx_alloc.cpp
  src/plan/mx_plan_core.cpp
  src/plan/mx_plan_execute.cpp
  src/plan/mx_plan_ops_core.cpp
  src/plan/mx_plan_ops_media.cpp
  src/plan/mx_plan_extensions.cpp
  src/platform/mx_platform.cpp
  src/kernels/norm/rmsnorm.cu
  src/kernels/act/situ.cu
  src/kernels/act/elementwise.cu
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
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass/include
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
target_link_libraries(mxengine_native_smoke PRIVATE mxengine_native)
add_test(NAME mxengine_native_smoke COMMAND mxengine_native_smoke)

add_executable(mxengine_dit_block_test
  tests/dit_block_test.cpp
)
target_link_libraries(mxengine_dit_block_test PRIVATE mxengine_native)
add_test(NAME mxengine_dit_block_test COMMAND mxengine_dit_block_test)
