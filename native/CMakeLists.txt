cmake_minimum_required(VERSION 3.25)

project(mxengine_native
  VERSION 0.1.0
  LANGUAGES CXX CUDA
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
)

target_link_libraries(mxengine_native PRIVATE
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
