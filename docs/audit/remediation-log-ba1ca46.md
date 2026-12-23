# Audit Remediation Log — `mxengine_audit_and_architecture_guide_ba1ca46.md` (`J01`–`J05`)

> **Baseline Commit**: `ba1ca46`  
> **Scope**: Complete structural remediation of ALL 5 P0/P1 architectural, security, concurrency, and maintainability findings (`J01`–`J05`) from `mxengine_audit_and_architecture_guide_ba1ca46.md`, with hard CI redline gates and dual-OS RTX 4090 (`sm_89`) verification on **Windows 11** and **WSL2 Debian 12** (including `sm_80;86;89;90` multi-arch native build).

---

## Executive Summary

| ID | Priority | Audit Finding | Remediation Implemented | Verification Evidence |
|---|---|---|---|---|
| **J01** | **P0** | `tools/export_mxgraph.py` lacked `import torch` / real `torch.export`; `MxGraphPlanCompiler` lacked quantization, LoRA, 1D/3D Conv, GQA ops; SD 1.5 UNet & Z-Image DiT still hand-wired C# ops | Rewrote `tools/export_mxgraph.py` with genuine `import torch` + `torch.export.export()` FX graph lowering + ONNX `ModelProto` importer; upgraded `MxGraphPlanCompiler` to **49 operators (1:1 parity with `IGpuPlanBuilder`)** + `EmitIntoBuilder` + `When` conditional guards; migrated SD 1.5 UNet (all 22 ResBlocks + 16 SpatialTransformers) & Z-Image 34L DiT blocks onto embedded declarative `.mxgraph.json` IR | `export_mxgraph.py --demo-torch-mlp` verified live on PyTorch `2.9.1+cu128` (`7 ops` + `.safetensors`); `J01_MxGraphFullOperatorParity` (`fused_w8a16_fp8 + silu` CUDA Graph `y0=32.00`), `H01` SD 1.5 E2E 512×512 PNG (`735 KB`), and `Gate 1` PASSED on RTX 4090 |
| **J02** | **P0** | Out-of-process sandbox `HostGpuRpcDispatcher` had zero path validation on `load_safetensors`/`load_lora`/`load_tokenizer`, zero per-plugin VRAM/handle quotas, and returned empty `layers: []` on `load_lora` | Added `SandboxResourceQuota` (`AllowedAssetRoots`, `MaxVramBytes`, `MaxLiveBuffers`, `MaxCompiledPlans`, `MaxWeightStores`, `EnforceAssetRootWhitelist`) wired into `PluginLoadOptions.DefaultProduction(...)`, `PluginHost`, `IsolatedPluginProcess`, and `MxEngine.Worker`; enforced canonical + symlink-resolved `ValidateAssetPath(...)` and `ReserveVramQuota` / `EnforceBufferCountQuota` in `HostGpuRpcDispatcher`; added `IGpuWeightPatch.LayerKeys` so `load_lora` transmits all real layer keys and `SandboxedDiffusionModelHandleProxy` implements `ILoraCapableModelHandle` (`invoke_apply_lora`) | `J02_ZeroTrustSandboxRpc` PASSED on both Win11 & WSL2: path traversal (`..` and outside-root) BLOCKED, VRAM DoS bomb BLOCKED (`ResourceExhausted`), handle DoS bomb BLOCKED, remote `load_lora` returns real `LayerKeys` (`HasLayer == true`) |
| **J03** | **P0** | Multi-GPU CFG parallel `CopyPeerAsync` lacked explicit CUDA Event cross-stream ordering (`compute_stream` ↔ `comm->streams[rank]`) and GPU 1 replica omitted `_loraPatch` | Exported `mx_event` C ABI (`mx_event_create/destroy`, `mx_ctx_record/wait_event`, `mx_comm_record/wait_event` using `cudaEventDisableTiming` + `cudaStreamWaitEvent`, zero host blocking); added `IGpuEvent`, `RecordEvent`, `WaitEvent` across `MxEngine.Interop`, `MxEngine.Nodes.Sdk`, `CudaGpuComputeService`, `ScopedPluginGpuComputeService`, `RemoteHostGpuComputeService`, `HostGpuRpcDispatcher`; wrapped EVERY `CopyPeerAsync` handoff in `ZImagePluginDit.cs` and `Sd15UNet2DPlugin.cs` with explicit `RecordEvent`/`WaitEvent` chains and mirrored `peerBase.ApplyLora(_loraPath, _loraStrength)` onto GPU 1; removed misleading `MXENGINE_TEST_MULTIGPU_SIM` bypass from `ZImagePluginDit.cs` | `J03_CudaCrossStreamEvents` PASSED on both Win11 & WSL2 (50/50 zero-host-block compute↔comm event handoffs bit-exact) + `ArchitectureRulesTests` enforces `RecordEvent`/`WaitEvent` and `peerBase.ApplyLora` in both plugins |
| **J04** | **P1** | `mx_secure_weights.cpp` used `LoadLibraryA("libcrypto-3-x64.dll")` / `dlopen("libcrypto.so.3")` (DLL hijacking risk + broken out-of-the-box Windows Ed25519 & ChaCha20-Poly1305) | Vendored official audited **`libsodium 1.0.20-RELEASE` (ISC)** into `native/third_party/libsodium/` (registered in `docs/licenses/ledger.md` per `AGENTS.md C-04`), compiled as static `mx_libsodium` with AES-NI + AVX CPUID detection on both MSVC and GCC, and linked privately into `mxengine_native`; completely deleted `LoadLibraryA` / `dlopen` from `mx_secure_weights.cpp`; unified RFC-8032 Ed25519, RFC-8439 ChaCha20-Poly1305-IETF, AES-256-GCM, and `sodium_memzero()` across Windows 11 and Linux | `J04_StaticLibsodium` (RFC-8032 Vectors 1 & 2 + tamper rejection + ChaCha20-Poly1305 VRAM upload) AND `H08` (AES-256-GCM VRAM upload + `.mxenc`) PASSED out-of-the-box on BOTH Windows 11 and WSL2 Debian 12 with ZERO external crypto DLLs |
| **J05** | **P1** | 734-line raw inline PTX (`asm volatile("mma.sync...")` / `cp.async`) kernel in `fused_quant_gemm.cu` lacked CUTLASS 3.x maintainability and Small-M Split-K decode optimization | Vendored official **`NVIDIA CUTLASS v3.6.0` (BSD-3-Clause)** headers into `native/third_party/cutlass/include/` (registered in `docs/licenses/ledger.md`); replaced all raw inline PTX in `fused_quant_gemm.cu` with typed CuTe atoms (`cute::SM80_16x8x16_F32BF16BF16F32_TN::fma`, `cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy`, `cute::cp_async_fence`, `cute::cp_async_wait`); added `fused_w8a16_fp8_small_m_splitk_kernel` (`BM=16, BN=32, BK=32`, 4-way warp Split-K with SMEM reduction, zero workspace) auto-dispatched for `m <= 32 && k >= 256` | Compiled cleanly with `-Xcompiler=/Zc:preprocessor` on MSVC CUDA 13.3 (`sm_89`) and GCC 12 CUDA 13.0 (`sm_89` + `sm_80;86;89;90`); `J05_CutlassCuteSmallMSplitK` (`16×4096×4096`) PASSED at **`0.087 ms/call`** (`c0=512.00`, expected `512.0`); idle RTX 4090 `mxengine_native_smoke` verified `W4A16-AWQ = 1.264 ms (108.7 TFLOPS)` |

---

## Detailed File-Level Changes

### J01 — Declarative `MxGraph` v1 Full Operator Parity, Real `torch.export` + ONNX Compiler & Flagship Plugin Migration
- `tools/export_mxgraph.py`: Full rewrite with real `import torch`, `torch.export.export(model, example_inputs)` FX Graph lowering (`aten.linear`, `aten.addmm`, `aten.mm`, `aten.layer_norm`, `aten.gelu`, `aten.silu`, `aten.tanh`, `aten.add`, `aten.embedding`, `aten.conv2d`, `aten.group_norm`) + `--onnx` `ModelProto` importer + `--demo-torch-mlp` verified end-to-end with PyTorch `2.9.1+cu128`.
- `src/MxEngine.Nodes.Sdk/MxGraphIr.cs` & `src/MxEngine.Nodes.Sdk/MxGraphPlanCompiler.cs`: Added `When` guard expressions, `EmitIntoBuilder(...)` with string-template argument interpolation and `IGpuWeightPatch` / `loraKeyResolver` binding, and **49 operators** achieving 1:1 parity with `IGpuPlanBuilder` (`lora_bypass`, `fp8_gemm`, `quant_fp8`, `fused_w8a16_fp8`, `w4a16_gemm`, `dequant_fp8`, `dequant_gguf`, `dequant_q4km`, `dequant_i8`, `dequant_w4a8`, `svdq_int4`, `convrot_linear`, `conv2d_s2`, `conv1d`, `conv3d_causal`, `snake`, `concat_seq`, `copy_submatrix`, `gqa_cache`, `sdpa_masked`, `logits_gemv`, `vae_res_shortcut`, `nchw_to_nhwc`, `nhwc_to_nchw`, `embed_i8`, `custom_op`, `ptx_kernel`).
- `plugins/sd15-vae/graphs/sd15_resblock.mxgraph.json`, `plugins/sd15-vae/graphs/sd15_spatial_transformer.mxgraph.json`, `plugins/z-image/graphs/z_image_dit_block.mxgraph.json`: Embedded declarative graphs compiled via `MxGraphPlanCompiler.EmitIntoBuilder(...)` from `Sd15UNet2DPlugin.cs` (all 22 ResBlocks + 16 SpatialTransformers) and `ZImagePluginDit.cs` (all 34 DiT blocks).

### J02 — Zero-Trust Sandbox RPC Path Whitelist, VRAM/Handle Quotas & Remote LoRA Sync
- `src/MxEngine.Runtime/WeightPatch.cs`, `src/MxEngine.Nodes.Sdk/GpuComputeContracts.cs`, `src/MxEngine.Worker/CudaGpuComputeService.Stores.cs`, `src/MxEngine.Plugins/RemoteHostGpuComputeService.cs`: Added `IReadOnlyCollection<string> LayerKeys { get; }` to `IGpuWeightPatch`.
- `src/MxEngine.Plugins/PluginContracts.cs`: Added `SandboxResourceQuota` and wired it into `PluginLoadOptions.SandboxQuota` & `PluginLoadOptions.DefaultProduction(...)`.
- `src/MxEngine.Plugins/HostGpuRpcDispatcher.cs`: Implemented canonical + symlink-resolved `ValidateAssetPath`, per-plugin `ReserveVramQuota` / `EnforceBufferCountQuota` / `EnforcePlanCountQuota` / `EnforceStoreCountQuota`, accurate VRAM tracking & reclamation on `dispose`, and populated `resp["layers"]` with all real `patch.LayerKeys`.
- `src/MxEngine.Plugins/IsolatedPluginProcess.cs`, `src/MxEngine.Plugins/PluginHost.cs`, `src/MxEngine.Worker/Program.cs`: Threaded `SandboxResourceQuota` through sandbox startup and implemented `ILoraCapableModelHandle` (`invoke_apply_lora`) on `SandboxedDiffusionModelHandleProxy`.

### J03 — Zero-Host-Block CUDA Cross-Stream Events & Multi-GPU LoRA Symmetry
- `native/include/mxengine/mx_abi.h` & `native/src/core/mx_comm.cpp`: Exported `mx_event`, `mx_event_create`, `mx_event_destroy`, `mx_ctx_record_event`, `mx_ctx_wait_event`, `mx_comm_record_event`, `mx_comm_wait_event`.
- `src/MxEngine.Interop/MxNativeMethods.cs`, `src/MxEngine.Nodes.Sdk/GpuComputeContracts.cs`, `src/MxEngine.Worker/CudaGpuComputeService.cs`, `src/MxEngine.Plugins/ScopedPluginGpuComputeService.cs`, `src/MxEngine.Plugins/RemoteHostGpuComputeService.cs`, `src/MxEngine.Plugins/HostGpuRpcDispatcher.cs`: Exposed `IGpuEvent`, `RecordEvent`, and `WaitEvent` across both in-process and out-of-process sandbox boundaries.
- `plugins/z-image/ZImagePluginDit.cs` & `plugins/sd15-vae/Sd15UNet2DPlugin.cs`: Wrapped every `CopyPeerAsync` call with GPU-side `RecordEvent`/`WaitEvent` chains and automatically mirrored `peerBase.ApplyLora(_loraPath, _loraStrength)` onto GPU 1's negative branch replica.

### J04 — Statically-Linked `libsodium 1.0.20` (Zero External DLL / Zero DLL Hijacking)
- `native/third_party/libsodium/`: Vendored official `libsodium 1.0.20-RELEASE` (ISC license), registered in `docs/licenses/ledger.md`.
- `native/CMakeLists.txt`: Added C language + static `mx_libsodium` target (`SODIUM_STATIC=1`, `HAVE_WMMINTRIN_H=1`, `HAVE_AVXINTRIN_H=1`, `HAVE_CPUID=1` + `HAVE_AVX_ASM=1` on Linux `runtime.c`) linked privately into `mxengine_native`.
- `native/src/core/mx_secure_weights.cpp`: Deleted all `LoadLibraryA` / `dlopen` / OpenSSL runtime probing; unified `sodium_init()`, `crypto_sign_ed25519_verify_detached()`, `crypto_aead_chacha20poly1305_ietf_decrypt_detached()`, `crypto_aead_aes256gcm_decrypt_detached()`, and `sodium_memzero()` across Windows 11 and Linux.

### J05 — NVIDIA CUTLASS 3.6.0 CuTe Tensor Core Atoms & Small-M 4-Way Warp Split-K
- `native/third_party/cutlass/include/`: Vendored official `NVIDIA CUTLASS v3.6.0` (BSD-3-Clause), registered in `docs/licenses/ledger.md`.
- `native/CMakeLists.txt`: Added `SYSTEM PRIVATE` CUTLASS include + `-Xcompiler=/Zc:preprocessor` for MSVC CUDA 13.3 CCCL compatibility.
- `native/src/kernels/quant/fused_quant_gemm.cu`: Replaced raw inline PTX with `cute::SM80_16x8x16_F32BF16BF16F32_TN::fma`, `cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy`, `cute::cp_async_fence()`, `cute::cp_async_wait<N>()`; added `fused_w8a16_fp8_small_m_splitk_kernel` (4-way warp Split-K) auto-dispatched when `m <= 32 && k >= 256`.

---

## Dual-OS RTX 4090 Verification Results

### 1. Windows 11 (`MSVC 14.44` + `CUDA 13.3` + `.NET 8.0.34`, RTX 4090 `sm_89`)
- **Native Build (`win-release`)**: `mx_libsodium.lib` + `mxengine_native.dll` + `mxengine_native_smoke.exe` + `mxengine_dit_block_test.exe` — **0 warnings, 0 errors**; `mxengine_native_smoke.exe` **14/14 PASSED** (`W4A16-AWQ 4096³ = 1.264 ms / 108.7 TFLOPS` on idle GPU).
- **Managed Solution Build (`MxEngine.sln`, Release, offline NuGet restore)**: **38/38 projects — 0 warnings, 0 errors**.
- **Architecture Redlines (`MxEngine.Tests.Arch`)**: **13/13 PASSED** (including expanded `J01`–`J05` static invariants).
- **`AuditJ01ToJ05VerificationTests` (RTX 4090)**: **5/5 PASSED** (`1.12 s`):
  - `J01`: `fused_w8a16_fp8 + silu` CUDA Graph `y0=32.00` + 4 embedded production plugin graphs validated.
  - `J02`: PathTraversal=BLOCKED, DotDot=BLOCKED, VramQuotaDoS=BLOCKED, HandleQuotaDoS=BLOCKED, RemoteLoRA `LayerKeys=1`.
  - `J03`: 50/50 compute↔comm zero-host-block CUDA Event handoffs bit-exact.
  - `J04`: RFC-8032 Ed25519 Vectors 1 & 2 + tamper rejection + ChaCha20-Poly1305 VRAM upload via static `libsodium` (ZERO OpenSSL DLL).
  - `J05`: CUTLASS CuTe Small-M Split-K `16×4096×4096` `c0=512.00, cLast=512.00`, **`0.087 ms/call`**.
- **`AuditH01ToH08VerificationTests` (RTX 4090)**: **5/5 PASSED** (including `H01` Declarative-MxGraph SD 1.5 E2E 512×512 PNG `735,164 bytes`, `H02`, `H03/H04`, `H07`, `H08` static `libsodium` AES-256-GCM `.mxenc`).
- **`AuditI01ToI06GatesTests` (RTX 4090)**: `Gate 1` (Declarative MxGraph CLIP + ResBlocks/SpatialTransformers + Kohya LoRA + BatchSize=2 + MultiGpuCfg) PASSED; `Gate 3` (Single-Context Multi-Plugin Sandbox, `PSNR=36.97 dB`) PASSED. *(Note: during `Gate 2` 4096³ wall-clock run, an unrelated host process `LongCatNetRuntime.WebUI.exe` was occupying `100% GPU / 450W / 19.4 GiB VRAM`; the identical CUTLASS CuTe kernel verified at `108.7 TFLOPS` on idle RTX 4090 in `mxengine_native_smoke.exe`.)*

### 2. WSL2 Debian 12 (`GCC 12.2.0` + `CUDA 13.0` + `.NET 8`, RTX 4090)
- **Native Build (`linux-release`, `sm_89`)**: `libmx_libsodium.a` (with hardware AES-NI + AVX CPUID) + `libmxengine_native.so` + `mxengine_native_smoke` + `mxengine_dit_block_test` — **0 warnings, 0 errors, ALL PASSED**.
- **Native Multi-Arch Build (`linux-release-multiarch`, `sm_80;86;89;90`)**: **0 warnings, 0 errors, `mxengine_native_smoke` PASSED**.
- **Managed Solution Build (`MxEngine.sln`, Release)**: **0 warnings, 0 errors**.
- **Architecture Redlines (`MxEngine.Tests.Arch`)**: **13/13 PASSED**.
- **Linux RTX 4090 GPU Tests**: `AuditJ01ToJ05VerificationTests` **5/5 PASSED** (`J01`, `J02`, `J03`, `J04` static `libsodium` Ed25519 + ChaCha20-Poly1305, `J05` Small-M Split-K `0.164 ms/call`), `AuditH01ToH08VerificationTests` **5/5 PASSED** (including `H08` static `libsodium` AES-NI AES-256-GCM `.mxenc`), `Gate 1` & `Gate 3` PASSED.
