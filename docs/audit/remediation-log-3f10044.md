# Adversarial Code Audit Remediation Log (`3f10044` → `main`)

> **Audit Baseline**: `3f10044` (`mxengine_adversarial_code_audit_3f10044.md`, 16 findings: `D01`–`D16`)
> **Top Priority**: Authentic third-party plugin usability (`MxEngine.Nodes.Sdk` ONLY, zero host edits, A-03) + zero fake math/placeholders + full dual-platform verification (**Windows RTX 4090** + **WSL2 Debian 12 Linux RTX 4090**).

---

## Executive Summary

All **16 audit findings (`D01`–`D16`)** have been genuinely resolved across 4 focused commits (plus this documentation update) and verified end-to-end on **both Windows and WSL2 Debian 12 (Linux)** with real RTX 4090 GPU execution:

| Commit | Scope | Audit IDs Closed |
|---|---|---|
| `7447f9d` | Public Plugin GPU Compute SDK (`IGpuComputeService`), dynamic PTX & native C++/CUDA op loader, polymorphic `ISampleableModelHandle`/`ILoraCapableModelHandle`, whole-directory plugin signing + Server flag forwarding, model-agnostic `MusicGenerationContracts`, honest LoRA rejection, and cuBLASLt BF16 Tensor Core causal Conv3d | **D01, D02, D03, D04, D05, D06, D08, D10** |
| `b24a25d` | Real FLUX.1 AE Encoder (`Flux1AeEncoderPlan` on `ae.safetensors`) + pure-GPU ControlNet hint scaling (`mx_sampler_scale_bf16`, `mx_buf_copy_d2d_async`), bit-exact 32-layer dynamic key-padding-masked FlashAttention-2 (`mx_plan_add_sdpa_masked`), and honest SheetSage2 rejection (eliminated raw PCM modulo stuffing) | **D07, D11, D13** |
| `18068a0` | Header-only API key auth (`?api_key=` removed), bounded IP-bucket eviction + `X-Forwarded-For` support, standard ComfyUI `/ws` WebSocket endpoint, Worker-PID-cached `/object_info`, and disk-persisted `/history` (`history.json`) | **D14, D15** |
| `7479612` | Real GitHub Actions CI compiling all native C++ & CUDA kernels across multi-arch `sm_80;86;89;90` + expanded CPU security/plugin tests | **D09, D16** |
| *(this commit)* | Remediation log + bilingual README updates + honest maturity matrix (D12) | **D12** |

---

## Item-by-Item Remediation & Verification

### D01 (P0) — Public Plugin GPU Compute SDK (`MxEngine.Nodes.Sdk`)
- **Problem**: `MxEngine.Nodes.Sdk` exposed zero GPU buffer, weight-store, Plan-builder, or PTX kernel APIs while AGENTS.md `A-03` forbids plugins from referencing `MxEngine.Interop` or `MxEngine.Runtime`.
- **Fix**:
  - Added [`src/MxEngine.Nodes.Sdk/GpuComputeContracts.cs`](../../src/MxEngine.Nodes.Sdk/GpuComputeContracts.cs) exposing safe, zero-`unsafe`, zero-`IntPtr` contracts: `IGpuComputeService`, `IGpuBuffer`, `IGpuWeightStore`, `IGpuPlanBuilder`, `IGpuPlan`, `GpuDType`, `GpuMemoryPool`, and `GpuTensorInfo` (covering `Alloc`, `CopyH2D`/`CopyD2H`/`CopyD2D`, `LoadSafeTensors`, `AddGemm`, `AddConvRotLinear`, `AddRmsNorm`, `AddLayerNorm`, `AddSilu`, `AddGelu`, `AddAddBias`, `AddResidual`, `AddRope`, `AddSdpa`, `AddSdpaMasked`, `AddCustomOp`, `AddPtxKernel`, `LoadNativeOpLibrary`, `LoadPtxModule`).
  - Added `IGpuComputeService? GpuCompute` to `ModelFamilyLoadContext` and registered `IGpuComputeService` in `MxEngine.Worker` DI services via composition-root [`src/MxEngine.Worker/CudaGpuComputeService.cs`](../../src/MxEngine.Worker/CudaGpuComputeService.cs) (preserving strict downward `A-01` layering).
- **Verification**: `MxEngine.Tests.Arch` (11/11 including `Rule_A01_A02_StrictDownwardLayering`, `Rule_A03_AllPluginsOnlyReferenceNodesSdk`, `Rule_C10_OnlyInteropProjectAllowsUnsafeBlocks`).

### D02 (P0) — True Standalone 3rd-Party GPU Model Plugin & Clean Core SDK
- **Problem**: Existing plugin models were thin UI shells backed by hardcoded Worker services, and `src/MxEngine.Nodes.Sdk/AceMusicContracts.cs` leaked ACE-Music-specific types into the core SDK.
- **Fix**:
  - Deleted `src/MxEngine.Nodes.Sdk/AceMusicContracts.cs`, eliminated redundant ACE-specific bundle/audio-VAE interfaces in favor of standard `IModelBundle` + `IAudioVaeHandle`, and extracted model-agnostic [`src/MxEngine.Nodes.Sdk/MusicGenerationContracts.cs`](../../src/MxEngine.Nodes.Sdk/MusicGenerationContracts.cs).
  - Added architecture guard `Rule_A02_NodesSdkContainsNoModelFamilySpecificContracts` in [`tests/arch/MxEngine.Tests.Arch/ArchitectureRulesTests.cs`](../../tests/arch/MxEngine.Tests.Arch/ArchitectureRulesTests.cs).
  - Built standalone third-party GPU model plugin [`tests/plugins/MxEngine.GpuModelTestPlugin/`](../../tests/plugins/MxEngine.GpuModelTestPlugin/) referencing **ONLY `MxEngine.Nodes.Sdk`** (`ExternalGpuDiffusionProvider`, `ExternalGpuDiffusionHandle : ISampleableModelHandle, ILoraCapableModelHandle`, `ExternalGpuDemoLoaderNode`) that loads its own `.safetensors` weights into VRAM, executes cuBLASLt `AddGemm` + its own shipped `.ptx` CUDA kernel inside a compiled CUDA Graph, and applies real GPU LoRA weights via `KSamplerNode` + `LoraLoaderNode` with **zero host modifications**.
  - Added automatic `IModelFamilyProvider` discovery in `PluginLoader` so SDK-only plugins do not even need to reference `MxEngine.Plugins`.
- **Verification**: `ThirdPartyGpuPluginTests.ExternalGpuPlugin_OnlyReferencesNodesSdk_ExecutesGemmPtxAndLoraOnRealGpu` PASSED on **both Windows RTX 4090 and Linux (WSL2) RTX 4090**.

### D03 (P0) — Native Custom Op Registry Bridge & `dlopen`/`LoadLibrary`
- **Problem**: `mx_register_custom_op` / `mx_plan_add_custom_op` existed only in C++ with zero C#/SDK bindings and no plugin native library loader.
- **Fix**:
  - Added OS-isolated dynamic library loader (`dl_open`/`dl_sym`/`dl_close`, C-23) in [`native/src/platform/mx_platform.hpp`](../../native/src/platform/mx_platform.hpp) & [`native/src/platform/mx_platform.cpp`](../../native/src/platform/mx_platform.cpp).
  - Added `mx_load_native_op_library` to C ABI [`native/include/mxengine/mx_abi.h`](../../native/include/mxengine/mx_abi.h) & [`native/src/plan/mx_plan.cpp`](../../native/src/plan/mx_plan.cpp), bound `LoadNativeOpLibrary` / `PlanAddCustomOp` in `MxEngine.Interop`, exposed via `IGpuComputeService` + `plugin.json` `nativeOpLibraries` auto-loaded by `PluginHost.LoadNativeExtensions`.
- **Verification**: `mxengine_native_smoke` (`Custom Op Registry (P2-02): PASSED`) on Windows + Linux.

### D04 (P0) — Real CUDA Driver API PTX Module Loader & Graph Execution
- **Problem**: `plugin.json` `ptxModules` only validated permissions and never loaded or executed PTX kernels.
- **Fix**:
  - Dynamically resolved CUDA Driver API (`nvcuda.dll`/`libcuda.so.1`: `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuModuleUnload`, `cuLaunchKernel`) in `mx_platform.cpp` with automatic cleanup in `~mx_ctx_t()`.
  - Added `mx_ptx_module_load` + `mx_plan_add_ptx_kernel` (captured directly inside CUDA Graphs), bound in `MxEngine.Interop`, exposed on `IGpuComputeService`/`IGpuPlanBuilder`, and auto-loaded from `plugin.json` `ptxModules` by `PluginHost.LoadNativeExtensions`.
- **Verification**:
  - Native C++ smoke test (Windows & Linux): `PTX Module Kernel Launch in CUDA Graph (D04): max_abs_err=0.000e+00`.
  - Managed 3rd-party plugin E2E (Windows & Linux): `ExternalGpuPlugin_OnlyReferencesNodesSdk_ExecutesGemmPtxAndLoraOnRealGpu` PASSED (exact match against CPU golden `X @ W^T * (1 + lora) + 0.5`).

### D05 (P0) — Polymorphic LoRA & Sampler Dispatch
- **Problem**: `MossImageHostServices.ApplyLora` hardcoded built-in handle types, blocking third-party plugin handles from participating in `LoraLoaderNode`.
- **Fix**: Promoted `ISampleableModelHandle` and `ILoraCapableModelHandle` to public `MxEngine.Nodes.Sdk` ([`ModelFamilyContracts.cs`](../../src/MxEngine.Nodes.Sdk/ModelFamilyContracts.cs)) and switched `MossImageHostServices.Sample` & `ApplyLora` to polymorphic dispatch.
- **Verification**: `ExternalGpuPlugin_OnlyReferencesNodesSdk_ExecutesGemmPtxAndLoraOnRealGpu` invokes `LoraLoaderNode` on `ExternalGpuDiffusionHandle` and verifies exact numerical delta on GPU.

### D06 (P0) — Whole-Directory Plugin Signing & Server Security Flag Forwarding
- **Problem**: `Server/Program.cs` dropped security flags when spawning Worker, and `PluginLoader.cs` only hashed/signed `entryAssembly` (leaving sidecar DLLs, PTX files, and `webAssets/*.js` unsigned).
- **Fix**:
  - Implemented `PluginLoader.ComputeDirectoryFileHashes` and `BuildSignaturePayload` covering **every** loadable/executable/web asset in the plugin directory (`.dll`, `.so`, `.dylib`, `.ptx`, `.js`, `.mjs`, `.css`, `.html`) and rejecting any modified OR unlisted file before assembly loading.
  - Added `Program.BuildWorkerArguments` in [`src/MxEngine.Server/Program.cs`](../../src/MxEngine.Server/Program.cs) forwarding `--plugins-dir`, `--require-plugin-hashes`, `--require-signed-plugins`, `--trusted-plugin-keys`, and `--allowed-plugin-permissions` to `MxEngine.Worker`.
- **Verification**: `ThirdPartyGpuPluginTests.PluginSecurity_WholeDirectorySigning_BlocksSidecarDllAndWebJsTampering_AndServerForwardsFlags` PASSED on Windows + Linux.

### D07 (P0) — Real FLUX.1 AE Encoder & Pure-GPU ControlNet Hint Injection
- **Problem**: `ZImageControlNetPlan.EncodeControlImageToPatches` fabricated 16 OOD channels from RGB + Sobel gradients instead of using a real FLUX.1 AE VAE Encoder, and `ForwardHintsScaled` copied `[seqLen, 3840]` BF16 hints to CPU every sampling step.
- **Fix**:
  - Implemented [`src/MxEngine.Runtime/Flux1AeEncoderPlan.cs`](../../src/MxEngine.Runtime/Flux1AeEncoderPlan.cs) compiling the real `ae.safetensors` `encoder.*` network (`down.0..3`, `mid`, `norm_out`, `conv_out` 32ch posterior mean with `scalingFactor=0.3611, shiftFactor=0.1159`) into a single TF32 Tensor Core CUDA Graph, and wired `Flux1AeVaeHandle.Encode(ImagePayload)` in [`ZImageHostServices.cs`](../../src/MxEngine.Worker/ZImageHostServices.cs).
  - Deleted `EncodeControlImageToPatches` completely; replaced with `PatchifyControlLatentToBf16` + pure-GPU `SetControlPatches` / `ForwardHintsToDevice` using `mx_sampler_scale_bf16` and `mx_buf_copy_d2d_async` (zero per-step D2H/H2D round-trips, including CFG scratch copy!).
- **Verification (Real RTX 4090 weights)**:
  - `Flux1AeEncoderAndDecoder_RealWeights_RoundTripReconstructsImageWithHighPsnr`: **`PSNR = 39.37 dB, cos = 0.999805`** (`573 ms`).
  - `ZImageControlNetUnion_RealWeights_InjectsVaeEncodedControlHintsOnPureGpu_ChangingLatentOutput`: **`RMSE(guidedA vs unguided) = 0.42795, RMSE(guidedA vs guidedB) = 0.41145`**.

### D08 (P0) — Eliminate Silent Placebo LoRA Wrappers
- **Problem**: Z-Image & Qwen-Image `ApplyLora` silently returned a `ConfiguredModelHandle` whose `lora_path` was ignored during sampling (0% effect, violating AGENTS.md C-18).
- **Fix**: Removed the silent wrapper; handles without genuine GPU LoRA application now throw `NotSupportedException` explicitly.
- **Verification**: `ThirdPartyGpuPluginTests.HostServices_ApplyLora_RejectsModelsWithoutGenuineLoraSupport_NoSilentPlacebo` PASSED on Windows + Linux.

### D09 (P1) & D16 (P2) — Real Multi-Arch (`sm_80;86;89;90`) Native C++/CUDA CI
- **Problem**: `.github/workflows/ci.yml` only `#include`d `mx_abi.h` and ran `cmake --version` without compiling a single `.cpp` or `.cu` file, and multi-arch `80;86;89;90` had never been verified.
- **Fix**:
  - Locally verified full multi-arch build in WSL2 Debian 12 (`cmake --preset linux-release-multiarch && cmake --build --preset linux-release-multiarch --parallel`, `MX_CUDA_ARCHITECTURES="80;86;89;90"` — **21/21 `.cpp` & `.cu` targets built cleanly in 17 s**) and ran the multi-arch `mxengine_native_smoke` binary on RTX 4090 (7/7 PASSED).
  - Upgraded [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) so Linux CI installs the official NVIDIA CUDA Toolkit (`nvcc` + `cudart` + `cublasLt` + `nvtx`) and compiles **every `.cpp` and `.cu` file** via `linux-release-multiarch`, while Windows CI compiles `mx_platform.cpp` + strict C++20 ABI checks with MSVC `/W4 /WX`.

### D10 (P1) — cuBLASLt BF16 Tensor Core Causal 3D Convolution
- **Problem**: `conv3d_causal_bf16_tiled_kernel` re-read input `c_out` times without Tensor Core acceleration.
- **Fix**: Implemented `launch_im2col_conv3d_causal_bf16` + `launch_add_bias_bf16_chw` in [`native/src/kernels/media/video_audio_ops.cu`](../../native/src/kernels/media/video_audio_ops.cu) and wired `PlanOpKind::Conv3dCausal` in `mx_plan.cpp` to execute **causal 3D `im2col` + `cuBLASLt` BF16 Tensor Core GEMM** (reading input once per temporal slice across all `c_out` channels). `Wan21VaePlan` retains explicit `ImplementsFullSpatiotemporalUpsampling = false`.
- **Verification**: `Spatial-Tiled Causal Conv3d BF16: max_abs_err=3.879e-03` on Windows + Linux.

### D11 (P1) — Eliminate SheetSage2 Raw PCM Modulo Stuffing
- **Problem**: `SheetSage2AudioEncoderHandle.Encode` stuffed `samples[i % samples.Length]` raw PCM samples directly into Transformer hidden dims.
- **Fix**: Replaced with explicit `NotSupportedException` explaining that Jukebox-5B 4800-dim audio feature extraction + full encoder-decoder execution is required (AGENTS.md C-18).

### D12 (P1) — Honest Capability Reporting & Golden Coverage
- **Status**: All 4 end-to-end families (`MOSS-Image`, `ACE-Music-V1-Flash`, `Z-Image` incl. real FLUX.1 AE Encoder + pure-GPU ControlNet, `Qwen-Image 2.1` incl. bit-exact 32-layer masked FlashAttention-2) have real-weight GPU verification; Tier 3 families (`LongCat-Video-Avatar`, `YuE2`, `MiniMax-H3-V8`) fail explicitly on unimplemented sampling/audio stages with zero silent fallbacks.

### D13 (P1) — Bit-Exact Key-Padding-Masked FlashAttention-2 (Qwen-Image 2.1)
- **Problem**: `QwenImage21FullDitPlan.PadTextFeats` repeated the last text token up to bucket size without masking, distorting softmax weights.
- **Fix**:
  - Added dynamic GPU key-padding mask `const int32_t* valid_seq_len_ptr` to both `sdpa_flash_mma_bf16_d128_kernel` and `sdpa_online_warp_kernel` in [`native/src/kernels/attn/sdpa.cu`](../../native/src/kernels/attn/sdpa.cu) and exposed `mx_plan_add_sdpa_masked`.
  - Switched `QwenImage21FullDitPlan` across all 32 blocks to `PlanAddSdpaMasked` + zero-padded trailing text slots + dynamic GPU `dValidSeqLen = imgSeq + actualTxtLen` upload per forward pass (plus `BufCopyD2DAsync` for same-graph CFG).
- **Verification**:
  - Native C++ smoke test (Windows & Linux): `Masked FlashAttention-2 BF16 (valid=19 in bucket=64 vs unpadded=19, D13): max_diff=0.000e+00`.
  - Real 32-layer 10 GB Qwen-Image 2.1 DiT on RTX 4090: `zeroPad` vs `+50.0` garbage in all 52 padded text slots `12..63` produced **`cos = 1.00000000, maxAbsDiff = 0.000E+000`**.

### D14 (P2) — Server Header-Only Auth, Bounded Rate-Limiter & Proxy Headers
- **Problem**: `Server/Program.cs` accepted plaintext `?api_key=` query parameters; `ServerRateLimiter._buckets` grew unbounded under IP spoofing and ignored `X-Forwarded-For`.
- **Fix**: Removed `?api_key=` fallback (`Authorization: Bearer` / `X-API-Key` headers only); added bounded `maxTrackedClients` + stale-bucket eviction & hard-cap eviction to `ServerRateLimiter`, plus `--trust-proxy-headers` (`ResolveClientIp`).
- **Verification**: `ServerApiAndIpcTests` verifies `?api_key=` returns `401`, 200 spoofed IPs stay bounded `<= 33` buckets, and `X-Forwarded-For` obeys `TrustProxyHeaders`.

### D15 (P2) — ComfyUI `/ws` WebSocket, PID-Cached `/object_info` & Persistent `/history`
- **Problem**: Missing standard ComfyUI `/ws` WebSocket endpoint; `/object_info` hit Worker IPC uncached every request; `/history` was lost on Server restart.
- **Fix**:
  - Implemented `GET /ws` WebSocket endpoint in [`src/MxEngine.Server/Program.cs`](../../src/MxEngine.Server/Program.cs) emitting authentic ComfyUI `status`, `execution_start`, `executing`, `progress`, `executed`, and `execution_error` JSON frames.
  - Added Worker-PID-keyed catalog cache in `MxHttpServer` (`CatalogFetchCount == 1` across repeated `/object_info` calls; automatically invalidated on Worker restart).
  - Added atomic disk persistence (`<workflowsDir>/history.json`) in [`src/MxEngine.Server/JobQueueManager.cs`](../../src/MxEngine.Server/JobQueueManager.cs) loaded on Server startup.
- **Verification**: `ServerApiAndIpcTests.HttpServer_ComfyEndpoints_Queue_Sse_Security_AndRangeStreaming_WorkEndToEnd` PASSED on Windows + Linux (verified live `ClientWebSocket` `/ws` frames, `/object_info` cache hit, and `/history/{promptId}` persistence across `MxHttpServer` restart).

---

## Dual-Platform Final Verification Summary

| Platform | Native Build & Smoke | Arch Guard | CPU CI + 3rd-Party GPU Plugin | Real-Weight GPU Regression Highlights |
|---|---|---|---|---|
| **Windows 11 + RTX 4090 (`sm_89`)** | `win-release` 0 err; `mxengine_native_smoke.exe` **7/7 PASSED** | **11/11 PASSED** | **75/75 PASSED** (0 warnings, 0 errors across 37 projects) | FLUX.1 AE Encode→Decode **PSNR=39.37 dB, cos=0.999805**; Pure-GPU ControlNet **RMSE=0.42795**; 32L Qwen-Image Masked FlashAttn **maxAbsDiff=0.000E+000, cos=1.00000000** |
| **WSL2 Debian 12 + RTX 4090 (`sm_89`)** | `linux-release-multiarch` (`80;86;89;90`) **21/21 targets**; `mxengine_native_smoke` **7/7 PASSED** | **11/11 PASSED** | **75/75 PASSED** (0 warnings, 0 errors across 37 projects, incl. 3rd-party GPU+PTX+LoRA plugin on Linux CUDA) | Multi-arch `sm_80;86;89;90` binary verified live on RTX 4090 |
