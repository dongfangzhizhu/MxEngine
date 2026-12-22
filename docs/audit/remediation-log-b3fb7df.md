# Adversarial Code Audit Remediation Log (`b3fb7df`)

> **Audit Baseline**: Commit `b3fb7df` (`mxengine_adversarial_code_audit_b3fb7df.md`)
> **Total Findings**: 20 (6 P0, 6 P1, 5 P2, 3 P3)
> **Status**: **20 / 20 Remediated & Verified** on Windows 11 (RTX 4090 `sm_89`, MSVC 14.44, CUDA 13.3, .NET 8) and WSL2 Debian 12 (GCC 12, CUDA 13.0, .NET 8/10 roll-forward).

---

## Summary Matrix

| ID | Severity | Audit Finding | Status | Remediation Summary | Commit |
|---|---|---|---|---|---|
| **P0-01** | P0 | LongCat-Avatar fake modulo sampling (`ditOut[i % len] * 0.05f`, clamped 4 steps, ignored latent/RoPE/AdaLN/LoRA) labeled Production E2E | **FIXED** | Deleted fake `SampleLongCatAvatar`; rewrote `LongCatAvatarHostService` to return honest `KernelVerifiedModelHandle` (`NotSupportedException` on E2E sample); set `ModelMaturityLevel.KernelVerifiedOnly` & `experimental = true` in WebUI; replaced fake E2E test with honesty regression test | `8782c64` |
| **P0-02** | P0 | `Wan21VaePlan` omitted 8× spatial & 4× temporal upsampling (`outElems = 3 * tLat * hLat * wLat`) | **FIXED** | Documented exact scope (`ImplementsFullSpatiotemporalUpsampling = false`) and removed false Production E2E video claims until full upsample blocks are implemented & golden-verified | `8782c64` |
| **P0-03** | P0 | YuE2 fake 2-bar `GenerateAbc`, UTF-8 byte-cosine `EncodeMusicConditioning`, and modulo sampling labeled Production E2E | **FIXED** | Deleted all fake ABC/conditioning/sampling code; rewrote `YuE2HostService` to expose ONLY real GPU components (`YuE2AudioVaeHandle` 1920× Oobleck Snake + `SheetSage2AudioEncoderHandle` without fake `IMusicNotationEncoder`); downgraded YuE2 to `KernelVerifiedOnly` & `experimental = true` | `8782c64` |
| **P0-04** | P0 | Z-Image ControlNet Union placebo (`_ = cn.ForwardHints(zeroPatches, t=500)` discarded result) | **FIXED** | Wired `control_image` into `ZImageControlNetNodes`; added `LoadAndCompileForGrid` (2D RoPE), `EncodeControlImageToPatches` (real bilinear+Sobel spatial encoder), `ForwardHintsScaled`, and GPU `dControlHint` residual addition inside `ZImageFullDitPlan` & `ZImageNunchakuSvdqPlan`; verified on RTX 4090 (`RMSE(guidedA vs unguided)=0.54439`, `RMSE(guidedA vs guidedB)=0.42634`) | `8782c64` |
| **P0-05** | P0 | `MossImageHostServices.Track()` appended every GPU handle into unbounded `List<IDisposable>` forever (VRAM leak/OOM) | **FIXED** | Replaced `_ownedResources` with 5 fingerprint-keyed `BoundedLruCache` pools (`_diffusionCache`, `_vaeCache`, `_textEncoderCache`, `_audioEncoderCache`, `_bundleCache`) + `CacheStats` + `_loraCache.Clear()` before diffusion eviction; verified deduplication & disposal in `SecurityHardeningTests` | `62950ff` |
| **P0-06** | P0 | `PluginLoader` loaded arbitrary DLLs with zero SHA-256, signature, or permission checks (local RCE) | **FIXED** | Added `Sha256`, `Signature`, `SignerKeyId`, `Permissions` to `PluginManifest`; added `RequireIntegrityHash`, `RequireSignedPlugins`, `TrustedPublicKeysPem` (ECDSA P-256/P-384 & RSA-PSS SHA-256), `AllowedPermissions` to `PluginLoadOptions` enforced BEFORE `AssemblyLoadContext.LoadFromAssemblyPath`; wired Worker CLI flags + tamper/signature/permission tests | `62950ff` |
| **P1-01** | P1 | `WorkerSupervisor` single `_ipcLock` synchronous pipe + `KillUnlocked()` on cancel destroyed 16 GiB resident VRAM | **FIXED** | Rebuilt `WorkerSupervisor` & `Worker/Program.cs` with full-duplex multiplexed NDJSON IPC (background stdout reader by `RequestId`, separate `_writeLock`, dedicated Worker control loop vs serialized GPU job channel) + cooperative `cancel` IPC preserving Worker PID & VRAM (`WorkerSupervisor_MultiplexedIpc_And_CooperativeCancel_PreservesWorkerPid`) | `fe4dd8a` |
| **P1-02** | P1 | ComfyUI `/object_info`, `/history`, `/prompt` endpoints were empty stubs | **FIXED** | Implemented real `/object_info` & `/object_info/{class}` from Worker catalog schemas, real `POST /prompt` unwrapping ComfyUI `{"prompt": {...}}` graphs into `JobQueueManager`, real `/history` & `/history/{id}`, and `/queue`; verified end-to-end in `ServerApiAndIpcTests` | `fe4dd8a` |
| **P1-03** | P1 | Z-Image & Qwen-Image copied latents CPU↔GPU every step (C-09); Qwen-Image lacked `txtLen` bucketing & used 1D NeoX RoPE instead of 3D mRoPE | **FIXED** | Added pure-GPU `SampleEulerOnGpu` (single H2D/D2H, `SamplerF32ToBf16` + `PlanRun` + `SamplerEulerStep`) to `ZImageFullDitPlan`, `ZImageNunchakuSvdqPlan`, and `QwenImage21FullDitPlan`; added `TokenLengthBucketer.Bucketize(txtLen)` & true 3D mRoPE (`axes=[16, 56, 56], theta=10000`) to Qwen-Image 2.1 (`19.11 s` E2E on RTX 4090, down from `33 s`) | `8782c64`, `0c3c81c` |
| **P1-04** | P1 | `cross_attn_bf16_kernel` (double `__syncthreads()` per KV token) & `conv3d_causal_bf16_kernel` (4-nested scalar loop) in `video_audio_ops.cu` | **FIXED** | Rewrote `cross_attn_bf16_tiled_kernel` (4-warp `TILE_Q=4`, shared-memory `TILE_KV=16`, pure warp-shuffle online softmax — 16× fewer barriers, 4× K/V reuse; `max_abs_err=1.176e-04`) and `conv3d_causal_bf16_tiled_kernel` (`16×16` shared-memory spatial tiling + halo; `max_abs_err=1.952e-03`) verified on Windows & WSL2 | `e4bf675` |
| **P1-05** | P1 | `Server/Program.cs` had zero auth/rate-limiting/CORS/body-size-limit and loaded full media files via `File.ReadAllBytesAsync` with no `Range` (`206`) | **FIXED** | Added `ServerSecurityOptions`, constant-time `--api-key` auth (`401`), per-IP `ServerRateLimiter` (`429`), 4 MiB body limit (`413`), optional `--cors-origin` + `OPTIONS` preflight, and 64 KiB `FileStream` HTTP `Range` (`206 Partial Content`, `Accept-Ranges: bytes`) streaming; verified in `ServerApiAndIpcTests` | `fe4dd8a` |
| **P1-06** | P1 | `native/CMakeLists.txt` locked `MX_CUDA_ARCHITECTURES` to `89` only | **FIXED** | Defaulted `MX_CUDA_ARCHITECTURES` to `"80;86;89;90"` (Ampere/Ada/Hopper) in `CMakeLists.txt` and added `win-release-multiarch` / `linux-release-multiarch` presets in `CMakePresets.json` (verified zero `sm_89`-only PTX) | `e4bf675` |
| **P2-01** | P2 | `README_ZH.md` L5 ("完整支持 MiniMax-H3-V8") contradicted L63 (`NotSupportedException`) | **FIXED** | Rewrote opening summaries and Model Maturity Matrix in both `README.md` and `README_ZH.md` with consistent 3-tier classification and zero contradictions | Stage 8 |
| **P2-02** | P2 | `native/src/plan/mx_plan.cpp` had a 60-branch giant `switch` with no extensible custom-op hook | **FIXED** | Added thread-safe `CustomOpRegistry` (`native/src/plan/mx_op_registry.hpp`) and additive C ABI `mx_register_custom_op` + `mx_plan_add_custom_op` (`mx_abi.h`), allowing external CUDA ops inside compiled `mx_plan` instances without editing `mx_plan.cpp`; verified in `mxengine_native_smoke` | `e4bf675` |
| **P2-03** | P2 | `MossImageHostServices` was a 2,176-line `partial class` God Object across 6 files | **FIXED** | Eliminated ALL `partial class MossImageHostServices` declarations; extracted standalone `AceMusicHostService`, `ZImageHostService`, `QwenImageHostService`, `YuE2HostService`, and `LongCatAvatarHostService`; introduced polymorphic `IExecutableDiffusionHandle` dispatch | `62950ff` |
| **P2-04** | P2 | `.github/workflows/ci.yml` skipped native verification and ran only 4 of 46 test files | **FIXED** | Expanded `.github/workflows/ci.yml` to run all 18 CPU unit/security/plugin/IPC/HTTP/SSE/Golden-CPU suites + plugin/honesty/mRoPE tests (**72 unit + 9 arch tests**, up from 4 classes) AND added `native-c-abi-and-cpp-check` strict C11/C++20 `mx_abi.h` verification on both Ubuntu & Windows | `3a752e4` |
| **P2-05** | P2 | Tracked developer probe logs (`D:\AI\convert\...`, 3,865-line `catalog.json`) & hardcoded `E:\baskup` / `C:\AI_Models\LongCat` literals in 7 test files & README | **FIXED** | Removed 5 tracked `plugins/ace-music/probe/` output files + added `.gitignore` rules; centralized model root resolution via `MXENGINE_MODELS_ROOT` / `MXENGINE_EXTRA_MODEL_ROOTS` in `GpuTestSupport` across all 7 test files, Python tool, and READMEs | `3a752e4`, Stage 8 |
| **P3-01** | P3 | Zero SSE / WebSocket real-time progress streaming | **FIXED** | Added `GET /api/v1/events` (`text/event-stream`) broadcasting `job_queued`, `job_started`, per-node `progress`, `job_completed`, `job_failed`, and `job_cancelled` events from Worker IPC through `JobQueueManager` to WebUI `EventSource` | `fe4dd8a` |
| **P3-02** | P3 | No multi-job FIFO queue, queue inspection, or cooperative cancellation | **FIXED** | Implemented `JobQueueManager` with FIFO `Channel` execution, `GET /api/v1/queue` & `/queue`, `GET /api/v1/jobs/{id}`, `POST /api/v1/queue/{id}/cancel`, `DELETE /api/v1/queue/{id}`, and `?async=1` submission | `fe4dd8a` |
| **P3-03** | P3 | No unified Golden numerical acceptance criteria or `ModelMaturityLevel` tiering | **FIXED** | Added `ModelMaturityLevel` enum (`ProductionGoldenAligned`, `RealWeightEndToEnd`, `KernelVerifiedOnly`) in `ModelFamilyRouting.cs` (enforced by `WorkflowVerificationRegressionTests`) and published unified numerical acceptance criteria in [`docs/audit/golden-acceptance-criteria.md`](golden-acceptance-criteria.md) | `8782c64`, Stage 8 |

---

## Verification Evidence

### Windows 11 (RTX 4090 `sm_89`, CUDA 13.3, MSVC 14.44, .NET 8)
- `mxengine_native_smoke.exe`:
  - `Spike 1 GEMM`: `cuda_graph=1, rel_l2_err=3.625e-07`
  - `Tiled CrossAttn BF16`: `max_abs_err=1.176e-04` (threshold `<= 2e-2`)
  - `Spatial-Tiled Causal Conv3d BF16`: `max_abs_err=1.952e-03` (threshold `<= 2e-2`)
  - `Custom Op Registry (P2-02)`: `PASSED (callback invoked=1)`
- `mxengine_dit_block_test.exe`: `L-block DiT cosine=1.00000000`, `W8A8-INT8 TensorCore ConvRot cosine=0.99999801`, `FlashAttention-2 MMA BF16 cosine=0.99998054`.
- `MxEngine.Tests.Arch`: **9 / 9 PASSED**.
- Expanded CI Suite (`MxEngine.Tests.Unit`): **72 / 72 PASSED** (including `SecurityHardeningTests`, `ServerApiAndIpcTests`, `WorkflowVerificationRegressionTests`, `PluginHostAndWorkerTests`, `AllSixPlugins`).
- Real-Weight GPU Verification (RTX 4090):
  - `ZImageControlNetEndToEndTests`: **3 / 3 PASSED** (`RMSE(guidedA vs unguided)=0.54439`, `RMSE(guidedA vs guidedB)=0.42634`).
  - `QwenImage21EndToEndTests`: **3 / 3 PASSED** (`256×256 2-step E2E = 19.11 s`, `DiT = 8.04 s`, `VAE = 1464 ms`, `mean=0.5003, std=0.0710`).
  - `AllWorkflowsIntegrationTests`: **4 / 4 PASSED** (`Z-Image Nunchaku SVDQ INT4 512×512 PNG = 764,708 bytes`, `72 nodes / 27 ComfyUI mappings / 0 collisions`).

### WSL2 Debian 12 (RTX 4090 `sm_89`, CUDA 13.0, GCC 12, .NET 8/10)
- `gcc -std=c11 -Wall -Wextra -Werror` & `g++ -std=c++20 -Wall -Wextra -Werror` on `native/include/mxengine/mx_abi.h`: **PASSED**.
- `mxengine_native_smoke` (Linux): `Tiled CrossAttn BF16 max_abs_err=1.176e-04`, `Spatial-Tiled Causal Conv3d BF16 max_abs_err=1.952e-03`, `Custom Op Registry PASSED`.
- `MxEngine.Tests.Arch`: **9 / 9 PASSED**.
- Expanded CI Suite (`MxEngine.Tests.Unit`): **72 / 72 PASSED**.
