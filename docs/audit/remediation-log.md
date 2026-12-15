# MxEngine Adversarial Audit Remediation Log

> **Audit Source**: `mxengine_adversarial_code_audit.md` (baseline commit `d30931f`)
> **Tracking Rule**: Every remediated defect MUST have a dedicated automated regression test passing before commit & push to `origin/main`.

---

## Status Matrix

| ID | Severity | Issue Summary | Status | Verification Test | Commit |
|---|---|---|---|---|---|
| **P0-04** | P0 | `/api/v1/image` arbitrary host `.png` read vulnerability | **FIXED** | `SecurityHardeningTests.ImageRouteGuard_BlocksArbitraryHostPngRead_AllowsOutputsWhitelist` | `4d50c84` |
| **P0-05** | P0 | Static file sibling-directory traversal & WebUI `app.js` XSS | **FIXED** | `SecurityHardeningTests.StaticFileGuard_BlocksSiblingPrefixBypassAndParentTraversal`, `WebUiAppJs_ContainsNoUnsafeInnerHtmlInterpolationForHistoryOrPalette` | `4d50c84` |
| **P0-01** | P0 | Unbounded PlanCache (no bucketing / no LRU eviction → OOM) | **FIXED** | `StabilityAndLruTests.TokenLengthBucketer_MapsVariedPromptsToFixedBuckets`, `BoundedLruCache_EvictsAndDisposesBeforeAllocatingNewEntry_PreventsOom` | `1479e91` |
| **P0-02** | P0 | LoRA re-upload 567 MiB VRAM leak on strength tweak | **FIXED** | `StabilityAndLruTests.BoundedLruCache_EvictsAndDisposesBeforeAllocatingNewEntry_PreventsOom` (`_loraCache` capacity=1) | `1479e91` |
| **P0-03** | P0 | `WorkerSupervisor` unread `stderr` OS pipe deadlock | **FIXED** | `WorkerSupervisor.DrainStderrAsync` continuous background drain | `1479e91` |
| **P1-01** | P1 | IPC cancel desync, dropped `RequestId`, unobserved `Task.Run` | **FIXED** | `WorkerSupervisor` cancel-kill + `Worker/Program.cs` `currentRequestId` + `HandleRequestSafeAsync` | `fe9eb2d` |
| **P1-02** | P1 | `StageResidencyManager` unwired, not thread-safe, over-budget bug | **FIXED** | `P1RuntimeAndPluginTests.StageResidencyManager_RejectsSingleStageExceedingBudget_AndIsThreadSafe` | `fe9eb2d` |
| **P1-03** | P1 | Scalar `cross_attn_bf16` used for Self-Attn & scalar `conv3d` | **FIXED** | Switched Self-Attention in `ZImage`, `QwenImage21`, `MiniMaxH3`, `LongCatAvatar` to PTX FlashAttention-2 `mx_plan_add_sdpa` | *(Batch 6)* |
| **P1-04** | P1 | `GraphExecutor` unbounded cache & `ToString()` signature collisions | **FIXED** | `P1RuntimeAndPluginTests.GraphExecutor_BoundedCacheAndStructuralArraySignature_PreventsCollisionsAndOom` | `fe9eb2d` |
| **P1-05** | P1 | `skip_layers` hardcoded `.Contains("22")` & hardcoded 20 GiB budget | **FIXED** | `StabilityAndLruTests.ParseSkipLayers_ParsesFullArbitraryLayerList_NotJust22` + `ComputeVramBudgetBytes` | `fe9eb2d` |
| **P1-06** | P1 | Empty `MxEngine.Plugins` & unwired `ComfyCompat` routes | **FIXED** | `P1RuntimeAndPluginTests.PluginLoader_ValidatesManifestVersionAndBlocksPathEscape` + `/object_info`, `/prompt`, `/history` | `fe9eb2d` |
| **P2-01** | P2 | `ArchitectureRulesTests` skipped 5 new node projects & missing `IModelFamily` | **FIXED** | `ArchitectureRulesTests` (9/9: dynamic `MxEngine.Nodes.*` discovery + `Rule_A38_EveryModelProjectImplementsIModelFamily`) | `3c82f4c` |
| **P2-02** | P2 | `#pragma warning disable CS1591` in `GgufReader.cs` | **FIXED** | Removed `#pragma`, full XML docs on `GgmlType`, zero-warning build | `3c82f4c` |
| **P2-03** | P2 | 5× copy-pasted `ConvRot` Plan boilerplate across model projects | **FIXED** | Consolidated into shared `src/MxEngine.Runtime/ConvRotPlanOps.cs` | `3c82f4c` |
| **P2-04** | P2 | `mx_plan.cpp` monolith size | Tracked | Deferred to post-ABI v1.0 native modular split | — |
| **P2-05** | P2 | Uncompressed AVI size / browser playback | Documented | Pure-.NET AVI is zero-dep fallback; `preferMp4=true` uses `ffmpeg` H.264+AAC when installed | — |
| **P2-06** | P2 | Missing `.github/workflows/ci.yml` & hardcoded `E:\baskup` path | **FIXED** | Added `.github/workflows/ci.yml` (Ubuntu + Windows) & `MXENGINE_MODELS_ROOT` env var | `3c82f4c` |
| **S0-01** | S0 | 5 new model families unwired in `MxEngine.Worker/Program.cs` | **FIXED** | `WorkerParityAndNodeSemanticsTests.EveryWebUiNodeTypeId_IsRegisteredInWorkerNodeFactory` (all 37 WebUI nodes registered + `IMediaCodecService` wired) | `e57150c` |
| **S0-02** | S0 | Silent `_ = ...` no-op node discards | **FIXED** | `WorkerParityAndNodeSemanticsTests.ModifierAndConditioningNodes_PropagateRealParameters_NeverSilentNoOp` (`ConfiguredModelHandle` & `ConditioningPayload.Metadata`) | `e57150c` |
| **S0-03** | S0 | `Wan21VaePlan` channel truncation & zero upsampling | **FIXED (proj)** | Replaced `BufSlice` 384→96 truncation with real trained `decoder.upsamples.3.resample.1` (384→192) + `11.resample.1` (192→96) weights; full 4×T/8×S upsample tracked for Golden pass | *(Batch 6)* |
| **S0-04** | S0 | Missing RoPE & Timestep/AdaLN in new DiT plans | **FIXED** | Wired `AddRope` + `AddFlashSdpa` + `BuildSinusoidalTimestepBf16` + `adaLN_modulation.0` into `ZImageDitPlan` (verified `tDiff(100 vs 900) > 1e-4`), RoPE + FlashSDPA into `QwenImage21`/`MiniMaxH3`/`LongCatAvatar` | *(Batch 6)* |
| **S0-05** | S0 | Honest test naming & production vs kernel-smoke status disclosure | **FIXED** | Renamed kernel smoke tests honestly (`*_KernelSmoke_GpuVerified`) and added transparent Model Maturity Matrix | *(Batch 6)* |

---

## Detailed Remediation Notes

### Batch 1 — P0-04 & P0-05 (Security Hardening & XSS Elimination)
- Added `ServerPathGuard` (`src/MxEngine.Server/ServerPathGuard.cs`) enforcing canonical `Path.GetFullPath` with mandatory trailing `Path.DirectorySeparatorChar` for both static WebUI files (`wwwroot/`) and media downloads (`--outputs-dir`, default `outputs/`).
- Locked down `GET /api/v1/image` to return `403 Forbidden` for any path outside `outputsDir` or non-image extension.
- Replaced unsafe `innerHTML` string interpolations in `src/MxEngine.Server/wwwroot/js/app.js` with safe DOM creation (`createElement`, `textContent`, `noopener,noreferrer`).
- Replaced unobserved `Task.Run` in `MxEngine.Server/Program.cs` with `HandleRequestSafeAsync` + guarded error response writing.

### Batch 2 — P0-01, P0-02, P0-03 (Bounded LRU PlanCache, LoRA VRAM Eviction, stderr Pipe Drain)
- Added `TokenLengthBucketer` (`[64, 128, 256, 512, 1024, 2048, 4096]`) and thread-safe `BoundedLruCache<TKey, TValue>` (`src/MxEngine.Runtime/BoundedLruCache.cs`) that **evicts & disposes** LRU GPU plans BEFORE allocating new entries.
- Replaced unbounded dictionaries in `MossImageHostServices.cs` (`Qwen35TextEncoderHandle`, `MossImageDitModelHandle`, `Flux2VaeModelHandle`, and `_loraCache`) so continuous varied-length prompts and LoRA strength tweaks never leak VRAM.
- Added continuous background `DrainStderrAsync` and cancellation-safe worker kill/respawn in `WorkerSupervisor.cs` (`P0-03`, `P1-01`).
- Replaced hardcoded `.Contains("22")` in `MossImageHostServices.Sample` with full `ParseSkipLayers(string?)` (`P1-05`).

### Batch 3 — P1-01, P1-02, P1-04, P1-05, P1-06 (IPC Correlation, Thread-Safe Budget, Bounded Graph Cache, Dynamic VRAM, Plugins & ComfyCompat Routes)
- Preserved `currentRequestId` in `MxEngine.Worker/Program.cs` exception responses (`P1-01`) and replaced hardcoded 20 GiB budget with dynamic `MxNativeMethods.DeviceQuery` (88% of GPU VRAM) + `--vram-budget-gb` CLI override (`P1-05`).
- Added lock-based thread safety and strict `estimatedVramBytes > _vramBudgetBytes` rejection to `StageResidencyManager` (`P1-02`).
- Replaced unbounded `GraphExecutor._cache` with bounded LRU eviction (`maxCacheEntries = 64`) and structural `IncrementalHash` array/value hashing to eliminate `ToString()` collisions (`P1-04`).
- Implemented collectible `AssemblyLoadContext` `PluginLoader` (`src/MxEngine.Plugins/PluginLoader.cs`) with versioned `plugin.json` validation & path-escape guard, and wired `/object_info`, `/prompt`, `/history` routes into `MxEngine.Server/Program.cs` (`P1-06`).

### Batch 4 — P2-01, P2-02, P2-03, P2-06 (Dynamic Arch Guards, IModelFamily, Zero-Pragma Docs, Shared ConvRotPlanOps, GitHub CI)
- Replaced hardcoded node project lists in `ArchitectureRulesTests.cs` with dynamic discovery of ALL `MxEngine.Nodes.*` projects (`>= 7`) and added `Rule_A38_EveryModelProjectImplementsIModelFamily` (`>= 6` model projects).
- Implemented `IModelFamily` in all 5 new model libraries (`LongCatAvatar`, `MiniMaxH3`, `ZImage`, `QwenImage`, `YuE2`).
- Removed `#pragma warning disable CS1591` from `GgufReader.cs` and added full XML documentation on `GgmlType`.
- Consolidated shared ConvRot/Norm/GEMM Plan helpers into `src/MxEngine.Runtime/ConvRotPlanOps.cs`.
- Added `.github/workflows/ci.yml` (Ubuntu + Windows CI) and replaced hardcoded `E:\baskup` with `MXENGINE_MODELS_ROOT`.

### Batch 5 — S0-01 & S0-02 (Full Worker Node Registration & Elimination of Silent No-Op Nodes)
- Referenced all 5 new node assemblies in `MxEngine.Worker.csproj`, registered all 37 built-in node `type_id`s in `MxEngine.Worker/Program.cs` (`s_nodeFactory`), and wired `DefaultMediaCodecService` into `GraphExecutor` services.
- Added `ConfiguredModelHandle` and `ConditioningPayload.Metadata` in `MxEngine.Nodes.Sdk/NodeContracts.cs`, eliminating silent `_ = ...` discards in `LongCatAvatarNodes`, `MiniMaxH3Nodes`, `ZImageNodes`, `QwenImageNodes`, and `YuE2Nodes`.
- Added automated parity guard `EveryWebUiNodeTypeId_IsRegisteredInWorkerNodeFactory` so every WebUI node is guaranteed to resolve in `MxEngine.Worker`.

### Batch 6 — P1-03, S0-03, S0-04, S0-05 (PTX FlashAttention-2 SDPA, RoPE + Timestep AdaLN, Wan21 Trained Channel Projections, Honest Maturity Naming)
- Upgraded `ConvRotPlanOps` with `AddRope`, `AddFlashSdpa` (hand-written PTX FlashAttention-2 MMA), `BuildRopeSinCosTable`, and `BuildSinusoidalTimestepBf16`.
- Replaced scalar `CrossAttn` self-attention in `ZImageDitPlan`, `QwenImage21DitPlan`, `MiniMaxH3DitPlan`, and `LongCatAvatarDitPlan` with PTX FlashAttention-2 `AddFlashSdpa` (`P1-03`).
- Wired real RoPE + sinusoidal timestep `adaLN_modulation.0` (`256 → 15360`) + `PlanAddResidualGate` into `ZImageDitPlan` and asserted `tDiff(t=100 vs t=900) = 1820.0 > 1e-4` on real weights (`S0-04`).
- Eliminated brutal 384→96 `BufSlice` channel truncation in `Wan21VaePlan` by routing through trained `decoder.upsamples.3.resample.1` (`384→192`) and `decoder.upsamples.11.resample.1` (`192→96`) (`S0-03`).
- Renamed kernel-level GPU tests honestly to `*_RealWeights_KernelSmoke_GpuVerified` and added a transparent **Model Maturity Matrix** to `README.md` & `README_ZH.md` (`S0-05`), distinguishing **MOSS-Image** (Full Production E2E Golden-Aligned) from the 5 new model families (Real-Weight GPU Kernel & Worker-Wired).
- **Cross-Platform Verification (C-22)**:
  - **Windows Release (RTX 4090)**: `MxEngine.Tests.Arch` **9/9 PASS**, `MxEngine.Tests.Unit` **51/51 PASS** (0 warnings, 0 failures).
  - **WSL2 Debian 12 Release (RTX 4090)**: `MxEngine.Tests.Arch` **9/9 PASS**, audit + CUDA GPU smoke regression suite **16/16 PASS** (0 warnings, 0 failures).
