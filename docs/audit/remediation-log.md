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
| **P1-01** | P1 | IPC cancel desync, dropped `RequestId`, unobserved `Task.Run` | **FIXED** | `WorkerSupervisor` cancel-kill + `Worker/Program.cs` `currentRequestId` + `HandleRequestSafeAsync` | *(Batch 3)* |
| **P1-02** | P1 | `StageResidencyManager` unwired, not thread-safe, over-budget bug | **FIXED** | `P1RuntimeAndPluginTests.StageResidencyManager_RejectsSingleStageExceedingBudget_AndIsThreadSafe` | *(Batch 3)* |
| **P1-03** | P1 | Scalar `cross_attn_bf16` used for Self-Attn & scalar `conv3d` | Pending | — | — |
| **P1-04** | P1 | `GraphExecutor` unbounded cache & `ToString()` signature collisions | **FIXED** | `P1RuntimeAndPluginTests.GraphExecutor_BoundedCacheAndStructuralArraySignature_PreventsCollisionsAndOom` | *(Batch 3)* |
| **P1-05** | P1 | `skip_layers` hardcoded `.Contains("22")` & hardcoded 20 GiB budget | **FIXED** | `StabilityAndLruTests.ParseSkipLayers_ParsesFullArbitraryLayerList_NotJust22` + `ComputeVramBudgetBytes` | *(Batch 3)* |
| **P1-06** | P1 | Empty `MxEngine.Plugins` & unwired `ComfyCompat` routes | **FIXED** | `P1RuntimeAndPluginTests.PluginLoader_ValidatesManifestVersionAndBlocksPathEscape` + `/object_info`, `/prompt`, `/history` | *(Batch 3)* |
| **P2-01** | P2 | `ArchitectureRulesTests` skipped 5 new node projects & missing `IModelFamily` | Pending | — | — |
| **P2-02** | P2 | `#pragma warning disable CS1591` in `GgufReader.cs` | Pending | — | — |
| **P2-03** | P2 | 5× copy-pasted `ConvRot` Plan boilerplate across model projects | Pending | — | — |
| **P2-04** | P2 | `mx_plan.cpp` monolith size (tracked for follow-up refactor) | Pending | — | — |
| **P2-05** | P2 | Uncompressed AVI size / browser playback note | Pending | — | — |
| **P2-06** | P2 | Missing `.github/workflows/ci.yml` & hardcoded `E:\baskup` path | Pending | — | — |
| **S0-01** | S0 | 5 new model families unwired in `MxEngine.Worker/Program.cs` | Pending | — | — |
| **S0-02** | S0 | Silent `_ = ...` no-op node discards | Pending | — | — |
| **S0-03** | S0 | `Wan21VaePlan` channel truncation & zero upsampling | Pending | — | — |
| **S0-04** | S0 | Missing RoPE & Timestep/AdaLN in new DiT plans | Pending | — | — |
| **S0-05** | S0 | Honest test naming & production vs kernel-smoke status disclosure | Pending | — | — |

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
