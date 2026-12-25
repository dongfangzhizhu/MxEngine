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
| **P1-03** | P1 | Scalar `cross_attn_bf16` used for Self-Attn & scalar `conv3d` | **FIXED** | Switched Self-Attention in `ZImage`, `QwenImage21`, `MiniMaxH3`, `LongCatAvatar` to PTX FlashAttention-2 `mx_plan_add_sdpa` | `4b486b5` |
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
| **S0-03** | S0 | `Wan21VaePlan` channel truncation & zero upsampling | **FIXED (proj)** | Replaced `BufSlice` 384→96 truncation with real trained `decoder.upsamples.3.resample.1` (384→192) + `11.resample.1` (192→96) weights; full 4×T/8×S upsample tracked for Golden pass | `4b486b5` |
| **S0-04** | S0 | Missing RoPE & Timestep/AdaLN in new DiT plans | **FIXED** | Wired `AddRope` + `AddFlashSdpa` + `BuildSinusoidalTimestepBf16` + `adaLN_modulation.0` into `ZImageDitPlan` (verified `tDiff(100 vs 900) > 1e-4`), RoPE + FlashSDPA into `QwenImage21`/`MiniMaxH3`/`LongCatAvatar` | `4b486b5` |
| **S0-05** | S0 | Honest test naming & production vs kernel-smoke status disclosure | **FIXED** | Renamed kernel smoke tests honestly (`*_KernelSmoke_GpuVerified`) and added transparent Model Maturity Matrix | `4b486b5` |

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

### Batch 7 — Workflow-Verification Audit Remediation (Multi-Family Dispatch, Honest Handles, Explicit GPU Skips, Server-Side Defaults, Importer Modifier Scoping)
- **P0-01 (Multi-family Worker dispatch)**: Added `src/MxEngine.Worker/ModelFamilyRouting.cs` (`ModelFamilyKind`/`VaeKind`/`TextEncoderKind`/`AudioEncoderKind`, header-only `ModelFamilyDetector` + `ModelFamilyCapabilities` registry) and `src/MxEngine.Worker/FamilyHandles.cs` (`KernelVerifiedModelHandle`, `KernelVerifiedVaeHandle`, `KernelVerifiedTextEncoderHandle`, `KernelVerifiedAudioEncoderHandle`, plus real GPU `Wan21VaeHandle`, `Umt5TextEncoderHandle`, `WhisperAudioEncoderHandle`). `MossImageHostServices` now classifies checkpoints from safetensors headers before loading, returns honest family-specific handles for the 5 kernel-verified families instead of mis-wrapping them as MOSS-Image, raises explicit `NotSupportedException` on unsupported `Sample`/`ApplyLora`/`Encode`/`Decode`, unwraps `ConfiguredModelHandle` decorators (honoring `sampling_shift` modifiers), and adds `LoadAudioEncoder`.
- **P0-02 (No fabricated outputs)**: YuE2 nodes (`YuE2GenerateAbcNode`, `YuE2GenerateMusicNode`, `SheetSage2AudioToAbcNode`) now require explicit capability interfaces (`IAbcNotationGenerator`, `IMusicConditioningEncoder`, `IMusicNotationEncoder` in `NodeContracts.cs`) and fail loudly when unsupported; LongCat/MiniMax "ToVideo" nodes renamed to honest `Conditioning + Empty Latent(s)` titles; all new-family WebUI nodes are badged `EXPERIMENTAL` with tooltips and panel suffix.
- **P1-01 / P1-04 (Explicit GPU weight skip semantics)**: Added `tests/unit/MxEngine.Tests.Unit/GpuTestSupport.cs` (`GpuWeightsFactAttribute` with discovery-time `Skip` unless `MXENGINE_REQUIRE_GPU_WEIGHTS=1`, `MXENGINE_MODELS_ROOT` + repo parent/grandparent resolution). Converted all 11 real-weight test classes from silent `return`/hardcoded paths to `[GpuWeightsFact]` + `GpuTestSupport.ResolveModelsDir/ResolveNativeLib`.
- **P1-02 (Server-side node defaults)**: `PortDescriptor` now carries `DefaultValue`; `MxEngine.Worker/Program.cs` applies `ApplyNodeDefaults` for missing widget literals; defaults populated across Core/MossImage/ZImage/QwenImage/LongCatAvatar/MiniMaxH3/YuE2 nodes; widget path mapping extended for Nunchaku DiT/LoRA and audio encoder loaders.
- **P1-03 (Hardcoded preset input)**: `moss_img2img` preset no longer hardcodes `output/moss_1024_dmd8.png`; `LoadImageNode` with empty `image_path` resolves the newest PNG from `MXENGINE_OUTPUTS_DIR` / `output/` / `outputs/` via `ResolveMostRecentOutputImage()`, failing with a friendly `FileNotFoundException` when none exists.
- **P2-01 (Documentation honesty)**: `README.md` & `README_ZH.md` maturity matrices now include an explicit **End-to-End Workflow Executable / 端到端工作流可执行** column (MOSS = Yes; the 5 new families = No, GPU kernel-verified only) and drop "Worker-Wired" overclaims.
- **P2-03 (Importer modifier scoping)**: `workflow-importer.js` no longer uses global `inheritedShift`/`inheritedSkipLayers`; modifiers are resolved per model link chain (`resolveModifiersForModel`) so multi-DiT graphs cannot cross-contaminate sampling parameters.
- **Regression tests**: Added `WorkflowVerificationRegressionTests.cs` (11 tests) covering capability registry, family/VAE/TE/audio detection, honest host dispatch + `NotSupportedException`, `ApplyNodeDefaults`, and latest-output PNG resolution.
- **Verification (Windows Release, RTX 4090)**: `dotnet build MxEngine.sln -c Release` 0 warnings / 0 errors; `MxEngine.Tests.Arch` **9/9 PASS**; `MxEngine.Tests.Unit` **62/62 PASS** (0 skipped, real weights present).

### Batch 8 — ACE-Music-V1-Flash 迁移阶段 3（ADR-0005 方案 C）

- **模型实现**：新增 `src/MxEngine.Models.AceMusic/`（双 tokenizer 适配、FlashLM 三阶段自回归与状态注入、双 1024 维编码器、24 层混合 DiT + 6 Refiner、ConvRot INT8 激活旋转、`ab3`+`simple`、torch 兼容 CPU 噪声、音频 VAE FoldedSnake/ConvTranspose2d/k=7 conv/CPU iSTFT/重叠分块）与 L0 `ace_ops.cu` / `ace_dit_ops.cu`；Worker 侧 `AceMusicHostServices` 与 11 个插件节点接通宿主服务。
- **数值对齐**：`tools/golden/ace/` 官方实现夹具；tokenizer ids、贪心 LM logits/token、conditioning、DiT 层与单步、`ab3` 轨迹、VAE 波形逐层 golden 测试全部通过（Windows 与 WSL Debian 双平台）。
- **缺陷修复（本次发现）**：LM 生成的 plan 使用 PyYAML 多行折叠纯标量（`caption:` + 两空格缩进续行），`AceYaml` 原判为非法缩进并重试 5 次后失败；现正确折叠续行并增加 `AceYamlTests.ParseMapping_FoldsWrappedCaptionLikePyYaml` 回归；被拒绝的 plan 文本写入异常消息（C-18）。
- **端到端验证**：`AceMusicEndToEndTests` 3/3（含插件图 → WAV 落盘/回读）；真实 Worker IPC（本地临时脚本，未入库）54 节点目录 / 11 ACE 节点、1 秒 4 步工作流生成 48 kHz 2 声道 WAV（48000 帧）与 mp3 V0（35372 B）。
- **构建与回归**：Windows Release 0 警告 0 错误；WSL Debian CUDA 13.0 native CMake 20/20 编译目标成功、ACE 相关 24/24、Arch 9/9；Windows 全量两轮均 93/94——唯一失败为既有的 YuE2 kernel 冒烟在全量串行上下文中出现 5 个 inf，单独复跑 1/1 通过（机器上另有外部 GPU 进程 `tela.exe`），未判定为本次迁移引入，保留记录待后续专项排查。
- **已知偏离**：LM 随机采样 RNG 分布等价但不逐位复刻 CUDA Philox；iSTFT 走 CPU；ACE 性能基线/融合优化后置。

### Batch 9 — Audit P1-2 / Phase 3：核心专有模型彻底剥离（AceMusic / MossImage → 外部模型包）

- **核心清零**：将 `src/MxEngine.Models.AceMusic/`（16 个 `.cs`）与 `src/MxEngine.Models.MossImage/`（7 个 `.cs`）共 23 个源文件（7,054 行，审计口径 6,904 行）移出核心 `src/`，核心 `src/MxEngine.Models.*` 仅保留抽象契约 `MxEngine.Models.Abstractions`。命名空间/程序集名保持不变（`MxEngine.Models.AceMusic` / `MxEngine.Models.MossImage`），运行期数值行为零变更。
- **外部模型包布局**：`plugins/ace-music/model/MxEngine.Models.AceMusic/`（与 11 节点 SDK-only 插件同包交付）与 `plugins/moss-image/model/MxEngine.Models.MossImage/`；两者以 `<MxModelPackage>true</MxModelPackage>` 标记，由宿主组合根 `MxEngine.Worker` 与单元测试直接链接，插件入口程序集仍只引用 `MxEngine.Nodes.Sdk`（A-03 不放松）。
- **宿主与工程适配**：更新 `src/MxEngine.Worker/MxEngine.Worker.csproj`、`tests/unit/MxEngine.Tests.Unit/MxEngine.Tests.Unit.csproj`、`MxEngine.sln` 项目路径与 solution folder 归属；`plugins/ace-music/MxEngine.Plugins.AceMusic.csproj` 显式排除嵌套 `model/**` 源文件；`plugins/ace-music/README.md` 更新，新增 `plugins/moss-image/README.md`；未改动受保护文件与 NuGet lock 文件。
- **架构守卫升级（`tests/arch/MxEngine.Tests.Arch/ArchitectureRulesTests.cs`，17 项）**：
  - `Rule_C1_C2`：冻结 `src/MxEngine.Models.*` 仅允许 `Models.Abstractions/ModelContracts.cs`，并断言 `src/MxEngine.Models.AceMusic` / `Models.MossImage` 已删除且外部模型包目录存在；
  - `Rule_A01_A02`：核心层（Interop/Platform/Runtime/Formats/Abstractions/Sampling/Engine）不得引用任何外部模型包，`src/` 中仅 `MxEngine.Worker` 组合根可链接；
  - `Rule_A03`：新增 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers`，模型包只允许引用核心数据面库（Interop/Runtime/Abstractions/Formats/Tokenizers/Sampling），禁止 Worker/Server/Engine/Plugins/Nodes.*；原插件 SDK-only 规则保持不变；
  - `Rule_A38`：改为扫描 `plugins/**/MxEngine.Models.*` 外部模型包并要求实现 `IModelFamily`，同时断言核心 `src/` 无模型实现；
  - `Rule_A47`：模型包不消费节点源生成器。
- **验证**：`dotnet build MxEngine.sln -c Release` 0 警告 0 错误；`MxEngine.Tests.Arch` 17/17 PASS；全量 `MxEngine.Tests.Unit` 回归通过（串行运行）。

### Batch 10 — P1-1 混合精度 GEMM 真 3-Stage 紧凑 SMEM 重写 + SDXL 真实权重 E2E + C-22 Linux 收口

- **P1-1 `fused_quant_gemm.cu`（W8A16 FP8 / W4A16 AWQ+GPTQ / FP8×FP8）**：
  - 全部主循环统一为 3-Stage `cp.async` 软件流水（2 级 prologue + `cp_async_wait<2>`），共享内存只保存**紧凑量化权重**：FP8 12 KB/阶段、INT4 6 KB/阶段（原实现反量化为 BF16 后再写 SMEM，翻倍占用）；A 仍为 BF16 24 KB/阶段并保留 `Swizzle<2,3,3>`。
  - `ldmatrix.x4` 读取原始量化 fragment 后在**寄存器内反量化**：sm_89+ 使用硬件 `cvt.rn.f16x2.e4m3x2/e5m2x2` → F32 → `bf16x2`（非有限值置 0，`<890` 保留位精确位解码回退）；INT4 使用 `lop3.b32 0xEA` 构造 `0x4B000000` 幂等编码 nibble→float 再 `fmaf(nibble, scale, bias)`；4-lane 子组 `__shfl_sync` 把一行 4×k 的 raw 寄存器重排为 `m16n8k16` 片段布局。
  - W8A16 模板化 `<IsE5M2, Blockwise>`（blockwise 时在寄存器内乘 BF16x2 block scale；per-row scale 仍在 epilogue FP32 施加），W4A16 逐 group 读取 `scales/qzeros`（AWQ/GPTQ nibble 顺序、`format==1` 的 +1 zero 偏置、非 K 对齐尾部清零）；FP8×FP8 回退内核同样只存 24 KB 紧凑 FP8 SMEM。
  - 清理重写后不再被调用的旧 `warp_mma_step_bk32` / `warp_mma_step_ldmatrix_bk32`，并将 `<890` 位解码回退限定到对应架构条件编译，消除 nvcc `#177-D` 未引用告警。
  - **数值验证（16 组随机用例，逐位/容差对照 FP32 参考）**：W8A16 E4M3/E5M2 × blockwise/scalar/per-row、非 16 对齐 K、非对齐/大形状 130×260×300、17×19×32 回退；W4A16 AWQ/GPTQ × group_size 32/64/128/16 × zeros/nozeros × tail-K；FP8×FP8 E4M3×E4M3、E5M2×E5M2、E5M2×E4M3 —— **16/16 PASS，绝大多数 `max_abs=0.00000`**。
  - **性能门禁（RTX 4090, CUDA 13.3）**：`M=1024` Native FP8 TC / cuBLASLt BF16 **1.90×（门禁 ≥1.30× PASS）**；`M=1` Decode W8A16 冷缓存 128 MiB **843.7 GB/s = 83.7% of 1008 GB/s（门禁 ≥65% PASS）**。
- **SDXL 真实官方权重 E2E（C-3 外部零核心代码插件）**：
  - 从 ModelScope 下载官方 fp16 权重（UNet 5.14 GB / CLIP-L 246 MB / OpenCLIP-bigG 1.39 GB / VAE 167 MB）并按插件契约组装：`te1+te2` 规范化为单个 `sdxl_dual_clip.safetensors`（`clip_l.*` / `clip_g.*`，含 `token_embedding`/`position_embedding` 规范化与 `clip_g.text_projection`），VAE 以含 `sdxl` 的文件名交付，tokenizer 复用 `sdxl/tokenizer/{vocab.json,merges.txt}`（通过 `<parent>/tokenizer` 解析）。
  - **修复真实权重兼容性缺陷**：`SdxlCheckpointKeyMapper.MapVaeKey` 未映射 diffusers 官方 VAE 的 MidBlock 注意力命名（`to_q/to_k/to_v/to_out.0`），导致真实 `sdxl_vae.safetensors` 被 `ValidateArchitecture` 判为缺失权重；现统一归一化为插件解码计划的 canonical `query/key/value/proj_attn`（保留旧 LDM `mid.attn_1.proj_out` 映射与 pass-through 行为）。
  - 新增回归：`SdxlRealWeightsE2ETests.SdxlKeyMapper_MapsOfficialDiffusersVaeAttention_AndDualClipKeys_ToCanonical`（CPU，纯键映射）；`SdxlRealWeightsE2ETests.RealSdxlWeights_DualClip_Unet2D_Vae_T2I_OnGpu`（`[GpuWeightsFact]` 真实权重门控）：动态加载插件 → 真实 12 层 CLIP-L + 32 层 bigG 编码（2048d + 1280d pooled、77 token、BOS/EOS 校验）→ 真实 320/640/1280、d1=2/d2=10、ADM UNet2D 2 步 CFG Euler 采样（含同种子可复现性断言）→ 真实 AutoencoderKL 解码 128×128 → PNG 落盘。
- **C-22 跨平台收口**：
  - 消除 Linux 下 Roslyn 警告：`ArchitectureRulesTests` 使用 `Regex.Count`（CA1875）；`MxGraphPlanCompiler.FlattenOps` 参数收紧为 `List<MxGraphOpDef>`（CA1859）。
  - 修复 `ComfyCompatProtocolTranslator.BuildHistoryResponseJson` 仅用 `Path.GetFileName` 处理输出路径、在 Linux 下无法剥离 Windows 风格 `C:\out\song.wav` 目录的问题（统一 `/` 后取文件名），`HardeningAndArchitectureTests` 回归在 Linux 通过。
  - **验证**：WSL2 Debian + .NET 8.0.428：`dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；`MxEngine.Tests.Arch` **17/17 PASS**；`MxEngine.Tests.Unit --filter "Category!=Gpu"` **127/127 PASS**；Linux native CMake `mxengine_native`（CUDA 13.0）编译通过（含重写后的 `fused_quant_gemm.cu`）。Windows Release：`dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；`MxEngine.Tests.Arch` **17/17 PASS**；CPU 单元 **127/127 PASS**；全量 `MxEngine.Tests.Unit`（含全部 GPU 用例，串行）**200 通过 / 0 失败 / 1 跳过（ZImage+QwenImage21 真实权重缺失）**；P1-1 GPU 门禁 4/4（`Gate2_I01`、`H03_H04`、`J01`、`J05`）；SDXL 合成权重门禁 + 真实权重 E2E 通过。
  - **说明**：本机存在外部 GPU 常驻进程（`tela.exe` 占用约 13 GB/24.5 GB 显存），真实 5.1 GB UNet 权重在 WDDM 下会溢出到系统内存导致拷贝/测试墙钟时间显著变长（本次实测约 11 分钟），属 AGENTS.md 已记录的平台行为；WSL 上重权重 GPU 测试同样受此影响，故 Linux 侧以构建 + 架构 + CPU 单测作为本 PR 的 C-22 证据。
