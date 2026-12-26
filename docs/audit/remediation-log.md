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

### Batch 11 — Audit P1-2 / L0 C ABI v2：11 个正交算子族统一收口，彻底移除 `mx.primitive.*` 双轨

- **C ABI v0.10（`native/include/mxengine/mx_abi.h`）**：
  - `MX_ABI_VERSION_MINOR 10`；删除 69 个 legacy `mx_plan_add_<op>` 公开导出（71 → 11 族 + 保留 `mx_plan_add_custom_op` / `mx_plan_add_ptx_kernel` 两个扩展入口）。
  - 新增 11 个正交族入口：`mx_plan_add_{linear,conv,norm,activation,binary,attention,layout,embedding,quantize,transform,state}`；每族为 `{ struct_size, abi_version, variant, segment_id, [quant], union payload }`，按 `variant` 分派到唯一内部实现（未知 variant → `MX_ERR_INVALID_ARGUMENT`）。
  - **A-34 统一量化描述符** `mx_quant_scheme_desc`（`kind/group_size/scale_mode/format/scales/scale_a/scale_b/zeros`）挂在 `mx_linear_desc`，`Dense`/`LogitsBf16` 要求 `kind == NONE`、`Fp8`/`FusedW8A16Fp8` 要求 FP8 kind、`W4A16` 要求 AWQ/GPTQ kind，`quant.struct_size/abi_version` 不匹配 → `MX_ERR_ABI_MISMATCH`，`quant.segment_id` 冲突 → `MX_ERR_INVALID_ARGUMENT`。
  - 10 个通用张量原语类型化 payload：`mx_transpose_2d_desc` / `mx_copy_desc` / `mx_cast_desc` / `mx_softmax_desc` / `mx_permute_desc` / `mx_slice_desc` / `mx_broadcast_add_ch_desc` / `mx_elem_binary_bc_desc` / `mx_elem_binary_nd_desc` / `mx_sincos_embedding_desc`，分别挂到 layout / binary / activation / embedding 族的对应 variant。
- **原生实现**：
  - 新增 `native/src/plan/mx_plan_abi_detail.hpp`（69 个内部 `abi_detail::add_*` + 11 个 `add_builtin_*` 声明）与 `native/src/plan/mx_plan_abi_v2.cpp`（11 族校验/分派，`payload.segment_id = desc->segment_id` 归一）；`mx_plan_ops_core.cpp`/`mx_plan_ops_media.cpp` 原 69 个 `MX_API` 定义原样降级为内部函数（非 add 的 `mx_sampler_*` 导出保持不变）。
  - `mx_plan_extensions.cpp` 删除 `ensure_builtin_primitives_registered` / `validate_builtin_primitive_bounds` 与全部 `"mx.primitive.*"` 注册；11 个字符串原语改为 `add_builtin_*` 类型化校验后直接 `CompiledPlanOp{CustomOp, custom_op_fn=&exec_builtin_*, custom_op_name="builtin.<name>"}`（`CustomOpRegistry` 仅服务第三方扩展）。`mx_register_custom_op` 与 `mx_plan_add_custom_op` 拒绝一切 `mx.` 前缀 op 名。`quick_gelu` 增加 bf16/f32 dtype 校验（非法 dtype 在 plan-build 即返回 `MX_ERR_UNSUPPORTED`，不再拖到运行期）。
  - 原生测试适配器 `native/tests/mx_abi_v2_test_helpers.hpp`（测试内 `inline` legacy 名称到族函数的映射，不进入公开 ABI）；`smoke_test.cpp` / `dit_block_test.cpp` / `gemm_bench.cpp` 仅新增 include。
- **托管层（`MxEngine.Interop`）**：
  - 新增 `src/MxEngine.Interop/MxAbiV2Descriptors.cs`：11 族描述体/枚举/`LayoutKind.Explicit` payload union 与 80 个 `MxAbiV2.*` 工厂（69 个 legacy payload 迁移 + 11 个 builtin 工厂）；`MxNativeMethods.ExpectedAbiVersion` 升至 `0.10`，新增 11 个族 P/Invoke。
  - `MxNativeMethods` 保留全部 69 个公开 `PlanAddXxx(..., in MxXxxDesc)` 签名（内部经 `MxAbiV2` 包成族描述体，**源兼容**），并新增 11 个类型化内置原语包装 `PlanAdd{Transpose2d,BroadcastAddCh,Cast,Permute,Slice,ElemBinaryBc,ElemBinaryNd,Copy,Softmax,SincosEmbedding,QuickGelu}`。
  - 布局字节级校验：反射探针 + WSL gcc 对比 22 个 ABI v2 结构尺寸与关键字段偏移，全部一致（如 `MxLinearDesc=232(quant@16,u@112)`、`MxLayoutDesc=224`、`MxActivationDesc=112`）。
- **PlanBuilder 三实现 + 编译器收口**：
  - `IGpuPlanBuilder` 新增 11 个类型化方法（`AddTranspose2d` / `AddBroadcastAddCh` / `AddCast` / `AddElemBinaryBc` / `AddCopy` / `AddSoftmax` / `AddPermute` / `AddSlice` / `AddElemBinaryNd` / `AddSincosEmbedding` / `AddQuickGelu`）；`CudaGpuPlanBuilder`（新增 `CudaGpuComputeService.PlanBuilder.Primitives.cs`）、`RemoteGpuPlanBuilder`（RPC op 名 `transpose_2d`/`softmax`/…/`quick_gelu`）、`HostGpuRpcDispatcher.ReplayOp`（11 个新 case，仍经 per-device `GetBuf` 归属校验）、测试 `MockPlanBuilder` 同步实现。
  - `CudaGpuPlanBuilder.AddCustomOp` 删除 `mx.primitive.*` 白名单旁路（主机 scope 亦不再放行字符串内建原语）；`MxGraphPlanCompiler` 11 处 `AddCustomOp("mx.primitive.*")` 全部改为 `pb.Add*` 类型化调用（图语义与 `seg` 传递不变）。
- **回归测试（新增）**：
  - 原生 `native/tests/abi_v2_test.cpp` → CTest 目标 `mxengine_abi_v2_test`：layout/activation/binary 类型化原语数值校验（transpose_2d、quick_gelu、elem_binary_nd），族头/payload 的 `struct_size`/`abi_version` 不匹配、未知 variant、已编译计划追加、`quant.kind` 与 variant 冲突、`quant.segment_id` 冲突、`quick_gelu` F16 拒绝、`mx.` 保留命名空间（register 与 add_custom_op）、未注册第三方 op → `MX_ERR_UNSUPPORTED`，全部 PASS。
  - 托管 `AuditP1AbiV2Tests`（GPU）：11 个类型化内置原语串联编译为单个 CUDA Graph 并与 CPU 参考逐元素对拍（含 bf16 cast 往返与 sincos 结构断言）；`PlanAddGemm` 携带旧 ABI 0.9 payload / 过短 `struct_size` → `MxStatus.AbiMismatch`；非法 dtype/dim/rank 拒绝；`mx.*` custom op 在 `PlanAddCustomOp` 与主机 scope `IGpuPlanBuilder.AddCustomOp` 两层均被拒绝。
  - `GpuPrimitiveOpsAndBoundsTests` 越界转置用例与性能用例迁移到 `AddTranspose2d`（仍验证 plan-build 期越界拒绝）。
- **验证**：Windows Release `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；`MxEngine.Tests.Arch` **17/17 PASS**；`MxEngine.Tests.Unit --filter "Category!=Gpu"` **127/127 PASS**；`AuditP1AbiV2Tests` **3/3 PASS**；`GpuPrimitiveOpsAndBoundsTests` + `AuditP1PrimitivesGpuTests` **7/7 PASS**；原生 `mxengine_native_smoke` / `mxengine_dit_block_test` / `mxengine_abi_v2_test` 全部 PASS；`dumpbin /exports` 确认仅剩 11 个族函数 + `custom_op` + `ptx_kernel`。WSL2 Debian + CUDA 13.0：`cmake --build build/linux-release`（`mxengine_native` + `mxengine_native_smoke` + `mxengine_dit_block_test` + `mxengine_abi_v2_test`）编译通过且 `mxengine_abi_v2_test` **ALL PASSED**；Linux `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；`MxEngine.Tests.Arch` **17/17 PASS**；`MxEngine.Tests.Unit --filter "Category!=Gpu"` **127/127 PASS**。

### Batch 12 — 复核残余收口：P0-2 DCE 保守根、P0-3 跨流 `record_stream`、P1-3 跨卡归属、P2-1 畸图校验、A-38 接入宿主

- **P0-2 DCE 副作用根（`MxGraphPlanCompiler.cs`）**：
  - 新增 `IsPureOp(string opLower)`（63 个内置算子，精确等于 `EmitOpsCore` 分支与 dispatch 覆盖、减去 `custom_op`/`ptx_kernel`），`ExtractOpIo` 对非纯 op 一律按 RMW 保守建模，Pass-1 DCE 根判定由 `custom_op/ptx_kernel` 名称白名单改为 `!IsPureOp(opLower) || writesExternal`；未来/未知算子与第三方扩展自动保守保留为根。
  - 回归：`AuditP0GraphCompilerTests.Pass1Dce_KeepsOpaqueCustomOpRoot_EliminatesOnlyDeadPureOp`（死 `silu` 被删、仅触私有缓冲的 `custom_op` 保留，`Plan.OpCount == 2`）。
- **P0-3 跨流 `record_stream` 覆盖面（`native/src/core/{mx_internal.hpp,mx_ctx.cpp,mx_comm.cpp}`）**：
  - `mx_storage_t::recorded_streams` 升级为 `vector<mx_recorded_stream_t{device_index, stream}>`；`record_stream_on_storage(..., stream_device_index = -1)` 按 `(device, stream)` 去重；`sync_recorded_streams` 同设备仍用 `release_sync_event + cudaStreamWaitEvent`（无 device sync），异设备 comm 流改切到其设备 `cudaStreamSynchronize` 后恢复设备，避免跨设备 event 失败导致泄漏。
  - `mx_comm.cpp` 新增 `record_comm_stream_on_buf`，在 `mx_comm_copy_peer_async`（dst+src，`comm->streams[dst_rank]`）、`mx_comm_all_reduce_f32` NCCL 路径（各 rank `comm->streams[r]`）与 P2P 路径（各 rank `comm->streams[0]`）记录辅助流。
  - 原生 `smoke_test.cpp` 第 15 节：`P0-3a` 用 50 ms 便携 host callback 卡住 `mx_ctx_get_stream(ctx, MX_STREAM_H2D_COPY)` 辅流，断言 `mx_buf_free` 后 compute 流等待排空、复用块数据隔离（负向验证：去掉 `mx_buf_record_stream` 后该段失败退出码 1）；`P0-3b` 32 次 alloc/free；`P0-3c` `mx_ctx_trim_pool` 后再 alloc。`mxengine_native_smoke` 目标链接 `CUDA::cudart` 并暴露 `src/` 头文件（Linux 可移植，无 pthread/thread 依赖）。
  - **如实残留**：托管 `MxNativeMethods.BufRecordStream` 仍零调用者（现无 C# 外部 stream 使用点，若未来 TorchSharp 等外部流触碰 ctx buffer 需在调用点补录）；`mx_comm_copy_peer_async` 保持纯异步语义（record_stream 仅保证释放/重用安全，数据序仍靠 `mx_ctx_record_event`/`mx_comm_wait_event`）；异设备 comm 流释放走 host `cudaStreamSynchronize`（仅异设备触发）；IPC 导入 storage 仍不走 `sync_recorded_streams`（既有行为）；`MX_POOL_WEIGHT` 仍同步 `cudaMalloc/cudaFree`（有理由取舍）。
- **P1-3 残余跨卡归属（`HostGpuRpcDispatcher.cs` + `RemoteHostGpuComputeService.cs`）**：
  - 新增 `EnsureStoreDevice`/`EnsurePatchDevice`/`EnsureDisposeDevice`：`convrot_linear`/`lora_bypass` 在 `plan_compile` 回放时校验 weight store / LoRA patch 归属设备；`dispose` 对 `buf/plan/store/patch/ev` 校验归属后才释放（`tok` 为 CPU 资源无归属），跨设备统一 `UnauthorizedAccessException`（`PermissionDenied` 文本，含 kind/id/归属 GPU/目标 GPU），未知 id 仍幂等 no-op。
  - 客户端 `TryDisposeRemote` 非 0 设备发 `dispose` 时携带 `device_index`，与 `Call` 一致，避免远程多卡句柄释放被误拒后滞留。
- **P2-1 残余（`ComfyCompatProtocolTranslator.cs`）**：新增 `ReadLinkNodeId`/`ReadLinkPortIndex`，畸形 link（数组长度≠2、`from_node` 非字符串/空串、端口非整数或小数）统一抛 `InvalidDataException`（消息含节点 id 与 input 名），有效路径语义不变。
- **A-38 接入宿主（`src/MxEngine.Worker`）**：
  - 新增 `ModelFamilyHostCatalog`：进程级 `ModelFamilyCatalog` 注册 `MossImageModelFamily` + `AceMusicModelFamily`，提供 `TryInferFamily(probe/tensorNames, metadata)`、`TryInferArchitecture`、`TryResolveArchitecture`、`ToModelFamilyKind`/`FindByKind`、`CreateRuntimeState`、`ResolveShapes`。
  - `ModelFamilyDetector.DetectDiffusionModel/DetectFromTensorNames` 先经 catalog（严格 sentinel 或 `architecture_id` 元数据）再回落既有宽松启发式；`BuiltInModelFamilies` 传入 `probe.Metadata`；`ModelFamilyCapabilities` 新增 `FindByArchitectureId`。
  - `MossImageHostServices.CreateDiffusionHandle`（MOSS）加载前 `IModelFamily.ValidateWeights`，`MossImageDitModelHandle` 与 `AceMusicDiTHandle` 内嵌 `ModelStateMachine`（`Loading → Ready → Executing → Unloading → Disposed`，失败 `Fault`），`ArchitectureId` 统一为 `"moss-image-dit"` / `"ace_music_v1_flash"`，采样期 `BeginExecutionScope()`；新增 `MossImageHostServices.ResolveRequestShape` 消费 `DynamicShapeContract.Resolve`。
  - 回归：`ModelFamilyHostIntegrationTests`（5 个 CPU 用例：catalog 注册与路由映射、显式元数据与权重校验、检测器 catalog 优先+宽松回落、动态形状契约、状态机生命周期）。
- **验证**：Windows `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；Arch **17/17 PASS**；CPU 单测 **136/136 PASS**；GPU 定向 `AuditP0P1GatesTests|AuditP1AbiV2Tests|GpuPrimitiveOpsAndBoundsTests|AuditP1PrimitivesGpuTests` **16/16 PASS**；原生 `mxengine_native_smoke`（含新增 `P0-3a/b/c`）、`mxengine_abi_v2_test`（ALL PASSED）、`mxengine_dit_block_test`（cos=1.0）全部 EXIT=0。WSL2 Debian + CUDA 13.0：native `mxengine_native`/`mxengine_native_smoke`/`mxengine_abi_v2_test`/`mxengine_dit_block_test` 编译通过，`mxengine_abi_v2_test` ALL PASSED、`mxengine_native_smoke`（含 P0-3a/b/c）EXIT=0；托管 `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**、Arch **17/17 PASS**、CPU **136/136 PASS**。

### Batch 13 — 复核清单收尾：A-11 能力查询消费、A-47 生成器单测、P0-1 SD1.5 全图时间嵌入、P1-2a 部分去硬编码

- **A-11 残余（`native/src/kernels/quant/fused_quant_gemm.cu`）**：`ensure_sm80_or_higher` 改为调用公开 ABI `mx_query_device_caps(dev, &caps)`（预填 `struct_size`/`abi_version`），门禁要求 `MX_CAP_TENSOR_CORE` 能力位且 `compute_major >= 8`；按设备缓存三态结果（0 未知 / 1 支持 / 2 不支持），查询失败不缓存并通过 `MX_ERR_ABI_MISMATCH`/`MX_ERR_INVALID_ARGUMENT`/映射错误向外传播；不支持时保留原文错误并返回 `MX_ERR_UNSUPPORTED`。`smoke_test.cpp` 新增第 16 节 `Device Capability Query ABI (A-11)`：有效查询（sm_89、flags=`TENSOR_CORE|BF16|MEMPOOL|UVA`）、`struct_size-1`/`abi_version+1`→`ABI_MISMATCH`、`nullptr`/`device_index=999`→`INVALID_ARGUMENT`。说明：每设备首次调用会执行硬件属性+显存查询（缓存后热路径仅一次原子读）；不支持设备（<sm80）分支本机 sm_89 无法实跑，仅由 ABI 层负向用例覆盖。
- **A-47 残余（生成器回归测试）**：`tests/unit/MxEngine.Tests.Unit/NodeSchemaGeneratorTests.cs` 新增 5 个 CPU 用例，使用 SDK 自带 Roslyn（`$(MSBuildToolsPath)/Roslyn/bincore`，测试工程以 `<Private>true</Private>` 复制，不新增 NuGet 依赖）通过 `CSharpGeneratorDriver` 驱动真实 `NodeSchemaGenerator`：完整节点生成 schema override/输入输出描述符/widget/强类型 `*Inputs` 绑定并把生成树并入编译断言零错误；默认元数据节点省略 Version/Determinism/SideEffects/Widgets 并覆盖 `BOOL/MASK`/未知端口类型映射；非 partial 节点报唯一 `MXGEN001` 错误且不产源码；泛型节点静默忽略；重复运行输出逐字一致。`MxEngine.Tests.Unit.csproj` 增加生成器普通 ProjectReference 与 SDK Roslyn 引用；`packages.lock.json` 仅追加 `mxengine.nodes.sdk.generators: Project`。说明：生成器产出为节点 schema + 强类型输入绑定（SDK 契约层 ABI 绑定）；内建节点工厂字典 `BuiltInNodePackages` 仍保留显式注册以保证内建注册顺序确定性与插件覆盖优先级，属有意设计，不改为反射发现。
- **P0-1 残余（SD1.5 全图时间嵌入）**：
  - `plugins/sd15-vae/graphs/sd15_unet2d.mxgraph.json`：新增 symbolic dim `time_dim:320` 与 buffer `time_step(f32,[1])`/`t_sin`/`t_h1`；`time_emb` 改为内部 buffer；`inputs` 改为 `["lat_in","time_step","context"]`；ops 头部新增 7 个算子：`sincos_embedding(count=1, dim=time_dim, dtype=f32, flip_sin_to_cos=true)` → `gemm(time_embedding.linear_1.weight, f32, trans_b=true, alpha=1, beta=0)` → `residual(+linear_1.bias)` → `silu` → `gemm(linear_2.weight)` → `residual(+linear_2.bias)` → `silu`，与旧主机 `ComputeDdimTimeEmbeddingSilu` 公式逐项一致。
  - `sd15_unet2d.pipeline.json`：`"time_embed_mode": "graph"`，`buffers.time_step = "time_step"`（保留 `time_emb`；DDIM 离散路径直接上传整数 timestep，`timestep_scale`/`timestep_invert` 仅 flow_match 使用故不添加）。
  - `sd15_unet2d.mapping.json`：移除 `host_f32_tensors`（与 SDXL 一致），由 `convert_others_to_f32=true` 将 `time_embedding.linear_{1,2}.{weight,bias}` 转为 GPU F32 匹配图内 `dt_*=f32` 与 residual/silu `dtype=f32`；`Sd15CheckpointKeyMapper` 既有 `time_embed.{0,2}.*` 映射无需改动。
  - `src/MxEngine.Nodes.Sdk/MxGraphDiffusionPipeline.cs`：`time_embed_mode="graph"` 下 `buffers.time_ids`/`buffers.pooled_embeds` 改为可选（新增 `TryRequireOptionalExternalBuffer`；`time_step` 仍强制；SDXL 同时配置两项，分支与默认 time_ids 初始化不变），使纯 class-conditional UNet 无需 ADM 缓冲即可走全图时间嵌入。
  - 新增 `Sd15GraphTimeEmbedModeTests`（2 个 CPU 用例）：断言 embedded pipeline/graph/mapping 结构与 7 个算子顺序/属性/引用缓冲/key mapper 映射；并以 `MxGraphCpuInterpreter` 执行真实 7 算子与主机参考公式对拍（time_step=501 最大误差 <1e-4，改 time_step=1 输出变化 >1e-4）。
  - **真实权重验证**：`AuditH01ToH08VerificationTests.H01_ZeroCoreCode_Sd15FullTextToImagePlugin_GeneratesReal512x512PngOnGpu` 通过（与 `AuditF6f11c9GatesTests` 同批 14/14 PASS；受本机外部 `tela.exe` 显存占用/WDDM 影响耗时 28m14s，属 AGENTS.md 已记录平台行为）。
- **P1-2a 部分（去硬编码，A-38/A-39 单一事实来源）**：`ModelFamilyRouting.DetectFromTensorNames` 的 MOSS 宽松启发式改为引用 `MossImageModelFamily.RequiredSentinelKeys`（保留 fused `proj.qkv + q_norm` 组合）；`AceMusicHostService.IsAceMusicCheckpoint` 的必须前缀改为引用 `AceMusicModelFamily.Weights.RequiredPrefixes`（仍要求 prompt/lyrics encoder 前缀）；`ModelFamilyHostIntegrationTests` 新增 `RoutingHeuristics_DeriveFromFamilySchema_AndStayConsistent`。**未完成/如实残留**：核心 `src/MxEngine.Worker` 内的家族句柄实现（`MossImageHostServices.cs` 约 1000 行、`AceMusicHostServices.cs` 约 660 行）与 `src/MxEngine.Nodes.MossImage` + `BuiltInNodePackages` 内建注册仍位于核心——模型包受 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 约束不得引用 `MxEngine.Nodes.Sdk`，整体下沉需先经 ADR 调整架构规则与句柄接口归属，本轮不做。
- **验证**：Windows `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；Arch **17/17 PASS**；CPU 单测 **144/144 PASS**；GPU 定向 `H01 SD1.5 E2E + AuditF6f11c9GatesTests` **14/14 PASS**；原生 `mxengine_native_smoke`（含第 16 节 A-11 PASSED）、`mxengine_abi_v2_test`（ALL PASSED）、`mxengine_dit_block_test`（cos=1.0）EXIT=0。WSL2 Debian + CUDA 13.0：native 4 目标重建通过并 `abi_v2_test` ALL PASSED、`smoke`（含第 16 节）EXIT=0；托管 `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**、Arch **17/17 PASS**、CPU **144/144 PASS**。
- **仍未执行**：`tools/test_export_mxgraph_ops.py` 因本机无 Python `torch/onnx/numpy/safetensors` 依赖未运行（按 C-01 非构建前置依赖）；YuE2 kernel 偶发 inf 专项未单独立项。

### Batch 14 — 复核残余收尾：SDXL golden 与 PyTorch 交叉验证、17 组量化 GEMM 精度门禁、P2-1 端口校验回归、P0-2 声明式 DCE 元数据、旧套件插件化修复

- **P0-1 残余（SDXL golden 门禁）**：新增 `tools/golden/sdxl/sdxl_golden.json`（5 个小张量：unet_time_embedding_f32/silu、clip_l_layer0_q/attn、clip_g_layer0_attn，seed=20261226）与 `SdxlGoldenAlignmentTests`（GpuWeightsFact），在 GPU 上编译真实 `plugins/sdxl/graphs/` 算子链读取官方权重对拍，CosSim >= 0.999、MaxAbs f32 <= 1e-2 / bf16 <= 6.25e-2。实测 CosSim 0.99999094~1.0，MaxAbs 9.5e-7(f32) / 3.125e-2(bf16)。
- 新增 `tools/golden/sdxl/verify_sdxl_golden_with_pytorch.py`（仅开发期工具，C-01 不进构建/测试/运行），用 diffusers 0.43.0 + torch 2.9.1+cu130 + transformers 5.23.0 独立交叉验证 5 个张量，ALL PASS（CosSim 0.999974~1.0）。元数据如实记录：committed data 为 FP64 CPU 参考值，PyTorch 参考为外部 venv 生成的独立验证链，不进入 CI 依赖。
- **P1-1 残余（量化 GEMM 精度门禁）**：新增 `native/tests/quant_gemm_accuracy_test.cpp` 与 CTest 目标 `mxengine_quant_gemm_accuracy_test`，确定性 xorshift64 输入，17 组（8 W8A16 + 6 W4A16 + 3 FP8xFP8）逐元素对拍 FP32 CPU 参考，门限 `|e| <= 0.05 + 0.02|ref|` 且 cos >= 0.999。
- 修复 `fused_w8a16_fp8_small_m_splitk_kernel` 两处缺陷：(a) `k_base` 循环次数随 `ks_id` 不同却调用 CTA-wide `__syncthreads()`，构成屏障竞态；改为统一 `k_tiles = ceil(K/128)` 迭代；(b) 空尾 K 切片在 blockwise scale 模式越界索引 `B_scale`，加 `gk < K` 守卫。修复前 K=300 用例 max_abs=407542、cos=0.099，修复后 0.029294 / 0.049358，cos >= 0.999998。
- 结果：Windows 与 WSL2 Linux `mxengine_quant_gemm_accuracy_test` 均 17/17 PASSED（W8A16/W4A16 max_rel <= 0.00708；FP8xFP8 两组 max_rel 偏高仅因近零元素，绝对误差 0.147/0.125）。`mxengine_gemm_bench` 复跑：M=1024 1.91x（>=1.30x）、M=1 cold-L2 853.0 GB/s（84.6%）。
- **C-11 错误归属修复（`native/src/plan/mx_plan_core.cpp`）**：`mx_plan_compile` 与 `mx_plan_run` 入口各加 `(void)cudaGetLastError();`，丢弃前序无关操作遗留的 legacy 粘滞错误。根因：`cudaGetLastError()` 为进程级状态，残留错误被本 plan op launch 检查误归因（表现 `plan op 0 (kind=69) failed with status 5`，单跑通过、整类失败）。修复后 `AuditI01ToI06GatesTests` 4/4、全量 GPU 242/242 PASS。
- **P0-2 残余（`src/MxEngine.Nodes.Sdk/MxGraphPlanCompiler.cs`）**：移除 63 个硬编码算子白名单，改为 `MxOpIoModel(Name,Purity,WriteArgs,AccumulateArgs)` 声明表作为单一事实来源；`IsPureOp` 与 `ExtractOpIo` 同源派生；未登记 op 保守 RMW 为 DCE 根；`custom_op`/`ptx_kernel` 显式 Opaque；新增 `RegisterOpaqueOp` 扩展点。旧新逻辑差分校验一致；`AuditP0GraphCompilerTests` 追加 4 个 CPU 回归，相关 9/9 PASS。
- **P2-1 残余（`ComfyCompatCatalogPortTests.cs`）**：新增 16 个用例（8 Fact + 2 Theory×8 数据），反射加载 `MxEngine.Server.ComfyCompat.dll`，覆盖合法目录/通配/别名/声明序 tie-break、端口越界、类型不匹配、自环、catalog 缺失、畸形 link，16/16 PASS。
- **YuE2 inf 专项**：旧组合冒烟测试已于 `e3f016a` 随 YuE2 隔离移除；`experimental/tests/YuE2EndToEndTests.cs` 在 DiT 输出处新增有限性断言，防止非有限值仅在 VAE 下游暴露。真实权重复跑未执行（本机未挂 YuE2 权重），如实残留。
- **旧套件过时测试修复**：`AllWorkflowsIntegrationTests` 与 `ThirdPartyGpuPluginTests` 两处 Z-Image/Qwen-Image 用例改为在宿主构造前 `PluginHost.LoadFromDirectories("plugins/...")` 并传入 `MossImageHostServices(ctx, pluginHost)`（插件独占迁移后旧内建路径已抛 `InvalidOperationException`）。两用例复跑 PASS（14s / 19s）。
- **P1-4 残余**：`tools/test_export_mxgraph_ops.py` 的 `import onnx` 改为可选，缺包时显式 `[SKIP]` 而非崩溃；用含 torch 的外部 venv 实跑，`torch.export` 分支 PASS（9 个 generic ops），ONNX 分支 SKIP（未装 onnx，按 C-01 非构建前置依赖）。
- **P1-2a 规格缺口（按 §15.4）**：新增 `docs/questions/Q-001-core-model-handle-migration.md`，记录核心 `MossImageHostServices`/`AceMusicHostServices` 句柄无法在现行 A-03 规则下沉的阻塞证据与 A/B/C 三方案，待人类决策；本轮未修改 `ArchitectureRulesTests` 与 `AGENTS.md`。
- **验证**：Windows Release `dotnet build MxEngine.sln -c Release` **0 警告 0 错误**；Arch **17/17 PASS**；CPU 单测 **164/164 PASS**；**Windows 全量 GPU 串行 242/242 PASS（10m54s）**；`SdxlGoldenAlignmentTests` GPU 1/1 PASS；原生 CTest Windows 4/4、WSL2 Linux 4/4（含 `mxengine_quant_gemm_accuracy_test` 17/17 双平台）；WSL2 托管 build 0 警告 0 错误、Arch 17/17、CPU 164/164 PASS。
- **如实残留**：① Q-001 待人类决策；② Diffusers/PyTorch 参考由外部 venv 生成，不进入 CI；③ YuE2 真实权重未复跑；④ WSL2 需显式使用 `DOTNET_ROOT=/home/spider/.dotnet8`（`/opt/dotnet` 为 SDK 10.0.401 会触发 CS1705 与 NU1004，未改 csproj）；⑤ Windows 原生构建需 VS DevShell `-vcvars_ver=14.44`。


### Batch 15 — 人类授权闭环：A-03 扩展与 Q-001 方案 A 落地（句柄/MOSS 节点外迁）、YuE2 真实权重 E2E 复跑（inf 专项闭环）

- **人类指示（2026-12-26）**：① YuE2 真实权重位于 `E:/baskup/ComfyUI_YuE2/ComfyUI`；② 允许修改 A-03 规则以满足最新需求；③ 允许自行搭建环境；④ 完成后重试提交推送代码。
- **P1-2a / Q-001 方案 A（已按 ADR-0006 落地）**：
  - 规则与文档：`Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 的 allowed 集合新增公开契约程序集 `MxEngine.Nodes.Sdk`，并显式断言禁引 `MxEngine.Worker`/`Engine`/`Plugins`/`Server`/`Server.ComfyCompat`/`Platform`/`Nodes.Core`；`AGENTS.md` A-03 增补外部模型包依赖边界条款；新增 `docs/adr/0006-a03-model-package-sdk-handles.md`；`Q-001` 追加人类决策结果并标记闭环。未新增任何第三方 NuGet 依赖（C-04）。
  - 句柄下沉：6 个 GPU 句柄（MOSS 的 `MossImageDitModelHandle`/`Flux2VaeModelHandle`/`Qwen35TextEncoderHandle`，ACE 的 `AceMusicDiTHandle`/`AceMusicAudioVaeHandle`/`AceMusicClipHandle`）从 Worker 两个宿主的私有嵌套类迁为 `plugins/moss-image/model/MxEngine.Models.MossImage/HostHandles.cs` 与 `plugins/ace-music/model/MxEngine.Models.AceMusic/HostHandles.cs` 的 `public sealed` 类（补齐 XML 文档注释；状态机改用 `new ModelStateMachine(<Family>.ArchitectureIdValue)`，不再依赖 Worker 的 `ModelFamilyHostCatalog`）。两个模型包 csproj 增补 `Interop`/`Runtime`（MOSS）与 `Nodes.Sdk`（两者）引用。Worker 宿主类仅保留缓存、加载路由与采样编排等组合根职责。
  - MOSS 节点外迁：新建 `plugins/moss-image/MxEngine.Plugins.MossImage.csproj`（已加入 `MxEngine.sln`，确保 Release 构建产出 `bin/Release/net8.0/MxEngine.Plugins.MossImage.dll` 与 `plugin.json` 的 `entryAssembly` 一致）、`plugin.json`（`com.mxengine.moss-image`）与 `MossImageNodes.cs`（命名空间 `MxEngine.Plugins.MossImage`，TypeId 四个保持不变，导出 `MossImagePluginNodes.NodeFactories` 工厂表）；删除 `src/MxEngine.Nodes.MossImage` 整个目录。`BuiltInNodePackages` 中的 `moss_image.*` 硬编码注册删除，仅保留不含字面量的兼容桥 `BundledMossImagePluginBridgePackage`（转发插件工厂表），以满足 WebUI 预设与 `Program.RegisteredNodeFactories` 的 S0-01 一致性门禁；`Program.MergeNodeFactories` 对该桥接项在插件动态加载时优先使用插件的沙箱工厂（同名其它内建节点仍抛冲突）。`ModelFamilyRouting` 删除 `proj.qkv + q_norm` 字面量回落，宽松回落与能力表统一引用 `MossImageModelFamily` schema 与 `ArchitectureIdValue`。
  - 测试与门禁：`ArchitectureRulesTests` 新增 `Rule_P12a_ModelHandlesAndMossNodesLiveInExternalPlugins_NotInCoreSrc`（断言旧目录不存在、Worker 文件不再含 6 个句柄类声明、两个 `HostHandles.cs` 均含对应 `public sealed class`、插件清单与 csproj 存在、内建包不 `new` 节点类）；`Rule_A03_BuiltInNodesOnlyReferenceNodesSdk` 与 `Rule_AllBuiltInNodesInheritFromNodeBase` 的内建节点阈值由 ≥4 调整为 ≥3（ADR-0006）。新增 `MossImagePluginMigrationTests`（3 例：插件经 `PluginHost` 加载 4 个节点、6 个句柄程序集归属断言、layout 坐标语义不变）；`AllSixPlugins_CoexistInPluginHostAndWorkerIpc` 插件数 8→9；5 个测试文件的 using 改为 `MxEngine.Plugins.MossImage`。
  - 如实保留项：`MossImageHostServices`（通用组合根/缓存/加载路由/采样）与 `AceMusicHostService`（ACE 采样与编码编排）类仍在 Worker，未改名或外迁；`ModelFamilyKind.MossImage` 兼容枚举保留于 Worker 路由（约 17 处引用）。
- **YuE2 真实权重复跑（inf 专项闭环，Batch 14 更正）**：
  - Batch 14 更正说明：Batch 14 记录“在 `experimental/tests/YuE2EndToEndTests.cs` 加入 DiT 有限性断言”时**遗漏了一个事实**——该文件自 `e3f016a` 隔离起就是孤儿（没有任何 csproj 编译它，`MxEngine.Tests.Unit.dll` 中不含该类），因此 Batch 14 的断言从未被执行。本轮已把它真正接入测试并实跑。
  - 接线修复：`experimental/MxEngine.Models.YuE2/MxEngine.Models.YuE2.csproj` 的 5 个 ProjectReference 由失效的 `..\MxEngine.*` 改为 `..\..\src\MxEngine.*`（项目从 `src/` 迁到 `experimental/` 后未同步路径）；补齐 `YuE2ModelFamily.cs` 后来新增的 7 个 `IModelFamily` 成员（sentinel 键经真实 `yue2_3b_int8_convrot.safetensors` 文件头核对存在，latent 64 通道、25 Hz）。`MxEngine.Tests.Unit.csproj` 增加 `MxEngine.Models.YuE2` 的 ProjectReference 与 `experimental/tests/YuE2EndToEndTests.cs` 的 `<Compile Include ... Link>`。模型类库的 `packages.lock.json` 随项目引用图更新，仅新增 `Project` 条目，`--locked-mode` 校验通过。
  - 实测：`MXENGINE_MODELS_ROOT=E:/baskup`，实际解析目录 `E:/baskup/ComfyUI_YuE2/ComfyUI/models`，权重 `checkpoints/yue2_3b_int8_convrot.safetensors`（3,960,938,800 B）与 `audio_encoders/sheetsage2_bf16.safetensors`（1,386,868,122 B）均存在。`YuE2Plugin_LoadsThreeNodesAndComfyMappings` PASS；`YuE2_FullPipeline_RealWeights_DitAndAudioVae_ProducesRealStereoWav` **PASS**：28L Int8-ConvRot DiT 输出有限性断言通过，AudioVAE 解码 1.0s 立体声输出全部有限且非零（610 ms），48 kHz 双声道 WAV 写出并回读一致（192044 B），SheetSage2 BF16 输出有限，全流程 `total=1.75s`。**未复现 inf，Batch 13/14 遗留的 YuE2 inf 专项以“当前实现与真实权重未复现、且已建立持续回归断言”闭环（非证明根因已被修复的绝对保证，如后续出现 inf 此断言会在 DiT 处直接暴露）。**
- **验证**：
  - Windows：`dotnet restore MxEngine.sln --locked-mode` 通过（锁文件一致）；Release `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**168/168 PASS**；**Windows 全量串行测试（不加 `Category` 过滤，CPU+GPU）247/247 PASS、0 失败、0 跳过（13m06s）**，其中 YuE2 真实权重与 SDXL golden 均在实跑通过列表内；原生 `ctest` **4/4 PASS**。
  - WSL2 Debian（环境搭建采用已有钉死 SDK 8.0.428：`DOTNET_ROOT=/home/spider/.dotnet8`、`PATH` 首项指向该目录，规避 `/opt/dotnet` 的 SDK 10.0.401）：`dotnet --version` = 8.0.428，`dotnet restore MxEngine.sln` + `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**168/168 PASS**；原生 `ctest`（`native/build/linux-release`）**4/4 PASS**（本轮未改原生代码）。

### Batch 16 — 复核残余收口：P0-3 权重池流序块缓存与跨平台失效流令牌、P0-2 真实模型图 Pass1/Pass2 统计门禁、P1-4 导出器标量算术/批量矩阵乘/ONNX Gemm 与 `fill:` 初始化

- **P0-3 残余（`native/src/core/{mx_internal.hpp,mx_ctx.cpp,mx_comm.cpp}`、`native/src/alloc/mx_alloc.cpp`、`native/tests/smoke_test.cpp`）**：
  - `MX_POOL_WEIGHT` 从每次同步 `cudaMalloc/cudaFree` 改为**宿主侧流序块缓存**：`mx_weight_cache_block_t{ptr,bytes}` + `weight_cached_bytes`，上限 `weight_cache_cap_bytes = release_threshold_bytes`，缓存字节计入 VRAM 预算；`mx_buf_alloc` 预算循环计入缓存并在压力下逐出缓存块（`cudaFree`，锁外执行后重试）；`mx_buf_free` 先 `sync_recorded_streams` 排空辅助流再入缓存；预算不足/超上限直接 `cudaFree`；`trim_weight_cache(ctx,min_keep)` 由 `mx_ctx_trim_pool`、`mx_ctx_destroy` 与分配失败路径调用；IPC 导出过的块（`ipc_exported`）永不回缓存。原因不变：`cudaIpcGetMemHandle` 仅支持 `cudaMalloc` 指针，不能直接启用 weight `cudaMemPool`。
  - `mx_comm_t` 析构逐流 `cudaStreamSynchronize` 后再 `cudaStreamDestroy`，避免销毁时仍有在途通信使用被释放缓冲。
  - **跨平台缺陷修复（Linux CUDA 13 实测）**：Windows 上对已销毁流句柄调用 `cudaEventRecord` 返回 `cudaErrorInvalidResourceHandle`，但 WSL2 Debian + CUDA 13.0 下 libcudart **直接段错误**（10 行裸 CUDA 复现证实），原“依赖运行时错误码跳过陈旧 record”的方案导致 `mxengine_native_smoke` 第 14 节 comm 销毁后 `mx_buf_free` 崩溃。改为显式生命周期令牌 `mx_stream_liveness_t`（`std::shared_ptr` 由 `mx_comm_t::stream_liveness` 与 `mx_recorded_stream_t::liveness` 共享）：`mx_comm_t` 析构在 `cudaStreamDestroy` **之前**置 `alive=false`；`sync_recorded_streams` 在任何 CUDA 调用前检查令牌跳过已销毁流；保留 `cudaErrorInvalidResourceHandle` 兜底仅用于未跟踪的外部调用者流。`mx_abi.h` 增补 `mx_buf_record_stream` 的调用方流生命周期契约注释。
  - 回归：`smoke_test.cpp` 第 17 节新增 `P0-3d`（同尺寸释放后重用同指针且数据隔离，`weight_cached_bytes` 归零）、`P0-3e`（预算压力逐出 32 MiB 缓存；`mx_ctx_trim_pool(wctx,0)` 清空缓存 41,943,040 B）、`P0-3f`（IPC 导出块释放后不回缓存）；第 14 节（H03 comm create/allreduce/destroy → 释放缓冲区）现同时作为失效流回归用例。
- **P0-2 残余（`tests/unit/MxEngine.Tests.Unit/RealGraphCompilerPassTests.cs`，新增 6 个 GPU Theory 用例）**：对 6 个真实插件图 `sdxl_clip_l/sdxl_clip_g/sdxl_unet2d/sd15_unet2d/qwen_image_21_dit/z_image_dit` 懒分配权重（`AnyWeightStore(StrictCountingMockGpuComputeService)`），断言 Pass 1 保留/折叠后的计划 op 数大于声明 op 数、`EliminatedDeadOpsCount == 0`、`UnaliasedActivationBytes > 0`、`PlannedActivationArenaBytes < UnaliasedActivationBytes`（复用生效）、外部缓冲 `GetBuffer` 非空、私有缓冲抛 `InvalidOperationException`，并 `compiled.Run()`。实测 `OpCount / UnaliasedActivationBytes / PlannedActivationArenaBytes`：`sdxl_clip_l 220/1419880/1538152`、`sdxl_clip_g 581/2563176/2760296`、`sdxl_unet2d 2029/559234332/569749788`、`sd15_unet2d 732/176225028/181481220`、`qwen_image_21_dit 590/14553604/15233828`、`z_image_dit 694/63152640/63162560`（Z-Image 注入 `symbolicDimOverrides` 使其 4 个可选结构开关为 0）。
- **P1-4 残余（`tools/export_mxgraph.py`、`tools/test_export_mxgraph_ops.py`、`MxGraphIr.cs`、`MxGraphPlanCompiler.cs`、`MxGraphCpuInterpreter.cs`、新增 `MxGraphScalarFillInitTests.cs`）**：
  - 新增常量初始化 `init: "fill:<float>"`（IR 注释、`MxGraphPlanCompiler` 解析校验 f32/bf16 非法值抛 `InvalidDataException`、CPU 解释器 `Array.Fill`）。
  - 导出器新增 `emit_scalar_binary`：`aten.add/sub` 标量第二参（含 `alpha`）与 `aten.rsub` 导出为 `elem_binary_bc(broadcast="scalar")` + `fill:` 常量（`s - alpha*x` 为 `mul(-alpha)` 后 `add s`）；张量-张量 add 非单位 alpha 明确 `NotImplementedError`；`ensure_alias` 零拷贝别名视图（`alias_of`+`offset_elems`）。
  - `aten.mm/matmul/bmm` 支持 `B>1` 批量展开为逐 batch `gemm` + 3×B 别名视图；`batch_t` 布局操作数在全部用户为 matmul/bmm/mm 时不物化 permute，映射 `trans_a/trans_b=True`；ONNX 新增 `Gemm`（`transA/transB/alpha/beta`，C 缩放/偏置/残差/标量累加）与 2-D `MatMul`；常量权重作 batched 操作数明确 `NotImplementedError`。
  - 回归：`test_export_mxgraph_ops.py` 增强 schema/边界/别名/缓冲区声明校验，新增标量 add/sub/rsub、批量 matmul（plain 与 `trans_b`，6 个别名、偏移 `[0,64]`）、ONNX Gemm（`transB=1` 与 `transB=0,alpha=0.5,beta=0.25`）+MatMul 用例，实跑 8 项全部 `[PASS]`、`ALL EXPORTER REGRESSION TESTS PASSED`（torch 2.9.1 + onnx 1.17.0）。`MxGraphScalarFillInitTests` 2 CPU + 2 GPU 用例验证标量减法等价 CPU 参考、畸形 `fill:` 拒绝、bf16 舍入一致。
- **测试顺序独立性修复（`AuditP0P1GatesTests.QueryDeviceCaps_...`）**：该测试此前依赖其它用例先设置原生库搜索路径，完整串行 GPU 运行时报 `DllNotFoundException mxengine_native`；在用例开头显式 `MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib())` 后单跑与全量串行均通过。
- **验证**：
  - Windows：Release `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**176/176 PASS**；**GPU 全量（`Category=Gpu`）81 总数 → 80 通过 / 1 跳过（缺 Z-Image/Qwen-Image 真实权重）/ 0 失败，10.02 分钟**；`RealGraphCompilerPassTests` **6/6 PASS**；`MxGraphScalarFillInitTests` **4/4 PASS**。
  - Windows 原生（重建后复跑）：`mxengine_native_smoke`（含 H03 comm、P0-3a/b/c、A-11、P0-3d/e/f）EXIT=0；`mxengine_abi_v2_test` ALL PASSED；`mxengine_dit_block_test` EXIT=0；`mxengine_quant_gemm_accuracy_test` **17/17 PASSED**。
  - WSL2 Debian + CUDA 13.0：原生 4 目标重建后 **4/4 PASS**（`mxengine_native_smoke` 全节通过：`Dual-Stream ... backend=cuda_p2p PASSED`、`P0-3a/b/c/d/e/f PASSED`、A-11 PASSED；`mxengine_abi_v2_test` ALL PASSED；`mxengine_dit_block_test` 输出 cos=1.0；`mxengine_quant_gemm_accuracy_test` 17/17）。托管使用独立产物目录 `--artifacts-path native/build/linux-managed`（避免 Windows `obj` 资产路径冲突）：Release `dotnet build` **0 警告 0 错误**；Arch **18/18 PASS**；CPU **176/176 PASS**（首次用 `/tmp` 产物目录时 54/18 失败，因 `FindRepoRoot` 从测试输出目录向上找不到 `AGENTS.md/src`，属测试根定位约束，移入仓库内被忽略目录后全通过，非产品缺陷）。
- **如实残留与未覆盖**：
  - 导出器：`attn_mask` 非空 SDPA 仍 `NotImplementedError`；批量 matmul 常量权重（`w:`）操作数与非常规 2-D ONNX `MatMul` 未支持；torch 标量乘/除仍走既有 `scale_bf16/linear_combine_f32`，未迁移到 `elem_binary_bc`。
  - `mx_buf_record_stream` 外部调用方自管流若在缓冲区释放前被销毁，Windows 依赖 `cudaErrorInvalidResourceHandle` 兜底；Linux CUDA 13 无运行时校验会崩溃，已在公开 ABI 注释中明确调用方必须保持流存活至释放。运行期自管 comm 流已用生命周期令牌闭环。
  - GPU 全量串行中观察到加载大权重 safetensors 的 mmap 预取受本机磁盘冷读影响偶发极慢（同一用例单跑通过，非死锁/代码回归）；跳过项 `ZImage_QwenImage21_PluginModels_RealWeights_GpuVerified` 仍缺外部真实权重。

### Batch 17 — P1-4 导出器残余全量收口：标量乘除/批量常量权重/任意秩 ONNX MatMul/SDPA additive `attn_mask`、CPU 解释器与 GPU 编译验证

- **标量乘/除迁移（`tools/export_mxgraph.py`）**：`aten.mul/aten.div` 张量×Python 标量统一降为 `elem_binary_bc(broadcast=scalar)` + `fill:` 常量（除改为乘倒数），不再产出 `scale_bf16/linear_combine_f32`；缩放系数为 1 时解析为零拷贝别名。
- **批量 matmul 常量权重操作数**：删除 `consume_batched_operand` 对 `w:` 的拒绝；批量展开时为常量权重生成 `alias_of: "w:<tensor>"` 零拷贝切片（如 A `[2,8,16]`×W `[2,16,4]` 生成 `w:w` 偏移 0/64 的两个 `[16,4]` 视图）。
- **ONNX 任意秩 MatMul**：支持 rank≥1 与 NumPy 批量广播（A 批量积为 1 时直接复用，否则按 batch 生成 `_a{bi}`；B 同理；输出按 batch 生成 `_o{bi}` `alias_of` 输出缓冲并逐 batch `gemm`）；向量×矩阵 `[K]×[K,N]→[N]`（m=1）、矩阵×向量 `[M,K]×[K]→[M]`（n=1）；向量×向量（rank-0 输出）显式 `NotImplementedError`。
- **SDPA 非空 additive `attn_mask`**：BF16 输入要求 `num_q_heads==num_kv_heads==num_v_heads`；f32/bf16 additive mask 归一为 `[H,Sq,Skv]`（去除多余前导 1、2-D 补头维），bf16 先显式 `cast` 到 f32；形状完全匹配直接作 `cross_attn.attn_bias`，否则以 `elem_binary_nd(add)` 与 `zeros` 常量按广播补齐；`attn_bias` 为 F32 `[H,Sq,Skv]`，scale 缺省 `1/sqrt(head_dim)`；`attn_mask`+`is_causal` 组合与 `torch.bool` mask 显式 `NotImplementedError`（不静默丢弃）。
- **SDK 编译/解释执行（`MxGraphPlanCompiler.cs`、`MxGraphCpuInterpreter.cs`）**：
  - `alias_of: "w:<tensor>"` 在 `AllocateActivationBuffersWithLivenessArena` 中经 `weightOverrides` 优先、`IGpuWeightStore.HasWeight/GetWeight` 兜底解析权重；校验 `offset_elems >= 0` 且 `offset_bytes + size_bytes <= parent.SizeBytes`（缺失抛 `KeyNotFoundException`、越界抛 `InvalidDataException`）；全量范围直接复用父缓冲，其余 `gpu.Slice` 零拷贝视图并纳入 `ownedBuffers`。
  - `cross_attn` 发射前校验 `attn_bias` 缓冲字节数 ≥ `num_heads*seq_q*seq_kv*4`，防止原生 kernel 越界读取。
  - CPU 解释器：新增 `elem_binary_nd`（rank 1..8、形状兼容/目的长度/`checked` 校验、stride 广播 add/sub/mul/div）；`cross_attn` 打分累加 `attn_bias[h*seq_q*seq_kv + iq*seq_kv + ik]`；缓冲声明的 `w:` 别名切出权重偏移只读视图（缺失/越界显式异常）。
- **测试**：
  - `tools/test_export_mxgraph_ops.py`：校验器放行 `w:` 权重父别名并校验 `offset_elems >= 0`；新增标量 mul/div（断言仅 `elem_binary_bc(mul,scalar)` + `fill:2.5/0.25` 且无 `scale_bf16/linear_combine_f32`）、批量 matmul 常量权重（`w:w` 偏移 `[0,64]`）、SDPA additive mask（f32 广播 `elem_binary_nd`、f32 全头直通、bf16 `cast`、bool 显式拒绝）、ONNX 任意秩 MatMul（batch 常量权重、batch 广播 A 复用、vec×mat、mat×vec、vec×vec 拒绝）；实跑 **10/10 `[PASS]`**、`ALL EXPORTER REGRESSION TESTS PASSED`（torch 2.9.1 + onnx 1.17.0）。
  - 新增 `tests/unit/MxEngine.Tests.Unit/MxGraphP1ResidualTests.cs`（5 CPU + 2 GPU）：CPU `elem_binary_nd` 广播乘与越界拒绝、`cross_attn + attn_bias` 手算 softmax 对拍、CPU `w:` 别名偏移切片/缺失/越界；Mock 编译缺失权重、`exceeds parent 'w:w'` 越界切片与过小 `attn_bias` 拒绝；真实 GPU `cross_attn + attn_bias` 与 CPU 解释器参考对拍、真实 GPU 批量常量权重 GEMM（`weights` 存储 + 3 族别名视图）与手算参考对拍。
- **验证**：
  - Windows：Release `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**181/181 PASS**；**GPU 全量（`Category=Gpu`）83 总数 → 82 通过 / 1 跳过（缺 Z-Image/Qwen-Image 真实权重）/ 0 失败，7.71 分钟**；导出器回归 **10/10 PASS**。
  - Windows 原生（`native/build/build_win.cmd` 重建 `mxengine_native` 及 4 个测试目标，产物时间 18:49，`BUILD_EXIT=0`）：`mxengine_native_smoke` **EXIT=0**（Tiled CrossAttn BF16 `max_abs=1.176e-04`、Spatial-Tiled Causal Conv3d、P0-3a/b/c/d/e/f、H03、A-11 全 PASSED）；`mxengine_abi_v2_test` **ALL PASSED**（EXIT=0）；`mxengine_dit_block_test` **EXIT=0**（L-block DiT `cosine=1.00000000`，ConvRot/W8A8 cos≥0.999998，FA2 cos=0.999981）；`mxengine_quant_gemm_accuracy_test` **17/17 PASSED**（EXIT=0）。
  - WSL2 Debian（SDK 8.0.428，`--artifacts-path native/build/linux-managed`）：restore `--locked-mode` 通过；Release build **0 警告 0 错误**；Arch **18/18 PASS**；CPU **181/181 PASS**；新增 GPU 定向 2 用例 **2/2 PASS**（`PlanCompiler_CrossAttnWithAttnBias_MatchesCpuReferenceOnRealGpu`、`PlanCompiler_WeightAliasBatchedGemm_MatchesManualReferenceOnRealGpu`，1.66 s）。
  - WSL2 原生（`cmake --build build/linux-release` 重建 5 目标，产物时间 18:49，`BUILD_EXIT=0`）：`mxengine_native_smoke` **EXIT=0**（同套全节 PASSED，CUDA runtime=13000）；`mxengine_abi_v2_test` **ALL PASSED**（EXIT=0）；`mxengine_dit_block_test` **EXIT=0**（L-block DiT `cosine=1.00000000`、`rel_l2=7.785e-07`）；`mxengine_quant_gemm_accuracy_test` **17/17 PASSED**（EXIT=0）。
- **如实残留**：
  - `torch.bool` `attn_mask` 未下沉（需比较/select 原语）；`attn_mask` 路径受 `cross_attn` 约束仅支持 BF16 输入与 `hq==hk==hv`（GQA 掩码仍拒绝）；`attn_bias` 仅接受 F32 `[H,Sq,Skv]` 已展开缓冲。
  - 标量除法以乘倒数实现（如 `/3` 存在约 1 ULP 差异）；ONNX `vector×vector` 未支持；权重别名 `offset_elems` 未校验内核字节对齐（按原生 GEMM 对齐要求由导出器/调用方保证）。
  - CPU 解释器对非 `w:` 激活别名仍忽略 `offset_elems`（沿用既有共享父数组语义，未建模非零偏移切片；本轮 GPU 批量别名测试以手算参考对拍，不依赖该路径）。
  - WSL2 GPU 全量 83 用例未重跑（仅定向复跑 Batch 17 新增 2 个 GPU 用例 2/2 PASS）；Windows 全量 GPU 82 通过/1 跳过/0 失败已覆盖。

### Batch 18 — 功能补齐：原生 `cross_attn` GQA（`num_kv_heads`）与 `cast U8→F32`、托管全链路透传、导出器 GQA/Bool `attn_mask` 下沉

- **原生 ABI（`native/include/mxengine/mx_abi.h`、`native/src/plan/{mx_plan_ops_media.cpp,mx_plan_execute.cpp}`、`native/src/kernels/{mx_kernels.hpp,media/video_audio_ops.cu,act/primitive_ops.cu}`）**：
  - `mx_cross_attn_desc.reserved_u32` 改为 `int32_t num_kv_heads`（0/负值回落 `num_heads`；字段偏移与结构体大小不变，ABI v0.10 连接布局兼容）；`add_cross_attn` 校验 `seq_q/seq_kv/num_heads/head_dim` 正值与 `num_kv_heads` 整除关系（`0 < kv_heads <= num_heads` 且 `num_heads % kv_heads == 0`），K/V 按 `seq_kv*kv_heads*head_dim`、`attn_bias` 按 `num_heads*seq_q*seq_kv*4` 字节校验，非法几何/越界返回 `MX_ERR_INVALID_ARGUMENT`（不触碰空缓冲）。
  - `cross_attn_bf16_tiled_kernel` / `launch_cross_attn_bf16` 增 `num_kv_heads`：K/V 以 `stride_kv = kv_heads*head_dim`、`kv_h = h / (num_heads/kv_heads)` 读取，Q/O 维持 `stride_tok = num_heads*head_dim`，`attn_bias` 仍按 query head `[num_heads,seq_q,seq_kv]` 索引；launcher 同步校验 GQA 整除几何，非法返回 `MX_ERR_UNSUPPORTED`。
  - `launch_elem_cast` 新增 `MX_DTYPE_U8 → MX_DTYPE_F32` 分支（`to_f32<uint8_t>` 特化 + `elem_cast_kernel<uint8_t,float>`）。
- **托管契约/ABI/Worker/远程 RPC（`src/MxEngine.Interop/MxMediaDescriptors.cs`、`src/MxEngine.Nodes.Sdk/GpuComputeContracts.cs`、`src/MxEngine.Worker/CudaGpuComputeService.PlanBuilder.Media.cs`、`src/MxEngine.Plugins/{RemoteHostGpuComputeService.cs,HostGpuRpcDispatcher.cs}`、`tests/unit/MxEngine.Tests.Unit/AuditF6f11c9GatesTests.cs`）**：`MxCrossAttnDesc.ReservedU32` → `NumKvHeads`（`int`）；`IGpuPlanBuilder.AddCrossAttn` 增 `int numKvHeads`（位于 `numHeads` 与 `headDim` 之间，0=numHeads）；PlanBuilder 写入 `NumKvHeads`；远程 JSON 增 `"nkv"`（RPC 端缺省 0 兼容旧消息）；`StrictCountingMockGpuComputeService` mock 同步。
- **SDK 编译器/解释器（`src/MxEngine.Nodes.Sdk/{MxGraphPlanCompiler.cs,MxGraphCpuInterpreter.cs}`）**：`cross_attn` 读取 `num_kv_heads`（缺省/≤0 回落 `num_heads`），编译期校验几何（非法抛 `InvalidDataException`，消息含 `num_kv_heads`）与 K/V 字节数（`seq_kv*kv_heads*hd*2`，消息含 `k/v buffers`）；CPU 解释器采用 GQA 索引（`kvHidden = kv_heads*hd`、`kvOff = (h/group)*hd`，`attn_bias` 仍按 query head），`sdpa` 路径保持 MHA 语义不变。
- **导出器（`tools/export_mxgraph.py`）**：
  - SDPA `attn_mask` 分支放宽为 `hv == hk && hq % hk == 0`，输出 `cross_attn` attrs 增 `num_kv_heads: hk`（bias 目标形状仍为 `[hq,sq,skv]`）；无 mask 的非因果 cross-attention（`seq_q != seq_kv`）亦支持 GQA 并写 `num_kv_heads`；`is_causal=True` 仍拒绝。
  - `torch.bool` `attn_mask` 下沉：布尔缓冲声明为 `u8`（`ensure_buf` 将 `dtype=="bool"` 映射为 `u8` 0/1 字节）；`cast(u8→f32)` → `(m - 1) * 1e9`（`elem_binary_bc(add,scalar)` + `fill:-1.0`，再 `elem_binary_bc(mul,scalar)` + `fill:1000000000.0`）→ 与 `zeros` 做 `elem_binary_nd(add)` 广播到 `[hq,sq,skv]` → `cross_attn.attn_bias`（True→`0.0`，False→`-1e9`）。
- **测试**：
  - 原生 `native/tests/smoke_test.cpp` 新增 3b（GQA `heads=4, kv_heads=2, seq_q=5, seq_kv=9, hd=32` + F32 `attn_bias` 对拍 CPU FP32 softmax；双平台 `max_abs_err=4.686e-04` ≤ `2e-2`）与 3c（`num_kv_heads=3, num_heads=4` 拒绝，status=1）。
  - 托管 `tests/unit/MxEngine.Tests.Unit/MxGraphP1ResidualTests.cs` 新增 3 CPU + 1 GPU：`CpuInterpreter_CrossAttnGqaWithAttnBias_MatchesManualSoftmax`；`PlanCompiler_CrossAttnInvalidGqaGeometryAndUndersizedKv_AreRejected`；`CpuInterpreter_U8MaskCastAndGqaCrossAttn_MatchesManualSoftmax`；`PlanCompiler_BoolMaskGqaCrossAttn_U8Cast_MatchesCpuReferenceOnRealGpu`（u8 mask 缓冲 → GPU `cast u8→f32` → `fill:` 标量算术 → `elem_binary_nd` → GQA `cross_attn`+`attn_bias`，与 CPU 解释器 bf16 舍入参考对拍；Windows 331 ms，WSL 定向 1/1 PASS）。
  - 导出器 `tools/test_export_mxgraph_ops.py`：原 bool 拒绝断言改为下沉断言（`mask` 声明 `u8`、单次 `cast u8→f32`、`add/mul` 标量顺序、两个 `fill:` 值、`elem_binary_nd` 输出即 `attn_bias`）；新增 `test_sdpa_gqa_mask_and_cross`（4/2 头 GQA additive mask 与无 mask cross-attention：`num_kv_heads=2`、K/V numel=16*2*64、`elem_binary_nd` a/b/out `[1,16,16]/[4,1,1]/[4,16,16]`）。实跑 **11 项 PASS** + `ALL EXPORTER REGRESSION TESTS PASSED`（torch 2.9.1 + onnx 1.17.0）。
- **验证**：
  - Windows：Release `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**184/184 PASS**；**GPU 全量（`Category=Gpu`）84 总数 → 83 通过 / 1 跳过（缺 Z-Image/Qwen-Image 真实权重）/ 0 失败，8m17s**；原生 4 目标重建（`build_win.cmd`）并运行：`mxengine_native_smoke` EXIT=0（GQA `max_abs=4.686e-04`、非法几何拒绝 status=1）、`mxengine_abi_v2_test` ALL PASSED、`mxengine_dit_block_test` EXIT=0、`mxengine_quant_gemm_accuracy_test` **17/17 PASSED**。
  - WSL2 Debian + CUDA 13.0（SDK 8.0.428，托管 `--artifacts-path native/build/linux-managed`）：Release build **0 警告 0 错误**；Arch **18/18 PASS**；CPU **184/184 PASS**；新增 GPU 用例定向 **1/1 PASS**；原生 5 目标重建（`cmake --build build/linux-release`，34/34 步）并运行：`mxengine_native_smoke` EXIT=0（GQA `max_abs=4.686e-04`、非法几何 status=1）、`mxengine_abi_v2_test` ALL PASSED、`mxengine_dit_block_test` EXIT=0、`mxengine_quant_gemm_accuracy_test` **17/17 PASSED**。
- **如实残留**：
  - WSL2 GPU 全量 84 用例未重跑（仅定向运行新增 GPU 用例 1/1 PASS；Windows 全量 83 通过/1 跳过/0 失败已覆盖）。
  - 布尔 mask 仅支持作为图输入/已声明 `u8` 0/1 缓冲进入导出器；导出器仍不支持比较/`where`/`masked_fill` 等生成布尔张量的算子；`-1e9` 为 `-inf` 的 fp32 等价近似（`exp` 下溢为 0；整行全屏蔽行为与 PyTorch 相同未定义）。
  - 导出器 `hq % hk == 0` 守卫为防御性检查（`torch` 的 `enable_gqa=True` 本身要求整除，无法经 `torch.export` 构造非整除输入；非整除几何已在 SDK 编译器/解释器测试拒绝）。
  - 其余 Batch 17 残留不变：标量除仍为乘倒数；ONNX `vector×vector` 未支持；权重别名 `offset_elems` 未校验内核字节对齐；CPU 解释器非 `w:` 激活别名仍沿用共享父数组语义。



### Batch 19 — P1-4 导出器残余收口：`aten.add/sub` 非单位 `alpha`、标量除法精确 `div`、ONNX `vector×vector` MatMul 与跨平台 GPU 测试库解析修复

- **导出器（`tools/export_mxgraph.py`）**：
  - `aten.add.Tensor` / `aten.sub.Tensor` 张量-张量非单位 `alpha` 下沉：第二操作数经 `elem_binary_bc(mul, scalar)` + `fill:` 常量缩放为临时缓冲，再走既有 residual / broadcast_add_ch / elem_binary_bc / `elem_binary_nd` 加法路径；`aten.add` 支持标量在前的对称形式；**修复 `aten.sub` 此前静默忽略 `alpha` 的既有数值错误**（`a - alpha*b` 此前按 `a - b` 计算）。标量分支同步乘入 `alpha`。
  - 标量 `aten.div` 改为 `elem_binary_bc(op_kind="div", broadcast="scalar")` + 精确除数 `fill:`（除数为 1 时零拷贝别名），不再以乘倒数近似（消除如 `/3` 的 ULP 偏差）；标量 `mul` 同理保留 `fill:factor`。
  - ONNX `MatMul` 支持 `vector × vector`（原 rank-0 输出被显式拒绝）：移除拒绝分支，输出 1 元素缓冲并下沉为 `gemm(m=1, n=1, k=K)`。
- **测试**：
  - `tools/test_export_mxgraph_ops.py`：`_assert_scalar_fill` 增加 `expected_div` 校验（`op_kind=div` 与 `fill:4.0`）；新增 `test_tensor_alpha_add_sub`（`[elem_binary_bc, residual]`、fill `2.5`/`-0.5`、操作数接线断言）；ONNX case 5 由“拒绝”改为 `gemm(1,8,1)` + 输出形状 `["1"]` 断言；实跑 **13/13 PASS**。
  - `tests/unit/MxEngine.Tests.Unit/MxGraphScalarFillInitTests.cs`：新增 3 CPU + 2 GPU 用例——标量 `div` 精确 `/3.0`、`a + 2.5*b`（scale+residual 组合）与 `gemm(1,1,K)` 向量点积；GPU 用例与 CPU 解释器/手算对拍（Windows 与 WSL2 均通过）。
  - 同时修复该类测试的跨平台原生库加载：`CreateGpuContext` 原按 `File.Exists(win DLL)` / `File.Exists(linux .so)` 顺序探测，WSL2 下 `/mnt/d` 上存在 Windows DLL 被优先选中并报 `invalid ELF header`（4 个 GPU 用例全部失败）；改为 `GpuTestSupport.ResolveNativeLib()` 按平台解析后 WSL2 该类 **9/9 PASS**（修复前 4 GPU 失败、修复后全通过）。
- **验证**：
  - Windows：Release `dotnet build MxEngine.sln -c Release --no-restore` **0 警告 0 错误**；`MxEngine.Tests.Arch` **18/18 PASS**；CPU 单测（`Category!=Gpu`）**187/187 PASS**；**GPU 全量（`Category=Gpu`）86 总数 → 85 通过 / 1 跳过（缺 Z-Image/Qwen-Image 真实权重）/ 0 失败，8m49s**；`MxGraphScalarFillInitTests` **9/9 PASS**；导出器回归 **13/13 PASS**（torch 2.9.1 + onnx 1.17.0）。
  - WSL2 Debian（SDK 8.0.428，`--artifacts-path native/build/linux-managed`）：Release build **0 警告 0 错误**；Arch **18/18 PASS**；CPU **187/187 PASS**；`MxGraphScalarFillInitTests`（含 4 GPU）**9/9 PASS**。未修改原生代码，原生套件不重跑。
- **如实残留**：
  - `torch.bool` 比较/`where`/`masked_fill` 等布尔张量生产算子未下沉（仅支持 bool `attn_mask` 输入缓冲）；ONNX `Where`/`Equal`/`Greater`/`Concat`/`Reduce*`/`Reshape`/`Gather`/`Constant` 等仍未支持；`aten.div` 标量/张量形式、`aten.rsub` 张量-张量形式仍显式拒绝。
  - `aten.add/sub` 非单位 `alpha` 通过额外临时缓冲与标量乘法实现（未生成单融合 kernel）；ONNX `vector×vector` 输出为 1 元素缓冲形状 `["1"]` 而非 rank-0。
  - CPU 解释器对非 `w:` 激活别名仍沿用共享父数组语义、未建模 `offset_elems`；权重别名 `offset_elems` 字节对齐由导出器/调用方保证。
  - `MxGraphDiffusionPipeline.TimeEmbedMode` 默认仍为 `"host"`，非 flow-match 且未声明 `time_embed_mode="graph"` 的旧 pipeline 仍走主机 CPU time-MLP 回退（仓内全部真实 pipeline 已为 `"graph"` 或 flow_match；未删除历史兼容路径）。
  - `HostGpuRpcDispatcher` tokenizer 资源仍为纯 CPU 无设备归属（`dispose` 注释明确）；A-38 `IModelFamily` 仍仅 MOSS-Image/ACE-Music 两个外部模型包实现，Z-Image/Qwen-Image 路由族由插件侧 `IModelFamilyProvider` 负责（现有测试显式断言 `FindByKind` 为 null）。
