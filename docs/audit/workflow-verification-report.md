# MxEngine 全工作流测试与验证报告

> **测试日期**：2026-12-17
> **测试环境**：Windows / NVIDIA RTX 4090 (sm_89, 24564 MiB, 驱动 621.14) / CUDA 13.3 / .NET 8.0.428
> **代码基线**：`D:\AI\convert\ComfyUINative\MxEngine`（当前工作树，含 `docs/audit/remediation-log.md` 全部 6 批修复）
> **权重来源**：MOSS-Image/VAE/TE（`D:\AI\ComfyUI_MOSS-Image-V3`）、LongCat/MiniMax（本地）、Z-Image/Qwen-Image/YuE2（`E:\baskup`，移动固态盘，测试期间已挂载）
> **验证方法**：① 全量 `dotnet test`（架构 + 单元，含真实 GPU 权重）；② L0 native smoke；③ 通过 NDJSON IPC 直接驱动 `MxEngine.Worker` 逐条提交 4 个内置预设工作流，检查真实 PNG 产物；④ 源码交叉审计（节点语义 / worker 服务接线 / 前后端契约）。

---

## 0. 结论摘要（TL;DR）

| 维度 | 结论 |
|---|---|
| 自动化测试 | **全绿**：架构 9/9、单元 51/51；补挂载 `E:\baskup` 后，5 大模型家族的真实权重 GPU kernel smoke **全部真正执行并通过** |
| MOSS-Image 工作流 | **生产级可用**：4 个内置预设中 3 个直接端到端产出真实 PNG；img2img 需前置种子图（设计依赖，非崩溃） |
| 其余 5 大模型家族 | **工作流不可用**：kernel 真实存在且已验证，但 **Worker 侧没有对应的模型加载器与采样服务**，`core.ksampler` 只接受 MOSS-Image handle；节点产出全零 latent 或占位字符串，无法端到端产出真实图像/视频/音频 |
| 最严重发现 | **P0**：README「成熟度矩阵」宣称 5 大新模型「Worker 已接入」，但真实链路中 `zimage.nunchaku_dit_loader` 等加载器会把非 MOSS 权重强行包装成 `MossImageDitModelHandle`，导致加载失败或产出无意义结果 |
| 测试可信度缺陷 | **P1**：`ZImage_QwenImage21_YuE2_RealWeights_KernelSmoke_GpuVerified` 在权重缺失时静默 `return` 并被计为「通过」（本次首次运行 47ms 即为此类假通过；挂载 E 盘后 13s 真跑） |

**一句话**：MOSS-Image 单模型链路是真工程；其余 5 个模型是「可编译、kernel 真跑、但工作流层断链」的半成品，README 的成熟度矩阵对 Worker 接入程度存在**过度声明**。

---

## 1. 测试范围：MxEngine 支持的工作流清单

从 `wwwroot/js/nodes.js`（37 个前端节点类型）、`MxEngine.Worker/Program.cs`（`s_nodeFactory` 37 项）、`app.js`（4 个内置预设）与 README 成熟度矩阵交叉确认，MxEngine 声称支持的工作流共 **6 大家族 + 4 个内置预设**：

### 1.1 内置预设工作流（app.js `PRESETS`，可直接点击运行）

| ID | 标题 | 节点数 | 链路 |
|---|---|---|---|
| `moss_8step_dmd` | MOSS-Image 8-Step DMD (1024×1024) | 10 | TE + DiT + LoRA + 空 latent → KSampler(8,cfg1) → VAE decode → save |
| `moss_50step_cfg3` | MOSS-Image Official 50-Step CFG=3 | 9 | TE + DiT → KSampler(50,cfg3,skip22) → VAE decode → save |
| `moss_img2img` | MOSS-Image Img2Img (VAE Encode) | 11 | load_image → VAE encode → KSampler(denoise0.65) → VAE decode → save |
| `moss_layout` | MOSS-Image Layout Control | 11 | layout_prompt(JSON→yxyx) → TE → KSampler → VAE decode → save |

### 1.2 模型家族（6 个）

MOSS-Image（生产级）、Z-Image、Qwen-Image 2.1、LongCat-Video-Avatar、MiniMax-H3-V8、YuE2。

---

## 2. 测试结果（逐项）

### 2.1 自动化套件

| 测试集 | 结果 | 关键项与实测数据 |
|---|---|---|
| `MxEngine.Tests.Arch` | **9/9 通过** | 分层约束、C10 unsafe 隔离、C23 平台判断隔离、A03/A38 节点与 IModelFamily 守卫全部通过 |
| `MxEngine.Tests.Unit` | **51/51 通过**（4分27秒） | 见下表 |
| 首次运行注意 | — | `MultiModelFamiliesGpuTests...KernelSmoke...` 仅 **47ms** —— 因 `E:\baskup` 未挂载，走了 early-return 跳过分支（详见问题 P1-01） |
| 补挂载 `E:\baskup` 后重跑 | **2/2 通过（13s 真跑）** | Z-Image 30L：`tDiff(100 vs 900)=1820.0`, finite=True；GGUF 453 张量 GPU 反量化 OK；Qwen-Image 32L 297ms；YuE2 28L 5.3ms；SheetSage2 0.9ms |
| L0 native smoke | **通过** | RTX 4090 sm_89, VRAM 24563MiB, CUDA runtime 13050；Spike1 GEMM 相对误差 3.6e-7（阈值 1e-5） |

**真实权重 / 端到端关键测试**（均在 RTX 4090 上实际执行）：

| 测试 | 耗时 | 性质 |
|---|---|---|
| `EndToEndT2IPipelineTests.FullZeroPythonT2IDag...` | 1m13s | **真 E2E**：3 模型同时常驻 + 4 步采样 → 256×256 真 PNG |
| `S1Profile1024Tests.S1_1024x1024_8StepDmd...` | 21s | **真 E2E**：1024×1024 8 步 DMD 出图与逐阶段 profiling |
| `Qwen35TextEncoderRealWeightTests...` | 34s | 真权重 TE 编译 CUDA Graph |
| `MossImageDitRealWeightTests...` | 3s | 42 层 DiT 真权重确定性 |
| `VaeRoundTripRealWeightTests...` | 311ms | VAE 编解码往返（高 PSNR） |
| `LoraWeightPatchRealWeightTests...` | 12s | 8 步 DMD LoRA 只读叠加 |
| `LongCatAvatar...KernelSmoke...` | 1m21s | 真权重 kernel 冒烟（Whisper/UMT5/DiT/Wan VAE） |
| `MiniMaxH3...KernelSmoke...` | 39s | 真权重 kernel 冒烟（Qwen3VL/FL2VA/SolVAE/AudioVAE） |
| `MultiModelFamilies...KernelSmoke...` | 13s（补权重后） | Z-Image/Qwen-Image/YuE2 真权重 kernel 冒烟 |

### 2.2 内置预设工作流端到端实测（Worker NDJSON IPC 直驱）

方法：启动 `MxEngine.Worker --ipc`，按 WebUI 真实行为用 `widgetSpecs.default` 补全 widget 后提交，检查 `core.save_image` 产物。为控制时长统一降到 256×256、采样步数上限 4 步（不改变拓扑与语义）。

| 预设 | 结果 | 耗时 | 产物 |
|---|---|---|---|
| `moss_8step_dmd` | ✅ 成功 | 78.5s（含首次 CUDA Graph 编译） | 256×256 PNG, 164,269 B |
| `moss_50step_cfg3` | ✅ 成功 | 0.53s（图已编译，缓存命中） | 256×256 PNG, 167,643 B |
| `moss_layout` | ✅ 成功 | 0.34s | 256×256 PNG, 120,945 B |
| `moss_img2img` | ⚠️ 首次失败，补种子图后成功 | 4.2s | 256×256 PNG, 164,178 B |
| 未补 widget 默认值的对照组 | ❌ 4/4 失败 | — | `Missing or invalid input port 'text_encoder_path' / 'layout_json'`（见问题 P1-02） |

三个直接成功的 PNG 为本地验证证据（`MxEngine/output_preset_test/*.png`，未入库）。

---

## 3. 发现的问题汇总

### P0（阻断级）

#### P0-01　5 大新模型家族「Worker 已接入」名不副实 —— 工作流无法端到端运行
- **证据**：
  - `src/MxEngine.Worker/MossImageHostServices.cs:15` —— 全工程唯一的 `IDiffusionSamplerService` 实现是 `MossImageHostServices`。
  - 同文件 `:109-112` —— `Sample()` 首行 `if (model is not MossImageDitModelHandle) throw new InvalidOperationException(...)`，**任何非 MOSS handle 都被拒绝**。
  - 同文件 `:43-50` —— `LoadDiffusionModel()` 无条件 `new MossImageDitModelHandle(...)`，即 `zimage.nunchaku_dit_loader`（`MxEngine.Nodes.ZImage/ZImageNodes.cs`）加载 Z-Image GGUF/int8 权重时会被强行按 MOSS 结构解析。
  - `MxEngine.Worker/Program.cs:387-392` / `:246` —— 注入的服务只有 `MossImageHostServices` 与 `DefaultMediaCodecService`，无任何新家族的 loader/sampler。
  - `src/MxEngine.Models.{ZImage,QwenImage,LongCatAvatar,MiniMaxH3,YuE2}` 的 DiT Plan（`ZImageDitPlan`、`QwenImage21DitPlan` 等）虽可独立 `Create(...).Forward(...)`（kernel smoke 已验证），但**没有任何工作流节点调用它们**。
- **后果**：用户在 WebUI 拖出 Z-Image/Qwen-Image/LongCat/MiniMax/YuE2 工作流并运行，会在模型加载或 `core.ksampler` 处直接抛异常；即便前端节点注册齐全（`WorkerParityAndNodeSemanticsTests` 保证 type_id 存在），也无法产出真实媒体。
- **与已有审计/修复日志的关系**：2026-12-12 的 `mxengine_adversarial_code_audit.md [S0-01]` 指出「未接入 Worker」；`remediation-log.md` 声称以「注册 37 个节点 + `IModelFamily` + kernel smoke」修复。本次验证表明：**只修复了「节点能解析」这一层，真正的「模型加载 → 采样 → 解码」管线仍未接通**。README 成熟度矩阵称 5 个新模型「Worker 已接入」具有误导性。
- **建议**：要么（a）为每族实现 `IDiffusionSamplerService` 分支与专属 loader handle，把对应 `*DitPlan` 接入采样热路径；要么（b）在 README 明确标注这些家族为「kernel 级验证、非端到端工作流」，并在 WebUI 对相应节点加「实验性/不可执行」标识，避免用户误用。

#### P0-02　新模型家族的生成节点产出全零 latent / 固定桩数据
- **证据**：
  - `MxEngine.Nodes.LongCatAvatar/LongCatAvatarNodes.cs`（`avatar_to_video`）：`float[] data = new float[16*tLat*hLat*wLat]` 全零 latent，仅把 `ref_latent/audio_cond` 塞进 `ConditioningPayload.Metadata`。
  - `MxEngine.Nodes.MiniMaxH3/MiniMaxH3Nodes.cs`（`image_to_video` / `reference_to_video`）：`video_latent = new float[24*tLat*hLat*wLat]`、`audio_latent = new float[32*tLat]` 全零。
  - `MxEngine.Nodes.YuE2/YuE2Nodes.cs:55-63`：`SheetSage2AudioToAbcNode` 调 `enc.Encode(audio)` 却丢弃结果，返回**硬编码** ABC 串 `"X:1\nM:4/4\nL:1/8\nK:C\n| C2 D2 E2 F2 | G4 G4 |"`。
  - 同文件 `:89-95`：`YuE2GenerateAbcNode` 不调用任何模型，`return "% tags: {tags}\n..."`。
  - 同文件 `:124-143`：`YuE2GenerateMusicNode` 返回 `new ushort[64*2048]` 全零 conditioning。
  - `WorkerParityAndNodeSemanticsTests.ModifierAndConditioningNodes_PropagateRealParameters_NeverSilentNoOp` 只断言「参数被塞进 Metadata」，并不断言数值有效 —— 正是这类桩节点能通过测试的原因。
- **后果**：即便 P0-01 被修复，当前节点层的输出也无去噪意义；这些「工作流」是空转。
- **建议**：将这些节点降级为「conditioning/latent 初始化器」并如实命名；真正生成必须先接采样服务。移除硬编码 ABC/乐谱字符串，或明确标注为演示占位。

### P1（严重）

#### P1-01　GPU「真实权重」测试缺权重时静默跳过后仍报「通过」
- **证据**：`tests/unit/.../MultiModelFamiliesGpuTests.cs:115-131`：`ResolveModelsRoot()` 返回 null 或权重文件缺失时仅 `_output.WriteLine("Skipping...")` 然后 `return`，xUnit 计为 Passed。本次首次全量运行该测试 **47ms** 即通过；挂载 `E:\baskup` 后同一测试 **13s 真跑**。
- **后果**：CI/新环境中「51/51 全绿」可能掩盖 5 大模型家族 kernel 从未被验证。`remediation-log.md` 中「Windows 51/51 PASS」的说服力因此受限。
- **建议**：改为 `Assert.Skip`/`Skip.If`（如 xUnit v3 `Assert.SkipWhen`），或引入环境变量 `MXENGINE_REQUIRE_GPU_WEIGHTS=1` 时缺失权重即 fail；CI 矩阵显式区分「托管单测」与「GPU 权重回归」两个 job。

#### P1-02　内置预设依赖前端默认值补全，脱离 WebUI 提交即失败
- **证据**：`app.js` 的 4 个预设中 loader 节点 widgets 为 `{}`（如 `moss_8step_dmd` 的 `n1/n2/n4`）。未补默认值直驱 Worker 时 4/4 报 `Missing or invalid input port 'text_encoder_path'/'layout_json'`；按 `nodes.js` 的 `widgetSpecs.default` 补全后 3/4 成功出图。`Worker/Program.cs:364-371` 只对 `core.empty_latent` 做了服务端默认值兜底。
- **后果**：ComfyUI API 导入器生成的、或第三方直接经 `/prompt`、`/api/v1/workflow` 提交的 JSON，若省略 loader 路径 widget 会在 Worker 端失败；服务端缺少「按 NodeDescriptor 统一补默认值」的机制，默认值事实来源分散在前端 `nodes.js`。
- **建议**：Worker 在构造 `GraphNodeInstance` 时按节点声明的 `PortDescriptor`/descriptor 默认值统一补全（含 `text_encoder_path`、`layout_json`、`lora_path` 等），使前端与 API 提交行为一致。

#### P1-03　`moss_img2img` 预设硬编码上游产物路径，单独运行必失败
- **证据**：`app.js:180` 预设 `load_image` widget `image_path: 'output/moss_1024_dmd8.png'`，与 `moss_8step_dmd`（`app.js:125`）的 `save_image output_path` 相同。直接单独运行 img2img 报 `DirectoryNotFoundException: ...\output\moss_1024_dmd8.png`；预先放入种子图后成功（4.2s）。
- **后果**：用户点击该预设即失败，除非恰好先跑过 DMD 预设且未改输出路径；且与 `GET /api/v1/image` 的输出白名单目录耦合。
- **建议**：改用 WebUI  galleries 中的历史产物选择器，或把 load_image 默认值改为「自动取最近一次生成结果」并在缺失时给友好提示；至少在预设描述里注明前置条件。

#### P1-04　新模型节点硬编码在本仓库的软链接绝对路径，可移植性差
- **证据**：`tests/unit/.../LongCatAvatarGpuTests.cs:21-26` 把 `ResolveModelsRoot()` 写死为 `D:\AI\convert\ComfyUINative\ComfyUI_LongCat-Video-Avatar\...`。`MultiModelFamiliesGpuTests.cs:27-31` 已改用 `MXENGINE_MODELS_ROOT`，但 LongCat 测试没跟上（`remediation-log.md [P2-06]` 声称已消除硬编码路径，实际未覆盖该文件）。
- **后果**：其他机器/CI 上该测试要么跳过要么失败；与项目自身 `C-22`（双平台 CI）冲突。
- **建议**：统一改用 `MXENGINE_MODELS_ROOT`，默认回退到仓库相对软链接路径并做存在性检查。

### P2（一般）

#### P2-01　README 成熟度矩阵表述与代码事实不一致
- **证据**：`README.md:58-63` / `README_ZH.md:58-63` 的矩阵中 5 个新家族标注「Worker 已接入」「已实现 IModelFamily」；实际上线的只有节点 type_id 注册与 `IModelFamily` 空壳，采样/加载未接入（见 P0-01）。矩阵注明「完整 Golden 对齐待补齐」属实，但未说明「工作流不可执行」。
- **建议**：矩阵增加「端到端工作流可执行」列，MOSS=是，其余=否（kernel 已验证）。

#### P2-02　`GraphExecutor` 缓存命中导致「50 步」预设在测试中被降步后瞬时完成
- **观察**：`moss_50step_cfg3` 在测试脚本里被降到 4 步后 0.53s 完成并产出与 DMD 预设不同的 PNG（167,643 B）。这属于测试脚本降步 + 图缓存命中的正常行为，**非产品缺陷**，记录以免误读；正式验收应按预设原始 50 步运行。

#### P2-03　ComfyUI 导入器对 passthrough 修饰符节点的全局状态处理
- **证据**：`workflow-importer.js:90-103` 用单一全局 `inheritedShift`/`inheritedSkipLayers` 收集所有 `ModelSamplingSD3`/`SkipLayerGuidanceDiTSimple`，再统一应用到全部 KSampler（`:289-299`）。若一张图含多个 DiT 分支且修饰参数不同，会互相污染。
- **建议**：把修饰参数按「模型输入来源」绑定到具体 KSampler，而非全局继承。

---

## 4. 验证覆盖度矩阵

| 工作流 / 家族 | 单元测试 | 真实权重 kernel | 端到端工作流实测 | 判定 |
|---|---|---|---|---|
| MOSS-Image（4 预设） | ✅ | ✅（DiT/TE/VAE/LoRA Golden 对齐） | ✅ 3/4 直出，1/4 需前置图 | **生产级可用** |
| Z-Image | ✅ 节点语义 | ✅（30L + RoPE/AdaLN + GGUF 453 张量） | ❌ 无 loader/sampler 接线 | kernel 验证，工作流不可用 |
| Qwen-Image 2.1 | ✅ 节点语义 | ✅（32L） | ❌ 同上 | 同上 |
| LongCat-Video-Avatar | ✅ 形状 + kernel smoke | ✅（Whisper/UMT5/DiT/Wan VAE） | ❌ 产出全零 latent | 同上 |
| MiniMax-H3-V8 | ✅ 节点语义 + kernel smoke | ✅（Qwen3VL/FL2VA/SolVAE/AudioVAE） | ❌ 产出全零 latent | 同上 |
| YuE2 | ✅ 节点语义 + kernel smoke | ✅（3B DiT + SheetSage2） | ❌ 硬编码 ABC / 全零 conditioning | 同上 |

---

## 5. 复现步骤（关键项）

```bash
cd D:/AI/convert/ComfyUINative/MxEngine

# 全量测试（挂载 E:\baskup 并设 MXENGINE_MODELS_ROOT 才能真跑新家族 kernel）
export MXENGINE_MODELS_ROOT='E:\baskup'
dotnet test MxEngine.sln -c Release -- xunit.parallelizeTestCollections=false

# 观察假通过：不设 MXENGINE_MODELS_ROOT 时该测试 47ms「通过」
dotnet test tests/unit/MxEngine.Tests.Unit/MxEngine.Tests.Unit.csproj -c Release \
  --filter "FullyQualifiedName~MultiModelFamiliesGpuTests" --logger "console;verbosity=detailed"

# 预设工作流直驱（需要按 nodes.js widgetSpecs.default 补默认值）
# 见本报告 §2.2 方法说明；本地证据产物见 output_preset_test/*.png（未入库）
```

**核心代码验证点**：
- `MossImageHostServices.cs:109` → `if (model is not MossImageDitModelHandle) throw ...`（P0-01 决定性证据）
- `MossImageHostServices.cs:43-50` → `LoadDiffusionModel` 无条件包装成 MOSS handle
- `YuE2Nodes.cs:62, 94, 137-138` → 硬编码 ABC / 全零 conditioning（P0-02）
- `MultiModelFamiliesGpuTests.cs:115-131` → 缺权重静默跳过（P1-01）
- `app.js:180` → img2img 硬编码输入路径（P1-03）

---

## 6. 附：证据文件

- 本地证据（未入库）：`output_preset_test/moss_8step_dmd.png`（164,269 B，256×256）
- 本地证据（未入库）：`output_preset_test/moss_50step_cfg3.png`（167,643 B，256×256）
- 本地证据（未入库）：`output_preset_test/moss_layout.png`（120,945 B，256×256）
- 本地证据（未入库）：`output_preset_test/moss_img2img.png`（164,178 B，补种子图后）
- 完整测试日志：`/tmp/mx_test_full.log`、`/tmp/mx_multimodel_gpu.log`（环境临时目录）
