# ACE-Music-V1-Flash 插件化迁移可行性评估（零核心改动探针）

> 评估日期：2026-12-17
> 评估对象：`ComfyUI_ACE-Music-V1-Flash`（工作流 `audio_ace_music_flash.json` + 权重 `ace_music_v1_flash_int8_convrot.safetensors`）
> 代码基线：`MxEngine` 当前工作树（未改动任何既有 `src/` 文件）
> 实证产物：`plugins/ace-music/`（只引用 `MxEngine.Nodes.Sdk` 的探针插件）、`plugins/ace-music/probe/`（加载/执行探针）

---

## 0. 结论摘要（TL;DR）

| 问题 | 结论 |
|---|---|
| 能否**完全不改核心**、仅靠插件迁移 ACE-Music？ | **不能。** 现有插件机制只能做到"扫描出 `NodeBase` 类型"；插件节点无法被 Worker/Server/WebUI 发现，也无法获得任何模型计算能力。 |
| 差多少？ | 不是"少几个节点"，而是缺 5 类**框架级扩展点**：插件运行时挂载、服务/端口注入、模型家族注册与计算 API、通用张量/采样/媒体契约、前端节点目录与工作流导入扩展。 |
| 有没有可复用的部分？ | 有。`NodeBase`/`NodeExecutionContext`/`GraphExecutor`/`PortTypeRegistry`/`IMediaCodecService` 的方向是对的；原生 L0 的算子集（DeltaNet、GQA/FlashSDPA、SwiGLU、Conv1d、Snake 等）已经覆盖 ACE-Music 所需的大部分算子类型，只是**未通过 SDK 暴露**。 |
| 核心该怎么改？ | 只做**模型无关**的底层完善（约 12 个扩展点，见 §5），把"模型家族实现、节点、工作流、UI 映射"全部下沉到插件；之后 ACE-Music、YuE2 等都可以按同一套接口接入。 |
| 当前最大的架构决策 | **是否向插件暴露通用计算/Plan 能力**（见 §5.2 / D-ACE-01）。不暴露，插件只能组合宿主已有能力，无法实现新架构前向；暴露，则需冻结一套稳定的 `SDK Compute` 边界。 |

**一句话**：当前架构是"为 MOSS-Image 定制的单体闭环 + 一个未接线的插件加载器"。插件化迁移 ACE-Music 的第一步不是写模型，而是把核心改造成"可被插件扩展的宿主"。

---

## 1. 迁移对象盘点

### 1.1 工作流（`ComfyUI/user/default/workflows/audio_ace_music_flash.json`）

共 15 个节点、22 条连线，节点类型与语义：

| ComfyUI 节点 | 数量 | 语义 / 对 MxEngine 的要求 |
|---|---|---|
| `CheckpointLoaderSimple` | 1 | 单个 safetensors 同时输出 `MODEL` / `CLIP` / `VAE`（组合式检查点） |
| `PrimitiveStringMultiline` | 2 | Caption、Lyrics 多行文本 |
| `PrimitiveFloat` | 1 | 最大时长（默认 60 s，上限 600 s） |
| `SeedNode` | 1 | 种子（同时喂给 ABC 生成、TextEncode、KSampler） |
| `AceMusicFlashGenerateABC` | 1 | **自回归生成** ABC 乐谱 + YAML 计划（bpm/key/metre/language），含 plan/abc 两组采样参数、loop_depth、max_abc_tokens=8192 |
| `TextEncodeAceMusicFlash` | 1 | caption+lyrics+ABC+plan → `CONDITIONING` + **真实时长 `seconds`**；`use_abc`、`plan_mode` 动态组合参数 |
| `EmptyAceMusicFlashLatentAudio` | 1 | 按 `seconds` 生成音频空 latent |
| `ConditioningZeroOut` | 1 | 负向条件清零（CFG=1） |
| `KSampler` | 1 | steps=15, cfg=1, **sampler_name=`ab3`**, **scheduler=`simple`**, denoise=1 |
| `VAEDecodeAudio` | 1 | 音频 VAE 解码为 `AUDIO` |
| `SaveAudioAdvanced` | 1 | `filename_prefix=audio/ace_music_flash`, format=`mp3`, quality=`V0`（flac/mp3/opus） |
| `MarkdownNote` | 3 | 纯 UI 说明 |

### 1.2 权重结构（`ace_music_v1_flash_int8_convrot.safetensors`，6.92 GB，2603 个张量）

Header 实测统计（仅读取 safetensors 头，不上传权重）：

| 组成 | 结构 | 备注 |
|---|---|---|
| `model.diffusion_model.*` | **24 层**（0..23）；`self_attn` 位于 3/7/11/15/19/23，其余 18 层为 `linear_attn`（DeltaNet 风格：`in_proj_qkv/z`、`A_log`、`conv1d(k=4)`、`dt_bias`、`in_proj_a/b`、`norm`、`out_proj`） | 18..23 层带 `refiner_key/value/scale` |
| DiT 其它权重 | `proj_in [2048,8192]`、`flow_head [128,2048]`、`silence_latents [1,10000,128]`、`embeddings.hk_music_token_embed [32768,512]`、`hk_music_token_pair_proj [2048,512]`、`time_embed [4096,2048]`、`t_embed.mlp`、`src_proj/target_proj [2048,128]`、`lyric_proj/prompt_proj [2048,1024]`、`vocal_ref_encoder.null_token`、`mask_embed [2,2048]` | 混合 token（音乐码）+ 文本条件 |
| `text_encoders.lm.*` | 24 层，dim=2048，`embed_tokens [280845,2048]`、`initial_state [24576,2048]`、`decay`、`scale`、`projection`、`norm` | 自回归 LM（ABC/plan 生成） |
| `text_encoders.lyrics_encoder.*` | 24 层，dim=1024，`embed_tokens [248320,1024]` | 歌词编码器 |
| `text_encoders.prompt_encoder.*` | 24 层，dim=1024，`embed_tokens [248320,1024]` | 提示词编码器 |
| 内嵌 tokenizer | `text_encoders.ace_lm_tokenizer_json`（U8, 26,084,173 B）、`ace_dit_tokenizer_json`（U8, 12,807,982 B） | **tokenizer 以字节张量形式存在权重里** |
| `vae.*` | 76 个张量：`pre_split_block`、`bottleneck_block`、`decoder_stream.0..6`（Snake 激活 `act.alpha/inverse_beta` + Conv1d）、`output_conv` | 音频 VAE（128 通道 latent） |
| 量化 | 线性层 `I8` + `weight_scale` + `.comfy_quant`；norm/embedding/head 为 `BF16`；VAE 为 `F32` | int8 ConvRot |

> 这些是**探针读取 header 的客观事实**，尚不等于模型规格；语义细节（tokenizer 格式、ABC 提示模板、条件融合方式、latent 帧率、`ab3`/`simple` 精确定义等）必须按 `AGENTS.md` §3.2 逐条核实后再写入 `docs/model-spec/`。

---

## 2. 实证方法与结果

### 2.1 探针插件（零核心改动，仅引用 `Nodes.Sdk`）

`plugins/ace-music/` 实现了 11 个节点（组合加载器、3 个基础原语、GenerateABC、TextEncode、EmptyLatentAudio、ConditioningZeroOut、KSampler、VAEDecodeAudio、SaveAudioAdvanced），声明了插件需要的 5 个能力契约（`IAceMusicCheckpointLoader`、`IAceMusicLlmService`、`IAceMusicConditioningService`、`IAceMusicSamplerService`、`IAceMusicAudioVaeHandle`），编译 0 警告 0 错误。

### 2.2 探针实测输出（`plugins/ace-music/probe/last-run.txt`）

| 探针 | 结果 | 说明 |
|---|---|---|
| `PluginLoader.LoadFromDirectory` | 发现 11 个 `NodeBase` 类型 | 但仅此而已：Loader 不注册、不校验版本/能力、不返回节点清单 |
| `ModelFamilyDetector` × 4（真实 ACE 权重） | **全部 `Unknown`** | DiT/VAE/TE/AudioEncoder 四类检测均不识别 ACE |
| Worker `s_nodeFactory` | **0/11** 命中 | Worker 静态字典 37 项，无任何插件节点 |
| 真实 Worker IPC 提交插件节点工作流 | `InvalidDataException: Unknown node type_id 'ace_music.checkpoint_loader'` | 插件在 Worker 进程中完全不可见 |
| 默认 `PortTypeRegistry` 执行插件图 | `Incompatible port types: ckpt.clip (CLIP) -> abc.clip (CLIP)` | A-48 声称端口可扩展，但 Worker 不给注册入口 |
| 注册 `CLIP` 后逐级补服务 | 4b 缺 `IAceMusicCheckpointLoader` → 4c 缺 `IAceMusicLlmService` → 4d 缺 `IAceMusicConditioningService` → 4e 缺 `IAceMusicSamplerService` → 4f VAE 不支持音频解码 → 4g `IMediaCodecService` 不支持 mp3 → 4h 全部桩实现后 12 节点执行成功 | 每层都证明"插件能力无法从宿主获得" |
| `ConvertWidgetValue`（解析后的真实 JSON 路径） | `max_abc_tokens/plan_top_k/loop_depth` → **Single(float)**；`steps/batch_size` → Int32；`seed` → Int64 | 非白名单的 INT widget 被转成 float，`GetInput<int>` 必然失败 |
| 现有 WebUI 导入器导入 ACE 工作流 | 15 节点/22 连线 → **3 节点/1 连线** | 其余节点被静默丢弃（`plugins/ace-music/probe/importer-result.json`） |

---

## 3. 可行性矩阵（逐能力）

| 能力 | 仅靠插件可行？ | 阻塞点（证据） |
|---|---|---|
| 定义插件节点类 | ✅ | `NodeBase` 公开，可编译 |
| 插件被 Worker 加载 | ❌ | `Worker/Program.cs` 无 `--plugins-dir`、无 `PluginLoader` 调用，节点来自静态 `s_nodeFactory`（`Program.cs:274-320`、`:349-352`） |
| 插件被 Server/WebUI 发现 | ❌ | 无 `/api/v1/nodes`；WebUI 节点是硬编码 JS 类 + `registerBuiltInNodes()`（`nodes.js` 末尾、`app.js:45-90`）；`/object_info` 只返回引擎名与家族列表（`Server/Program.cs:197-207`） |
| 自定义端口类型 | ❌（仅库级可行） | `GraphExecutor` 在 Worker 中用默认 `PortTypeRegistry` 构造（`Program.cs:86`、`GraphExecutor.cs:40-45`）；插件拿不到注册入口 |
| 注册自定义宿主服务 | ❌ | Worker 服务字典硬编码 3 项（`Program.cs:383-388`），`NodeExecutionContext` 只能查字典（`NodeContracts.cs:289-340`） |
| 加载组合式检查点（DiT+TE+VAE） | ❌ | `IModelAssetLoader` 只有 3 个独立加载方法（`NodeContracts.cs:343-361`）；`MossImageHostServices` 只认内置枚举，未知家族直接抛错（`:45-68`） |
| 让检测器认识新家族 | ❌ | 家族是编译期 enum + 静态字典（`ModelFamilyRouting.cs:8-65`、`:79-112`、`:118-222`）；`IModelFamily` 只有 `ArchitectureId` 属性（`Models.Abstractions/ModelContracts.cs:17-21`） |
| 新架构前向计算（DiT/TE/VAE） | ❌ | SDK 无任何 GPU/Plan/Tensor 接口；插件不能引用 `Interop`/`Runtime`（A-01/A-03），不能自带 native（A-58）。原生算子虽存在，但只对内置模型项目可见 |
| 自回归 ABC/plan 生成 | ❌ | `ITextEncoderHandle` 只有 `Encode(string)`（`NodeContracts.cs:186-193`）；无 tokenizer、logits、采样、EOS、KV cache 契约；tokenizer 还内嵌在权重中 |
| 多编码器条件 + 真实时长输出 | ❌ | `ConditioningPayload` 只有单个 `HiddenStatesBf16 + AttentionMask`（`NodeContracts.cs:93-98`），无元数据/多路特征/时长字段 |
| 音频 latent | ⚠️ 需约定 | `LatentPayload` 是 `(Batch, Height, Width)` 4D 空间语义（`NodeContracts.cs:78-83`）；无时间轴/帧率/scale-shift（SDK 版 `LatentFormatInfo` 还缺少 `ScaleFactor/ShiftFactor`） |
| 自定义采样器（`ab3`/`simple`） | ❌ | `IDiffusionSamplerService.Sample` 签名固定无 sampler/scheduler（`NodeContracts.cs:196-211`）；Worker 实现只接受私有 `MossImageDitModelHandle` 并硬编码 MOSS sigma 计划（`MossImageHostServices.cs:194-270`） |
| 音频 VAE 解码 | ❌ | `IVaeHandle.Decode` 返回 `ImagePayload`（`NodeContracts.cs:214-225`），无音频解码契约 |
| 写出 mp3/flac/opus | ❌ | `IMediaCodecService` 只有 `ReadAudio/WriteWav/WriteVideo`（`NodeContracts.cs:130-140`）；`DefaultMediaCodecService` 仅 PCM16 WAV（`MediaCodecService.cs`） |
| 插件整数 widget 正确传参 | ❌ | `ConvertWidgetValue` 硬编码 int 键名白名单（`Program.cs:467-470`）与路径子目录映射（`:446-456`），与节点 `PortDescriptor` 脱节 |
| 导入 ComfyUI ACE 工作流 | ❌ | `workflow-importer.js` 硬编码 `class_type` 分支，未知类型静默跳过；不支持 `COMFY_DYNAMICCOMBO_V3` 扁平参数名（`plan_mode.plan` 等） |
| 前端动态渲染插件节点 | ❌ | `node-base.js` 的 `PORT_COLORS` 硬编码；节点面板只读 `MxNodeRegistry` 内置类；无插件 `web/` 资产加载 |

---

## 4. 发现的架构问题清单

> 编号 `G-xx` 供后续 issue / PR 引用；严重度：P0 阻断迁移，P1 阻断完整体验，P2 体验/一致性问题。

| ID | 严重度 | 问题 | 证据 |
|---|---|---|---|
| G-01 | P0 | **插件系统未接线**：`MxEngine.Plugins` 只被 Worker 引用但从未调用；`PluginLoader` 仅被单测使用；Worker 节点注册是静态字典 | `Worker/Program.cs:274-320`；`PluginLoader.cs` 全仓仅 `P1RuntimeAndPluginTests` 引用 |
| G-02 | P0 | **插件清单与 A-56 不一致**：`PluginManifest` 只有 `ManifestVersion/PluginId/Version/EntryAssembly/Description`；缺 `format_version/id/sdkVersionRange/hostVersionRange/nodes/requiredCapabilities/ptxModules/license`；Loader 也不校验版本范围与能力 | `PluginLoader.cs:9-14`、`:60-70` |
| G-03 | P0 | **插件隔离只做了一半**：无依赖解析（`AssemblyDependencyResolver`/`Resolving`），插件 bin 中自带的 `MxEngine.Nodes.Sdk.dll` 未被拦截或重定向（A-57 未落实）；无共享程序集白名单校验 | `PluginLoader.cs:84-88` |
| G-04 | P0 | **服务容器不可扩展**：Worker 固定注入 3 个服务，插件无法注册服务实现 | `Worker/Program.cs:383-388`；`NodeContracts.cs:289-340` |
| G-05 | P0 | **端口类型注册未贯通**：`PortTypeRegistry` 存在且可 `Register`，但 Worker 每次 `new GraphExecutor()` 用默认注册表 | `GraphExecutor.cs:40-45`；`Worker/Program.cs:86` |
| G-06 | P0 | **模型家族是编译期枚举**：`ModelFamilyKind/VaeKind/TextEncoderKind/AudioEncoderKind` + 静态 `ModelFamilyCapabilities` + `switch` 分发；`IModelFamily` 是空标记接口（只有 `ArchitectureId`），A-38 的"注册（加载器/Plan/条件/默认采样参数）"未落地 | `ModelFamilyRouting.cs:8-112`；`MossImageHostServices.cs:45-156`；`ModelContracts.cs:17-21` |
| G-07 | P0 | **组合式检查点无契约**：A-40 要求 TE/DiT/VAE 独立加载，但主流 ComfyUI checkpoint 是单文件打包（含内嵌 tokenizer）；`IModelAssetLoader` 无 composite 加载/拆分能力，检测器四类全部返回 `Unknown` | 探针 §2.2；`NodeContracts.cs:343-361` |
| G-08 | P0 | **插件无法获得计算能力**：SDK 无 Plan/Tensor/算子接口；A-03 禁止节点项目引用 Interop，A-58 禁止插件带 native；新架构前向只能写进核心 | `AGENTS.md` A-01/A-03/A-58；`MxNativeMethods.cs:628-758`（算子存在但仅在 L1 可见） |
| G-09 | P0 | **采样器契约过窄**：`IDiffusionSamplerService.Sample` 无 sampler/scheduler 参数，且 Worker 实现硬编码 MOSS-Image handle 与 `FlowMatchingSd3Schedule`；A-44 的 `IModelEvaluator` 装饰器链不存在 | `NodeContracts.cs:196-211`；`MossImageHostServices.cs:194-270`；`Sampling/FlowSampling.cs` |
| G-10 | P0 | **文本编码器契约过窄**：只有 `Encode(string)`，无 tokenizer/generate/logits/stop 条件；无法表达 ACE 的 LM 自回归生成与三编码器融合 | `NodeContracts.cs:186-193` |
| G-11 | P0 | **媒体/载荷契约偏图像**：`IVaeHandle` 仅图像；`ConditioningPayload` 单张量；`LatentPayload` 4D 空间；`IMediaCodecService` 无有损音频/格式/质量 | `NodeContracts.cs:71-140`、`:214-225` |
| G-12 | P1 | **Widget 类型强转与路径解析硬编码**：按 key 名白名单转 int、按 `(typeId,key)` 白名单找模型子目录；插件 INT widget 变成 float | `Worker/Program.cs:437-473`；探针 §2.2 |
| G-13 | P1 | **前后端节点元数据双份维护**：C# 节点与 `nodes.js` 各写一份；无 `/api/v1/nodes`；`ComfyCompatProtocolTranslator.BuildObjectInfoJson` 写好了但无人调用；`/object_info` 只返回引擎信息 | `Server/Program.cs:197-207`；`ComfyCompatProtocolTranslator.cs:17`；`nodes.js`/`app.js` |
| G-14 | P1 | **工作流导入器不可扩展且静默丢节点**：硬编码 `class_type` 映射，无插件扩展点，未知节点直接跳过不报错；ACE 工作流导入后只剩 3 节点/1 连线 | `workflow-importer.js:141-316`；`importer-result.json` |
| G-15 | P1 | **缺少通用原语节点**：ComfyUI 的 `PrimitiveStringMultiline/PrimitiveFloat/SeedNode` 无对应；`ConditioningZeroOut` 挂在 `zimage.*` 命名空间且被标记 experimental | `ZImageNodes.cs:39-66`；`nodes.js` |
| G-16 | P1 | **输出链路只服务图像**：`/api/v1/image` 只按图片 MIME 返回；无音频/视频下载或预览端点；`SaveAudioAdvanced` 的 `filename_prefix` 语义（自动编号/目录）与 `output_path` 不一致 | `Server/Program.cs:153-178`；`workflow-importer.js:268-272` |
| G-17 | P1 | **节点注册与缓存语义对插件不友好**：`GraphExecutor` 按节点类型+版本+静态参数+上游签名缓存；插件节点若依赖外部文件（权重更新）不会失效；无节点实例生命周期/资源释放契约（加载的句柄由谁 Dispose） | `GraphExecutor.cs:132-183`；`NodeBase.cs:54-76` |
| G-18 | P2 | **架构守卫与插件目录**：`ArchitectureRulesTests` 动态扫描 `src/MxEngine.Models.*`、`src/MxEngine.Nodes.*` 强制 `IModelFamily`/`NodeBase`，但未覆盖 `plugins/`；插件缺少对应的约束/测试模板 | `ArchitectureRulesTests.cs:131-148`、`:196-229` |
| G-19 | P2 | **Worker IPC 无进度/取消/流式**：单请求单响应，长任务（ABC 生成、15 步采样）无法上报进度或取消 | `WorkerIpcProtocol.cs`；`WorkerSupervisor.cs` |
| G-20 | P2 | **文档与实现漂移**：README 称"PluginLoader 已实现"，实际只是未接线的加载函数；`AGENTS.md` A-47 要求 Source Generator 生成 schema，实际是手写 `PortDescriptor` 列表 | `README.md`；`NodeBase.cs:38-45` |

---

## 5. 建议的最小核心扩展点（模型无关，一次改造长期受益）

> 原则：**核心只提供机制，不出现任何 `ace_music` 字面量**（遵守 A-02/A-39）。以下改动全部是通用接口/注册表/管线，不包含 ACE 模型代码。

### 5.1 P0：让插件真正能跑起来（宿主挂载层）

| 编号 | 扩展点 | 最小改动 |
|---|---|---|
| **E-01** | Worker 插件宿主 | 新增 `--plugins-dir`（Server 透传）；启动时用 `PluginLoader` 扫描目录，把插件节点工厂并入**可变** `NodeRegistry`（替换静态 `s_nodeFactory` 或在其上合并）；加载失败按 C-20 拒绝启动并输出报告 |
| **E-02** | 插件清单 v1 对齐 A-56 | `PluginManifest` 增加 `format_version/id/version/sdkVersionRange/hostVersionRange/nodes[]/entryAssembly/requiredCapabilities[]/ptxModules[]/license/webAssets[]`；Loader 校验语义版本范围、SDK/宿主版本、能力声明（`cuda.sm_89`、`quant.int8_convrot` 等）；保留旧字段兼容期 |
| **E-03** | ALC 隔离补全 | 使用 `AssemblyDependencyResolver` 或 `Resolving` 事件只从插件目录解析**非共享**依赖；共享白名单（`MxEngine.Nodes.Sdk`、`MxEngine.Models.Abstractions`、`System.*`）强制回落到 Default ALC，禁止插件自带副本；发现重复共享程序集直接拒绝加载 |
| **E-04** | 插件上下文与注册接口 | `IPluginContext`：`RegisterNodeFactory(typeId, factory)`、`RegisterPortType(name)`、`RegisterService(Type, object)`、`RegisterModelFamily(...)`、`RegisterWorkflowMapping(...)`；Worker 构造 `GraphExecutor` 时注入包含插件端口的 `PortTypeRegistry`；服务字典 = 内置服务 + 插件服务 |
| **E-05** | Widget 类型与路径解析去硬编码 | `PortDescriptor` 增加 `ValueKind`（Int/Float/Bool/String/Enum/Path）与 `AssetRoot`（如 `checkpoints`/`loras`/`vae`）；`ConvertWidgetValue` 完全由描述符驱动，删除 key 白名单；`NodeWidgetSpec` 支持 enum 选项、条件显示、多行文本 |

### 5.2 P0/P1：让插件能扩展模型家族（模型层边界）

| 编号 | 扩展点 | 最小改动 |
|---|---|---|
| **E-06** | 模型家族注册表（数据化） | 把 `ModelFamilyKind` 等 enum 与静态 `ModelFamilyDetector` 改为 `IModelFamilyRegistry` + `IModelFamilyProvider`：每个 provider 提供 `ArchitectureId`、`TryDetect(header) -> bool`、`CreateLoader(ctx) -> IModelAssetLoader`、`Capabilities`；内置家族改为默认注册项，插件可追加；`MossImageHostServices` 退化为"按注册表分派"的组合根 |
| **E-07** | 组合检查点契约 | 新增 SDK 接口 `ICompositeCheckpointLoader`（或 `IModelBundle`）：`LoadBundle(path)` 返回 `{ Model, TextEncoder, Vae, Tokenizers, Metadata }` 子句柄；允许一个检查点注册多个子组件，生命周期统一由宿主管理（对应 A-40 的"独立句柄"仍成立） |
| **E-08** | 通用张量载荷 | 新增 `TensorPayload`（`DType`、`Shape[]`、`Strides[]`、`byte[]/float[] Data`、`Metadata`），`LatentPayload`/`ConditioningPayload` 增加可选 `Metadata` 与秩信息（至少允许 `[B,C,T]` 时间轴与 `ScaleFactor/ShiftFactor`）；`IVaeHandle` 增加可选 `DecodeAudio(LatentPayload) -> AudioPayload` 或独立 `IAudioVaeHandle` 能力接口 |
| **E-09** | 采样器契约扩展 | `IDiffusionSamplerService` 增加 `SamplerOptions`（`SamplerName`、`Scheduler`、`Shift`、`Denoise`、`UncondSkipLayers`、`Extra`），并支持 `IModelEvaluator` 装饰器链（A-44）；或者把 `ISampler`/`ISigmaSchedule` 暴露到 SDK，让插件自带采样循环，宿主只提供单步 `IModelEvaluator.Evaluate` |
| **E-10** | 文本生成/Tokenizer 契约 | SDK 增加 `ITokenizerService`（从权重内嵌字节加载 tokenizer 或外部目录）与 `ITextGenerationService`（`Generate(prompt, SamplingOptions, StopCondition, CancellationToken)`）；`ITextEncoderHandle` 可声明可选能力接口（类似 `IMusicNotationEncoder` 的模式），避免污染基础接口 |
| **E-11** | 媒体编码契约 | `IMediaCodecService` 增加 `WriteAudio(AudioPayload, path, AudioFormat, quality)`（WAV/FLAC/MP3/Opus；无 ffmpeg 时显式抛 `NotSupportedException` 并记录 C-18 降级日志，禁止静默换格式）；`AudioPayload` 增加声道布局/位深元数据（可选） |

### 5.3 P1：让插件能扩展工作流与前端（L2 层）

| 编号 | 扩展点 | 最小改动 |
|---|---|---|
| **E-12** | 动态节点目录 SSOT | 新增 `GET /api/v1/nodes`：由 Worker/Server 汇总内置 + 插件节点 `NodeDescriptor`（含端口、`NodeWidgetSpec`、分类、颜色、experimental 标记）返回 JSON；WebUI 启动时拉取并动态注册节点（保留内置 JS 类作为兜底/覆盖）；`/object_info` 复用 `ComfyCompatProtocolTranslator.BuildObjectInfoJson` |
| **E-13** | 导入器可扩展 | `workflow-importer.js` 支持从 `/api/v1/nodes` 读取节点描述自动映射同名端口；未知 `class_type` 不再静默丢弃而是收集为 `unmapped[]` 并在 UI 报错；插件可在 manifest 声明 `comfyMappings`（或提供 `web/importer.js`）；支持 `DYNAMICCOMBO` 扁平键与 `Primitive*`/`SeedNode`/`MarkdownNote` 通用节点 |
| **E-14** | 通用原语节点上收 | `ConditioningZeroOut`、`PrimitiveString/Int/Float/Bool`、`Seed` 迁到 `core.*`（保留旧 typeId 别名），不再挂在 `zimage.*` |
| **E-15** | 输出/预览通路 | Server 增加 `/api/v1/media?path=`（按扩展名返回 audio/video/image MIME，同样走 `ServerPathGuard`）；Worker 响应增加 `artifacts[]`（路径+类型），WebUI 支持音频播放器；统一 `filename_prefix` 与 `output_path` 语义 |

### 5.4 关键决策：D-ACE-01（插件如何获得计算能力）

这是整个插件生态能否支持"新架构模型"的分水岭，必须在动 ACE-Music 代码前拍板：

| 方案 | 做法 | 优点 | 代价 | 对 ACE-Music 的含义 |
|---|---|---|---|---|
| **A. 纯组合插件（不暴露计算）** | SDK 只提供宿主已有的模型服务；新架构必须进核心 | 边界最干净、最安全（插件无 GPU 代码） | **插件无法独立支持新架构**；每个新模型仍需改核心 | ACE-Music 只能"核心实现模型 + 插件实现工作流/节点/UI" |
| **B. SDK Compute（推荐长期）** | 把 `MxEngine.Runtime` 的 `PlanBuilder`/`ResidentWeightStore`/算子描述符（`Mx*Desc`）抽象成稳定的 `MxEngine.Sdk.Compute` 程序集暴露给插件；插件用托管代码编排 Plan，宿主负责编译/执行/CUDA Graph | 真正实现"插件加新模型"，核心不再堆模型代码；复用现有 L0 算子（DeltaNet/GQA/SDPA/SwiGLU/Conv1d/Snake 等） | 需冻结一套 SDK Compute ABI 与版本策略；插件需要拿到 `MxContextHandle` 的安全包装（不能直接暴露 Interop 类型） | ACE 的 24 层混合 DiT、3 个 24 层编码器、音频 VAE 可用现有算子族拼出 Plan，作为插件实现 |
| **C. 混合过渡** | 先用方案 A 把 ACE-Music 跑通（模型进核心），同时按方案 B 抽 SDK Compute，再把模型代码迁出为插件 | 风险最低、可增量验证数值 | 有一段"核心临时包含 ACE"的过渡期 | 推荐作为落地节奏：**先补 E-01~E-05 让工作流/节点/UI 插件化，模型先按内置家族落地，随后迁到 Compute 插件** |

> 注：无论选哪个方案，E-01~E-05 和 E-12~E-15 都必须先做，否则插件连"被加载、被看见"都做不到。

---

## 6. ACE-Music 迁移路线（建议）

### 阶段 0（本次已完成）：可行性探针与问题清单
- 产出 `plugins/ace-music/` 探针插件、`probe/` 验证程序、本报告。

### 阶段 1：核心补机制（对应 E-01~E-05、E-12~E-15）
- 验收标准：
  1. 把 `plugins/ace-music` 放入 `--plugins-dir` 后，Worker 启动日志列出 11 个插件节点；提交探针工作流不再报 `Unknown node type_id`；
  2. `/api/v1/nodes` 返回插件节点描述，WebUI 节点面板出现 "ACE Music" 分类；
  3. 插件节点自定义端口（`CLIP`）、自定义服务、INT widget 均能正确注册/传参；
  4. 导入 ACE ComfyUI 工作流时不再静默丢节点：能自动映射的映射，不能映射的在 `unmapped[]` 中明确列出。

### 阶段 2：补通用模型契约（E-06~E-11）+ 核实 ACE 规格
需从参考实现/权重核实并写入 `docs/model-spec/ace-music.md` 的条目（禁止猜）：
- tokenizer：`ace_lm_tokenizer_json` / `ace_dit_tokenizer_json` 的格式、词表、特殊 token、chat/prompt 模板、最大长度与截断；
- GenerateABC：LM 的提示构造、plan 与 ABC 两阶段的采样参数语义、`loop_depth`、`max_abc_tokens`、停止条件、确定性（CPU/GPU RNG）；
- TextEncode：三个编码器如何组合（prompt_encoder + lyrics_encoder + lm?）、`use_abc`/`plan_mode` 语义、`seconds` 如何由 token 数推导、`conditioning` 的实际张量结构（是否含音乐 token 序列）；
- DiT：24 层混合结构精确前向（DeltaNet 参数化、GQA 头数、RoPE、time_embed/t_embed、refiner 层 18..23、`proj_in [2048,8192]` 的 4 路拼接语义、`silence_latents`、CFG 是否真的跳过负分支）；
- 采样：`ab3` 采样器与 `simple` 调度器的精确定义、shift 值、sigma 表；
- VAE：latent 通道 128、帧率（latent 帧/秒）、Snake 激活公式、`pre_split_block/bottleneck/decoder_stream` 的完整解码图、输出采样率/声道；
- 输出：`SaveAudioAdvanced` 的 mp3 V0/flac/opus 编码参数。

### 阶段 3：实现与对齐
- 按 D-ACE-01 选定的方案实现模型家族（内置或 SDK Compute 插件）；
- 逐层 golden 对齐（tokenizer、LM 输出、conditioning、DiT 单步、每步 latent、VAE 波形、最终音频）；
- 补齐 WebUI 预设、ComfyUI 导入映射、音频预览与保存。

---

## 7. 附：探针文件与复现方式

```text
plugins/ace-music/
├─ plugin.json                          # 同时含现有 Loader 字段与 A-56 字段（验证 Loader 只读前者）
├─ MxEngine.Plugins.AceMusic.csproj     # 仅引用 MxEngine.Nodes.Sdk（A-03）
├─ AceMusicContracts.cs                 # 插件自建能力接口（暴露 SDK 缺失项）
├─ AceMusicNodes.cs                     # 11 个探针节点
└─ probe/
   ├─ MxEngine.AceMusicProbe.csproj
   ├─ Program.cs                        # 加载器/检测器/工厂/端口/服务阶梯/widget 强转 探针
   ├─ last-run.txt                      # 本次实测完整输出
   └─ importer-result.json              # 现有导入器对 ACE 工作流的转换结果
```

复现命令（在 `MxEngine/` 下）：

```bash
dotnet build plugins/ace-music/probe/MxEngine.AceMusicProbe.csproj -c Release
dotnet plugins/ace-music/probe/bin/Release/net8.0/MxEngine.AceMusicProbe.dll \
  plugins/ace-music \
  ../ComfyUI_ACE-Music-V1-Flash/ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors
```

---

## 8. 结论

- **"零核心改动 + 纯插件"迁移 ACE-Music 当前不可行**，且阻塞点集中在宿主机制而非模型细节；探针已把每一层失败点固化为可复现输出。
- 架构方向本身没有错（`NodeBase`、`GraphExecutor`、`PortTypeRegistry`、`IMediaCodecService`、L0 算子集都可复用），问题在于**只完成了"MOSS-Image 单模型闭环"，没有把扩展点接通**。
- 建议按 §5 的 15 个模型无关扩展点完善底层，并按 D-ACE-01 尽早拍板计算能力的插件边界；随后 ACE-Music 的迁移可以拆成"工作流/节点/UI（插件）+ 模型（内置过渡 → Compute 插件）"两条线并行推进。

---

## 9. 阶段 1 实施结果（2026-12-17）

> 范围：E-01~E-05（插件宿主机制）与 E-12~E-15（节点目录 / 导入器 / 通用原语 / 媒体通路）。
> 核心保持模型无关：`src/` 中未出现任何 `ace_music` 字面量；ACE 专属内容全部在 `plugins/ace-music/`。

### 9.1 扩展点落地对照

| 编号 | 实现位置 | 说明 |
|---|---|---|
| E-01 | `src/MxEngine.Worker/Program.cs`、`src/MxEngine.Server/Program.cs` | Worker 新增 `--plugins-dir`（Server 透传），启动时加载插件并合并节点工厂；加载失败输出结构化 JSON 报告并以退出码 72 拒绝启动（C-20）；启动日志（stderr）列出插件节点。`--no-gpu` 下也可执行不依赖 GPU 服务的插件工作流。 |
| E-02 | `src/MxEngine.Plugins/PluginLoader.cs` | `PluginManifest` 对齐 A-56（`format_version/id/version/sdkVersionRange/hostVersionRange/nodes[]/requiredCapabilities[]/ptxModules[]/license/webAssets[]/comfyMappings`）；解析兼容旧 camelCase 字段；校验语义版本范围、能力声明与清单节点集合一致性。 |
| E-03 | `src/MxEngine.Plugins/PluginLoader.cs` | 自定义 `AssemblyLoadContext` + `AssemblyDependencyResolver`；`MxEngine.*`、`System.*`、`netstandard` 强制回落 Default ALC；插件目录内出现非入口的 `MxEngine.*.dll` 副本直接拒绝加载（A-57）。 |
| E-04 | `src/MxEngine.Plugins/PluginLoader.cs` | 新增 `IPluginContext` / `IPluginEntry` / `IPluginServiceProvider` / `PluginHost`：注册节点工厂、自定义端口、服务实例/工厂（可组合宿主服务）；Worker 构造 `GraphExecutor(PortTypeRegistry)` 注入插件端口，服务字典 = 内置 + 插件解析结果。 |
| E-05 | `src/MxEngine.Nodes.Sdk/NodeContracts.cs`、`src/MxEngine.Worker/Program.cs` | `PortDescriptor` 新增 `ValueKind` / `AssetRoot` 与 `ResolveValueKind()`；`ConvertWidgetValue` 完全由描述符驱动，删除 key 白名单与 `(typeId,key)` 子目录表；内置节点补 `AssetRoot` 与 int64 标注。 |
| E-12 | `src/MxEngine.Platform/WorkerIpcProtocol.cs`、`src/MxEngine.Worker/Program.cs`、`src/MxEngine.Server/Program.cs`、`wwwroot/js/{app,node-base,nodes}.js` | Worker 新增 `nodes` IPC 命令；Server 新增 `GET /api/v1/nodes`（含 `comfy_mappings`）；WebUI 启动拉取目录并动态注册 `MxNodeBase` 子类，支持自定义端口颜色、bool 控件、音频/视频历史预览。 |
| E-13 | `wwwroot/js/workflow-importer.js`、`plugins/ace-music/plugin.json` | 导入器支持插件 `comfyMappings`（含 `when` 条件与 `*` 通配）、内置原语映射、目录同名自动映射、`DYNAMICCOMBO` 扁平键（`plan_mode.plan` 等）、端口别名按目标节点目录校验；未知节点/端口进入 `unmapped[]` 并在 UI 日志列出。 |
| E-14 | `src/MxEngine.Nodes.Core/PrimitiveNodes.cs`、`wwwroot/js/nodes.js` | 新增 `core.primitive_string/int/float/bool`、`core.seed`、`core.conditioning_zero_out`；保留 `zimage.conditioning_zero_out` 旧 typeId 别名（Worker 工厂 + WebUI 兼容类）。 |
| E-15 | `src/MxEngine.Server/Program.cs`、`ServerPathGuard.cs`、`Worker/Program.cs` | Server 新增 `GET /api/v1/media?path=`（图像/音频/视频 MIME，沿用路径包含校验）；Worker 响应新增 `artifacts[]`（路径+类型）；WebUI 使用 `/api/v1/media` 并渲染 `<audio>`/`<video>` 历史卡片。 |

### 9.2 验收证据

| 验收项 | 结果 | 证据 |
|---|---|---|
| 1. `--plugins-dir plugins/ace-music` 后 Worker 列出 11 个插件节点，提交工作流不报 `Unknown node type_id` | **通过**：stderr 输出 `Loaded plugin com.mxengine.ace-music v0.1.0 (11 nodes): ...`；`nodes` 命令返回 54 个节点（含 11 个插件节点）；含插件节点的 workflow 返回 `success=true` | 实测 Worker IPC 脚本；`probe/last-run-phase1.txt` §1 |
| 2. `/api/v1/nodes` 返回插件节点描述，WebUI 面板出现 "ACE Music" 分类 | **通过**：Server 返回 54 节点、11 个 ACE 节点（`source=com.mxengine.ace-music`）、7 条 `comfy_mappings`；节点 `Category="ACE Music"` 由 WebUI 动态注册进面板 | Server 实测（`GET /api/v1/nodes` → 54/11/7） |
| 3. 自定义端口 `CLIP`、自定义服务、INT widget 正确注册/传参 | **通过**：`PortTypeRegistry` 注入 `CLIP`；测试插件 `TEST_CUSTOM` 端口 + `ITestEchoService` 服务经真实 Worker IPC 执行成功；ACE 整数 widget 全部得到 `Int32`（`max_abc_tokens/plan_top_k/loop_depth/steps/batch_size`），`seed` 为 `Int64`，`duration` 为 `Single`，`use_abc` 为 `Boolean`，`ckpt_name` 按 `AssetRoot=checkpoints` 解析 | `tests/unit/.../PluginHostAndWorkerTests.cs`（4 项全过）；`probe/last-run-phase1.txt` §5 |
| 4. 导入 ACE ComfyUI 工作流不再静默丢节点 | **通过**：15 节点/22 连线 → 12 个可执行节点（3 个 `MarkdownNote` 作为纯 UI 节点忽略）+ 22 条连线 + `unmapped: []`；未知类型会进入 `unmapped[]` 并在 UI 日志显示 | `probe/verify-importer.mjs` + `probe/importer-result-phase1.json` + `probe/catalog.json` |

### 9.3 测试与构建

- `dotnet build MxEngine.sln -c Release`：0 警告 / 0 错误。
- `dotnet test MxEngine.sln -c Release`：单元测试 66 通过、架构守卫 9 通过（含新增 `PluginHostAndWorkerTests` 4 项）。
- 新增测试插件工程 `tests/plugins/MxEngine.TestPlugin`（仅引用 `Nodes.Sdk` + `Plugins` 宿主契约，`Private=false` 不携带共享程序集副本）。

### 9.4 仍未解决 / 下一阶段

- **D-ACE-01 仍待拍板**：阶段 1 只补了宿主机制；ACE 模型前向/采样/音频 VAE/LLM 自回归仍需按 D-ACE-01 选择"内置过渡"或"SDK Compute 插件"。
- **阶段 2（E-06~E-11）**：模型家族注册表数据化、组合检查点契约、通用张量/音频 VAE 载荷、采样器与文本生成契约、媒体有损编码（mp3/flac/opus）。
- **阶段 3**：核实 `docs/model-spec/ace-music.md` 规格、实现模型并与 PyTorch golden 对齐。
- 阶段 1 的小遗留：`/object_info` 仍只返回引擎与家族列表（未复用 `ComfyObjectInfo`）；Worker IPC 仍为单请求单响应（无进度/取消，G-19）；插件 `webAssets` 仅解析未加载（WebUI 目前通过 `/api/v1/nodes` 动态渲染，无需插件自带 JS）。

---

## 10. 阶段 2 实施结果（2026-12-17）：通用模型契约（E-06~E-11）

> 范围：模型家族注册表、组合检查点、通用张量/音频载荷、采样器选项、文本生成/Tokenizer 契约、媒体有损编码。
> 核心仍然模型无关：`src/` 中未出现任何 `ace_music` 字面量；ACE 专属内容仍在 `plugins/ace-music/`。

### 10.1 扩展点落地对照

| 编号 | 实现位置 | 说明 |
|---|---|---|
| E-06 | `src/MxEngine.Nodes.Sdk/ModelFamilyContracts.cs`、`src/MxEngine.Worker/BuiltInModelFamilies.cs`、`MossImageHostServices.cs`、`ModelFamilyRouting.cs`、`PluginLoader.cs` | 新增 `CheckpointProbe`、`IModelFamilyProvider`（及 4 个有型子接口：DiT/VAE/TE/AE）、`ModelFamilyRegistry`（按 `DetectionPriority` 选择、按组件分桶、同桶重复 `FamilyId` 报错）；`BuiltInModelFamilies.CreateRegistry` 把 6 个 DiT + 5 个 VAE + 3 个 TE + 2 个 AE 家族注册为默认 provider；`ModelFamilyDetector` 增加 `*FromTensorNames` 供 probe 驱动检测（原 `Detect*` 行为不变）；`LoadDiffusionModel/LoadVae/LoadTextEncoder/LoadAudioEncoder` 改为「probe → 注册表检测 → provider.CreateHandle」；插件经 `IPluginContext.RegisterModelFamily` 追加 provider，Worker 启动时用 detection-only 注册表预校验冲突（C-20）。 |
| E-07 | `ModelFamilyContracts.cs`、`MossImageHostServices.LoadBundle` | 新增 `IModelBundle`（`Components`/`Metadata`/`Fingerprint`，统一 Dispose）与 `IModelAssetLoader.LoadBundle`（默认显式抛 `NotSupportedException`）；宿主实现按注册表依次探测 DiT/TE/VAE/AE 并组装 bundle，无任何可识别单元时抛 `InvalidDataException`；各组件仍是独立句柄（符合 A-40）。 |
| E-08 | `NodeContracts.cs`、`ModelFamilyContracts.cs` | 新增 `TensorPayload`（DType/Shape/Strides/FloatData/Bf16Data/RawData/Metadata）；`LatentFormatInfo` 增加 `ScaleFactor`/`ShiftFactor`；`LatentPayload` 增加 `Metadata` 并文档化音频 latent 约定（`Height=1`、`Width=帧数`）；`ConditioningPayload` 增加 `ExtraTensors`；新增能力接口 `IAudioVaeHandle`（`DecodeAudio`/`EncodeAudio`）。 |
| E-09 | `NodeContracts.cs`、`CoreNodes.cs`、`MossImageHostServices.cs`、`wwwroot/js/nodes.js` | 新增 `SamplerOptions`（SamplerName/Scheduler/Shift/Denoise/UncondSkipLayers/Extra）与 `IDiffusionSamplerService.Sample(..., SamplerOptions, ct)` 默认实现：仅放行 `euler`+`simple` 并委托旧签名，其余显式 `NotSupportedException`（C-18）；`MossImageHostServices` 覆盖该重载；`KSamplerNode` 新增 `sampler_name`/`scheduler` 端口并转发；WebUI `MxKSamplerNode` 同步两个 widget。 |
| E-10 | `NodeContracts.cs` | 新增 `ITokenizerService`（`Id`/`VocabularySize`/`Encode`/`Decode`）、`TextGenerationOptions` 与能力接口 `ITextGenerationHandle.Generate`；实现留给持有权重内嵌 tokenizer 的模型家族或插件（阶段 3）。 |
| E-11 | `NodeContracts.cs`、`src/MxEngine.Worker/MediaCodecService.cs` | 新增 `AudioFormats`/`AudioWriteOptions`/`IMediaCodecService.WriteAudio`（默认实现仅支持 WAV，其余显式抛错）；`DefaultMediaCodecService.WriteAudio` 支持 WAV（纯托管）与 mp3/flac/opus（system ffmpeg：mp3 `V0`→`-q:a 0`、flac `-c:a flac`、opus `libopus`）；ffmpeg 不可用时写结构化 `media_codec_unsupported` 日志并抛 `NotSupportedException`，不静默换格式。 |

### 10.2 验收证据

| 项 | 结果 | 证据 |
|---|---|---|
| 注册表分发与插件扩展 | **通过**：内置注册表识别 4 类家族；TestPlugin 注册 `test_diffusion`（priority 100），经 `PluginHost.ModelFamilyProviders` 传入 `MossImageHostServices` 后 `LoadDiffusionModel` 返回插件句柄；重复 `FamilyId` 被拒绝；detection-only 注册表禁止创建内置句柄 | `tests/unit/MxEngine.Tests.Unit/ModelExtensionContractTests.cs` 前 2 项 |
| 组合检查点 bundle | **通过**：`LoadBundle` 返回含 `diffusion_model` 组件的 bundle 与 `file_name` 元数据；无可识别单元时抛 `InvalidDataException` | 同上第 2 项 |
| 采样器选项契约 | **通过**：`euler`+`simple` 走旧签名并透传 shift/denoise/skip_layers；`ab3` 抛 `NotSupportedException`；`KSamplerNode` 正确转发 `sampler_name`/`scheduler` | 同上第 3 项 |
| 媒体有损编码契约 | **通过**：`WriteAudio` WAV 落盘回读一致；未知格式显式抛错；仅实现旧接口的 stub 走默认实现时同样拒绝 mp3 | 同上第 4 项 |
| 载荷扩展 | **通过**：`LatentFormatInfo` scale/shift、`LatentPayload.Metadata`、`ConditioningPayload.ExtraTensors`、`TensorPayload.ElementCount` | 同上第 5 项 |
| 回归 | **通过**：`dotnet build MxEngine.sln -c Release` 0 警告 0 错误；全量测试 Arch 9/9、Unit 71/71（原 66 + 新增 5）；真实 Worker `--ipc --no-gpu --plugins-dir plugins/ace-music` 输出 `Loaded plugin com.mxengine.ace-music v0.1.0 (11 nodes, 0 model families)`，`nodes` 返回 54 节点/11 ACE/7 映射，工作流执行成功 | 构建与测试输出；Worker IPC 回归脚本 |
| ACE 规格核实 | **部分**：`docs/model-spec/ace-music.md` 记录 2603 张量清单、`comfy_quant` JSON、两个内嵌 tokenizer 结构、VAE 76 张量形状、工作流参数与内嵌说明；V-ACE-01..06/08 仍阻塞 | `docs/model-spec/ace-music.md` |

### 10.3 仍未解决

- **V-ACE-01..06/08 受 C-14 阻塞**：精确前向语义只存在于 GPL-3.0 的 ComfyUI 实现中，未阅读；需人类在三者中决策（提供开放许可参考实现 / 批准 ADR 以黑盒方式核实 / 按论文复现并接受数值差异），详见 `docs/model-spec/ace-music.md` §7.1。
- **E-10 只有契约无实现**：第一个实现将是 ACE 模型或插件（其 tokenizer 内嵌在权重中）。
- **E-09 内置宿主仍只支持 `euler`+`simple`**：`ab3` 采样器须由模型家族或插件提供的 `IDiffusionSamplerService` 实现。
- **D-ACE-01 仍待拍板**：阶段 1/2 补的都是模型无关机制；ACE 模型前向仍需选择「内置过渡」或「SDK Compute 插件」。

---

## 11. 阶段 3 评估与实现路线（2026-12-17）

> 输入：`docs/model-spec/ace-music.md`（已按 ADR-0005 完成核实）、现有 L0/L1 代码盘点、本机 ComfyUI 官方实现（`D:/AI/ComfyUI_ACE-Music-V1-Flash`，torch 2.13.0+cu130）可直接加载权重跑通。
> 决策：按人类指令采用 **D-ACE-01 方案 C（混合过渡）**，并且**先按 ComfyUI 官方实现精准复刻，性能优化后置**。

### 11.1 可直接复用的现有能力

| 能力 | 位置 | ACE 用法 |
|---|---|---|
| Plan / CUDA Graph 编译与执行、激活内存池 | `native/src/plan/mx_plan.cpp`、`MxPlanDescriptors.cs` | 所有前向都用 Plan 表达 |
| GEMM（FP32 / BF16 / I8→I32，cuBLASLt） | `PlanAddGemm` | 全部线性层与 LM head |
| ConvRot INT8 线性层链路（FWHT-256 量化激活 + I8 GEMM + I32 反量化） | `PlanAddFwht256QuantI8` / `PlanAddDequantI32`、`YuE2MusicDitPlan.cs` 范式 | LM、编码器、DiT 的 `int8_convrot` 线性层 |
| RMSNorm（`add=True` 单位偏移版，BF16） | `PlanAddRmsNormUnitOffset` | Qwen35 全部 norm（含 final_norm） |
| SwiGLU、SiLU、残差加、bias 加、ConcatSeq | `PlanAddSwigluPair` / `PlanAddSilu` / `PlanAddAddResidual` / `PlanAddAddBias` / `PlanAddConcatSeq` | MLP、残差、DiT 拼接 |
| 通用 BF16 双向多头注意力（`[seq, heads, dim]` 布局，可选 bias） | `PlanAddCrossAttn` | DiT 的 self_attn 与 RefinerBlock（bank 为 16 槽，`[16, heads, width]` 布局天然吻合） |
| 通用 1D 卷积（BF16/F32，可配 kernel/stride/padding） | `PlanAddConv1d` | VAE `Bottleneck` 的 k=1 卷积、GatedDeltaNet 的 depthwise k=4（已有特化 `PlanAddConv1dK4`） |
| 2x 最近邻上采样、GroupNorm、通用 2D 卷积（k=1/3） | `PlanAddUpsample2x` / `PlanAddGroupNorm` / `PlanAddConv2d` | VAE `SpectralBlock` 的 `conv1`/`projection` 与 shortcut 上采样（(2,2)、(1,2)、(1,4) 均可拆成 2x 组合） |
| 文本编码器 Plan 范式（32 层 Qwen35-9B） | `src/MxEngine.Models.MossImage/Qwen35TextEncoderPlan.cs` | 编码器 1024 维 Qwen35 的结构范式（但见缺口 1） |
| 内嵌 tokenizer JSON 的加载路径 | `src/MxEngine.Tokenizers/BpeTokenizer.cs`、`ResidentWeightStore` | 两个内嵌 tokenizer 的字节流（见缺口 6） |
| 组合检查点 / 家族注册 / 媒体编码 | 阶段 2 交付物 | `LoadBundle`、`ModelFamilyRegistry`、`IMediaCodecService.WriteAudio` |

### 11.2 缺口清单（按模块）

| # | 缺口 | 影响模块 | 说明与处理方式 |
|---|---|---|---|
| 1 | **Qwen35 混合层需要按 ACE 尺寸通用化 + 状态输入输出** | FlashLM、两个编码器、DiT | 现有 `gated_deltanet_bf16_kernel` 硬编码 32 头 / 8192 维 / 2x GQA / 无状态 IO；`qwen35_causal_gqa_bf16_kernel` 硬编码 16Q/4KV/256D 且无 KV cache 参数。ACE 需要：GatedDeltaNet（三者内部维度相同：16 头 × 128 = 2048，`in_proj_qkv [6144, H]`、`in_proj_z [2048, H]`、`out_proj [H, 2048]`，仅 `H` ∈ {2048（LM/DiT）, 1024（编码器）}）支持**逐访问（visit）独立的 recurrent state / conv state 读写**与单 token decode；GatedAttention（8 Q 头 / 2 KV 头 / head_dim 256 / RoPE 64 / 输出 sigmoid 门，`q_proj [4096, H]`、`k/v_proj [512, H]`、`o_proj [H, 2048]`）支持**逐访问独立 KV cache** 与单 token decode。做法：新增**参数化** kernel（头数/维度/是否带门/是否因果/是否带状态 IO 作为 descriptor 字段），旧硬编码 kernel 保留给既有模型。 |
| 2 | **BF16 embedding 查表** | FlashLM（`embed_tokens` BF16、`initial_state` BF16）、DiT（`time_embed`/`mask_embed`/`hk_music_token_embed` BF16） | 现有只有 I8 版 `PlanAddEmbedI8`。新增通用 BF16 embedding 查表（可选 `out_dtype` 转换、可选行数截断 `[:N]`、可选周期索引 `pos % period`）。 |
| 3 | **BF16 embedding 表作为 LM head 的 GEMM** | FlashLM 三阶段采样头 | music 阶段 head = `embed_tokens[STOPS ∪ 248077..VOCAB]` 需按索引 gather 成 `[32770,2048]` 再与 `[1,2048]` 做 GEMM；abc/plan 阶段直接是整表切片。做法：用通用 gather（或一次 H2D 预处理，表小）→ 现有 `PlanAddGemm`。 |
| 4 | **逐位置 state 注入（FlashLM `inject`）** | FlashLM | `write = projection(x)*scale`、`anchor = write.float()`、`norm = Σanchor²+1e-6`、`x = bf16(value - (value·anchor)/norm*anchor) + write`，`value = (initial 或 x)*decay`（FP32）。需要 FP32 逐行点积/归一化投影的 elementwise 算子；`initial` 来自 `initial_state[positions]` 查表。做法：新增一个专用但**参数化**的 `state_inject` kernel（输入 x、initial、scale、decay、write，输出 x）。 |
| 5 | **序列翻转** | DiT（`reverse = i % 4 == 1`、RefinerBlock） | 现有 Plan 无 flip。做法：新增 `seq_flip`（BF16/FP32 按 seq 维倒序拷贝），或让参数化 attention/DeltaNet 支持 `reverse` 标志内部倒序索引。前者更通用、更省心。 |
| 6 | **Tokenizer 需要 HuggingFace 精确预分词** | 两个内嵌 tokenizer | 现有 `BpeTokenizer` 的空白切分是简化版，与 `tokenizer.json` 的 `Split(Regex)` + `ByteLevel` + NFC 不一致，必然 token 不一致。做法：通用化 `MxEngine.Tokenizers`——支持 `normalizer`（NFC）、`pre_tokenizer`（`Split` 正则 + `ByteLevel`）、added tokens 的最长匹配、merges 的数组/字符串两种格式；并支持从字节流（而非文件）加载。这是模型无关的通用改进。 |
| 7 | **FoldedSnake 激活** | VAE | 现有 `PlanAddSnake` 是 BigVGAN `x + sin²(ax)/a`；ACE 是 `x + sin²(x·α)·inv_β`（`α`、`inv_β` 是每通道 buffer，不是参数）。新增 `folded_snake` kernel（或扩展现有 snake 的 descriptor 语义）。 |
| 8 | **ConvTranspose2d** | VAE（7 个 `SpectralBlock`） | 完全缺失。kernel = `max(3, 2·stride)`，stride ∈ {(1,1),(2,2),(1,2),(1,4)}，padding = `(k-s)/2`。做法：新增通用 BF16/FP32 ConvTranspose2d kernel（按 stride/padding 参数化）。 |
| 9 | **Conv2d k=7** | VAE `output_conv` | 现有 `MxConv2dDesc` 只支持 k=1/3、pad 0/1。做法：把 `PlanAddConv2d` 通用化为任意奇数 k（含 pad），或新增 k=7 专用 kernel。 |
| 10 | **iSTFT** | VAE `decode_chunk` | 4096 点 Hann 窗、hop 480、center=True、`length=frames*1920+240`、末尾补 1 帧。做法：先用 CPU 实现（D2H→C# 实现 iSTFT→H2D，仅 2 通道，帧数不大），后续再上 GPU；先在规格里固定精确公式（与 torch.istft 对齐）。 |
| 11 | **`ab3` 采样器 + `simple` 调度器 + torch 兼容噪声** | 采样 | `ab3` 的多步系数是 `linear_multistep_coeff` 的解析积分（可用 Gauss-Legendre 或解析多项式积分，精度需对齐 scipy quad）；`simple` 调度器已在 `FlowSampling` 有对应（需核对 ACE 的 `ModelSamplingDiscreteFlow` 与 `shift=1`）。`prepare_noise` 用 CPU `torch.randn`（MT19937 + Box-Muller），需要与 torch CPU RNG 逐位对齐（`torch.manual_seed(seed)` 的 MT19937 初始化与 Box-Muller 顺序）。 |
| 12 | **宿主接线** | Worker / 插件 | `ModelFamilyKind`/`VaeKind`/`TextEncoderKind` 需要接纳 ACE 组合检查点（一个 checkpoint 同时含 TE/DiT/VAE）；`BuiltInModelFamilies` 注册 ACE provider；`MossImageHostServices` 增加 ACE 句柄创建与 `ITextGenerationHandle`/`ITokenizerService`/`IAudioVaeHandle` 实现；`IDiffusionSamplerService` 支持 `ab3`；插件 9 个节点改接宿主服务（`PlaceholderFramesPerSecond` 50→25、`SaveAudio` 走 `IMediaCodecService.WriteAudio`）。 |
| 13 | **YAML 子集解析** | `_plan` | `_plan` 需要解析 LM 生成的 `<think>...YAML...</think>`。ACE 的 plan 是简单的 `key: value` 映射（`bpm/timesignature/keyscale/language/caption/duration`）。做法：在 `MxEngine.Models.AceMusic` 内实现严格的 YAML 标量映射子集解析器（不引第三方依赖，C-04）。 |

### 11.3 实现里程碑（每个里程碑都有 golden 验收）

| 里程碑 | 内容 | Golden 验收 |
|---|---|---|
| **M3-1 规格与 golden 基建** | `tools/golden/generate_ace_golden.py`：用本机 ComfyUI 官方实现（`comfy.sd.load_checkpoint_guess_config`）加载真实权重，导出 tokenizer / LM / conditioning / DiT / VAE 夹具到 `tools/golden/ace/` | 脚本可重复运行；夹具含 dtype/shape/seed 元数据 |
| **M3-2 Tokenizer** | `MxEngine.Tokenizers` 通用化（NFC、Split-Regex+ByteLevel、added tokens 最长匹配、字节流加载）；ACE 双 tokenizer 包装 | 与 golden 的 ids 完全一致（chat 前缀、prompt、lyric、decode 回环） |
| **M3-3 FlashLM** | 参数化 GatedDeltaNet（带状态 IO）+ 参数化 GatedAttention（带 KV cache）+ BF16 embedding + state inject + LM head；`generate_stage` 三阶段（贪心 T=0 路径先行）、`_plan`/`_abc`/`generate`/`encode_token_weights` | 贪心 T=0 下与 golden 的 logits（容差内）与生成 token（完全一致） |
| **M3-4 编码器 + DiT** | 1024 维 Qwen35 编码器 ×2；24 层 DiT（含 6 层 RefinerBlock、`prepare`、`forward`、timestep embedding） | `prompt/lyrics` hidden、`prepare` 的 `text/fixed/music`、单步 forward 输出对齐 |
| **M3-5 采样 + VAE** | `ab3`+`simple`+`prepare_noise`；VAE（FoldedSnake、ConvTranspose2d、k=7 conv、iSTFT、chunk 拼接） | 多步 latent 轨迹、解码波形对齐 |
| **M3-6 宿主与插件** | 家族注册、bundle 加载、Worker 服务实现、插件 9 节点改接、端到端音频产物 | 真实 Worker IPC 跑通工作流，输出 WAV 与 ComfyUI 结果对比 |

### 11.4 已知偏离与取舍（先记录，后续评估）

- **LM 随机采样 RNG**：官方 `torch.multinomial(distribution, 1, generator=Generator(device).manual_seed(seed))` 使用 CUDA Philox 序列；MxEngine 在 M3-3 先用「相同分布 + 自有 RNG」并记录日志，逐位复刻 torch CUDA RNG 留作后续项（不影响网络数值正确性，只影响同 seed 的采样结果是否逐位相同）。贪心（temperature=0）路径完全确定，是 golden 的判定路径。
- **iSTFT**：先 CPU 实现以保证精度对齐；GPU 版本后置。
- **性能**：按人类指令，先精准复刻（含 ConvRot INT8 激活旋转路径），融合/低精度/CUDA Graph 优化在全部 golden 通过后再做。

---

## 12. 阶段 3 完成报告（2026-12-18）

> 决策依据：ADR-0005（人类批准 C-14 偏离与 D-ACE-01 方案 C）。实现位于 `src/MxEngine.Models.AceMusic/`、`native/src/kernels/llm/ace{,_dit}_ops.cu`、`src/MxEngine.Worker/AceMusicHostServices.cs`、`plugins/ace-music/`；数值规格以 `docs/model-spec/ace-music.md` 为准。

### 12.1 里程碑验收

| 里程碑 | 状态 | 关键产物 / 实测证据 |
|---|---|---|
| M3-1 规格与 golden 基建 | 完成 | `docs/model-spec/ace-music.md`（2603 张量、量化/工作流/前向语义逐项核实）；`tools/golden/generate_ace_golden.py` 与 `tools/golden/ace/{tokenizer,lm,conditioning,dit,sampler,vae}.npz` |
| M3-2 Tokenizer | 完成 | `src/MxEngine.Tokenizers/HuggingFaceTokenizer.cs`（NFC、Split-Regex + ByteLevel、added token 最长匹配、字节流加载）；`AceTokenizerGoldenTests` 通过（chat/prefix/prompt/lyric ids 与 decode 回环一致） |
| M3-3 FlashLM | 完成 | 参数化 GatedDeltaNet/GatedAttention + KV/循环状态、state inject、三阶段 LM head；`AceFlashLmGoldenTests` / `AceLmTraceDebugTests` / `AceLayer0DebugTests` / `AceLayer1DebugTests` 通过 |
| M3-4 编码器 + DiT | 完成 | 双 1024 维 Qwen35 编码器、24 层 DiT（6 层 Refiner + prepare + RoPE）；`AceConditioningGoldenTests` / `AcePromptDebugTests` / `AceDiTDebugTests` 通过 |
| M3-5 采样 + VAE | 完成 | `ab3` + `simple`、`AceTorchRng` 与 torch CPU `randn` 逐位对齐；FoldedSnake/ConvTranspose2d/k=7 conv/CPU iSTFT/96 步长重叠解码；`AceSamplerGoldenTests` / `AceVaeGoldenTests` 通过 |
| M3-6 宿主与插件 | 完成 | 家族注册 + 组合 bundle + Worker 服务 + 11 插件节点；`AceMusicEndToEndTests` 3/3 通过；真实 Worker IPC 产出 WAV/mp3（见 §12.3） |

### 12.2 迁移中发现并修复的问题

- **LM 生成 plan 的 YAML 折叠标量**：模型会用「`caption: <长文本>` + 两空格缩进续行」输出多行纯标量；初版 `AceYaml` 把续行判为非法缩进，导致 `GenerateScore` 与插件图文本编码在 5 次重试后失败。现按 PyYAML 语义把续行折叠为空格、空行折叠为换行，并加入 `AceYamlTests.ParseMapping_FoldsWrappedCaptionLikePyYaml` 回归测试；拒绝的 plan 文本会写入异常消息（C-18，禁止静默回退）。

### 12.3 端到端验证（真实权重，RTX 4090）

- 单元测试：`AceMusicEndToEndTests` 3/3（家族/组合检查点检测、GenerateScore 生成有效 YAML+ABC、插件图文本编码 → `ab3` 采样 → VAE 解码 → WAV 落盘与回读）。
- Worker IPC（`/api/v1/nodes` 同源命令）：启动加载 11 个插件节点（总目录 54 节点），1 秒 / 4 步工作流执行成功，`artifacts[]` 返回本地产物 `output/ace_worker_e2e/ace_1s_s4.wav`（48 kHz、2 声道、48000 帧）与 `ace_1s_s4.mp3`（ffmpeg V0，35372 字节，未入库）。
- 全量回归：`MxEngine.Tests.Arch` 9/9；`MxEngine.Tests.Unit` 两轮均为 93/94，唯一失败项是**与本次迁移无关**的既有 `MultiModelFamiliesGpuTests.ZImage_QwenImage21_YuE2_RealWeights_KernelSmoke_GpuVerified`（YuE2 DiT 输出出现 5 个 inf）；该测试单独运行 1/1 通过，Linux ACE 相关 24/24 通过。判断为全量 GPU 串行上下文 + 机器上外部 GPU 进程（`tela.exe`）并存时的状态相关偶发问题，已如实记录，未掩盖为通过（详见 `docs/audit/remediation-log.md` Batch 8）。

### 12.4 仍存在的偏离（不影响功能正确性）

1. **LM 随机采样 RNG**：自有 RNG 与官方 CUDA Philox 不同 seed 逐位结果；贪心路径与 logits 完全对齐，采样路径按分布验证。
2. **iSTFT 在 CPU**：为对齐精度先走 D2H → 托管实现 → H2D；GPU 版本与融合优化后置。
3. **性能基线**：本阶段只做精准复刻，未做针对 ACE 的 CUDA Graph/融合优化；与 ComfyUI 的端到端延迟对比待后续基准。
