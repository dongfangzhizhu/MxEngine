# ADR-0006: Q-001 方案 A — 允许外部模型包引用公开 Nodes.Sdk 契约以承接家族 GPU 句柄，MOSS 节点迁入插件

- 状态：已接受（人类在对话中明确批准修改 A-03）
- 日期：2026-12-26
- 决策者：项目人类负责人
- 关联：`AGENTS.md` A-01/A-02/A-03/A-38/A-40、§15.4、§16.2；`docs/questions/Q-001-core-model-handle-migration.md`；`tests/arch/MxEngine.Tests.Arch/ArchitectureRulesTests.cs`（`Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers`、`Rule_A03_BuiltInNodesOnlyReferenceNodesSdk`、`Rule_P12a_ModelHandlesAndMossNodesLiveInExternalPlugins_NotInCoreSrc`）

## 背景

`docs/questions/Q-001-core-model-handle-migration.md` 记录了 P1-2a 的规格缺口：MOSS-Image 与 ACE-Music 的模型实现（Plan、Engine、VAE、Tokenizer 编码器）已在 `plugins/{moss-image,ace-music}/model/MxEngine.Models.*` 中，但它们的 GPU 句柄实现（`MossImageDitModelHandle`/`Flux2VaeModelHandle`/`Qwen35TextEncoderHandle` 与 `AceMusicDiTHandle`/`AceMusicAudioVaeHandle`/`AceMusicClipHandle`）仍是 `src/MxEngine.Worker` 宿主类的私有嵌套类，因为句柄契约 `IModelHandle`/`IVaeHandle`/`ITextEncoderHandle`/`IAudioVaeHandle` 以及 `MusicScoreRequest` 等类型定义在公共契约程序集 `MxEngine.Nodes.Sdk`，而 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 的 allowed 集合只允许 `Interop`/`Runtime`/`Models.Abstractions`/`Formats`/`Tokenizers`/`Sampling`。同时 `moss_image.*` 四个节点仍内建于 `src/MxEngine.Nodes.MossImage` 并在 `BuiltInNodePackages` 中显式注册。

人类在 2026-12-26 明确回复：「2、可以修改A-03规则，以满足最新的需求」，即采纳 Q-001 推荐的方案 A 边界，并授权同步修改架构测试与 `AGENTS.md`。

## 选项

- 方案 A：扩展 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` allowed 集合加入公开契约程序集 `MxEngine.Nodes.Sdk`；句柄实现下沉到两个外部模型包；`moss_image.*` 节点外迁到 `plugins/moss-image` 插件（删除 `src/MxEngine.Nodes.MossImage` 与内建注册）。
- 方案 B：维持核心持有家族句柄，收敛 P1-2 口径（不满足人类对核心剥离的诉求）。
- 方案 C：把 `IModelHandle` 等契约从 `Nodes.Sdk` 物理搬到 `Models.Abstractions`（需改动全仓库 `using` 并触碰 `Rule_C1_C2` 对 `Models.Abstractions` 文件的冻结清单，churn 大、收益有限）。

## 决策

1. **A-03 外部模型包依赖边界（新口径）**：位于 `plugins/<family>/model/` 且带 `<MxModelPackage>true</MxModelPackage>` 的外部模型包，允许引用以下宿主提供的程序集（且仅这些）：
   `MxEngine.Interop`、`MxEngine.Runtime`、`MxEngine.Models.Abstractions`、`MxEngine.Formats`、`MxEngine.Tokenizers`、`MxEngine.Sampling`、`MxEngine.Nodes.Sdk`。
   - 新增 `MxEngine.Nodes.Sdk` 的理由：它是 A-03 本来就允许所有第三方插件引用的公开契约程序集；模型包承接句柄只使用其中的接口与数据契约，不引用任何内部实现。
   - 继续明确禁止引用 `MxEngine.Worker`、`MxEngine.Engine`、`MxEngine.Plugins`、`MxEngine.Server`、`MxEngine.Server.ComfyCompat`、`MxEngine.Platform` 与其它 `MxEngine.Nodes.*` 内置节点程序集（`ArchitectureRulesTests` 中显式断言）。
2. **句柄归属**：6 个家族句柄类以 `public sealed` 形式迁入 `plugins/moss-image/model/MxEngine.Models.MossImage/HostHandles.cs` 与 `plugins/ace-music/model/MxEngine.Models.AceMusic/HostHandles.cs`。句柄内的 `ModelStateMachine` 直接由 `Models.Abstractions` 构造（`new ModelStateMachine(<Family>.ArchitectureIdValue)`），不再依赖 Worker 的 `ModelFamilyHostCatalog`。Worker 的 `MossImageHostServices` / `AceMusicHostService` 仅保留通用组合根（缓存、加载器路由、采样编排）与公开句柄的组装。
3. **节点外迁**：新建 `plugins/moss-image/MxEngine.Plugins.MossImage.csproj` 与 `plugin.json`（`pluginId = com.mxengine.moss-image`），把 4 个节点（TypeId 保持 `moss_image.dit_loader`、`moss_image.vae_loader`、`moss_image.text_encoder_loader`、`moss_image.layout_prompt` 不变）迁入命名空间 `MxEngine.Plugins.MossImage`；删除 `src/MxEngine.Nodes.MossImage` 目录与 `BuiltInNodePackages` 中手写的 `moss_image.*` 注册（工厂表 `MossImagePluginNodes.NodeFactories` 定义在插件内，为注册的唯一事实来源）。核心内建节点目录阈值由 ≥4 调整为 ≥3（Core、ZImage、QwenImage）。为保持以下既有契约不破坏：(a) WebUI `app.js` 预设与 `nodes.js` 在未传 `--plugins-dir` 时仍要求 `Program.RegisteredNodeFactories` 含 `moss_image.*`；(b) CLI 直接 T2I 路径与测试直接 `new` 节点，Worker 与单元测试工程显式引用该插件项目，`BuiltInNodePackages` 仅保留一个不含任何字面量的兼容桥 `BundledMossImagePluginBridgePackage` 转发插件导出的工厂表；`Program.MergeNodeFactories` 对这类桥接项在插件动态加载时以插件的沙箱工厂覆盖去重（其它内建节点仍严格拒绝同名冲突）。插件 `MxEngine.Plugins.MossImage` 已加入 `MxEngine.sln`，保证 `plugin.json` 指向的 `bin/Release/net8.0/` 产物在 Release 构建后真实存在。
4. **MOSS 检测去硬编码**：`ModelFamilyRouting` 的宽松 MOSS 回落仅使用 `IModelFamily.Weights.RequiredSentinelKeys`，删除 `proj.qkv + q_norm` 字面量特判；架构标识引用 `MossImageModelFamily.ArchitectureIdValue`。

## 后果（含对 §12、§13 的影响）

- 核心 `src/` 中不再有任何 `MxEngine.Models.*`（除 Abstractions）与 MOSS 内建节点目录；6 个家族句柄实现与 4 个 `moss_image.*` 节点全部由插件侧持有。第三方若需基于 `IModelHandle` 实现自定义家族句柄，可直接依赖公开 `Nodes.Sdk`，具备与内置模型包同等能力（符合 A-03 的初衷）。
- `moss_image.*` 不再通过 `BuiltInNodePackages.CreateDefaultNodeFactories()` 无条件出现在无插件的默认节点字典中；需要按字符串 TypeId 解析 `moss_image.*` 的外部宿主必须加载 `plugins/moss-image` 插件。当前仓库内测试与 CLI 路径按类型直接实例化或显式加载插件，不受影响。
- `ModelFamilyKind.MossImage` 枚举值仍保留在 Worker 的路由兼容层（存量调用点约 17 处），这是本轮如实保留的剩余兼容层，不属于模型实现/句柄代码。
- 不新增任何第三方 NuGet 包、不改变许可证合规边界（C-04/C-13/C-14 不变），§12 扩展点与 §13 测试矩阵无破坏性影响。

## 验证方式

- 新增 `Rule_P12a_ModelHandlesAndMossNodesLiveInExternalPlugins_NotInCoreSrc`：断言 `src/MxEngine.Nodes.MossImage` 不存在、Worker 宿主文件不再包含上述 6 个句柄类的类声明、两个 `HostHandles.cs` 均含对应 `public sealed class`、`BuiltInNodePackages` 不直接 `new` 节点类。
- 更新 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 的 allowed 集合及显式禁引断言；`MxEngine.Tests.Arch` 全量通过。
- `plugins/moss-image` 插件经 `PluginHost.LoadFromDirectories` 加载可发现 4 个 `moss_image.*` 节点（由单元测试覆盖）。
- Windows 与 WSL2 Debian 双平台 Release 构建 0 警告 0 错误，Arch/CPU/GPU 回归与 YuE2 真实权重端到端复跑结果记录于 `docs/audit/remediation-log.md` Batch 15。
