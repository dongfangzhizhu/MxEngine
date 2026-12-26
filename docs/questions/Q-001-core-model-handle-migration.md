# Q-001: 核心 `src/MxEngine.Worker` 中家族专属句柄下沉与 A-03 依赖边界冲突

- 提出者：agent（Batch 14 审计整改复核）
- 阻塞的任务 / PR：审计行动清单 6（P1-2a：清理核心 `src/` 残留的家族专属宿主代码）
- 相关规则：`AGENTS.md` A-01/A-02/A-03、§4.1 C-04、§15.4、§16.2；`tests/arch/MxEngine.Tests.Arch/ArchitectureRulesTests.cs` 的 `Rule_A01_A02`、`Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers`、`Rule_A38`

## 现象 / 缺口

Batch 9（提交 `9d9a259`）已将 AceMusic/MossImage 的**模型实现**（7,054 LOC）从 `src/` 迁出到 `plugins/{ace-music,moss-image}/model/MxEngine.Models.*`，Batch 13 进一步把 `ModelFamilyRouting` 与 `AceMusicHostService` 的家族启发式改为引用 `IModelFamily` 权重 schema（单一事实来源）。但以下家族专属宿主代码仍位于核心：

| 文件 | 体量 | 内容 |
|---|---|---|
| `src/MxEngine.Worker/MossImageHostServices.cs` | ~1003 行 | `MossImageDitModelHandle`、`MossImageDitPlan`、4D RoPE、采样循环 |
| `src/MxEngine.Worker/AceMusicHostServices.cs` | ~641 行 | `AceMusicDiTHandle`、三阶段自回归与状态注入宿主桥接 |
| `src/MxEngine.Nodes.MossImage/MossImageNodes.cs` | ~143 行 | `moss_image.*` 节点与 `BuiltInNodePackages.cs:66-74` 内建注册 |

`Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 限制模型包只能引用 `MxEngine.Interop/Runtime/Models.Abstractions/Formats/Tokenizers/Sampling`，禁止引用 `Node.Sdk`/`Worker`/`Engine`/`Plugins`；因此无法在不改变架构规则或句柄接口归属的前提下，把 `MossImageDitModelHandle` / `AceMusicDiTHandle`（依赖 `ISampleableModelHandle` 等 Worker 契约与节点 SDK 类型）直接下沉到现有模型包。

## 已尝试的核实方式与结果（附来源）

- 核对 `ArchitectureRulesTests.cs:463-500`：`Rule_A03` 的 `allowed` 集合明确不含 `MxEngine.Nodes.Sdk` 与 `MxEngine.Worker`，且 `Rule_A01_A02` 禁止核心层反向依赖模型包。
- 核对 `plugins/ace-music/model/MxEngine.Models.AceMusic/AceMusicModelFamily.cs` 与 `plugins/moss-image/model/MxEngine.Models.MossImage/MossImageModelFamily.cs`：两者已实现 `IModelFamily` 完整契约（权重 schema、动态 shape、状态机、加载器绑定），但只承担元数据与工厂绑定，不含 GPU 句柄执行逻辑。
- 核对 `src/MxEngine.Worker/ModelFamilyHostIntegration.cs`（Batch 12）：`ModelFamilyCatalog` / `ModelStateMachine` / `DynamicShapeContract` 已接入宿主检测、权重校验与采样状态机，但执行句柄本体仍在 `MossImageHostServices` / `AceMusicHostServices`。

## 可选方案及各自影响

1. **方案 A（推荐）：抽离宿主计算接口到 `MxEngine.Models.Abstractions`，把句柄实现下沉到外部模型包**
   - 将 `ISampleableModelHandle`、`IDiffusionSamplerService` 等句柄/执行契约从 `MxEngine.Worker` 上移到 `MxEngine.Models.Abstractions`（核心数据面层），扩展 `Rule_A03` 允许模型包引用该程序集（已在 allowed 中）。
   - 把 `MossImageHostServices.cs` / `AceMusicHostServices.cs` 的句柄与计划实现迁移到 `plugins/{moss-image,ace-music}/model/MxEngine.Models.*`，Worker 只保留通用组合根与按 `architecture_id` 的反射/工厂分派。
   - 影响：触及受保护架构规则与 Worker 公共契约，需同步更新 `ArchitectureRulesTests`、组合根与模型包 csproj；迁移后核心 `src/` 家族专属代码接近清零，A-38 单一事实来源彻底闭环。
2. **方案 B：保留核心句柄，明确将 A-38/P1-2a 口径收敛为「模型实现与 schema 外置，宿主句柄允许内置」**
   - 更新 `AGENTS.md` 与架构规则/审计清单的口径，承认核心组合根持有家族句柄是刻意设计。
   - 影响：改动最小、无回归风险，但核心 `src/` 仍保留约 1,800 行家族专属代码，与 P1-2「模型剥离」目标存在措辞落差。
3. **方案 C：把节点也一并外迁到插件包**
   - 需额外解决 `BuiltInNodePackages` 内建注册顺序与插件覆盖优先级（Batch 13 ADR 说明中已判定该显式注册属有意设计）。
   - 影响：范围最大，且会改变现有预设工作流的节点解析顺序，不建议与方案 A 同时执行。

## 期望的人类决策

请明确选择方案 A / B / C（或给出其他边界），并确认是否批准随之修改 `ArchitectureRulesTests` 及 `AGENTS.md` 对应条款。按 `AGENTS.md` §15.4，本轮不改架构规则、不擅自选择方案；若批准方案 A，将同步补 ADR-0006 并记录 `docs/licenses/ledger.md`（如涉及新依赖）。

## 人类决策结果（2026-12-26，已闭环）

人类回复：「2、可以修改A-03规则，以满足最新的需求」→ 采纳方案 A，批准同步修改 `ArchitectureRulesTests` 与 `AGENTS.md`。

- 决策记录：`docs/adr/0006-a03-model-package-sdk-handles.md`（ADR-0006）；不新增第三方 NuGet 依赖（C-04）。
- `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 的 allowed 集合新增公开契约程序集 `MxEngine.Nodes.Sdk`（句柄/负载契约），并显式断言禁引 `Worker`/`Engine`/`Plugins`/`Server` 等内部程序集；`AGENTS.md` A-03 同步增补该边界条款。
- 6 个家族句柄实现已从 `MossImageHostServices.cs`/`AceMusicHostServices.cs` 删除并迁入两个模型包的 `HostHandles.cs`（`ModelStateMachine` 直接经 `new ModelStateMachine(<Family>.ArchitectureIdValue)` 构造）。
- 4 个 `moss_image.*` 节点迁入新插件 `plugins/moss-image`（`MxEngine.Plugins.MossImage`），`src/MxEngine.Nodes.MossImage` 已删除；Worker/测试引用该插件并通过插件导出的工厂表桥接默认注册，TypeId 不变。
- 新增 `Rule_P12a_ModelHandlesAndMossNodesLiveInExternalPlugins_NotInCoreSrc` 门禁；剩余如实保留项为 `ModelFamilyKind.MossImage` 兼容枚举与 Worker 通用组合根（见 ADR-0006 后果节）。
