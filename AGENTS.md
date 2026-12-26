# AGENTS.md：开发规范与约束

> **文档版本**：0.1（草案，待人类审阅后冻结为 1.0）
> **适用对象**：所有参与本项目的 AI agent / 自动化开发工具 / 人类开发者
> **一句话目标**：用 .NET + 自研 CUDA 原生运行时，脱离 Python，完整替代 MOSS-Image 的 ComfyUI 工作流，目标硬件 RTX 4090，平台 Linux + Windows。

---

## 0. 如何使用本文档

1. **开工前必须读完本文档**，并读 `docs/model-spec/moss-image.md`（见 §3）。没读完不得提交代码。
2. 优先级：**本文档 > issue / PR 描述 > agent 自己的推断**。
3. 如果任务与本文档冲突，**停下来**，按 §15.4 提交 `docs/questions/Q-xxx.md`，不要自行选择。人类在 issue 中明确批准的偏离可以执行，但必须同步补一份 ADR（§16.2）。
4. 本文档里出现 `TBD` 或"待核实"的内容，**禁止凭记忆或猜测补全**。必须从参考实现或权重文件读取，并把核实结果和来源写入 `docs/model-spec/moss-image.md`。
5. 规范性用语：**必须 / 禁止** 是硬约束，违反即视为 PR 不合格；**应当** 是默认做法，偏离需在 PR 描述里说明理由；**可以** 是允许但非必须。
6. 每条规则有编号（如 `C-07`、`A-12`），PR 描述和代码注释引用时请带编号。

---

## 1. 项目定义

### 1.1 目标

- **G-1**：在一台 RTX 4090 上，端到端运行 MOSS-Image 的全部能力（文生图、布局引导、编辑、深度控制、提示词增强），不依赖 Python。
- **G-2**：部署稳定性优先：启动自检、显存预检、进程隔离、版本钉死、可复现。
- **G-3**：性能优先：在相同硬件、相同精度、相同步数下，**不低于** ComfyUI 基线，并通过融合、低精度、CUDA Graph 争取显著领先。
- **G-4**：架构可扩展，后续加入新模型、新精度、新架构时**不推翻核心接口**。

### 1.2 Phase 1 非目标（现在不做，但接口要预留，见 §12）

- 非 NVIDIA GPU；非 sm_89 的验证（构建系统需可配置，但不承诺支持）
- 多卡、分布式
- MOSS-Image 以外的模型（Flux、视频模型等）
- 显存不足时的 block swap / offload 管理器（4090 上 int8 全驻留，见 §3.3）
- fp8、nvfp4、GGUF
- NuGet 在线插件市场
- 兼容所有 ComfyUI 第三方节点
- 商业化相关功能（账号、计费等）

### 1.3 阶段划分

| 阶段 | 范围 | 对应里程碑（§14） |
|---|---|---|
| **Phase 1a** | 文生图 + 布局引导，全流程跑通，性能达标，节点系统可用 | M0 ~ M4 |
| **Phase 1b** | LoRA、编辑、深度控制、提示词增强器（自回归生成） | M5 |
| **Phase 2** | 第二个模型、fp8、offload、其他显卡架构等 | 另立文档 |

---

## 2. 术语与约定

| 术语 | 含义 |
|---|---|
| **L0** | 原生核心（C++/CUDA，导出 C ABI），目录 `native/` |
| **L1** | 模型层（.NET）：Tensor、Plan、模型定义、Tokenizer、Sampler |
| **L2** | 节点层（.NET）：节点 SDK、执行器、插件、API 服务 |
| **Plan** | 一次模型 forward 的已编译算子序列，可重复执行，可被 CUDA Graph 捕获 |
| **Golden fixture** | 由 PyTorch 参考实现导出的中间张量，用于自动对齐验证 |
| **参考实现** | OpenMOSS 官方发布的模型实现（diffusers 格式）。**这是数值行为的唯一真值来源** |
| **Host** | 主程序及其共享程序集，插件只能依赖 Host 提供的运行时 |
| `{Root}` | 根命名空间/项目前缀，**由人类在 M0 前确定**（D-07），统一定义在 `Directory.Build.props` 里，禁止在代码里硬编码其他前缀 |

---

## 3. 事实登记册（Fact Register）

> 以下信息来自公开页面（ComfyUI 官方文档、Hugging Face 上的模型卡），**未经验证**。M0 阶段必须对照参考实现和权重文件逐条核实，结果写入 `docs/model-spec/moss-image.md`。核实之前，**禁止基于这些数字写死常量**。

### 3.1 初步已知（待核实）

| ID | 内容 | 来源 | 状态 |
|---|---|---|---|
| F-01 | DiT 约 5B 参数，42 层，单流结构，252 个 GEMM 线性层（每层 6 个：`proj.{q,k,v,o}`、`ffn_up_gate`、`ffn_down`） | HF 模型卡 | 待核实 |
| F-02 | 文本编码器为 Qwen3.5-9B，VAE 为 FLUX.2 small VAE | docs.comfy.org MOSS-Image 教程 | 待核实 |
| F-03 | 画布宽高须为 16 的倍数；提示词长度约 4K token | docs.comfy.org 教程 | 待核实 |
| F-04 | int8 ConvRot：权重按每 256 列一组做 Hadamard 旋转后量化为 int8，每个输出行一个 fp32 scale；其余参数（embedder、modulation、norm、head）保持 bf16 | HF 模型卡 | 待核实 |
| F-05 | 推荐采样：50 步、guidance 3、shift 5，**非**步数蒸馏；负分支在第 22 层跳过 | HF 模型卡、civitai | 待核实 |
| F-06 | 社区基准中用到 ER-SDE 采样器与 "Spectrum" 加速 | HF 模型卡 | 待核实，具体算法未知 |
| F-07 | 提示词增强器复用同一个文本编码器，做自回归改写 | docs.comfy.org | 待核实 |
| F-08 | 模型文件中含运行时重建的派生旋转频率 buffer（RoPE） | HF 模型卡（WanGP 版） | 待核实 |
| F-09 | 官方权重为 Apache-2.0，参考实现位于 OpenMOSS/MOSS-Image 仓库 | GitHub、docs.comfy.org | 待核实 |

### 3.2 必须在 M0 核实的问题清单

下列问题**没有答案之前，对应模块禁止开始编码**。答案写入 `docs/model-spec/moss-image.md`，每条附来源（文件路径+行号，或权重 key）。

| ID | 问题 | 阻塞的模块 |
|---|---|---|
| V-01 | Qwen3.5 的完整结构：是否含线性注意力 / Gated DeltaNet 等非标准层？是否带 MoE？层数、hidden、头数、KV 头数、norm 类型 | 文本编码器 |
| V-02 | 条件取自哪一层的隐状态？取最后一层还是中间层？是否做拼接 / 投影？padding 与 attention mask 的语义 | 文本编码器、条件张量 |
| V-03 | Tokenizer：词表来源、特殊 token、chat template 的确切格式、最大长度与截断策略 | Tokenizer |
| V-04 | DiT 超参：hidden size、head 数、head dim、patch size、MLP 比例与激活（SwiGLU / GEGLU?）、norm 类型与位置 | DiT |
| V-05 | RoPE：各轴维度划分（文本、图像 h/w、布局、参考图）、theta、位置编码的生成规则 | DiT |
| V-06 | Modulation 方式（AdaLN? 参数从哪里来？timestep embedding 的构造） | DiT |
| V-07 | CFG 实现：条件与无条件分支是否 batch 合并；"第 22 层跳过负分支"的精确语义 | DiT、Sampler |
| V-08 | VAE：latent 通道数、缩放/平移因子、是否 patchify、下采样倍率、tile 策略；**解码器和编码器是否分开存储** | VAE |
| V-09 | 采样器：flow-matching 公式、shift 的作用方式、sigma 调度、ER-SDE 的精确算法、Spectrum 的精确算法与是否影响精度 | Sampler |
| V-10 | int8 ConvRot 的权重 key 命名、元数据（`.comfy_quant` 等）schema；**激活量化的粒度**（逐 token / 逐 tensor）及激活是否也做同样的旋转；哪些层不量化 | 量化 kernel、权重加载 |
| V-11 | 布局提示的 JSON 格式、文字渲染框的语义 | 布局节点 |
| V-12 | 编辑模式：参考图如何编码并拼接进 token 序列；编辑 LoRA 的作用层与格式 | M5 |
| V-13 | 深度控制：使用哪个深度估计模型，输入输出规格，条件如何注入 | M5 |
| V-14 | 提示词增强器：system prompt、采样参数（温度/top-p）、停止条件 | M5 |
| V-15 | 参考实现中的随机数生成方式（noise 在 CPU 还是 GPU 生成，使用何种 generator） | Sampler、对齐测试 |

### 3.3 显存预算（4090，24 GB，待实测确认）

| 项 | bf16 | int8 ConvRot |
|---|---|---|
| DiT | ~10 GB | ~5.4 GB |
| 文本编码器 | ~16 GB | ~8.5 GB |
| VAE | ~0.3 GB | ~0.3 GB |

结论：**int8 方案全部常驻后约剩 10 GB 给激活，Phase 1 不需要 offload**。bf16 的 DiT 与文本编码器无法同时驻留，因此对齐测试必须能**分别**加载、分别验证（见 §7）。

---

## 4. 硬性约束（Hard Constraints）

违反任何一条，PR 一律拒绝。

### 4.1 技术栈与依赖

- **C-01**　运行时（含 Worker、Server、所有节点）**必须零 Python**。Python 仅允许存在于 `tools/` 目录，用于开发期生成 golden fixture、做对照分析，且**不得**成为构建、测试、运行的前置依赖（fixture 已提交，重新生成才需要 Python）。
- **C-02**　**禁止**使用：TorchSharp / libtorch / PyTorch 任何绑定、ONNX Runtime（Phase 1）、ILGPU、ManagedCuda、CUDA 的第三方 C# 封装库。所有 CUDA 互操作由本项目的 `{Root}.Interop` 自己实现。
- **C-03**　L0 使用 C++17 或更新（版本在 M0 钉死）+ CUDA C++。**禁止**用 C# 编写 GPU kernel。
- **C-04**　新增任何第三方依赖（NuGet、native、header-only）**必须经人类批准**，并登记到 `docs/licenses/ledger.md`（名称、版本、许可证、用途、批准人）。未登记的依赖不得合入。
- **C-05**　**禁止** NativeAOT 作为宿主发布方式（会破坏插件的动态加载）。发布形态为 self-contained + ReadyToRun。
- **C-06**　运行时**必须完全离线**：禁止任何运行期网络访问（模型下载、遥测、更新检查、NuGet restore）。需要联网的操作只能出现在显式的"安装/下载"命令里，并与推理进程分离。

### 4.2 原生边界

- **C-07**　L0 只导出 **C ABI**（`extern "C"`）。**禁止**跨边界传递 C++ 对象、异常、STL 类型。
- **C-08**　**热路径上禁止 native → managed 回调**。需要进度或取消，使用 native 侧的原子标志位或事件，由 managed 侧轮询。
- **C-09**　**热路径（Plan 执行、采样循环）禁止**：`cudaMalloc`/`cudaFree`、`cudaDeviceSynchronize`、使用默认 stream、堆分配（C#/C++ 均是）。
- **C-10**　所有 `unsafe`、`LibraryImport`、函数指针只允许出现在 `{Root}.Interop` 项目内。其他项目**禁止**开启 `AllowUnsafeBlocks`。
- **C-11**　每个 CUDA API 调用的返回值必须检查；每次 kernel launch 之后必须有 launch 错误检查（`cudaGetLastError` 级别，Debug 下可加同步检查）。
- **C-12**　所有跨 ABI 的结构体必须：固定布局、blittable、首字段为 `struct_size` 与 `abi_version`，保留字段显式声明（`reserved[N]`），禁止隐式 padding 依赖。

### 4.3 许可证与来源

- **C-13**　数值行为以 **OpenMOSS 参考实现（Apache-2.0）** 为准。移植时从参考实现翻译。
- **C-14**　**禁止阅读、复制、翻译 ComfyUI 的 `comfy/` 等源码实现**（GPL-3.0）。允许的使用方式：把 ComfyUI 作为**黑盒程序**运行，以产生性能基线和输出对照；阅读其**公开文档**中的 API 和 workflow JSON 格式。
- **C-15**　ComfyUI 兼容层（`{Root}.Server.ComfyCompat`）只实现协议（端点语义、JSON schema），依据公开文档和黑盒观察。**禁止**将 ComfyUI 的前端或服务端代码复制进仓库。是否捆绑其前端属于许可证决策，由人类决定（D-09）。
- **C-16**　任何从第三方 kernel / 论文移植的代码，必须在文件头注明来源与许可证，并登记到 ledger。CUTLASS 等 header 库按 ledger 管理。

### 4.4 稳定性与可复现

- **C-17**　推理 Worker 与 API Server **必须分进程**。CUDA sticky error 只能靠重启进程恢复。
- **C-18**　**禁止静默回退**。任何降级路径（如换用更慢的 kernel、关闭融合、启用 tiling）必须：(a) 由显式策略触发；(b) 写一条结构化日志；(c) 出现在任务结果的元数据里。
- **C-19**　所有版本必须钉死：.NET SDK（`global.json`）、CUDA Toolkit、cuBLAS/cuDNN、编译器、NuGet（lock 文件 + 中央包管理）、驱动最低版本。记录在 `docs/toolchain.lock.md`。
- **C-20**　启动自检不通过**必须拒绝启动**，输出机器可读的报告（§10.3）。**禁止"带病运行"。**
- **C-21**　所有持久化格式（workflow、Plan 缓存、插件清单、IPC 协议、权重缓存）**必须带版本号字段**，并在读取时校验。

### 4.5 平台

- **C-22**　每个 PR **必须同时在 Linux 与 Windows 通过** CI（构建 + GPU 测试）。只在一个平台验证过的代码不得合入。
- **C-23**　平台差异只允许出现在 `{Root}.Platform`（C#）与 `native/src/platform/`（C++）中，业务代码不得出现 `#ifdef _WIN32` 或 `RuntimeInformation.IsOSPlatform` 判断。

---

## 5. 架构

### 5.1 分层与依赖方向

```
┌────────────────────────────────────────────────────────────┐
│ L2 节点层 (.NET)                                            │
│  Server ─ Engine(执行器/缓存) ─ Nodes.Sdk ─ Nodes.* ─ Plugins │
├────────────────────────────────────────────────────────────┤
│ L1 模型层 (.NET)                                            │
│  Models.Abstractions ─ Models.MossImage ─ Sampling           │
│  Tokenizers ─ Formats ─ Runtime(Tensor/Plan/Memory/Weights)   │
├────────────────────────────────────────────────────────────┤
│ Interop (.NET, 唯一允许 unsafe 的项目)                       │
├────────────────────────────────────────────────────────────┤
│ L0 原生核心 (C++/CUDA, C ABI)                               │
│  Context/Stream ─ Allocator ─ Kernels ─ BLAS/DNN 封装 ─ Plan  │
└────────────────────────────────────────────────────────────┘
```

**依赖规则（由架构测试强制，违反则 CI 失败）：**

- **A-01**　依赖只能自上而下。`Nodes.*` 不得引用 `Interop`；`Models.*` 不得引用 `Nodes.*`。
- **A-02**　`Models.MossImage` 的所有模型特有代码（常量、权重名、结构）**不得泄漏**到 `Runtime`、`Models.Abstractions`、`Sampling`、`Engine`。核心层只看见抽象接口。
- **A-03**　`Nodes.Core` 等**内置节点只能使用公开的 `Nodes.Sdk`**，不得使用任何内部 API。这条用来保证第三方插件将来能做到与内置节点同样的事。
  - 外部模型包（`plugins/<family>/model/` 且 `<MxModelPackage>true</MxModelPackage>`）的依赖边界由 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 强制（ADR-0006，人类 2026-12-26 批准）：仅允许引用 `Interop`、`Runtime`、`Models.Abstractions`、`Formats`、`Tokenizers`、`Sampling` 与公开契约程序集 `Nodes.Sdk`（供模型包内实现自身的 GPU 句柄 `IModelHandle`/`IVaeHandle`/`ITextEncoderHandle`/`IAudioVaeHandle` 等），禁止引用 `Worker`、`Engine`、`Plugins`、`Server` 与其它内置 `Nodes.*`。
  - `moss_image.*` 节点已由核心 `src/MxEngine.Nodes.MossImage` 迁入官方插件 `plugins/moss-image`（`MxEngine.Plugins.MossImage`）；`MOSS-Image`/`ACE-Music` 家族 GPU 句柄实现位于各自模型包的 `HostHandles.cs`，不再内嵌于 `src/MxEngine.Worker`（ADR-0006）。
- **A-04**　`Server.ComfyCompat` 必须是**可以整个删除而不影响其他项目编译**的独立项目。
- **A-05**　架构测试放在 `tests/arch/`，检查项目引用图与禁止的命名空间引用。

### 5.2 目录结构

```
/
├─ AGENTS.md                      # 本文档
├─ global.json  Directory.Build.props  Directory.Packages.props  nuget.config
├─ docs/
│  ├─ adr/                        # 架构决策记录
│  ├─ model-spec/moss-image.md    # 已核实的模型事实（唯一真值，带来源）
│  ├─ toolchain.lock.md           # 钉死的版本
│  ├─ licenses/ledger.md          # 依赖与许可证登记
│  └─ questions/                  # agent 提交的 spec-gap 问题
├─ native/                        # L0
│  ├─ CMakeLists.txt  CMakePresets.json
│  ├─ include/{root}/             # 公开 C ABI 头文件（受保护）
│  ├─ src/core/  alloc/  plan/  platform/
│  ├─ src/kernels/{norm,act,rope,quant,attn,sampler,vae,...}/
│  ├─ src/blas/                   # cuBLASLt 封装
│  └─ tests/                      # 原生单元测试
├─ src/
│  ├─ {Root}.Interop/
│  ├─ {Root}.Platform/
│  ├─ {Root}.Runtime/             # Tensor、PlanBuilder、内存、WeightStore
│  ├─ {Root}.Formats/             # safetensors（GGUF 预留）
│  ├─ {Root}.Tokenizers/
│  ├─ {Root}.Models.Abstractions/
│  ├─ {Root}.Models.MossImage/
│  ├─ {Root}.Sampling/
│  ├─ {Root}.Nodes.Sdk/  {Root}.Nodes.Sdk.Generators/
│  ├─ {Root}.Nodes.Core/          # 内置通用节点
│  ├─ {Root}.Nodes.MossImage/
│  ├─ {Root}.Engine/              # 图执行器、缓存、调度
│  ├─ {Root}.Plugins/             # 加载器、清单
│  ├─ {Root}.Worker/              # GPU 工作进程 (exe)
│  ├─ {Root}.Server/              # 监督者 + API (exe)
│  └─ {Root}.Server.ComfyCompat/  # 可选
├─ tests/  unit/  arch/  golden/  e2e/
├─ bench/                         # 基准与基线（受保护）
└─ tools/  golden/ (Python, 仅开发期)  ci/
```

### 5.3 L0：C ABI 规则

- **A-06**　句柄使用不透明类型（`typedef struct mx_ctx_t* mx_ctx`），C# 侧一律用 `SafeHandle` 封装，**禁止依赖 finalizer 释放 GPU 资源作为正常路径**（只作兜底并记录警告）。
- **A-07**　函数统一返回 `mx_status`（int32 枚举）。详细错误信息通过线程局部的 `mx_last_error()` 取得。**禁止**用异常、`errno` 或返回 null 表示错误。
- **A-08**　**ABI 版本化**：库导出 `mx_abi_version()`；C# 侧启动时校验，不匹配立即拒绝加载（C-20）。ABI 在 v1 冻结点（§13）之后，只允许**追加**函数与追加结构体末尾字段，不得改签名。
- **A-09**　所有 enum（`mx_dtype`、`mx_op`、`mx_status`、`mx_layout`、`mx_quant_scheme`…）的数值**永不复用、永不重排**，只追加；预留 `*_COUNT` 之外的显式上限。
- **A-10**　函数指针表 / 句柄由 `mx_ctx` 持有；**多个 ctx 可以共存**（为将来多卡和测试隔离预留），禁止使用全局可变状态。
- **A-11**　每个 kernel 的 launch 包装函数必须登记元数据：支持的 dtype、对齐要求、shape 约束、是否确定性、所需 workspace 大小。这些元数据通过 `mx_query_*` 暴露，用于 Plan 编译期校验，而不是靠运行时崩溃。

### 5.4 Tensor / DType / Layout

- **A-12**　Tensor 描述符是**任意 rank**（上限由常量定义，≥ 8）、带 strides 的通用结构，**不得**写死 4D NCHW。原因：将来视频/3D latent 需要时间维度。
- **A-13**　`mx_dtype` 在 v1 就**包含**：`f32, f16, bf16, i8, u8, i32, i64, fp8_e4m3, fp8_e5m2, fp4_e2m1`，以及一个供"块缩放量化"使用的描述（见 A-18）。Phase 1 只**实现** `f32/f16/bf16/i8/u8/i32`，其他类型的 kernel 返回 `MX_ERR_UNSUPPORTED`，但枚举值与描述符已存在。
- **A-14**　`DeviceKind` 枚举（`Cuda` / 预留 `Cpu` / 预留其他）与 `IBackend` 接口在 L1 存在，Phase 1 只有 `CudaBackend`。**不得**为了"多后端"提前设计通用算子抽象（过度设计，见 §12.3）。
- **A-15**　布局约定：节点之间传递的 `IMAGE` 为 **NHWC、float（f32 或 f16，由类型元数据声明）、值域 [0,1]、sRGB**；模型内部布局由模型自己决定（如 conv 使用 channels-last），**不得**把内部布局泄露到节点端口。
- **A-16**　`LATENT` 端口类型必须携带 `LatentFormat` 元数据（通道数、空间下采样倍率、时间维是否存在、缩放/平移因子、所属模型族 id）。节点不得假设 latent 一定是 4D。
- **A-17**　所有张量都带 batch 维度，**支持 B>1 的 shape 推导**，即使 Phase 1 只用 B=1（CFG 的双分支合并 batch 即会用到 B=2）。

### 5.5 内存模型

- **A-18**　设备内存分三个池，**互不混用**：
  1. **Weight pool**：权重，加载时一次性分配，生命周期 = 模型句柄；
  2. **Activation arena**：由 Plan 编译期的**静态生命周期分析**决定偏移，一次性分配，Plan 执行期零分配；
  3. **Pinned staging**：用于 H2D/D2H 与权重上传。
- **A-19**　**不要对每个中间张量做 Dispose**。中间张量是 arena 内的视图，生命周期由 Plan 决定。只有跨 Plan 存活的张量（节点之间传递的结果）才是需要所有权管理的 `TensorRef`。
- **A-20**　`TensorRef`：引用计数，由执行器持有。节点只能**借用**输入、**返回**新的输出，**禁止**节点保存输入的引用到节点实例字段里（会破坏缓存与显存回收）。
- **A-21**　显存预算：执行任何 Plan 之前，规划器必须计算 `peak_bytes`，与当前剩余预算比较。**预算不足时走显式的降级策略（C-18），而不是 OOM 后捕获。**
- **A-22**　分配器必须可观测：暴露当前使用量、峰值、碎片率、各池明细，并可在测试里断言"热路径零分配"。
- **A-23**　**Windows WDDM** 会在显存超限时悄悄溢出到系统内存而不报错。分配器必须以**自己维护的预算**为准，不得依赖"分配成功"判断显存够用。

### 5.6 Plan 与执行

这是整个系统最关键、最难返工的部分。

- **A-24**　C# 侧**不得逐算子调用 native 执行模型**。模型的 forward 通过 `PlanBuilder` 描述为算子序列，编译为 Plan，之后每次评估只调用一次 `plan.Run(...)`。
- **A-25**　**Phase 1 允许 DiT 的 Plan 由人手工构建（固定的 kernel 序列 + 手工指定融合）**，不要求通用图优化器。但手工构建**必须经过同一套 `PlanBuilder` API 与 Plan IR**，以便将来换成自动融合 pass 时不改上层代码。
- **A-26**　**Plan IR** 是版本化的二进制/结构化格式，包含：张量表（dtype、rank、维度、布局、生命周期）、算子列表（op id、op 版本、属性、输入输出引用）、权重引用表、segment 划分。**IR 中的维度字段必须允许"符号维度"**（如 `H`、`W`、`seq_len`），Phase 1 的编译器可以只支持具体数值，但 IR 格式不得假设维度一定是常量。
- **A-27**　Plan **必须按 segment 划分**（如每个 transformer block 一个 segment），每个 segment 显式声明它依赖的权重集合。Phase 1 用不上，但这是将来实现 block swap / offload / 流水预取的**唯一不返工的方式**。
- **A-28**　Plan 实例以**缓存键**索引：`(plan 种类, 模型指纹, 形状桶, dtype 组合, 量化方案, LoRA 组合指纹, 目标架构)`。键的构造集中在一处（`PlanCacheKey`），**不得**在多处各自拼接。
- **A-29**　CUDA Graph 捕获由 L0 的 Plan 执行器负责，对上层透明。捕获失败必须回退到非 Graph 执行并按 C-18 记录。
- **A-30**　**kernel 注册表**：以 `(op, dtype 组合, arch, variant)` 为键选择实现。预留 autotune 结果缓存（落盘，带版本与设备指纹），Phase 1 可以只有"手工指定 variant"。
- **A-31**　每个 kernel 和每个 Plan segment 必须打 **NVTX range**，名称遵循 `{module}.{op}[.{variant}]`。没有 NVTX 的算子不得合入（否则 nsys 无法分析）。

### 5.7 权重与量化

- **A-32**　权重通过 `IWeightProvider` 访问，Plan 执行器**只**通过它获取权重设备指针。Phase 1 的实现是 `ResidentWeightProvider`（全部常驻，Acquire/Release 为空操作）。**禁止**在 kernel 或模型代码里直接持有权重原始指针绕过 provider。
- **A-33**　`WeightStore` 里的权重是**不可变**的。LoRA / 其他补丁表达为 `WeightPatch` 叠加层，在 Plan 编译期决定"合并进权重"还是"旁路低秩分支"。**禁止原地修改基础权重。**
- **A-34**　量化方案用 `QuantScheme` 描述符表示（方案 id + 参数结构 + 每层元数据解析器），Phase 1 实现 `Int8ConvRot`。线性层在 Plan 里是 `Linear` 算子 + `QuantScheme` 属性，**不要**为每种量化各造一个算子名。
- **A-35**　权重加载流程：safetensors **mmap → pinned staging → H2D**，不得先完整读入托管内存。加载器必须校验 header、dtype、shape、总大小，并计算（或校验）指纹。
- **A-36**　权重文件元数据（如 `.comfy_quant` 一类逐层信息）由对应的 `QuantMetadataParser` 解析，**解析失败必须抛错**，禁止"按默认值继续"。
- **A-37**　Phase 1 同时支持 bf16 与 int8 ConvRot 两条路径，且二者**共享同一个模型定义代码**，只在 `Linear` 算子的实现选择上不同。

### 5.8 模型层

- **A-38**　模型通过 `IModelFamily` 注册（architecture id → 加载器、Plan 构建器、条件构造、默认采样参数）。architecture id 从权重文件元数据或配置推断，**推断失败即报错**。
- **A-39**　模型代码**不得**包含 `if (模型名 == ...)` 式分支；差异通过 `IModelFamily` 的实现表达。
- **A-40**　文本编码器、DiT、VAE 是**三个独立的可加载单元**，各自有独立的权重句柄、独立的 Plan 与生命周期，由节点层组合。这与节点图的粒度一致，也是将来按需卸载的前提。
- **A-41**　`Tokenizer` 必须是纯托管实现、无外部依赖（或依赖经批准），并有**与 Python 参考的逐 token 对拍测试**（含中日韩文本、emoji、特殊 token、超长截断）。
- **A-42**　`INoiseSource` 抽象噪声来源。Phase 1 提供：(a) `FixtureNoise`（读 golden 里的噪声，用于对齐测试）；(b) 自研的 GPU Philox 实现（产品默认）。**预留**一个"与 PyTorch 参考实现逐位一致的 CPU noise"实现位（V-15），用于将来需要复现 ComfyUI 种子结果时，Phase 1 不实现。

### 5.9 采样器

- **A-43**　采样循环在 C# 侧，但**每次模型评估只调用一次 `plan.Run`**，逐元素的采样器更新（含 CFG 合成）实现为 L0 的融合 kernel。
- **A-44**　采样器与模型之间通过 `IModelEvaluator` 接口交互（输入：x、sigma/t、条件；输出：预测）。CFG、负分支跳过、特征缓存（Spectrum 一类的加速）、将来的 ControlNet / 参考图注入，都实现为 **装饰器**包裹 `IModelEvaluator`。**禁止**把这些逻辑写进采样器本体或模型本体。
- **A-45**　`ISampler` 与 `ISigmaSchedule` 分离；采样器无状态（状态放在 `SamplerState` 里，便于缓存与重入）。
- **A-46**　所有采样器必须有"固定噪声 + 固定条件 → 每一步的 latent"的 golden 测试，对齐参考实现。

### 5.10 节点层与执行器

- **A-47**　节点接口是**强类型**的：输入输出端口由 C# 特性声明，**Source Generator** 生成 schema（名称、类型、默认值、范围、可选性）与调用桩。**运行期禁止反射扫描**作为 schema 来源。
- **A-48**　端口类型注册表可扩展（插件可以注册新类型），内置类型包括：`IMAGE`、`LATENT`、`MASK`、`CONDITIONING`、`MODEL`、`TEXT_ENCODER`、`VAE`、`STRING`、`INT`、`FLOAT`、`BOOL`、`BBOXES`。类型兼容性规则集中在注册表，不得散落在节点里。
- **A-49**　执行器职责：拓扑排序、按**输入签名**缓存结果、增量重执行、取消、进度、预算管理。节点只做计算。
- **A-50**　缓存淘汰策略按**字节**（分设备/主机）LRU，受显存预算约束（A-21）。禁止基于条目数淘汰。
- **A-51**　节点输入签名由「节点类型 + 节点版本 + 上游输出指纹 + 参数值」构成。**节点必须声明 `Version`**，行为变化时递增，以免旧缓存污染。
- **A-52**　节点必须声明**确定性**（相同输入是否保证相同输出）与**是否有副作用**，执行器据此决定能否缓存。
- **A-53**　节点图（workflow）格式：自有的、**版本化**的 JSON；`Server.ComfyCompat` 负责与 ComfyUI workflow / API JSON 的**双向转换**。核心引擎**不得**直接依赖 ComfyUI 的格式。
- **A-54**　Workflow 的子图（subgraph）在**加载阶段展开**为扁平图，执行器不感知子图。
- **A-55**　`Server` 对外提供的原生 API 必须有版本前缀（`/v1/...`）；ComfyUI 兼容端点位于独立前缀。

### 5.11 插件系统

Phase 1a 只实现**最小可用**，但接口与清单格式**必须在 M4 冻结**。

- **A-56**　插件清单 `plugin.json` 字段（v1）：`id`、`version`、`sdkVersionRange`、`hostVersionRange`、`nodes[]`、`entryAssembly`、`requiredCapabilities[]`（如 "cuda.sm_89"、"quant.int8"）、`ptxModules[]`（可选）、`license`。
- **A-57**　插件加载使用 **collectible `AssemblyLoadContext`**，每个插件一个上下文。**Host 共享程序集清单**（SDK、Abstractions、System.*）固定，插件不得自带这些程序集的另一个版本。
- **A-58**　**插件不得自带 native 库**。需要自定义 kernel 的插件，提交 PTX / cubin，由 Host 通过 Driver API 加载并做沙箱校验（架构匹配、资源上限）。
- **A-59**　NuGet 包在**安装阶段**解析并落盘到本地插件目录，带 lock 文件与内容哈希；运行期**不 restore**（C-06）。Phase 1 可只支持"从本地目录加载"，安装流程后做，但目录布局与 lock 格式现在就定。

### 5.12 进程模型与 IPC

- **A-60**　**Server（监督者）**：HTTP/WebSocket API、任务队列（持久化）、Worker 生命周期管理、结果存储。**不加载 CUDA，不加载模型。**
- **A-61**　**Worker**：加载 L0，执行图。一个 Worker 绑定一块 GPU（`--device N` 参数，Phase 1 固定为 0 但参数存在）。
- **A-62**　IPC：控制消息用带版本的 Protobuf（经批准，D-04），大块数据（图像、latent）走共享内存 / 内存映射文件，只传句柄与元数据。
- **A-63**　Worker 退出码约定：`0` 正常；`70` CUDA sticky / 不可恢复错误（Server 必须重启 Worker 并重新排队任务）；`71` 自检失败；`72` 显存预检失败；`73` 协议版本不匹配；其他为未知崩溃。
- **A-64**　Server 必须能在 Worker 崩溃后**恢复队列并重试**（有次数上限，超限将任务标记失败并附诊断包）。
- **A-65**　诊断包：失败任务自动保存 workflow、输入哈希、日志、Worker stderr、自检报告、`nvidia-smi` 快照，便于复现。

### 5.13 持久化格式与版本

所有下列格式**必须带 `format_version`**，读取时校验，不兼容必须明确报错并给出迁移提示：

- workflow JSON、插件清单与 lock 文件、Plan IR、Plan 缓存、autotune 缓存、IPC 协议、任务队列存储、权重指纹缓存、golden fixture manifest。

---

## 6. 数值精度与确定性

- **N-01**　累加一律使用 **fp32**（GEMM accumulate、softmax、归一化统计量、reduction）。**禁止**在 bf16/fp16 里做长 reduction。
- **N-02**　每个算子的 dtype 策略写在其 kernel 文档注释里（输入、累加、输出、中间量），并与参考实现对照。**参考实现在某处用了 fp32 的地方，我们也用 fp32**，除非有对齐测试证明偏离可接受并经人类批准。
- **N-03**　默认 kernel 必须是**确定性**的（同硬件、同驱动、同构建、同输入 → 逐位相同）。**禁止**在前向路径使用浮点 `atomicAdd` 做归约，除非该 kernel 被标记 `nondeterministic` 且有对应的确定性实现可切换。
- **N-04**　int8 ConvRot 的验收对象是**同一份 int8 权重在参考实现中的输出**，不是 bf16 输出。int8 相对 bf16 的画质差异另行评估（§7.3），且只作为信息，不作为阻断条件。
- **N-05**　**容差表是受保护文件**（`tests/tolerances.toml`），agent 不得修改。下表是**暂定默认值（provisional）**，M0 用真实数据校准后由人类批准；校准前不得因某个测试过不了就放宽。

| 层级 | 指标 | 暂定阈值 |
|---|---|---|
| 单算子（fp32 路径） | max rel err | ≤ 1e-5 |
| 单算子（bf16 / fp16 路径） | cosine / max abs err | cos ≥ 0.9999 |
| 单个 Block | cosine | ≥ 0.999 |
| 整个 DiT 单步（bf16，对参考 bf16） | cosine | ≥ 0.998 |
| 整个 DiT 单步（int8，对参考 int8） | cosine | ≥ 0.998 |
| 完整采样后的 latent | cosine | 待 M2 校准 |
| 最终图像 | PSNR / LPIPS | 待 M2 校准 |

---

## 7. 验证体系与完成定义

### 7.1 Golden fixture

- **T-01**　由 `tools/golden/`（Python + 参考实现，**仅开发期**）生成。内容：固定种子、固定提示词下的：token ids、文本编码器各层输出（至少关键层）、条件张量、DiT 每个 block 的输入输出、timestep embedding、RoPE 表、VAE 解码输出、采样每一步的 latent、最终图像。
- **T-02**　**文本条件张量必须单独导出**，使 DiT 的测试不需要加载文本编码器（解决 24 GB 放不下两个 bf16 模型的问题，§3.3）。
- **T-03**　fixture 带 manifest：生成脚本 commit、参考实现 commit、权重文件 sha256、PyTorch 与驱动版本、种子、形状。fixture 大文件存放在外部制品库或 Git LFS，仓库内只存 manifest 与哈希。
- **T-04**　**fixture 与 manifest 是受保护文件**。agent **禁止**修改、重新生成、删除；需要新增 fixture 时，提交生成脚本的 PR，由人类运行并上传。

### 7.2 测试分级

| 级别 | 内容 | 运行时机 |
|---|---|---|
| **L-op** | 单个 kernel / 算子，覆盖各 dtype、边界形状（含非 2 的幂、最小/最大序列、非对齐） | 每个 PR（GPU runner） |
| **L-block** | 单个 transformer block、文本编码器 layer、VAE 子模块 | 每个 PR |
| **L-model** | 整个 DiT 单步、整个文本编码器、整个 VAE 解码 | 每个 PR（可分片） |
| **L-e2e** | 完整 t2i：固定种子，从提示词到图像，与参考对比 | 每日 + 里程碑门禁 |
| **L-perf** | 基准套件，与基线比较 | 每日 + 优化类 PR |
| **L-san** | `compute-sanitizer` memcheck / racecheck / initcheck / synccheck | 触及 kernel 的 PR（仅该 kernel 的测试）+ 每周全量 |
| **L-arch** | 架构测试（引用图、禁用命名空间、公开 API 快照） | 每个 PR |
| **L-soak** | 长时间循环（≥ 数百次生成）检查显存泄漏、碎片、句柄泄漏 | 每周 |
| **L-fault** | 故障注入：Worker 被 kill、模拟 OOM、损坏的权重文件、协议版本不匹配 | 每日 |

### 7.3 画质评估（信息性）

- 固定一组提示词（含中文、英文、长提示、含文字渲染、布局引导），生成 bf16 参考与我们的 int8 输出，记录 PSNR / LPIPS / 人工评审结论，存入 `bench/quality/`。**不作为 CI 阻断条件，但回退必须在 PR 里解释。**

### 7.4 Definition of Done（每个 PR 必须全部满足）

- [ ] 引用了任务对应的规则编号，PR 范围单一
- [ ] 本地与 CI 在 **Linux 和 Windows** 均通过构建与相应级别的测试（C-22）
- [ ] 新增或修改的 kernel：有 L-op 测试、有 NVTX range、有元数据登记（A-11、A-31）、已通过 L-san
- [ ] 新增公共 API / ABI：有文档注释与版本说明；ABI 变更附 ADR
- [ ] 没有修改受保护文件（§15.2），或已获批准
- [ ] 没有新增依赖，或已登记 ledger 并获批准
- [ ] 热路径零分配的断言测试通过（若触及热路径）
- [ ] 性能相关改动附带实测数据（§8.3）
- [ ] 没有 `TODO` 不带 issue 编号；没有被注释掉或 `Skip` 的测试
- [ ] 日志无 `Warning` 级别以上的新增噪声

---

## 8. 性能规范

### 8.1 基准场景（`bench/`）

| ID | 场景 | 指标 |
|---|---|---|
| S1 | t2i 1024²，50 步，CFG 3，int8，DiT 全驻留 | 去噪总时间、单步时间、峰值显存 |
| S2 | 同 S1，bf16 DiT | 同上 |
| S3 | 文本编码：512 token 提示词 | 延迟 |
| S4 | VAE 解码 1024²（含 tiling 与非 tiling 对比） | 延迟、峰值显存 |
| S5 | 冷启动：进程启动 → 模型就绪 | 总时间与各阶段拆分 |
| S6 | 热启动：第二次生成相同形状 | 端到端时间（验证 Plan 与 Graph 缓存命中） |
| S7 | 不同分辨率（512²、768²、1024²、1536²） | 缩放曲线 |

### 8.2 基线与回归

- **P-01**　M0 必须在同一台 4090、同一驱动下，用黑盒运行 ComfyUI 得到 **ComfyUI 基线**（开/不开 compile 各一份，记录其版本与配置），存入 `bench/baselines/comfyui.json`。
- **P-02**　我们自己的基线存 `bench/baselines/self.json`。**基线文件是受保护文件**，只有人类能更新。
- **P-03**　度量规则：预热 ≥ 3 次，取 ≥ 10 次的中位数与 P95；记录 GPU 时钟、温度、功耗、驱动版本，用于判断噪声。
- **P-04**　回归阈值：**暂定**任一核心指标恶化超过 3% 即 CI 失败（provisional，M1 后依据实际噪声由人类确认）。

### 8.3 优化类 PR 的证据要求

- **P-05**　必须附：优化前后的基准数字、`nsys` 时间线截图或摘要、涉及 kernel 的 `ncu` 关键指标（占用率、显存带宽利用率、tensor core 利用率）。**"理论上更快"不被接受。**
- **P-06**　融合类优化必须同时附"融合前后数值对齐"的测试结果。
- **P-07**　**先 profile，再优化**。任何优化 PR 的描述必须指出它针对的是 profile 中占比多少的热点。
- **P-08**　预期收益来源，按优先级：(1) int8 W8A8 融合路径（旋转+量化融合、epilogue 融合）；(2) attention 实现与特化；(3) norm / modulate / 残差 / 激活融合；(4) VAE 解码（channels-last、tiling 与融合）；(5) CUDA Graph；(6) 采样器与 CFG 融合；(7) 文本编码器 prefill 与条件缓存。

---

## 9. 编码规范

### 9.1 C#

- **K-01**　`<Nullable>enable</Nullable>`、`<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`，启用官方分析器与项目自定义分析器。
- **K-02**　热路径禁止：LINQ、装箱、闭包分配、`string` 拼接、`async` 状态机（用于长循环）、反射。
- **K-03**　所有拥有 native 资源的类型实现 `IDisposable` + `SafeHandle`。**Dispose 必须幂等**且线程安全。
- **K-04**　不得使用 `static` 可变状态（日志与配置除外）。依赖通过构造函数注入，便于测试。
- **K-05**　公共 API 必须有 XML 文档注释；`Nodes.Sdk`、`Models.Abstractions` 的公共表面用 API 快照测试锁定。
- **K-06**　异常只用于**异常情况**；可预期失败（显存预算不足、不支持的 dtype）返回 `Result` 或抛出带类型的 `EngineException`（含错误分类码，见 §10.1）。
- **K-07**　取消必须贯穿：长耗时调用接受 `CancellationToken`，并在采样步之间检查。
- **K-08**　日志使用 `ILogger` 结构化日志（事件 id、字段名固定），禁止 `Console.WriteLine`。

### 9.2 C++ / CUDA

- **K-09**　每个 kernel 文件头部写明：数学定义、shape 约束、dtype 策略、对齐要求、是否确定性、参考实现中对应的位置。**这是审阅与 agent 自查的依据。**
- **K-10**　kernel 以 **模板参数** 表达 dtype、tile 大小等编译期变量；运行时选择通过注册表（A-30）。
- **K-11**　所有 launch 都显式传 stream，禁止隐式默认流。使用 `__launch_bounds__`；共享内存用量在编译期可见。
- **K-12**　**禁止未定义行为**：越界、未初始化读取、竞态、不同步的 warp 通信。使用 `__syncwarp` / 掩码版本的 shuffle 与 vote 指令。
- **K-13**　RAII 管理所有 native 资源（device buffer、stream、event、cuBLASLt 句柄与描述符）。
- **K-14**　内存对齐要求必须在 ABI 文档与 kernel 元数据里声明；调用方在 Plan 编译期校验，kernel 内部可用 `assert`（Debug）但**不得依赖 assert 保证发布版安全**。
- **K-15**　新 kernel 的合入路径：(1) 先写朴素正确的参考版本与 L-op 测试；(2) 再写优化版并在同一测试里与朴素版对拍；(3) 通过 L-san；(4) 附性能数据。**禁止直接提交只有优化版的 kernel。**
- **K-16**　cuBLASLt 的 algo / heuristic 选择结果必须可缓存且可通过日志查看（便于复现性能问题）。
- **K-17**　编译选项（`-lineinfo` 在 Release 中保留，以便 ncu 关联源码）；`-use_fast_math` **禁止**全局开启，只能在单个 kernel 上局部使用并有对齐测试保证。

---

## 10. 稳定性与错误处理

### 10.1 错误分类

| 类别 | 例子 | 处理 |
|---|---|---|
| `InvalidArgument` | 形状不匹配、非法参数 | 返回给调用方，不影响进程 |
| `Unsupported` | dtype / 架构 / 形状不支持 | 返回，可由降级策略处理（C-18） |
| `ResourceExhausted` | 预检显存不足 | 走降级策略，或明确失败；**不得**等真正 OOM |
| `DataCorrupt` | 权重文件校验失败 | 失败并报告文件与哈希 |
| `CudaRecoverable` | 部分可恢复的运行时错误 | 释放 Plan 资源并重试一次 |
| `CudaSticky` | 非法访问、Xid、ECC 等 | Worker 以退出码 70 退出 |
| `InternalBug` | 断言失败、不变量被破坏 | 保存诊断包，Worker 退出 |

### 10.2 显存管理

- **S-01**　任何 Plan 执行前做预检（A-21）。预检依据：Plan 的 `peak_bytes` + 当前各池占用 + 安全余量（可配置，默认值 M1 后确定）。
- **S-02**　降级策略（显式、有序、可配置）：VAE tiling → 降低并发 → 释放可重建缓存 → 失败并报告。每一步按 C-18 记录。
- **S-03**　**Windows TDR**：单次提交的 GPU 工作量必须远低于系统 TDR 超时（默认值需实测确认）。大 VAE 解码必须分块，每块之间有提交边界。

### 10.3 启动自检（必须全部通过，C-20）

1. 驱动版本 ≥ 钉死的最低版本
2. 设备 compute capability 受支持（Phase 1：8.9）
3. 可用显存 ≥ 最低要求
4. L0 的 ABI 版本、cuBLASLt/cuDNN 的运行时版本与 `toolchain.lock.md` 一致
5. 关键 kernel 自测（小规模 GEMM、int8 GEMM、attention、norm，对拍 CPU 参考）
6. 所需 PTX / fatbin 能被正确加载
7. 输出机器可读的 JSON 报告（通过/失败、各项数值）

### 10.4 其他

- **S-04**　所有资源在任务结束后必须归还；L-soak 测试用来保证长期运行无泄漏。
- **S-05**　Worker 内部维护**健康状态**，Server 通过心跳检测；心跳超时视为 Worker 挂起并强制重启。
- **S-06**　权重文件、插件、fixture 均做哈希校验。校验失败不得继续使用。

---

## 11. 平台规范（Linux / Windows）

| 主题 | Linux | Windows | 规则 |
|---|---|---|---|
| 显存超限 | 通常直接报错 | **WDDM 悄悄溢出到系统内存，性能暴跌** | 以自管预算为准（A-23）；基准测试中检测并告警 |
| 长 kernel | 无 TDR | **TDR 会重置驱动** | 分块提交（S-03） |
| 内存映射 / pinned | `mmap` + `cudaHostRegister` | `CreateFileMapping` + 对应行为 | 统一封装在 `Platform`，两平台**分别**测试加载吞吐与 pinned 上限 |
| native 库构建 | 在**较旧发行版**的容器里构建，保证 glibc 兼容 | MSVC 版本钉死 | 构建工具链记录在 `toolchain.lock.md` |
| 路径与大小写 | 区分大小写 | 不区分 | 内部一律用相对 + 规范化路径，测试覆盖大小写冲突 |
| 动态库搜索 | `RPATH` / `LD_LIBRARY_PATH` | DLL 搜索顺序 | 使用显式路径加载，不依赖系统搜索路径 |
| 信号 / 退出 | `SIGTERM` | 控制台事件 | 统一抽象为"优雅退出请求" |

- **PL-01**　两个平台各一台**自托管 GPU runner**；CI 每次提交都在两台上跑 L-op、L-block、L-model。

---

## 12. 预留扩展点（防止返工）

### 12.1 现在**必须做到**（接口/字段/格式存在，行为可以是 Phase 1 的最简实现）

| 预留项 | 现在要做什么 | 将来受益 |
|---|---|---|
| 任意 rank 张量与完整 dtype 枚举（A-12、A-13） | 描述符与枚举齐全 | 视频、fp8、nvfp4 |
| Plan IR 的符号维度（A-26） | 格式支持 | 动态分辨率、变长序列 |
| Plan 的 segment 与权重依赖声明（A-27） | 编译器产出 | offload / block swap |
| `IWeightProvider`（A-32） | 接口 + 常驻实现 | 分层卸载、预取 |
| `WeightPatch` 叠加（A-33） | 接口 | LoRA、其他适配器 |
| `QuantScheme` 描述符（A-34） | 接口 + int8 实现 | fp8、nvfp4、GGUF |
| `IModelFamily` 注册（A-38） | 接口 + MOSS 实现 | 新模型 |
| `IModelEvaluator` 装饰器链（A-44） | 接口 + CFG 装饰器 | ControlNet、缓存加速、IP-Adapter 类 |
| `INoiseSource`（A-42） | 接口 + 两种实现 | 复现 PyTorch 种子 |
| `LatentFormat`（A-16） | 元数据类型 | 视频、新 VAE |
| kernel 注册表按 `(op, dtype, arch, variant)`（A-30） | 注册表 | 新架构（sm_90/100/120）、autotune |
| 构建系统架构列表可配置（C-03 相关） | CMake 变量 | 新 GPU |
| 多 `mx_ctx` 共存、`--device N`（A-10、A-61） | 参数与结构 | 多卡 |
| Worker/Server 进程分离与 IPC（A-60~62） | 完整实现 | 远程 Worker、集群 |
| 持久化格式版本号（C-21） | 全部带字段 | 平滑升级 |
| 插件清单与 host 版本范围（A-56） | 格式冻结 | 插件生态 |
| 内置节点只用公开 SDK（A-03） | 架构测试 | 第三方等同能力 |
| `ComfyCompat` 独立项目（A-04） | 项目边界 | 可选择性发布或删除 |
| NVTX 与结构化日志（A-31、K-08） | 全覆盖 | 性能与故障分析 |
| 诊断包（A-65） | 实现 | 远程排错 |

### 12.2 现在**禁止做**（会造成返工或浪费）

- **X-01**　不要实现通用自动图融合器。先手工 Plan，等第二个模型进来、有两个以上样本再抽象。
- **X-02**　不要实现 offload / block swap。只要保证 A-27 与 A-32。
- **X-03**　不要为 AMD / Intel / Apple 设计"跨后端算子抽象层"。只保留 `IBackend` 的空壳（A-14）。
- **X-04**　不要实现 fp8 / nvfp4 / GGUF kernel。只保证类型与描述符存在。
- **X-05**　不要实现 Python 桥接节点。
- **X-06**　不要实现在线插件市场或自动更新。
- **X-07**　不要实现多用户、权限、计费。
- **X-08**　不要为"可能的"需求增加配置项。每个配置项必须对应一个当前的用例。

### 12.3 判断"是否过度设计"的规则

- 如果一个抽象在 Phase 1 内**只有一个实现且没有第二个调用方**，则它必须满足：(a) 出现在 §12.1 的表中，或 (b) 有 ADR 说明理由。否则删除它。

### 12.4 预设的将来方向（供设计时参考，**不要**现在实现）

1. 第二个模型家族（DiT 类，如 Flux 风格）→ 验证 `IModelFamily` 与 `IModelEvaluator` 的抽象是否足够，并在此时才抽取通用融合 pass。
2. fp8（Ada 支持）与 nvfp4（Blackwell）量化路径。
3. block swap / offload 与流水预取（基于 segment 与 `IWeightProvider`）。
4. 其他 GPU 架构：sm_90 / sm_100 / sm_120（通过构建参数与 kernel 注册表）。
5. 视频类 latent（时间维度）。
6. 动态分辨率的 Plan 复用（符号维度编译）。
7. 与 ComfyUI 工作流生态的更完整兼容，及可选的 Python 桥接节点。

---

## 13. 返工风险清单与冻结点

### 13.1 高返工成本决策（已在本文档中固定，修改须 ADR + 全员评审）

| # | 决策 | 条款 |
|---|---|---|
| 1 | C ABI 版本化与追加式演进 | A-07~A-12 |
| 2 | 任意 rank 张量与完整 dtype 枚举 | A-12、A-13 |
| 3 | Plan IR 格式、符号维度、segment | A-24~A-28 |
| 4 | 内存三池与静态生命周期规划 | A-18~A-22 |
| 5 | 权重访问只经 `IWeightProvider`，权重不可变 | A-32、A-33 |
| 6 | 量化方案描述符 | A-34 |
| 7 | 模型三单元拆分（文本编码器 / DiT / VAE） | A-40 |
| 8 | 采样器 + `IModelEvaluator` 装饰器 | A-43~A-45 |
| 9 | 节点 SDK：强类型、Source Generator、内置节点只用公开 API | A-03、A-47 |
| 10 | 执行器缓存签名与节点版本 | A-49~A-52 |
| 11 | 自有 workflow 格式，与 ComfyUI 格式解耦 | A-53 |
| 12 | Worker / Server 分进程与 IPC | A-60~A-65 |
| 13 | 插件清单与加载隔离 | A-56~A-59 |
| 14 | 所有持久化格式带版本 | C-21 |
| 15 | 噪声来源抽象 | A-42 |

### 13.2 冻结点

| 冻结点 | 时机 | 冻结内容 | 之后的变更规则 |
|---|---|---|---|
| **F-ABI-1** | M1 结束 | L0 C ABI v1（含 Tensor 描述符、Plan 接口、错误码） | 仅追加；破坏性变更需 ABI v2 + 迁移 |
| **F-IR-1** | M2 结束 | Plan IR v1 | 仅追加字段；旧 IR 必须仍可加载 |
| **F-SDK-1** | M4 结束 | Nodes.Sdk 公共 API、插件清单 v1、端口类型注册规则 | 语义化版本；破坏性变更须主版本 |
| **F-WF-1** | M4 结束 | 自有 workflow JSON v1 | 提供迁移器 |
| **F-IPC-1** | M4 结束 | IPC 协议 v1 | 版本协商 |

冻结之前允许破坏性修改，但必须在 PR 中说明影响面并同步更新所有调用方；冻结之后**禁止**无 ADR 的破坏性修改。

---

## 14. 里程碑与门禁

> 时间为粗估（1~2 名开发者 + agent），仅用于排期，不是约束。**门禁条件是约束。**

### M0　地基与摸底（约 3~4 周）

**产出**
- 仓库骨架、`global.json`、CMake 预设、CI（Linux + Windows GPU runner）、架构测试框架
- `docs/toolchain.lock.md`、`docs/licenses/ledger.md`
- `docs/model-spec/moss-image.md`：§3.2 的 V-01 ~ V-15 全部有答案并附来源（V-12~V-14 可延后到 M5 前）
- golden fixture 生成器与首批 fixture（含文本条件张量）
- **ComfyUI 基线**（P-01）与基准套件骨架
- 三个 spike（各约 1 周）：
  1. **互操作与 Plan**：C# → C ABI → 若干 GEMM + 融合逐元素 kernel，验证 CUDA Graph 捕获/重放，度量托管侧每次调用开销
  2. **精度回路**：用自写算子拼出 DiT 的一个 block，对 fixture 比对，验证 harness 反馈回路可用
  3. **加载与显存**：safetensors mmap → pinned → H2D 的吞吐、两平台差异、分配器碎片
- 人类决策项 D-01 ~ D-09（见 §14.1）

**门禁**：V-01 ~ V-11、V-15 已核实；三个 spike 的结论写入 ADR；基线数据入库；两平台 CI 全绿。

### M1　bf16 DiT 对齐

**产出**：bf16 DiT 全部算子（GEMM、attention、norm、RoPE、modulation、激活）、`Linear` 算子的 bf16 实现、Tensor/内存/Plan 基础设施。
**门禁**：每个 block 与整模型单步通过 §6 容差；热路径零分配；L-san 通过；冻结 F-ABI-1。

### M2　端到端 bf16 文生图

**产出**：Qwen3.5 prefill、Tokenizer、VAE 解码、采样器（Euler/flow-matching，其余按 V-09）、CFG、固定种子的 t2i 流程（Worker 内部可直接驱动，节点层可以还不存在）。
**门禁**：固定种子下每步 latent 对齐；最终图像在 M2 校准的 PSNR/LPIPS 内；冻结 F-IR-1。

### M3　int8 ConvRot 与性能

**产出**：int8 ConvRot 权重加载、旋转+量化融合 kernel、int8 GEMM + dequant epilogue、融合 pass（手工）、CUDA Graph、采样器/CFG 融合。
**门禁**：对齐 int8 参考（§6）；S1 性能**不低于 ComfyUI 基线**；目标是显著领先，具体目标值在 M3 开始前由人类依据 spike 数据设定；峰值显存不高于基线。

### M4　节点系统与 Phase 1a 发布

**产出**：节点 SDK + Source Generator、执行器与缓存、内置节点（加载器、文本编码、空 latent、采样、VAE 解码、保存图像、布局提示等）、自有 workflow 格式、Server + Worker + IPC、最小插件加载、可选 ComfyCompat（子图展开、API JSON 转换）、启动自检、诊断包。
**门禁**：官方 t2i 与布局引导模板（经转换）端到端跑通并与参考对齐；L-soak、L-fault 通过；两平台安装与运行文档齐备；冻结 F-SDK-1、F-WF-1、F-IPC-1。

### M5　Phase 1b（编辑、深度、LoRA、增强器）

**产出**：LoRA（`WeightPatch`）、VAE 编码器、编辑流程、深度估计与控制、提示词增强器（KV cache、解码 kernel、采样器）。
**门禁**：全部官方模板跑通；增强器输出与参考在固定种子/温度 0 时一致。

### 14.1 人类决策项（M0 内必须关闭）

| ID | 决策 | 备选 / 说明 |
|---|---|---|
| D-01 | attention 实现路径 | cuDNN SDPA / CUTLASS FMHA / 自研；以 spike 实测为准 |
| D-02 | int8 GEMM 路径 | cuBLASLt / CUTLASS；检查布局与对齐限制 |
| D-03 | Tokenizer 实现来源 | 自写 / 经批准的开源库 |
| D-04 | IPC 与序列化方案 | 倾向 Protobuf + 共享内存 |
| D-05 | 图像编解码库 | 需核实许可证（候选需逐个检查） |
| D-06 | .NET 与 CUDA Toolkit 版本、最低驱动、编译器 | 钉入 `toolchain.lock.md`；确认新工具链对 sm_89 的支持 |
| D-07 | 项目名与根命名空间 `{Root}` | 避免使用 "Comfy" 作为前缀 |
| D-08 | 本项目自身的许可证 | |
| D-09 | 是否捆绑 ComfyUI 前端 | 涉及 GPL，需明确决策（C-15） |

---

## 15. Agent 工作协议

### 15.1 任务执行流程

1. 阅读任务、本文档相关章节、`docs/model-spec/moss-image.md`。
2. **先写测试 / 验证脚本**，再写实现（K-15）。
3. 遇到规格缺口，按 §15.4 处理，不得猜测。
4. 小步提交；每个 PR 只做一件事，建议 diff ≤ 600 行（生成代码与 fixture manifest 除外）。
5. 自检 §7.4 的 DoD，PR 描述中**逐项勾选并附证据**（测试输出、sanitizer 输出、性能数据）。
6. 不确定的地方在 PR 描述的"风险与未验证项"中**如实列出**。

### 15.2 受保护文件（agent 禁止修改，需人类批准）

- `AGENTS.md`（本文档）
- `tests/tolerances.toml`、`tests/golden/**` 的 manifest 与数据
- `bench/baselines/**`
- `native/include/**`（公开 ABI 头文件，修改须附 ADR）
- `docs/toolchain.lock.md`、`docs/licenses/ledger.md`
- `Directory.Packages.props`、`nuget.config`、lock 文件（新增依赖须批准，C-04）
- CI 配置与 runner 配置
- `docs/model-spec/moss-image.md` 中**已标记为"人工确认"**的条目

### 15.3 禁止行为

- **G-01**　禁止通过**放宽阈值、跳过测试、`[Skip]`、注释断言、吞异常、缩小测试形状**来使测试通过。
- **G-02**　禁止为了"通过"而在业务代码里写针对测试的特例。
- **G-03**　禁止凭记忆填写模型常量、张量名、形状、超参（§0.4）。
- **G-04**　禁止复制 ComfyUI 源码或翻译其实现（C-14）。
- **G-05**　禁止引入未批准的依赖（C-04）。
- **G-06**　禁止"顺手重构"与任务无关的代码；发现问题另开 issue。
- **G-07**　禁止提交未经过两平台验证的代码（C-22）。
- **G-08**　禁止在 PR 中声称"性能提升"而无实测数据（P-05）。
- **G-09**　禁止留下无 issue 编号的 `TODO` / `HACK` / `FIXME`；格式必须是 `TODO(#123): ...`。
- **G-10**　禁止伪造或编造测试结果、基准数据、来源引用。**无法运行的验证必须明说"未运行"及原因。**

### 15.4 规格缺口处理（spec-gap）

遇到以下任一情况，**停止该部分工作**，创建 `docs/questions/Q-<序号>-<简述>.md`，并在 PR / 任务里说明阻塞点：

- 参考实现与本文档不一致，或本文档某条在实践中不可行
- §3.2 中的核实问题无法从参考实现或权重得出答案
- 需要修改 ABI、Plan IR、受保护文件、容差、基线
- 需要新增依赖
- 许可证归属不清
- 需要在"正确性"与"性能"之间做取舍而本文档没有规定
- 测试失败且无法确定是实现错误还是 fixture / 参考问题

问题文件模板见 §16.3。

### 15.5 提交信息格式

```
<type>(<scope>): <summary>

Refs: <规则编号，如 A-24, K-15>
Evidence: <测试/基准/sanitizer 的链接或摘要>
```

`type` ∈ `feat | fix | perf | test | docs | build | refactor | chore`；`scope` ∈ 项目或模块名（如 `native/kernels/norm`、`Models.MossImage`）。

---

## 16. 附录

### 16.1 PR 描述模板

```markdown
## 目的
<一句话，对应的任务/里程碑>

## 相关规则
<规则编号>

## 变更概述
<做了什么，没做什么>

## DoD 自检（§7.4）
- [ ] ...（逐项勾选并附证据）

## 验证证据
- 测试：<命令与结果>
- sanitizer：<命令与结果>
- 性能：<基准前后数字、nsys/ncu 摘要>
- 平台：Linux ✔ / Windows ✔

## 风险与未验证项
<如实列出>
```

### 16.2 ADR 模板（`docs/adr/NNNN-title.md`）

```markdown
# ADR-NNNN: <标题>
- 状态：提议 / 已接受 / 已废弃 / 被 ADR-xxxx 取代
- 日期：
- 决策者：

## 背景
## 选项
## 决策
## 后果（含对 §12、§13 的影响）
## 验证方式
```

### 16.3 问题文件模板（`docs/questions/Q-NNN-title.md`）

```markdown
# Q-NNN: <标题>
- 提出者：<agent / 人>
- 阻塞的任务 / PR：
- 相关规则：

## 现象 / 缺口
## 已尝试的核实方式与结果（附来源）
## 可选方案及各自影响
## 期望的人类决策
```

### 16.4 模型规格文件结构（`docs/model-spec/moss-image.md`）

每条事实使用统一格式，便于 agent 与测试引用：

```markdown
### <ID，如 V-04.hidden_size>
- 值：
- 来源：<参考实现文件:行号 | 权重 key | 官方文档 URL>
- 核实方式：<读代码 / 读权重头 / 运行时打印>
- 核实人 / 日期：
- 人工确认：是 / 否
```

### 16.5 依赖清单

**允许（仍需登记 ledger）**
- 托管：`Microsoft.Extensions.*`、ASP.NET Core、`System.Text.Json`、`Google.Protobuf` / `Grpc.Tools`（D-04）、NuGet 客户端库（插件安装阶段）、xUnit、BenchmarkDotNet、架构测试库
- 原生：CUDA Driver API / cudart、cuBLASLt、cuDNN（D-01）、CUTLASS / CuTe（header）、NVTX、Catch2 或 GoogleTest
- 开发期 Python（仅 `tools/`）：PyTorch、参考实现所需包、numpy、safetensors；版本固定在 `tools/requirements.lock`

**禁止**
- TorchSharp、libtorch、ONNX Runtime、ILGPU、ManagedCuda、任何在运行时需要 Python 的组件
- 任何运行期联网组件
- 许可证与本项目不兼容、或未经核实许可证的组件

### 16.6 版本记录

| 版本 | 日期 | 变更 |
|---|---|---|
| 0.1 | 2026-12-10 | 初稿 |
