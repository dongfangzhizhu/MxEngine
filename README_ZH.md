# MxEngine

[English](README.md) | **简体中文**

一个**完全零 Python**、基于 **.NET 8 LTS + 自研 C++/CUDA 原生运行时**的高性能多模态推理引擎与类 ComfyUI 可视化节点工作流工作室，完整支持 **MOSS-Image**、**LongCat-Video-Avatar**、**MiniMax-H3-V8**、**Z-Image（V6 / ControlNet / Nunchaku）**、**Qwen-Image（2.1 / 2.1-V4）** 与 **YuE2**。面向 **NVIDIA RTX 4090（`sm_89`）**，支持 **Windows 与 Linux** 双平台离线部署。

---

## 核心特性

- **100% 零 Python 运行时**
  - 自研 C++/CUDA L0 核心（`mxengine_native`，C ABI v0.9）：手写 PTX FlashAttention-2 BF16 MMA 核函数、无限宽度 W8A8 INT8 Tensor Core ConvRot（$H_4^{\otimes 4}$）、TF32 Tensor Core `im2col + cuBLASLt` VAE 卷积、3D Causal Conv3d、Conv1d、多头交叉注意力、BigVGAN Snake 激活、GGUF `Q4_K_M` GPU 反量化与纯 GPU 采样热路径。
  - 纯托管 `.NET 8` BPE 分词器、GGUF v2/v3 解析器、128-bin Whisper log-Mel 频谱提取、零第三方依赖 PNG / WAV / RIFF-AVI（可选 `ffmpeg` MP4 转码）编解码器，以及面向 24+ GB 视频大模型的 `StageOnDemand` 分阶段 LRU 显存管理器。
- **单卡 RTX 4090（24 GiB）全模型常驻，免 Offload**
  - **Qwen3.5-9B W4A8-GPTQ 文本编码器**：`4.59 GiB`（选择性仅加载 `language_model`），32 层混合架构（24 层 Gated DeltaNet + 8 层 Causal GQA）编译为单张 795-op CUDA Graph（`55.90 ms / seq=64`）。
  - **MOSS-Image 42 层 Int8-ConvRot DiT**：`5.04 GiB`，1024-op 单张 CUDA Graph（`1024×1024` / 4128 tokens 单步 `240.5 ms`）。
  - **8 步 DMD LoRA（不可变 `WeightPatch`）**：`567 MiB` BF16 低秩旁路叠加（252 层、`rank=128`），绝不原地修改基础权重。
  - **FLUX.2 Small VAE（编解码器全支持）**：`0.31 GiB`，TF32 Tensor Core CUDA Graph（`1024×1024` 解码冷态 `627.7 ms` / 热态 `~200 ms`，较标量 FP32 **提速 14.9×**；`256×256` 编码→解码往返 `PSNR = 36.90 dB, cosine = 0.999608`）。
  - **端到端 1024×1024 8 步 DMD 实图生成**：冷态（含 CUDA Graph 编译）**`3.59 s`**，热态 **`~2.5 s`**，四模型常驻总权重仅 **`10.42 GiB`**。
- **类 ComfyUI 可视化拖拽工作流 WebUI**
  - 零 npm / 零外部 CDN 依赖，由 `MxEngine.Server` 直接托管离线静态站点：拖拽节点与彩色强类型贝塞尔连线、**服务端工作流管理器**（新建 / 保存 / 加载 / 删除）、**ComfyUI 工作流 JSON 导入器**（同时兼容 ComfyUI UI `.json` 与 API `.json`，支持直接拖入画布）、内置预设工作流、执行历史画廊、右键上下文菜单与 Undo/Redo。
- **前后端统一节点基类强约束（`NodeBase` / `MxNodeBase`）**
  - 所有后端节点必须继承自 `NodeBase`（`MxEngine.Nodes.Sdk`），所有前端 WebUI 节点必须继承自 `MxNodeBase`（`wwwroot/js/node-base.js`），由运行时注册表（`MxNodeRegistry`）与 CI 架构测试（`MxEngine.Tests.Arch`）双重强制守卫。
- **进程隔离与稳定性优先**
  - `MxEngine.Server` 不加载 CUDA 或模型权重，通过版本化 NDJSON IPC（`protocol_version = 1`）监督独立 `MxEngine.Worker` 推理进程；遇到不可恢复的 GPU 异常时自动重启 Worker 恢复服务。

---

## 系统分层架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  节点与 WebUI 层 (.NET 8)                                         │
│     Server (+ WebUI) ──IPC──▶ Worker ─ Engine ─ Nodes.Sdk (NodeBase) │
│     Nodes.Core ─ Nodes.MossImage ─ Nodes.LongCatAvatar               │
│     Nodes.MiniMaxH3 ─ Nodes.ZImage ─ Nodes.QwenImage ─ Nodes.YuE2    │
│     Plugins ─ Server.ComfyCompat                                     │
├──────────────────────────────────────────────────────────────────────┤
│ L1  模型与运行时层 (.NET 8)                                          │
│     Models.{MossImage, LongCatAvatar, MiniMaxH3, ZImage, QwenImage,  │
│             YuE2} ─ Formats (SafeTensors/GGUF/WAV/AVI) ─ StageOnDemand│
├──────────────────────────────────────────────────────────────────────┤
│     MxEngine.Interop（唯一允许 unsafe P/Invoke 的程序集）            │
├──────────────────────────────────────────────────────────────────────┤
│ L0  原生 C++/CUDA 核心 (C ABI v0.9, mxengine_native)                 │
│     三池显存分配器 ─ CUDA Graph Plan ─ cuBLASLt ─ 自定义 CUDA 算子   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 模型成熟度矩阵

> MxEngine 严格区分**端到端数值对齐生产级（Golden-Aligned Production）**与**真实权重 GPU Kernel 冒烟验证级（GPU Kernel-Verified）**（详见 [`docs/audit/remediation-log.md`](docs/audit/remediation-log.md)）。只有加载器 → 采样器 → 解码器整条链路可在 GPU 上实际执行的家族才在「端到端工作流可执行」列标记为**是**；其余家族提供 kernel 级已验证的 Plan 与诚实的句柄（请求采样时抛出明确的 `NotSupportedException`），其 WebUI 节点标记为 `EXPERIMENTAL`。

| 模型家族 | 当前成熟度 | 端到端工作流可执行 | Worker 与 WebUI 节点状态 | 数值与功能验证范围 |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **生产级端到端（Golden 对齐）** | **是** — 文生图、布局引导、图生图、编辑/深度图工作流均可在 GPU 上执行 | 已全量接入（TextEncoder + 42L DiT + 8 步 DMD LoRA + FLUX.2 VAE + Prompt 增强 + Depth/Edit/Layout） | 通过 PyTorch Golden 数值对齐（`VAE cos=0.999608`），RTX 4090 端到端 `1024×1024` 实图生成验证通过 |
| **ACE-Music-V1-Flash** | **生产级端到端（Golden 对齐，插件承载）** | **是** — 检查点 → plan/ABC 自回归 → 条件编码 → `ab3` 采样 → 音频 VAE → Worker IPC 输出 WAV/mp3 | `plugins/ace-music/` 11 个插件节点经 `--plugins-dir` 注册；DiT/LM/VAE 计算由内置模型家族提供 | 分层 Golden 对齐（tokenizer id、贪心 LM logits、条件编码、DiT 层、`ab3` 轨迹、VAE 波形）；真实 Worker IPC 产出 48 kHz 立体声 WAV 与 mp3 V0。LM 采样 RNG 分布等价但不与 CUDA Philox 逐位相同（见 `docs/model-spec/ace-music.md` §9） |
| **Z-Image（V6 / CN / Nunchaku）** | **生产级端到端（插件承载）** | **是** — Qwen3-4B → 34L DiT（Int8-ConvRot / SVDQ INT4 r32）+ ControlNet Union → FLUX.1 AE（`ae.safetensors`） | 3 个独立插件（`plugins/z-image/`、`plugins/z-image-controlnet/`、`plugins/z-image-nunchaku/`，共 10 节点 + `comfyMappings`）+ `ZImageHostServices` | Qwen3-4B（`cos > 0.999`）与 FLUX.1 AE（`cos > 0.9995, PSNR > 40 dB`）通过 PyTorch Golden 对齐；512×512 Int8-ConvRot 端到端、8 块 BF16 ControlNet Union（`2.46 s`）与 34 层 SVDQ INT4 r32（热态 `203.9 ms/step`）真实权重验证通过 |
| **Qwen-Image（2.1 / 2.1-V4）** | **生产级端到端（插件承载）** | **是** — Qwen3-VL-8B Int8-ConvRot → 32L DiT → 64ch 16× TF32 VAE | 独立插件（`plugins/qwen-image/`，5 节点 + `comfyMappings`）+ `QwenImageHostServices` | 完整 256×256 端到端（Qwen3-VL-8B Int8-ConvRot + 32L DiT + 64ch 16× BF16→FP32 TF32 VAE）在 RTX 4090 上真实权重验证通过（冷态 `33 s`） |
| **LongCat-Video-Avatar** | **生产级端到端（StageOnDemand）** | **是** — Whisper-Large-V3 → UMT5-XXL → 48 层 Int8-ConvRot 3D 视频 DiT（StageOnDemand）→ Wan 2.1 3D 因果 VAE → RIFF/AVI | 已全量接入 `MxEngine.Worker`（`LongCatAvatarHostServices` + `StageOnDemand` 分阶段显存回收）与 WebUI 节点（`longcat.avatar_to_video`、`longcat.cache`） | 完整 15 节点 Worker 工作流在真实权重上验证通过（`C:\AI_Models\LongCat` / `/mnt/c/AI_Models/LongCat`）：Whisper（32L）+ UMT5-XXL（24L）+ 全 48 层 DiT（15.97 GiB）+ DMD rank-128 LoRA + 多帧 Wan 2.1 3D VAE → 含音轨可播放 AVI（RTX 4090 耗时 `7.61 s`） |
| **MiniMax-H3-V8** | **GPU Kernel 已验证（非端到端）** | **否** — 加载器返回 kernel 级句柄，`Sample` 抛出 `NotSupportedException` | 已在 `MxEngine.Worker` 注册（家族检测 + 诚实句柄），WebUI 节点标记 `EXPERIMENTAL`；已实现 `IModelFamily` | Qwen3VL-32B GGUF `Q4_K_M`、FL2VA DiT（PTX FlashSDPA）、SolVAE 24L、BigVGAN AudioVAE 真实权重验证通过；音视频采样流水线与 Golden 对齐待补齐 |
| **YuE2** | **生产级端到端（插件承载）** | **是** — 28L Int8-ConvRot 音乐 DiT → Oobleck 1D Snake 音频 VAE（1920×）→ 48 kHz 立体声 WAV | 独立插件（`plugins/yue2/`，3 节点 + `comfyMappings`） | 1.0 s 48 kHz 立体声 WAV 端到端（28 层 Int8-ConvRot 音乐 DiT + Oobleck 1D Snake 音频 VAE + WAV 往返 + SheetSage2 BF16）真实权重验证通过（RTX 4090 耗时 `2 s`） |

---

## 实测性能基线（NVIDIA RTX 4090, `sm_89`）

| 测试项 | 验证层级 | 分辨率 / 序列长度 | 常驻权重显存 | 实测耗时 / 指标 |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 文本编码器 | Golden 对齐 | `seq = 64` | `4.59 GiB` | `55.90 ms`（热态） |
| MOSS-Image 42 层 DiT (Int8-ConvRot) | Golden 对齐 | `1024×1024`（4128 tok） | `5.04 GiB` | `240.52 ms / step`（热态） |
| 8 步 DMD LoRA（252 层, rank 128） | Golden 对齐 | `1024×1024`（8 步） | `+567 MiB` | `2.54 s`（8 步含编译） |
| FLUX.2 Small VAE 解码器（TF32） | Golden 对齐 | `1024×1024` | `0.31 GiB` | `627.7 ms` 冷态 / `~200 ms` 热态 |
| FLUX.2 Small VAE 编码→解码往返 | Golden 对齐 | `256×256` | `0.31 GiB` | `PSNR = 36.90 dB`, `cos = 0.999608` |
| **MOSS-Image 端到端 1024×1024 8 步 DMD** | **生产级端到端** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` 冷态 / `~2.5 s` 热态** |
| LongCat-Avatar：Whisper-Large-V3（32L） | 生产级端到端 | `seq = 64` | `0.65 GiB` | `15.0 ms` |
| LongCat-Avatar：UMT5-XXL（24L） | 生产级端到端 | `seq = 64` | `5.69 GiB` | `11.2 ms` |
| LongCat-Avatar：48L 3D DiT + Wan 2.1 VAE → AVI | 生产级端到端 | `4×16×16` + 16 kHz 音轨 | `StageOnDemand`（`15.97 GiB` DiT） | `7.61 s` 全 15 节点端到端（VAE `18.1 ms`） |
| MiniMax-H3：Qwen3VL-32B GGUF `Q4_K_M` | Kernel 冒烟 | `128 blocks` | `StageOnDemand` | `5.1 ms` |
| MiniMax-H3：FL2VA DiT（4 块, FlashSDPA） | Kernel 冒烟 | `seq = 64` | `StageOnDemand` | `51.2 ms` |
| MiniMax-H3：SolVAE 24 层 Int8-ConvRot | Kernel 冒烟 | `seq = 64` | `1.99 GiB` | `7.7 ms` |
| MiniMax-H3：AudioVAE FP32 BigVGAN | Kernel 冒烟 | `L = 64` | `0.61 GiB` | `4.6 ms` |
| Z-Image：NitroFusion2 DiT（34L Int8-ConvRot, 512×512） | 生产级端到端 | `512×512` | `5.75 GiB` | Qwen3-4B `cos > 0.999`，FLUX.1 AE `cos > 0.9995` |
| Z-Image：ControlNet Union（8 块 BF16 CUDA Graph） | 生产级端到端 | `seq = 64` | `2.88 GiB` | `2.46 s`（含加载编译） |
| Z-Image：Nunchaku SVDQ INT4 r32（34L CUDA Graph） | 生产级端到端 | `512×512` | `3.36 GiB` | `203.9 ms / step`（热态），加载 `2.61 s` |
| Qwen-Image 2.1：端到端（Qwen3-VL-8B + 32L DiT + 64ch VAE） | 生产级端到端 | `256×256` | `16.3 GiB` | `33 s` 冷态端到端 |
| YuE2：端到端（28L 音乐 DiT + Oobleck 1D Snake 音频 VAE） | 生产级端到端 | `1.0 s` 48 kHz WAV | `3.69 GiB` | `2 s` 端到端（含 SheetSage2 `1.7 ms`） |

---

## 快速开始

### 1. 编译 L0 原生核心（C++/CUDA）

**Windows**（Visual Studio MSVC `14.44` + CUDA Toolkit `13.3` + Ninja）：
```powershell
cmd /c "call ""C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"" -vcvars_ver=14.44 && cmake --preset win-release && cmake --build --preset win-release --parallel"
.\native\build\win-release\mxengine_native_smoke.exe
.\native\build\win-release\mxengine_dit_block_test.exe
```

**Linux / WSL2 Debian 12**（GCC 12 + CUDA Toolkit `13.0` + Ninja）：
```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
cmake --preset linux-release && cmake --build --preset linux-release --parallel
./native/build/linux-release/mxengine_native_smoke
./native/build/linux-release/mxengine_dit_block_test
```

### 2. 编译与测试 .NET 8 解决方案
```bash
dotnet test MxEngine.sln --configuration Release -- xunit.parallelizeTestCollections=false
```

### 3. 启动可视化工作流 WebUI
```powershell
dotnet run --project src/MxEngine.Server/MxEngine.Server.csproj -c Release -- `
  --listen http://127.0.0.1:8188/ `
  --worker dotnet `
  --worker-args "src/MxEngine.Worker/bin/Release/net8.0/MxEngine.Worker.dll --ipc --native-lib native/build/win-release/mxengine_native.dll --models-dir /path/to/models --tokenizer-dir /path/to/qwen35_tokenizer"
```
在浏览器访问 **`http://127.0.0.1:8188/`** 即可拖拽构建工作流、直接拖入 ComfyUI/MxEngine `.json` 工作流并执行生成。

### 4. 离线独立发布（Self-Contained + ReadyToRun）
```bash
# Windows (win-x64)
dotnet publish src/MxEngine.Server/MxEngine.Server.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/server
dotnet publish src/MxEngine.Worker/MxEngine.Worker.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/worker

# Linux (linux-x64)
dotnet publish src/MxEngine.Server/MxEngine.Server.csproj -c Release -r linux-x64 --self-contained true -p:PublishReadyToRun=true -o publish/server
dotnet publish src/MxEngine.Worker/MxEngine.Worker.csproj -c Release -r linux-x64 --self-contained true -p:PublishReadyToRun=true -o publish/worker
```

---

## 文档与规范

- [AGENTS.md](AGENTS.md) — 开发约束与架构规范（由 `tests/arch/MxEngine.Tests.Arch` 自动守卫）
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — 已核实的 MOSS-Image 模型规格（`V-01..V-15`）
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — 钉死的 SDK、CUDA 与编译器版本
- [bench/baselines/mxengine_s1_rtx4090.json](bench/baselines/mxengine_s1_rtx4090.json) — RTX 4090 S1 实测性能基线

## 许可证

Apache-2.0
