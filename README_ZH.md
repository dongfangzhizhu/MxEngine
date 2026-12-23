# MxEngine

[English](README.md) | **简体中文**

一个**完全零 Python**、基于 **.NET 8 LTS + 自研 C++/CUDA 原生运行时**的高性能多模态推理引擎与类 ComfyUI 可视化节点工作流工作室。

- **4 个生产级端到端模型家族**：**MOSS-Image (V3)**、**ACE-Music-V1-Flash**、**Z-Image（V6 / ControlNet / Nunchaku）** 与 **Qwen-Image 2.1** — 完整文本/音频条件编码、扩散采样与 VAE 解码均已在真实权重上端到端验证通过。
- **3 个实验性 Kernel 验证级支撑框架** *（尚未开放端到端采样，明确标注 `EXPERIMENTAL`）*：**LongCat-Video-Avatar**（已完整实现 4× 因果时间 + 8× 空间自动分块 720p Wan 2.1 3D 因果 VAE）、**YuE2** 与 **MiniMax-H3-V8**。
- **跨平台离线部署**：完整支持 **Windows 与 Linux**（CMake 原生编译验证多架构 `sm_80;86;89;90`，在 **NVIDIA RTX 4090 / `sm_89`** 上深度调优并完成双系统实测）。

---

## 核心特性

- **100% 零 Python 运行时（C++/CUDA L0 + .NET 8 L1/L2）**
  - 自研 C++/CUDA L0 核心（`mxengine_native`，C ABI v0.9）：手写 PTX FlashAttention-2 BF16 MMA 核函数（**支持动态 GPU Key-Padding Mask `mx_plan_add_sdpa_masked`**）、无限宽度 W8A8 INT8 Tensor Core ConvRot（$H_4^{\otimes 4}$）、**原生 Ada/Hopper `CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` FP8 Tensor Core GEMM（`cublasLtMatmul` 原生 FP8 执行，`mx_plan_add_quant_fp8` + `mx_plan_add_fp8_gemm`，`sm_89+` 零 BF16 权重反量化，完整支持 CUDA Graph）+ 128×128 Blockwise FP8（`scale_mode == 3`）**、**社区 GGUF `Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`、BitsAndBytes `NF4` 与 SVDQuant INT4 CUDA 核函数**、TF32 Tensor Core `im2col + cuBLASLt` VAE 卷积、**cuBLASLt BF16 Tensor Core `im2col` 3D Causal Conv3d + Wan 2.1 2× 因果时间反洗牌（`mx_plan_add_time_unshuffle_2x`）**、4-Warp KV 分块在线 Softmax 交叉注意力、Conv1d、BigVGAN/Oobleck Snake 激活、GPU 异步清零（`mx_buf_memset_zero_async`）、通用采样器线性组合（`mx_sampler_linear_combine_f32`）、**CUDA Driver API PTX 模块加载与 Graph 内执行（`mx_ptx_module_load` / `mx_plan_add_ptx_kernel`）**、**插件动态 C++/CUDA 算子库加载（`mx_load_native_op_library` / `mx_register_custom_op`）**，以及纯 GPU 零拷贝 Euler+CFG+ControlNet 热路径采样。
  - 纯托管 `.NET 8` BPE/HuggingFace 分词器、SafeTensors & GGUF v2/v3 解析器（含分块 DMA 同步安全 H2D 上传）、128-bin Whisper log-Mel 频谱提取、零第三方依赖 PNG / WAV / RIFF-AVI 编解码器，以及真 LRU `BoundedLruGpuCache` 与 `StageOnDemand` 分阶段显存管理器。
- **经 10B+ 多组件与纯外部非内置架构实证的 SDK 插件体系（`NodeBase` / `MxNodeBase`）**
  - 插件**仅需引用 `MxEngine.Nodes.Sdk`**（`AGENTS.md A-03`），**核心 `src/MxEngine.Models.*` 零改动**即可端到端承载完整模型：
    - **7/7 官方插件全部直接调用 `IGpuComputeService`**（`z-image`、`z-image-controlnet`、`z-image-nunchaku`、`qwen-image`、`ace-music`、`yue2` 与 **`plugins/sd15-vae`**）。
    - **全新非内置架构插件实证（`plugins/sd15-vae`）**：完整 Stable Diffusion 1.5 AutoencoderKL（编码 + 解码）100% 作为独立纯 SDK 插件实现，核心模型层零代码 —— 在 RTX 4090 真实权重上完成 `128×128` 编码→解码实测（**`PSNR = 36.49 dB, cos = 0.999619`**）。
    - **10B+ 多组件生产流水线（`plugins/z-image` + `plugins/z-image-controlnet`）**：完整 `Qwen3-4B 35L TE` + `34L 6B DiT`（完整支持 `Denoise < 1.0`、步进进度回调、Graph 与 LoRA 双真 LRU 缓存）+ **纯 GPU 零拷贝 `ComputeHintsOnDevice` ControlNet Union** + `FLUX.1 AE`。
  - 一等 SDK 能力：原生 FP8 Tensor Core GEMM 与 128×128 Blockwise FP8、SafeTensors 与全社区 GGUF（`Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`/`NF4`）、**逐层 CPU↔GPU 权重卸载（`IGpuOffloadableWeightStore`）**、**多卡设备枚举与目标卡创建（`GetAvailableDevices` / `CreateForDevice`）**、LoRA `WeightPatch` 低秩旁路、HuggingFace/BPE 分词器、2D/3D/1D CNN/VAE/音频算子、通用采样器线性组合、`ZeroBuffer`、`BoundedLruGpuCache`、显存预算查询与宿主 LRU 缓存主动回收（`GetVramStatus`/`RequestVramHeadroom`），以及按节点自动注入权限作用域的 DI（`INodeGpuComputeScopeResolver`）。
- **双层生产级插件安全沙箱与商业级离线许可**
  - **Tier A（进程内 `AssemblyLoadContext`）**：按插件权限隔离的 `IGpuComputeService` 代理（已移除 `_inner` 直接字段暴露）、仅宿主可见的 `IHostNativeExtensionLoader`（插件运行期禁止 `dlopen`/PTX 注入）、整目录递归 SHA-256（`fileHashes`）、ECDSA/RSA-PSS 签名、离线商业许可令牌（`license.json`：过期时间、版本范围、机器指纹绑定、权益声明）与离线 CRL 吊销列表（`--require-plugin-license`、`--trusted-license-keys`、`--revoked-plugin-keys`、`--revoked-license-ids`、`--machine-fingerprint`）。
  - **Tier B（生产级跨进程 OS 沙箱）**：`IsolatedPluginProcess` 已直接接入生产 `PluginHost.LoadFromDirectories` 与 `MxEngine.Worker`（`--isolated-plugins` / `MxEngine.Worker --plugin-sandbox <dir>`），在独立子操作系统进程（独立 PID）中运行第三方或商业闭源插件，自动剥离宿主敏感环境变量，提供**无损二进制张量 IPC（`SandboxPayloadCodec` 完整传输 `LatentPayload`/`ImagePayload`/`AudioPayload`/`ConditioningPayload` 及不透明句柄表 `SandboxedRemoteHandle`）**、**子进程内真实按权限隔离的 CUDA GPU 上下文**，以及后台异步持续排空 `stderr`（彻底根除 64 KiB OS 管道死锁）。
- **生产级 HTTP 服务、多路复用 IPC、`HttpOnly` 会话 Cookie 鉴权与 ComfyUI 兼容 API**
  - 独立 `MxEngine.Worker` 进程通过**全双工多路复用 NDJSON IPC** 通信，支持**协作式任务取消**（取消运行中任务时不杀进程、不丢失常驻显存、保持 Worker PID 不变）。
  - 多任务 FIFO 队列、实时 **SSE（`GET /api/v1/events`）+ 标准 ComfyUI WebSocket（`GET /ws`）** 进度推送、真实 **ComfyUI HTTP API**（按 Worker PID 缓存 `GET /object_info`、`POST /prompt`、磁盘持久化 `GET /history`、`GET /queue`）、仅请求头 `--api-key` 认证（`401`）配合 **服务端签发 `HttpOnly; SameSite=Strict` 会话 Cookie（`POST /api/v1/auth/session`、`POST /api/v1/auth/logout`、`GET /api/v1/auth/status`，前端零 `localStorage`/`sessionStorage` 密钥存储）**、**30 秒单次有效 CSPRNG 流票据（`POST /api/v1/auth/stream-ticket`）**、WebUI 内置鉴权弹窗（`#btn-api-key` / `#auth-modal` + 统一 `apiFetch()`）、有界防泄漏按 IP 限流（`429`）、4 MiB 请求体上限（`413`）、可选 `--cors-origin` 以及 64 KiB `FileStream` HTTP `Range`（`206`）流式媒体传输。

---

## 系统分层架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  节点、服务与 WebUI 层 (.NET 8)                                   │
│     Server (+ WebUI 鉴权弹窗, 队列, SSE, ComfyUI API) ──IPC──▶       │
│     Worker (模型家族服务 + 按节点 DI 权限隔离 + 有界 LRU 显存池)     │
│     Engine ─ Nodes.Sdk (NodeBase) ─ 内置节点 ─ 双层安全沙箱插件      │
├──────────────────────────────────────────────────────────────────────┤
│ L1  模型与运行时层 (.NET 8)                                          │
│     Models.{MossImage, AceMusic, ZImage, QwenImage, LongCatAvatar,   │
│             MiniMaxH3, YuE2} ─ Formats ─ Tokenizers ─ Runtime        │
├──────────────────────────────────────────────────────────────────────┤
│     MxEngine.Interop（唯一允许 unsafe P/Invoke 的程序集）            │
├──────────────────────────────────────────────────────────────────────┤
│ L0  原生 C++/CUDA 核心 (C ABI v0.9, mxengine_native)                 │
│     三池分配器 ─ CUDA Graph Plan + 自定义算子注册表 ─ 优化 CUDA 核   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 模型成熟度矩阵

> MxEngine 严格执行三级成熟度分级（详见 [`docs/audit/golden-acceptance-criteria.md`](docs/audit/golden-acceptance-criteria.md) 与 [`docs/audit/remediation-log-caaa0fe.md`](docs/audit/remediation-log-caaa0fe.md)）。仅下方 **4 个生产级家族**具备完整端到端可执行能力（**是**）；另外 **3 个实验性家族**明确归类为 `KernelVerifiedOnly` 支撑框架（请求扩散采样时诚实抛出 `NotSupportedException`，绝无伪造/取模占位），在 WebUI 中标注为 `EXPERIMENTAL`。

### 生产级端到端模型家族（4 个）

| 模型家族 | 成熟度等级（`ModelMaturityLevel`） | 端到端可执行 | 宿主与插件形态 | 数值与功能验证范围 |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Tier 1：`ProductionGoldenAligned`** | **是** — 文生图、布局引导、图生图、编辑/深度 | 内置（`MossImageHostServices` + `Nodes.MossImage`） | PyTorch Golden 对齐（`FLUX.2 VAE cos=0.999608, PSNR=36.90 dB`）；`1024×1024` 8 步 DMD 实图生成验证通过（冷态 `3.59 s` / 热态 `~2.5 s`） |
| **ACE-Music-V1-Flash** | **Tier 1：`ProductionGoldenAligned`** | **是** — 检查点 → FlashLM → 条件编码 → `ab3`/`euler`/`heun`/`dpmpp_2m`（`simple`/`normal`/`sgm_uniform`/`beta`、`denoise`、`batch_size >= 1`）→ 48 kHz 音频 VAE | 独立 `AceMusicHostService` + `plugins/ace-music/`（11 节点，GPU SDK 音频 VAE） | 分层 PyTorch Golden 对齐（分词器、贪心 LM logits、条件编码、24L DiT、`ab3` 轨迹、Worker IPC 产出 48 kHz 立体声 WAV/mp3） |
| **Z-Image（V6 / ControlNet / Nunchaku）** | **Tier 1：`ProductionGoldenAligned`** | **是** — Qwen3-4B → 34L DiT（Int8-ConvRot / SVDQ INT4，含 `denoise` 与进度）+ 零拷贝 ControlNet Union → FLUX.1 AE | **全链路纯 SDK 插件**：`plugins/z-image`（`Qwen3PluginTextEncoder`、`ZImagePluginDit`、`Flux1AePluginVaeHandle`）、`plugins/z-image-controlnet`（零拷贝 `ComputeHintsOnDevice`）、`plugins/z-image-nunchaku`（GPU SDK SVDQ） | Qwen3-4B（`cos > 0.999`）与 FLUX.1 AE（`cos=0.999805, PSNR=39.37 dB`）Golden 对齐；10B+ 多组件纯 SDK 端到端流水线已在 RTX 4090 验证通过（ControlNet 残差注入 `RMSE=0.54439`） |
| **Qwen-Image 2.1** | **Tier 2：`RealWeightEndToEnd`** | **是** — Qwen3-VL-8B → 32L DiT（3D mRoPE、Masked FA2、纯 GPU Euler）→ 64ch 16× TF32 VAE（**编码 + 解码**） | 独立 `QwenImageHostService` + `plugins/qwen-image/`（5 节点，GPU SDK VAE 编码+解码，兼容 ComfyUI 与 Diffusers 权重） | 真实权重 `256×256` 完整端到端通过（冷态 `19.11 s`，DiT `8.04 s`，VAE `1.46 s`），位精确 Masked FA2（`cos=1.00000000, maxAbsDiff=0.000`），实测 `128×128 → [64, 8, 8] → 128×128` VAE 编码+解码通过 |
| **SD 1.5 AutoencoderKL *（独立外部插件）*** | **Tier 2：`RealWeightEndToEnd`** | **是** — 纯 SDK 插件实现 VAE 编码 + 解码（`src/MxEngine.Models.*` 零代码） | **纯非内置独立插件**：`plugins/sd15-vae/`（`MxEngine.Plugins.Sd15Vae`） | RTX 4090 真实权重 `128×128` 编码→解码验证通过（`PSNR = 36.49 dB, cos = 0.999619`） |

### 实验性 Kernel 验证级支撑框架（3 个 — 非端到端采样器）

| 模型家族 | 成熟度等级（`ModelMaturityLevel`） | 端到端可执行 | 当前真实权重已验证范围 | 晋升端到端待补齐项 |
|---|---|---|---|---|
| **LongCat-Video-Avatar** | **Tier 3：`KernelVerifiedOnly`** | **否**（采样抛出 `NotSupportedException`） | Whisper-Large-V3（32L）、UMT5-XXL（24L）、48L DiT 分块，以及 **完整 4× 因果时间（`time_conv` + 2× 反洗牌）+ 8× 空间 + 自动 720p 空间分块 Wan 2.1 3D 因果 VAE（`13×128×128` 耗时 `334.1 ms`；分块 720p `5×720×1280` 耗时 `9.07 s`，峰值激活约 1.15 GiB，零 OOM）** | 完整 48L 3D RoPE/AdaLN 音视频扩散采样循环 |
| **YuE2** | **Tier 3：`KernelVerifiedOnly`** | **否**（采样抛出 `NotSupportedException`） | 真实 GPU 28L 音乐 DiT 前向、1920× Oobleck 1D Snake 音频 VAE（48 kHz 立体声 WAV）与 SheetSage2 BF16 | 自回归 ABC/歌词 LM 与完整流匹配调度器 |
| **MiniMax-H3-V8** | **Tier 3：`KernelVerifiedOnly`** | **否**（采样抛出 `NotSupportedException`） | Qwen3VL-32B GGUF `Q4_K_M`、FL2VA DiT（FlashSDPA）、SolVAE 24L、BigVGAN AudioVAE 真实权重核函数 | 音视频扩散采样流水线 |

---

## 实测性能基线（NVIDIA RTX 4090, `sm_89`）

| 测试项 | 成熟度层级 | 分辨率 / 序列长度 | 常驻权重显存 | 实测耗时 / 指标 |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 文本编码器 | Tier 1（Golden） | `seq = 64` | `4.59 GiB` | `55.90 ms`（热态） |
| MOSS-Image 42 层 DiT (Int8-ConvRot) | Tier 1（Golden） | `1024×1024`（4128 tok） | `5.04 GiB` | `240.52 ms / step`（热态） |
| FLUX.2 Small VAE 解码器（TF32） | Tier 1（Golden） | `1024×1024` | `0.31 GiB` | `627.7 ms` 冷态 / `~200 ms` 热态 |
| **MOSS-Image 端到端 1024×1024 8 步 DMD** | **Tier 1（Golden）** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` 冷态 / `~2.5 s` 热态** |
| Z-Image：Nunchaku SVDQ INT4 r32（34L CUDA Graph） | Tier 1（Golden） | `512×512` | `3.36 GiB` | `203.9 ms / step`（热态） |
| Z-Image：全链路 10B+ 纯 SDK 插件（TE+DiT+ControlNet+AE） | Tier 1（Golden） | `128×128` RGB | `StageOnDemand` | 100% 经 `MxEngine.Nodes.Sdk` 端到端实测通过 |
| **Qwen-Image 2.1 端到端（3D mRoPE + 纯 GPU Euler）** | **Tier 2（E2E）** | **`256×256` 2 步** | **`16.3 GiB`** | **`19.11 s` 冷态（DiT `8.04 s`，VAE `1.46 s`）** |
| Wan 2.1 3D 因果 VAE（4× 时间 + 8× 空间） | Tier 3（Kernel） | `4×16×16 → 13×128×128` | `0.25 GiB` | `334.1 ms`（`RIFF/AVI 671 KB`） |
| Wan 2.1 3D 因果 VAE（自动空间分块 720p） | Tier 3（Kernel） | `2×90×160 → 5×720×1280` | `0.25 GiB` | `9,065.5 ms`（峰值激活 ~1.15 GiB，零 OOM） |
| MiniMax-H3：GGUF `Q4_K_M` / FL2VA / SolVAE / BigVGAN | Tier 3（Kernel） | `seq = 64` | `StageOnDemand` | `5.1 / 51.2 / 7.7 / 4.6 ms` |
| YuE2：Oobleck 1D Snake 音频 VAE（1920×）+ SheetSage2 | Tier 3（Kernel） | `1.0 s` 48 kHz WAV | `3.69 GiB` | `2 s` DiT+VAE 冒烟（SheetSage2 `1.7 ms`） |

---

## 快速开始

### 1. 编译 L0 原生核心（C++/CUDA）

**Windows**（MSVC `14.44` + CUDA Toolkit `13.3` + Ninja；多架构 `sm_80;86;89;90` 使用 `win-release-multiarch`）：
```powershell
cmd /c "call ""C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"" -vcvars_ver=14.44 && cmake --preset win-release && cmake --build --preset win-release --parallel"
.\native\build\win-release\mxengine_native_smoke.exe
.\native\build\win-release\mxengine_dit_block_test.exe
```

**Linux / WSL2 Debian 12**（GCC 12 + CUDA Toolkit `13.0` + Ninja；多架构使用 `linux-release-multiarch`）：
```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
cmake --preset linux-release-multiarch && cmake --build --preset linux-release-multiarch --parallel
./native/build/linux-release-multiarch/mxengine_native_smoke
./native/build/linux-release-multiarch/mxengine_dit_block_test
```

### 2. 编译与测试 .NET 8 解决方案
```bash
# 可选：指定本地模型权重根目录以运行真实权重 GPU 测试
export MXENGINE_MODELS_ROOT=/path/to/models
dotnet test MxEngine.sln --configuration Release -- xunit.parallelizeTestCollections=false
```

### 3. 启动服务端与可视化工作流 WebUI
```powershell
dotnet run --project src/MxEngine.Server/MxEngine.Server.csproj -c Release -- `
  --listen http://127.0.0.1:8188/ `
  --plugins-dir plugins `
  --worker dotnet `
  --worker-args "src/MxEngine.Worker/bin/Release/net8.0/MxEngine.Worker.dll --ipc --native-lib native/build/win-release/mxengine_native.dll --models-dir /path/to/models --tokenizer-dir /path/to/qwen35_tokenizer"
```
可选安全参数：`--api-key <secret>`、`--cors-origin <origin>`、`--max-body-bytes <bytes>`、`--rate-limit-rpm <rpm>`、`--isolated-plugins`；Worker 插件安全参数：`--require-plugin-hashes`、`--require-signed-plugins`、`--trusted-plugin-keys <path>`、`--allowed-plugin-permissions <csv>`、`--require-plugin-license`、`--trusted-license-keys <path>`。

浏览器打开 **`http://127.0.0.1:8188/`** 即可拖拽构建工作流；若启用了 `--api-key`，可通过顶部工具栏的鉴权锁按钮或自动弹出的 API Key 弹窗完成认证并无缝接收实时 SSE 进度推送。

---

## 文档与治理

- [AGENTS.md](AGENTS.md) — 开发约束与架构规范（由 `tests/arch/MxEngine.Tests.Arch` 自动守卫）
- [docs/audit/remediation-log-3f01285.md](docs/audit/remediation-log-3f01285.md) — 8 项对抗性审计问题完整修复记录（`G01..G08`）
- [docs/audit/remediation-log-caaa0fe.md](docs/audit/remediation-log-caaa0fe.md) — 10 项对抗性审计问题完整修复记录（`F01..F10`）
- [docs/audit/remediation-log-2fc741f.md](docs/audit/remediation-log-2fc741f.md) — 12 项对抗性审计问题完整修复记录（`E01..E12`）
- [docs/audit/remediation-log-3f10044.md](docs/audit/remediation-log-3f10044.md) — 16 项对抗性审计问题完整修复记录（`D01..D16`）
- [docs/audit/remediation-log-b3fb7df.md](docs/audit/remediation-log-b3fb7df.md) — 20 项对抗性审计问题完整修复记录
- [docs/plugin-security-and-multiarch.md](docs/plugin-security-and-multiarch.md) — 双层插件隔离/商业许可安全模型与多架构 CUDA 验证矩阵
- [docs/audit/golden-acceptance-criteria.md](docs/audit/golden-acceptance-criteria.md) — 三级模型成熟度与 Golden 数值验收标准
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — 已核实的 MOSS-Image 模型规格（`V-01..V-15`）
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — 钉死的 SDK、CUDA 与编译器版本

## 许可证

Apache-2.0
