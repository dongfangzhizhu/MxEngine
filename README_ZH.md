# MxEngine

[English](README.md) | **简体中文**

一个**完全零 Python**、基于 **.NET 8 LTS + 自研 C++/CUDA 原生运行时**的高性能多模态推理引擎与类 ComfyUI 可视化节点工作流工作室。

- **5 个生产级端到端模型家族**：**MOSS-Image (V3)**、**ACE-Music-V1-Flash**、**Z-Image（V6 / ControlNet / Nunchaku）**、**Qwen-Image 2.1** 与 **Stable Diffusion 1.5 *（100% 零核心代码纯插件）*** — 完整文本/音频条件编码、扩散采样与 VAE 解码均已在真实权重上端到端验证通过。
- **3 个隔离实验性支撑框架** *（位于 `plugins-experimental/` 或明确标注 `EXPERIMENTAL`，尚未开放端到端采样）*：**LongCat-Video-Avatar**（含完整 4× 因果时间 + 8× 空间自动分块 720p Wan 2.1 3D 因果 VAE）、**YuE2**（已隔离至 `plugins-experimental/yue2/`）与 **MiniMax-H3-V8**。
- **跨平台离线部署**：完整支持 **Windows 与 Linux**（CMake 原生编译验证多架构 `sm_80;86;89;90`，在 **NVIDIA RTX 4090 / `sm_89`** 上深度调优并完成双系统实测）。

---

## 核心特性

- **100% 零 Python 运行时（C++/CUDA L0 + .NET 8 L1/L2）**
  - 自研 C++/CUDA L0 核心（`mxengine_native`，C ABI v0.9）：FlashAttention-2 BF16 MMA 核函数（**支持动态 GPU Key-Padding Mask `mx_plan_add_sdpa_masked`**）、无限宽度 W8A8 INT8 Tensor Core ConvRot（$H_4^{\otimes 4}$）、**原生 Ada/Hopper `CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` FP8 Tensor Core GEMM（RTX 4090 实测 `320.5 TFLOPS`）+ NVIDIA CUTLASS 3.6.0 CuTe Tensor Core MMA（`cute::SM80_16x8x16_F32BF16BF16F32_TN` + `cute::SM80_CP_ASYNC_CACHEGLOBAL` 两级双缓冲 SMEM）融合 W8A16 Blockwise 128×128 FP8（`110.2 TFLOPS` / Small-M 4-Way Warp Split-K `16×4096×4096` 仅 `0.087 ms`）与融合 W4A16 AWQ/GPTQ INT4 GEMM（实测 `108.7–117.9 TFLOPS`，零 BF16 临时权重显存）**、**社区 GGUF `Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`、BitsAndBytes `NF4` 与 SVDQuant INT4 核函数**、**多卡集合通信底座（`mx_comm`：Linux 动态接入 NCCL + 硬件 CUDA P2P `cudaMemcpyPeerAsync` / `AllReduceF32` + 零宿主阻塞 CUDA 跨流事件 `mx_event_*`，已直连 Z-Image 与 SD 1.5 双卡 CFG 并行采样并自动同步 LoRA 镜像）**、**零托管堆 `mmap` + 双流双缓冲页锁定 Ring Buffer 异步预取 CPU Offload（`mx_ctx_prefetch_h2d_async` + `mx_ctx_compute_wait_h2d`）**、**CUDA IPC 跨进程零拷贝显存共享**、**静态链接审计级 `libsodium 1.0.20`（ISC，零外部 DLL 依赖/彻底免疫 DLL 劫持）统一实现 RFC-8032 Ed25519、RFC-8439 ChaCha20-Poly1305-IETF 与硬件 AES-NI AES-256-GCM `.mxenc` 加密权重直入显存并瞬时 `sodium_memzero()` 擦除明文**、TF32 Tensor Core `im2col + cuBLASLt` VAE 卷积、**3D Causal Conv3d + Wan 2.1 2× 因果时间反洗牌**、4-Warp KV 分块交叉注意力、Conv1d、Snake 激活、**CUDA Driver API PTX 模块执行**与**动态插件 C++/CUDA 算子库加载**。
  - 纯托管 `.NET 8` BPE/HuggingFace 分词器、SafeTensors / GGUF v2/v3 与 **`.mxenc` 加密权重容器解析器**、**声明式 `MxGraph` v1 JSON 计算图 IR + 49 算子与 `IGpuPlanBuilder` 1:1 对齐的 CUDA Graph 编译器（`MxGraphPlanCompiler`）+ 开发期真 `torch.export.export()` / ONNX 导出编译器（`tools/export_mxgraph.py`）**、`MxEngine.Nodes.Sdk` 公共无状态 `DiffusionMath` 数学库、128-bin Whisper log-Mel 频谱提取、零第三方依赖 PNG / WAV / RIFF-AVI 编解码器，以及真 LRU `BoundedLruGpuCache` 与 `StageOnDemand` 显存管理器。
- **经零核心代码全管线出图实证的 SDK 插件体系（`NodeBase` / `MxNodeBase`、声明式 `MxGraph` v1、单一真值源 SSOT）**
  - 插件**仅需引用 `MxEngine.Nodes.Sdk`**（`AGENTS.md A-03`），**核心 `src/MxEngine.Models.*` 与 `src/MxEngine.Worker/` 零业务改动**即可端到端承载全新生成模型：
    - **完整零核心代码 SD 1.5 文生图插件（`plugins/sd15-vae/`）**：完整 **声明式 `MxGraph` CLIP ViT-L/14**（严格词表校验缺文件即抛错、`(word:1.2)`/`((word))`/`[word]` 提示词加权、超过 77 token 多块分块编码，由 `sd15_clip_vit_l14.mxgraph.json` 直接编译为 CUDA Graph）+ **声明式 `MxGraph` UNet2DConditionModel**（全部 22 个 ResBlock 与 16 个 SpatialTransformer 均由嵌入式 `sd15_resblock.mxgraph.json` 与 `sd15_spatial_transformer.mxgraph.json` 发射编译、单文件 Civitai/A1111 `.safetensors` 权重映射与 `sd15.checkpoint_loader` 节点、Diffusers & Kohya `lora_unet_*` LoRA 旁路、`IControlNetHintProvider`、`BatchSize > 1`、CUDA Event 同步双卡 CFG 并行与 LoRA 自动镜像、DDIM/Euler）+ **AutoencoderKL**（`36.97 dB` PSNR）—— 在 RTX 4090 上从纯文本端到端生成真实 **512×512 PNG 图像（`735 KB`）**。
    - **单一真值源（`H05` CI 门禁守护）**：官方插件（含声明式 `z_image_dit_block.mxgraph.json` 的 `plugins/z-image`、`plugins/z-image-controlnet`、`plugins/z-image-nunchaku`、`plugins/qwen-image`、`plugins/sd15-vae`）为唯一生产实现，已彻底删除核心仓 6 个冗余 Plan 副本（`QwenImage21PluginVaeHandle` 实测 `49.14 dB` PSNR）；未完工的实验插件 `yue2` 已隔离至 `plugins-experimental/yue2/`。
- **双层零信任单 CUDA Context 插件安全沙箱、静态链接 `libsodium` 与商业 `.mxenc` 加密权重**
  - **Tier A（进程内 `AssemblyLoadContext`）**：按插件权限隔离的 `IGpuComputeService` 代理、仅宿主可见的 `IHostNativeExtensionLoader`、整目录递归 SHA-256（`fileHashes`）、**100% 静态链接审计级 `libsodium 1.0.20` RFC-8032 Ed25519 + .NET BCL OS-backed ECDSA P-256/P-384 & RSA-PSS（零手写加密、零外部 OpenSSL DLL 依赖）**、`PluginLoadOptions.DefaultProduction(...)` 商业生产默认安全预设、离线商业许可令牌（`license.json`）、生产级 `.mxenc` 加密权重直入显存（`LoadSafeTensors` / `LoadEncryptedSafeTensors`）及离线 CRL 吊销。
  - **Tier B（零信任控制面/数据面分离跨进程 OS 沙箱，Audit `I04` & `J02`）**：`IsolatedPluginProcess` 在独立子进程 PID 中运行插件并剥离敏感环境变量，**子进程零本地 CUDA Context（`has_local_cuda_context = false`）** —— 所有显存分配、完整 LoRA 层表同步（`ILoraCapableModelHandle`）、权重加载与批量 `IGpuPlanBuilder` 编译均通过 stdio 反向 RPC + **纯内存共享内存 IPC**（Windows 命名内核区段 / Linux POSIX `/dev/shm` tmpfs）转发至宿主**唯一 CUDA Context 与全局显存仲裁器**执行，并受 **`SandboxResourceQuota`** 强制约束（规范路径 + 符号链接解析 `AllowedAssetRoots` 防路径穿越、每插件显存字节上限、缓冲/Plan/权重池句柄数量上限防 DoS），子进程销毁或崩溃时 100% 自动回收显存（跨进程实测 SD 1.5 VAE 往返 `PSNR = 36.97 dB`，零泄漏）。
- **生产级 HTTP 服务、抗爆破无状态 `HttpOnly` Cookie 鉴权与 ComfyUI 兼容 API**
  - 独立 `MxEngine.Worker` 通过**全双工多路复用 NDJSON IPC** 通信，支持**协作式任务取消**。
  - 多任务 FIFO 队列、实时 **SSE（`GET /api/v1/events`）+ 标准 ComfyUI WebSocket（`GET /ws`）**、真实 **ComfyUI HTTP API**、仅请求头 `--api-key` 鉴权（`401`）配合 **服务重启不掉线的无状态 HMAC-SHA256 `HttpOnly; SameSite=Strict` 会话 Cookie**、**可信反代 `X-Forwarded-Proto: https` 与 `--cookie-secure=auto|always|never`（`--trusted-proxies`）**、**`POST /api/v1/auth/session` 独立防爆破按 IP 滑动窗口限流与指数退避（`429 Retry-After`）**、**30 秒单次有效 CSPRNG 流票据**、WebUI 内置鉴权弹窗、有界防泄漏按 IP 限流、4 MiB 请求体上限及 HTTP `Range`（`206`）流式媒体传输。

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
| **Stable Diffusion 1.5 *（零核心代码纯插件）*** | **Tier 2：`RealWeightEndToEnd`** | **是** — 完整文本→CLIP→UNet2D CFG→AutoencoderKL 出图（`src/MxEngine.Models.*` 零代码） | **纯非内置独立插件**：`plugins/sd15-vae/`（`Sd15ClipTextEncoderPlugin`、`Sd15UNet2DPlugin`、`Sd15AutoencoderKlPlugin`） | RTX 4090 真实权重 `512×512` 12 步 CFG=7.5 端到端出图通过（冷态 `7.91 s`，`735 KB` PNG；VAE `PSNR = 36.49 dB, cos = 0.999619`） |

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
