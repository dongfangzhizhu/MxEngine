# MxEngine

[English](README.md) | **简体中文**

一个**完全零 Python**、基于 **.NET 8 LTS + 自研 C++/CUDA 原生运行时**的高性能多模态推理引擎与类 ComfyUI 可视化节点工作流工作室：生产级端到端支持 **MOSS-Image**、**ACE-Music-V1-Flash**、**Z-Image（V6 / ControlNet / Nunchaku）** 与 **Qwen-Image 2.1**，并提供 **LongCat-Video-Avatar**、**MiniMax-H3-V8** 与 **YuE2** 的 GPU Kernel 验证级支撑框架。支持 **Windows 与 Linux** 跨平台离线部署，CMake 原生支持多架构（`sm_80;86;89;90`），针对 **NVIDIA RTX 4090（`sm_89`）** 深度优化。

---

## 核心特性

- **100% 零 Python 运行时**
  - 自研 C++/CUDA L0 核心（`mxengine_native`，C ABI v0.9）：手写 PTX FlashAttention-2 BF16 MMA 核函数（**支持动态 GPU Key-Padding Mask `mx_plan_add_sdpa_masked`**）、无限宽度 W8A8 INT8 Tensor Core ConvRot（$H_4^{\otimes 4}$）、TF32 Tensor Core `im2col + cuBLASLt` VAE 卷积、**cuBLASLt BF16 Tensor Core `im2col` 3D Causal Conv3d**、4-Warp KV 分块在线 Softmax 交叉注意力、Conv1d、BigVGAN/Oobleck Snake 激活、GGUF `Q4_K_M` 与 SVDQuant INT4 反量化、**CUDA Driver API PTX 模块加载与 Graph 内执行（`mx_ptx_module_load` / `mx_plan_add_ptx_kernel`）**、**插件动态 C++/CUDA 算子库加载（`mx_load_native_op_library` / `mx_register_custom_op`）**，以及纯 GPU Euler+CFG+ControlNet 热路径采样。
  - 纯托管 `.NET 8` BPE/HuggingFace 分词器、SafeTensors & GGUF v2/v3 解析器、128-bin Whisper log-Mel 频谱提取、零第三方依赖 PNG / WAV / RIFF-AVI 编解码器，以及有界 LRU GPU 句柄缓存与 `StageOnDemand` 分阶段显存管理器。
- **单卡 RTX 4090（24 GiB）端到端高性能**
  - **MOSS-Image 1024×1024 8 步 DMD**：冷态（含 CUDA Graph 编译）**`3.59 s`**，热态 **`~2.5 s`**，总常驻权重仅 **`10.42 GiB`**（`Qwen3.5-9B W4A8` + `42L Int8-ConvRot DiT` + `567 MiB DMD LoRA` + `FLUX.2 Small VAE`）。
  - **ACE-Music-V1-Flash**：完整插件承载的 Golden 对齐音乐生成流水线（FlashLM + 提示词/歌词编码器 + 24L DiT + `ab3` 采样器 + 48 kHz 立体声音频 VAE）。
  - **Z-Image（V6 / ControlNet Union / Nunchaku SVDQ INT4）**：Golden 对齐 `Qwen3-4B`（`cos > 0.999`）与 **真实 `FLUX.1 AE` 编码器 + 解码器（回环实测 `PSNR = 39.37 dB, cos = 0.999805`）**，纯 GPU Euler 循环与**零 D2H/H2D 纯 GPU ControlNet 残差注入（`mx_sampler_scale_bf16`）**，Nunchaku SVDQ INT4 r32 热态 **`203.9 ms/step`**。
  - **Qwen-Image 2.1**：纯 GPU Euler 采样 + **全 32 层位精确 Key-Padding Mask FlashAttention-2（`cos = 1.00000000, maxAbsDiff = 0.000`）** + 真实 3D mRoPE（`[16, 56, 56]`），`256×256` 2 步冷态端到端 **`19.11 s`**（DiT `8.04 s` + 64ch 16× TF32 VAE `1.46 s`）。
- **生产级 HTTP 服务、全双工多路复用 IPC 与 ComfyUI 兼容 API**
  - 独立 `MxEngine.Worker` 进程通过**全双工多路复用 NDJSON IPC** 通信，支持**协作式任务取消**（取消运行中任务时不杀进程、不丢失常驻显存、保持 Worker PID 不变）。
  - 多任务 FIFO 队列（`GET /api/v1/queue`、`POST /api/v1/queue/{id}/cancel`、`GET /api/v1/jobs/{id}`）、实时 **SSE（`GET /api/v1/events`）+ 标准 ComfyUI WebSocket（`GET /ws`）** 进度推送、真实 **ComfyUI HTTP API**（**按 Worker PID 缓存** `GET /object_info`、`POST /prompt`、**磁盘持久化** `GET /history`、`GET /queue`）、仅请求头 `--api-key` 认证（`401`）配合 **30 秒单次有效 CSPRNG 流票据（`POST /api/v1/auth/stream-ticket`）**（确保开启 `--api-key` 时浏览器 WebUI `/ws` 与 SSE 完全可用且不在 URL 中暴露密钥）、有界防泄漏按 IP 限流（`429`，可选 `--trust-proxy-headers`）、4 MiB 请求体上限（`413`）、可选 `--cors-origin` 以及 64 KiB `FileStream` HTTP `Range`（`206 Partial Content`）流式媒体传输。
- **真正可用于生产模型的 GPU 插件 SDK、官方 GPU 插件与商业级安全沙箱（`NodeBase` / `MxNodeBase`）**
  - 插件**仅需引用 `MxEngine.Nodes.Sdk`**（`AGENTS.md A-03`，已由官方 **`plugins/z-image`（`Flux1AePluginVaeHandle`，完整 FLUX.1 AE 编解码 `PSNR=30.58 dB, cos=0.99895`）**、官方 **`plugins/z-image-controlnet`（`ZImageControlNetPluginModel`，真实 2.88 GB 8-block BF16 DiT）** 以及外部 `MxEngine.GpuModelTestPlugin` 在 RTX 4090 实卡验证），通过 **`IGpuComputeService` + `IGpuPlanBuilder`** 完整支持 SafeTensors / **GGUF v2/v3** 权重加载、**一等 LoRA `WeightPatch` 低秩旁路（`LoadLoraPatch`、`AddLoraLinearBypass`）**、**HuggingFace/BPE 分词器**、**2D/3D/1D CNN/VAE/音频算子**、**3D mRoPE 与 KV-Cache GQA**、**社区量化（Q4_K_M / SVDQ INT4 / W4A8 / INT8）**、**显存预算查询与宿主 LRU 缓存主动回收（`GetVramStatus`、`RequestVramHeadroom`）**，以及按插件权限隔离的 `.ptx` / 原生算子执行。
  - **严格插件安全体系**：`IGpuComputeService` 彻底移除运行期 `dlopen`/PTX 注入入口（仅宿主内部 `IHostNativeExtensionLoader` 可加载）；`PluginLoader` 在加载前强制校验**整目录递归 SHA-256（`fileHashes`）**、**ECDSA/RSA-PSS 签名**、**权限白名单**、**离线商业许可令牌（`license.json`：过期时间、版本范围、机器指纹绑定、权益声明）**与**离线 CRL 吊销列表**（`--require-plugin-license`、`--trusted-license-keys`、`--revoked-plugin-keys`、`--revoked-license-ids`、`--machine-fingerprint`），全部由 Server 自动透传至 Worker。
  - **真实 GPU LoRA 低秩旁路（`WeightPatch`）**已覆盖 **MOSS-Image**、**Z-Image / NitroFusion2** 与 **Qwen-Image 2.1**（共享不可变基础权重，零显存冗余复制）。

---

## 系统分层架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  节点、服务与 WebUI 层 (.NET 8)                                   │
│     Server (+ WebUI, 队列, SSE, ComfyUI API) ──多路复用 IPC──▶       │
│     Worker (独立模型家族服务 + 有界 LRU 显存句柄池)                  │
│     Engine ─ Nodes.Sdk (NodeBase) ─ 内置节点 ─ 加固安全插件系统      │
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

> MxEngine 严格执行三级成熟度分级（详见 [`docs/audit/golden-acceptance-criteria.md`](docs/audit/golden-acceptance-criteria.md)、[`docs/audit/remediation-log-b3fb7df.md`](docs/audit/remediation-log-b3fb7df.md) 与 [`docs/audit/remediation-log-3f10044.md`](docs/audit/remediation-log-3f10044.md)）。仅完整打通真实端到端采样与解码链路的家族在「端到端可执行」列标记为**是**；`KernelVerifiedOnly` 家族返回诚实句柄（请求采样时明确抛出 `NotSupportedException`，绝不使用取模/硬编码占位逻辑），其 WebUI 节点标注为 `EXPERIMENTAL`。

| 模型家族 | 成熟度等级（`ModelMaturityLevel`） | 端到端可执行 | Worker 与插件形态 | 数值与功能验证范围 |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Tier 1：`ProductionGoldenAligned`** | **是** — 文生图、布局引导、图生图、编辑/深度 | 内置（`MossImageHostServices` + `Nodes.MossImage`） | PyTorch Golden 对齐（`FLUX.2 VAE cos=0.999608, PSNR=36.90 dB`）；`1024×1024` 8 步 DMD 实图生成验证通过（冷态 `3.59 s` / 热态 `~2.5 s`） |
| **ACE-Music-V1-Flash** | **Tier 1：`ProductionGoldenAligned`** | **是** — 检查点 → FlashLM → 条件编码 → `ab3` → 48 kHz 音频 VAE | 独立 `AceMusicHostService` + `plugins/ace-music/`（11 节点） | 分层 PyTorch Golden 对齐（分词器、贪心 LM logits、条件编码、24L DiT、`ab3` 轨迹、Worker IPC 产出 48 kHz 立体声 WAV/mp3） |
| **Z-Image（V6 / ControlNet / Nunchaku）** | **Tier 1：`ProductionGoldenAligned`** | **是** — Qwen3-4B → 34L DiT（Int8-ConvRot / SVDQ INT4）+ ControlNet Union → FLUX.1 AE | 独立 `ZImageHostService` + 3 插件（`z-image`、`z-image-controlnet`、`z-image-nunchaku`，10 节点） | Qwen3-4B（`cos > 0.999`）与 FLUX.1 AE（`cos > 0.9995, PSNR > 40 dB`）Golden 对齐；纯 GPU Euler 采样 + 真实 ControlNet Union 残差注入验证通过（与无引导输出 `RMSE=0.54439`） |
| **Qwen-Image 2.1** | **Tier 2：`RealWeightEndToEnd`** | **是** — Qwen3-VL-8B → 32L DiT（3D mRoPE、纯 GPU Euler）→ 64ch 16× TF32 VAE | 独立 `QwenImageHostService` + `plugins/qwen-image/`（5 节点） | 真实权重 `256×256` 完整端到端通过（冷态 `19.11 s`，DiT `8.04 s`，VAE `1.46 s`）；完整 diffusers Golden 夹具推进中 |
| **LongCat-Video-Avatar** | **Tier 3：`KernelVerifiedOnly`** | **否** — 采样抛出 `NotSupportedException` | `LongCatAvatarHostService` + `EXPERIMENTAL` WebUI 节点 | Whisper-Large-V3（32L）、UMT5-XXL（24L）、48L DiT 分块与 **完整 8× 空间上采样 15-ResBlock3d Wan 2.1 3D 因果 VAE（`4×16×16 → 4×128×128` RGB 耗时 `24.6 ms`）** 已在真实权重 GPU 验证；完整 3D RoPE/AdaLN 去噪与 4× 时间上采样待补齐 |
| **YuE2** | **Tier 3：`KernelVerifiedOnly`** | **否** — 采样抛出 `NotSupportedException` | `YuE2HostService`（暴露真实 1920× Oobleck 音频 VAE 与 SheetSage2）+ `plugins/yue2/` + `EXPERIMENTAL` WebUI 节点 | 真实 GPU 28L 音乐 DiT 前向、1920× Oobleck 1D Snake 音频 VAE（48 kHz 立体声 WAV）与 SheetSage2 BF16 已验证；自回归 ABC/歌词 LM 与完整流匹配调度器待补齐 |
| **MiniMax-H3-V8** | **Tier 3：`KernelVerifiedOnly`** | **否** — 采样抛出 `NotSupportedException` | 内置家族检测 + `EXPERIMENTAL` WebUI 节点 | Qwen3VL-32B GGUF `Q4_K_M`、FL2VA DiT（FlashSDPA）、SolVAE 24L、BigVGAN AudioVAE 真实权重核函数验证通过；音视频采样流水线待补齐 |

---

## 实测性能基线（NVIDIA RTX 4090, `sm_89`）

| 测试项 | 成熟度层级 | 分辨率 / 序列长度 | 常驻权重显存 | 实测耗时 / 指标 |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 文本编码器 | Tier 1（Golden） | `seq = 64` | `4.59 GiB` | `55.90 ms`（热态） |
| MOSS-Image 42 层 DiT (Int8-ConvRot) | Tier 1（Golden） | `1024×1024`（4128 tok） | `5.04 GiB` | `240.52 ms / step`（热态） |
| FLUX.2 Small VAE 解码器（TF32） | Tier 1（Golden） | `1024×1024` | `0.31 GiB` | `627.7 ms` 冷态 / `~200 ms` 热态 |
| **MOSS-Image 端到端 1024×1024 8 步 DMD** | **Tier 1（Golden）** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` 冷态 / `~2.5 s` 热态** |
| Z-Image：Nunchaku SVDQ INT4 r32（34L CUDA Graph） | Tier 1（Golden） | `512×512` | `3.36 GiB` | `203.9 ms / step`（热态） |
| Z-Image：ControlNet Union（8 块 BF16 + DiT 注入） | Tier 1（Golden） | `seq = 64` | `2.88 GiB` | 冷态 `8.60 s`（相对无引导 `RMSE=0.544`） |
| **Qwen-Image 2.1 端到端（3D mRoPE + 纯 GPU Euler）** | **Tier 2（E2E）** | **`256×256` 2 步** | **`16.3 GiB`** | **`19.11 s` 冷态（DiT `8.04 s`，VAE `1.46 s`）** |
| LongCat-Avatar：Whisper（32L）/ UMT5-XXL（24L） | Tier 3（Kernel） | `seq = 64` | `0.65 / 5.69 GiB` | `15.0 ms` / `11.2 ms` |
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
cmake --preset linux-release && cmake --build --preset linux-release --parallel
./native/build/linux-release/mxengine_native_smoke
./native/build/linux-release/mxengine_dit_block_test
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
可选安全参数：`--api-key <secret>`、`--cors-origin <origin>`、`--max-body-bytes <bytes>`、`--rate-limit-rpm <rpm>`；Worker 插件安全参数：`--require-plugin-hashes`、`--require-signed-plugins`、`--trusted-plugin-keys <path>`、`--allowed-plugin-permissions <csv>`。

浏览器打开 **`http://127.0.0.1:8188/`** 即可拖拽构建工作流、导入 ComfyUI/MxEngine `.json` 并查看实时 SSE 进度推送。

---

## 文档与治理

- [AGENTS.md](AGENTS.md) — 开发约束与架构规范（由 `tests/arch/MxEngine.Tests.Arch` 自动守卫）
- [docs/audit/remediation-log-2fc741f.md](docs/audit/remediation-log-2fc741f.md) — 12 项对抗性审计问题完整修复记录（`E01..E12`）
- [docs/audit/remediation-log-3f10044.md](docs/audit/remediation-log-3f10044.md) — 16 项对抗性审计问题完整修复记录（`D01..D16`）
- [docs/audit/remediation-log-b3fb7df.md](docs/audit/remediation-log-b3fb7df.md) — 20 项对抗性审计问题完整修复记录
- [docs/plugin-security-and-multiarch.md](docs/plugin-security-and-multiarch.md) — 插件隔离/商业许可安全模型与多架构 CUDA 验证矩阵
- [docs/audit/golden-acceptance-criteria.md](docs/audit/golden-acceptance-criteria.md) — 三级模型成熟度与 Golden 数值验收标准
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — 已核实的 MOSS-Image 模型规格（`V-01..V-15`）
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — 钉死的 SDK、CUDA 与编译器版本

## 许可证

Apache-2.0
