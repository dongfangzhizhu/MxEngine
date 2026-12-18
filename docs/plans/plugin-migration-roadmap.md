# MxEngine 插件化迁移路线图（Z-Image / Qwen-Image 2.1 / YuE2）

> **基线提交**：`56dd992`（`ComfyUI_ACE-Music-V1-Flash` 插件化端到端迁移完成，Windows + WSL2 Debian 12 双平台验证通过）
> **核心原则**：
> 1. **高性能优先**：复用 L0 手写 PTX FlashAttention-2 MMA、W8A8 Int8-ConvRot Tensor Core、GGUF `Q4_K_M` GPU 反量化、TF32 Tensor Core VAE、单 CUDA Graph 热路径零分配。
> 2. **高复用性与插件化架构**：核心引擎架构保持稳定，每个模型家族以 `plugins/<family>/` 独立插件交付（`plugin.json` + `IModelFamilyProvider` + `NodeBase` + `comfyMappings`），仅在多个家族共享底层能力时才沉淀到 L0/L1 共享层。
> 3. **端到端真实验证**：每完成一个功能项均需通过架构守卫 + 数值/端到端真实权重测试（禁用缺权重静默跳过，统一使用 `MXENGINE_REQUIRE_GPU_WEIGHTS=1`）+ Windows/WSL2 双平台验证后单独提交，最终推送远端。

---

## 1. ACE-Music-V1-Flash 迁移验证结论（已完成）

| 验证维度 | 平台 | 结果 | 关键实测 |
|---|---|---|---|
| `MxEngine.Tests.Arch` | Windows Release (RTX 4090) | **9 / 9 PASS** | 分层依赖、C-10 unsafe 隔离、A-38 `IModelFamily` 全通过 |
| ACE-Music Golden + E2E + Plugin | Windows Release (RTX 4090) | **43 / 43 PASS** | `GenerateScore` (41s, 真实 FlashLM YAML+ABC)、`PluginGraph_TextEncodeSampleDecodeSave_ProducesAudio` (12s, 7 节点插件图直出 48kHz 立体声 WAV)、Tokenizer/Prompt/Lyrics/DiT/FlashLM/AB3/VAE 全部 Golden 对齐 |
| `MxEngine.Tests.Arch` + ACE E2E | WSL2 Debian 12 Release (RTX 4090) | **9 / 9 + 11 / 11 PASS** | 跨平台构建与真实 GPU 端到端通过（1m29s） |
| 远端同步状态 | `origin/main` | **已同步** | 提交 `56dd992` 已位于 `origin/main` |

---

## 2. 共享底座能力沉淀（避免 5 个插件重复造轮子）

在开始逐项插件迁移前，先把 5 个项目共同依赖的高频能力沉淀到共享层（每个组件在多家族间直接复用）：

| 共享组件 | 所在层 | 复用模型家族 | 性能设计 |
|---|---|---|---|
| **Qwen3 / Qwen3-VL 通用文本编码器** | `MxEngine.Runtime` / 共享 TE 库 | `Z-Image-V6`、`Z-Image-Controlnet`、`Z-Image-Nunchaku`、`Qwen-Image-2.1` | 复用 `ConvRotPlanOps` + PTX FlashSDPA + RoPE + GGUF `Q4_K_M` GPU 反量化，支持单 CUDA Graph + `TokenLengthBucketer` LRU 缓存 |
| **FLUX AE (`ae.safetensors`) 通用图像 VAE** | 复用 `Flux2VaePlan` 共享实现 | `Z-Image-V6`、`Z-Image-Controlnet`、`Z-Image-Nunchaku` | TF32 Tensor Core `im2col + cuBLASLt` CUDA Graph |
| **GGUF `Q4_K_M` GPU GEMM 算子** | `native/` L0 + `ConvRotPlanOps` | `Z-Image-V6`、`Z-Image-Controlnet`、`Qwen-Image-2.1` | 权重量化态常驻显存，按块 GPU 反量化直喂 cuBLASLt，消除 CPU 往返 |
| **不可变 `WeightPatch` LoRA 旁路** | `MxEngine.Runtime` | `Z-Image-V6` (`nf2-dedistill-lora`)、`Qwen-Image-2.1` (7 个步数/换装 LoRA) | 不修改基础权重，支持多 LoRA 叠加与 LRU 显存释放 |
| **插件侧模型家族路由与采样分发** | `MxEngine.Nodes.Sdk` + `MxEngine.Worker` | 全部 5 个插件 | 插件通过 `IPluginContext.RegisterModelFamily(...)` 注册检测、加载与采样器，不再硬编码进 `MossImageHostServices` |

---

## 3. 逐项迁移任务规划（按复用收益最优排序）

### 任务 1：`ComfyUI_Z-Image-V6` → `plugins/z-image/`
- **本地权重（已确认在 `E:\baskup\ComfyUI_Z-Image-V6\ComfyUI\models`）**：
  - DiT：`nitrofusion2_int8_convrot_gptq.safetensors` (5.89 GB)、`nf2-Q4_K_M.gguf` (4.83 GB)
  - Text Encoder：`qwen_3_4b.safetensors` (7.67 GB)、`Qwen3-4B-Q4_K_M.gguf` (2.38 GB)
  - VAE：`ae.safetensors` (320 MB)
  - LoRA：`nf2-dedistill-lora.safetensors` (364 MB)
- **目标工作流**：`nitrofusion2_1step_quantized.json`、`nitrofusion2_2step_quantized.json`
- **功能拆分（每项独立测试通过后提交）**：
  1. `Z-Image` 规格核实文档 `docs/model-spec/z-image.md` + PyTorch Golden Fixture 导出
  2. 共享 `Qwen3-4B` Text Encoder（BF16 + GGUF `Q4_K_M`）与 Golden 对齐测试
  3. `ZImageDitPlan` 完整前向（含 30L Int8-ConvRot / GGUF `Q4_K_M`、RoPE、AdaLN、Patchify/Unpatchify、LoRA `WeightPatch`）与 Golden 对齐测试
  4. FLUX `ae.safetensors` VAE 接入 + `plugins/z-image/` 插件包（`plugin.json`、`comfyMappings`、Worker 端到端 1-step / 2-step 生成真实 PNG 测试）

### 任务 2：`ComfyUI_Z-Image-Controlnet` → `plugins/z-image-controlnet/`
- **目标工作流**：`Z Image Turbo Fun Controlnet Union.json`、`Z-Image-GGUF.json`
- **高复用设计**：100% 复用任务 1 的 `Z-Image` DiT、Qwen3-4B TE、FLUX AE 与 GGUF 引擎，仅以插件形式扩展：
  1. DiT 残差注入扩展点（`IControlNetResidualHook`）与 ControlNet Union 分支 Plan
  2. 图像预处理器节点（Canny / Depth / Lineart 等，零 Python 纯托管/CUDA 实现）
  3. `plugins/z-image-controlnet/` 插件清单、`comfyMappings` 与端到端条件生图测试
- **待确认**：`E:\baskup\ComfyUI_Z-Image-Controlnet\ComfyUI\models` 目录当前不存在，需确认 ControlNet Union 权重文件所在路径。

### 任务 3：`ComfyUI_Z-Image-Nunchaku` → `plugins/z-image-nunchaku/`
- **目标工作流**：`nunchaku-z-image-turbo.json`
- **高复用设计**：100% 复用任务 1 的 Qwen3-4B TE、FLUX AE、RoPE/AdaLN/FlashSDPA 与采样器，仅替换线性层量化后端：
  1. L0 CUDA `SVDQuant`（W4A4 / FP4 `qweight + wscales + proj_down/proj_up` 低秩分支）融合算子与单算子数值对齐测试
  2. `plugins/z-image-nunchaku/` Nunchaku DiT Loader Provider、`comfyMappings` 与端到端出图及性能对比测试
- **待确认**：`E:\baskup\ComfyUI_Z-Image-Nunchaku\ComfyUI\models` 目录当前不存在，需确认 Nunchaku SVDQuant 权重文件所在路径。

### 任务 4：`ComfyUI_Qwen-Image-2.1` → `plugins/qwen-image/`
- **本地权重（已确认在 `E:\baskup\ComfyUI_Qwen-Image-2.1\ComfyUI\models`）**：
  - DiT：`qwen_image_2.1_int8_convrot.safetensors` (6.92 GB)、`Qwen-Image-2.1-Q4.gguf` (5.68 GB)
  - Text/Vision Encoder：`qwen3vl_8b_int8_convrot.safetensors` (8.92 GB)
  - VAE：`qwen_image_2.1_vae_bf16.safetensors` (644 MB)
  - LoRA：2-step DMD2 / 5-step / 6-step / 8-step / `outfit-swap` 等 7 个 LoRA
- **目标工作流**：`image_qwen_image_2_1_t2i.json`、`image_qwen_image_2_1_image_edit.json`
- **功能拆分（每项独立测试通过后提交）**：
  1. `docs/model-spec/qwen-image-2.1.md` + Golden Fixture
  2. `Qwen3-VL-8B` Int8-ConvRot 编码器（复用 Qwen3 文本主干 + 视觉 Patch 编码支路，支持 T2I 与 Image Edit）
  3. `Qwen-Image 2.1` 32L 双流 MMDiT（Int8-ConvRot + Q4 GGUF + LoRA `WeightPatch`）与 `qwen_image_2.1_vae_bf16` VAE
  4. `plugins/qwen-image/` 插件包 + T2I 与 Image-Edit 双工作流端到端出图测试

### 任务 5：`ComfyUI_YuE2` → `plugins/yue2/`
- **本地权重（已确认在 `E:\baskup\ComfyUI_YuE2\ComfyUI\models`）**：
  - 主模型：`yue2_3b_int8_convrot.safetensors` (3.78 GB)
  - 音频转乐谱：`sheetsage2_bf16.safetensors` (1.32 GB)
- **目标工作流**：`yue2_full.json`、`yue2_full1.json`
- **高复用设计**：直接复用 `ACE-Music` 已验证的 `HuggingFaceTokenizer`、`FlashLmSession` KV-Cache/采样基础设施、`AudioPayload` 与 WAV/MP3/FLAC/Opus 音频编解码链路：
  1. `docs/model-spec/yue2.md` + Golden Fixture
  2. `SheetSage2` BF16 真实音频转 ABC 乐谱推理（彻底替换旧版硬编码 ABC 桩）
  3. `YuE2` 3B 28L Int8-ConvRot 音乐生成与音频解码完整管线
  4. `plugins/yue2/` 插件包、`comfyMappings` 与端到端真实音乐音频生成测试

---

## 4. 验收与提交规范

- 每个子功能完成并满足以下条件后执行一次原子提交：
  1. 0 编译警告（`TreatWarningsAsErrors=true`）
  2. `MxEngine.Tests.Arch` 100% 通过
  3. 对应功能的 Golden / 端到端真实权重测试通过（`MXENGINE_REQUIRE_GPU_WEIGHTS=1`）
  4. Windows + WSL2 Debian 12 双平台验证通过（C-22）
- 每个完整模型家族迁移完成后同步更新 `README.md`、`README_ZH.md` 成熟度矩阵并推送至 `origin/main`。

---

## 5. 完成记录（全部 5 项插件化迁移已验收通过并推送至 `origin/main`）

| 任务 | 独立插件目录 | 关键提交 | 实测结果（RTX 4090 Windows + WSL2 Debian 12） |
|---|---|---|---|
| **ACE-Music-V1-Flash 验收** | `plugins/ace-music/` | `56dd992` | Win Arch 9/9 + ACE 43/43 PASS；WSL2 Arch 9/9 + ACE 11/11 PASS |
| **1. `ComfyUI_Z-Image-V6`** | `plugins/z-image/` (5 节点) | `b7b4a97`、`2dbd22e`、`196972c` | Qwen3-4B Golden (`cos > 0.999`, 6s)、FLUX.1 AE Golden (`cos > 0.9995, PSNR > 40 dB`, 389ms)、34-block 512×512 端到端 PASS；Win/WSL2 9/9 + 21/21 PASS |
| **2. `ComfyUI_Qwen-Image-2.1`** | `plugins/qwen-image/` (5 节点) | `c2906b6` | 256×256 端到端（Qwen3-VL-8B Int8-ConvRot → 32L DiT → 64ch 16× TF32 VAE）33s PASS；Win 13/13 + WSL2 9/9 & 17/17 PASS |
| **3. `ComfyUI_YuE2`** | `plugins/yue2/` (3 节点) | `2903c1b` | 1.0s 48 kHz 立体声 WAV 端到端（28L Int8-ConvRot Music DiT → Oobleck 1D Snake Audio VAE → WAV 往返 + SheetSage2 BF16）2s PASS；WSL2 Arch 9/9 + 插件 PASS |
| **4. `ComfyUI_Z-Image-Controlnet`** | `plugins/z-image-controlnet/` (3 节点) | `bf62056` | 自动下载 2.88 GB `Z-Image-Turbo-Fun-Controlnet-Union.safetensors`；8-block BF16 ControlNet Union CUDA Graph (`2.46s, hintAbsMax=1.6172`) + 零 Python Canny 预处理器 PASS；Win + WSL2 Arch 9/9 PASS |
| **5. `ComfyUI_Z-Image-Nunchaku`** | `plugins/z-image-nunchaku/` (2 节点) | `78a1597` | 自动下载 3.36 GB `svdq-int4_r32-z-image-turbo.safetensors`；新增 L0 CUDA 算子 `mx_plan_add_svdq_int4_dequant_bf16`（Win/Linux 双平台编译）；34-block 512×512 SVDQ INT4 r32 CUDA Graph（`load=2.61s`, `compile+step1=0.61s`, **`cachedStep2=203.9ms`**）PASS；Win + WSL2 Arch 9/9 PASS |
