# MOSS-Image 模型规格（唯一真值登记册）

> 依据 `AGENTS.md` §3、§16.4 维护。
> 规则：禁止凭记忆或猜测填写；所有条目必须附真实来源（权重 key / 官方 Apache-2.0 参考实现 `OpenMOSS/MOSS-Image` 文件:行号）。

---

## V-01：Qwen3.5-9B 文本编码器结构

### V-01.architecture_summary
- 值：32 层混合架构（无 MoE），按 `3:1` 周期交替：每 4 层为 3 层 `linear_attn`（Gated DeltaNet）+ 1 层 `self_attn`（GQA）。
  - `linear_attn` 层索引：`0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22, 24,25,26, 28,29,30`（共 24 层）
  - `self_attn` 层索引：`3, 7, 11, 15, 19, 23, 27, 31`（共 8 层）
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` 权重 key `model.language_model.layers.{0..31}.{linear_attn,self_attn}.*`
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-01.dims
- 值：
  - `vocab_size = 248320`（`model.language_model.embed_tokens.weight: I8 [248320, 4096]`）
  - `hidden_size = 4096`（`input_layernorm.weight: BF16 [4096]`）
  - `mlp_intermediate_size = 12288`（SwiGLU：`gate_proj / up_proj / down_proj`）
  - `self_attn`：`head_dim = 256`（`q_norm.weight / k_norm.weight: BF16 [256]`），`q_proj` 输出 `8192`（16 query heads × 256 × 2，含输出门控），`k_proj / v_proj` 输出 `1024`（4 KV heads × 256），`o_proj` 输出 `4096`
  - `linear_attn`：`conv1d.weight: BF16 [8192, 1, 4]`，`A_log: F32 [32]`，`dt_bias: BF16 [32]`，`in_proj_a/b: BF16 [32, 4096]`，`in_proj_qkv` 输出 `8192`，`in_proj_z` 输出 `4096`，`norm.weight: F32 [128]`，`out_proj` 输出 `4096`
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` 权重 key 与 shape
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-01.norm_and_formula_details
- 值：
  - `input_layernorm`、`post_attention_layernorm`、`self_attn.q_norm`、`self_attn.k_norm`、`model.language_model.norm` 为零中心 RMSNorm：`y = x * rsqrt(mean(x^2) + 1e-6) * (1.0 + weight)`（从权重均值核实：`input_layernorm mean=0.0331`, `q_norm mean=0.3410`, `k_norm mean=0.3257`, `norm min=-0.2227`）。
  - `linear_attn.norm`（F32 `[128]`）为标准无偏移 RMSNorm：`y = rmsnorm(o) * weight * silu(z)`（从权重均值核实：`mean=0.8812, min=0.5332, max=0.9626`）。
  - `embed_tokens` 为 `I8 [248320, 4096]` + `weight_scale F32 [248320, 1]` + `convrot=true (groupsize=256)`（查表后做 `FWHT-256`）。
  - 文本编码仅需 `model.language_model.*`（4.59 GiB），可跳过 `model.visual.*`、`mtp.*`、`lm_head.*`（节省 ~2.5 GiB 显存）。
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` 权重统计与 `comfy_quant` 元数据
- 核实方式：读权重数值分布与元数据
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-02：文本条件提取方式

### V-02.conditioning_extraction
- 值：
  - 取 Qwen3.5-9B **最后一层隐状态**（`layer = "last"`, `lm_head = False`），维度 `[B, S, 4096]`。
  - `pad_token_id = 248044`，启用并返回二值 `attention_mask`（`1` 为有效 token，`0` 为 padding）。
  - DiT 前向中按样本逐条裁去 padding token（`context = encoder_hidden_states[i:i+1, mask[i].bool()]`），确保 padding 不参与文本 refiner 与联合注意力；要求每个样本至少 1 个有效 token。
  - 经 `text_embedder.proj`（`4096 -> 3072`）+ 2 层 `_TextBlock`（BF16，带 bias，使用文本段 RoPE）精炼后与图像 token 拼接。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/text_encoder.py:30-42`、`comfyui/moss-image/model.py:57-69, 213-222`
- 核实方式：读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-03：Tokenizer

### V-03.tokenizer
- 值：
  - 词表：Qwen3.5-9B BPE 词表，`vocab_size = 248320`，`pad_token_id = 248044`。
  - Chat template 确切格式：
    `"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"`
  - 最大长度：`4096` tokens，超出直接截断 `[:4096]`，禁用提示词权重语法（`disable_weights=True`）。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/text_encoder.py:17-23, 38`
- 核实方式：读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-04：DiT 超参与结构

### V-04.core_hyperparams
- 值：
  - `num_layers = 42`（单流，无双流/单流区分）
  - `hidden_size (dim) = 3072`
  - `num_heads = 24`，`head_dim = 128`
  - `ffn_dim = 8192`
  - `latent_channels = 128`（32 通道 latent 经 2×2 patchify）
  - `text_dim = 4096`，`freq_dim = 256`
  - Norm：全部使用 `RMSNorm(eps=1e-6)`（`norm1`, `norm2`, `q_norm`, `k_norm`, `final_norm_video`）。
  - 线性层：
    - 参考 bf16 定义中 `proj` 包含 `q, k, v, o, ffn_up_gate, ffn_down`（无 bias）；
    - 本地 `1111_hina_MOSSImage_R4_int8-convrot.safetensors` 将 `q, k, v` 融合为 `proj.qkv [9216, 3072]`，其余为 `proj.o [3072, 3072]`、`proj.ffn_up_gate [16384, 3072]`、`proj.ffn_down [3072, 8192]`。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/model.py:72-103, 144-181`；`1111_hina_MOSSImage_R4_int8-convrot.safetensors` 权重头
- 核实方式：读官方 Apache-2.0 参考代码 + 读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-04.ffn_activation_situ
- 值：
  - **不是 SwiGLU 也不是 GEGLU**，而是自定义激活函数 **`_situ(hidden, gate)`**：
    `situ(hidden, gate) = (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0))`
  - `ffn_up_gate` 输出按最后一维对半切分顺序为 **`(hidden, gate) = chunk(2, -1)`**（前半段为 `hidden`，后半段为 `gate`）。
  - `_TextBlock` 同样使用 `_situ(ffn_up(y), ffn_gate(y))`。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/model.py:8-9, 54, 102-103`
- 核实方式：读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-05：RoPE

### V-05.rope_params
- 值：
  - 4 轴坐标 `(r, f, h, w)`，`num_bands = head_dim // 8 = 16`，`base = 10000.0`。
  - 频率带在 CPU FP32 下构造：`exponent = arange(16, fp32) / 16`, `bands = 1.0 / (10000.0 ** exponent)`（对应权重中 `rope.bands : F32 [16]`）。
  - 序列拼接顺序：**`[image_tokens, text_tokens]`**（图像在前，文本在后）。
  - 图像坐标（共 `H * W` 个 token，按 `ij` meshgrid 展平）：`(0, text_length, h - (H - 1) / 2.0, w - (W - 1) / 2.0)`。
  - 文本坐标（共 `text_length` 个 token）：`(0, 0..text_length-1, 0, 0)`。
  - 相位：`phase = coords.unsqueeze(-1) * bands`，输出 `cat(sin(phase), cos(phase), dim=-2).flatten(-2)`（长度 `128 = 64 sin + 64 cos`）。
  - 旋转方式（**非交错，对半切分**）：`sin, cos = rope.chunk(2, -1)`，各自拼接成 128 维；`a, b = x.chunk(2, -1)`；`out = x * cos + cat(-b, a) * sin`。
  - `text_embedder` 使用 `rope[:, H * W:]`（仅文本段）。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/model.py:12-17, 106-134, 220-222`
- 核实方式：读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-06：Modulation 与 Timestep Embedding

### V-06.modulation
- 值：
  - 正弦时间步编码在 **FP64** 下计算（遵守 **N-02**，不可降级为 FP16/BF16）：
    `half = 128`, `freq = 10000 ** (-arange(128, fp64) / 128)`, `phase = t.double()[:, None] * freq`, `emb = cat(cos(phase), sin(phase), -1).float()`。
  - `time_embedding`：`Linear(256, 3072) -> SiLU -> Linear(3072, 3072)`，输出转 FP32 后再转权重 dtype 喂给调制层。
  - `shared_block_modulation`：`Linear(3072, 6 * 3072)`，重排为 `[B, 6, 3072]`，42 层共享，按序拆分为 `(shift_a, scale_a, gate_a, shift_f, scale_f, gate_f)`：
    - Attention 前：`y = norm1(x) * (1 + scale_a) + shift_a`，残差 `x = x + attn_out * gate_a`
    - FFN 前：`y = norm2(x) * (1 + scale_f) + shift_f`，残差 `x = x + ffn_out * gate_f`
  - `video_head_modulation`：`Linear(3072, 2 * 3072)`，重排为 `[B, 2, 3072]`：
    - 仅取图像段 `x[:, :H*W]`，经 `final_norm_video` 后执行 `x * (1 + head[:, 1]) + head[:, 0]`（`head[:,0]` 是 shift，`head[:,1]` 是 scale），再经 `final_linear_video` 输出 `[B, 128, H, W]`。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/model.py:93-103, 168-181, 200-211, 244-247`
- 核实方式：读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-07：CFG 与负分支跳过

### V-07.cfg
- 值：
  - 标准 CFG：`guidance_scale = 3.0`，负提示词为空字符串 `""`（仍套用 V-03 的 chat template）。
  - **第 22 层跳过负分支**：`uncond_skip_layers = [22]`（`single_layers = "22"`, `start_percent = 0`, `end_percent = 1`），即在无条件（negative）分支前向经过 `layers[22]` 时跳过该层计算（恒等直通 `x_out = x_in`），条件（positive）分支正常执行全部 42 层。
  - 按 **A-44**，CFG 与负分支跳过均通过 `IModelEvaluator` 装饰器实现。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/example_workflows/moss-image-api.json:50-65`、`README.md` Quickstart
- 核实方式：读官方仓库工作流与文档
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-08：VAE（FLUX.2 VAE / Small VAE）

### V-08.vae_layout_and_storage
- 值：
  - 编码器（`encoder.*`）与解码器（`decoder.*`）**存储在同一个 safetensors 文件中**（共 251 个 tensor）。
  - Latent 格式：`Flux2`（32 通道 VAE latent，经 2×2 patchify 为 128 通道供给 DiT；空间总下采样倍率 `16×`，故画布宽高必须为 `16` 的倍数）。
  - Patchify 归一化统计：`bn.running_mean: F32 [128]`、`bn.running_var: F32 [128]`、`bn.num_batches_tracked: I64 []`。
  - `flux2-vae_small.safetensors` 解码器通道 `96..384`（diffusers 命名）；`flux2-vae.safetensors` 解码器通道 `128..512`（LDM 命名）。
  - VAE 推理精度要求：**FP32**（`torch_dtype={"default": torch.bfloat16, "vae": torch.float32}`）。
- 来源：`flux2-vae_small.safetensors` / `flux2-vae.safetensors` 权重头；`OpenMOSS/MOSS-Image` `comfyui/moss-image/loaders.py:45`、`inference_runtime.py:34`、`gradio_presets.py:19`
- 核实方式：读权重头 + 读官方 Apache-2.0 参考代码
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-09：采样器与调度

### V-09.sampler
- 值：
  - 类型：Flow Matching（`ModelType.FLOW`, `multiplier = 1000`）。
  - 官方默认配置：`steps = 50`, `cfg = 3.0`, `shift = 5.0`（SD3 flow sigma shift：`sigma_shifted = shift * t / (1 + (shift - 1) * t)`）, `sampler = euler`, `scheduler = sgm_uniform`。
  - 本地 8 步加速 LoRA（`MOSS-Image-Base-8-steps-dmd.safetensors`）与 ER-SDE / Spectrum 细节：待黑盒运行本地 `ComfyUI_MOSS-Image-V3` 模板核实具体步数/cfg/shift。
- 来源：`OpenMOSS/MOSS-Image` `comfyui/moss-image/loaders.py:31, 44`、`comfyui/moss-image/example_workflows/moss-image-api.json:66-105`
- 核实方式：读官方 Apache-2.0 参考代码与工作流
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-10：量化格式元数据（Int8 ConvRot & W4A8 GPTQ）

### V-10.dit_int8_convrot
- 值：
  - 全局元数据：`quantization = "int8-convrot"`, `settings = "absmax/min-gemm256/ConvRot-gs256"`, `quantized_weight_count = 168`（42 层 × 4 个融合线性层：`proj.qkv`, `proj.o`, `proj.ffn_up_gate`, `proj.ffn_down`）。
  - 逐层元数据 tensor：`*.comfy_quant`（`U8 [72]` UTF-8 JSON）：
    `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`
  - 权重与缩放：`*.weight`（`I8 [out, in]`）、`*.weight_scale`（`F32 [out, 1]`）。
  - 非量化层（保持 `BF16`）：`text_embedder.*`、`video_embedder.*`、`time_embedding.*`、`shared_block_modulation.*`、`video_head_modulation.*`、`final_norm_video.*`、`final_linear_video.*`、所有 `norm1/norm2/q_norm/k_norm`。
  - 激活量化细节：输入激活按每 256 列做正交 Hadamard 旋转（`H_256 / sqrt(256)`）后量化为 int8（per-tensor 或 per-token 需通过黑盒对比/公开 ConvRot 文档进一步确认）。
- 来源：`1111_hina_MOSSImage_R4_int8-convrot.safetensors` `__metadata__` 与 `*.comfy_quant`
- 核实方式：读权重头与 U8 内容
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-10.qwen_w4a8_gptq
- 值：
  - `embed_tokens` 与 `lm_head`：`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`（`weight: I8`, `weight_scale: F32 [out, 1]`）。
  - Transformer 线性层（`in_proj_qkv/z`, `out_proj`, `q/k/v/o_proj`, `mlp.{gate,up,down}_proj`）：
    `{"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256}`
    伴随 tensor：`weight (I8 [out, in/2])`、`weight_codebook (F32 [16])`、`weight_s_channel (F32 [out])`、`weight_s_rel (F8_E4M3 [out, in/16])`。
  - 4-bit 解包高低半字节顺序与反量化公式待在 M2 前通过数值对拍核实。
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` `*.comfy_quant` 与 tensor shape/dtype
- 核实方式：读权重头与 U8 内容
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-11：布局提示 JSON 格式

### V-11.layout_json
- 值：
  - 顶层字段：`width`, `height`（16 的倍数，编译后省略）、`bbox_coord_space = "abs"`、`bbox_format = "xyxy"`、`summary`（`caption`, 可选 `meta[]`, `canvas ∈ {single, multi_panel, collage}`, `palette[]`）、扁平 `items[]`（每项含 `label ∈ {object, character, text}`, `caption`, `bbox: [x1, y1, x2, y2]`, `text` 仅 `label=="text"` 必填，支持 `\n` 换行）。
  - 编译为模型输入坐标：先对左/上取 floor、右/下取 ceil，再以画布中心为原点转为 **`yxyx`** 顺序 `[y1 - H/2, x1 - W/2, y2 - H/2, x2 - W/2]`。
- 来源：`OpenMOSS/MOSS-Image` `skills/moss-image-prompt-enhancer/references/layout.md:1-72`
- 核实方式：读官方仓库规范文档
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-12 ~ V-15：LoRA、深度、增强器、随机数

### V-12.lora_dmd_local_fact
- 值：本地 `MOSS-Image-Base-8-steps-dmd.safetensors` 为 F32 LoRA（rank = 128），key 格式为 `diffusion_model.layers.{i}.proj.{q,k,v,o,...}.lora_{down,up}.weight` + `.alpha`。注意 LoRA 中 `q/k/v` 是拆分的，而量化基础权重中 `proj.qkv` 是融合的，M5 `WeightPatch` 需支持切片叠加。
- 来源：`MOSS-Image-Base-8-steps-dmd.safetensors` 权重头
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-13.depth_control
- 值：待 M5 前核实。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

### V-14.prompt_enhancer
- 值：待 M5 前核实（参考 `OpenMOSS/MOSS-Image` `skills/moss-image-prompt-enhancer/SKILL.md`）。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

### V-15.rng_reference
- 值：官方参考实现默认在 **CPU** 上构造 PyTorch 随机数发生器 `torch.Generator("cpu").manual_seed(seed)` 生成初始标准正态噪声（`INoiseSource` 按 **A-42** 预留 CPU 逐位复现位，Phase 1 产品默认使用 GPU Philox，测试使用 `FixtureNoise`）。
- 来源：`OpenMOSS/MOSS-Image` `README.md` Quickstart
- 核实方式：读官方文档
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否
