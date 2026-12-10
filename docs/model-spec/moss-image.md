# MOSS-Image 模型规格（唯一真值登记册）

> 依据 `AGENTS.md` §3、§16.4 维护。
> 规则：禁止凭记忆或猜测填写；所有条目必须附真实来源（权重 key / 官方参考实现文件:行号）。
> 状态说明：本文件首批条目由本地 `.safetensors` 头部实测核实；其余条目待接入 OpenMOSS/MOSS-Image 官方参考实现后补齐。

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
  - `self_attn`：`head_dim = 256`（`q_norm.weight / k_norm.weight: BF16 [256]`），`q_proj` 输出 `8192`（16 query heads × 256 × 2，含输出门控，待对照官方代码确认精确拆分），`k_proj / v_proj` 输出 `1024`（4 KV heads × 256），`o_proj` 输出 `4096`
  - `linear_attn`：`conv1d.weight: BF16 [8192, 1, 4]`，`A_log: F32 [32]`，`dt_bias: BF16 [32]`，`in_proj_a/b: BF16 [32, 4096]`，`in_proj_qkv` 输出 `8192`，`in_proj_z` 输出 `4096`，`norm.weight: F32 [128]`，`out_proj` 输出 `4096`
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` 权重 key 与 shape
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-01.norm_and_formula_details
- 值：待从 OpenMOSS / HuggingFace Qwen3.5 官方参考实现核实（RMSNorm epsilon、`(1 + weight)` 偏移语义、Gated DeltaNet 精确递推公式、partial RoPE 维度）。
- 来源：待核实
- 核实方式：待读参考实现
- 核实人 / 日期：-
- 人工确认：否

---

## V-02：文本条件提取方式

### V-02.conditioning_extraction
- 值：待核实（取哪一层隐状态、padding 与 attention mask 语义）。
  - 已知接口维度：DiT 的 `text_embedder.proj.weight` 为 `BF16 [3072, 4096]`，确认输入维度为 Qwen3.5 的 `4096`，投影到 DiT 的 `3072` 后再经过 2 层 `text_embedder.blocks.{0,1}`。
- 来源：`1111_hina_MOSSImage_R4_int8-convrot.safetensors` (`text_embedder.*`)；其余待读官方参考实现
- 核实方式：读权重头（部分）
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-03：Tokenizer

### V-03.tokenizer
- 值：待核实（词表文件来源、特殊 token ID、chat template 格式、最大长度与截断策略；已知词表大小 `248320`）。
- 来源：待从官方参考实现 / tokenizer.json 核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

---

## V-04：DiT 超参与结构

### V-04.core_hyperparams
- 值：
  - `num_layers = 42`（`layers.0` ~ `layers.41`）
  - `hidden_size = 3072`（`norm1.weight / norm2.weight: BF16 [3072]`）
  - `head_dim = 128`（`q_norm.weight / k_norm.weight: BF16 [128]`）
  - `num_heads = 24`（`3072 / 128 = 24`）
  - 每层 4 个融合线性投影（量化）：
    - `proj.qkv`: `[9216, 3072]`（`3 * 3072`）
    - `proj.o`: `[3072, 3072]`
    - `proj.ffn_up_gate`: `[16384, 3072]`（`2 * 8192`）
    - `proj.ffn_down`: `[3072, 8192]`
  - `video_embedder.weight`: `BF16 [3072, 128]`，`video_embedder.bias`: `BF16 [3072]`（对应 32 通道 latent 经 `2x2` patchify 后的 `128` 通道）
  - `final_norm_video.weight`: `BF16 [3072]`，`final_linear_video.weight`: `BF16 [128, 3072]`
  - `text_embedder`: `proj [3072, 4096]` + 2 层 refiner (`text_embedder.blocks.{0,1}`，均保持 `BF16`，带 bias，FFN 为 `ffn_gate/ffn_up/ffn_down` 拆分形式)
- 来源：`1111_hina_MOSSImage_R4_int8-convrot.safetensors` 权重 key 与 shape
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

### V-04.activation_and_norm_details
- 值：待从 OpenMOSS 官方参考实现核实（`ffn_up_gate` 激活函数是 SwiGLU 还是 GEGLU、切分顺序是 `[up, gate]` 还是 `[gate, up]`、norm 类型与 epsilon）。
- 来源：待读官方参考实现
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

---

## V-05：RoPE

### V-05.rope_params
- 值：权重中包含 `rope.bands : F32 [16]`；各轴维度划分、theta 及文本/图像/布局位置编码规则待从官方参考实现核实。
- 来源：`1111_hina_MOSSImage_R4_int8-convrot.safetensors` (`rope.bands`)；其余待读官方参考实现
- 核实方式：读权重头（部分）
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-06：Modulation 与 Timestep Embedding

### V-06.modulation
- 值：
  - `time_embedding.0`: `[3072, 256]` + bias `[3072]`；`time_embedding.2`: `[3072, 3072]` + bias `[3072]`（256 维正弦时间步编码经 2 层 MLP 映射到 3072 维）
  - `shared_block_modulation`: `weight BF16 [18432, 3072]`, `bias BF16 [18432]`（`18432 = 6 * 3072`，42 层共享 AdaLN 调制参数，权重中无逐层 modulation 参数）
  - `video_head_modulation`: `weight BF16 [6144, 3072]`, `bias BF16 [6144]`（`6144 = 2 * 3072`，用于最终输出头）
  - 精确激活函数（SiLU）与 `(shift, scale, gate)` 顺序待从官方参考实现核实。
- 来源：`1111_hina_MOSSImage_R4_int8-convrot.safetensors` 权重 key 与 shape
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-07：CFG 与负分支跳过

### V-07.cfg
- 值：待从 OpenMOSS 官方参考实现核实（条件/无条件分支合并方式、“第 22 层跳过负分支”的精确语义）。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

---

## V-08：VAE（FLUX.2 VAE / Small VAE）

### V-08.vae_layout_and_storage
- 值：
  - 编码器（`encoder.*`）与解码器（`decoder.*`）**存储在同一个 safetensors 文件中**（共 251 个 tensor）。
  - Latent 通道数：`32`（`decoder.conv_in.weight: F32 [384, 32, 3, 3]`，`post_quant_conv.weight: F32 [32, 32, 1, 1]`，`quant_conv.weight: F32 [64, 64, 1, 1]`）。
  - Patchify 归一化统计：`bn.running_mean: F32 [128]`、`bn.running_var: F32 [128]`、`bn.num_batches_tracked: I64 []`（对应 `32 * 2 * 2 = 128` 通道的 2×2 patchified latent 标准化，与 DiT `video_embedder` 输入 128 维完全吻合）。
  - `flux2-vae_small.safetensors` 解码器通道范围 `96 .. 384`（diffusers 命名）；`flux2-vae.safetensors` 解码器通道范围 `128 .. 512`（LDM 命名）。
  - 精确下采样倍率、BN epsilon、tiling 策略待从参考实现核实。
- 来源：`flux2-vae_small.safetensors`、`flux2-vae.safetensors` 权重 key 与 shape
- 核实方式：读权重头
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-09：采样器与调度

### V-09.sampler
- 值：待核实（flow-matching 公式、shift、sigma 调度、ER-SDE、Spectrum，以及本地 `MOSS-Image-Base-8-steps-dmd.safetensors` 8 步 DMD LoRA 的推荐采样器配置）。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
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
  - 激活是否做同组 256 Hadamard 旋转及逐 token/逐 tensor 量化细节：待核实精确数学定义。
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
  - 精确解包（高/低 4-bit 顺序）与反量化公式待核实。
- 来源：`qwen3.5_9b_w4a8_gptq.safetensors` `*.comfy_quant` 与 tensor shape/dtype
- 核实方式：读权重头与 U8 内容
- 核实人 / 日期：Agent / 2026-12-10
- 人工确认：否

---

## V-11 ~ V-15：布局、编辑、深度、增强器、随机数

### V-11.layout_json
- 值：待核实（布局提示 JSON 格式与文字渲染框语义）。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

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
- 值：待 M5 前核实。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否

### V-15.rng_reference
- 值：待从 OpenMOSS 参考实现核实（CPU/GPU generator 类型）。
- 来源：待核实
- 核实方式：待核实
- 核实人 / 日期：-
- 人工确认：否
