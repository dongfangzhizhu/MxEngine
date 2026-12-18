# Model Specification: ACE-Music-V1-Flash

> **Status**: 已核实（权重头 + 官方实现语义）。阶段 3 实现以此文档为唯一数值规格来源。
> **核实来源**：
> - 权重：`ace_music_v1_flash_int8_convrot.safetensors`（safetensors 头与内嵌张量字节）；
> - 官方实现（按 **ADR-0005** 人类批准阅读）：`ComfyUI/comfy_extras/nodes_ace.py`、`comfy/ldm/ace/music_flash.py`、`music_flash_decoder.py`、`comfy/text_encoders/ace_music_flash.py`、`qwen35.py`、`llama.py`、`comfy/k_diffusion/sampling.py`、`samplers.py`、`model_sampling.py`、`model_base.py`、`supported_models.py`、`sd.py`、`latent_formats.py`、`ops.py`、`rmsnorm.py`、`tests-unit/comfy_test/ace_music_flash_test.py`。
> **License Compliance**：见 `docs/adr/0005-c14-deviation-ace-music.md`。仓库内实现为自有代码，不包含 GPL 源码；ComfyUI 仅用于开发期 golden 导出。

---

## 0. 全局常量与张量约定

| 常量 | 值 |
|---|---|
| `INSTRUCTION` | `"Generate audio semantic tokens based on the given conditions:"` |
| `MUSIC_START` | `248077` |
| `VOCAB`（LM 词表） | `MUSIC_START + 32768 = 280845` |
| `STOPS` | `(248044, 248046)` = `<|endoftext|>`, `<|im_end|>` |
| `THINK_END` | `248069` = `</think>` |
| `FRAMES_PER_SECOND` | `25`（latent 帧率；`seconds = audio_codes_len / 25`） |
| 音频采样率 | `48000` Hz；立体声 2 声道 |
| 每 latent 帧对应采样数 | `1920`（VAE 时域总倍率；`downscale_ratio_temporal=1920`） |
| latent 通道 | `128`（1D latent `[B, 128, T]`） |
| 计算精度 | LM/编码器/DiT：BF16 权重与激活，FP32 累加；VAE：FP32 权重与激活 |
| 量化格式 | 600 个线性层 `int8_tensorwise` + `convrot=true` + `convrot_groupsize=256`：权重 `I8 [out,in]`、`weight_scale F32 [out,1]`、`comfy_quant` JSON `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`；激活在线做逐行 FWHT-256 旋转后 per-token int8 量化，`I8×I8→I32` GEMM 后乘 `act_scale[r]*w_scale[c]`（与 MxEngine 现有 `FWHT256QuantI8 + GEMM I8 + DequantI32` 一致）。未量化张量为 BF16（VAE 全 F32，`silence_latents` F32）。 |
| 线性层 bias | DiT 的 `proj_in/proj_out/flow_head/t_embed.mlp.*/src_proj/target_proj/prompt_proj/lyric_proj` 有 bias；LM/编码器/DiT 注意力和 MLP 线性层 `qkv_bias=False` 无 bias；`hk_music_token_pair_proj` 无 bias。 |

---

## 1. 产物清单（已核实）

| 项 | 值 |
|---|---|
| 检查点文件 | `models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors`，6.92 GB |
| `__metadata__` | `modelspec.title="ACE Music v1 Flash – ConvRot INT8"`, `format="pt"` |
| 张量总数 | 2603（F32 683 / BF16 718 / I8 600 / U8 602） |
| 单文件多单元 | `model.diffusion_model.*`（DiT）、`text_encoders.lm.*`、`text_encoders.lyrics_encoder.*`、`text_encoders.prompt_encoder.*`、`vae.*`、两个内嵌 tokenizer 字节张量 → **组合检查点**（E-07） |

量化层分布：每个 24 层单元 = `mlp.{gate,up,down}_proj`（72）+ 18 个 `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`（54）+ 6 个 `self_attn.{q,k,v,o}_proj`（24）= 150；四个单元（DiT、LM、lyrics、prompt）合计 600。

---

## 2. Tokenizer（V-ACE-03，已核实）

两个内嵌张量都是 HuggingFace `tokenizers` v1.0 JSON（U8 字节）：

| 张量 | 字节数 | 词表 | 说明 |
|---|---|---|---|
| `text_encoders.ace_lm_tokenizer_json` | 26,084,173 | 248,044 base + 32,801 added = **280,845** | LM 自回归用（LM head 与 `lm.embed_tokens` 行数一致）；`ByteLevel` decoder `add_prefix_space=true` |
| `text_encoders.ace_dit_tokenizer_json` | 12,807,982 | 248,044 base + 26 added = **248,070** | prompt/lyrics 编码器用；decoder `add_prefix_space=false` |

- `normalizer={"type":"NFC"}`；`post_processor=ByteLevel(add_prefix_space=false)`；无 truncation/padding。
- pre_tokenizer 正则不同：LM 版字母类为 `\p{L}+`；DiT 版为 `[\p{L}\p{M}]+`（不可混用）。
- 编码调用语义：`tokenizer.encode(text, add_special_tokens=False).ids`（不加 BOS/EOS，不截断，由调用方截断）。
- 解码：`tokenizer.decode(ids, skip_special_tokens=False)`（保留特殊 token 字面量）。
- LM 词表特殊 token：`<|endoftext|>=248044`、`<|im_start|>=248045`、`<|im_end|>=248046`、`<think>=248068`、`</think>=248069`、`<|endoftext|>`…`<|32767|>` 等 32,801 个 added token（248,044..280,844）。

### 2.1 Chat 模板（`tokenize_with_weights`）

```
use_abc = use_abc or bool(abc.strip())
normalized = "\n".join(line.strip() for line in lyrics.splitlines())
if re.sub(r"\[[^\]]*\]", "", normalized).strip() == "": normalized = "[Instrumental]"
user = f"# Caption\n{text.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
chat = "<|im_start|>system\n# Instruction\n" + INSTRUCTION + "<|im_end|>\n"
     + "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + ("true" if use_abc else "false") + "<|im_end|>\n"
     + "<|im_start|>assistant\n"
```
`text` = caption 原文（不 strip 后再用于其他用途时注意：`text.strip()` 仅用于 user 段）。

---

## 3. FlashLM（`text_encoders.lm.*`，24 层 Qwen3.5-2B 变体 + 循环注入）

### 3.1 结构

`Qwen35Config`（ACE 变体：`vocab_size=280845`；默认 `hidden_size=2048, intermediate_size=6144, num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2, head_dim=256, partial_rotary_factor=0.25, linear_num_key_heads=16, linear_num_value_heads=16, linear_key_head_dim=128, linear_value_head_dim=128, conv_kernel_size=4, rms_norm_eps=1e-6, rope_theta=1e7, rms_norm_add=True, mlp_activation=silu, qkv_bias=False, final_norm=True, lm_head=False`）。

- `layer_types[i] = full_attention if (i+1) % 4 == 0 else linear_attention` → self_attn 在 **3,7,11,15,19,23**；其余 18 层为 GatedDeltaNet。
- `embed_tokens [280845, 2048]` BF16（无 scale）；`norm` = RMSNorm(2048, eps=1e-6, add=True)；
- FlashLM 额外张量：`projection [2048,2048]`（无 bias，BF16）、`initial_state [24576,2048]`（Embedding，BF16）、`scale [2048]` BF16、`decay [2048]` BF16。
- `initial_state` 行数 24576 = `capacity` 上限（`max_position_embeddings` 用于位置表）。

### 3.2 层定义（Qwen3.5）

**RMSNorm（`add=True`）**：`y = rms_norm(x, weight + 1.0, eps)`，即 `y = x * rsqrt(mean(x²)+eps) * (weight+1)`（FP32 规约，输出 dtype = 输入 dtype）。

**GatedAttention（full_attention 层）**：
- `q_proj [4096, 2048]`（输出 8 头 × (256 query + 256 gate)，按头交错：view `[B,S,8,512]`，前 256 为 q、后 256 为 gate）；`k_proj [512, 2048]`、`v_proj [512, 2048]`（2 KV 头 × 256）；`o_proj [2048, 2048]`。
- `q_norm`/`k_norm`：RMSNorm(head_dim=256, eps=1e-6, add=True)，作用在每头 256 维。
- **Partial RoPE**：仅前 `rotary_dim = 64` 维，split-half 形式。`inv_freq[j] = 1/θ^(2j/64)`，j=0..31，θ=1e7；对位置 p 旋转角 `φ_j = p * inv_freq[j]`；对 `(x[j], x[j+32])`：
  `x'[j] = x[j]·cos φ_j − x[j+32]·sin φ_j`；`x'[j+32] = x[j+32]·cos φ_j + x[j]·sin φ_j`。
- Attention：GQA（8 Q 头 : 2 KV 头，每 KV 头服务 4 个 Q 头），`scale = 1/sqrt(256)`，FP32 累加；LM 中 `seq>1` 时带因果掩码（`attention_mask` 上三角 `-inf`），`seq==1` 解码时看全前缀 KV。
- 输出门控：`output = attn_out * sigmoid(gate)`，随后 `o_proj`。
- KV cache：每层 `[1, 2, capacity, 256]` BF16（写 K/V 为 q_norm/k_norm 且应用 RoPE 之后的张量）。

**GatedDeltaNet（linear_attention 层）**：
- `key_dim = 16*128 = 2048`、`value_dim = 16*128 = 2048`、`conv_dim = 2048*2+2048 = 6144`。
- `in_proj_qkv [6144, 2048]`、`in_proj_z [2048, 2048]`、`in_proj_b [16, 2048]`、`in_proj_a [16, 2048]`、`out_proj [2048, 2048]`；`A_log [16]`、`dt_bias [16]`（BF16）；`conv1d.weight [6144, 1, 4]`（depthwise，groups=6144，padding=3，无 bias，因果）；`norm.weight [128]`（RMSNormGated，eps=1e-6，add=True）。
- 前向（对输入 `x [B,S,2048]`）：
  1. `proj = in_proj_qkv(x)` `[B,S,6144]`；`z = in_proj_z(x)`；`b = in_proj_b(x)`；`a = in_proj_a(x)`（均 BF16）。
  2. 因果 depthwise conv1d(k=4, pad=3) 于 `proj^T [B,6144,S]`，截前 S 列，SiLU → `mixed_qkv [B,S,6144]`；切分为 `query, key, value`（各 2048 → 16 头 × 128）。
  3. `g_decay = -exp(A_log.float())`；`dt_bias = dt_bias.float()`；`beta = sigmoid(b)`（BF16→FP32）；`g = g_decay * softplus(a.float() + dt_bias)`（FP32）。
  4. Gated Delta Rule（数学等价于 `torch_chunk_gated_delta_rule`，chunk=64；见 §3.3）。
  5. `core_out` 转回 BF16 → 每头 128 维做 `RMSNorm(add=True)` 再乘 `silu(z)`（`z` 按头 reshape）→ `out_proj`。
- **状态**：`conv_state [6144, 3]`（BF16，最近 3 个**卷积前**的 `proj` 列）；`recurrent_state [16, 128, 128]` FP32。

### 3.3 Gated Delta Rule（精确语义）

对每头（16 头）FP32 计算，输入 `q,k,v ∈ R^{S×128}`（由 BF16 转换而来）：
1. `q = F.normalize(q, dim=-1)`、`k = F.normalize(k, dim=-1)`（在 BF16 下归一化，再转 FP32）；`q *= 1/sqrt(128)`。
2. `v_beta = v * beta`、`k_beta = k * beta`。
3. 分块（chunk=64，尾部 pad 0）：`g = cumsum(g, dim=-1)`；`decay_mask[t,s] = exp(g[t]-g[s]) for t>=s else 0`；
   `attn = -((k_beta @ k^T) * decay_mask)`，严格上三角清零；前向代入 `for i in 1..63: attn[i,:i] += (attn[i,:i] ⊗ attn[:i,:i]).sum(-2)`；`attn += I`；
   `value = attn @ v_beta`；`k_cumdecay = attn @ (k_beta * exp(g))`。
4. 逐 chunk（初始 `state = 0` 或上一段状态）：
   `attn = (q_i @ k_i^T * decay_mask_i)` 上三角（对角=1 以上）清零；
   `v_prime = k_cumdecay_i @ state`；`v_new = value_i − v_prime`；
   `out_i = (q_i * exp(g_i)) @ state + attn @ v_new`；
   `state = state * exp(g_i[last]) + (k_i * exp(g_i[last]-g_i))^T @ v_new`。
5. 输出 `out`（BF16）。
> 数学等价于逐 token 递推（单 token 时退化为：`S = S*exp(g_t); delta = (v - S·k)*beta; S += k⊗delta; o = S·q`），MxEngine 预填充可用顺序 FP32 递推、解码用单步递推；对齐容差以 golden 实测为准。

### 3.4 循环访问与状态注入（`FlashLM.step` / `generate_stage`）

- **访问序列**：`layers = layers[:8] + layers[8:16] * loop_depth + layers[16:]`，共 `8 + 8*loop_depth + 8` 次访问（`loop_depth=2` → **32** 次）。每次访问有独立缓存（每访问一个自注意力层的 KV cache / 一个 DeltaNet 层的状态）。
- **注入点**：`core_starts = range(8, len(visits) - 8, 8)`（`loop_depth=2` → `[8, 16]`）。
- `positions = arange(capacity)`，`capacity = min(len(prefix) + limit, 24576)`；`initial = initial_state(positions)`（按位置查表，BF16，形状 `[1, L, 2048]`）。
- 在 `visit == 8`（首次）：
  ```
  write  = projection(x) * scale            # BF16 线性（无 bias）后乘 scale
  anchor = write.float()                    # [1,L,2048] FP32
  norm   = sum(anchor², dim=-1) + 1e-6      # [1,L,1] FP32
  ```
- 在每个 `visit ∈ core_starts`：
  ```
  first = (visit == 8)
  value = ((initial if first else x) * decay).float()   # BF16 乘法后转 FP32
  x = ((value - (value·anchor).sum(-1,keepdim) / norm * anchor).to(BF16) + write)
  ```
  `write/anchor/norm` 保持到 `core_starts[-1]`（visit=16）之后释放。
- 层执行：`layer(x, mask, freqs, attn, kv)` 原地写回 `x`：`h = attn(input_layernorm(x))`（linear 或 self_attn），`x = x + h`，`x = x + mlp(x, norm=post_attention_layernorm)`（SwiGLU：`down(silu(gate(x)) * up(x))`）。
- 最终：只对最后一个位置做 `norm`（RMSNorm add=True）得到 `head_input`。
- **Prefill 与 Decode 的差别**：prefill（`len(prefix)>1`）时全部位置一次前向，`mask` 为因果上三角 `-inf`，self_attn 用 `past_key_value.append(xk,xv)` 写入缓存；DeltaNet 用 `torch_chunk_gated_delta_rule(..., output_final_state=True)` 写入 `recurrent_state` 并保存 `conv_state`。decode（`length==1` 且已处理过前缀）时用 KV cache 追加与 DeltaNet 单步（conv 单步 + delta 单步）。
- `mask` 在 `length==1` 时为 `None`（全前缀可见）。

### 3.5 三阶段生成（`generate_stage`）

公共参数：`k, p, temperature, window, penalty = sampling`（`top_k, top_p, temperature, penalty_window, repetition_penalty`）；默认：
| stage | top_k | top_p | temperature | penalty_window | repetition_penalty |
|---|---|---|---|---|---|
| plan | 30 | 0.9 | 1.0 | 0 | 1.0 |
| abc | 30 | 0.9 | 0.7 | 100 | 1.005 |
| music | 100 | 0.95 | 1.0 | 50 | 1.2 |

- `k = k if k > 0 else VOCAB`；`p = p if p > 0 else 1.0`。
- `ids`（LM head 行选择）：music → `cat(STOPS, arange(248077, 280845))`（32770 行，`head = embed_tokens[ids]`）；abc → `embed_tokens[:248044]`（248044 行）；plan → 全表（280845 行）。logits 维数 = `len(ids)`。
- 每步：`logits = F.linear(head_input, head).flatten()`（`head_input` BF16 `[1,1,2048]`，`head` BF16；FP32 输出）。
- **重复惩罚**（仅当 `window>0 且 penalty != 1.0`）：
  `scales[c] = penalty^c if (penalty <= 1.0 or c*log2(penalty) < 128) else +inf`，c=0..window；
  对每个候选 token 计数 `cnt`（最近窗口内出现次数，窗口大小 `window = min(window, limit)`，初值全为 0）：
  `logits = where(logits < 0, logits * scales[cnt], logits / scales[cnt])`。
  生成 token `t` 后更新计数：行映射 `row = t - 248077 + 2`（若 `t >= 248077`）、`1`（若 `t == 248046`）、`0`（其他 STOPS）、否则 `t`（非 music 直接用 `t`）；用环形窗口槽位先减旧 token 计数再加新 token。
- **采样**（`temperature > 0`）：
  `probs = softmax(logits / temperature)`；对 `probs` 做稳定降序排序（stable）得 `values, order`；
  `keep = (cumsum(values)[:k] - values[:k]) < p * sum(values)`；
  `values_k = values[:k] * keep`；`distribution` 长度 VOCAB（0 初始化），将 `values_k / sum(values_k)` 散射到行 `rows = ids[order[:k]]`（music）或 `order[:k]`（其他）；
  用 `torch.multinomial(distribution, 1, generator=torch.Generator(device).manual_seed(seed))` 抽 1 个 token；若 `temperature == 0` 则 `argmax`。
- **停止检查**：每生成 8 个 token 或到 `limit` 时，按顺序检查新 token：
  - `token in STOPS` → 停止（该 token 不进入 history）；
  - history 记录 `token - 248077 + 2`（music）或 `token`（其他）；
  - plan：`token == THINK_END (248069)` → 停止；
  - abc：`"</abc>" in tokenizer.decode(history[-8:], skip_special_tokens=False)` → 停止；
- 返回：music → `[v - 2 for v in history]`（即 `t - 248077 ∈ [0, 32767]`）；其他 → `history`。
- `seed % 2^64`；`limit = min(limit, capacity - len(prefix))`；`len(prefix) >= capacity` 抛错。

### 3.6 `_plan` / `_abc` / `generate`（GenerateABC 节点）

- `duration_line = f"duration: {duration:.15g}"`。
- **plan 输入非空**：`body = plan.strip()` 去 `<think>`/`</think>` 后 strip；若匹配 `(?m)^duration:` 则整行替换为 `duration_line`，否则追加 `\n{duration_line}`；`plan = f"<think>\n{body}\n</think>"`；解析 YAML（必须为映射）。
- **plan 为空**（最多 5 次尝试 `attempt=0..4`，`seed = seed + attempt*1_000_003`）：
  1. `plan = lm.decode(generate_stage(chat, 1024, "plan", seed))`；
  2. 若 `plan.endswith("</think>")` 且（无 `(?m)^duration:.*$` 行 或 该行 != duration_line）：
     `boundary = 首个匹配 (?m)^duration:.*$ 的行 或 (?m)^(keyscale|language|timesignature):|</think>`；
     `partial = plan[:boundary.start] + duration_line + "\n"`；
     `plan = partial + lm.decode(generate_stage(chat + partial, 1024, "plan", seed))`；
  3. 若不以 `</think>` 结尾 → 视为失败重试；否则 YAML 解析；解析异常（`ValueError`/`YAMLError`）重试，第 5 次仍失败则抛出。
  - **YAML 纯标量折叠**：模型自由生成的 `caption` 常写成 `caption: <首行>` + 后续缩进两格的续行（PyYAML 视为多行纯标量）。解析器必须把同一折叠层级的续行用空格拼接、空行转为换行、更深缩进行保留换行，而不是把缩进行判为非法结构；否则长文本 plan 会被误判失败（见 `AceYamlTests.ParseMapping_FoldsWrappedCaptionLikePyYaml`）。
- **abc**：`prefix = chat + plan + "\n<abc>\n"`；`ids = generate_stage(prefix, limit, "abc", seed, sampling=abc)`；`score = dit_tokenizer? 否 → LM tokenizer.decode(ids, skip_special_tokens=False)`；若含 `"</abc>"` 取 `split("</abc>",1)[0]`；否则按 `^K:[^\n]*\n` 头与最后一个 `|` 截取完整小节：`score[:bar+1] + "\n"`（无头或无 `|` 则 `""`）。
- **GenerateABC 节点输出**：`ids = lm.encode(plan + "\n<abc>\n" + score + "</abc>", add_special_tokens=False).ids`；节点侧 `text = lm.decode(ids, skip_special_tokens=False).split("</think>\n<abc>\n", 1)`；`abc = text[1].removesuffix("</abc>")`，`plan = text[0].removeprefix("<think>").strip()`。

### 3.7 `encode_token_weights`（TextEncode 节点）

1. `plan, meta = _plan(...)`；`prefix = chat + plan`。
2. 若 `use_abc`：
   - `score = abc`；若 `score.strip()` 为空 → `score = _abc(plan, limit=8192)`（使用 abc 采样参数默认值）；
   - 若 `score` 非空：`prefix += "\n<abc>\n" + score + "</abc>"`；否则 `prefix = prefix.replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>")`。
3. `codes = generate_stage(prefix + "\n\n", limit=max(1, floor(duration*25)), "music", seed+1)`；为空则抛错。
4. `seconds = len(codes) / 25`。
5. 语言/标题：
   - `words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()`；
   - `language = str(meta.get("language") or "").split(",")[0].strip() if words else "zxx"`；若 `words` 且 `language.lower() in ("","unknown","und","zxx","none","null","n/a")` → `"en"`；
   - `caption = meta.get("caption")`；若不是 str 或 `strip().lower() in ("","n/a","none","null")` → 用输入 caption；
   - `meter = str(meta.get("timesignature") or "N/A").replace("time signature","").strip()`。
6. 文本：
   - `prompt = f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {meta.get('keyscale') or 'N/A'}\n- duration: {ceil(duration)} seconds\n<|endoftext|>\n"`
   - `lyric = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"`
7. 编码：`ids = dit_tokenizer.encode(text, add_special_tokens=False).ids`；prompt 截 `[:512]`、lyric 截 `[:2048]`；分别送入 `prompt_encoder` / `lyrics_encoder`（**无 padding、无 mask**，变长 batch=1），取 `[0]`（去掉 batch 维）→ `prompt [Lp,1024]`、`lyrics [Ll,1024]`（BF16，经过各自 final norm）。
8. 返回 `(prompt_hidden, None, {"lyrics": lyric_hidden, "audio_codes": codes[1,N]})`。

---

## 4. Prompt / Lyrics 编码器（`text_encoders.prompt_encoder.*` / `lyrics_encoder.*`）

- `Qwen35Config(hidden_size=1024, intermediate_size=3584)`，其余默认：24 层（self_attn 在 3,7,11,15,19,23），`num_attention_heads=8, num_key_value_heads=2, head_dim=256, partial_rotary_factor=0.25`（`inner_size=2048`），`linear_num_key_heads=16, linear_num_value_heads=16, linear_key_head_dim=128, linear_value_head_dim=128, conv_kernel_size=4`，`embed_tokens [248320, 1024]`，`norm [1024]`（add=True）。
- 张量形状：`linear_attn.in_proj_qkv [6144? 否：key_dim=2048? 注意 head_dim=128×16=2048 → conv_dim=6144? 不：`linear_key_head_dim=128`、16 头 → key_dim=2048, value_dim=2048, conv_dim=6144`；`in_proj_z [2048,1024]`、`out_proj [1024,2048]`、`conv1d.weight [6144,1,4]`、`in_proj_a/b [16,1024]`、`norm.weight [128]`；`self_attn.q_proj [4096,1024]`、`k/v_proj [512,1024]`、`o_proj [1024,2048]`；`mlp.gate/up_proj [3584,1024]`、`down_proj [1024,3584]`。
- 前向：完整序列（无因果？**有因果**：`Qwen35Transformer`/`Llama2_.forward` 在 `seq_len>1` 且无显式 mask 时构建因果上三角 mask `-inf`（`torch.finfo(dtype).min/4`）；self_attn 用因果掩码；DeltaNet 本身因果）。取最终 `norm(x)` 输出。
- 无 KV cache（`past_key_values=None`）。

---

## 5. DiT（`model.diffusion_model.*`，24 层混合）

### 5.1 张量（661）

| 张量 | dtype / shape |
|---|---|
| `target_proj.{weight,bias}` / `src_proj.{weight,bias}` | BF16 `[2048,128]` / `[2048]` |
| `proj_in.{weight,bias}` | BF16 `[2048,8192]` / `[2048]` |
| `proj_out.{weight,bias}` | BF16 `[2048,2048]` / `[2048]` |
| `flow_head.{weight,bias}` | BF16 `[128,2048]` / `[128]` |
| `prompt_proj` / `lyric_proj` `{weight,bias}` | BF16 `[2048,1024]` / `[2048]` |
| `t_embed.mlp.0.{weight,bias}` | BF16 `[2048,256]` / `[2048]`；`t_embed.mlp.1.{weight,bias}` `[2048,2048]` / `[2048]`（中间 SiLU） |
| `embeddings.time_embed.weight` | BF16 `[4096,2048]` |
| `embeddings.mask_embed.weight` | BF16 `[2,2048]` |
| `embeddings.hk_music_token_embed.weight` | BF16 `[32768,512]` |
| `embeddings.hk_music_token_pair_proj.weight` | BF16 `[2048,512]`（无 bias） |
| `vocal_ref_encoder.null_token` | BF16 `[1,1,2048]` |
| `silence_latents` | F32 `[1,10000,128]` |
| `layers.N.input_layernorm/post_attention_layernorm.weight` | BF16 `[2048]`（add=True） |
| `layers.N.linear_attn.*`（18 层） | 同 §3.2（hidden=2048，`in_proj_qkv [6144,2048]` I8 等；`in_proj_a/b [16,2048]` BF16；`A_log/dt_bias [16]` BF16；`conv1d.weight [6144,1,4]` BF16；`norm.weight [128]` BF16） |
| `layers.N.self_attn.*`（6 层） | 同 §3.2（`q_proj [4096,2048]`、`k/v_proj [512,2048]`、`o_proj [2048,2048]` I8；`q_norm/k_norm [256]` BF16） |
| `layers.N.refiner_key/refiner_value`（仅 N≥18 的 6 层） | BF16 `[16,2048]` |
| `layers.N.refiner_scale` | F32 标量 |
| `layers.N.mlp.{gate,up}_proj` | I8 `[6144,2048]`；`down_proj` I8 `[2048,6144]` |
| `final_norm.weight` | BF16 `[2048]`（add=True） |

### 5.2 `prepare(prompt, lyrics, codes, frames)`（BF16 输出）

- `pos = arange(frames + frames % 2)`（`T' = frames + frames%2`）。
- `source = silence_latents[0][pos % 10000]` → 转 BF16，形状 `[T',128]`。
- `marks = where(pos % 5 == 0, min(pos // 5 + 1, 4095), 0)`。
- `fixed = cat(src_proj(source), mask_embed((pos < frames).long()), time_embed(marks), dim=-1)` → `[T', 6144]`（`mask_embed` 索引 1 表示有效帧 `pos<frames`，0 表示补齐帧）。
- `music = hk_music_token_pair_proj(hk_music_token_embed(codes[0][pos.clamp_max(len(codes)-1)]))` → `[T', 2048]`。
- `text = cat(prompt_proj(prompt), lyric_proj(lyrics), null_token.expand(1,1,2048), dim=1)` → `[Lp+Ll+1, 2048]`。

### 5.3 `forward(x, timestep, context=text, fixed, music)`

输入：`x` BF16 `[1,128,frames]`（由 FP32 latent 转 BF16）；`timestep` FP32 标量张量 `[1]`。

1. `audio = x.transpose(1,2)` `[1,frames,128]`；若 `frames` 为奇数：追加一行 `silence_latents[0][frames % 10000]`（转 BF16）→ `[1,T',128]`。
2. `audio = proj_in(cat(target_proj(audio), fixed, dim=-1)) + music` → `[1,T',2048]`（`proj_in` 有 bias；`+ music` 逐元素 BF16）。
3. `time = t_embed.mlp(timestep_embedding(timestep, 256).to(BF16))` → `[1,2048]`。
   `timestep_embedding(t, dim=256, max_period=10000)`：`half=128`；`freqs[j]=exp(-ln(10000)*j/128)`；`args=t*freqs`；输出 `cat(cos(args), sin(args))`（FP32）。
4. `h = cat(context, time[:,None], audio, dim=1)` → `[1, L, 2048]`，`L = Lp+Ll+1+T'`；`audio_start = Lp+Ll+2`（0-based：context 占 0..Lp+Ll-1，time 占 Lp+Ll，audio 从 Lp+Ll+1 开始？注意 `audio_start = context.shape[1] + 1`，即 `Lp+Ll+1`；time 在 `context.shape[1]` 位置）。
5. `freqs = rotary_positions(L)`：位置 0..L-1 的 RoPE 表（64 维，θ=1e7，split-half，同 §3.2）。
6. 逐层 `i = 0..23`：`reverse = (i % 4 == 1)`（i=1,5,9,13,17,21）。
   - `i < 18`：`h = layer(h, freqs)[0]`；若 reverse：先 `h.flip(seq)` 再过层（freqs 仍按原位置顺序 0..L-1 使用），再 flip 回来。层为 `Qwen35TransformerBlock`：`h = attn(input_layernorm(x))`（self_attn 或 linear_attn），`x = x + h`，`x = x + mlp(x, norm=post_attention_layernorm)`。
     - **注意**：DiT 的 self_attn 层为**双向全注意力**（`attention_mask=None`，无因果掩码）。
     - linear_attn 层即 GatedDeltaNet 全序列前向（内部因果）。
   - `i >= 18`：`RefinerBlock`：
     ```
     h = input_layernorm(x)
     if linear_attention:
         scan = h.flip(seq) if reverse else h
         h = linear_attn(scan)                       # 完整 GatedDeltaNet（含 out_proj）
         q = silu(conv1d(in_proj_qkv(scan))[:, :key_dim])   # 即 mixed_qkv 的 query 部分 [S,2048] → view [S,16,128]
         if reverse: h, q = h.flip(seq), q.flip(seq)
         heads, width = 16, 128
     else: # full_attention (层 19, 23；reverse 恒为 False)
         h, q_rot = self_attn(h, freqs)              # q_rot = post-q_norm + post-rope 的 query [S,8,256]
         heads, width = 8, 256
     q_audio = q[audio_start:]                       # [S_audio, heads, width]
     K = refiner_key.view(16, heads, width)          # [16, heads, width]
     V = refiner_value.view(16, heads, width)
     update = attention(q_audio, K, V, heads, width, scale=1/sqrt(width))  # 对 16 个 slot 做全注意力，输出 [S_audio, 2048]
     h[audio_start:] += update * refiner_scale
     x = x + h
     x = x + mlp(x, norm=post_attention_layernorm)
     ```
     （`RefinerBlock` 的 `mlp` 与普通层相同。）
7. 输出：`out = flow_head(proj_out(final_norm(h[:, audio_start : audio_start+frames]))).transpose(1,2)` → `[1,128,frames]` BF16。`final_norm` 为 RMSNorm(add=True)；`proj_out`/`flow_head` 带 bias。
   （注意：只取原始 `frames` 个音频位置，丢弃奇数补齐位置。）

---

## 6. 采样（`ab3` + `simple`）

- `model_sampling`：`ModelSamplingDiscreteFlow`（`shift=1.0` 默认，`multiplier=1.0`（`sampling_settings={"multiplier":1.0}`），`noise_scale=1.0`）混合 `CONST`：`calculate_input(σ,x)=x`，`calculate_denoised(σ,model_out,x) = x - model_out*σ`，`timestep(σ)=σ*multiplier=σ`。
- `sigmas` 基础表：`σ_k = (k)/1000`，k=1..1000（`shift=1` 时 `time_snr_shift(1,t)=t`）。
- **simple 调度器**（`steps` 步）：`ss = 1000/steps`；`sigs = [base[-(1 + floor(x*ss))] for x in 0..steps-1] + [0.0]`。
  - `steps=15` → `[1.0, 0.934, 0.868, 0.8, 0.734, 0.668, 0.6, 0.534, 0.468, 0.4, 0.334, 0.268, 0.2, 0.134, 0.067, 0.0]`（精确值由公式浮点计算）。
- **噪声**：`prepare_noise` = `torch.randn(latent.shape, dtype=float32, generator=torch.manual_seed(seed), device="cpu")` 再转 latent dtype（FP32）。形状 `[1,128,frames]`。
- **初始 latent**：`torch.zeros((1,128,frames))`（`EmptyAceMusicFlashLatentAudio` 的 `seconds` 由编码器返回；`frames = max(1, round(seconds*25))`）。
- **`ab3`（`sample_ab3`）**：`times = sigmas`；`history=[]; nodes=[]`；对 `i = 0..len(times)-2`：
  - `t, end = times[i], times[i+1]`；若 `t == end` 跳过；
  - `denoised = model(x, t)`（`apply_model`：x BF16 → DiT → 输出 FP32 `calculate_denoised = x - out*σ`，x 为 FP32 latent）；
  - `d = (x - denoised) / t`；
  - `history = [d] + history[:2]`；`nodes = nodes[-2:] + [t]`；
  - 若 `len(nodes) == 1`：`mid = (t+end)/2`；`x_mid = x + (mid-t)*d`；`d_mid = (x_mid - model(x_mid, mid)) / mid`；`x = x + (end-t)*d_mid`；
  - 否则：`order = len(nodes)`（2 或 3）；`grid = nodes + [end]`；`coeffs[j] = ∫_{grid[i]}^{grid[i+1]} Π_{k≠j}(τ - grid[i-k])/(grid[i-j] - grid[i-k]) dτ`，`i = order-1`，j=0..order-1；`x = x + Σ_j coeffs[j] * history[j]`。
  - （官方用 scipy `quad(epsrel=1e-4)` 数值积分；MxEngine 用解析积分，差异 < 1e-4 相对。）
- **CFG**：工作流 `cfg=1`，条件分支只评估一次（负分支不评估）。`cfg != 1` 时 `denoised = uncond + cfg*(cond - uncond)`（`KSampler` 常规语义），ACE 负分支为全零 conditioning（`ConditioningZeroOut`）。

---

## 7. 音频 VAE 解码器（`vae.*`，76 张量，全 F32；仅解码）

### 7.1 模块

- `FoldedSnake(width, channelwise)`：`y = sin(x * alpha)^2 * inverse_beta + x`；`channelwise=True` 时 alpha/inverse_beta 形状 `(1,C,1)`（沿通道），否则 `(1,1,1,W)`（沿最后一维/频点）。
- `Bottleneck`：`act=FoldedSnake(128,True)`、`act2=FoldedSnake(8192,True)`、`conv1=Conv1d(128→8192, k=1)`、`conv2=Conv1d(8192→8192, k=1)`、`shortcut=Conv1d(128→8192, k=1)`；前向 `conv2(act2(conv1(act(x)))) + shortcut(x)`，`x [1,128,T]`。
- `SpectralBlock(cin, cout, bins, stride)`：
  - `kernel = (max(3, 2*s_h), max(3, 2*s_w))`，`padding = ((k_h-s_h)//2, (k_w-s_w)//2)`；
  - `act = FoldedSnake(bins)`（沿最后一维 W=bins）；
  - `conv1 = Conv2d(cin→cout, k=3, pad=1)`（stride 1）；
  - `transposed_conv = ConvTranspose2d(cout→cout, kernel, stride=stride, padding=padding)`；
  - `projection = Conv2d(cin→cout, k=1)`；
  - 前向：`shortcut = projection(x)`；若 `stride != (1,1)` 则 `shortcut = nearest_upsample(shortcut, scale=stride)`；`out = transposed_conv(act(conv1(act(x)))) + shortcut`。
  - 张量布局 `[1, C, H=时间帧, W=频点(bins)]`。
- `pre_split_block = SpectralBlock(1024, 2048, 8, (1,1))`。
- `decoder_stream`（7 块）：`(1024,1024,8,(2,2))`, `(1024,512,16,(2,2))`, `(512,512,32,(1,2))`, `(512,512,64,(1,2))`, `(512,256,128,(1,4))`, `(256,256,512,(1,2))`, `(256,128,1024,(1,2))`。
- `output_conv = Conv2d(128→2, k=7, pad=3)`。

### 7.2 `decode_chunk(z [1,128,f], hann_window(4096))`

1. `h = bottleneck_block(z)` `[1,8192,f]` → `reshape(1,1024,8,f).transpose(2,3)` → `[1,1024,f,8]`（H=f, W=8）。
2. `split = pre_split_block(h)` → `[1,2048,f,8]`；`chunk(2, dim=1)` 得两个 `[1,1024,f,8]`（分别对应左右声道）。
3. 对每个 channel：`out = output_conv(decoder_stream(channel))` → `[1,2,4f,2048]`；`real, imag = out.unbind(1)`；`spec = complex(real, imag).transpose(1,2)` → `[1,2048,4f]`；pad 频点维尾部 1 个 0 → `[1,2049,4f]`。
4. `audio = torch.istft(spec, n_fft=4096, hop_length=480, window=hann_window(4096, periodic=True), center=True, length=f*1920+240)[:, :f*1920]` → `[1, f*1920]`。
5. `torch.stack([audio_ch0, audio_ch1], dim=1)` → `[1,2,f*1920]`。

### 7.3 `decode(z [1,128,T])`

- `last = max(0, T - 128)`；`starts = [0, 96, 192, ... < last] + [last]`；`position = 0`；对每个 `start`：
  - `end = min(start + 128, T)`；`stable = end if start == last else end - 16`；
  - `audio = decode_chunk(z[:, :, start:end])`；
  - 取切片 `audio[:, :, (position - start)*1920 : (stable - start)*1920]` 拼接；`position = stable`。
- 输出波形长度 `T * 1920` 采样点（48 kHz 立体声）。

---

## 8. 工作流与节点事实（已核实，`audio_ace_music_flash.json`）

| 节点 | 关键参数 |
|---|---|
| `CheckpointLoaderSimple` | `ace_music_v1_flash_int8_convrot.safetensors` |
| `AceMusicFlashGenerateABC` | `duration=31, seed=7, max_abc_tokens=8192, plan_mode=generate, plan_temperature=1, plan_top_k=30, plan_top_p=0.9, plan_repetition_penalty=1, plan_penalty_window=0, abc_temperature=0.7, abc_top_k=30, abc_top_p=0.9, abc_repetition_penalty=1.005, abc_penalty_window=100, loop_depth=2` |
| `TextEncodeAceMusicFlash` | `duration=31, seed=7, use_abc=false, plan_mode=use supplied plan, plan="", abc="", music_temperature=1, music_top_k=100, music_top_p=0.95, music_repetition_penalty=1.2, music_penalty_window=50, abc_* 同上, loop_depth=2` |
| `EmptyAceMusicFlashLatentAudio` | `seconds` 来自编码器输出 `seconds`（31s 示例为 31），`batch_size=1` |
| `KSampler` | `seed=7, steps=15, cfg=1, sampler_name=ab3, scheduler=simple, denoise=1` |
| `SaveAudioAdvanced` | `filename_prefix=audio/ace_music_flash, format=mp3, quality=V0` |

- 模型 dtype 推断：`supported_inference_dtypes=[bf16, f32]`，4090 上为 BF16。
- `latent_format`：`AceMusicFlash`（128 通道、1D、`temporal_downscale_ratio=1920`）。
- VAE 检测签名：`"bottleneck_block.act.inverse_beta"` 且 `"pre_split_block.transposed_conv.weight"`；仅解码（encode 抛错）；`audio_sample_rate=48000, upscale_ratio=downscale_ratio=1920, output_channels=2`。

---

## 9. 核实清单（原 V-ACE-01..08）

| ID | 结论 | 位置 |
|---|---|---|
| V-ACE-01 | 已核实：chat 模板、plan/abc/music 三阶段、`loop_depth`（层访问序列 32 次，注入点 8/16）、停止条件、`initial_state/decay/scale/projection` 注入公式 | §2.1, §3.4, §3.5, §3.6 |
| V-ACE-02 | 已核实：三编码器融合（prompt/lyrics 1024 维 + null_token）、`use_abc`/`plan_mode` 分支、`seconds = codes_len/25`、conditioning 结构 | §3.7, §4, §5.2 |
| V-ACE-03 | 已核实：DiT `prepare`/`forward`/`RefinerBlock`、RoPE、双向注意力、奇数帧补齐、输出切片 | §5 |
| V-ACE-04 | 已核实：`ab3`（首步中点 + 2/3 阶线性多步解析积分）与 `simple` 调度器、`shift=1, multiplier=1`、`cfg=1` 单分支 | §6 |
| V-ACE-05 | 已核实：Bottleneck/SpectralBlock/FoldedSnake/ConvTranspose2d/iSTFT(4096,480,hann) 与 96 步长、128 帧块、16 帧重叠 | §7 |
| V-ACE-06 | 已核实：激活逐行 FWHT-256 旋转 + per-token int8；`weight_scale` 作用在旋转后的权重行（与现有 ConvRot 路径一致） | §0 |
| V-ACE-07 | 已核实：mp3 V0 → ffmpeg `-q:a 0`（已实现于 `DefaultMediaCodecService`）；flac/opus 走 ffmpeg | §8, `MediaCodecService.cs` |
| V-ACE-08 | 部分：LM 采样用 `torch.Generator(device).manual_seed(seed)` + `torch.multinomial`；DiT 噪声用 CPU `torch.manual_seed(seed)` + `torch.randn`。MxEngine 实现 torch 兼容 CPU MT19937+Box-Muller 以对齐噪声；LM multinomial 的 RNG 序列（CUDA Philox）不逐位复刻，greedy/温度 0 与 logits 可逐位对齐，采样阶段按分布统计对齐并在测试中记录 | §3.5, §6 |
