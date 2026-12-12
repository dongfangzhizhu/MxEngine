# Model Specification: LongCat-Video-Avatar 1.6

> **Status**: Verified from local `.safetensors` headers & workflow JSONs (`D:\AI\convert\ComfyUINative\ComfyUI_LongCat-Video-Avatar\ComfyUI\`).
> **License Compliance**: Per `AGENTS.md` C-14, no GPL-3.0 `ComfyUI/comfy/` source code was read.

---

## 1. Component Inventory & VRAM Budget (RTX 4090 24 GiB)

Total weights exceed 24 GiB (`~22.6 GB` weights + activations), so execution uses **`StageOnDemand`** (`StageResidencyManager`):
1. **Stage 1 (Conditioning)**: Load `UMT5-XXL` (`5.69 GB`) + `Whisper-Large-V3` (`0.65 GB`) → encode prompt + audio → evict both.
2. **Stage 2 (Diffusion)**: Load `LongCat-Avatar-1.6 DiT` (`15.97 GB`) + immutable `DMD`/`OPSD` LoRA `WeightPatch` (`rank=128`, `1.26 GB` each) → 2-stage `SplitSigmas(step=4)` Euler sampling (8 steps total, `cfg=1.0` with DMD) → evict DiT.
3. **Stage 3 (Decode)**: Load `Wan 2.1 VAE` (`0.25 GB`) → 3D Causal Conv3d decode → `CreateVideo(25 fps)` + `SaveVideo`.

| Component | File | Size | Quantization |
|---|---|---|---|
| **DiT** | `longcat-avatar-1.6_int8_convrot.safetensors` | 15.97 GB | Int8-ConvRot ($H_4^{\otimes 4}$, block=256, per-row FP32 scale) |
| **DMD LoRA** | `longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors` | 1.26 GB | BF16 rank-128 (480 linear targets) |
| **OPSD LoRA** | `longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors` | 1.26 GB | BF16 rank-128 (480 linear targets) |
| **Text Encoder** | `umt5_xxl_int8_convrot.safetensors` | 5.69 GB | Int8-ConvRot + F16 norms + embedded `spiece_model` (4.55 MB) |
| **Audio Encoder** | `whisper_large_v3_encoder_int8_convrot.safetensors` | 0.65 GB | Int8-ConvRot (`comfy_quant_v1`) + BF16 Conv1d & LayerNorm |
| **Video VAE** | `wan_2.1_vae.safetensors` | 0.25 GB | BF16 3D Causal Conv3d (16 latent channels, 4× temporal, 8× spatial) |

---

## 2. Architecture Details (Verified from Tensor Headers)

### 2.1 Whisper-Large-V3 Audio Encoder (`whisper_large_v3_encoder_int8_convrot.safetensors`)
- **Input**: 16 kHz mono audio → 128-bin log-Mel spectrogram (`n_fft=400`, `hop_length=160`, `n_mels=128`, max 30s = 3000 frames).
- **Frontend**:
  - `model.encoder.conv1`: `BF16 [1280, 128, 3]` (stride=1, pad=1) + GELU
  - `model.encoder.conv2`: `BF16 [1280, 1280, 3]` (stride=2, pad=1) + GELU → `[seq <= 1500, 1280]`
  - `+ model.encoder.embed_positions.weight`: `BF16 [1500, 1280]`
- **Encoder**: 32 layers (`0..31`), `dim=1280`, `heads=20`, `head_dim=64`, `ffn=5120` (GELU), LayerNorm (`self_attn_layer_norm`, `final_layer_norm`).
- **Linear projections**: `q_proj`, `k_proj` (no bias), `v_proj`, `out_proj`, `fc1`, `fc2` — all **Int8-ConvRot**.
- **Output norm**: `model.encoder.layer_norm` (`[1280]`).

### 2.2 UMT5-XXL Text Encoder (`umt5_xxl_int8_convrot.safetensors`)
- **Tokenizer**: Embedded SentencePiece model `spiece_model` (`U8 [4548313]`, `vocab_size=256384`).
- **Embedding**: `shared.weight: I8 [256384, 4096]` + `shared.weight_scale: F32 [256384, 1]` (Int8-ConvRot dequantized per token row).
- **Encoder**: 24 blocks (`encoder.block.0..23`), `dim=4096`, `heads=64`, `head_dim=64`, `ffn=10240` (GeGLU: `wi_0`, `wi_1`, `wo`).
- **Attention**: Pre-RMSNorm (`layer_norm.weight: F16 [4096]`), relative position bias `relative_attention_bias.weight: F16 [32, 64]` (32 buckets, 64 heads), all Q/K/V/O & FFN linears are **Int8-ConvRot**.
- **Final norm**: `encoder.final_layer_norm.weight: F16 [4096]`.

### 2.3 LongCat-Avatar-1.6 DiT (`longcat-avatar-1.6_int8_convrot.safetensors`)
- **Patchify**: `patch_embedding.weight: BF16 [4096, 16, 1, 2, 2]` (`C_in=16`, patch `(1, 2, 2)` → `dim=4096`).
- **Timestep**: `time_embedding.mlp.0 [512, 256]` → SiLU → `time_embedding.mlp.2 [512, 512]`.
- **Text Proj**: `text_embedding.0 [4096, 4096]` → GELU → `text_embedding.2 [4096, 4096]`.
- **Audio Proj (`multitalk_audio_proj`)**:
  - `proj1 [512, 32000]` (single frame window), `proj1_vf [512, 51200]` (multi-frame window) → `proj2 [512, 512]` → `proj3 [24576, 512]` (32 tokens × 768 dim) → `norm [768]`.
- **Transformer**: **48 blocks (`blocks.0..47`)**, `dim=4096`, `heads=32`, `head_dim=128`:
  - `modulation.1: I8 [24576, 512]` (6 × 4096 AdaLN params for self-attn + FFN)
  - `audio_modulation.1: I8 [12288, 512]` (3 × 4096 AdaLN params for audio cross-attn)
  - `self_attn`: QKV+O Int8-ConvRot + `norm_q/norm_k [128]` + 3D RoPE `(t, h, w)`
  - `cross_attn`: Text cross-attention QKV+O Int8-ConvRot + `norm_q/norm_k [128]` + `norm3`
  - `audio_cross_attn`: `q_linear [4096, 4096]`, `kv_linear [8192, 768]`, `proj [4096, 4096]` + `q_norm/k_norm [128]` + `norm_x` (supports single-speaker & two-speaker spatial masks)
  - `ffn`: SwiGLU `w1 [11008, 4096]`, `w3 [11008, 4096]`, `w2 [4096, 11008]` Int8-ConvRot
- **Head**: `head.modulation.1 [8192, 512]`, `head.head [64, 4096]` → unpatchify `(1, 2, 2)` → 16-ch video latent.
- **LoRA**: `DMD` & `OPSD` rank-128 BF16 patches on all 48 blocks (`self_attn`, `cross_attn`, `ffn`).

### 2.4 Wan 2.1 3D Causal VAE (`wan_2.1_vae.safetensors`)
- **Latent format**: 16 channels, temporal downsample `4×` (`T_out = 1 + 4 * (T_lat - 1)`), spatial downsample `8×`.
- **Decoder**: `conv2 [16, 16, 1, 1, 1]` → `decoder.conv1 [384, 16, 3, 3, 3]` → `middle` (2 × 3D ResBlock + 2D spatial self-attention) → `upsamples.0..14` (channel schedule `384 → 384 → 192 → 96`, with 2× spatial upsample at blocks 3, 7, 11 and 2× temporal `time_conv [768, 384, 3, 1, 1]` at blocks 3 & 7) → `decoder.head.0` (RMSNorm) → SiLU → `decoder.head.2 [3, 96, 3, 3, 3]`.
- **Encoder**: Mirror of decoder (`encoder.conv1 [96, 3, 3, 3, 3]` → downsamples → middle → `conv1 [32, 32, 1, 1, 1]` → mean 16 ch) for reference image conditioning (`LongCatAvatarToVideo`).

---

## 3. Workflow Parity (`single_speaker` & `two_speakers`)
- Default resolution: `768 × 512`, `125` frames (`25 fps`, 5 seconds), `overlap=17` frames for multi-chunk continuation (`ConcatenateVideo`).
- 2-stage sampling: `BasicScheduler("simple", steps=8)` → `SplitSigmas(4)`:
  - Stage 1 (high-noise, steps 0..4): Base DiT + DMD LoRA (`1.0`) + OPSD LoRA (`1.0`)
  - Stage 2 (low-noise, steps 4..8): Base DiT + DMD LoRA (`1.0`) + OPSD LoRA (`0.5`)
