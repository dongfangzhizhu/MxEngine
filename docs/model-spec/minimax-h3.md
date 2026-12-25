# Model Specification: MiniMax-H3-V8 (HyperFlow Flash INT8)

> **Status**: Verified from local `.safetensors` / `.gguf` headers & workflow JSONs (`D:\AI\convert\ComfyUINative\ComfyUI_MiniMax-H3-V8\ComfyUI\`).
> **License Compliance**: Per `AGENTS.md` C-14, no GPL-3.0 `ComfyUI/comfy/` source code was read.

---

## 1. Component Inventory & VRAM Budget (RTX 4090 24 GiB)

Total weights are `~33.1 GB` (`Qwen3VL-32B Q4_K_M` 14.58 GB + `DiT` 15.89–16.32 GB + `SolVAE` 1.99 GB + `AudioVAE` 0.61 GB), so execution uses **`StageOnDemand`** (`StageResidencyManager`):
1. **Stage 1 (Multimodal Text Conditioning)**: Load `qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf` (`14.58 GB`) via pure-.NET `GgufReader` + L0 `Q4_K_M` GPU dequantizer → encode prompt/image conditioning (`dim=5120`) → evict.
2. **Stage 2 (Joint Video + Audio Diffusion)**: Load `minimax_h3_fl2va_hyperflow_flash_int8_convrot.safetensors` (`15.89 GB`) or `minimax_h3_ref2va_hyperflow_flash_int8_convrot.safetensors` (`16.32 GB`) → 6-step `HyperFlowSigmas` Euler (`cfg=1.0`, no negative prompt) → outputs joint Video latent (`96`-dim patches) + Audio latent (`32`-dim patches) → evict DiT.
3. **Stage 3 (Joint Video + Audio Decode)**: Load `minimax_h3_sol_vae_int8_convrot.safetensors` (`1.99 GB`) + `minimax_h3_audio_vae_fp32.safetensors` (`0.61 GB`) → decode Video frames (`24 fps`) + Audio waveform → `CreateVideo(24 fps)` + `SaveVideo`.

---

## 2. Architecture Details (Verified from Tensor Headers)

### 2.1 FL2VA & Ref2VA Joint Video+Audio DiT
- **Hidden dim**: `5376` (`21 × 256`, exact multiple of 256 for ConvRot!), `56` attention heads (`head_dim=128`, `qkv_proj: I8 [21504, 5376]`, `out_proj: I8 [5376, 7168]`), SwiGLU/gated MLP (`fc1: I8 [28672, 5376]`, `fc2: I8 [5376, 14336]` — handled by unlimited-width `fwht256_quant_i8_wide_kernel`).
- **Dual-modality Patch Embedders**:
  - `video_patch_proj`: `F32 [5376, 96]` (24-ch SolVAE latent × 2×2 spatial patch = 96)
  - `audio_patch_proj`: `F32 [5376, 32]` (32-ch AudioVAE latent)
  - `condition_proj`: `BF16 [5376, 5120]` (projects Qwen3VL-32B hidden states)
- **Two-time HyperFlow Embedders**: `time_embedder` + `endpoint_time_embedder` (`256 → 5376 → 16`), embedded `hyperflow_sigmas: F32 [7]` (6 steps), `hyperflow_gate: F32 [1]`.
- **Transformer**: `token_refiner` (BF16) + 30 Int8-ConvRot main blocks (`blocks.0..29`, plus variant blocks up to index 46/48), `adaln_proj: BF16 [96768, 16]`.
- **Dual-modality Heads**: `final_layer.video_out: F32 [96, 5376]` & `final_layer.audio_out: F32 [32, 5376]`.

### 2.2 SolVAE Int8-ConvRot Transformer Video Decoder (`minimax_h3_sol_vae_int8_convrot.safetensors`)
- **24 Int8-ConvRot Transformer blocks** (`decoder.blocks.0..23`): `dim=2048`, `to_qkv: I8 [6144, 2048]`, `to_out: I8 [2048, 2048]`, `ff.w1: I8 [16384, 2048]`, `ff.w2: I8 [2048, 8192]`.
- `decoder.x_embedder: F16 [2048, 24]`, `decoder.proj_out: F16 [3072, 2048]` (`3 × 4 × 16 × 16 = 3072` RGB pixels per spatiotemporal token), `latents_mean/std: F16 [24]`.

### 2.3 BigVGAN FP32 Audio VAE (`minimax_h3_audio_vae_fp32.safetensors`)
- **917 FP32 tensors**: `dec_in_proj [2048, 32, 1]` → `decoder.conv_pre [1024, 2048, 7]` → `decoder.ups` + `decoder.resblocks` (Conv1d + BigVGAN Snake activation $x + \frac{1}{\alpha}\sin^2(\alpha x)$) → `decoder.conv_post [1, 8, 7]`, `latents_mean/std: F32 [32]`.

### 2.4 Qwen3VL-32B Text/Multimodal Encoder (`qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf`)
- GGUF v3 `Q4_K_M` quantized weights (`14.58 GB`), parsed by zero-dependency `MxEngine.Formats.GgufReader` and dequantized on GPU via ABI v0.10 `mx_plan_add_quantize(MX_QUANTIZE_DEQUANT_Q4_K_M)`.
