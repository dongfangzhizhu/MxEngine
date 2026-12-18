# Z-Image / NitroFusion2 Model Specification (Verified)

> **Verification Status**: Verified against official Apache-2.0 `diffusers` (`ZImageTransformer2DModel`, `ZImagePipeline`) and local `ComfyUI_Z-Image-V6` checkpoint headers.
> **Primary Weights (`E:\baskup\ComfyUI_Z-Image-V6\ComfyUI\models`)**:
> - DiT (Int8-ConvRot): `diffusion_models/nitrofusion2_int8_convrot_gptq.safetensors` (857 tensors, 5,889.2 MB)
> - DiT (GGUF): `unet/nf2-Q4_K_M.gguf` (453 tensors, 4,831.8 MB)
> - Text Encoder: `text_encoders/qwen_3_4b.safetensors` (398 tensors, BF16, 7,672.3 MB) / `Qwen3-4B-Q4_K_M.gguf` (2,381.6 MB)
> - VAE: `vae/ae.safetensors` (244 tensors, FP32, 319.8 MB)
> - LoRA: `loras/nf2-dedistill-lora.safetensors` (540 tensors, BF16 rank 64, 363.9 MB)

---

## 1. Text Encoder (`Qwen3-4B`)

- **Architecture**: Standard Qwen3 causal Transformer (`model.embed_tokens.weight` BF16 `[151936, 2560]`, 36 layers, `model.norm.weight` BF16 `[2560]`).
- **Hyperparameters** (verified from `qwen_3_4b.safetensors`):
  - `vocab_size = 151936`, `hidden_size = 2560`, `num_layers = 36`
  - `num_q_heads = 32` (`q_proj [4096, 2560]`), `num_kv_heads = 8` (`k_proj/v_proj [1024, 2560]`), `head_dim = 128`
  - `q_norm [128]`, `k_norm [128]` (per-head RMSNorm, `eps = 1e-6`)
  - `ffn_dim = 9728` (SwiGLU: `gate_proj`, `up_proj`, `down_proj`)
  - RoPE: `rope_theta = 1_000_000.0`, NeoX half-split convention
- **Prompt Formatting & Output Layer** (verified from `diffusers/pipelines/z_image/pipeline_z_image.py:213-246`):
  - Chat template: `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` (`add_generation_prompt=True, enable_thinking=True`)
  - Output tensor: `hidden_states[-2]` = **output of layer 34 (0-indexed)** without `model.norm` (layers `0..34`, 35 layers total).
  - Unpadded valid tokens `[seq_len, 2560]` are passed to DiT `cap_embedder`.

## 2. Diffusion Transformer (`ZImageTransformer2DModel` / NitroFusion2)

Verified from `diffusers/models/transformers/transformer_z_image.py:334-660` and `nitrofusion2_int8_convrot_gptq.safetensors`:

- **Dimensions**:
  - `in_channels = out_channels = 16`, `patch_size = 2`, `f_patch_size = 1` → patch dim `64`
  - `dim = 3840`, `n_heads = 30`, `n_kv_heads = 30`, `head_dim = 128`, `ffn_dim = 10240` (SwiGLU `w1/w2/w3`), `norm_eps = 1e-5`
  - `n_refiner_layers = 2` (`noise_refiner` with AdaLN modulation; `context_refiner` without modulation)
  - `n_layers = 30` (`layers.0..29` with AdaLN modulation)
  - `SEQ_MULTI_OF = 32` (both caption and image sequences padded to multiples of 32; padded slots overwritten with `cap_pad_token` / `x_pad_token`)
- **Timestep Embedding**:
  - Input `t_input = 1.0 - sigma`, scaled by `t_scale = 1000.0` → `t_scaled = (1.0 - sigma) * 1000.0`
  - Sinusoidal `dim = 256`, `max_period = 10000`, order `[cos, sin]`
  - `t_embedder.mlp`: `Linear(256 → 1024) → SiLU → Linear(1024 → 256)` → `adaln_input [256]`
- **3D mRoPE**:
  - `theta = 256.0`, `axes_dims = [32, 48, 48]`, `axes_lens = [1024, 512, 512]`
  - Caption positions: `(1..cap_len_padded, 0, 0)`
  - Image positions: `(cap_len_padded + 1, 0..H_tok-1, 0..W_tok-1)`, image pad slots at `(0, 0, 0)`
  - Interleaved complex pairs (`(x_2i, x_{2i+1}) * (cos, sin)`)
- **Block Forward (`ZImageTransformerBlock`)**:
  - When `modulation == true`:
    - `(scale_msa, gate_msa, scale_mlp, gate_mlp) = chunk4(adaLN_modulation.0(adaln_input))`
    - `gate_msa = tanh(gate_msa)`, `gate_mlp = tanh(gate_mlp)`
    - `scale_msa = 1 + scale_msa`, `scale_mlp = 1 + scale_mlp`
    - `attn_out = Attention(attention_norm1(x) * scale_msa, freqs_cis)` (QK RMSNorm eps=1e-5, bidirectional SDPA)
    - `x = x + gate_msa * attention_norm2(attn_out)`
    - `x = x + gate_mlp * ffn_norm2(w2(silu(w1(ffn_norm1(x) * scale_mlp)) * w3(ffn_norm1(x) * scale_mlp)))`
  - Unified sequence order: `[x_image_padded, cap_padded]` (image first, caption second).
- **FinalLayer**:
  - `scale = 1.0 + final_layer.adaLN_modulation.1(SiLU(adaln_input))`
  - `out = final_layer.linear(LayerNorm_no_affine(unified[:x_len], eps=1e-6) * scale)`
  - Slice `[:ori_x_len]` and unpatchify `(h w) (ph pw c) → (c, h*ph, w*pw)`.

## 3. Sampler (`AuraFlow` / Flow Matching)

- `ModelSamplingAuraFlow`: `sigma_shifted = shift * t / (1 + (shift - 1) * t)` with `shift = 3.0` (1-step) or `shift = 6.0` (2-step).
- Velocity sign (`pipeline_z_image.py:560`): `v_pred = -model_out`; Euler update `x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v_pred`.
- 2-step NitroFusion2 workflow uses `KSamplerAdvanced` (`steps=2, cfg=1, euler, simple`):
  - Step 1 (`start=0, end=1, add_noise=enable, return_leftover=enable`): `nf2-dedistill-lora` strength `0.5`
  - Step 2 (`start=1, end=2, add_noise=disable, return_leftover=disable`): `nf2-dedistill-lora` strength `0.0`

## 4. VAE (`ae.safetensors`, FLUX.1 AutoencoderKL)

- `latent_channels = 16`, spatial downsample `8×`, `scaling_factor = 0.3611`, `shift_factor = 0.1159`.
- Decode pre-scaling: `z = (latents / 0.3611f) + 0.1159f`.
- Decoder channel ladder: `conv_in(16→512)` → `mid(block_1, attn_1, block_2)` → `up.3(512, 3 resnets + upsample)` → `up.2(512, 3 resnets + upsample)` → `up.1(256, 3 resnets + upsample)` → `up.0(128, 3 resnets)` → `norm_out(128, 32 groups, SiLU)` → `conv_out(128→3)` → NHWC `[0, 1]` sRGB.
