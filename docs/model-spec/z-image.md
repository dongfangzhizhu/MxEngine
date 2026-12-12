# Model Specification: Z-Image Family (V6 + ControlNet + Nunchaku)

> **Status**: Verified from local weights & workflows in `E:\baskup\ComfyUI_Z-Image-V6`, `ComfyUI_Z-Image-Controlnet`, and `ComfyUI_Z-Image-Nunchaku`.
> **License Compliance**: Per `AGENTS.md` C-14, no GPL-3.0 `ComfyUI/comfy/` source code was read.

---

## 1. Architecture Details (Verified from Tensor Headers)
- **DiT (`nitrofusion2_int8_convrot_gptq.safetensors`, 5.75 GB / `nf2-Q4_K_M.gguf`, 4.72 GB / Nunchaku SVDQ)**:
  - `30` main Transformer layers (`layers.0..29`) + `context_refiner` + `noise_refiner`
  - `dim = 3840` (`15 × 256`), `30` heads (`head_dim = 128`)
  - `attention.qkv: I8 [11520, 3840]`, `attention.out: I8 [3840, 3840]`, QK RMSNorm `[128]`
  - `feed_forward`: SwiGLU `w1 [10240, 3840]`, `w3 [10240, 3840]`, `w2 [3840, 10240]` (all Int8-ConvRot)
  - `adaLN_modulation.0: I8 [15360, 256]`, `cap_embedder: BF16 [2560]` → `3840`
- **Text Encoder**: `Qwen3-4B` (`qwen_3_4b.safetensors` BF16 7.49 GB or `Qwen3-4B-Q4_K_M.gguf` 2.33 GB; 36 layers, `dim=2560`, FFN `9728`).
- **VAE**: `ae.safetensors` (`0.31 GB`, 16-ch FP32 2D VAE, 8× spatial downsample).
- **Variants Unified**:
  - **V6 / NitroFusion2**: 1-step & 2-step turbo sampling (`ModelSamplingAuraFlow`), optional `nf2-dedistill-lora` (`rank=64` BF16 `WeightPatch`).
  - **ControlNet**: `QwenImageDiffsynthControlnet` / `ModelPatchLoader` + `AIO_Preprocessor` (Depth / Pose / Canny conditioning).
  - **Nunchaku**: `NunchakuZImageDiTLoader` + `NunchakuZImageLoraLoader` (SVDQ INT4/FP4 + LoRA).
