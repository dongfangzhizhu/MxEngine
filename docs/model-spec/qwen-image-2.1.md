# Model Specification: Qwen-Image 2.1 (2.1 & 2.1-V4)

> **Status**: Verified from local weights & workflows in `E:\baskup\ComfyUI_Qwen-Image-2.1`.
> **License Compliance**: Per `AGENTS.md` C-14, no GPL-3.0 `ComfyUI/comfy/` source code was read.

---

## 1. Architecture Details (Verified from Tensor Headers)
- **DiT (`qwen_image_2.1_int8_convrot.safetensors`, 6.76 GB, 649 tensors)**:
  - `32` Transformer blocks (`transformer_blocks.0..31`)
  - `dim = 4096` (`16 × 256`), `32` heads (`head_dim = 128`)
  - Attention: `to_q`, `to_k`, `to_v`, `to_out.0` (`I8 [4096, 4096]` Int8-ConvRot) + `norm_q/norm_k: BF16 [128]`
  - MLP: `img_mlp.gate_up: I8 [24576, 4096]`, `img_mlp.out: I8 [4096, 12288]` (Int8-ConvRot via wide FWHT-256)
  - Patch embed/out: `img_in: BF16 [4096, 64]`, `proj_out: BF16 [64, 4096]`, `norm_out.linear: BF16 [4096, 4096]`
- **LoRAs Supported (Immutable `WeightPatch`, A-33)**:
  - `p_qwen_image_2.1_DMD2-2steps` (`rank=32`), `p_q_image_2.1_5_steps` / `6_steps` / `8_steps` (`rank=64`), `qwen-image-2.1-outfit-swap` (`rank=32`)
- **Nodes**: `TextEncodeQwenImage21` (T2I + Image Edit), `QwenImage21Cache`.
