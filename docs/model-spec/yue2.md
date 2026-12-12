# Model Specification: YuE2 (Full-Song Music & ABC Generation)

> **Status**: Verified from local weights & workflows in `E:\baskup\ComfyUI_YuE2`.
> **License Compliance**: Per `AGENTS.md` C-14, no GPL-3.0 `ComfyUI/comfy/` source code was read.

---

## 1. Architecture Details (Verified from Tensor Headers)
- **YuE2 3B Unified Checkpoint (`yue2_3b_int8_convrot.safetensors`, 3.69 GB, 1,355 tensors)**:
  - `28` Int8-ConvRot layers (`model.diffusion_model.model.layers.0..27`)
  - `dim = 2048` (`8 × 256`), `16` query heads / `8` KV heads (GQA `head_dim = 128`, `qkv_proj: I8 [4096, 2048]`, `o_proj: I8 [2048, 2048]`)
  - SwiGLU MLP: `gate_up_proj: I8 [12288, 2048]`, `down_proj: I8 [2048, 6144]` (`24 × 256`)
  - Output head: `llm2vae: I8 [64, 2048]` (64-ch audio latent), `latent_pos_embed.pe: BF16 [24576, 2048]`
- **SheetSage2 (`sheetsage2_bf16.safetensors`, 1.29 GB, 1,040 BF16 tensors)**:
  - Audio-to-ABC musical transcription Transformer (`dim = 512`, `embed_positions [5122, 512]`).
- **Nodes**: `EmptyYuE2LatentAudio`, `YuE2GenerateABC`, `YuE2GenerateMusic`, `SheetSage2AudioToABC`, plus shared `LoadAudio` / `SaveAudio`.
