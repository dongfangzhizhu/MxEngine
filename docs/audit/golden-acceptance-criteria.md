# Model Maturity Tiers & Golden Numerical Acceptance Criteria (Audit P3-03)

To eliminate ambiguity between smoke-tested kernels and production-ready inference pipelines, every model family in `MxEngine` MUST be assigned an explicit `ModelMaturityLevel` in `src/MxEngine.Worker/ModelFamilyRouting.cs` and satisfy the corresponding objective gates below before promotion.

---

## 1. Three-Tier Maturity Classification

| Tier | Enum Value (`ModelMaturityLevel`) | `EndToEndWorkflowExecutable` | WebUI Badge | Meaning |
|---|---|---|---|---|
| **Tier 1** | `ProductionGoldenAligned` | `true` | None (Production) | Full loader → encoder → pure-GPU sampler → decoder workflow runs end-to-end on real weights AND passes automated PyTorch reference golden numerical alignment tests. |
| **Tier 2** | `RealWeightEndToEnd` | `true` | None (End-to-End) | Full loader → encoder → pure-GPU sampler → decoder workflow executes end-to-end on real weights with finite, non-degenerate outputs (and real structural conditioning where applicable), while full step-by-step PyTorch diffusers golden fixture alignment is still tracked. |
| **Tier 3** | `KernelVerifiedOnly` | `false` | `EXPERIMENTAL` | Individual GPU kernel plans (e.g. DiT forward slice, encoders, or partial VAE stages) are verified on real weights, but full end-to-end sampling/decoding is NOT complete. Requesting diffusion sampling MUST throw `NotSupportedException` (zero synthetic/modulo placeholders, AGENTS.md C-18). |

---

## 2. Numerical Acceptance Thresholds

| Layer / Component | Precision | Required Metric | Pass Threshold | Reference Source |
|---|---|---|---|---|
| **L0 FP32 GEMM (`mxengine_native_smoke`)** | FP32 | Relative L2 Error | `<= 1.0e-5` | Double-precision CPU GEMM |
| **L0 BF16 Attention / Conv3d (`mxengine_native_smoke`)** | BF16 | Max Abs Error | `<= 2.0e-2` | FP32 CPU reference |
| **L0 Int8-ConvRot Linear / FlashAttention-2 (`mxengine_dit_block_test`)** | W8A8 / BF16 | Cosine Similarity | `>= 0.999` | FP32 CPU reference |
| **Text Encoder Hidden States (e.g. Qwen3.5-9B, Qwen3-4B)** | W4A8 / Int8 / BF16 | Cosine Similarity | `>= 0.995` (BF16: `>= 0.999`) | Official Apache-2.0 PyTorch `transformers` |
| **DiT Single-Step Velocity / Noise Prediction** | Int8-ConvRot / BF16 | Cosine Similarity | `>= 0.990` (BF16: `>= 0.998`) | Official Apache-2.0 PyTorch `diffusers` |
| **VAE Decoder / Encode→Decode Round-Trip** | TF32 / FP32 / BF16 | Cosine Similarity & PSNR | `cos >= 0.999`, `PSNR >= 35.0 dB` | Official Apache-2.0 VAE / input image |
| **ControlNet / Spatial Conditioning Injection** | BF16 + Int8/INT4 | Guided vs Unguided & A vs B RMSE | `RMSE(guided, unguided) > 1e-3` AND `RMSE(A, B) > 1e-4` | Real GPU sampling with fixed seed |
| **Audio VAE Waveform Decode (48 kHz Stereo)** | FP32 / BF16 | Cosine Similarity (golden) / Finite non-degenerate RMS | `cos >= 0.99` (Tier 1), finite & `RMS > 1e-4` | Official reference decoder |
| **Hot-Path Allocation & Sync (AGENTS.md C-09)** | All | Allocations during `mx_plan_run` & per-step D2H copies | `0` device allocs; `0` per-step CPU/GPU latent round-trips | `mx_ctx_mem_stats` + code review |

---

## 3. Current Family Assignments

| Model Family | Tier | Rationale |
|---|---|---|
| **MOSS-Image (V3)** | `ProductionGoldenAligned` | Golden-aligned Qwen3.5-9B, 42L Int8-ConvRot DiT, 8-step DMD LoRA, FLUX.2 Small VAE (`cos=0.999608`, `PSNR=36.90 dB`), pure-GPU sampling. |
| **ACE-Music-V1-Flash** | `ProductionGoldenAligned` | Golden-aligned tokenizers, FlashLM greedy logits, conditioning, 24L DiT, `ab3` trajectory, 48 kHz stereo audio VAE via plugin + Worker IPC. |
| **Z-Image (V6 / ControlNet / Nunchaku)** | `ProductionGoldenAligned` | Golden-aligned Qwen3-4B (`cos > 0.999`) & FLUX.1 AE (`cos > 0.9995`, `PSNR > 40 dB`), pure-GPU Euler sampling, verified ControlNet Union residual injection (`RMSE=0.544`). |
| **Qwen-Image 2.1** | `RealWeightEndToEnd` | Full E2E Qwen3-VL-8B + 32L DiT (pure-GPU Euler, `txtLen` bucketing, 3D mRoPE `[16, 56, 56]`) + 64ch 16× TF32 VAE on real weights; full diffusers golden fixture tracked for Tier 1 promotion. |
| **LongCat-Video-Avatar** | `KernelVerifiedOnly` | Real GPU kernels verified for Whisper-Large-V3, UMT5-XXL, 48L DiT slice, and Wan 2.1 channel projection; full 3D RoPE/AdaLN denoising & 8×/4× Wan 2.1 spatiotemporal upsampling required before E2E promotion. |
| **YuE2** | `KernelVerifiedOnly` | Real GPU Oobleck 1D Snake Audio VAE (1920×, 48 kHz stereo), SheetSage2 BF16 encoder, and 28L Music DiT forward verified; autoregressive ABC/lyrics LM & full flow-matching scheduler required before E2E promotion. |
| **MiniMax-H3-V8** | `KernelVerifiedOnly` | Real GPU GGUF `Q4_K_M`, FL2VA DiT (FlashSDPA), SolVAE 24L, BigVGAN AudioVAE kernels verified; full audiovisual sampling pipeline required before E2E promotion. |
