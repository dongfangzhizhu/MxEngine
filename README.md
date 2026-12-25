# MxEngine

**English** | [简体中文](README_ZH.md)

A **zero-Python**, native **.NET 8 LTS + C++/CUDA** inference engine and visual node workflow studio.

- **5 Production Real-Weight End-to-End Model Families**: **MOSS-Image (V3)**, **ACE-Music-V1-Flash**, **Z-Image (V6 / ControlNet / Nunchaku)**, **Qwen-Image 2.1**, and **Stable Diffusion 1.5 *(Zero-Core-Code Plugin)*** — complete text/audio conditioning, GPU-resident diffusion sampling, and VAE decoding verified on real weights (with **Z-Image**, **Qwen-Image 2.1**, and **SD 1.5** 100% plugin-owned under `plugins/`). Plus an external **SDXL Plugin Preview (`plugins/sdxl/`)** verified on synthetic weights (full real-weight Dual-CLIP BPE & AutoencoderKL PyTorch golden alignment pending real SDXL checkpoints).
- **Experimental Scaffolding Quarantined Outside Production**: Incomplete `KernelVerifiedOnly` prototypes (**LongCat-Video-Avatar**, **MiniMax-H3-V8**, **YuE2**) are quarantined in `experimental/` and `plugins-experimental/` — excluded from `src/`, default Worker CLI, and the WebUI production palette.
- **Cross-Platform Offline Deployment**: **Windows & Linux** (`sm_80;86;89;90` multi-arch builds verified; runtime tuned and verified on **NVIDIA RTX 4090 / `sm_89`**).

---

## Highlights

- **100% Zero-Python Runtime (C++/CUDA L0 + .NET 8 L1/L2)**
  - Custom C++/CUDA L0 core (`mxengine_native`, C ABI v0.10 — 11 typed op families + `mx_quant_scheme_desc`) with FlashAttention-2 MMA BF16 kernels (**dynamic GPU key-padding mask `mx_plan_add_attention(MX_ATTENTION_SDPA_MASKED)`**), unlimited-width W8A8 INT8 Tensor Core ConvRot ($H_4^{\otimes 4}$), **native Ada/Hopper `CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` FP8 Tensor Core GEMM (`320.5 TFLOPS` on RTX 4090) + NVIDIA CUTLASS 3.6.0 CuTe Tensor Core MMA (`cute::SM80_16x8x16_F32BF16BF16F32_TN` + `cute::SM80_CP_ASYNC_CACHEGLOBAL` double-buffered SMEM) fused W8A16 Blockwise 128×128 FP8 (`110.2 TFLOPS` / Small-M 4-way Warp Split-K `0.087 ms` for `16×4096×4096`) & fused W4A16 AWQ/GPTQ INT4 GEMM (`108.7–117.9 TFLOPS`, zero BF16 weight scratch)**, **community GGUF `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, BitsAndBytes `NF4`, & SVDQuant INT4 CUDA kernels**, **Multi-GPU collective communication (`mx_comm`: dynamic Linux NCCL + CUDA P2P `cudaMemcpyPeerAsync` / `AllReduceF32` + zero-host-block CUDA Cross-Stream Events `mx_event_*`, wired into Z-Image & SD 1.5 Multi-GPU CFG Parallel with symmetric LoRA mirroring)**, **zero-copy `mmap` + dual-stream double-buffered pinned ring buffer async H2D offload (`mx_ctx_prefetch_h2d_async` + `mx_ctx_compute_wait_h2d`)**, **CUDA IPC cross-process GPU sharing**, **statically-linked audited `libsodium 1.0.20` (ISC, zero external DLLs / zero DLL hijacking) RFC-8032 Ed25519 + RFC-8439 ChaCha20-Poly1305-IETF + hardware AES-NI AES-256-GCM encrypted `.mxenc` weight streaming straight to pinned staging → VRAM → `sodium_memzero()`**, TF32 Tensor Core `im2col + cuBLASLt` VAE Conv2d, **cuBLASLt BF16 Tensor Core `im2col` 3D Causal Conv3d + Wan 2.1 2× causal temporal unshuffle**, 4-warp KV-tiled online-softmax Cross-Attention, Conv1d, BigVGAN/Oobleck Snake activations, **CUDA Driver API PTX module execution**, and **dynamic plugin C++/CUDA op libraries**.
  - Pure-managed `.NET 8` BPE/HuggingFace tokenizers, SafeTensors, GGUF v2/v3, and **`.mxenc` encrypted weight containers**, **Declarative `MxGraph` v1 JSON Graph IR + 49-op 1:1 `IGpuPlanBuilder`-parity CUDA Graph Compiler (`MxGraphPlanCompiler`) + dev-only real `torch.export.export()` / ONNX exporter (`tools/export_mxgraph.py`)**, `DiffusionMath` SSOT library in `MxEngine.Nodes.Sdk`, 128-bin Whisper log-Mel spectrogram, zero-dependency PNG / WAV / RIFF-AVI codecs, and true-LRU `BoundedLruGpuCache` & `StageOnDemand` VRAM managers.
- **Proven Zero-Core-Code End-to-End Plugin Architecture (`NodeBase` / `MxNodeBase`, Declarative `MxGraph` v1, Single Source of Truth)**
  - Plugins referencing **ONLY `MxEngine.Nodes.Sdk`** (`AGENTS.md A-03`) implement complete generative pipelines with **zero lines in `src/MxEngine.Models.*`**:
    - **Complete Zero-Core-Code SD 1.5 Text-to-Image Plugin (`plugins/sd15-vae/`)**: Full **Declarative `MxGraph` CLIP ViT-L/14** (strict BPE vocab validation, `(word:1.2)`/`((word))`/`[word]` emphasis weighting, `>77`-token multi-chunk encoding, 12L causal Transformer compiled from `sd15_clip_vit_l14.mxgraph.json`) + **Declarative `MxGraph` UNet2DConditionModel** (all 22 ResBlocks + 16 SpatialTransformers emitted from `sd15_resblock.mxgraph.json` & `sd15_spatial_transformer.mxgraph.json`, single-file Civitai/A1111 `.safetensors` key mapper & `sd15.checkpoint_loader`, Diffusers + Kohya `lora_unet_*` LoRA bypass, `IControlNetHintProvider`, `BatchSize > 1`, Event-synchronized Multi-GPU CFG Parallel with LoRA mirroring, DDIM/Euler) + **AutoencoderKL** (`36.97 dB` PSNR) — generates real **512×512 PNG images (`735 KB`)** on RTX 4090 with **0 lines in `src/MxEngine.Models.*` or `src/MxEngine.Worker/`**.
    - **Single Source of Truth (`H05` CI-enforced)**: Official plugins (`plugins/z-image` with declarative `z_image_dit_block.mxgraph.json`, `plugins/z-image-controlnet`, `plugins/z-image-nunchaku`, `plugins/qwen-image`, `plugins/sd15-vae`) are the sole production implementations (duplicate core Plans removed; `QwenImage21PluginVaeHandle` verified at `49.14 dB` PSNR); experimental `yue2` quarantined in `plugins-experimental/yue2/`.
- **Two-Tier Zero-Trust Single-CUDA-Context Plugin Security Sandbox, Static `libsodium` Crypto & Commercial `.mxenc` Weights**
  - **Tier A (In-Process `AssemblyLoadContext`)**: Per-plugin permission-scoped `IGpuComputeService` proxy, host-only `IHostNativeExtensionLoader`, whole-directory recursive SHA-256 (`fileHashes`), **100% audited static `libsodium 1.0.20` RFC-8032 Ed25519 + OS-backed .NET BCL ECDSA P-256/P-384 & RSA-PSS (zero hand-rolled crypto, zero external OpenSSL DLL dependency)**, `PluginLoadOptions.DefaultProduction(...)` secure-by-default preset, offline commercial licensing (`license.json`), production `.mxenc` encrypted weight streaming (`LoadSafeTensors` / `LoadEncryptedSafeTensors`), and offline CRL revocation.
  - **Tier B (Control-Plane / Data-Plane Out-of-Process Child Isolation)**: `IsolatedPluginProcess` runs plugins in a dedicated child OS PID with scrubbed environment secrets and **ZERO child CUDA Contexts (`has_local_cuda_context = false`)** — forwarding batched `IGpuPlanBuilder` compilations, full LoRA layer-key sync (`ILoraCapableModelHandle`), and weight loads over stdio reverse-RPC + **RAM-backed Shared Memory IPC** onto the Host's **SINGLE CUDA Context & Global VRAM Arbiter** protected by **`SandboxResourceQuota`** (canonical + symlink-resolved `AllowedAssetRoots` path-traversal defense, per-plugin VRAM byte cap, and live buffer/plan/store handle caps) with leak-free cleanup on child dispose/crash. *(Note: kernel-level OS confinement such as Linux seccomp/Landlock and Windows AppContainer/Job Object is planned on top of this process boundary for untrusted third-party managed code.)*
- **Production HTTP Server, Hardened Stateless `HttpOnly` Cookie Auth & ComfyUI Compatibility**
  - Isolated `MxEngine.Worker` supervised over **full-duplex multiplexed NDJSON IPC** with **cooperative job cancellation**.
  - Multi-job FIFO queue, real-time **SSE (`GET /api/v1/events`) + standard ComfyUI WebSocket (`GET /ws`)**, authentic **ComfyUI HTTP API**, header-only `--api-key` auth (`401`) with **restart-surviving stateless HMAC-SHA256 `HttpOnly; SameSite=Strict` session cookies**, **trusted reverse-proxy `X-Forwarded-Proto: https` & `--cookie-secure=auto|always|never` (`--trusted-proxies`)**, **dedicated per-IP sliding-window brute-force limiter + exponential backoff (`429 Retry-After`) on `POST /api/v1/auth/session`**, **30s single-use CSPRNG stream tickets**, built-in WebUI Auth modal, bounded per-IP rate limiting, 4 MiB body guard, and HTTP `Range` (`206`) media streaming.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  Node, Server & WebUI Layer (.NET 8)                              │
│     Server (+ WebUI Auth Modal, Queue, SSE, ComfyUI API) ──IPC──▶    │
│     Worker (Family Services + Per-Node DI Scoping + LRU VRAM Pools)  │
│     Engine ─ Nodes.Sdk (NodeBase) ─ Built-in Nodes ─ Two-Tier Plugins│
├──────────────────────────────────────────────────────────────────────┤
│ L1  Model & Runtime Layer (.NET 8)                                   │
│     Frozen Core Models.{MossImage, AceMusic} ─ Formats ─ Runtime     │
│     (All new & migrated models live in plugins/ via MxGraph v1)      │
├──────────────────────────────────────────────────────────────────────┤
│     MxEngine.Interop (only project allowing unsafe P/Invoke)         │
├──────────────────────────────────────────────────────────────────────┤
│ L0  Native C++/CUDA Core (C ABI v0.10, mxengine_native)               │
│     3-Pool Allocator ─ CUDA Graph Plan + Custom Op Registry ─ Kernels│
└──────────────────────────────────────────────────────────────────────┘
```

---

## Model Maturity Matrix

> MxEngine strictly enforces an honest production maturity contract ([`docs/audit/golden-acceptance-criteria.md`](docs/audit/golden-acceptance-criteria.md)). Every model family included in the production build and WebUI below is **100% end-to-end executable** (zero `KernelVerifiedOnly` stubs in `src/`). Incomplete experimental prototypes (**LongCat-Video-Avatar**, **MiniMax-H3-V8**, **YuE2**) are quarantined under `experimental/` and `plugins-experimental/` outside the default build and CLI.

### Production Real-Weight End-to-End Model Families (5)

| Model Family | Maturity Tier (`ModelMaturityLevel`) | E2E Executable | Host / Plugin Surface | Numerical & Functional Verification |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — T2I, layout-guided, img2img, edit/depth | Built-in (`MossImageHostServices` + `Nodes.MossImage`) | PyTorch golden-aligned (`FLUX.2 VAE cos=0.999608, PSNR=36.90 dB`); `1024×1024` 8-step DMD verified (`3.59 s` cold / `~2.5 s` warm) |
| **ACE-Music-V1-Flash** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — checkpoint → FlashLM → conditioning → `ab3`/`euler`/`heun`/`dpmpp_2m` (`simple`/`normal`/`sgm_uniform`/`beta`, `denoise`, `batch_size >= 1`) → 48 kHz Audio VAE | Standalone `AceMusicHostService` + `plugins/ace-music/` (11 nodes, GPU SDK Audio VAE) | Per-module PyTorch golden alignment (tokenizers, greedy LM logits, conditioning, 24L DiT, `ab3` trajectory, 48 kHz stereo WAV/mp3 via Worker IPC) |
| **Z-Image (V6 / ControlNet / Nunchaku)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — Qwen3-4B → 34L declarative `MxGraph` DiT (Int8-ConvRot / SVDQ INT4, `denoise`, progress) + zero-copy ControlNet Union → FLUX.1 AE | **100% Plugin-Owned (`src/MxEngine.Models.ZImage` deleted)**: `plugins/z-image` (`<= 200 LOC` C# + `z_image_dit.mxgraph.json`), `plugins/z-image-controlnet`, `plugins/z-image-nunchaku` | Golden-aligned Qwen3-4B (`cos > 0.999`) & FLUX.1 AE (`cos=0.999805, PSNR=39.37 dB`); full 10B+ multi-component SDK-only E2E pipeline verified on RTX 4090 (`RMSE=0.54439` ControlNet residual impact) |
| **Qwen-Image 2.1** | **Tier 2: `RealWeightEndToEnd`** | **Yes** — Qwen3-VL-8B → 32L declarative `MxGraph` DiT (3D mRoPE, masked FA2, pure-GPU Euler) → 64ch 16× TF32 VAE (**Encode + Decode**) | **100% Plugin-Owned (`src/MxEngine.Models.QwenImage` deleted)**: `plugins/qwen-image/` (`<= 200 LOC` C# + `qwen_image_21_dit.mxgraph.json` + GPU SDK VAE) | Full `256×256` real-weight E2E (`19.11 s` cold, `DiT 8.04 s`, `VAE 1.46 s`), bit-exact masked FA2 (`cos=1.00000000, maxAbsDiff=0.000`), verified `128×128 → [64, 8, 8] → 128×128` VAE Encode+Decode |
| **Stable Diffusion 1.5 *(Zero-Core-Code Plugin)*** | **Tier 2: `RealWeightEndToEnd`** | **Yes** — full Text→CLIP→declarative `MxGraph` UNet2D GPU-resident CFG→AutoencoderKL PNG (`0` lines in `src/MxEngine.Models.*`) | **Pure External Plugin**: `plugins/sd15-vae/` (`<= 200 LOC` UNet C# + `sd15_unet2d.mxgraph.json`, `sd15_clip_vit_l14.mxgraph.json`, `AutoencoderKL`, `.mxenc` encrypted weights) | Full `512×512` 12-step CFG=7.5 T2I PNG verified on RTX 4090 (`7.11 s` cold; VAE `PSNR = 36.49 dB, cos = 0.999619`; native tiled transpose + broadcast kernels + unified single-graph CUDA capture) |

> **External Plugin Preview (`plugins/sdxl/`)**: Declarative SDXL UNet2D + LoRA + ADM hook (all ADM logic isolated inside the plugin) is verified on synthetic GPU weights; full real-weight Dual-CLIP (12L CLIP-L + 32L OpenCLIP-bigG with BPE) and 14-ResBlock AutoencoderKL PyTorch golden verification is pending real SDXL checkpoint testing and is therefore **not** counted in the 5 real-weight production families above.

> **Quarantined Experimental Prototypes (`experimental/` & `plugins-experimental/`)**: Early kernel experiments for LongCat-Video-Avatar, MiniMax-H3-V8, and YuE2 are archived outside `src/` and excluded from the production solution and CLI until full end-to-end sampling parity is implemented.

---

## Benchmarks (NVIDIA RTX 4090, `sm_89`)

| Workload | Tier | Resolution / Seq | Resident Weights | Measured Latency |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 Text Encoder | Tier 1 (Golden) | `seq = 64` | `4.59 GiB` | `55.90 ms` (warm) |
| MOSS-Image 42L DiT (Int8-ConvRot) | Tier 1 (Golden) | `1024×1024` (4128 tok) | `5.04 GiB` | `240.52 ms / step` (warm) |
| FLUX.2 Small VAE Decoder (TF32) | Tier 1 (Golden) | `1024×1024` | `0.31 GiB` | `627.7 ms` cold / `~200 ms` warm |
| **MOSS-Image E2E 1024×1024 8-Step DMD** | **Tier 1 (Golden)** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` cold / `~2.5 s` warm** |
| Z-Image: Nunchaku SVDQ INT4 r32 (34L CUDA Graph) | Tier 1 (Golden) | `512×512` | `3.36 GiB` | `203.9 ms / step` (warm) |
| Z-Image: Full 10B+ SDK-Only Pipeline (TE+DiT+ControlNet+AE) | Tier 1 (Golden) | `128×128` RGB | `StageOnDemand` | End-to-end verified 100% via `MxEngine.Nodes.Sdk` |
| **Qwen-Image 2.1 E2E (3D mRoPE + Pure-GPU Euler)** | **Tier 2 (E2E)** | **`256×256` 2-step** | **`16.3 GiB`** | **`19.11 s` cold (`DiT 8.04 s`, `VAE 1.46 s`)** |
| Wan 2.1 3D Causal VAE (4× Temporal + 8× Spatial) | Tier 3 (Kernel) | `4×16×16 → 13×128×128` | `0.25 GiB` | `334.1 ms` (`RIFF/AVI 671 KB`) |
| Wan 2.1 3D Causal VAE (Automatic Spatial Tiling) | Tier 3 (Kernel) | `2×90×160 → 5×720×1280` | `0.25 GiB` | `9,065.5 ms` (~1.15 GiB peak act, 0 OOM) |
| MiniMax-H3: GGUF `Q4_K_M` / FL2VA / SolVAE / BigVGAN | Tier 3 (Kernel) | `seq = 64` | `StageOnDemand` | `5.1 / 51.2 / 7.7 / 4.6 ms` |
| YuE2: Oobleck 1D Snake Audio VAE (1920×) + SheetSage2 | Tier 3 (Kernel) | `1.0 s` 48 kHz WAV | `3.69 GiB` | `2 s` DiT+VAE smoke (`1.7 ms` SheetSage2) |

---

## Quick Start

### 1. Build Native L0 Core (C++/CUDA)

**Windows** (MSVC `14.44` + CUDA Toolkit `13.3` + Ninja; use `win-release-multiarch` for `sm_80;86;89;90`):
```powershell
cmd /c "call ""C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"" -vcvars_ver=14.44 && cmake --preset win-release && cmake --build --preset win-release --parallel"
.\native\build\win-release\mxengine_native_smoke.exe
.\native\build\win-release\mxengine_dit_block_test.exe
```

**Linux / WSL2 Debian 12** (GCC 12 + CUDA Toolkit `13.0` + Ninja; use `linux-release-multiarch` for `sm_80;86;89;90`):
```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
cmake --preset linux-release-multiarch && cmake --build --preset linux-release-multiarch --parallel
./native/build/linux-release-multiarch/mxengine_native_smoke
./native/build/linux-release-multiarch/mxengine_dit_block_test
```

### 2. Build & Test .NET 8 Solution
```bash
# Optional: point GPU tests at your local model weight root(s)
export MXENGINE_MODELS_ROOT=/path/to/models
dotnet test MxEngine.sln --configuration Release -- xunit.parallelizeTestCollections=false
```

### 3. Launch the Server & Visual Workflow WebUI
```powershell
dotnet run --project src/MxEngine.Server/MxEngine.Server.csproj -c Release -- `
  --listen http://127.0.0.1:8188/ `
  --plugins-dir plugins `
  --worker dotnet `
  --worker-args "src/MxEngine.Worker/bin/Release/net8.0/MxEngine.Worker.dll --ipc --native-lib native/build/win-release/mxengine_native.dll --models-dir /path/to/models --tokenizer-dir /path/to/qwen35_tokenizer"
```
Optional security flags: `--api-key <secret>`, `--cors-origin <origin>`, `--max-body-bytes <bytes>`, `--rate-limit-rpm <rpm>`, `--isolated-plugins`, and Worker plugin flags `--require-plugin-hashes`, `--require-signed-plugins`, `--trusted-plugin-keys <path>`, `--allowed-plugin-permissions <csv>`, `--require-plugin-license`, `--trusted-license-keys <path>`.

Open **`http://127.0.0.1:8188/`** in your browser to build workflows, configure API Key authentication via the toolbar lock button if `--api-key` is enabled, import ComfyUI/MxEngine `.json` graphs, and watch live SSE progress updates.

---

## Documentation & Governance

- [AGENTS.md](AGENTS.md) — Engineering constraints & architecture rules (enforced by `tests/arch/MxEngine.Tests.Arch`)
- [docs/audit/remediation-log-3f01285.md](docs/audit/remediation-log-3f01285.md) — 8-item adversarial audit remediation record (`G01..G08`)
- [docs/audit/remediation-log-caaa0fe.md](docs/audit/remediation-log-caaa0fe.md) — 10-item adversarial audit remediation record (`F01..F10`)
- [docs/audit/remediation-log-2fc741f.md](docs/audit/remediation-log-2fc741f.md) — 12-item adversarial audit remediation record (`E01..E12`)
- [docs/audit/remediation-log-3f10044.md](docs/audit/remediation-log-3f10044.md) — 16-item adversarial audit remediation record (`D01..D16`)
- [docs/audit/remediation-log-b3fb7df.md](docs/audit/remediation-log-b3fb7df.md) — 20-item adversarial audit remediation record
- [docs/plugin-security-and-multiarch.md](docs/plugin-security-and-multiarch.md) — Two-tier plugin isolation/licensing security model & multi-arch CUDA matrix
- [docs/audit/golden-acceptance-criteria.md](docs/audit/golden-acceptance-criteria.md) — 3-tier model maturity & numerical acceptance criteria
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — Verified MOSS-Image model specification (`V-01..V-15`)
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — Pinned SDK, CUDA, and compiler versions

## License

Apache-2.0
