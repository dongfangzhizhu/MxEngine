# MxEngine

**English** | [简体中文](README_ZH.md)

A **zero-Python**, native **.NET 8 LTS + C++/CUDA** inference engine and visual node workflow studio featuring production end-to-end support for **MOSS-Image**, **ACE-Music-V1-Flash**, **Z-Image (V6 / ControlNet / Nunchaku)**, and **Qwen-Image 2.1**, plus GPU kernel-verified scaffolding for **LongCat-Video-Avatar**, **MiniMax-H3-V8**, and **YuE2** — engineered for high performance, strict architectural hygiene, and cross-platform offline deployment (**Windows & Linux**, configurable CUDA architectures `sm_80;86;89;90`, tuned for **NVIDIA RTX 4090 / `sm_89`**).

---

## Highlights

- **100% Zero-Python Runtime**
  - Custom C++/CUDA L0 core (`mxengine_native`, C ABI v0.9) with hand-written PTX FlashAttention-2 MMA BF16 kernels (**with dynamic GPU key-padding masking `mx_plan_add_sdpa_masked`**), unlimited-width W8A8 INT8 Tensor Core ConvRot ($H_4^{\otimes 4}$), TF32 Tensor Core `im2col + cuBLASLt` VAE Conv2d, **cuBLASLt BF16 Tensor Core `im2col` 3D Causal Conv3d**, 4-warp KV-tiled online-softmax Cross-Attention, Conv1d, BigVGAN/Oobleck Snake activations, GGUF `Q4_K_M` & SVDQuant INT4 dequantization, **CUDA Driver API PTX module execution (`mx_ptx_module_load`, `mx_plan_add_ptx_kernel`)**, **dynamic plugin C++/CUDA op libraries (`mx_load_native_op_library`, `mx_register_custom_op`)**, and pure-GPU Euler+CFG+ControlNet hot-path sampling.
  - Pure-managed `.NET 8` BPE/HuggingFace tokenizers, SafeTensors & GGUF v2/v3 readers, 128-bin Whisper log-Mel spectrogram, zero-dependency PNG / WAV / RIFF-AVI codecs, and bounded LRU GPU handle & `StageOnDemand` VRAM managers.
- **Production End-to-End Speed on a Single RTX 4090 (24 GiB)**
  - **MOSS-Image 1024×1024 8-Step DMD**: **`3.59 s`** cold (incl. CUDA Graph compile), **`~2.5 s`** warm, **`10.42 GiB`** total resident weights (`Qwen3.5-9B W4A8` + `42L Int8-ConvRot DiT` + `567 MiB DMD LoRA` + `FLUX.2 Small VAE`).
  - **ACE-Music-V1-Flash**: Full plugin-hosted Golden-aligned music generation (FlashLM + prompt/lyrics encoders + 24L DiT + `ab3` sampler + 48 kHz stereo Audio VAE).
  - **Z-Image (V6 / ControlNet Union / Nunchaku SVDQ INT4)**: Golden-aligned `Qwen3-4B` (`cos > 0.999`), **real `FLUX.1 AE` Encoder + Decoder (`PSNR = 39.37 dB, cos = 0.999805` round-trip)**, pure-GPU Euler loop with **zero-D2H/H2D pure-GPU ControlNet residual hint injection (`mx_sampler_scale_bf16`)**, and `203.9 ms/step` Nunchaku SVDQ INT4 r32.
  - **Qwen-Image 2.1**: Pure-GPU Euler sampling with **bit-exact key-padding-masked FlashAttention-2 (`cos = 1.00000000, maxAbsDiff = 0.000` across all 32 layers)** and true 3D mRoPE (`[16, 56, 56]`), **`19.11 s`** cold E2E (`256×256` 2-step: Qwen3-VL-8B + 32L DiT `8.04 s` + 64ch 16× TF32 VAE `1.46 s`).
- **Production HTTP Server, Multiplexed IPC & ComfyUI Compatibility**
  - Isolated `MxEngine.Worker` supervised over **full-duplex multiplexed NDJSON IPC** with **cooperative job cancellation** (aborts jobs cleanly while preserving resident GPU VRAM and Worker PID).
  - Multi-job FIFO queue (`GET /api/v1/queue`, `POST /api/v1/queue/{id}/cancel`, `GET /api/v1/jobs/{id}`), real-time **SSE (`GET /api/v1/events`) + standard ComfyUI WebSocket (`GET /ws`)** progress streaming, authentic **ComfyUI HTTP API** (**Worker-PID-cached** `GET /object_info`, `POST /prompt`, **disk-persisted** `GET /history`, `GET /queue`), header-only `--api-key` auth (`401`) with **single-use 30s CSPRNG stream tickets (`POST /api/v1/auth/stream-ticket`)** so built-in WebUI `/ws` & SSE work seamlessly when `--api-key` is enabled without leaking keys in URLs, bounded-memory per-IP rate limiting (`429`, optional `--trust-proxy-headers`), 4 MiB body guard (`413`), optional `--cors-origin`, and 64 KiB `FileStream` HTTP `Range` (`206 Partial Content`) media streaming.
- **Production Third-Party GPU Plugin SDK, Official GPU Plugins & Commercial Security (`NodeBase` / `MxNodeBase`)**
  - Plugins referencing **only `MxEngine.Nodes.Sdk`** (`AGENTS.md A-03`, proven by official **`plugins/z-image` (`Flux1AePluginVaeHandle`, real FLUX.1 AE Encode+Decode `PSNR=30.58 dB, cos=0.99895`)**, official **`plugins/z-image-controlnet` (`ZImageControlNetPluginModel`, real 2.88 GB 8-block BF16 DiT)**, and external `MxEngine.GpuModelTestPlugin`) have full access to **`IGpuComputeService` + `IGpuPlanBuilder`**: SafeTensors & **GGUF v2/v3** weight loading, **first-class LoRA `WeightPatch` bypass (`LoadLoraPatch`, `AddLoraLinearBypass`)**, **HuggingFace/BPE tokenizers**, **2D/3D/1D CNN/VAE/Audio ops**, **3D mRoPE & KV-Cache GQA**, **community quantization (Q4_K_M / SVDQ INT4 / W4A8 / INT8)**, **VRAM budget querying & active host LRU cache eviction (`GetVramStatus`, `RequestVramHeadroom`)**, and per-plugin permission-scoped `.ptx` / native op execution.
  - **Strict plugin security sandbox**: `IGpuComputeService` never exposes runtime `dlopen`/PTX injection (`IHostNativeExtensionLoader` is strictly host-only); `PluginLoader` enforces **whole-directory recursive SHA-256 (`fileHashes`)**, **ECDSA/RSA-PSS signing**, **permission allow-lists**, **offline commercial licensing (`license.json`: expiry, version range, machine-fingerprint binding, entitlements)**, and **offline CRL key/license revocation** (`--require-plugin-license`, `--trusted-license-keys`, `--revoked-plugin-keys`, `--revoked-license-ids`, `--machine-fingerprint`), all forwarded from Server to Worker.
  - **Real GPU LoRA bypass (`WeightPatch`)** supported on **MOSS-Image**, **Z-Image / NitroFusion2**, and **Qwen-Image 2.1** (zero base-weight duplication in VRAM).

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  Node, Server & WebUI Layer (.NET 8)                              │
│     Server (+ WebUI, Queue, SSE, ComfyUI API) ──Multiplexed IPC──▶   │
│     Worker (Standalone Family Services + Bounded LRU VRAM Pools)     │
│     Engine ─ Nodes.Sdk (NodeBase) ─ Built-in Nodes ─ Hardened Plugins│
├──────────────────────────────────────────────────────────────────────┤
│ L1  Model & Runtime Layer (.NET 8)                                   │
│     Models.{MossImage, AceMusic, ZImage, QwenImage, LongCatAvatar,   │
│             MiniMaxH3, YuE2} ─ Formats ─ Tokenizers ─ Runtime        │
├──────────────────────────────────────────────────────────────────────┤
│     MxEngine.Interop (only project allowing unsafe P/Invoke)         │
├──────────────────────────────────────────────────────────────────────┤
│ L0  Native C++/CUDA Core (C ABI v0.9, mxengine_native)               │
│     3-Pool Allocator ─ CUDA Graph Plan + Custom Op Registry ─ Kernels│
└──────────────────────────────────────────────────────────────────────┘
```

---

## Model Maturity Matrix

> MxEngine strictly enforces a 3-tier maturity contract ([`docs/audit/golden-acceptance-criteria.md`](docs/audit/golden-acceptance-criteria.md), [`docs/audit/remediation-log-b3fb7df.md`](docs/audit/remediation-log-b3fb7df.md), [`docs/audit/remediation-log-3f10044.md`](docs/audit/remediation-log-3f10044.md)). Only genuine end-to-end pipelines are marked **Yes** in *E2E Executable*; `KernelVerifiedOnly` families return honest handles that raise `NotSupportedException` on diffusion sampling (zero synthetic/modulo placeholders) and are badged `EXPERIMENTAL` in the WebUI.

| Model Family | Maturity Tier (`ModelMaturityLevel`) | E2E Executable | Worker & Plugin Surface | Numerical / Functional Verification |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — T2I, layout-guided, img2img, edit/depth | Built-in (`MossImageHostServices` + `Nodes.MossImage`) | PyTorch golden-aligned (`FLUX.2 VAE cos=0.999608, PSNR=36.90 dB`); `1024×1024` 8-step DMD E2E verified (`3.59 s` cold / `~2.5 s` warm) |
| **ACE-Music-V1-Flash** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — checkpoint → FlashLM → conditioning → `ab3` → 48 kHz Audio VAE | Standalone `AceMusicHostService` + `plugins/ace-music/` (11 nodes) | Per-module PyTorch golden alignment (tokenizers, greedy LM logits, conditioning, 24L DiT, `ab3` trajectory, 48 kHz stereo WAV/mp3 via Worker IPC) |
| **Z-Image (V6 / ControlNet / Nunchaku)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — Qwen3-4B → 34L DiT (Int8-ConvRot / SVDQ INT4) + ControlNet Union → FLUX.1 AE | Standalone `ZImageHostService` + 3 plugins (`z-image`, `z-image-controlnet`, `z-image-nunchaku`, 10 nodes) | Golden-aligned Qwen3-4B (`cos > 0.999`) & FLUX.1 AE (`cos > 0.9995, PSNR > 40 dB`); pure-GPU Euler loop + real ControlNet Union residual injection verified (`RMSE=0.54439` vs unguided) |
| **Qwen-Image 2.1** | **Tier 2: `RealWeightEndToEnd`** | **Yes** — Qwen3-VL-8B → 32L DiT (3D mRoPE, pure-GPU Euler) → 64ch 16× TF32 VAE | Standalone `QwenImageHostService` + `plugins/qwen-image/` (5 nodes) | Full `256×256` real-weight E2E (`19.11 s` cold, `DiT 8.04 s`, `VAE 1.46 s`); full diffusers golden fixture tracked for Tier 1 promotion |
| **LongCat-Video-Avatar** | **Tier 3: `KernelVerifiedOnly`** | **No** — raises `NotSupportedException` on E2E sampling | `LongCatAvatarHostService` + `EXPERIMENTAL` WebUI nodes | Real GPU kernels verified for Whisper-Large-V3 (32L), UMT5-XXL (24L), 48L DiT slice, and **full 8× spatial-upsampling 15-ResBlock3d Wan 2.1 3D Causal VAE (`4×16×16 → 4×128×128` RGB in `24.6 ms`)**; full 3D RoPE/AdaLN denoising & 4× temporal upsampling pending |
| **YuE2** | **Tier 3: `KernelVerifiedOnly`** | **No** — raises `NotSupportedException` on E2E sampling | `YuE2HostService` (exposes real 1920× Oobleck Audio VAE & SheetSage2) + `plugins/yue2/` + `EXPERIMENTAL` WebUI nodes | Real GPU 28L Music DiT forward, 1920× Oobleck 1D Snake Audio VAE (48 kHz stereo WAV), and SheetSage2 BF16 verified; autoregressive ABC/lyrics LM & flow-matching scheduler pending |
| **MiniMax-H3-V8** | **Tier 3: `KernelVerifiedOnly`** | **No** — raises `NotSupportedException` on E2E sampling | Built-in family detection + `EXPERIMENTAL` WebUI nodes | Real GPU Qwen3VL-32B GGUF `Q4_K_M`, FL2VA DiT (FlashSDPA), SolVAE 24L, BigVGAN AudioVAE kernels verified; audiovisual sampling pipeline pending |

---

## Benchmarks (NVIDIA RTX 4090, `sm_89`)

| Workload | Tier | Resolution / Seq | Resident Weights | Measured Latency |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 Text Encoder | Tier 1 (Golden) | `seq = 64` | `4.59 GiB` | `55.90 ms` (warm) |
| MOSS-Image 42L DiT (Int8-ConvRot) | Tier 1 (Golden) | `1024×1024` (4128 tok) | `5.04 GiB` | `240.52 ms / step` (warm) |
| FLUX.2 Small VAE Decoder (TF32) | Tier 1 (Golden) | `1024×1024` | `0.31 GiB` | `627.7 ms` cold / `~200 ms` warm |
| **MOSS-Image E2E 1024×1024 8-Step DMD** | **Tier 1 (Golden)** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` cold / `~2.5 s` warm** |
| Z-Image: Nunchaku SVDQ INT4 r32 (34L CUDA Graph) | Tier 1 (Golden) | `512×512` | `3.36 GiB` | `203.9 ms / step` (warm) |
| Z-Image: ControlNet Union (8-block BF16 + DiT Injection) | Tier 1 (Golden) | `seq = 64` | `2.88 GiB` | `8.60 s` cold (`RMSE=0.544` vs unguided) |
| **Qwen-Image 2.1 E2E (3D mRoPE + Pure-GPU Euler)** | **Tier 2 (E2E)** | **`256×256` 2-step** | **`16.3 GiB`** | **`19.11 s` cold (`DiT 8.04 s`, `VAE 1.46 s`)** |
| LongCat-Avatar: Whisper (32L) / UMT5-XXL (24L) | Tier 3 (Kernel) | `seq = 64` | `0.65 / 5.69 GiB` | `15.0 ms` / `11.2 ms` |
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
cmake --preset linux-release && cmake --build --preset linux-release --parallel
./native/build/linux-release/mxengine_native_smoke
./native/build/linux-release/mxengine_dit_block_test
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
Optional security flags: `--api-key <secret>`, `--cors-origin <origin>`, `--max-body-bytes <bytes>`, `--rate-limit-rpm <rpm>`, and Worker plugin flags `--require-plugin-hashes`, `--require-signed-plugins`, `--trusted-plugin-keys <path>`, `--allowed-plugin-permissions <csv>`.

Open **`http://127.0.0.1:8188/`** in your browser to build workflows, import ComfyUI/MxEngine `.json` graphs, and watch live SSE progress updates.

---

## Documentation & Governance

- [AGENTS.md](AGENTS.md) — Engineering constraints & architecture rules (enforced by `tests/arch/MxEngine.Tests.Arch`)
- [docs/audit/remediation-log-2fc741f.md](docs/audit/remediation-log-2fc741f.md) — 12-item adversarial audit remediation record (`E01..E12`)
- [docs/audit/remediation-log-3f10044.md](docs/audit/remediation-log-3f10044.md) — 16-item adversarial audit remediation record (`D01..D16`)
- [docs/audit/remediation-log-b3fb7df.md](docs/audit/remediation-log-b3fb7df.md) — 20-item adversarial audit remediation record
- [docs/plugin-security-and-multiarch.md](docs/plugin-security-and-multiarch.md) — Plugin isolation/licensing security model & multi-arch CUDA matrix
- [docs/audit/golden-acceptance-criteria.md](docs/audit/golden-acceptance-criteria.md) — 3-tier model maturity & numerical acceptance criteria
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — Verified MOSS-Image model specification (`V-01..V-15`)
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — Pinned SDK, CUDA, and compiler versions

## License

Apache-2.0
