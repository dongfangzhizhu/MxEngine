# MxEngine

**English** | [简体中文](README_ZH.md)

A **zero-Python**, native **.NET 8 LTS + C++/CUDA** inference engine and visual node workflow studio.

- **4 Production End-to-End Model Families**: **MOSS-Image (V3)**, **ACE-Music-V1-Flash**, **Z-Image (V6 / ControlNet / Nunchaku)**, and **Qwen-Image 2.1** — complete text/audio conditioning, diffusion sampling, and VAE decoding verified on real weights.
- **3 Experimental Kernel-Verified Scaffolding Families** *(not E2E samplers yet; explicitly badged `EXPERIMENTAL`)*: **LongCat-Video-Avatar** (includes full 4× temporal + 8× spatial tiled 720p Wan 2.1 3D Causal VAE), **YuE2**, and **MiniMax-H3-V8**.
- **Cross-Platform Offline Deployment**: **Windows & Linux** (`sm_80;86;89;90` multi-arch builds verified; runtime tuned and verified on **NVIDIA RTX 4090 / `sm_89`**).

---

## Highlights

- **100% Zero-Python Runtime (C++/CUDA L0 + .NET 8 L1/L2)**
  - Custom C++/CUDA L0 core (`mxengine_native`, C ABI v0.9) with hand-written PTX FlashAttention-2 MMA BF16 kernels (**dynamic GPU key-padding mask `mx_plan_add_sdpa_masked`**), unlimited-width W8A8 INT8 Tensor Core ConvRot ($H_4^{\otimes 4}$), **native OCP FP8 E4M3FN & IEEE FP8 E5M2 dequant + cuBLASLt BF16 Tensor Core GEMM inside CUDA Graphs (`max_err=0.000e+00`)**, **community GGUF `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` & SVDQuant INT4 dequantization**, TF32 Tensor Core `im2col + cuBLASLt` VAE Conv2d, **cuBLASLt BF16 Tensor Core `im2col` 3D Causal Conv3d + Wan 2.1 2× causal temporal unshuffle (`mx_plan_add_time_unshuffle_2x`)**, 4-warp KV-tiled online-softmax Cross-Attention, Conv1d, BigVGAN/Oobleck Snake activations, **CUDA Driver API PTX module execution (`mx_ptx_module_load`, `mx_plan_add_ptx_kernel`)**, **dynamic plugin C++/CUDA op libraries (`mx_load_native_op_library`, `mx_register_custom_op`)**, and pure-GPU Euler+CFG+ControlNet hot-path sampling.
  - Pure-managed `.NET 8` BPE/HuggingFace tokenizers, SafeTensors & GGUF v2/v3 readers (with DMA-safe synchronized multi-chunk H2D uploads), 128-bin Whisper log-Mel spectrogram, zero-dependency PNG / WAV / RIFF-AVI codecs, and bounded LRU GPU handle & `StageOnDemand` VRAM managers.
- **Proven 10B+ Multi-Component SDK-Only Plugin Architecture (`NodeBase` / `MxNodeBase`)**
  - Plugins referencing **ONLY `MxEngine.Nodes.Sdk`** (`AGENTS.md A-03`) can implement full multi-billion-parameter model pipelines end-to-end — proven in production by **`plugins/z-image` + `plugins/z-image-controlnet`**, which execute the entire **10B+ Z-Image stack (`Qwen3-4B 35L TE` + `34L 6B DiT` + `2.88 GB 8-block BF16 ControlNet Union` wired into `GraphExecutor` + `FLUX.1 AE`)** exclusively via `IGpuComputeService` + `IGpuPlanBuilder` with zero references to `MxEngine.Runtime` or `MxEngine.Interop`.
  - First-class SDK primitives: SafeTensors & GGUF (`Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`), FP8 (`E4M3`/`E5M2`), LoRA `WeightPatch` bypass (`LoadLoraPatch`, `AddLoraLinearBypass`), HuggingFace/BPE tokenizers, 2D/3D/1D CNN/VAE/Audio ops, 3D mRoPE & KV-Cache GQA, VRAM budget querying & host LRU eviction (`GetVramStatus`, `RequestVramHeadroom`), and per-node permission-scoped DI (`INodeGpuComputeScopeResolver`).
- **Two-Tier Plugin Security Sandbox & Commercial Offline Licensing**
  - **Tier A (In-Process `AssemblyLoadContext`)**: Per-plugin permission-scoped `IGpuComputeService` proxy with zero direct engine field exposure (`_inner` removed), host-only `IHostNativeExtensionLoader` (no runtime `dlopen`/PTX injection from plugin code), whole-directory recursive SHA-256 (`fileHashes`), ECDSA/RSA-PSS signing, offline commercial licensing (`license.json`: expiry, semver range, machine-fingerprint binding, entitlements), and offline CRL revocation (`--require-plugin-license`, `--trusted-license-keys`, `--revoked-plugin-keys`, `--revoked-license-ids`, `--machine-fingerprint`).
  - **Tier B (Out-of-Process OS Sandbox)**: `IsolatedPluginProcess` (`--isolated-plugins` / `MxEngine.Worker --plugin-sandbox <dir>`) executes untrusted third-party plugins in a dedicated child OS PID with scrubbed host secret environment variables (`MXENGINE_API_KEY`, `MXENGINE_TRUSTED_*`, `MXENGINE_CORS_ORIGIN`) over NDJSON IPC.
- **Production HTTP Server, Multiplexed IPC, Built-in WebUI Auth & ComfyUI Compatibility**
  - Isolated `MxEngine.Worker` supervised over **full-duplex multiplexed NDJSON IPC** with **cooperative job cancellation** (aborts jobs cleanly while preserving resident GPU VRAM and Worker PID).
  - Multi-job FIFO queue, real-time **SSE (`GET /api/v1/events`) + standard ComfyUI WebSocket (`GET /ws`)**, authentic **ComfyUI HTTP API** (Worker-PID-cached `GET /object_info`, `POST /prompt`, disk-persisted `GET /history`, `GET /queue`), header-only `--api-key` auth (`401`) with **30s single-use CSPRNG stream tickets (`POST /api/v1/auth/stream-ticket`)** and a **built-in WebUI API Key modal (`#btn-api-key` / `#auth-modal` + centralized `apiFetch()`)** that automatically handles `401` prompts and live SSE/catalog reconnection, bounded per-IP rate limiting (`429`), 4 MiB body guard (`413`), optional `--cors-origin`, and 64 KiB `FileStream` HTTP `Range` (`206`) media streaming.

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

> MxEngine strictly enforces a 3-tier maturity contract ([`docs/audit/golden-acceptance-criteria.md`](docs/audit/golden-acceptance-criteria.md), [`docs/audit/remediation-log-caaa0fe.md`](docs/audit/remediation-log-caaa0fe.md)). Only the **4 production families** below are end-to-end executable (**Yes**). The **3 experimental families** are explicitly separated as `KernelVerifiedOnly` scaffolding that raise `NotSupportedException` on diffusion sampling (zero synthetic/modulo placeholders) and are badged `EXPERIMENTAL` in the WebUI.

### Production End-to-End Model Families (4)

| Model Family | Maturity Tier (`ModelMaturityLevel`) | E2E Executable | Host / Plugin Surface | Numerical & Functional Verification |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — T2I, layout-guided, img2img, edit/depth | Built-in (`MossImageHostServices` + `Nodes.MossImage`) | PyTorch golden-aligned (`FLUX.2 VAE cos=0.999608, PSNR=36.90 dB`); `1024×1024` 8-step DMD verified (`3.59 s` cold / `~2.5 s` warm) |
| **ACE-Music-V1-Flash** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — checkpoint → FlashLM → conditioning → `ab3` → 48 kHz Audio VAE | Standalone `AceMusicHostService` + `plugins/ace-music/` (11 nodes) | Per-module PyTorch golden alignment (tokenizers, greedy LM logits, conditioning, 24L DiT, `ab3` trajectory, 48 kHz stereo WAV/mp3 via Worker IPC) |
| **Z-Image (V6 / ControlNet / Nunchaku)** | **Tier 1: `ProductionGoldenAligned`** | **Yes** — Qwen3-4B → 34L DiT (Int8-ConvRot / SVDQ INT4) + ControlNet Union → FLUX.1 AE | **Full SDK-Only Plugins**: `plugins/z-image` (`Qwen3PluginTextEncoder`, `ZImagePluginDit`, `Flux1AePluginVaeHandle`), `plugins/z-image-controlnet` (`ZImageControlNetPluginModel` wired in production), `plugins/z-image-nunchaku` | Golden-aligned Qwen3-4B (`cos > 0.999`) & FLUX.1 AE (`cos=0.999805, PSNR=39.37 dB`); full 10B+ multi-component SDK-only E2E pipeline verified on RTX 4090 (`RMSE=0.54439` ControlNet residual impact) |
| **Qwen-Image 2.1** | **Tier 2: `RealWeightEndToEnd`** | **Yes** — Qwen3-VL-8B → 32L DiT (3D mRoPE, masked FA2, pure-GPU Euler) → 64ch 16× TF32 VAE | Standalone `QwenImageHostService` + `plugins/qwen-image/` (5 nodes) | Full `256×256` real-weight E2E (`19.11 s` cold, `DiT 8.04 s`, `VAE 1.46 s`), bit-exact masked FA2 (`cos=1.00000000, maxAbsDiff=0.000`); diffusers golden fixture tracked for Tier 1 promotion |

### Experimental Kernel-Verified Scaffolding Families (3 — Not E2E Samplers)

| Model Family | Maturity Tier (`ModelMaturityLevel`) | E2E Executable | Current Real-Weight Verified Scope | Pending for E2E Promotion |
|---|---|---|---|---|
| **LongCat-Video-Avatar** | **Tier 3: `KernelVerifiedOnly`** | **No** (`NotSupportedException` on E2E sampling) | Whisper-Large-V3 (32L), UMT5-XXL (24L), 48L DiT slice, and **full 4× causal temporal (`time_conv` + 2× unshuffle) + 8× spatial + automatic 720p spatial-tiled Wan 2.1 3D Causal VAE (`13×128×128` in `334.1 ms`; tiled `5×720×1280` in `9.07 s` with ~1.15 GiB peak activations, 0 OOM)** | Full 48L 3D RoPE/AdaLN audiovisual diffusion sampling loop |
| **YuE2** | **Tier 3: `KernelVerifiedOnly`** | **No** (`NotSupportedException` on E2E sampling) | Real GPU 28L Music DiT forward, 1920× Oobleck 1D Snake Audio VAE (48 kHz stereo WAV), and SheetSage2 BF16 | Autoregressive ABC/lyrics LM & flow-matching scheduler |
| **MiniMax-H3-V8** | **Tier 3: `KernelVerifiedOnly`** | **No** (`NotSupportedException` on E2E sampling) | Real GPU Qwen3VL-32B GGUF `Q4_K_M`, FL2VA DiT (FlashSDPA), SolVAE 24L, BigVGAN AudioVAE kernels | Audiovisual diffusion sampling pipeline |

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
