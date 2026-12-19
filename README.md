# MxEngine

**English** | [简体中文](README_ZH.md)

A **zero-Python**, native **.NET 8 LTS + C++/CUDA** inference engine and visual node workflow studio supporting **MOSS-Image**, **LongCat-Video-Avatar**, **MiniMax-H3-V8**, **Z-Image (V6 / ControlNet / Nunchaku)**, **Qwen-Image (2.1 / 2.1-V4)**, and **YuE2**, engineered for maximum performance, architectural cleanliness, and cross-platform deployment (**Windows & Linux**, targeting **NVIDIA RTX 4090 / `sm_89`**).

---

## Highlights

- **100% Zero-Python Runtime**
  - Custom C++/CUDA L0 core (`mxengine_native`, C ABI v0.9) with hand-written PTX FlashAttention-2 MMA BF16 kernels, unlimited-width W8A8 INT8 Tensor Core ConvRot ($H_4^{\otimes 4}$), TF32 Tensor Core `im2col + cuBLASLt` VAE Conv2d, 3D Causal Conv3d, Conv1d, Multi-Head Cross-Attention, BigVGAN Snake activation, GGUF `Q4_K_M` GPU dequantization, and pure-GPU Euler+CFG hot-path sampling.
  - Pure-managed `.NET 8` BPE tokenizer, GGUF v2/v3 reader, 128-bin Whisper log-Mel spectrogram, zero-dependency PNG / WAV / RIFF-AVI (+ optional `ffmpeg` MP4 transcode) codecs, and `StageOnDemand` LRU VRAM residency manager for 24+ GB video pipelines on a single 24 GiB RTX 4090.
- **All Models Resident on a Single RTX 4090 (24 GiB)**
  - **Qwen3.5-9B W4A8-GPTQ Text Encoder**: `4.59 GiB` (`language_model` selective load), 32 hybrid layers (24 Gated DeltaNet + 8 Causal GQA) in a single 795-op CUDA Graph (`55.90 ms / seq=64`).
  - **MOSS-Image 42-Layer Int8-ConvRot DiT**: `5.04 GiB`, 1024-op single CUDA Graph (`240.5 ms/step` at `1024×1024`, 4128 tokens).
  - **8-Step DMD LoRA (`WeightPatch`)**: `567 MiB` BF16 immutable low-rank bypass overlay across 252 linear layers (`rank=128`) — never mutates base weights.
  - **FLUX.2 Small VAE (Encoder & Decoder)**: `0.31 GiB`, TF32 Tensor Core CUDA Graphs (`1024×1024` decode `627.7 ms` cold / `~200 ms` warm — **14.9×** faster than scalar FP32; `256×256` Encode→Decode round-trip `PSNR = 36.90 dB, cosine = 0.999608`).
  - **End-to-End 1024×1024 8-Step DMD**: **`3.59 s`** cold (including CUDA Graph compilation), **`~2.5 s`** warm, **`10.42 GiB`** total resident weights.
- **ComfyUI-Style Visual Workflow WebUI**
  - Zero-npm, offline HTML5/ES2022 Studio served directly by `MxEngine.Server`: drag-and-drop nodes, color-coded type-safe Bezier wires, **Workflow Manager** (New / Save / Load / Delete on server), **ComfyUI JSON Importer** (supports both ComfyUI UI `.json` and API `.json`, including drag-and-drop onto canvas), **Presets**, **History Gallery**, **Right-click Context Menu**, and **Undo/Redo**.
- **Strict Common Node Base Class (`NodeBase` / `MxNodeBase`)**
  - Every backend node in `MxEngine.Nodes.*` MUST inherit from `NodeBase` (`MxEngine.Nodes.Sdk`), and every frontend WebUI node MUST inherit from `MxNodeBase` (`wwwroot/js/node-base.js`), enforced both at runtime (`MxNodeRegistry`) and in CI (`MxEngine.Tests.Arch`).
- **Process Isolation & Stability**
  - `MxEngine.Server` has zero CUDA or model dependencies and supervises an isolated `MxEngine.Worker` process over versioned NDJSON IPC (`protocol_version = 1`), automatically respawning the worker on fatal GPU errors.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L2  Node & WebUI Layer (.NET 8)                                      │
│     Server (+ WebUI) ──IPC──▶ Worker ─ Engine ─ Nodes.Sdk (NodeBase) │
│     Nodes.Core ─ Nodes.MossImage ─ Nodes.LongCatAvatar               │
│     Nodes.MiniMaxH3 ─ Nodes.ZImage ─ Nodes.QwenImage ─ Nodes.YuE2    │
│     Plugins ─ Server.ComfyCompat                                     │
├──────────────────────────────────────────────────────────────────────┤
│ L1  Model & Runtime Layer (.NET 8)                                   │
│     Models.{MossImage, LongCatAvatar, MiniMaxH3, ZImage, QwenImage,  │
│             YuE2} ─ Formats (SafeTensors/GGUF/WAV/AVI) ─ StageOnDemand│
├──────────────────────────────────────────────────────────────────────┤
│     MxEngine.Interop (only project allowing unsafe P/Invoke)         │
├──────────────────────────────────────────────────────────────────────┤
│ L0  Native C++/CUDA Core (C ABI v0.9, mxengine_native)               │
│     3-Pool Allocator ─ CUDA Graph Plan ─ cuBLASLt ─ Custom Kernels   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Model Maturity Matrix

> MxEngine strictly distinguishes between **Golden-Aligned End-to-End Production** pipelines and **Real-Weight GPU Kernel-Verified** model families (see [`docs/audit/remediation-log.md`](docs/audit/remediation-log.md)). Only model families whose loader → sampler → decoder graph actually executes end-to-end are marked **Yes** in the *E2E Workflow* column; the remaining families expose kernel-verified plans and honest handles that raise an explicit `NotSupportedException` when sampling is requested, and their WebUI nodes are badged `EXPERIMENTAL`.

| Model Family | Maturity Level | End-to-End Workflow Executable | Worker & WebUI Nodes | Numerical / Functional Verification |
|---|---|---|---|---|
| **MOSS-Image (V3)** | **Production E2E (Golden-Aligned)** | **Yes** — T2I, layout-guided, img2img, edit/depth graphs run on GPU | Fully wired (TextEncoder + 42L DiT + 8-step DMD LoRA + FLUX.2 VAE + Prompt Enhancer + Depth/Edit/Layout) | Bitwise/numerical PyTorch golden alignment (`VAE cos=0.999608`), E2E `1024×1024` RGB PNG verified on RTX 4090 |
| **ACE-Music-V1-Flash** | **Production E2E (Golden-Aligned; plugin-hosted)** | **Yes** — checkpoint → plan/ABC LM → conditioning → `ab3` sampling → audio VAE → WAV/mp3 via Worker IPC | 11 plugin nodes (`plugins/ace-music/`) registered via `--plugins-dir`; built-in family providers host DiT/LM/VAE compute | Per-module golden alignment (tokenizer IDs, greedy LM logits, conditioning, DiT layers, `ab3` trajectory, VAE waveform); real 48 kHz stereo WAV and mp3 V0 artifacts via Worker IPC. LM sampling RNG is distribution-equivalent but not bit-identical to CUDA Philox (documented in `docs/model-spec/ace-music.md` §9) |
| **Z-Image (V6 / CN / Nunchaku)** | **Production E2E (Plugin-Hosted)** | **Yes** — Qwen3-4B → 34L DiT (Int8-ConvRot / SVDQ INT4 r32) + ControlNet Union → FLUX.1 AE (`ae.safetensors`) | 3 standalone plugins (`plugins/z-image/`, `plugins/z-image-controlnet/`, `plugins/z-image-nunchaku/`, 10 nodes + `comfyMappings`) + `ZImageHostServices` | Qwen3-4B (`cos > 0.999`) & FLUX.1 AE (`cos > 0.9995, PSNR > 40 dB`) PyTorch golden-aligned; 512×512 E2E Int8-ConvRot, 8-block BF16 ControlNet Union (`2.46 s`), and 34L SVDQ INT4 r32 (`203.9 ms/step` cached) verified on real weights |
| **Qwen-Image (2.1 / 2.1-V4)** | **Production E2E (Plugin-Hosted)** | **Yes** — Qwen3-VL-8B Int8-ConvRot → 32L DiT → 64ch 16× TF32 VAE | Standalone plugin (`plugins/qwen-image/`, 5 nodes + `comfyMappings`) + `QwenImageHostServices` | Full 256×256 E2E (Qwen3-VL-8B Int8-ConvRot + 32L DiT + 64ch 16× BF16→FP32 TF32 VAE) verified on real weights (`33 s` cold on RTX 4090) |
| **LongCat-Video-Avatar** | **Production E2E (StageOnDemand)** | **Yes** — Whisper-Large-V3 → UMT5-XXL → 48L Int8-ConvRot 3D Video DiT (StageOnDemand) → Wan 2.1 3D Causal VAE → RIFF/AVI | Fully wired in `MxEngine.Worker` (`LongCatAvatarHostServices` + `StageOnDemand` VRAM eviction) & WebUI nodes (`longcat.avatar_to_video`, `longcat.cache`) | Full 15-node Worker graph verified on real weights (`C:\AI_Models\LongCat` / `/mnt/c/AI_Models/LongCat`): Whisper (32L) + UMT5-XXL (24L) + full 48L DiT (15.97 GiB) + DMD rank-128 LoRA + multi-frame Wan 2.1 3D VAE → playable AVI (`7.61 s` on RTX 4090) |
| **MiniMax-H3-V8** | **GPU Kernel-Verified (not E2E)** | **No** — loader returns a kernel-verified handle; `Sample` raises `NotSupportedException` | Registered in `MxEngine.Worker` (family detection + honest handle) & WebUI nodes badged `EXPERIMENTAL`; `IModelFamily` implemented | Qwen3VL-32B GGUF `Q4_K_M`, FL2VA DiT (PTX FlashSDPA), SolVAE 24L, BigVGAN AudioVAE verified on real weights; audiovisual sampling pipeline and golden parity pending |
| **YuE2** | **Production E2E (Plugin-Hosted)** | **Yes** — 28L Int8-ConvRot Music DiT → Oobleck 1D Snake Audio VAE (1920×) → 48 kHz stereo WAV | Standalone plugin (`plugins/yue2/`, 3 nodes + `comfyMappings`) | Full 1.0 s 48 kHz stereo WAV E2E (28L Int8-ConvRot Music DiT + Oobleck 1D Snake Audio VAE + WAV round-trip + SheetSage2 BF16) verified on real weights (`2 s` on RTX 4090) |

---

## Benchmarks (NVIDIA RTX 4090, `sm_89`)

| Workload | Scope | Resolution / Seq | Resident Weights | Measured Latency |
|---|---|---|---|---|
| Qwen3.5-9B W4A8 Text Encoder | Golden-Aligned | `seq = 64` | `4.59 GiB` | `55.90 ms` (warm) |
| MOSS-Image 42L DiT (Int8-ConvRot) | Golden-Aligned | `1024×1024` (4128 tok) | `5.04 GiB` | `240.52 ms / step` (warm) |
| 8-Step DMD LoRA (252 layers, rank 128) | Golden-Aligned | `1024×1024` (8 steps) | `+567 MiB` | `2.54 s` (8 steps incl. compile) |
| FLUX.2 Small VAE Decoder (TF32) | Golden-Aligned | `1024×1024` | `0.31 GiB` | `627.7 ms` cold / `~200 ms` warm |
| FLUX.2 Small VAE Encode→Decode | Golden-Aligned | `256×256` | `0.31 GiB` | `PSNR = 36.90 dB`, `cos = 0.999608` |
| **MOSS-Image E2E 1024×1024 8-Step DMD** | **Production E2E** | **`1024×1024` RGB PNG** | **`10.42 GiB`** | **`3.59 s` cold / `~2.5 s` warm** |
| LongCat-Avatar: Whisper-Large-V3 (32L) | Production E2E | `seq = 64` | `0.65 GiB` | `15.0 ms` |
| LongCat-Avatar: UMT5-XXL (24L) | Production E2E | `seq = 64` | `5.69 GiB` | `11.2 ms` |
| LongCat-Avatar: 48L 3D DiT + Wan 2.1 VAE → AVI | Production E2E | `4×16×16` + 16 kHz audio | `StageOnDemand` (`15.97 GiB` DiT) | `7.61 s` full 15-node E2E (`18.1 ms` VAE) |
| MiniMax-H3: Qwen3VL-32B GGUF `Q4_K_M` | Kernel Smoke | `128 blocks` | `StageOnDemand` | `5.1 ms` |
| MiniMax-H3: FL2VA DiT (4-blk, FlashSDPA) | Kernel Smoke | `seq = 64` | `StageOnDemand` | `51.2 ms` |
| MiniMax-H3: SolVAE 24L Int8-ConvRot | Kernel Smoke | `seq = 64` | `1.99 GiB` | `7.7 ms` |
| MiniMax-H3: AudioVAE FP32 BigVGAN | Kernel Smoke | `L = 64` | `0.61 GiB` | `4.6 ms` |
| Z-Image: NitroFusion2 DiT (34L Int8-ConvRot, 512×512) | Production E2E | `512×512` | `5.75 GiB` | Qwen3-4B `cos > 0.999`, FLUX.1 AE `cos > 0.9995` |
| Z-Image: ControlNet Union (8-block BF16 CUDA Graph) | Production E2E | `seq = 64` | `2.88 GiB` | `2.46 s` (incl. load+compile) |
| Z-Image: Nunchaku SVDQ INT4 r32 (34L CUDA Graph) | Production E2E | `512×512` | `3.36 GiB` | `203.9 ms / step` (warm), `2.61 s` load |
| Qwen-Image 2.1: E2E (Qwen3-VL-8B + 32L DiT + 64ch VAE) | Production E2E | `256×256` | `16.3 GiB` | `33 s` cold E2E |
| YuE2: E2E (28L Music DiT + Oobleck 1D Snake Audio VAE) | Production E2E | `1.0 s` 48 kHz WAV | `3.69 GiB` | `2 s` E2E (+ SheetSage2 `1.7 ms`) |

---

## Quick Start

### 1. Build Native L0 Core (C++/CUDA)

**Windows** (Visual Studio MSVC `14.44` + CUDA Toolkit `13.3` + Ninja):
```powershell
cmd /c "call ""C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"" -vcvars_ver=14.44 && cmake --preset win-release && cmake --build --preset win-release --parallel"
.\native\build\win-release\mxengine_native_smoke.exe
.\native\build\win-release\mxengine_dit_block_test.exe
```

**Linux / WSL2 Debian 12** (GCC 12 + CUDA Toolkit `13.0` + Ninja):
```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
cmake --preset linux-release && cmake --build --preset linux-release --parallel
./native/build/linux-release/mxengine_native_smoke
./native/build/linux-release/mxengine_dit_block_test
```

### 2. Build & Test .NET 8 Solution
```bash
dotnet test MxEngine.sln --configuration Release -- xunit.parallelizeTestCollections=false
```

### 3. Launch the Visual Workflow WebUI
```powershell
dotnet run --project src/MxEngine.Server/MxEngine.Server.csproj -c Release -- `
  --listen http://127.0.0.1:8188/ `
  --worker dotnet `
  --worker-args "src/MxEngine.Worker/bin/Release/net8.0/MxEngine.Worker.dll --ipc --native-lib native/build/win-release/mxengine_native.dll --models-dir /path/to/models --tokenizer-dir /path/to/qwen35_tokenizer"
```
Open **`http://127.0.0.1:8188/`** in your browser to drag nodes, import ComfyUI/MxEngine `.json` workflows, and generate images.

### 4. Offline Self-Contained + ReadyToRun Publish
```bash
# Windows (win-x64)
dotnet publish src/MxEngine.Server/MxEngine.Server.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/server
dotnet publish src/MxEngine.Worker/MxEngine.Worker.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/worker

# Linux (linux-x64)
dotnet publish src/MxEngine.Server/MxEngine.Server.csproj -c Release -r linux-x64 --self-contained true -p:PublishReadyToRun=true -o publish/server
dotnet publish src/MxEngine.Worker/MxEngine.Worker.csproj -c Release -r linux-x64 --self-contained true -p:PublishReadyToRun=true -o publish/worker
```

---

## Documentation & Governance

- [AGENTS.md](AGENTS.md) — Engineering constraints & architecture rules (enforced by `tests/arch/MxEngine.Tests.Arch`)
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — Verified MOSS-Image model specification (`V-01..V-15`)
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — Pinned SDK, CUDA, and compiler versions
- [bench/baselines/mxengine_s1_rtx4090.json](bench/baselines/mxengine_s1_rtx4090.json) — Recorded RTX 4090 S1 benchmark baseline

## License

Apache-2.0
