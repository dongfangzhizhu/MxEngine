# MxEngine

Zero-Python, native **.NET 8 LTS + C++/CUDA** inference engine and modular node runtime for **MOSS-Image** (`RTX 4090 / sm_89`, Windows & Linux).

## Highlights
- **Zero Python at runtime** (`AGENTS.md C-01`): Pure C++/CUDA L0 core (`mxengine_native`) with C ABI v0.8 + `.NET 8` L1/L2 host.
- **Full MOSS-Image Pipeline Resident on 1× RTX 4090 (24 GiB)**:
  - `Qwen3.5-9B W4A8-GPTQ` text encoder (`4.59 GiB`, 32 hybrid Gated DeltaNet + Causal GQA layers, 795-op CUDA Graph, `55.90 ms / seq=64`)
  - `MOSS-Image 42-layer Int8-ConvRot DiT` (`5.04 GiB`, W8A8 INT8 Tensor Cores + hand-written PTX FlashAttention-2 BF16 MMA + 4-stage Regular Hadamard $H_4^{\otimes 4}$, 1024-op CUDA Graph, `240.5 ms/step` at `1024×1024`)
  - `8-Step DMD LoRA` immutable `WeightPatch` (`567 MiB` BF16, 252 low-rank bypass branches inside the same CUDA Graph, never mutates base weights)
  - `FLUX.2 Small VAE` Encoder & Decoder (`0.31 GiB`, TF32 Tensor Core `im2col + cuBLASLt` Conv2d + chunked spatial attention, `1024×1024` decode `627.7 ms` cold / `~200 ms` warm, `256×256` Encode→Decode round-trip `PSNR = 36.90 dB, cosine = 0.999608`)
  - **Total resident weights**: `10.42 GiB / 24 GiB`; **1024×1024 8-step DMD cold total**: `3.59 s` (`~2.5 s` warm)
- **Modular Reusable Nodes (`MxEngine.Nodes.Sdk`)**: `EmptyLatentNode`, `TextEncodeNode`, `KSamplerNode` (T2I + Img2Img `denoise`), `LoraLoaderNode`, `VaeEncodeNode`, `VaeDecodeNode`, `LoadImageNode`, `SaveImageNode`, `MossImageLayoutPromptNode`, plus model loaders.
- **Process Isolation (`C-17`)**: `MxEngine.Server` (no CUDA/model dependencies) supervises isolated `MxEngine.Worker` processes over versioned NDJSON IPC (`protocol_version = 1`) and auto-respawns on fatal GPU errors.

## Build & Test

### 1. Native L0 (C++/CUDA)
- **Windows** (MSVC `14.44` + CUDA `13.3` + Ninja):
  ```powershell
  cmd /c "call ""C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"" -vcvars_ver=14.44 && cmake --preset win-release && cmake --build --preset win-release --parallel"
  .\native\build\win-release\mxengine_native_smoke.exe
  .\native\build\win-release\mxengine_dit_block_test.exe
  ```
- **Linux / WSL2 Debian 12** (GCC 12 + CUDA `13.0` + Ninja):
  ```bash
  export PATH=/usr/local/cuda-13.0/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
  cmake --preset linux-release && cmake --build --preset linux-release --parallel
  ./native/build/linux-release/mxengine_native_smoke
  ./native/build/linux-release/mxengine_dit_block_test
  ```

### 2. .NET 8 Solution & Tests
```bash
dotnet test MxEngine.sln --configuration Release -- xunit.parallelizeTestCollections=false
```

### 3. Self-Contained + ReadyToRun Offline Publish (`C-05`)
```bash
dotnet publish src/MxEngine.Server/MxEngine.Server.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/server
dotnet publish src/MxEngine.Worker/MxEngine.Worker.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -o publish/worker
```

## Architecture & Governance
- [AGENTS.md](AGENTS.md) — Development constraints & architectural rules (enforced by `tests/arch/MxEngine.Tests.Arch`)
- [docs/model-spec/moss-image.md](docs/model-spec/moss-image.md) — Verified model specification (`V-01..V-15`)
- [docs/toolchain.lock.md](docs/toolchain.lock.md) — Pinned SDK, CUDA, compiler versions
- [bench/baselines/mxengine_s1_rtx4090.json](bench/baselines/mxengine_s1_rtx4090.json) — Measured RTX 4090 S1 performance numbers
