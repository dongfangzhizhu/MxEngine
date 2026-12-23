# Experimental Plugins (Quarantined — Audit H06)

Plugins in `plugins-experimental/` are **not yet end-to-end sampling complete** and are explicitly quarantined outside production `plugins/` so that every plugin shipped under `plugins/` is 100% end-to-end executable with zero `NotSupportedException` sampling traps.

## Quarantined Families

| Family | Location | Status | Blocking Item |
| :--- | :--- | :--- | :--- |
| **YuE2** | `plugins-experimental/yue2/` | Experimental (Tokenizer + Codec + Weight Probe verified; 7B Dual-Stage Autoregressive LM sampling not yet complete) | Stage-1/Stage-2 autoregressive music LM loop + golden audio verification |
| **LongCat-Video-Avatar** | Core experimental (`EndToEndExecutable = false`) | Experimental (Wan 2.1 VAE + UMT5-XXL + Wav2Vec2 + Audio Proj verified; 14B multi-block video DiT sampling not yet complete) | 14B 3D video DiT sampling loop + golden video verification |
| **MiniMax-H3-V8** | Core experimental (`EndToEndExecutable = false`) | Experimental (MoE/Lighting-Attn kernels + GGUF/FP8 loaders verified; full 456B/video sampling not yet complete) | Full multi-stage video sampling loop |

## Promotion Policy

An experimental plugin may be promoted into `plugins/` **only** after:
1. Full end-to-end inference (text/audio input → real image/audio/video artifact) passes on real RTX 4090 hardware on both Windows 11 and Linux.
2. Zero `NotSupportedException` sampling stubs remain.
3. Zero duplicate core `src/MxEngine.Models.*` Plan implementations exist (Single Source of Truth, Audit H05).
