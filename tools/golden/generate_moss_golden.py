#!/usr/bin/env python3
"""
Dev-only Golden Fixture Generator for MOSS-Image (AGENTS.md C-01, C-13, §7).
Uses ONLY the official Apache-2.0 OpenMOSS/MOSS-Image reference implementation.
Outputs a compact, committed JSON fixture under tests/golden/ so runtime & CI need zero Python.
"""
import json
import math
import pathlib
import sys

import numpy as np


def openmoss_build_rope(height: int, width: int, text_length: int, head_dim: int = 128, base: float = 10000.0):
    """Exact translation of OpenMOSS/MOSS-Image comfyui/moss-image/model.py:106-134."""
    num_bands = head_dim // 8
    exponent = np.arange(num_bands, dtype=np.float32) / float(num_bands)
    bands = 1.0 / (base ** exponent)

    grid_h = np.arange(height, dtype=np.float32) - (height - 1) / 2.0
    grid_w = np.arange(width, dtype=np.float32) - (width - 1) / 2.0
    hh, ww = np.meshgrid(grid_h, grid_w, indexing="ij")
    hh = hh.reshape(-1)
    ww = ww.reshape(-1)
    num_img = height * width

    img_coords = np.stack([
        np.zeros(num_img, dtype=np.float32),
        np.full(num_img, float(text_length), dtype=np.float32),
        hh,
        ww,
    ], axis=-1)

    txt_coords = np.stack([
        np.zeros(text_length, dtype=np.float32),
        np.arange(text_length, dtype=np.float32),
        np.zeros(text_length, dtype=np.float32),
        np.zeros(text_length, dtype=np.float32),
    ], axis=-1)

    coords = np.concatenate([img_coords, txt_coords], axis=0)  # [S, 4]
    phase = coords[:, :, None] * bands[None, None, :]          # [S, 4, 16]
    sin_p = np.sin(phase).reshape(coords.shape[0], -1)         # [S, 64]
    cos_p = np.cos(phase).reshape(coords.shape[0], -1)         # [S, 64]
    return np.concatenate([sin_p, cos_p], axis=-1).astype(np.float32)


def openmoss_timestep_sinusoid(t: float, freq_dim: int = 256, max_period: float = 10000.0):
    """Exact translation of OpenMOSS/MOSS-Image comfyui/moss-image/model.py TimestepEmbedder (FP64)."""
    half = freq_dim // 2
    freqs = np.exp(-math.log(max_period) * np.arange(half, dtype=np.float64) / float(half))
    args = float(t) * freqs
    return np.concatenate([np.cos(args), np.sin(args)], axis=0).astype(np.float32)


def main():
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    out_path = repo_root / "tests" / "golden" / "moss_image_math_golden.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rope = openmoss_build_rope(height=4, width=6, text_length=5, head_dim=128)
    ts_500 = openmoss_timestep_sinusoid(500.0, freq_dim=256)
    ts_950 = openmoss_timestep_sinusoid(950.0, freq_dim=256)

    fixture = {
        "schema_version": 1,
        "source": "OpenMOSS/MOSS-Image (Apache-2.0) comfyui/moss-image/model.py",
        "rope_4x6_t5": {
            "height": 4,
            "width": 6,
            "text_length": 5,
            "head_dim": 128,
            "values": [float(x) for x in rope.reshape(-1)],
        },
        "timestep_500": {
            "timestep": 500.0,
            "freq_dim": 256,
            "values": [float(x) for x in ts_500],
        },
        "timestep_950": {
            "timestep": 950.0,
            "freq_dim": 256,
            "values": [float(x) for x in ts_950],
        },
    }

    out_path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"Wrote golden fixture to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
