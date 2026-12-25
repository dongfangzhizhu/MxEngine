#!/usr/bin/env python3
"""Cross-validate committed SDXL golden tensors against Diffusers / Transformers PyTorch.

Development-time audit tool only (AGENTS.md C-01): never imported by build, tests or runtime.

The committed golden (`tools/golden/sdxl/sdxl_golden.json`) stores deterministic FP64 CPU
reference values of the SDXL operator chains. This script recomputes the same 5 tensors with
official PyTorch reference modules:
  * UNet time embedding: `diffusers.models.embeddings.Timesteps` + `TimestepEmbedding`
    (FP32, matching MxEngine's FP32 mapping for `time_embedding.*`, FP16 weights widened to FP32).
  * CLIP-L / CLIP-G layer 0: `transformers` CLIPTextEmbeddings + CLIPEncoderLayer /
    CLIPAttention (BF16, matching Diffusers 0.43.0 SDXL text encoders which wrap
    `transformers.CLIPTextModelWithProjection`).

Usage (offline, no network):
  <python-with-torch> tools/golden/sdxl/verify_sdxl_golden_with_pytorch.py
  MXENGINE_SDXL_RAW_DIR=/path/to/sdxl/raw <python> tools/golden/sdxl/verify_sdxl_golden_with_pytorch.py

Environment resolution order for raw diffusers weights:
  1. --raw-dir command line argument
  2. MXENGINE_SDXL_RAW_DIR
  3. <repo_root>/../sdxl/raw  (sibling of MxEngine, i.e. ComfyUINative/sdxl/raw)
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from transformers import CLIPTextConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPTextEmbeddings


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file() and (parent / "src").is_dir():
            return parent
    raise FileNotFoundError("Cannot locate MxEngine repo root (AGENTS.md + src).")


def resolve_raw_dir(arg: str | None) -> Path:
    candidates = [arg, __import__("os").environ.get("MXENGINE_SDXL_RAW_DIR")]
    candidates.append(str(find_repo_root().parent / "sdxl" / "raw"))
    for c in candidates:
        if c and all((Path(c) / f).is_file() for f in
                     ("unet_fp16.safetensors", "te1_fp16.safetensors", "te2_fp16.safetensors")):
            return Path(c)
    raise FileNotFoundError(
        "SDXL raw diffusers weights not found (need unet_fp16/te1_fp16/te2_fp16.safetensors); "
        "set MXENGINE_SDXL_RAW_DIR.")


def decode_golden(entry: dict) -> torch.Tensor:
    arr = np.frombuffer(base64.b64decode(entry["data"]), dtype="<f4")
    return torch.from_numpy(arr.copy()).reshape(entry["shape"])


def read_tensors(path: Path, prefix: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(prefix):
                out[key[len(prefix):]] = f.get_tensor(key).to(dtype).contiguous()
    return out


def get_tensor(path: Path, key: str, dtype: torch.dtype) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(dtype).contiguous()


def parse_inputs(text: str) -> dict:
    result: dict = {}
    m = re.search(r"timesteps=\[([^\]]+)\]", text)
    if m:
        result["timesteps"] = [float(x.strip()) for x in m.group(1).split(",")]
    m = re.search(r"token_ids=\[([^\]]+)\]", text)
    if m:
        result["token_ids"] = [int(x.strip()) for x in m.group(1).split(",")]
    for key in ("num_heads", "head_dim", "seq"):
        m = re.search(rf"{key}=(\d+)", text)
        if m:
            result[key] = int(m.group(1))
    return result


def cos_sim_max_abs(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Same FP64 accumulation as SdxlGoldenAlignmentTests.ComputeAlignment."""
    x = a.detach().to(torch.float64).reshape(-1)
    y = b.detach().to(torch.float64).reshape(-1)
    assert x.numel() == y.numel()
    dot = torch.dot(x, y)
    denom = torch.sqrt(torch.dot(x, x) * torch.dot(y, y))
    cos = (dot / denom).item() if denom.item() > 0 else 0.0
    max_abs = torch.max(torch.abs(x - y)).item()
    return cos, max_abs


def reference_unet_time_embedding(raw_dir: Path, timesteps: list[float], post_silu: bool) -> torch.Tensor:
    """Diffusers Timesteps + TimestepEmbedding (UNet2DConditionModel.time_proj / time_embedding), FP32."""
    unet = raw_dir / "unet_fp16.safetensors"
    proj = Timesteps(num_channels=320, flip_sin_to_cos=True, downscale_freq_shift=0)
    emb = TimestepEmbedding(in_channels=320, time_embed_dim=1280, act_fn="silu")
    with torch.no_grad():
        emb.linear_1.weight.copy_(get_tensor(unet, "time_embedding.linear_1.weight", torch.float32))
        emb.linear_1.bias.copy_(get_tensor(unet, "time_embedding.linear_1.bias", torch.float32))
        emb.linear_2.weight.copy_(get_tensor(unet, "time_embedding.linear_2.weight", torch.float32))
        emb.linear_2.bias.copy_(get_tensor(unet, "time_embedding.linear_2.bias", torch.float32))
        t = torch.tensor(timesteps, dtype=torch.float32)
        y = emb(proj(t))
        if post_silu:
            y = F.silu(y)
    return y.to(torch.float32)


def reference_clip_layer0(
    raw_dir: Path, variant: str, token_ids: list[int], num_heads: int, head_dim: int,
    want_q: bool, attn_impl: str,
) -> torch.Tensor:
    """Transformers CLIPTextEmbeddings + CLIPEncoderLayer (Diffusers SDXL text encoder), BF16."""
    if variant == "clip_l":
        hidden, intermediate, weights_file = 768, 3072, "te1_fp16.safetensors"
        num_heads = num_heads or 12
    elif variant == "clip_g":
        hidden, intermediate, weights_file = 1280, 5120, "te2_fp16.safetensors"
        num_heads = num_heads or 20
    else:
        raise ValueError(variant)
    head_dim = head_dim or 64
    assert hidden == num_heads * head_dim

    cfg = CLIPTextConfig(
        vocab_size=49408, hidden_size=hidden, intermediate_size=intermediate,
        num_hidden_layers=12 if variant == "clip_l" else 32,
        num_attention_heads=num_heads, max_position_embeddings=77,
        hidden_act="quick_gelu", layer_norm_eps=1e-5, attention_dropout=0.0,
        bos_token_id=49406, eos_token_id=49407,
    )
    cfg._attn_implementation = attn_impl

    with torch.no_grad():
        embeddings = CLIPTextEmbeddings(cfg).to(torch.bfloat16)
        layer = CLIPEncoderLayer(cfg).to(torch.bfloat16)
        embeddings.load_state_dict(read_tensors(raw_dir / weights_file, "text_model.embeddings.", torch.bfloat16), strict=True)
        layer.load_state_dict(read_tensors(raw_dir / weights_file, "text_model.encoder.layers.0.", torch.bfloat16), strict=True)
        embeddings.eval()
        layer.eval()

        ids = torch.tensor([token_ids], dtype=torch.long)
        pos = torch.arange(token_ids.__len__(), dtype=torch.long).unsqueeze(0)
        x = embeddings(input_ids=ids, position_ids=pos)
        mask = create_causal_mask(cfg, x, attention_mask=None, past_key_values=None,
                                  position_ids=pos, allow_is_causal_skip=False)

        captured: dict[str, torch.Tensor] = {}
        layer.self_attn.q_proj.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("q", out.detach()))
        layer.self_attn.out_proj.register_forward_pre_hook(
            lambda _m, inp: captured.__setitem__("attn", inp[0].detach()))
        layer(x, attention_mask=mask)

    return captured["q" if want_q else "attn"].reshape(len(token_ids), hidden).to(torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=None, help="Directory holding unet_fp16/te1_fp16/te2_fp16.safetensors")
    parser.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager"],
                        help="Transformers CLIPAttention implementation (default: sdpa)")
    args = parser.parse_args()

    repo = find_repo_root()
    golden_path = repo / "tools" / "golden" / "sdxl" / "sdxl_golden.json"
    raw_dir = resolve_raw_dir(args.raw_dir)
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    print(f"torch={torch.__version__} diffusers={__import__('diffusers').__version__} "
          f"transformers={__import__('transformers').__version__} attn_impl={args.attn_impl}")
    print(f"raw_dir={raw_dir}")
    print(f"golden={golden_path} tensors={len(golden['tensors'])}")
    print(f"{'id':<30} {'cos_min':>9} {'CosSim':>11} {'MaxAbs':>11} {'max_abs':>9}  result")
    print("-" * 88)

    all_pass = True
    metrics = {}
    for entry in golden["tensors"]:
        tid = entry["id"]
        expected = decode_golden(entry)
        inp = parse_inputs(entry["inputs"])
        if tid == "unet_time_embedding_f32":
            ref = reference_unet_time_embedding(raw_dir, inp["timesteps"], post_silu=False)
        elif tid == "unet_time_embedding_silu_f32":
            ref = reference_unet_time_embedding(raw_dir, inp["timesteps"], post_silu=True)
        elif tid == "clip_l_layer0_q_bf16":
            ref = reference_clip_layer0(raw_dir, "clip_l", inp["token_ids"],
                                        inp.get("num_heads"), inp.get("head_dim"),
                                        want_q=True, attn_impl=args.attn_impl)
        elif tid == "clip_l_layer0_attn_bf16":
            ref = reference_clip_layer0(raw_dir, "clip_l", inp["token_ids"],
                                        inp.get("num_heads"), inp.get("head_dim"),
                                        want_q=False, attn_impl=args.attn_impl)
        elif tid == "clip_g_layer0_attn_bf16":
            ref = reference_clip_layer0(raw_dir, "clip_g", inp["token_ids"],
                                        inp.get("num_heads"), inp.get("head_dim"),
                                        want_q=False, attn_impl=args.attn_impl)
        else:
            raise KeyError(f"Unknown golden tensor id: {tid}")

        cos, max_abs = cos_sim_max_abs(ref, expected)
        ok = cos >= entry["cos_min"]
        all_pass &= ok
        metrics[tid] = {"cos_sim": cos, "max_abs": max_abs}
        print(f"{tid:<30} {entry['cos_min']:>9.6f} {cos:>11.8f} {max_abs:>11.4E} "
              f"{entry['max_abs']:>9.4g}  {'PASS' if ok else 'FAIL'}")

    print("-" * 88)
    print("ALL PASS" if all_pass else "FAILED: at least one tensor below CosSim threshold")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
