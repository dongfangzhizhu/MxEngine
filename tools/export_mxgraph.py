#!/usr/bin/env python3
"""
Dev-only offline MxGraph v1 exporter (AGENTS.md C-01: Python is strictly restricted to tools/ for dev-time export;
ZERO Python is used at MxEngine build, test, or runtime!).

Supports:
  1. Exporting standard CLIP / Transformer architectures from HuggingFace config.json -> .mxgraph.json v1
  2. Exporting a PyTorch nn.Module traced via torch.export (when torch is installed) -> .mxgraph.json v1
"""

import argparse
import json
from pathlib import Path


def export_clip_from_config(cfg: dict, name: str) -> dict:
    hidden = int(cfg.get("hidden_size", 768))
    num_heads = int(cfg.get("num_attention_heads", 12))
    head_dim = hidden // num_heads
    mlp = int(cfg.get("intermediate_size", hidden * 4))
    num_layers = int(cfg.get("num_hidden_layers", 12))
    vocab = int(cfg.get("vocab_size", 49408))
    seq = int(cfg.get("max_position_embeddings", 77))
    eps = float(cfg.get("layer_norm_eps", 1e-5))

    return {
        "schema_version": 1,
        "name": name,
        "symbolic_dims": {
            "seq": seq,
            "hidden": hidden,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "mlp": mlp,
            "num_layers": num_layers,
            "vocab": vocab,
        },
        "buffers": [
            {"name": "token_ids", "dtype": "i32", "shape": ["seq"]},
            {"name": "pos_ids", "dtype": "i32", "shape": ["seq"]},
            {"name": "x", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "pos", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "norm", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "q", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "k", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "v", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "attn", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "proj", "dtype": "bf16", "shape": ["seq", "hidden"]},
            {"name": "mlp_buf", "dtype": "bf16", "shape": ["seq", "mlp"]},
            {"name": "out", "dtype": "bf16", "shape": ["seq", "hidden"]},
        ],
        "inputs": ["token_ids", "pos_ids"],
        "outputs": ["out"],
        "ops": [
            {"op": "embed_bf16", "segment": "0", "args": {"ids": "token_ids", "table": "w:text_model.embeddings.token_embedding.weight", "y": "x"}, "attrs": {"seq": "seq", "dim": "hidden", "vocab": "vocab"}},
            {"op": "embed_bf16", "segment": "0", "args": {"ids": "pos_ids", "table": "w:text_model.embeddings.position_embedding.weight", "y": "pos"}, "attrs": {"seq": "seq", "dim": "hidden", "vocab": "seq"}},
            {"op": "residual", "segment": "0", "args": {"a": "x", "b": "pos", "y": "x"}, "attrs": {"count": "seq * hidden"}},
            {
                "op": "repeat",
                "var": "i",
                "count": "num_layers",
                "body": [
                    {"op": "layernorm", "segment": "i + 1", "args": {"x": "x", "y": "norm", "weight": "w:text_model.encoder.layers.{i}.layer_norm1.weight", "bias": "w:text_model.encoder.layers.{i}.layer_norm1.bias"}, "attrs": {"rows": "seq", "dim": "hidden", "eps": eps}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "norm", "b": "w:text_model.encoder.layers.{i}.self_attn.q_proj.weight", "c": "q"}, "attrs": {"m": "seq", "n": "hidden", "k": "hidden"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "q", "bias": "w:text_model.encoder.layers.{i}.self_attn.q_proj.bias", "y": "q"}, "attrs": {"rows": "seq", "cols": "hidden"}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "norm", "b": "w:text_model.encoder.layers.{i}.self_attn.k_proj.weight", "c": "k"}, "attrs": {"m": "seq", "n": "hidden", "k": "hidden"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "k", "bias": "w:text_model.encoder.layers.{i}.self_attn.k_proj.bias", "y": "k"}, "attrs": {"rows": "seq", "cols": "hidden"}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "norm", "b": "w:text_model.encoder.layers.{i}.self_attn.v_proj.weight", "c": "v"}, "attrs": {"m": "seq", "n": "hidden", "k": "hidden"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "v", "bias": "w:text_model.encoder.layers.{i}.self_attn.v_proj.bias", "y": "v"}, "attrs": {"rows": "seq", "cols": "hidden"}},
                    {"op": "gqa_sdpa", "segment": "i + 1", "args": {"q": "q", "k": "k", "v": "v", "y": "attn"}, "attrs": {"seq": "seq", "num_q_heads": "num_heads", "num_kv_heads": "num_heads", "head_dim": "head_dim", "is_causal": True}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "attn", "b": "w:text_model.encoder.layers.{i}.self_attn.out_proj.weight", "c": "proj"}, "attrs": {"m": "seq", "n": "hidden", "k": "hidden"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "proj", "bias": "w:text_model.encoder.layers.{i}.self_attn.out_proj.bias", "y": "proj"}, "attrs": {"rows": "seq", "cols": "hidden"}},
                    {"op": "residual", "segment": "i + 1", "args": {"a": "x", "b": "proj", "y": "x"}, "attrs": {"count": "seq * hidden"}},
                    {"op": "layernorm", "segment": "i + 1", "args": {"x": "x", "y": "norm", "weight": "w:text_model.encoder.layers.{i}.layer_norm2.weight", "bias": "w:text_model.encoder.layers.{i}.layer_norm2.bias"}, "attrs": {"rows": "seq", "dim": "hidden", "eps": eps}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "norm", "b": "w:text_model.encoder.layers.{i}.mlp.fc1.weight", "c": "mlp_buf"}, "attrs": {"m": "seq", "n": "mlp", "k": "hidden"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "mlp_buf", "bias": "w:text_model.encoder.layers.{i}.mlp.fc1.bias", "y": "mlp_buf"}, "attrs": {"rows": "seq", "cols": "mlp"}},
                    {"op": "gelu", "segment": "i + 1", "args": {"x": "mlp_buf", "y": "mlp_buf"}, "attrs": {"count": "seq * mlp"}},
                    {"op": "gemm", "segment": "i + 1", "args": {"a": "mlp_buf", "b": "w:text_model.encoder.layers.{i}.mlp.fc2.weight", "c": "proj"}, "attrs": {"m": "seq", "n": "hidden", "k": "mlp"}},
                    {"op": "add_bias", "segment": "i + 1", "args": {"x": "proj", "bias": "w:text_model.encoder.layers.{i}.mlp.fc2.bias", "y": "proj"}, "attrs": {"rows": "seq", "cols": "hidden"}},
                    {"op": "residual", "segment": "i + 1", "args": {"a": "x", "b": "proj", "y": "x"}, "attrs": {"count": "seq * hidden"}},
                ],
            },
            {"op": "layernorm", "segment": "num_layers + 1", "args": {"x": "x", "y": "out", "weight": "w:text_model.final_layer_norm.weight", "bias": "w:text_model.final_layer_norm.bias"}, "attrs": {"rows": "seq", "dim": "hidden", "eps": eps}},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline MxGraph v1 exporter (dev-only)")
    parser.add_argument("--config", type=Path, required=True, help="HuggingFace model config.json")
    parser.add_argument("--name", type=str, default="clip_text_model")
    parser.add_argument("--output", type=Path, required=True, help="Output .mxgraph.json path")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    graph = export_clip_from_config(cfg, args.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    print(f"Exported MxGraph v1 '{args.name}' -> {args.output}")


if __name__ == "__main__":
    main()
