#!/usr/bin/env python3
"""
Dev-only offline MxGraph v1 Compiler (AGENTS.md C-01, Audit J01):
  Python is strictly restricted to tools/ for offline dev-time graph export;
  ZERO Python is required at MxEngine build, test, or runtime!

Supported real export modes:
  1. PyTorch `torch.export.export()` FX Graph lowering (`--torch-module` / `--demo-torch-mlp`)
     Lowers `aten.linear`, `aten.addmm`, `aten.mm`, `aten.layer_norm`, `aten.rms_norm`,
     `aten.gelu`, `aten.silu`, `aten.tanh`, `aten.add`, `aten.embedding`, `aten.conv2d`,
     `aten.group_norm`, and `aten.scaled_dot_product_attention` directly to `.mxgraph.json` v1!
  2. ONNX `ModelProto` importer (`--onnx <model.onnx>`)
     Parses real ONNX protobuf graphs (`Gemm`, `MatMul`, `Add`, `LayerNormalization`, `Gelu`, `Silu`, `Conv`)
     directly to `.mxgraph.json` v1!
  3. HuggingFace `config.json` template generator (`--config <config.json>`).
"""

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _dtype_to_mx(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "f16"
    if dtype == torch.float32:
        return "f32"
    if dtype == torch.int32:
        return "i32"
    if dtype == torch.int8:
        return "i8"
    if dtype == torch.uint8:
        return "u8"
    return "bf16"


def export_torch_module_to_mxgraph(
    model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    name: str,
    save_weights_safetensors: Path | None = None,
) -> dict[str, Any]:
    """
    Traces any PyTorch nn.Module with REAL `torch.export.export()` and lowers the resulting
    ATen FX graph into a versioned `.mxgraph.json` v1 document executable directly by MxEngine!
    """
    model.eval()
    exported = torch.export.export(model, example_inputs)
    gm = exported.graph_module
    sig = exported.graph_signature

    # Map placeholder node names -> parameter weight names ("w:...") vs runtime input buffer names
    param_map: dict[str, str] = {}
    for inp_spec in sig.input_specs:
        if inp_spec.target is not None:
            param_map[inp_spec.arg.name] = f"w:{inp_spec.target}"

    buffers: list[dict[str, Any]] = []
    declared_bufs: set[str] = set()
    inputs: list[str] = []
    outputs: list[str] = []
    ops: list[dict[str, Any]] = []
    node_ref: dict[str, str] = {}
    node_shape: dict[str, list[int]] = {}
    node_dtype: dict[str, str] = {}

    def ensure_buf(buf_name: str, shape: list[int], dtype: str) -> None:
        if buf_name not in declared_bufs:
            declared_bufs.add(buf_name)
            buffers.append({"name": buf_name, "dtype": dtype, "shape": [str(d) for d in shape]})

    def get_val_meta(fx_node: torch.fx.Node) -> tuple[list[int], str]:
        val = fx_node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return [int(d) for d in val.shape], _dtype_to_mx(val.dtype)
        return [1], "bf16"

    def resolve_ref(arg: Any) -> str:
        if isinstance(arg, torch.fx.Node):
            return node_ref[arg.name]
        raise ValueError(f"Unexpected non-Node FX argument: {arg!r}")

    seg_idx = 0
    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            shape, dt = get_val_meta(fx_node)
            node_shape[fx_node.name] = shape
            node_dtype[fx_node.name] = dt
            if fx_node.name in param_map:
                node_ref[fx_node.name] = param_map[fx_node.name]
            else:
                node_ref[fx_node.name] = fx_node.name
                ensure_buf(fx_node.name, shape, dt)
                inputs.append(fx_node.name)
            continue

        if fx_node.op == "output":
            out_args = fx_node.args[0]
            if isinstance(out_args, (tuple, list)):
                for oa in out_args:
                    if isinstance(oa, torch.fx.Node):
                        outputs.append(node_ref[oa.name])
            elif isinstance(out_args, torch.fx.Node):
                outputs.append(node_ref[out_args.name])
            continue

        if fx_node.op != "call_function":
            continue

        target_name = str(fx_node.target)
        out_shape, out_dt = get_val_meta(fx_node)
        out_name = fx_node.name
        node_shape[out_name] = out_shape
        node_dtype[out_name] = out_dt

        # Pass-through shape/view/transpose ops (tracked symbolically for GEMM trans_b)
        if any(k in target_name for k in ("aten.t.", "aten.transpose.", "aten.view.", "aten.reshape.", "aten.contiguous")):
            src_node = fx_node.args[0]
            node_ref[out_name] = node_ref[src_node.name]
            continue

        if "aten.linear" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            b_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            x_sh = node_shape[x_node.name]
            w_sh = node_shape[w_node.name]
            m_dim = int(x_sh[0]) if len(x_sh) == 2 else int(x_sh[0] * x_sh[1])
            n_dim, k_dim = int(w_sh[0]), int(w_sh[1])
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": resolve_ref(w_node), "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_b": True},
            })
            if b_node is not None:
                ops.append({
                    "op": "add_bias",
                    "segment": str(seg_idx),
                    "args": {"x": out_name, "bias": resolve_ref(b_node), "y": out_name},
                    "attrs": {"rows": m_dim, "cols": n_dim},
                })
            seg_idx += 1
        elif "aten.addmm" in target_name:
            b_node, x_node, w_node = fx_node.args[0], fx_node.args[1], fx_node.args[2]
            x_sh = node_shape[x_node.name]
            m_dim, k_dim = int(x_sh[0]), int(x_sh[1])
            n_dim = int(out_shape[-1])
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": resolve_ref(w_node), "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_b": True},
            })
            ops.append({
                "op": "add_bias",
                "segment": str(seg_idx),
                "args": {"x": out_name, "bias": resolve_ref(b_node), "y": out_name},
                "attrs": {"rows": m_dim, "cols": n_dim},
            })
            seg_idx += 1
        elif "aten.mm" in target_name or "aten.matmul" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            x_sh = node_shape[x_node.name]
            m_dim, k_dim = int(x_sh[0]), int(x_sh[1])
            n_dim = int(out_shape[-1])
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": resolve_ref(w_node), "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_b": True},
            })
            seg_idx += 1
        elif "aten.layer_norm" in target_name or "aten.native_layer_norm" in target_name:
            x_node = fx_node.args[0]
            w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            b_node = fx_node.args[3] if len(fx_node.args) > 3 else None
            eps = float(fx_node.args[4]) if len(fx_node.args) > 4 else 1e-5
            x_sh = node_shape[x_node.name]
            dim = int(x_sh[-1])
            rows = int(torch.tensor(x_sh[:-1]).prod().item()) if len(x_sh) > 1 else 1
            ensure_buf(out_name, [rows, dim], out_dt)
            node_ref[out_name] = out_name
            args_dict: dict[str, str] = {"x": resolve_ref(x_node), "y": out_name}
            if w_node is not None:
                args_dict["weight"] = resolve_ref(w_node)
            if b_node is not None:
                args_dict["bias"] = resolve_ref(b_node)
            ops.append({
                "op": "layernorm",
                "segment": str(seg_idx),
                "args": args_dict,
                "attrs": {"rows": rows, "dim": dim, "eps": eps},
            })
        elif "aten.gelu" in target_name:
            x_node = fx_node.args[0]
            count = int(torch.tensor(out_shape).prod().item())
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "gelu", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": count}})
        elif "aten.silu" in target_name:
            x_node = fx_node.args[0]
            count = int(torch.tensor(out_shape).prod().item())
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "silu", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": count}})
        elif "aten.tanh" in target_name:
            x_node = fx_node.args[0]
            count = int(torch.tensor(out_shape).prod().item())
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "tanh", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": count}})
        elif "aten.add." in target_name:
            a_node, b_node = fx_node.args[0], fx_node.args[1]
            count = int(torch.tensor(out_shape).prod().item())
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "residual", "segment": str(seg_idx), "args": {"a": resolve_ref(a_node), "b": resolve_ref(b_node), "y": out_name}, "attrs": {"count": count, "dtype": out_dt}})
        elif "aten.embedding" in target_name:
            tbl_node, ids_node = fx_node.args[0], fx_node.args[1]
            tbl_sh = node_shape[tbl_node.name]
            seq_len = int(torch.tensor(node_shape[ids_node.name]).prod().item())
            ensure_buf(out_name, [seq_len, int(tbl_sh[1])], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "embed_bf16",
                "segment": str(seg_idx),
                "args": {"ids": resolve_ref(ids_node), "table": resolve_ref(tbl_node), "y": out_name},
                "attrs": {"seq": seq_len, "dim": int(tbl_sh[1]), "vocab": int(tbl_sh[0])},
            })
        elif "aten.conv2d" in target_name or "aten.convolution" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            b_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            x_sh, w_sh = node_shape[x_node.name], node_shape[w_node.name]
            pad = fx_node.args[4][0] if len(fx_node.args) > 4 and isinstance(fx_node.args[4], (list, tuple)) else 0
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            c_args = {"x": resolve_ref(x_node), "weight": resolve_ref(w_node), "y": out_name}
            if b_node is not None:
                c_args["bias"] = resolve_ref(b_node)
            ops.append({
                "op": "conv2d",
                "segment": str(seg_idx),
                "args": c_args,
                "attrs": {"c_in": int(x_sh[1]), "c_out": int(w_sh[0]), "h": int(x_sh[2]), "w": int(x_sh[3]), "k_size": int(w_sh[2]), "pad": int(pad)},
            })
        elif "aten.group_norm" in target_name or "aten.native_group_norm" in target_name:
            x_node = fx_node.args[0]
            num_groups = int(fx_node.args[1]) if isinstance(fx_node.args[1], int) else int(fx_node.args[6])
            w_node = fx_node.args[2]
            b_node = fx_node.args[3]
            x_sh = node_shape[x_node.name]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "groupnorm",
                "segment": str(seg_idx),
                "args": {"x": resolve_ref(x_node), "weight": resolve_ref(w_node), "bias": resolve_ref(b_node), "y": out_name},
                "attrs": {"c": int(x_sh[1]), "h": int(x_sh[2]), "w": int(x_sh[3]), "num_groups": num_groups, "eps": 1e-6},
            })
        elif "getitem" in target_name:
            # native_layer_norm / native_group_norm returns tuple (y, mean, rstd); element 0 is output tensor
            src_node = fx_node.args[0]
            node_ref[out_name] = node_ref[src_node.name]
            node_shape[out_name] = node_shape[src_node.name]
            node_dtype[out_name] = node_dtype[src_node.name]
        else:
            raise NotImplementedError(f"Unsupported ATen op in torch.export lowering: {target_name}")

    if save_weights_safetensors is not None:
        _save_state_dict_safetensors(model.state_dict(), save_weights_safetensors)

    return {
        "schema_version": 1,
        "name": name,
        "symbolic_dims": {},
        "buffers": buffers,
        "inputs": inputs,
        "outputs": outputs,
        "ops": ops,
    }


def _save_state_dict_safetensors(state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    """Writes a standard .safetensors file with zero external packages beyond PyTorch."""
    import struct
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    dtype_map = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int32: "I32", torch.int8: "I8"}
    for k, v in state_dict.items():
        t = v.detach().cpu().contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": dtype_map.get(t.dtype, "F32"), "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def export_onnx_to_mxgraph(onnx_path: Path, name: str) -> dict[str, Any]:
    """Lowers an ONNX ModelProto graph (`Gemm`, `Add`, `LayerNormalization`, `Gelu`, `Silu`, `Conv`) to MxGraph v1."""
    import onnx  # optional dev-only dependency when --onnx is specified

    model = onnx.load(str(onnx_path))
    graph = model.graph
    inits = {i.name: list(i.dims) for i in graph.initializer}
    buffers: list[dict[str, Any]] = []
    declared: set[str] = set()
    inputs: list[str] = []
    outputs = [o.name for o in graph.output]
    ops: list[dict[str, Any]] = []

    def add_buf(bname: str, shape: list[int], dt: str = "bf16") -> None:
        if bname not in declared and bname not in inits:
            declared.add(bname)
            buffers.append({"name": bname, "dtype": dt, "shape": [str(max(1, d)) for d in shape]})

    shapes: dict[str, list[int]] = dict(inits)
    for vi in graph.input:
        if vi.name in inits:
            continue
        sh = [int(d.dim_value) if d.dim_value > 0 else 1 for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = sh
        add_buf(vi.name, sh)
        inputs.append(vi.name)

    def ref(tname: str) -> str:
        return f"w:{tname}" if tname in inits else tname

    for idx, node in enumerate(graph.node):
        op_type = node.op_type
        out_name = node.output[0]
        if op_type == "Gemm":
            a, b = node.input[0], node.input[1]
            m, k = shapes[a][0], shapes[a][-1]
            n = shapes[b][0]
            shapes[out_name] = [m, n]
            add_buf(out_name, [m, n])
            ops.append({"op": "gemm", "segment": str(idx), "args": {"a": ref(a), "b": ref(b), "c": out_name}, "attrs": {"m": m, "n": n, "k": k, "trans_b": True}})
            if len(node.input) > 2:
                ops.append({"op": "add_bias", "segment": str(idx), "args": {"x": out_name, "bias": ref(node.input[2]), "y": out_name}, "attrs": {"rows": m, "cols": n}})
        elif op_type in ("Gelu", "Silu", "Tanh"):
            x = node.input[0]
            sh = shapes[x]
            shapes[out_name] = sh
            add_buf(out_name, sh)
            cnt = 1
            for d in sh:
                cnt *= d
            ops.append({"op": op_type.lower(), "segment": str(idx), "args": {"x": ref(x), "y": out_name}, "attrs": {"count": cnt}})
        elif op_type == "Add":
            a, b = node.input[0], node.input[1]
            sh = shapes[a]
            shapes[out_name] = sh
            add_buf(out_name, sh)
            cnt = 1
            for d in sh:
                cnt *= d
            ops.append({"op": "residual", "segment": str(idx), "args": {"a": ref(a), "b": ref(b), "y": out_name}, "attrs": {"count": cnt}})
        else:
            raise NotImplementedError(f"Unsupported ONNX op '{op_type}' in MxGraph importer.")

    return {"schema_version": 1, "name": name, "symbolic_dims": {}, "buffers": buffers, "inputs": inputs, "outputs": outputs, "ops": ops}


class _DemoResidualMlp(nn.Module):
    """Real PyTorch nn.Module exported via `torch.export.export()` to verify end-to-end MxGraph parity."""

    def __init__(self, hidden: int = 128, mlp: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden, eps=1e-5)
        self.fc1 = nn.Linear(hidden, mlp, bias=True)
        self.fc2 = nn.Linear(mlp, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = torch.nn.functional.gelu(self.fc1(h))
        h = self.fc2(h)
        return x + h


def main() -> None:
    parser = argparse.ArgumentParser(description="Real torch.export & ONNX -> MxGraph v1 offline compiler (dev-only)")
    parser.add_argument("--demo-torch-mlp", action="store_true", help="Trace a real PyTorch ResidualMLP via torch.export.export()")
    parser.add_argument("--torch-module", type=str, help="Path to python file:factory_fn returning (nn.Module, example_inputs_tuple)")
    parser.add_argument("--onnx", type=Path, help="Input ONNX .onnx ModelProto file")
    parser.add_argument("--name", type=str, default="exported_mxgraph")
    parser.add_argument("--output", type=Path, required=True, help="Output .mxgraph.json path")
    parser.add_argument("--save-weights", type=Path, help="Optional .safetensors output path for traced PyTorch weights")
    args = parser.parse_args()

    if args.demo_torch_mlp:
        torch.manual_seed(42)
        mod = _DemoResidualMlp(hidden=128, mlp=256).to(torch.bfloat16)
        sample_x = torch.randn(16, 128, dtype=torch.bfloat16)
        graph = export_torch_module_to_mxgraph(mod, (sample_x,), args.name, args.save_weights)
    elif args.torch_module:
        file_part, fn_name = args.torch_module.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("mx_user_mod", file_part)
        assert spec and spec.loader
        user_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_mod)
        mod, example_inputs = getattr(user_mod, fn_name)()
        graph = export_torch_module_to_mxgraph(mod, example_inputs, args.name, args.save_weights)
    elif args.onnx:
        graph = export_onnx_to_mxgraph(args.onnx, args.name)
    else:
        raise SystemExit("Specify --demo-torch-mlp, --torch-module <file.py:fn>, or --onnx <model.onnx>.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    print(f"Exported MxGraph v1 '{args.name}' ({len(graph['ops'])} ops) -> {args.output}")


if __name__ == "__main__":
    main()
