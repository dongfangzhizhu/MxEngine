#!/usr/bin/env python3
"""
Dev-only offline Multi-Pass MxGraph v1 Compiler (AGENTS.md C-01, Audit J01, P0-2):
  Python is strictly restricted to tools/ for offline dev-time graph export;
  ZERO Python is required at MxEngine build, test, or runtime!

Multi-pass compilation pipeline:
  Pass 1 — Pattern Fusion & Strict Layout Tracking:
    - Lowers PyTorch `torch.export.export()` ATen FX graphs directly to `.mxgraph.json` v1.
    - Full operator coverage:
        * Linear/GEMM: aten.linear, aten.addmm, aten.mm, aten.matmul, aten.bmm
        * Normalization: aten.layer_norm / native_layer_norm, aten.rms_norm, aten.group_norm / native_group_norm
        * Attention (fused MHA): view([B,S,H,D]) + transpose(1,2) + aten.scaled_dot_product_attention + transpose(1,2) + reshape
          -> lowers to `sdpa` (self-attn), `gqa_sdpa` (causal/GQA), or `cross_attn` (seq_q != seq_kv)
        * Convolution & Spatial: aten.conv2d / convolution (1D, 2D stride=1 & stride=2, 3D), aten.upsample_nearest2d
        * Activations & Elementwise: aten.gelu, aten.silu, aten.tanh, aten.add, aten.sub, aten.rsub, aten.mul, aten.div,
          aten.cat, aten.chunk, aten.split, aten.slice, aten.embedding, aten.sin, aten.cos, aten.softmax
        * Scalar arithmetic (`x + s`, `x - s`, `s - x`) lowers to `elem_binary_bc(broadcast=scalar)` plus a
          versioned `init: "fill:<value>"` constant buffer (Audit P1-4).
        * Batched matmul `B > 1` lowers to per-batch `gemm` ops operating on zero-copy `alias_of` slice views
          (including transposed A/B operands consumed directly as `trans_a`/`trans_b`; Audit P1-4).
        * Explicit Layout Transforms: 2D matrix transpose and NCHW<->NHWC permute emit EXPLICIT `transpose_2d` ops;
          general N-D `permute`/`transpose`, `slice`, `softmax(axis)` and N-D broadcast binary emit native
          `permute`/`slice`/`softmax`/`elem_binary_nd` primitives (rank <= 8). Layout transforms are NEVER silently dropped!
  Pass 2 — Symbolic Shape Propagation & Static Liveness Buffer Aliasing:
    - Computes exact [first_def, last_use] intervals over intermediate buffers and emits `alias_of` buffer reuse slots.

Real export CLI modes:
  --diffusers-unet     Export a real `diffusers.UNet2DConditionModel` via `torch.export.export()`
  --diffusers-dit      Export a real multi-layer DiT (RMSNorm + MHA SDPA + SwiGLU) via `torch.export.export()`
  --torch-module       Export any user `file.py:factory_fn` returning `(nn.Module, example_inputs)`
  --onnx               Import ONNX ModelProto graph (`Gemm` transA/transB/alpha/beta/C, `MatMul`, `Add`/`Sub`/`Mul`/`Div`, `Softmax`, `LayerNormalization`, `Gelu`, `Silu`, `Tanh`, `Conv`, `Transpose`)
  --demo-torch-mlp     Export minimal ResidualMLP (smoke)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _dtype_to_mx(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "f16"
    if dtype == torch.float32:
        return "f32"
    if dtype == torch.bool:
        return "bool"
    if dtype == torch.int32:
        return "i32"
    if dtype == torch.int8:
        return "i8"
    if dtype == torch.uint8:
        return "u8"
    return "bf16"


def _fill_init(value: float) -> str:
    """Encodes a compile-time scalar as a versioned MxGraph scalar buffer init (`fill:<value>`)."""
    if not math.isfinite(value):
        raise NotImplementedError(f"Cannot encode non-finite scalar constant {value} as MxGraph buffer init.")
    return f"fill:{float(value)!r}"


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _is_trivial_perm(shape: list[int], perm: list[int]) -> bool:
    """True iff all dimensions with size > 1 remain in strictly increasing relative order."""
    non_unit_orig = [i for i, d in enumerate(shape) if d > 1]
    non_unit_after = [p for p in perm if shape[p] > 1]
    return non_unit_orig == non_unit_after


def _detect_2d_transpose_dims(shape: list[int], perm: list[int]) -> tuple[int, int] | None:
    """
    Checks whether `perm` on `shape` is equivalent to a contiguous 2D matrix transpose `[R, C] -> [C, R]`.
    This covers:
      - 2D `[R, C] -> perm(1, 0)`
      - 3D `[1, R, C] -> perm(0, 2, 1)`
      - 4D NCHW -> NHWC `[1, C, H, W] -> perm(0, 2, 3, 1)` (i.e. `[C, H*W] -> [H*W, C]`)
      - 4D NHWC -> NCHW `[1, H, W, C] -> perm(0, 3, 1, 2)` (i.e. `[H*W, C] -> [C, H*W]`)
    Returns `(rows, cols)` before transpose, or `None` if not a contiguous 2D transpose!
    """
    non_unit_order = [p for p in perm if shape[p] > 1]
    if len(non_unit_order) < 2:
        return None
    # Split into two contiguous ascending blocks where the second block moved strictly before the first
    # e.g. [0, 1, 2] -> [1, 2, 0] (blocks [1,2] and [0]) or [2, 0, 1] (blocks [2] and [0,1])
    orig = sorted(non_unit_order)
    for split in range(1, len(non_unit_order)):
        first_block = non_unit_order[:split]
        second_block = non_unit_order[split:]
        if second_block + first_block == orig:
            rows = _numel([shape[i] for i in second_block])
            cols = _numel([shape[i] for i in first_block])
            return rows, cols
    return None


def _broadcast_shapes(a: list[int], b: list[int]) -> tuple[list[int], list[int], list[int]] | None:
    """Right-aligned numpy/ONNX broadcast; returns padded (a_shape, b_shape, out_shape) or None."""
    rank = max(len(a), len(b))
    a_pad = [1] * (rank - len(a)) + [int(d) for d in a]
    b_pad = [1] * (rank - len(b)) + [int(d) for d in b]
    out = []
    for x, y in zip(a_pad, b_pad):
        if x != y and x != 1 and y != 1:
            return None
        out.append(max(x, y))
    return a_pad, b_pad, out


def _emit_elem_binary_nd(
    ops: list[dict[str, Any]],
    out_name: str,
    a_ref: str,
    b_ref: str,
    a_sh: list[int],
    b_sh: list[int],
    out_sh: list[int],
    dtype: str,
    op_kind: str,
    seg: int,
) -> None:
    """Emits the general N-D broadcast binary primitive (rank <= 8)."""
    bc = _broadcast_shapes(a_sh, b_sh)
    if bc is None or len(bc[0]) > 8 or dtype not in ("f32", "bf16"):
        raise NotImplementedError(f"Unsupported N-D broadcast {a_sh} vs {b_sh} (dtype={dtype})")
    a_pad, b_pad, expected = bc
    if expected != [int(d) for d in out_sh]:
        raise NotImplementedError(f"Broadcast result shape mismatch: {expected} vs {out_sh}")
    ops.append({
        "op": "elem_binary_nd",
        "segment": str(seg),
        "args": {"a": a_ref, "b": b_ref, "y": out_name},
        "attrs": {
            "rank": len(expected),
            "a_shape": a_pad,
            "b_shape": b_pad,
            "out_shape": expected,
            "dtype": dtype,
            "op_kind": op_kind,
        },
    })


def _run_liveness_buffer_aliasing(
    buffers: list[dict[str, Any]],
    inputs: list[str],
    outputs: list[str],
    ops: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Pass 2: Static liveness analysis & buffer aliasing.
    Computes exact [first_def, last_use] intervals for every intermediate activation buffer
    and reuses dead buffers of identical dtype & element count via `alias_of`.
    """
    pinned = set(inputs) | set(outputs)
    buf_by_name = {b["name"]: b for b in buffers}
    first_def: dict[str, int] = {}
    last_use: dict[str, int] = {}

    for idx, op in enumerate(ops):
        args = op.get("args") or {}
        for k, v in args.items():
            if not isinstance(v, str) or v.startswith("w:") or v not in buf_by_name:
                continue
            if k in ("y", "c", "dst", "q", "k", "v") and v not in first_def:
                first_def[v] = idx
            if v not in first_def:
                first_def[v] = idx
            last_use[v] = idx

    # Greedy interval coloring over non-pinned intermediate buffers of matching (dtype, numel)
    free_pools: dict[tuple[str, int], list[tuple[int, str]]] = {}
    aliased_count = 0
    bytes_saved = 0
    dt_bytes = {"f32": 4, "i32": 4, "bf16": 2, "f16": 2, "i8": 1, "u8": 1}

    for b in buffers:
        bname = b["name"]
        if bname in pinned or b.get("init") or b.get("alias_of"):
            continue
        if bname not in first_def:
            continue
        start = first_def[bname]
        end = last_use.get(bname, start)
        try:
            cnt = _numel([int(s) for s in b["shape"]])
        except ValueError:
            continue
        key = (b["dtype"], cnt)
        pool = free_pools.setdefault(key, [])
        reused_target: str | None = None
        for pi, (avail_after, canonical_name) in enumerate(pool):
            if avail_after < start:
                reused_target = canonical_name
                pool[pi] = (end, canonical_name)
                break
        if reused_target is not None:
            b["alias_of"] = reused_target
            b["offset_elems"] = "0"
            aliased_count += 1
            bytes_saved += cnt * dt_bytes.get(b["dtype"], 2)
        else:
            pool.append((end, bname))

    return {"aliased_buffers": aliased_count, "bytes_saved": bytes_saved}


def export_torch_module_to_mxgraph(
    model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    name: str,
    save_weights_safetensors: Path | None = None,
    dynamic_shapes: Any | None = None,
) -> dict[str, Any]:
    """
    Traces any PyTorch nn.Module with REAL `torch.export.export()` and lowers the resulting
    ATen FX graph via Multi-Pass Compilation (Pass 1: Pattern Fusion & Strict Layout Tracking;
    Pass 2: Symbolic Shape Propagation & Static Liveness Buffer Aliasing) into `.mxgraph.json` v1!
    """
    model.eval()
    export_kwargs: dict[str, Any] = {}
    if dynamic_shapes is not None:
        export_kwargs["dynamic_shapes"] = dynamic_shapes
    exported = torch.export.export(model, example_inputs, **export_kwargs)
    gm = exported.graph_module
    sig = exported.graph_signature

    # Map placeholder node names -> parameter/buffer weight names ("w:...") vs runtime input buffer names
    param_map: dict[str, str] = {}
    const_tensors: dict[str, torch.Tensor] = {}
    for inp_spec in sig.input_specs:
        if inp_spec.target is not None:
            param_map[inp_spec.arg.name] = f"w:{inp_spec.target}"
            if inp_spec.target in exported.state_dict:
                const_tensors[inp_spec.target] = exported.state_dict[inp_spec.target]
            elif inp_spec.target in exported.constants:
                const_tensors[inp_spec.target] = exported.constants[inp_spec.target]

    buffers: list[dict[str, Any]] = []
    declared_bufs: set[str] = set()
    inputs: list[str] = []
    outputs: list[str] = []
    ops: list[dict[str, Any]] = []
    symbolic_dims: dict[str, int] = {}

    node_ref: dict[str, str] = {}
    node_shape: dict[str, list[int]] = {}
    node_dtype: dict[str, str] = {}
    # Strict layout tracking: records any unconsumed non-trivial transpose/permute on an FX node!
    # Entry kinds:
    #   ("weight_t", orig_node_name)            -> 2D weight transpose consumed by addmm/mm
    #   ("mha_bhsd", orig_node_name, B, S, H, D) -> [B, S, H, D] -> transpose(1,2) -> [B, H, S, D] consumed by SDPA
    #   ("sdpa_bhsd", orig_node_name, B, S, H, D) -> output of SDPA in [B, H, S, D] awaiting transpose(1,2) back to [B, S, H, D]
    node_layout: dict[str, tuple[Any, ...]] = {}
    # Track chunk/split tuples so getitem(chunk_node, idx) resolves cleanly
    node_tuple: dict[str, list[tuple[str, list[int], str]]] = {}

    def ensure_buf(buf_name: str, shape: list[int], dtype: str, init: str | None = None) -> None:
        if buf_name not in declared_bufs:
            declared_bufs.add(buf_name)
            # bool tensors are stored as u8 (0/1) buffers; cast u8->f32 + arithmetic lowers masks.
            decl_dtype = "u8" if dtype == "bool" else dtype
            entry: dict[str, Any] = {"name": buf_name, "dtype": decl_dtype, "shape": [str(max(1, int(d))) for d in shape]}
            if init is not None:
                entry["init"] = init
            buffers.append(entry)

    def ensure_alias(alias_name: str, shape: list[int], dtype: str, parent: str, offset_elems: int) -> None:
        """Declares a zero-copy sub-buffer view (`alias_of` + `offset_elems`, MxGraph v1, Audit P0-2/P1-4).
        `parent` may be an activation buffer or a `w:<tensor>` weight reference (compiled to a GPU slice view)."""
        if alias_name not in declared_bufs:
            if parent.startswith("w:") and len(parent) <= 2:
                raise NotImplementedError(f"Alias buffer '{alias_name}' has empty weight parent.")
            declared_bufs.add(alias_name)
            buffers.append({
                "name": alias_name,
                "dtype": dtype,
                "shape": [str(max(1, int(d))) for d in shape],
                "alias_of": parent,
                "offset_elems": str(int(offset_elems)),
            })

    def emit_scalar_binary(
        src_ref: str,
        dst_name: str,
        dst_shape: list[int],
        dst_dt: str,
        factor: float,
        op_kind: str,
        seg: int,
    ) -> None:
        """Lower `dst = src <op_kind> factor` via native elem_binary_bc(broadcast=scalar) with a `fill:` constant."""
        if dst_dt not in ("f32", "bf16"):
            raise NotImplementedError(f"Scalar {op_kind} unsupported for dtype {dst_dt}.")
        cols = int(dst_shape[-1])
        rows = max(1, _numel(dst_shape) // cols)
        const_name = f"{dst_name}_k_{op_kind}"
        ensure_buf(dst_name, dst_shape, dst_dt)
        ensure_buf(const_name, [1], dst_dt, init=_fill_init(factor))
        node_ref[dst_name] = dst_name
        ops.append({
            "op": "elem_binary_bc",
            "segment": str(seg),
            "args": {"a": src_ref, "b": const_name, "y": dst_name},
            "attrs": {"rows": rows, "cols": cols, "dtype": dst_dt, "op_kind": op_kind, "broadcast": "scalar"},
        })

    def get_val_meta(fx_node: torch.fx.Node) -> tuple[list[int], str]:
        val = fx_node.meta.get("val")
        if isinstance(val, torch.Tensor):
            concrete_shape: list[int] = []
            for d in val.shape:
                if isinstance(d, torch.SymInt):
                    hint = int(d.node.hint)
                    sym_name = str(d)
                    if sym_name.isidentifier():
                        symbolic_dims[sym_name] = hint
                    concrete_shape.append(hint)
                else:
                    concrete_shape.append(int(d))
            return concrete_shape, _dtype_to_mx(val.dtype)
        return [1], "bf16"

    def resolve_ref(arg: Any) -> str:
        if isinstance(arg, torch.fx.Node):
            if arg.name in node_layout and node_layout[arg.name][0] not in ("contiguous",):
                raise NotImplementedError(
                    f"Unconsumed non-contiguous layout '{node_layout[arg.name]}' on node '{arg.name}'; "
                    f"refusing to silently drop layout transform!"
                )
            return node_ref[arg.name]
        raise ValueError(f"Unexpected non-Node FX argument: {arg!r}")

    def emit_transpose_2d(src_ref: str, dst_name: str, rows: int, cols: int, dtype: str, seg: int) -> None:
        ensure_buf(dst_name, [cols, rows], dtype)
        ops.append({
            "op": "transpose_2d",
            "segment": str(seg),
            "args": {"x": src_ref, "y": dst_name},
            "attrs": {"rows": rows, "cols": cols, "dtype": dtype},
        })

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
                        outputs.append(resolve_ref(oa))
            elif isinstance(out_args, torch.fx.Node):
                outputs.append(resolve_ref(out_args))
            continue

        if fx_node.op != "call_function":
            continue

        target_name = str(fx_node.target)
        out_shape, out_dt = get_val_meta(fx_node)
        out_name = fx_node.name
        node_shape[out_name] = out_shape
        node_dtype[out_name] = out_dt

        # --- Tuple unpacking (getitem) for native_layer_norm, native_group_norm, chunk, split ---
        if "getitem" in target_name:
            src_node = fx_node.args[0]
            idx = int(fx_node.args[1])
            if src_node.name in node_tuple:
                ref_i, sh_i, dt_i = node_tuple[src_node.name][idx]
                node_ref[out_name] = ref_i
                node_shape[out_name] = sh_i
                node_dtype[out_name] = dt_i
            else:
                node_ref[out_name] = node_ref[src_node.name]
                node_shape[out_name] = out_shape if out_shape != [1] else node_shape[src_node.name]
                node_dtype[out_name] = out_dt
            continue

        # --- STRICT Layout / View / Transpose / Permute Handling (Audit P0-2: ZERO silent drops!) ---
        if any(k in target_name for k in ("aten.view.", "aten.reshape.", "aten._unsafe_view", "aten.contiguous", "aten.squeeze", "aten.unsqueeze", "aten.alias", "aten.clone")):
            src_node = fx_node.args[0]
            if src_node.name in node_layout:
                lay = node_layout[src_node.name]
                # Allow view/reshape only if layout is contiguous (or paired SDPA output already transposed back)
                if lay[0] != "contiguous":
                    raise NotImplementedError(
                        f"Cannot reshape/view node '{src_node.name}' with pending non-contiguous layout {lay} "
                        f"in '{target_name}'; refusing to silently corrupt tensor layout!"
                    )
            node_ref[out_name] = node_ref[src_node.name]
            continue

        if "aten.t." in target_name or target_name.endswith("aten.t"):
            src_node = fx_node.args[0]
            in_sh = node_shape[src_node.name]
            if len(in_sh) == 2 and node_ref[src_node.name].startswith("w:"):
                # Weight transpose consumed by addmm/mm -> track explicitly as ("weight_t", ...)
                node_ref[out_name] = node_ref[src_node.name]
                node_layout[out_name] = ("weight_t", src_node.name)
            elif len(in_sh) == 2 and (in_sh[0] == 1 or in_sh[1] == 1):
                node_ref[out_name] = node_ref[src_node.name]
            elif len(in_sh) == 2:
                emit_transpose_2d(resolve_ref(src_node), out_name, in_sh[0], in_sh[1], out_dt, seg_idx)
                node_ref[out_name] = out_name
                seg_idx += 1
            else:
                raise NotImplementedError(f"Unsupported aten.t on shape {in_sh}.")
            continue

        if "aten.transpose." in target_name or "aten.permute." in target_name:
            src_node = fx_node.args[0]
            in_sh = node_shape[src_node.name]
            rank = len(in_sh)
            if "aten.transpose." in target_name:
                d0 = int(fx_node.args[1]) % rank
                d1 = int(fx_node.args[2]) % rank
                perm = list(range(rank))
                perm[d0], perm[d1] = perm[d1], perm[d0]
            else:
                perm = [int(d) % rank for d in fx_node.args[1]]

            # Case 1: Paired SDPA output transpose [B, H, S, D] -> transpose(1, 2) -> [B, S, H, D]
            if src_node.name in node_layout and node_layout[src_node.name][0] == "sdpa_bhsd":
                if rank == 4 and perm == [0, 2, 1, 3]:
                    # SDPA kernel already produced contiguous [B, S, H*D]! Paired transpose cancels cleanly!
                    node_ref[out_name] = node_ref[src_node.name]
                    node_layout[out_name] = ("contiguous",)
                    continue
                raise NotImplementedError(
                    f"SDPA output expected transpose(1, 2) -> [B,S,H,D], got perm={perm} on shape {in_sh}."
                )

            # Case 2: Multi-Head Attention input transpose [B, S, H, D] -> transpose(1, 2) -> [B, H, S, D]
            # Check if ALL users are scaled_dot_product_attention!
            if rank == 4 and perm == [0, 2, 1, 3] and len(fx_node.users) > 0:
                all_sdpa_users = all("scaled_dot_product_attention" in str(u.target) for u in fx_node.users)
                if all_sdpa_users:
                    node_ref[out_name] = resolve_ref(src_node)
                    node_layout[out_name] = ("mha_bhsd", src_node.name, in_sh[0], in_sh[1], in_sh[2], in_sh[3])
                    continue

            # Case 2b: Batched 2D transpose [B, N, K] -> [B, K, N] consumed ONLY by batched matmul/bmm!
            # Tracked as a pending layout and consumed directly by per-batch `gemm` via `trans_b`/`trans_a`.
            if rank == 3 and perm == [0, 2, 1] and len(fx_node.users) > 0:
                all_batched_mm = all(
                    ("matmul" in str(u.target) or "bmm" in str(u.target) or "aten.mm" in str(u.target))
                    for u in fx_node.users
                )
                if all_batched_mm:
                    node_ref[out_name] = resolve_ref(src_node)
                    node_layout[out_name] = ("batch_t", src_node.name, in_sh[0], in_sh[1], in_sh[2])
                    continue

            # Case 3: Trivial singleton-dim swap (mathematically identical memory order!)
            if _is_trivial_perm(in_sh, perm):
                node_ref[out_name] = resolve_ref(src_node)
                continue

            # Case 4: Contiguous 2D matrix transpose or NCHW <-> NHWC transpose -> emit EXPLICIT `transpose_2d` op!
            t2d = _detect_2d_transpose_dims(in_sh, perm)
            if t2d is not None and out_dt in ("f32", "bf16"):
                rows, cols = t2d
                emit_transpose_2d(resolve_ref(src_node), out_name, rows, cols, out_dt, seg_idx)
                node_ref[out_name] = out_name
                seg_idx += 1
                continue

            # Case 5: General N-D permute (Audit P1-4) -> EXPLICIT `permute` op, rank <= 8.
            if rank <= 8 and out_dt in ("f32", "bf16"):
                ensure_buf(out_name, [int(d) for d in out_shape], out_dt)
                ops.append({
                    "op": "permute",
                    "segment": str(seg_idx),
                    "args": {"x": resolve_ref(src_node), "y": out_name},
                    "attrs": {
                        "rank": rank,
                        "in_shape": [int(d) for d in in_sh],
                        "perm": perm,
                        "dtype": out_dt,
                        "out_dtype": out_dt,
                    },
                })
                node_ref[out_name] = out_name
                seg_idx += 1
                continue

            # Case 6: Unsupported permute -> HARD ERROR! NEVER silently drop!
            raise NotImplementedError(
                f"Unsupported non-contiguous transpose/permute {perm} on shape {in_sh} (dtype={out_dt}) "
                f"in node '{out_name}'; refusing to silently drop layout transform!"
            )

        # --- Multi-Head Scaled Dot-Product Attention (Fused SDPA / GQA / Cross-Attention) ---
        if "aten.scaled_dot_product_attention" in target_name:
            q_node, k_node, v_node = fx_node.args[0], fx_node.args[1], fx_node.args[2]
            attn_mask = fx_node.args[3] if len(fx_node.args) > 3 else fx_node.kwargs.get("attn_mask")
            is_causal = bool(fx_node.args[5]) if len(fx_node.args) > 5 else bool(fx_node.kwargs.get("is_causal", False))
            scale = fx_node.kwargs.get("scale")
            if attn_mask is not None and is_causal:
                raise NotImplementedError(
                    "aten.scaled_dot_product_attention with both attn_mask and is_causal is not yet lowered.")

            def unwrap_mha(n: torch.fx.Node) -> tuple[str, int, int, int, int]:
                if n.name in node_layout and node_layout[n.name][0] == "mha_bhsd":
                    _, _, b, s, h, d = node_layout[n.name]
                    return node_ref[n.name], b, s, h, d
                sh = node_shape[n.name]
                if len(sh) == 4 and sh[0] == 1 and sh[1] == 1:
                    return resolve_ref(n), sh[0], sh[2], sh[1], sh[3]
                raise NotImplementedError(
                    f"SDPA input '{n.name}' shape {sh} was not transposed from [B, S, H, D]; cannot fuse safely."
                )

            q_ref, bq, sq, hq, dq = unwrap_mha(q_node)
            k_ref, bk, sk, hk, dk = unwrap_mha(k_node)
            v_ref, bv, sv, hv, dv = unwrap_mha(v_node)
            if bq != 1 or bk != 1 or bv != 1:
                raise NotImplementedError(f"SDPA lowering currently requires B=1 (got B={bq}).")
            if dq != dk or dk != dv:
                raise NotImplementedError(f"SDPA head_dim mismatch: q={dq}, k={dk}, v={dv}.")

            ensure_buf(out_name, [sq, hq * dq], out_dt)
            node_ref[out_name] = out_name
            node_layout[out_name] = ("sdpa_bhsd", out_name, bq, sq, hq, dq)

            if attn_mask is not None:
                # Audit P1-4 residual: additive float attn_mask lowered through BF16 `cross_attn`
                # whose `attn_bias` is F32 [num_heads, seq_q, seq_kv]. Broadcast/cast masks with
                # explicit primitives; GQA (num_q_heads % num_kv_heads == 0) is supported via
                # `cross_attn.num_kv_heads`. Boolean masks (True = attend) are stored as u8 0/1,
                # cast u8->f32 then mapped to additive (0 for attend, -1e9 for masked).
                if out_dt != "bf16":
                    raise NotImplementedError(
                        f"attn_mask lowering uses BF16 cross_attn with F32 attn_bias; input dtype {out_dt} unsupported.")
                if hk != hv or hq % hk != 0:
                    raise NotImplementedError(
                        f"attn_mask requires num_v_heads == num_kv_heads and num_q_heads divisible by "
                        f"num_kv_heads; got q={hq}, k={hk}, v={hv}.")
                if not isinstance(attn_mask, torch.fx.Node):
                    raise NotImplementedError(f"Unsupported attn_mask operand type: {type(attn_mask).__name__}.")
                mask_sh = [int(d) for d in node_shape[attn_mask.name]]
                mask_dt = node_dtype[attn_mask.name]
                if mask_dt not in ("f32", "bf16", "bool"):
                    raise NotImplementedError(f"Unsupported attn_mask dtype '{mask_dt}'.")
                norm = list(mask_sh)
                while len(norm) > 3 and norm[0] == 1:
                    norm = norm[1:]
                if len(norm) == 2:
                    norm = [1] + norm
                if len(norm) != 3:
                    raise NotImplementedError(
                        f"Unsupported attn_mask shape {mask_sh} for target [{hq}, {sq}, {sk}].")
                bc = _broadcast_shapes(norm, [hq, sq, sk])
                if bc is None or bc[2] != [hq, sq, sk]:
                    raise NotImplementedError(
                        f"attn_mask shape {mask_sh} is not broadcastable to [heads, seq_q, seq_kv]=[{hq}, {sq}, {sk}].")
                mask_ref = resolve_ref(attn_mask)
                if mask_dt == "bool":
                    # u8 0/1 -> f32 -> (m - 1) * 1e9: 1 -> 0.0 (attend), 0 -> -1e9 (masked)
                    cast_name = f"{out_name}_mask_f32"
                    ensure_buf(cast_name, norm, "f32")
                    ops.append({
                        "op": "cast", "segment": str(seg_idx),
                        "args": {"src": mask_ref, "dst": cast_name},
                        "attrs": {"count": _numel(norm), "in_dtype": "u8", "out_dtype": "f32"},
                    })
                    m1_name = f"{out_name}_mask_m1"
                    emit_scalar_binary(cast_name, m1_name, norm, "f32", -1.0, "add", seg_idx)
                    add_name = f"{out_name}_mask_add"
                    emit_scalar_binary(m1_name, add_name, norm, "f32", 1e9, "mul", seg_idx)
                    mask_ref = add_name
                elif mask_dt == "bf16":
                    cast_name = f"{out_name}_mask_f32"
                    ensure_buf(cast_name, norm, "f32")
                    ops.append({
                        "op": "cast", "segment": str(seg_idx),
                        "args": {"src": mask_ref, "dst": cast_name},
                        "attrs": {"count": _numel(norm), "in_dtype": "bf16", "out_dtype": "f32"},
                    })
                    mask_ref = cast_name
                if norm == [hq, sq, sk]:
                    bias_ref = mask_ref
                else:
                    target_sh = [hq, sq, sk]
                    bias_name = f"{out_name}_attn_bias"
                    zero_name = f"{out_name}_bias_zero"
                    zero_sh = [target_sh[i] if norm[i] == 1 else 1 for i in range(3)]
                    ensure_buf(bias_name, target_sh, "f32")
                    ensure_buf(zero_name, zero_sh, "f32", init="zeros")
                    _emit_elem_binary_nd(ops, bias_name, mask_ref, zero_name, norm, zero_sh, target_sh,
                                         "f32", "add", seg_idx)
                    bias_ref = bias_name
                sc = float(scale) if scale is not None else (1.0 / math.sqrt(dq))
                ops.append({
                    "op": "cross_attn",
                    "segment": str(seg_idx),
                    "args": {"q": q_ref, "k": k_ref, "v": v_ref, "y": out_name, "attn_bias": bias_ref},
                    "attrs": {"seq_q": sq, "seq_kv": sk, "num_heads": hq, "num_kv_heads": hk, "head_dim": dq, "scale": sc},
                })
            elif sq == sk and hq == hk and not is_causal and scale is None:
                ops.append({
                    "op": "sdpa",
                    "segment": str(seg_idx),
                    "args": {"q": q_ref, "k": k_ref, "v": v_ref, "y": out_name},
                    "attrs": {"seq": sq, "num_heads": hq, "head_dim": dq},
                })
            elif sq == sk:
                ops.append({
                    "op": "gqa_sdpa",
                    "segment": str(seg_idx),
                    "args": {"q": q_ref, "k": k_ref, "v": v_ref, "y": out_name},
                    "attrs": {"seq": sq, "num_q_heads": hq, "num_kv_heads": hk, "head_dim": dq, "is_causal": is_causal},
                })
            else:
                if hk != hv or hq % hk != 0 or is_causal:
                    raise NotImplementedError(
                        "Cross-attention requires is_causal=False, num_v_heads == num_kv_heads and "
                        f"num_q_heads divisible by num_kv_heads; got q={hq}, k={hk}, v={hv}, is_causal={is_causal}.")
                sc = float(scale) if scale is not None else (1.0 / math.sqrt(dq))
                ops.append({
                    "op": "cross_attn",
                    "segment": str(seg_idx),
                    "args": {"q": q_ref, "k": k_ref, "v": v_ref, "y": out_name},
                    "attrs": {"seq_q": sq, "seq_kv": sk, "num_heads": hq, "num_kv_heads": hk, "head_dim": dq, "scale": sc},
                })
            seg_idx += 1
            continue

        # --- Linear / Addmm / MM / Matmul / BMM ---
        if "aten.linear" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            b_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            x_sh, w_sh = node_shape[x_node.name], node_shape[w_node.name]
            k_dim = int(w_sh[1])
            n_dim = int(w_sh[0])
            m_dim = _numel(x_sh) // k_dim
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": resolve_ref(w_node), "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_a": False, "trans_b": True},
            })
            if b_node is not None:
                ops.append({"op": "add_bias", "segment": str(seg_idx), "args": {"x": out_name, "bias": resolve_ref(b_node), "y": out_name}, "attrs": {"rows": m_dim, "cols": n_dim, "dtype": out_dt}})
            seg_idx += 1
            continue

        if "aten.addmm" in target_name:
            b_node, x_node, w_node = fx_node.args[0], fx_node.args[1], fx_node.args[2]
            x_sh = node_shape[x_node.name]
            m_dim, k_dim = int(x_sh[0]), int(x_sh[1])
            n_dim = int(out_shape[-1])
            trans_b = w_node.name in node_layout and node_layout[w_node.name][0] == "weight_t"
            w_ref = node_ref[w_node.name] if trans_b else resolve_ref(w_node)
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": w_ref, "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_a": False, "trans_b": trans_b},
            })
            if out_dt == "f32" and m_dim == 1:
                ops.append({"op": "residual", "segment": str(seg_idx), "args": {"a": out_name, "b": resolve_ref(b_node), "y": out_name}, "attrs": {"count": n_dim, "dtype": "f32"}})
            else:
                ops.append({"op": "add_bias", "segment": str(seg_idx), "args": {"x": out_name, "bias": resolve_ref(b_node), "y": out_name}, "attrs": {"rows": m_dim, "cols": n_dim}})
            seg_idx += 1
            continue

        if "aten.mm" in target_name or "aten.matmul" in target_name or "aten.bmm" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            x_sh = [int(d) for d in node_shape[x_node.name]]
            out_sh = [int(d) for d in out_shape]

            def consume_batched_operand(n: torch.fx.Node, role: str) -> tuple[str, bool, int, int, int]:
                """Resolves a rank-3 operand to (base_ref, transposed, batch, stored_rows, stored_cols)."""
                sh = [int(d) for d in node_shape[n.name]]
                if len(sh) != 3:
                    raise NotImplementedError(f"Batched matmul {role} must be rank-3; got shape {sh}.")
                lay = node_layout.get(n.name)
                if lay is not None:
                    if lay[0] != "batch_t":
                        raise NotImplementedError(
                            f"Batched matmul {role} '{n.name}' has pending non-contiguous layout {lay}; not lowered."
                        )
                    return node_ref[n.name], True, int(lay[2]), int(lay[3]), int(lay[4])
                ref_name = resolve_ref(n)
                return ref_name, False, sh[0], sh[1], sh[2]

            if len(x_sh) == 3 and x_sh[0] > 1:
                # Audit P1-4: Batched matmul B>1 lowered to per-batch zero-copy slice views + native GEMM.
                if out_dt not in ("f32", "bf16"):
                    raise NotImplementedError(f"Batched matmul unsupported dtype {out_dt}")
                b_count = x_sh[0]
                a_base, a_trans, ba, a_stored_r, a_stored_c = consume_batched_operand(x_node, "operand A")
                b_base, b_trans, bb, b_stored_r, b_stored_c = consume_batched_operand(w_node, "operand B")
                if ba != b_count or bb != b_count:
                    raise NotImplementedError(f"Batched matmul batch mismatch: A batch={ba}, B batch={bb}, out batch={b_count}.")
                m_dim, k_dim = int(x_sh[1]), int(x_sh[2])
                n_dim = int(out_sh[-1])
                a_expected = (k_dim, m_dim) if a_trans else (m_dim, k_dim)
                b_expected = (n_dim, k_dim) if b_trans else (k_dim, n_dim)
                if (a_stored_r, a_stored_c) != a_expected:
                    raise NotImplementedError(
                        f"Batched matmul A stored shape {(a_stored_r, a_stored_c)} incompatible with logical [{m_dim},{k_dim}] (trans_a={a_trans})."
                    )
                if (b_stored_r, b_stored_c) != b_expected:
                    raise NotImplementedError(
                        f"Batched matmul B stored shape {(b_stored_r, b_stored_c)} incompatible with logical [{k_dim},{n_dim}] (trans_b={b_trans})."
                    )
                ensure_buf(out_name, [b_count, m_dim, n_dim], out_dt)
                node_ref[out_name] = out_name
                a_batch_elems = a_stored_r * a_stored_c
                b_batch_elems = b_stored_r * b_stored_c
                o_batch_elems = m_dim * n_dim
                for bi in range(b_count):
                    a_alias = f"{out_name}_a{bi}"
                    b_alias = f"{out_name}_b{bi}"
                    o_alias = f"{out_name}_o{bi}"
                    ensure_alias(a_alias, [a_stored_r, a_stored_c], out_dt, a_base, bi * a_batch_elems)
                    ensure_alias(b_alias, [b_stored_r, b_stored_c], out_dt, b_base, bi * b_batch_elems)
                    ensure_alias(o_alias, [m_dim, n_dim], out_dt, out_name, bi * o_batch_elems)
                    ops.append({
                        "op": "gemm",
                        "segment": str(seg_idx),
                        "args": {"a": a_alias, "b": b_alias, "c": o_alias},
                        "attrs": {
                            "m": m_dim, "n": n_dim, "k": k_dim,
                            "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt,
                            "trans_a": a_trans, "trans_b": b_trans,
                        },
                    })
                seg_idx += 1
                continue

            k_dim = int(x_sh[-1])
            m_dim = _numel(x_sh) // k_dim
            n_dim = int(out_sh[-1])
            w_lay = node_layout.get(w_node.name)
            if w_lay is not None and w_lay[0] == "batch_t":
                trans_b = True
                w_ref = node_ref[w_node.name]
            else:
                trans_b = w_lay is not None and w_lay[0] == "weight_t"
                w_ref = node_ref[w_node.name] if trans_b else resolve_ref(w_node)
            ensure_buf(out_name, [m_dim, n_dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "gemm",
                "segment": str(seg_idx),
                "args": {"a": resolve_ref(x_node), "b": w_ref, "c": out_name},
                "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "dt_a": out_dt, "dt_b": out_dt, "dt_c": out_dt, "trans_a": False, "trans_b": trans_b},
            })
            seg_idx += 1
            continue

        # --- RMSNorm (REAL PyTorch 2.4+ aten.rms_norm!) ---
        if "aten.rms_norm" in target_name:
            x_node = fx_node.args[0]
            w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            eps = float(fx_node.args[3]) if len(fx_node.args) > 3 and fx_node.args[3] is not None else 1e-6
            x_sh = node_shape[x_node.name]
            dim = int(x_sh[-1])
            rows = _numel(x_sh) // dim
            if w_node is None:
                raise NotImplementedError("aten.rms_norm without weight tensor requires an explicit weight buffer.")
            ensure_buf(out_name, [rows, dim], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "rmsnorm",
                "segment": str(seg_idx),
                "args": {"x": resolve_ref(x_node), "weight": resolve_ref(w_node), "y": out_name},
                "attrs": {"rows": rows, "dim": dim, "eps": eps},
            })
            continue

        # --- LayerNorm ---
        if "aten.layer_norm" in target_name or "aten.native_layer_norm" in target_name:
            x_node = fx_node.args[0]
            w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            b_node = fx_node.args[3] if len(fx_node.args) > 3 else None
            eps = float(fx_node.args[4]) if len(fx_node.args) > 4 else 1e-5
            x_sh = node_shape[x_node.name]
            dim = int(x_sh[-1])
            rows = _numel(x_sh) // dim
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
            continue

        # --- GroupNorm ---
        if "aten.group_norm" in target_name or "aten.native_group_norm" in target_name:
            x_node = fx_node.args[0]
            if "native_group_norm" in target_name:
                w_node, b_node = fx_node.args[1], fx_node.args[2]
                num_groups = int(fx_node.args[6])
                eps = float(fx_node.args[7]) if len(fx_node.args) > 7 else 1e-5
            else:
                num_groups = int(fx_node.args[1])
                w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
                b_node = fx_node.args[3] if len(fx_node.args) > 3 else None
                eps = float(fx_node.args[4]) if len(fx_node.args) > 4 else 1e-5
            x_sh = node_shape[x_node.name]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "groupnorm",
                "segment": str(seg_idx),
                "args": {"x": resolve_ref(x_node), "weight": resolve_ref(w_node), "bias": resolve_ref(b_node), "y": out_name},
                "attrs": {"c": int(x_sh[1]), "h": int(x_sh[2]), "w": int(x_sh[3]), "num_groups": num_groups, "apply_silu": False, "eps": eps},
            })
            continue

        # --- Activations (gelu, silu, tanh) ---
        if "aten.gelu" in target_name:
            x_node = fx_node.args[0]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "gelu", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
            continue

        if "aten.silu" in target_name:
            x_node = fx_node.args[0]
            # Fuse GroupNorm + SiLU when immediately following a GroupNorm!
            if ops and ops[-1]["op"] == "groupnorm" and ops[-1]["args"]["y"] == resolve_ref(x_node) and len(x_node.users) == 1:
                ops[-1]["attrs"]["apply_silu"] = True
                node_ref[out_name] = ops[-1]["args"]["y"]
            else:
                ensure_buf(out_name, out_shape, out_dt)
                node_ref[out_name] = out_name
                ops.append({"op": "silu", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": _numel(out_shape), "dtype": out_dt}})
            continue

        if "aten.tanh" in target_name:
            x_node = fx_node.args[0]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({"op": "tanh", "segment": str(seg_idx), "args": {"x": resolve_ref(x_node), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
            continue

        # --- Audit P1-4: Generic Softmax (arbitrary axis via permute + row-wise softmax) ---
        if "aten.softmax" in target_name or "aten._softmax" in target_name:
            x_node = fx_node.args[0]
            in_sh = [int(d) for d in node_shape[x_node.name]]
            rank = len(in_sh)
            dim = int(fx_node.args[1]) % rank
            if out_dt not in ("f32", "bf16") or rank > 8:
                raise NotImplementedError(f"Unsupported softmax dtype/rank: {out_dt}, rank={rank}")
            src_ref = resolve_ref(x_node)
            if dim != rank - 1:
                perm = [d for d in range(rank) if d != dim] + [dim]
                tmp_name = f"_softmax_perm_{out_name}"
                ensure_buf(tmp_name, [in_sh[p] for p in perm], out_dt)
                ops.append({
                    "op": "permute", "segment": str(seg_idx),
                    "args": {"x": src_ref, "y": tmp_name},
                    "attrs": {"rank": rank, "in_shape": in_sh, "perm": perm, "dtype": out_dt, "out_dtype": out_dt},
                })
                src_ref = tmp_name
            ensure_buf(out_name, [int(d) for d in out_shape], out_dt)
            node_ref[out_name] = out_name
            rows = _numel(in_sh) // in_sh[dim]
            ops.append({
                "op": "softmax", "segment": str(seg_idx),
                "args": {"x": src_ref, "y": out_name},
                "attrs": {"rows": rows, "cols": in_sh[dim], "dtype": out_dt},
            })
            seg_idx += 1
            if dim != rank - 1:
                inv_perm = [0] * rank
                for p, orig in enumerate(perm):
                    inv_perm[orig] = p
                tmp_inv = f"_softmax_inv_{out_name}"
                ensure_buf(tmp_inv, [int(d) for d in out_shape], out_dt)
                ops.append({
                    "op": "permute", "segment": str(seg_idx),
                    "args": {"x": out_name, "y": tmp_inv},
                    "attrs": {"rank": rank, "in_shape": [in_sh[p] for p in perm], "perm": inv_perm, "dtype": out_dt, "out_dtype": out_dt},
                })
                ops.append({
                    "op": "copy", "segment": str(seg_idx),
                    "args": {"src": tmp_inv, "dst": out_name},
                    "attrs": {"count": _numel(out_shape), "dtype": out_dt},
                })
            seg_idx += 1
            continue

        # --- Audit P1-4: Generic N-D Slice (aten.slice.Tensor) ---
        if "aten.slice" in target_name:
            x_node = fx_node.args[0]
            in_sh = [int(d) for d in node_shape[x_node.name]]
            rank = len(in_sh)
            dim = int(fx_node.args[1]) % rank
            raw_start = fx_node.args[2] if len(fx_node.args) > 2 else 0
            raw_end = fx_node.args[3] if len(fx_node.args) > 3 else None
            raw_step = fx_node.args[4] if len(fx_node.args) > 4 else None
            step = int(raw_step) if raw_step is not None else 1
            start = int(raw_start) if raw_start is not None else 0
            end = int(raw_end) if raw_end is not None else in_sh[dim]
            if start < 0:
                start += in_sh[dim]
            if end < 0:
                end += in_sh[dim]
            if step > 0:
                start = max(0, min(start, in_sh[dim]))
                end = max(0, min(end, in_sh[dim]))
            else:
                start = max(-1, min(start, in_sh[dim] - 1))
                end = max(-1, min(end, in_sh[dim] - 1))
            starts = [0] * rank
            ends = [in_sh[d] for d in range(rank)]
            steps = [1] * rank
            starts[dim], ends[dim], steps[dim] = start, end, step
            out_sh = [int(d) for d in out_shape]
            if rank > 8 or out_dt not in ("f32", "bf16"):
                raise NotImplementedError(f"Unsupported slice rank/dtype: rank={rank}, dtype={out_dt}")
            ensure_buf(out_name, out_sh, out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "slice", "segment": str(seg_idx),
                "args": {"x": resolve_ref(x_node), "y": out_name},
                "attrs": {
                    "rank": rank, "in_shape": in_sh, "out_shape": out_sh,
                    "starts": starts, "ends": ends, "steps": steps, "dtype": out_dt,
                },
            })
            seg_idx += 1
            continue

        # --- Elementwise Add / Sub / Mul (incl. SwiGLU / GeGLU fusion & scalar scaling!) ---
        if "aten.add." in target_name:
            a_arg, b_arg = fx_node.args[0], fx_node.args[1]
            raw_alpha = fx_node.kwargs.get("alpha", 1.0)
            alpha = 1.0 if raw_alpha is None else float(raw_alpha)
            if isinstance(a_arg, (int, float)) and not isinstance(a_arg, bool) and isinstance(b_arg, torch.fx.Node):
                a_arg, b_arg = b_arg, a_arg
            if isinstance(a_arg, torch.fx.Node) and isinstance(b_arg, (int, float)) and not isinstance(b_arg, bool):
                # Audit P1-4: Scalar addend lowered to elem_binary_bc(scalar) + `fill:` constant buffer.
                emit_scalar_binary(resolve_ref(a_arg), out_name, out_shape, out_dt, alpha * float(b_arg), "add", seg_idx)
                seg_idx += 1
                continue
            if not isinstance(a_arg, torch.fx.Node) or not isinstance(b_arg, torch.fx.Node):
                raise NotImplementedError(f"Unsupported scalar aten.add form: {fx_node.args}")
            a_sh, b_sh = node_shape[a_arg.name], node_shape[b_arg.name]
            a_ref = resolve_ref(a_arg)
            b_ref = resolve_ref(b_arg)
            if abs(alpha - 1.0) > 1e-7:
                # Audit P1-4 residual: a + alpha * b -> scale b into a temporary via elem_binary_bc(scalar), then add.
                scaled_b = f"{out_name}_alpha"
                emit_scalar_binary(b_ref, scaled_b, b_sh, out_dt, alpha, "mul", seg_idx)
                seg_idx += 1
                b_ref = scaled_b
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            if a_sh == b_sh:
                ops.append({"op": "residual", "segment": str(seg_idx), "args": {"a": a_ref, "b": b_ref, "y": out_name}, "attrs": {"count": _numel(out_shape), "dtype": out_dt}})
            elif len(a_sh) == 4 and len(b_sh) == 4 and a_sh[1] == b_sh[1] and b_sh[2] == 1 and b_sh[3] == 1 and out_dt in ("f32", "bf16"):
                # P3-2: Broadcast [1, C, 1, 1] bias/time_emb onto [1, C, H, W] via native O(C*HW) broadcast_add_ch kernel!
                c_dim, hw_dim = int(a_sh[1]), int(a_sh[2] * a_sh[3])
                ops.append({"op": "broadcast_add_ch", "segment": str(seg_idx), "args": {"x": a_ref, "bias": b_ref, "y": out_name}, "attrs": {"channels": c_dim, "hw": hw_dim, "dtype": out_dt}})
            elif out_dt in ("f32", "bf16") and _numel(b_sh) in (1, int(out_shape[-1])):
                cols = int(out_shape[-1])
                rows = max(1, _numel(out_shape) // cols)
                bc_mode = "scalar" if _numel(b_sh) == 1 else "row"
                ops.append({"op": "elem_binary_bc", "segment": str(seg_idx), "args": {"a": a_ref, "b": b_ref, "y": out_name}, "attrs": {"rows": rows, "cols": cols, "dtype": out_dt, "op_kind": "add", "broadcast": bc_mode}})
            else:
                _emit_elem_binary_nd(ops, out_name, a_ref, b_ref,
                                     a_sh, b_sh, out_shape, out_dt, "add", seg_idx)
            continue

        if "aten.sub." in target_name:
            a_arg, b_arg = fx_node.args[0], fx_node.args[1]
            raw_alpha = fx_node.kwargs.get("alpha", 1.0)
            alpha = 1.0 if raw_alpha is None else float(raw_alpha)
            if isinstance(a_arg, torch.fx.Node) and isinstance(b_arg, (int, float)) and not isinstance(b_arg, bool):
                # Audit P1-4: x - alpha*s == x + (-alpha*s)
                emit_scalar_binary(resolve_ref(a_arg), out_name, out_shape, out_dt, -alpha * float(b_arg), "add", seg_idx)
                seg_idx += 1
                continue
            if not isinstance(a_arg, torch.fx.Node) or not isinstance(b_arg, torch.fx.Node):
                raise NotImplementedError(f"Unsupported scalar aten.sub form: {fx_node.args}")
            a_sh, b_sh = node_shape[a_arg.name], node_shape[b_arg.name]
            a_ref = resolve_ref(a_arg)
            b_ref = resolve_ref(b_arg)
            if abs(alpha - 1.0) > 1e-7:
                # Audit P1-4 residual: a - alpha*b == a + (-alpha*b) via scalar-scale + add lowering.
                scaled_b = f"{out_name}_alpha"
                emit_scalar_binary(b_ref, scaled_b, b_sh, out_dt, -alpha, "mul", seg_idx)
                seg_idx += 1
                b_ref = scaled_b
                ensure_buf(out_name, out_shape, out_dt)
                node_ref[out_name] = out_name
                if a_sh == b_sh:
                    ops.append({"op": "residual", "segment": str(seg_idx), "args": {"a": a_ref, "b": b_ref, "y": out_name}, "attrs": {"count": _numel(out_shape), "dtype": out_dt}})
                elif out_dt in ("f32", "bf16") and _numel(b_sh) in (1, int(out_shape[-1])):
                    cols = int(out_shape[-1])
                    rows = max(1, _numel(out_shape) // cols)
                    bc_mode = "scalar" if _numel(b_sh) == 1 else "row"
                    ops.append({"op": "elem_binary_bc", "segment": str(seg_idx), "args": {"a": a_ref, "b": b_ref, "y": out_name}, "attrs": {"rows": rows, "cols": cols, "dtype": out_dt, "op_kind": "add", "broadcast": bc_mode}})
                else:
                    _emit_elem_binary_nd(ops, out_name, a_ref, b_ref, a_sh, b_sh, out_shape, out_dt, "add", seg_idx)
                continue
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            cols = int(out_shape[-1])
            rows = max(1, _numel(out_shape) // cols)
            bc = _broadcast_shapes(a_sh, b_sh)
            if bc is not None and len(bc[0]) <= 8 and (a_sh == b_sh or _numel(b_sh) in (1, cols, rows)):
                bc_mode = "same" if a_sh == b_sh else ("scalar" if _numel(b_sh) == 1 else ("row" if _numel(b_sh) == cols else "col"))
                ops.append({"op": "elem_binary_bc", "segment": str(seg_idx), "args": {"a": a_ref, "b": b_ref, "y": out_name}, "attrs": {"rows": rows, "cols": cols, "dtype": out_dt, "op_kind": "sub", "broadcast": bc_mode}})
            else:
                _emit_elem_binary_nd(ops, out_name, a_ref, b_ref,
                                     a_sh, b_sh, out_shape, out_dt, "sub", seg_idx)
            continue

        if "aten.rsub." in target_name:
            # Audit P1-4: s - alpha * x  ==  (-alpha * x) + s
            x_arg, s_arg = fx_node.args[0], fx_node.args[1]
            raw_alpha = fx_node.kwargs.get("alpha", 1.0)
            alpha = 1.0 if raw_alpha is None else float(raw_alpha)
            if not isinstance(x_arg, torch.fx.Node) or not isinstance(s_arg, (int, float)) or isinstance(s_arg, bool):
                raise NotImplementedError(f"Unsupported aten.rsub form: {fx_node.args}")
            x_ref = resolve_ref(x_arg)
            scalar_val = float(s_arg)
            if abs(alpha) < 1e-12:
                # Degenerate: result is the constant scalar broadcast to out_shape.
                const_name = f"{out_name}_const"
                ensure_buf(out_name, out_shape, out_dt)
                ensure_buf(const_name, [1], out_dt, init=_fill_init(scalar_val))
                node_ref[out_name] = out_name
                cols = int(out_shape[-1])
                rows = max(1, _numel(out_shape) // cols)
                ops.append({"op": "elem_binary_bc", "segment": str(seg_idx), "args": {"a": const_name, "b": const_name, "y": out_name},
                            "attrs": {"rows": rows, "cols": cols, "dtype": out_dt, "op_kind": "mul", "broadcast": "scalar"}})
                seg_idx += 1
                continue
            neg_name = out_name if abs(scalar_val) < 1e-12 else f"{out_name}_neg"
            emit_scalar_binary(x_ref, neg_name, out_shape, out_dt, -alpha, "mul", seg_idx)
            if neg_name == out_name:
                seg_idx += 1
                continue
            emit_scalar_binary(neg_name, out_name, out_shape, out_dt, scalar_val, "add", seg_idx)
            seg_idx += 1
            continue

        if "aten.mul." in target_name or "aten.div." in target_name:
            is_div = "aten.div." in target_name
            a_arg, b_arg = fx_node.args[0], fx_node.args[1]
            # Audit P1-4 residual: Scalar multiply/divide lowers to native elem_binary_bc(scalar)
            # + a `fill:` constant (replaces stage-boundary scale_bf16 / linear_combine_f32).
            scalar_src: torch.fx.Node | None = None
            scalar_val = 0.0
            if isinstance(a_arg, torch.fx.Node) and isinstance(b_arg, (int, float)) and not isinstance(b_arg, bool):
                scalar_src, scalar_val = a_arg, float(b_arg)
            elif not is_div and isinstance(a_arg, (int, float)) and not isinstance(a_arg, bool) and isinstance(b_arg, torch.fx.Node):
                scalar_src, scalar_val = b_arg, float(a_arg)
            if scalar_src is not None:
                if is_div:
                    # Divide by the scalar directly (op_kind=div) to avoid the extra ULP error of multiplying by 1/s.
                    if abs(scalar_val - 1.0) < 1e-7:
                        node_ref[out_name] = resolve_ref(scalar_src)
                        continue
                    emit_scalar_binary(resolve_ref(scalar_src), out_name, out_shape, out_dt, scalar_val, "div", seg_idx)
                    seg_idx += 1
                    continue
                if abs(scalar_val - 1.0) < 1e-7:
                    node_ref[out_name] = resolve_ref(scalar_src)
                    continue
                emit_scalar_binary(resolve_ref(scalar_src), out_name, out_shape, out_dt, scalar_val, "mul", seg_idx)
                seg_idx += 1
                continue
            if not is_div and isinstance(a_arg, torch.fx.Node) and isinstance(b_arg, torch.fx.Node):
                # Pattern Fusion: SwiGLU = silu(gate) * up -> fused `swiglu` op!
                # Pattern Fusion: GeGLU  = gelu(gate) * up -> fused `geglu` op!
                # Note: `up` (e.g. linear_5) may have been scheduled between `silu(gate)` and `mul`,
                # so locate the single-user `silu`/`gelu` producer anywhere in `ops`.
                def _pop_unary_producer(fx_n: torch.fx.Node, expected_op: str) -> str | None:
                    if len(fx_n.users) != 1:
                        return None
                    ref = node_ref.get(fx_n.name)
                    for idx in range(len(ops) - 1, -1, -1):
                        if ops[idx]["op"] == expected_op and ops[idx]["args"].get("y") == ref:
                            x_ref = ops[idx]["args"]["x"]
                            ops.pop(idx)
                            return x_ref
                    return None

                a_t, b_t = str(a_arg.target), str(b_arg.target)
                gate_ref = _pop_unary_producer(a_arg, "silu") if "aten.silu" in a_t else None
                if gate_ref is not None:
                    ensure_buf(out_name, out_shape, out_dt)
                    node_ref[out_name] = out_name
                    ops.append({"op": "swiglu", "segment": str(seg_idx), "args": {"gate": gate_ref, "up": resolve_ref(b_arg), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
                    continue
                gate_ref = _pop_unary_producer(b_arg, "silu") if "aten.silu" in b_t else None
                if gate_ref is not None:
                    ensure_buf(out_name, out_shape, out_dt)
                    node_ref[out_name] = out_name
                    ops.append({"op": "swiglu", "segment": str(seg_idx), "args": {"gate": gate_ref, "up": resolve_ref(a_arg), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
                    continue
                gate_ref = _pop_unary_producer(a_arg, "gelu") if "aten.gelu" in a_t else None
                if gate_ref is not None:
                    ensure_buf(out_name, out_shape, out_dt)
                    node_ref[out_name] = out_name
                    ops.append({"op": "geglu", "segment": str(seg_idx), "args": {"a": gate_ref, "b": resolve_ref(b_arg), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
                    continue
                gate_ref = _pop_unary_producer(b_arg, "gelu") if "aten.gelu" in b_t else None
                if gate_ref is not None:
                    ensure_buf(out_name, out_shape, out_dt)
                    node_ref[out_name] = out_name
                    ops.append({"op": "geglu", "segment": str(seg_idx), "args": {"a": gate_ref, "b": resolve_ref(a_arg), "y": out_name}, "attrs": {"count": _numel(out_shape)}})
                    continue
            # Audit P1-3: General tensor-tensor mul / div lowered directly to native elem_binary_bc!
            if isinstance(a_arg, torch.fx.Node) and isinstance(b_arg, torch.fx.Node) and out_dt in ("f32", "bf16"):
                a_sh, b_sh = node_shape[a_arg.name], node_shape[b_arg.name]
                cols = int(out_shape[-1])
                rows = max(1, _numel(out_shape) // cols)
                if a_sh == b_sh:
                    bc_mode = "same"
                elif _numel(b_sh) == 1:
                    bc_mode = "scalar"
                elif _numel(b_sh) == cols:
                    bc_mode = "row"
                elif _numel(b_sh) == rows:
                    bc_mode = "col"
                else:
                    ensure_buf(out_name, out_shape, out_dt)
                    node_ref[out_name] = out_name
                    _emit_elem_binary_nd(ops, out_name, resolve_ref(a_arg), resolve_ref(b_arg),
                                         a_sh, b_sh, out_shape, out_dt, "div" if is_div else "mul", seg_idx)
                    continue
                ensure_buf(out_name, out_shape, out_dt)
                node_ref[out_name] = out_name
                ops.append({"op": "elem_binary_bc", "segment": str(seg_idx), "args": {"a": resolve_ref(a_arg), "b": resolve_ref(b_arg), "y": out_name}, "attrs": {"rows": rows, "cols": cols, "dtype": out_dt, "op_kind": "div" if is_div else "mul", "broadcast": bc_mode}})
                continue
            raise NotImplementedError(f"Unsupported elementwise {target_name} on args {fx_node.args}")

        # --- Chunk / Split along last dim -> copy_submatrix ---
        if "aten.chunk" in target_name or "aten.split" in target_name:
            src_node = fx_node.args[0]
            in_sh = node_shape[src_node.name]
            in_dt = node_dtype[src_node.name]
            dim = int(fx_node.args[2]) if len(fx_node.args) > 2 else 0
            dim = dim % len(in_sh)
            if "aten.chunk" in target_name:
                chunks = int(fx_node.args[1])
                chunk_size = (in_sh[dim] + chunks - 1) // chunks
                sizes = [min(chunk_size, in_sh[dim] - i * chunk_size) for i in range(chunks) if i * chunk_size < in_sh[dim]]
            else:
                sz = fx_node.args[1]
                if isinstance(sz, int):
                    sizes = [min(sz, in_sh[dim] - i * sz) for i in range((in_sh[dim] + sz - 1) // sz)]
                else:
                    sizes = [int(s) for s in sz]

            if dim == len(in_sh) - 1 and in_dt == "bf16":
                rows = _numel(in_sh[:-1])
                total_cols = int(in_sh[-1])
                entries: list[tuple[str, list[int], str]] = []
                col_off = 0
                for ci, c_sz in enumerate(sizes):
                    cname = f"{out_name}_c{ci}"
                    csh = list(in_sh[:-1]) + [c_sz]
                    ensure_buf(cname, csh, in_dt)
                    ops.append({
                        "op": "copy_submatrix",
                        "segment": str(seg_idx),
                        "args": {"src": resolve_ref(src_node), "y": cname},
                        "attrs": {"rows": rows, "cols": c_sz, "src_stride_cols": total_cols, "src_row_offset": 0, "src_col_offset": col_off},
                    })
                    entries.append((cname, csh, in_dt))
                    col_off += c_sz
                node_tuple[out_name] = entries
                continue
            raise NotImplementedError(f"Unsupported chunk/split on dim={dim}, shape={in_sh}, dtype={in_dt}")

        # --- Cat (concatenation along leading/channel/sequence dim) ---
        if "aten.cat" in target_name:
            tensors = fx_node.args[0]
            dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else 0
            sh0 = node_shape[tensors[0].name]
            dim = dim % len(sh0)
            if len(tensors) == 2 and (dim == 0 or (dim == 1 and sh0[0] == 1)):
                t0, t1 = tensors[0], tensors[1]
                c0, c1 = _numel(node_shape[t0.name]), _numel(node_shape[t1.name])
                mult = 2 if out_dt == "f32" else 1
                ensure_buf(out_name, out_shape, out_dt)
                node_ref[out_name] = out_name
                ops.append({
                    "op": "concat_seq",
                    "segment": str(seg_idx),
                    "args": {"a": resolve_ref(t0), "b": resolve_ref(t1), "y": out_name},
                    "attrs": {"count_a": c0 * mult, "count_b": c1 * mult},
                })
                continue
            raise NotImplementedError(f"Unsupported aten.cat on dim={dim} with {len(tensors)} tensors.")

        # --- Embedding ---
        if "aten.embedding" in target_name:
            tbl_node, ids_node = fx_node.args[0], fx_node.args[1]
            tbl_sh = node_shape[tbl_node.name]
            seq_len = _numel(node_shape[ids_node.name])
            ensure_buf(out_name, [seq_len, int(tbl_sh[1])], out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "embed_bf16",
                "segment": str(seg_idx),
                "args": {"ids": resolve_ref(ids_node), "table": resolve_ref(tbl_node), "y": out_name},
                "attrs": {"seq": seq_len, "dim": int(tbl_sh[1]), "vocab": int(tbl_sh[0])},
            })
            continue

        # --- Convolution (1D, 2D stride=1 & stride=2, 3D) ---
        if "aten.conv2d" in target_name or "aten.convolution" in target_name:
            x_node, w_node = fx_node.args[0], fx_node.args[1]
            b_node = fx_node.args[2] if len(fx_node.args) > 2 else None
            stride = fx_node.args[3] if len(fx_node.args) > 3 else [1, 1]
            padding = fx_node.args[4] if len(fx_node.args) > 4 else [0, 0]
            dilation = fx_node.args[5] if len(fx_node.args) > 5 else [1, 1]
            x_sh, w_sh = node_shape[x_node.name], node_shape[w_node.name]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            c_args: dict[str, str] = {"x": resolve_ref(x_node), "weight": resolve_ref(w_node), "y": out_name}
            if b_node is not None:
                c_args["bias"] = resolve_ref(b_node)

            if len(w_sh) == 3:
                ops.append({
                    "op": "conv1d", "segment": str(seg_idx), "args": c_args,
                    "attrs": {"c_in": int(x_sh[1]), "c_out": int(w_sh[0]), "length": int(x_sh[2]), "k_size": int(w_sh[2]),
                              "stride": int(stride[0]), "pad": int(padding[0]), "dilation": int(dilation[0]), "dtype": out_dt},
                })
            elif len(w_sh) == 4:
                s0 = int(stride[0]) if isinstance(stride, (list, tuple)) else int(stride)
                p0 = int(padding[0]) if isinstance(padding, (list, tuple)) else int(padding)
                if s0 == 2:
                    ops.append({
                        "op": "conv2d_s2", "segment": str(seg_idx), "args": c_args,
                        "attrs": {"c_in": int(x_sh[1]), "c_out": int(w_sh[0]), "h": int(x_sh[2]), "w": int(x_sh[3]), "pad": p0},
                    })
                else:
                    ops.append({
                        "op": "conv2d", "segment": str(seg_idx), "args": c_args,
                        "attrs": {"c_in": int(x_sh[1]), "c_out": int(w_sh[0]), "h": int(x_sh[2]), "w": int(x_sh[3]), "k_size": int(w_sh[2]), "pad": p0},
                    })
            elif len(w_sh) == 5:
                ops.append({
                    "op": "conv3d_causal", "segment": str(seg_idx), "args": c_args,
                    "attrs": {"c_in": int(x_sh[1]), "c_out": int(w_sh[0]), "t": int(x_sh[2]), "h": int(x_sh[3]), "w": int(x_sh[4]),
                              "kt": int(w_sh[2]), "kh": int(w_sh[3]), "kw": int(w_sh[4]), "pad_h": int(padding[1]), "pad_w": int(padding[2])},
                })
            else:
                raise NotImplementedError(f"Unsupported convolution rank {len(w_sh)}")
            seg_idx += 1
            continue

        # --- Upsample Nearest 2x ---
        if "aten.upsample_nearest2d" in target_name:
            x_node = fx_node.args[0]
            x_sh = node_shape[x_node.name]
            ensure_buf(out_name, out_shape, out_dt)
            node_ref[out_name] = out_name
            ops.append({
                "op": "upsample2x", "segment": str(seg_idx),
                "args": {"x": resolve_ref(x_node), "y": out_name},
                "attrs": {"c": int(x_sh[1]), "h": int(x_sh[2]), "w": int(x_sh[3])},
            })
            continue

        # --- Eval-mode Dropout (identity when train=False; error if train=True) ---
        if "aten.dropout" in target_name:
            x_node = fx_node.args[0]
            is_train = bool(fx_node.args[2]) if len(fx_node.args) > 2 else False
            if is_train:
                raise NotImplementedError("Training-mode aten.dropout is not supported in inference MxGraph.")
            node_ref[out_name] = resolve_ref(x_node)
            continue

        # --- Explicit dtype cast (F32 -> BF16) ---
        if "aten._to_copy" in target_name or "aten.to." in target_name:
            x_node = fx_node.args[0]
            src_dt = node_dtype[x_node.name]
            if src_dt == out_dt:
                node_ref[out_name] = resolve_ref(x_node)
            elif src_dt == "f32" and out_dt == "bf16":
                ensure_buf(out_name, out_shape, "bf16")
                node_ref[out_name] = out_name
                ops.append({"op": "cast_f32_to_bf16", "args": {"src": resolve_ref(x_node), "dst": out_name}, "attrs": {"count": _numel(out_shape)}})
            else:
                raise NotImplementedError(f"Unsupported dtype cast {src_dt} -> {out_dt}")
            continue

        raise NotImplementedError(f"Unsupported ATen op in torch.export lowering: {target_name}")

    # Pass 2: Static liveness buffer aliasing
    aliasing_stats = _run_liveness_buffer_aliasing(buffers, inputs, outputs, ops)

    if save_weights_safetensors is not None:
        merged_sd = dict(model.state_dict())
        for ck, cv in const_tensors.items():
            if ck not in merged_sd:
                merged_sd[ck] = cv
        _save_state_dict_safetensors(merged_sd, save_weights_safetensors)

    return {
        "schema_version": 1,
        "name": name,
        "symbolic_dims": symbolic_dims,
        "compiler_meta": {
            "passes": ["pattern_fusion_and_strict_layout", "symbolic_shape_and_liveness_aliasing"],
            "op_count": len(ops),
            "buffer_count": len(buffers),
            **aliasing_stats,
        },
        "buffers": buffers,
        "inputs": inputs,
        "outputs": outputs,
        "ops": ops,
    }


def _save_state_dict_safetensors(state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    """Writes a standard .safetensors file with zero external packages beyond PyTorch."""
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
    """Lowers an ONNX ModelProto graph (`Gemm` with transA/transB/alpha/beta/C, `MatMul`, broadcast `Add`/`Sub`/`Mul`/`Div`, `Softmax`, `LayerNormalization`, `Gelu`, `Silu`, `Tanh`, `Conv`, `Transpose`) to MxGraph v1."""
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
            # Audit P1-4: honor transA/transB/alpha/beta (ONNX defaults: transA=0, transB=0, alpha=1, beta=1)
            attr_map = {a.name: a for a in node.attribute}
            trans_a = bool(attr_map["transA"].i) if "transA" in attr_map else False
            trans_b = bool(attr_map["transB"].i) if "transB" in attr_map else False
            alpha = float(attr_map["alpha"].f) if "alpha" in attr_map else 1.0
            beta = float(attr_map["beta"].f) if "beta" in attr_map else 1.0
            a, b = node.input[0], node.input[1]
            a_sh, b_sh = shapes[a], shapes[b]
            if len(a_sh) != 2 or len(b_sh) != 2:
                raise NotImplementedError(f"Unsupported ONNX Gemm operand rank: A={a_sh}, B={b_sh}.")
            if trans_a:
                k, m = int(a_sh[0]), int(a_sh[1])
            else:
                m, k = int(a_sh[0]), int(a_sh[1])
            if trans_b:
                n, k2 = int(b_sh[0]), int(b_sh[1])
            else:
                k2, n = int(b_sh[0]), int(b_sh[1])
            if k != k2:
                raise NotImplementedError(f"ONNX Gemm inner-dim mismatch: A={a_sh} (transA={trans_a}), B={b_sh} (transB={trans_b}).")
            shapes[out_name] = [m, n]
            add_buf(out_name, [m, n])
            ops.append({
                "op": "gemm",
                "segment": str(idx),
                "args": {"a": ref(a), "b": ref(b), "c": out_name},
                "attrs": {
                    "m": m, "n": n, "k": k,
                    "trans_a": trans_a, "trans_b": trans_b,
                    "alpha": alpha, "beta": 0.0,
                },
            })
            c_name = node.input[2] if len(node.input) > 2 else ""
            if c_name and abs(beta) > 0.0:
                c_sh = shapes[c_name]
                c_ref = ref(c_name)
                if abs(beta - 1.0) > 1e-7:
                    scaled = f"{out_name}_betaC"
                    add_buf(scaled, c_sh)
                    const_name = f"{out_name}_beta"
                    buffers.append({"name": const_name, "dtype": "bf16", "shape": ["1"], "init": _fill_init(beta)})
                    declared.add(const_name)
                    cols = int(c_sh[-1]) if len(c_sh) > 0 else 1
                    rows = max(1, _numel(c_sh) // cols)
                    ops.append({
                        "op": "elem_binary_bc", "segment": str(idx),
                        "args": {"a": c_ref, "b": const_name, "y": scaled},
                        "attrs": {"rows": rows, "cols": cols, "dtype": "bf16", "op_kind": "mul", "broadcast": "scalar"},
                    })
                    c_ref = scaled
                if len(c_sh) == 1 and c_sh[0] == n:
                    ops.append({"op": "add_bias", "segment": str(idx), "args": {"x": out_name, "bias": c_ref, "y": out_name}, "attrs": {"rows": m, "cols": n}})
                elif len(c_sh) == 2 and c_sh == [m, n]:
                    ops.append({"op": "residual", "segment": str(idx), "args": {"a": out_name, "b": c_ref, "y": out_name}, "attrs": {"count": m * n, "dtype": "bf16"}})
                elif _numel(c_sh) == 1:
                    ops.append({"op": "elem_binary_bc", "segment": str(idx), "args": {"a": out_name, "b": c_ref, "y": out_name},
                                "attrs": {"rows": m, "cols": n, "dtype": "bf16", "op_kind": "add", "broadcast": "scalar"}})
                else:
                    raise NotImplementedError(f"Unsupported ONNX Gemm C shape {c_sh} for output [{m}, {n}].")
        elif op_type == "MatMul":
            # Audit P1-4 residual: ONNX MatMul supports rank>=1 with NumPy-style batch broadcasting
            # (per-batch GEMMs over zero-copy alias views, including constant weight slices).
            a, b = node.input[0], node.input[1]
            a_sh = [int(d) for d in shapes[a]]
            b_sh = [int(d) for d in shapes[b]]
            if not a_sh or not b_sh:
                raise NotImplementedError(f"Unsupported ONNX MatMul scalar operand: A={a_sh}, B={b_sh}.")
            a_vec = len(a_sh) == 1
            b_vec = len(b_sh) == 1
            a_mat = [1, a_sh[0]] if a_vec else a_sh
            b_mat = [b_sh[0], 1] if b_vec else b_sh
            m_dim, k_dim = int(a_mat[-2]), int(a_mat[-1])
            k2, n_dim = int(b_mat[-2]), int(b_mat[-1])
            if k_dim != k2:
                raise NotImplementedError(f"ONNX MatMul inner-dim mismatch: A={a_sh}, B={b_sh}.")
            a_batch = a_mat[:-2]
            b_batch = b_mat[:-2]
            bc = _broadcast_shapes(a_batch, b_batch)
            if bc is None:
                raise NotImplementedError(f"Unsupported ONNX MatMul batch broadcast: A={a_sh}, B={b_sh}.")
            a_batch_pad, b_batch_pad, out_batch = bc
            out_sh = list(out_batch)
            if not a_vec:
                out_sh.append(m_dim)
            if not b_vec:
                out_sh.append(n_dim)
            if not out_sh:
                out_sh = [1]
            shapes[out_name] = out_sh
            add_buf(out_name, out_sh)
            total_batch = _numel(out_batch)
            a_ref = ref(a)
            b_ref = ref(b)
            a_mat_elems = m_dim * k_dim
            b_mat_elems = k_dim * n_dim
            o_mat_elems = m_dim * n_dim

            def add_alias_view(alias_name: str, parent_ref: str, shape: list[int], offset_elems: int) -> str:
                if alias_name not in declared:
                    declared.add(alias_name)
                    buffers.append({
                        "name": alias_name, "dtype": "bf16",
                        "shape": [str(max(1, int(d))) for d in shape],
                        "alias_of": parent_ref,
                        "offset_elems": str(int(offset_elems)),
                    })
                return alias_name

            def batch_flat_index(batch_pad: list[int], out_coords: list[int]) -> int:
                flat = 0
                for dim, coord in zip(batch_pad, out_coords):
                    flat = flat * dim + (0 if dim == 1 else coord)
                return flat

            if total_batch == 1:
                ops.append({
                    "op": "gemm", "segment": str(idx),
                    "args": {"a": a_ref, "b": b_ref, "c": out_name},
                    "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "trans_a": False, "trans_b": False},
                })
            else:
                a_batch_prod = _numel(a_batch)
                b_batch_prod = _numel(b_batch)
                for bi in range(total_batch):
                    rem = bi
                    out_coords = [0] * len(out_batch)
                    for d in range(len(out_batch) - 1, -1, -1):
                        out_coords[d] = rem % out_batch[d]
                        rem //= out_batch[d]
                    if a_batch_prod > 1:
                        ai = batch_flat_index(a_batch_pad, out_coords)
                        a_arg = add_alias_view(f"{out_name}_a{bi}", a_ref, [m_dim, k_dim], ai * a_mat_elems)
                    else:
                        a_arg = a_ref
                    if b_batch_prod > 1:
                        bi_idx = batch_flat_index(b_batch_pad, out_coords)
                        b_arg = add_alias_view(f"{out_name}_b{bi}", b_ref, [k_dim, n_dim], bi_idx * b_mat_elems)
                    else:
                        b_arg = b_ref
                    o_arg = add_alias_view(f"{out_name}_o{bi}", out_name, [m_dim, n_dim], bi * o_mat_elems)
                    ops.append({
                        "op": "gemm", "segment": str(idx),
                        "args": {"a": a_arg, "b": b_arg, "c": o_arg},
                        "attrs": {"m": m_dim, "n": n_dim, "k": k_dim, "trans_a": False, "trans_b": False},
                    })
        elif op_type in ("Gelu", "Silu", "Tanh"):
            x = node.input[0]
            sh = shapes[x]
            shapes[out_name] = sh
            add_buf(out_name, sh)
            ops.append({"op": op_type.lower(), "segment": str(idx), "args": {"x": ref(x), "y": out_name}, "attrs": {"count": _numel(sh)}})
        elif op_type in ("Add", "Sub", "Mul", "Div"):
            a, b = node.input[0], node.input[1]
            sh_a, sh_b = shapes[a], shapes[b]
            bc = _broadcast_shapes(sh_a, sh_b)
            if bc is None:
                raise NotImplementedError(f"Unsupported ONNX {op_type} broadcast shapes: {sh_a} + {sh_b}")
            a_pad, b_pad, out_sh = bc
            shapes[out_name] = out_sh
            add_buf(out_name, out_sh)
            if op_type == "Add" and sh_a == sh_b:
                ops.append({"op": "residual", "segment": str(idx), "args": {"a": ref(a), "b": ref(b), "y": out_name}, "attrs": {"count": _numel(out_sh)}})
            else:
                _emit_elem_binary_nd(ops, out_name, ref(a), ref(b), a_pad, b_pad, out_sh, "bf16", op_type.lower(), idx)
        elif op_type == "Softmax":
            x = node.input[0]
            sh = shapes[x]
            axis = len(sh) - 1
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(attr.i) % len(sh)
            if len(sh) > 8:
                raise NotImplementedError(f"Unsupported ONNX Softmax rank {len(sh)}")
            shapes[out_name] = sh
            add_buf(out_name, sh)
            src_ref = ref(x)
            if axis != len(sh) - 1:
                perm = [d for d in range(len(sh)) if d != axis] + [axis]
                tmp_name = f"_softmax_perm_{out_name}"
                add_buf(tmp_name, [sh[p] for p in perm])
                ops.append({
                    "op": "permute", "segment": str(idx),
                    "args": {"x": src_ref, "y": tmp_name},
                    "attrs": {"rank": len(sh), "in_shape": sh, "perm": perm, "dtype": "bf16", "out_dtype": "bf16"},
                })
                src_ref = tmp_name
            ops.append({
                "op": "softmax", "segment": str(idx),
                "args": {"x": src_ref, "y": out_name},
                "attrs": {"rows": _numel(sh) // sh[axis], "cols": sh[axis], "dtype": "bf16"},
            })
            if axis != len(sh) - 1:
                inv_perm = [0] * len(sh)
                for p, orig in enumerate(perm):
                    inv_perm[orig] = p
                tmp_inv = f"_softmax_inv_{out_name}"
                add_buf(tmp_inv, sh)
                ops.append({
                    "op": "permute", "segment": str(idx),
                    "args": {"x": out_name, "y": tmp_inv},
                    "attrs": {"rank": len(sh), "in_shape": [sh[p] for p in perm], "perm": inv_perm, "dtype": "bf16", "out_dtype": "bf16"},
                })
                ops.append({"op": "copy", "segment": str(idx), "args": {"src": tmp_inv, "dst": out_name}, "attrs": {"count": _numel(sh), "dtype": "bf16"}})
        elif op_type == "LayerNormalization":
            x = node.input[0]
            sh = shapes[x]
            dim = int(sh[-1])
            rows = _numel(sh) // dim
            eps = 1e-5
            for attr in node.attribute:
                if attr.name == "epsilon":
                    eps = float(attr.f)
            shapes[out_name] = sh
            add_buf(out_name, sh)
            ln_args: dict[str, str] = {"x": ref(x), "y": out_name}
            if len(node.input) > 1 and node.input[1]:
                ln_args["weight"] = ref(node.input[1])
            if len(node.input) > 2 and node.input[2]:
                ln_args["bias"] = ref(node.input[2])
            ops.append({"op": "layernorm", "segment": str(idx), "args": ln_args, "attrs": {"rows": rows, "dim": dim, "eps": eps}})
        elif op_type == "Conv":
            x, w = node.input[0], node.input[1]
            x_sh, w_sh = shapes[x], shapes[w]
            if len(x_sh) != 4 or len(w_sh) != 4:
                raise NotImplementedError(f"Unsupported ONNX Conv rank: x={x_sh}, w={w_sh}.")
            strides = [1, 1]
            pads = [0, 0, 0, 0]
            for attr in node.attribute:
                if attr.name == "strides":
                    strides = list(attr.ints)
                elif attr.name == "pads":
                    pads = list(attr.ints)
            c_out, k_h, k_w = int(w_sh[0]), int(w_sh[2]), int(w_sh[3])
            if k_h != k_w or strides[0] != strides[1] or pads[0] != pads[1]:
                raise NotImplementedError(f"Unsupported asymmetric ONNX Conv: k=({k_h},{k_w}), strides={strides}, pads={pads}.")
            h_out = (int(x_sh[2]) + 2 * int(pads[0]) - k_h) // int(strides[0]) + 1
            w_out = (int(x_sh[3]) + 2 * int(pads[1]) - k_w) // int(strides[1]) + 1
            out_sh = [int(x_sh[0]), c_out, h_out, w_out]
            shapes[out_name] = out_sh
            add_buf(out_name, out_sh, dt="f32")
            c_args: dict[str, str] = {"x": ref(x), "weight": ref(w), "y": out_name}
            if len(node.input) > 2 and node.input[2]:
                c_args["bias"] = ref(node.input[2])
            if int(strides[0]) == 2:
                ops.append({"op": "conv2d_s2", "segment": str(idx), "args": c_args, "attrs": {"c_in": int(x_sh[1]), "c_out": c_out, "h": int(x_sh[2]), "w": int(x_sh[3]), "pad": int(pads[0])}})
            elif int(strides[0]) == 1:
                ops.append({"op": "conv2d", "segment": str(idx), "args": c_args, "attrs": {"c_in": int(x_sh[1]), "c_out": c_out, "h": int(x_sh[2]), "w": int(x_sh[3]), "k_size": k_h, "pad": int(pads[0])}})
            else:
                raise NotImplementedError(f"Unsupported ONNX Conv stride={strides}.")
        elif op_type == "Transpose":
            x = node.input[0]
            sh = shapes[x]
            perm = list(range(len(sh) - 1, -1, -1))
            for attr in node.attribute:
                if attr.name == "perm":
                    perm = list(attr.ints)
            out_sh = [sh[p] for p in perm]
            shapes[out_name] = out_sh
            t2d = _detect_2d_transpose_dims(sh, perm)
            add_buf(out_name, out_sh)
            if t2d is not None:
                ops.append({"op": "transpose_2d", "segment": str(idx), "args": {"x": ref(x), "y": out_name}, "attrs": {"rows": t2d[0], "cols": t2d[1], "dtype": "bf16"}})
            elif len(sh) <= 8:
                ops.append({
                    "op": "permute", "segment": str(idx),
                    "args": {"x": ref(x), "y": out_name},
                    "attrs": {"rank": len(sh), "in_shape": sh, "perm": perm, "dtype": "bf16", "out_dtype": "bf16"},
                })
            else:
                raise NotImplementedError(f"Unsupported ONNX Transpose perm={perm} on shape {sh} (rank > 8).")
        else:
            raise NotImplementedError(f"Unsupported ONNX op '{op_type}' in MxGraph importer.")

    _run_liveness_buffer_aliasing(buffers, inputs, outputs, ops)
    return {"schema_version": 1, "name": name, "symbolic_dims": {}, "buffers": buffers, "inputs": inputs, "outputs": outputs, "ops": ops}


class _DemoResidualMlp(nn.Module):
    """Minimal PyTorch ResidualMLP exported via `torch.export.export()`."""

    def __init__(self, hidden: int = 128, mlp: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden, eps=1e-5)
        self.fc1 = nn.Linear(hidden, mlp, bias=True)
        self.fc2 = nn.Linear(mlp, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class _RealDiTBlock(nn.Module):
    """Production DiT Transformer block: RMSNorm + Multi-Head SDPA (with real transpose(1,2)) + SwiGLU FFN."""

    def __init__(self, hidden: int = 256, num_heads: int = 4, ffn_dim: int = 512) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
        self.w_gate = nn.Linear(hidden, ffn_dim, bias=False)
        self.w_up = nn.Linear(hidden, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class _RealDiTStack(nn.Module):
    """Multi-layer DiT model exported end-to-end via `torch.export.export()` (Audit P0-2)."""

    def __init__(self, num_layers: int = 4, hidden: int = 256, num_heads: int = 4, ffn_dim: int = 512) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_RealDiTBlock(hidden, num_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = nn.RMSNorm(hidden, eps=1e-6)
        self.head = nn.Linear(hidden, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.final_norm(x))


def _build_real_diffusers_unet_wrapper(full_sd15: bool = False) -> tuple[nn.Module, tuple[torch.Tensor, ...]]:
    """
    Instantiates a REAL `diffusers.UNet2DConditionModel` (wrapped to expose pure tensor inputs for `torch.export.export()`).
    """
    from diffusers import UNet2DConditionModel

    if full_sd15:
        unet = UNet2DConditionModel(
            sample_size=32, in_channels=4, out_channels=4,
            layers_per_block=2, block_out_channels=(320, 640, 1280, 1280),
            down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=768, attention_head_dim=8,
        ).eval().to(torch.float32)
        sample = torch.randn(1, 4, 32, 32, dtype=torch.float32)
        emb = torch.randn(1, 1280, dtype=torch.float32)
    else:
        # Compact real Diffusers UNet2DConditionModel with Conv2d + GroupNorm + SiLU + ResnetBlock2D + Downsample2D + Upsample2D
        unet = UNet2DConditionModel(
            sample_size=16, in_channels=4, out_channels=4,
            layers_per_block=1, block_out_channels=(64, 128),
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
            mid_block_type="UNetMidBlock2D",
            norm_num_groups=32,
        ).eval().to(torch.float32)
        sample = torch.randn(1, 4, 16, 16, dtype=torch.float32)
        emb = torch.randn(1, 256, dtype=torch.float32)

    class _UnetForwardWrapper(nn.Module):
        def __init__(self, inner: UNet2DConditionModel) -> None:
            super().__init__()
            self.conv_in = inner.conv_in
            self.down_blocks = inner.down_blocks
            self.mid_block = inner.mid_block
            self.up_blocks = inner.up_blocks
            self.conv_norm_out = inner.conv_norm_out
            self.conv_act = inner.conv_act
            self.conv_out = inner.conv_out

        def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(x)
            down_res = (h,)
            for down_block in self.down_blocks:
                h, res_samples = down_block(hidden_states=h, temb=temb)
                down_res += res_samples
            h = self.mid_block(h, temb)
            for up_block in self.up_blocks:
                n_res = len(up_block.resnets)
                res_samples = down_res[-n_res:]
                down_res = down_res[:-n_res]
                h = up_block(hidden_states=h, res_hidden_states_tuple=res_samples, temb=temb)
            h = self.conv_norm_out(h)
            h = self.conv_act(h)
            return self.conv_out(h)

    return _UnetForwardWrapper(unet).eval(), (sample, emb)


def _save_parity_fixture(parity_dir: Path, example_inputs: tuple[torch.Tensor, ...], expected_out: torch.Tensor, graph: dict[str, Any]) -> None:
    parity_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"inputs": [], "output": {}}
    for name, tensor in zip(graph["inputs"], example_inputs):
        t = tensor.detach().cpu().contiguous()
        fn = f"in_{name}.bin"
        (parity_dir / fn).write_bytes(t.view(torch.uint8).numpy().tobytes())
        meta["inputs"].append({"name": name, "file": fn, "dtype": _dtype_to_mx(t.dtype), "shape": list(t.shape)})
    out_t = expected_out.detach().cpu().contiguous()
    out_fn = "expected_out.bin"
    (parity_dir / out_fn).write_bytes(out_t.view(torch.uint8).numpy().tobytes())
    meta["output"] = {"name": graph["outputs"][0], "file": out_fn, "dtype": _dtype_to_mx(out_t.dtype), "shape": list(out_t.shape)}
    (parity_dir / "parity_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Multi-Pass torch.export & ONNX -> MxGraph v1 offline compiler (dev-only)")
    parser.add_argument("--demo-torch-mlp", action="store_true", help="Trace ResidualMLP via torch.export.export()")
    parser.add_argument("--diffusers-dit", action="store_true", help="Trace a real 4-layer DiT (RMSNorm + MHA SDPA + SwiGLU) via torch.export.export()")
    parser.add_argument("--diffusers-unet", action="store_true", help="Trace a real diffusers.UNet2DConditionModel via torch.export.export()")
    parser.add_argument("--torch-module", type=str, help="Path to python file:factory_fn returning (nn.Module, example_inputs_tuple)")
    parser.add_argument("--onnx", type=Path, help="Input ONNX .onnx ModelProto file")
    parser.add_argument("--name", type=str, default="exported_mxgraph")
    parser.add_argument("--output", type=Path, required=True, help="Output .mxgraph.json path")
    parser.add_argument("--save-weights", type=Path, help="Optional .safetensors output path for traced PyTorch weights")
    parser.add_argument("--save-parity", type=Path, help="Optional directory to save PyTorch reference input/output parity fixture")
    args = parser.parse_args()

    mod: nn.Module | None = None
    example_inputs: tuple[torch.Tensor, ...] | None = None

    if args.demo_torch_mlp:
        torch.manual_seed(42)
        mod = _DemoResidualMlp(hidden=128, mlp=256).to(torch.bfloat16)
        example_inputs = (torch.randn(16, 128, dtype=torch.bfloat16),)
        graph = export_torch_module_to_mxgraph(mod, example_inputs, args.name, args.save_weights)
    elif args.diffusers_dit:
        torch.manual_seed(42)
        mod = _RealDiTStack(num_layers=4, hidden=256, num_heads=4, ffn_dim=512).to(torch.bfloat16)
        example_inputs = (torch.randn(1, 32, 256, dtype=torch.bfloat16),)
        graph = export_torch_module_to_mxgraph(mod, example_inputs, args.name, args.save_weights)
    elif args.diffusers_unet:
        torch.manual_seed(42)
        mod, example_inputs = _build_real_diffusers_unet_wrapper(full_sd15=False)
        graph = export_torch_module_to_mxgraph(mod, example_inputs, args.name, args.save_weights)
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
        raise SystemExit("Specify --diffusers-dit, --diffusers-unet, --demo-torch-mlp, --torch-module <file.py:fn>, or --onnx <model.onnx>.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    if args.save_parity is not None and mod is not None and example_inputs is not None:
        with torch.no_grad():
            expected_out = mod(*example_inputs)
        _save_parity_fixture(args.save_parity, example_inputs, expected_out, graph)

    meta = graph.get("compiler_meta", {})
    print(f"Exported MxGraph v1 '{args.name}' ({len(graph['ops'])} ops, {len(graph['buffers'])} bufs, aliased={meta.get('aliased_buffers', 0)}) -> {args.output}")


if __name__ == "__main__":
    main()
