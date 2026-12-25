#!/usr/bin/env python3
"""
Dev-only regression test for Audit P1-4 exporter coverage.
Verifies that torch.export and ONNX graphs containing generic softmax, slice,
N-D permute/transpose and broadcast binary ops lower to explicit MxGraph v1
primitives (softmax / slice / permute / elem_binary_nd) without silent drops.

Run with: python tools/test_export_mxgraph_ops.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]
    helper = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_mxgraph import export_onnx_to_mxgraph, export_torch_module_to_mxgraph  # noqa: E402


class _GenericOpsModule(nn.Module):
    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        # Non-trivial N-D permute (rank 4, not 2D transpose equivalent)
        p = x.permute(0, 3, 1, 2)
        s = p[:, :, 1:5, ::2]
        sm = torch.softmax(s, dim=-1)
        sm_axis = torch.softmax(sm, dim=1)
        # N-D broadcast add [1, 4, 1, 2] onto [1, 4, 4, 2]
        return sm_axis + bias


def test_torch_export() -> None:
    mod = _GenericOpsModule().eval()
    x = torch.randn(1, 4, 8, 4)
    bias = torch.randn(1, 4, 1, 4)
    graph = export_torch_module_to_mxgraph(mod, (x, bias), "generic_ops")
    ops = [op["op"] for op in graph["ops"]]
    for expected in ("permute", "slice", "softmax"):
        assert expected in ops, f"Missing expected '{expected}' op; got {ops}"
    assert "elem_binary_nd" in ops or "elem_binary_bc" in ops, f"Missing broadcast add; got {ops}"
    assert graph["schema_version"] == 1
    print(f"[PASS] torch.export generic ops: {ops}")


def test_onnx_export() -> None:
    if onnx is None or helper is None or TensorProto is None:
        print("[SKIP] ONNX generic ops: 'onnx' package not installed in this dev-only Python env")
        return
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 4])
    bias = helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1, 8, 1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 4, 4])
    nodes = [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Softmax", ["t"], ["sm"], axis=1),
        helper.make_node("Add", ["sm", "bias"], ["y"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "generic_onnx", [x, bias], [y]))
    onnx.checker.check_model(model)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "generic.onnx"
        onnx.save(model, str(path))
        graph = export_onnx_to_mxgraph(path, "generic_onnx")
    ops = [op["op"] for op in graph["ops"]]
    assert "permute" in ops, f"Missing permute; got {ops}"
    assert "softmax" in ops, f"Missing softmax; got {ops}"
    assert "elem_binary_nd" in ops, f"Missing broadcast elem_binary_nd; got {ops}"
    print(f"[PASS] ONNX generic ops: {ops}")


if __name__ == "__main__":
    test_torch_export()
    test_onnx_export()
