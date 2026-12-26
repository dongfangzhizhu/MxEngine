#!/usr/bin/env python3
"""
Dev-only regression test for Audit P1-4 exporter coverage.
Verifies that torch.export and ONNX graphs lower to explicit MxGraph v1
primitives without silent drops:
  - generic softmax / slice / N-D permute / broadcast binary ops
  - SwiGLU pattern fusion, GQA causal SDPA
  - Conv2d + GroupNorm(+fused SiLU) + residual + Upsample2x
  - scalar arithmetic (aten.add / aten.sub / aten.rsub / aten.mul / aten.div with exact `op_kind=div`) via `fill:` constant buffers
  - tensor-tensor aten.add / aten.sub with non-unit alpha (scalar-scale temporary + residual)
  - batched matmul (B > 1, incl. transposed operand and constant weight operands) via zero-copy `alias_of` slices
  - ONNX Gemm (transA/transB/alpha/beta/C), arbitrary-rank MatMul (batch/broadcast/vector, incl. vector x vector scalar) and generic ops
  - SDPA additive attn_mask (f32/bf16, broadcast or per-head) lowered through `cross_attn.attn_bias`;
    GQA masks/cross-attention (`num_kv_heads`) and boolean masks (u8->f32 cast + additive remap)

Run with: python tools/test_export_mxgraph_ops.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]
    helper = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_mxgraph import export_onnx_to_mxgraph, export_torch_module_to_mxgraph  # noqa: E402


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _validate_graph_structure(graph: dict) -> None:
    """Structural sanity: unique buffers, valid alias views, no dangling activation references."""
    assert graph["schema_version"] == 1, "schema_version must be 1"
    by_name: dict[str, dict] = {}
    for b in graph["buffers"]:
        name = b["name"]
        assert name not in by_name, f"duplicate buffer '{name}'"
        by_name[name] = b
    for b in graph["buffers"]:
        if "alias_of" in b:
            parent_name = b["alias_of"]
            off = int(b.get("offset_elems", "0"))
            assert off >= 0, f"alias '{b['name']}' has negative offset_elems {off}"
            if not parent_name.startswith("w:"):
                assert parent_name in by_name, f"alias '{b['name']}' parent '{parent_name}' not declared before it"
                assert "alias_of" not in by_name[parent_name], "chained alias not expected"
                need = off + _numel(b["shape"])
                avail = _numel(by_name[parent_name]["shape"])
                assert need <= avail, f"alias '{b['name']}' range [{off},{need}) exceeds parent '{parent_name}' elems {avail}"
        init = b.get("init")
        if init is not None:
            assert init in ("zeros", "ones", "eye") or init.startswith("fill:"), f"unexpected init '{init}' on '{b['name']}'"
    declared = set(by_name)
    external = set(graph["inputs"]) | set(graph["outputs"])
    for name in external:
        assert name in declared, f"boundary buffer '{name}' not declared"
    written: set[str] = set()
    read: set[str] = set()
    for op in graph["ops"]:
        args = op.get("args") or {}
        for key, val in args.items():
            if not isinstance(val, str) or val.startswith("w:"):
                continue
            assert val in declared, f"op '{op['op']}' arg '{key}' references undeclared buffer '{val}'"
            if key in ("y", "c", "dst"):
                written.add(val)
            else:
                read.add(val)
    for out in graph["outputs"]:
        written_parents = {by_name[w]["alias_of"] for w in written if "alias_of" in by_name[w]}
        assert (
            out in written or out in written_parents or out in read
            or by_name[out].get("alias_of") or by_name[out].get("init") is not None
        ), f"output '{out}' is never produced"


class _GenericOpsModule(nn.Module):
    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        # Non-trivial N-D permute (rank 4, not 2D transpose equivalent)
        p = x.permute(0, 3, 1, 2)
        s = p[:, :, 1:5, ::2]
        sm = torch.softmax(s, dim=-1)
        sm_axis = torch.softmax(sm, dim=1)
        # N-D broadcast add [1, 4, 1, 2] onto [1, 4, 4, 2]
        return sm_axis + bias


class _SwiGluModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(64, 128)
        self.w2 = nn.Linear(64, 128)
        self.w3 = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class _GqaCausalModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(64, 128)
        self.k = nn.Linear(64, 64)
        self.v = nn.Linear(64, 64)
        self.o = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, 4, 32).transpose(1, 2)
        k = self.k(x).view(b, s, 2, 32).transpose(1, 2)
        v = self.v(x).view(b, s, 2, 32).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        a = a.transpose(1, 2).contiguous().view(b, s, 128)
        return self.o(a)


class _ConvBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(16, 32, 3, padding=1)
        self.gn = nn.GroupNorm(4, 32)
        self.c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn(self.c1(x)))
        h = self.c2(h) + h
        return self.up(h)


class _ScalarAdd(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.5


class _ScalarSub(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - 0.5


class _ScalarRsub(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1.5 - x


class _ScalarMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.5


class _ScalarDiv(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / 4.0


class _BatchedMatmulConstW(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 16, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.w)


class _SdpaAdditiveMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(64, 128)
        self.k = nn.Linear(64, 128)
        self.v = nn.Linear(64, 128)
        self.o = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, 2, 64).transpose(1, 2)
        k = self.k(x).view(b, s, 2, 64).transpose(1, 2)
        v = self.v(x).view(b, s, 2, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).contiguous().view(b, s, 128)
        return self.o(a)


class _SdpaGqaAdditiveMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(64, 256)
        self.k = nn.Linear(64, 128)
        self.v = nn.Linear(64, 128)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, 4, 64).transpose(1, 2)
        k = self.k(x).view(b, s, 2, 64).transpose(1, 2)
        v = self.v(x).view(b, s, 2, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return a.transpose(1, 2).contiguous().view(b, s, 256)


class _SdpaGqaCrossNoMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(64, 256)
        self.k = nn.Linear(64, 128)
        self.v = nn.Linear(64, 128)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, sq, _ = x.shape
        sk = ctx.shape[1]
        q = self.q(x).view(b, sq, 4, 64).transpose(1, 2)
        k = self.k(ctx).view(b, sk, 2, 64).transpose(1, 2)
        v = self.v(ctx).view(b, sk, 2, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return a.transpose(1, 2).contiguous().view(b, sq, 256)


class _BatchedMatmul(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)


class _BatchedMatmulTransB(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b.transpose(1, 2))


def test_torch_export() -> None:
    mod = _GenericOpsModule().eval()
    x = torch.randn(1, 4, 8, 4)
    bias = torch.randn(1, 4, 1, 4)
    graph = export_torch_module_to_mxgraph(mod, (x, bias), "generic_ops")
    _validate_graph_structure(graph)
    ops = [op["op"] for op in graph["ops"]]
    for expected in ("permute", "slice", "softmax"):
        assert expected in ops, f"Missing expected '{expected}' op; got {ops}"
    assert "elem_binary_nd" in ops or "elem_binary_bc" in ops, f"Missing broadcast add; got {ops}"
    print(f"[PASS] torch.export generic ops: {ops}")


def test_swiglu_fusion() -> None:
    graph = export_torch_module_to_mxgraph(_SwiGluModule().eval(), (torch.randn(1, 16, 64),), "swiglu")
    _validate_graph_structure(graph)
    ops = [op["op"] for op in graph["ops"]]
    assert "swiglu" in ops, f"SwiGLU pattern must fuse to native 'swiglu'; got {ops}"
    assert ops.count("silu") == 0, f"silu should be fused away; got {ops}"
    print(f"[PASS] torch.export SwiGLU fusion: {ops}")


def test_gqa_causal() -> None:
    graph = export_torch_module_to_mxgraph(_GqaCausalModule().eval(), (torch.randn(1, 16, 64),), "gqa_causal")
    _validate_graph_structure(graph)
    gqa = [op for op in graph["ops"] if op["op"] == "gqa_sdpa"]
    assert len(gqa) == 1, f"expected one gqa_sdpa op; got {[o['op'] for o in graph['ops']]}"
    attrs = gqa[0]["attrs"]
    assert attrs["num_q_heads"] == 4 and attrs["num_kv_heads"] == 2 and attrs["is_causal"] is True, attrs
    print(f"[PASS] torch.export GQA causal: {attrs}")


def test_conv_groupnorm_upsample() -> None:
    graph = export_torch_module_to_mxgraph(_ConvBlock().eval(), (torch.randn(1, 16, 8, 8),), "conv_block")
    _validate_graph_structure(graph)
    ops = [op["op"] for op in graph["ops"]]
    for expected in ("conv2d", "groupnorm", "residual", "upsample2x"):
        assert expected in ops, f"Missing '{expected}' in {ops}"
    gn = [op for op in graph["ops"] if op["op"] == "groupnorm"]
    assert len(gn) == 1 and gn[0]["attrs"]["apply_silu"] is True, f"GroupNorm+SiLU fusion missing: {gn}"
    print(f"[PASS] torch.export Conv+GroupNorm+Upsample: {ops}")


def _assert_scalar_fill(
    graph: dict,
    expected_add: float | None,
    expected_mul: float | None,
    expected_div: float | None = None,
) -> None:
    ops = [op for op in graph["ops"] if op["op"] == "elem_binary_bc"]
    by_name = {b["name"]: b for b in graph["buffers"]}
    fills = sorted(float(b["init"][len("fill:"):]) for b in graph["buffers"] if str(b.get("init", "")).startswith("fill:"))
    if expected_add is not None:
        assert any(op["attrs"]["op_kind"] == "add" and op["attrs"]["broadcast"] == "scalar" for op in ops), f"no scalar add: {ops}"
        assert any(abs(v - expected_add) < 1e-6 for v in fills), f"missing fill {expected_add}: {fills}"
    if expected_mul is not None:
        assert any(op["attrs"]["op_kind"] == "mul" and op["attrs"]["broadcast"] == "scalar" for op in ops), f"no scalar mul: {ops}"
        assert any(abs(v - expected_mul) < 1e-6 for v in fills), f"missing fill {expected_mul}: {fills}"
    if expected_div is not None:
        assert any(op["attrs"]["op_kind"] == "div" and op["attrs"]["broadcast"] == "scalar" for op in ops), f"no scalar div: {ops}"
        assert any(abs(v - expected_div) < 1e-6 for v in fills), f"missing fill {expected_div}: {fills}"
    for op in ops:
        bdef = by_name[op["args"]["b"]]
        assert bdef["shape"] == ["1"], f"scalar operand buffer must have shape ['1']; got {bdef}"


def test_scalar_arithmetic() -> None:
    x = torch.randn(1, 8, 16)
    g_add = export_torch_module_to_mxgraph(_ScalarAdd().eval(), (x,), "scalar_add")
    _validate_graph_structure(g_add)
    _assert_scalar_fill(g_add, expected_add=1.5, expected_mul=None)

    g_sub = export_torch_module_to_mxgraph(_ScalarSub().eval(), (x,), "scalar_sub")
    _validate_graph_structure(g_sub)
    _assert_scalar_fill(g_sub, expected_add=-0.5, expected_mul=None)

    g_rsub = export_torch_module_to_mxgraph(_ScalarRsub().eval(), (x,), "scalar_rsub")
    _validate_graph_structure(g_rsub)
    _assert_scalar_fill(g_rsub, expected_add=1.5, expected_mul=-1.0)
    assert [op["op"] for op in g_rsub["ops"]] == ["elem_binary_bc", "elem_binary_bc"], g_rsub["ops"]

    # Scalar multiply / divide must also lower to elem_binary_bc(scalar) + fill: (no scale_bf16/linear_combine_f32).
    g_mul = export_torch_module_to_mxgraph(_ScalarMul().eval(), (x,), "scalar_mul")
    _validate_graph_structure(g_mul)
    _assert_scalar_fill(g_mul, expected_add=None, expected_mul=2.5)
    assert [op["op"] for op in g_mul["ops"]] == ["elem_binary_bc"], g_mul["ops"]

    g_div = export_torch_module_to_mxgraph(_ScalarDiv().eval(), (x,), "scalar_div")
    _validate_graph_structure(g_div)
    # Exact divisor (4.0) with op_kind=div; no reciprocal multiply, no legacy scale_bf16/linear_combine_f32.
    _assert_scalar_fill(g_div, expected_add=None, expected_mul=None, expected_div=4.0)
    assert [op["op"] for op in g_div["ops"]] == ["elem_binary_bc"], g_div["ops"]
    assert g_div["ops"][0]["attrs"]["op_kind"] == "div", g_div["ops"]
    for g in (g_mul, g_div):
        ops_names = {op["op"] for op in g["ops"]}
        assert "scale_bf16" not in ops_names and "linear_combine_f32" not in ops_names, g["ops"]
    print("[PASS] torch.export scalar arithmetic (add/sub/rsub/mul/div -> elem_binary_bc + fill: consts)")


class _AlphaAdd(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.add.Tensor(a, b, alpha=2.5)


class _AlphaSub(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.sub.Tensor(a, b, alpha=0.5)


def test_tensor_alpha_add_sub() -> None:
    a = torch.randn(1, 4, 8)
    b = torch.randn(1, 4, 8)
    g_add = export_torch_module_to_mxgraph(_AlphaAdd().eval(), (a, b), "alpha_add")
    _validate_graph_structure(g_add)
    assert [op["op"] for op in g_add["ops"]] == ["elem_binary_bc", "residual"], g_add["ops"]
    _assert_scalar_fill(g_add, expected_add=None, expected_mul=2.5)
    assert g_add["ops"][1]["args"]["a"] == "a" and g_add["ops"][1]["args"]["b"] == "add_alpha", g_add["ops"]

    g_sub = export_torch_module_to_mxgraph(_AlphaSub().eval(), (a, b), "alpha_sub")
    _validate_graph_structure(g_sub)
    assert [op["op"] for op in g_sub["ops"]] == ["elem_binary_bc", "residual"], g_sub["ops"]
    _assert_scalar_fill(g_sub, expected_add=None, expected_mul=-0.5)
    assert g_sub["ops"][1]["args"]["a"] == "a" and g_sub["ops"][1]["args"]["b"] == "sub_alpha", g_sub["ops"]
    print("[PASS] torch.export tensor-tensor add/sub with non-unit alpha (scale + residual)")


def test_batched_matmul() -> None:
    a = torch.randn(2, 8, 16)
    b = torch.randn(2, 16, 4)
    graph = export_torch_module_to_mxgraph(_BatchedMatmul().eval(), (a, b), "bmm_b2")
    _validate_graph_structure(graph)
    gemms = [op for op in graph["ops"] if op["op"] == "gemm"]
    assert len(gemms) == 2, f"expected 2 per-batch gemms; got {[o['op'] for o in graph['ops']]}"
    for g in gemms:
        assert g["attrs"]["m"] == 8 and g["attrs"]["k"] == 16 and g["attrs"]["n"] == 4, g["attrs"]
        assert g["attrs"]["trans_a"] is False and g["attrs"]["trans_b"] is False, g["attrs"]
    aliases = [bdef for bdef in graph["buffers"] if "alias_of" in bdef]
    assert len(aliases) == 6, f"expected 3 aliases x 2 batches; got {aliases}"
    offsets = sorted(int(bdef["offset_elems"]) for bdef in aliases if bdef["alias_of"] == "b")
    assert offsets == [0, 64], f"B batch offsets must be [0, 64]; got {offsets}"

    # Batched matmul with transposed B operand (b stored [B, N, K]) -> trans_b=True without materializing a permute.
    bt = torch.randn(2, 4, 16)
    graph_t = export_torch_module_to_mxgraph(_BatchedMatmulTransB().eval(), (a, bt), "bmm_trans_b")
    _validate_graph_structure(graph_t)
    gemms_t = [op for op in graph_t["ops"] if op["op"] == "gemm"]
    assert len(gemms_t) == 2, f"expected 2 gemms; got {[o['op'] for o in graph_t['ops']]}"
    for g in gemms_t:
        assert g["attrs"]["trans_b"] is True and g["attrs"]["trans_a"] is False, g["attrs"]
    assert all(op["op"] != "permute" for op in graph_t["ops"]), "transposed B must not materialize a permute"
    b_aliases = [bdef for bdef in graph_t["buffers"] if bdef.get("alias_of") == "b"]
    assert len(b_aliases) == 2 and all(bdef["shape"] == ["4", "16"] for bdef in b_aliases), b_aliases

    # Batched matmul with a constant weight operand (`w:`): weight slices alias the weight store (zero-copy).
    graph_w = export_torch_module_to_mxgraph(_BatchedMatmulConstW().eval(), (torch.randn(2, 8, 16),), "bmm_const_w")
    _validate_graph_structure(graph_w)
    gemms_w = [op for op in graph_w["ops"] if op["op"] == "gemm"]
    assert len(gemms_w) == 2, f"expected 2 gemms for constant-weight BMM; got {[o['op'] for o in graph_w['ops']]}"
    w_aliases = sorted(
        (int(b["offset_elems"]), b["shape"]) for b in graph_w["buffers"] if b.get("alias_of") == "w:w"
    )
    assert w_aliases == [(0, ["16", "4"]), (64, ["16", "4"])], f"weight alias slices wrong: {w_aliases}"
    assert all(g["args"]["b"].endswith(f"_b{i}") for i, g in enumerate(gemms_w)), gemms_w
    print(
        f"[PASS] torch.export batched matmul B=2 (plain + trans_b + constant weight) "
        f"ops={[op['op'] for op in graph_w['ops']]}"
    )


def test_sdpa_additive_attn_mask() -> None:
    # BF16 attention with additive float mask: broadcast mask is expanded to [heads, seq_q, seq_kv]
    # and passed to `cross_attn` as `attn_bias`; bf16 mask is cast to f32 first; bool mask is rejected.
    torch.manual_seed(0)
    mod = _SdpaAdditiveMask().eval().to(torch.bfloat16)
    x = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    mask_f32 = torch.randn(1, 1, 16, 16, dtype=torch.float32)
    g_bc = export_torch_module_to_mxgraph(mod, (x, mask_f32), "sdpa_mask_f32_bcast")
    _validate_graph_structure(g_bc)
    ops_bc = [op["op"] for op in g_bc["ops"]]
    assert "cross_attn" in ops_bc and "gqa_sdpa" not in ops_bc and "sdpa" not in ops_bc, ops_bc
    nd_bc = [op for op in g_bc["ops"] if op["op"] == "elem_binary_nd"]
    assert len(nd_bc) == 1, f"expected 1 broadcast expand for mask; got {nd_bc}"
    assert nd_bc[0]["attrs"]["a_shape"] == [1, 16, 16] and nd_bc[0]["attrs"]["out_shape"] == [2, 16, 16], nd_bc[0]
    ca_bc = next(op for op in g_bc["ops"] if op["op"] == "cross_attn")
    assert ca_bc["attrs"]["num_heads"] == 2 and ca_bc["attrs"]["seq_q"] == 16 and ca_bc["attrs"]["seq_kv"] == 16, ca_bc
    assert abs(ca_bc["attrs"]["scale"] - (1.0 / (64 ** 0.5))) < 1e-6, ca_bc
    assert ca_bc["args"]["attn_bias"] == nd_bc[0]["args"]["y"], (ca_bc, nd_bc[0])

    # Full per-head f32 mask [1, H, S, S] -> direct attn_bias (no broadcast op).
    mask_full = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    g_full = export_torch_module_to_mxgraph(mod, (x, mask_full), "sdpa_mask_f32_full")
    _validate_graph_structure(g_full)
    assert all(op["op"] != "elem_binary_nd" for op in g_full["ops"]), [o["op"] for o in g_full["ops"]]
    ca_full = next(op for op in g_full["ops"] if op["op"] == "cross_attn")
    assert ca_full["args"]["attn_bias"] == "mask", ca_full

    # BF16 per-head mask -> explicit `cast` bf16->f32 followed by cross_attn.
    mask_bf16 = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
    g_bf = export_torch_module_to_mxgraph(mod, (x, mask_bf16), "sdpa_mask_bf16")
    _validate_graph_structure(g_bf)
    casts = [op for op in g_bf["ops"] if op["op"] == "cast"]
    assert len(casts) == 1, f"expected bf16->f32 mask cast; got {casts}"
    assert casts[0]["attrs"]["in_dtype"] == "bf16" and casts[0]["attrs"]["out_dtype"] == "f32", casts[0]
    assert casts[0]["attrs"]["count"] == 2 * 16 * 16, casts[0]
    ca_bf = next(op for op in g_bf["ops"] if op["op"] == "cross_attn")
    assert ca_bf["args"]["attn_bias"] == casts[0]["args"]["dst"], (ca_bf, casts[0])

    # Boolean mask (True = attend): u8 0/1 placeholder -> cast u8->f32 -> (m - 1) * 1e9 ->
    # broadcast to [heads, seq_q, seq_kv] -> cross_attn.attn_bias (no silent drop).
    mask_bool = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    mask_bool[:, :, :, 0] = True
    g_bool = export_torch_module_to_mxgraph(mod, (x, mask_bool), "sdpa_mask_bool")
    _validate_graph_structure(g_bool)
    mask_buf = next(b for b in g_bool["buffers"] if b["name"] == "mask")
    assert mask_buf["dtype"] == "u8", mask_buf
    casts_bool = [op for op in g_bool["ops"] if op["op"] == "cast"]
    assert len(casts_bool) == 1, f"expected single u8->f32 mask cast; got {casts_bool}"
    assert casts_bool[0]["attrs"]["in_dtype"] == "u8" and casts_bool[0]["attrs"]["out_dtype"] == "f32", casts_bool[0]
    assert casts_bool[0]["attrs"]["count"] == 16 * 16 and casts_bool[0]["args"]["src"] == "mask", casts_bool[0]
    bc_bool = [op for op in g_bool["ops"] if op["op"] == "elem_binary_bc"]
    assert [op["attrs"]["op_kind"] for op in bc_bool] == ["add", "mul"], bc_bool
    assert all(op["attrs"]["dtype"] == "f32" and op["attrs"]["broadcast"] == "scalar" for op in bc_bool), bc_bool
    assert bc_bool[0]["args"]["a"] == casts_bool[0]["args"]["dst"], bc_bool[0]
    assert bc_bool[1]["args"]["a"] == bc_bool[0]["args"]["y"], bc_bool[1]
    fills_bool = sorted(b["init"] for b in g_bool["buffers"] if b.get("init", "").startswith("fill:"))
    assert fills_bool == ["fill:-1.0", "fill:1000000000.0"], fills_bool
    nd_bool = [op for op in g_bool["ops"] if op["op"] == "elem_binary_nd"]
    assert len(nd_bool) == 1 and nd_bool[0]["args"]["a"] == bc_bool[1]["args"]["y"], (nd_bool, bc_bool[1])
    ca_bool = next(op for op in g_bool["ops"] if op["op"] == "cross_attn")
    assert ca_bool["args"]["attn_bias"] == nd_bool[0]["args"]["y"], (ca_bool, nd_bool[0])
    print(
        f"[PASS] torch.export SDPA additive/boolean attn_mask (f32/bf16/bool -> cross_attn.attn_bias): "
        f"{ops_bc}"
    )


def test_sdpa_gqa_mask_and_cross() -> None:
    # GQA (4 query heads / 2 KV heads): additive mask + cross-attention without mask lower to
    # `cross_attn` with `num_kv_heads=2`; F32 attn_bias stays per query head [4, seq_q, seq_kv].
    torch.manual_seed(0)
    mod = _SdpaGqaAdditiveMask().eval().to(torch.bfloat16)
    x = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    mask = torch.randn(1, 1, 16, 16, dtype=torch.float32)
    g = export_torch_module_to_mxgraph(mod, (x, mask), "sdpa_gqa_mask")
    _validate_graph_structure(g)
    ca = next(op for op in g["ops"] if op["op"] == "cross_attn")
    assert ca["attrs"]["num_heads"] == 4 and ca["attrs"]["num_kv_heads"] == 2, ca
    assert ca["attrs"]["seq_q"] == 16 and ca["attrs"]["seq_kv"] == 16, ca
    kbuf = next(b for b in g["buffers"] if b["name"] == ca["args"]["k"])
    vbuf = next(b for b in g["buffers"] if b["name"] == ca["args"]["v"])
    assert _numel(kbuf["shape"]) == 16 * 2 * 64 and _numel(vbuf["shape"]) == 16 * 2 * 64, (kbuf, vbuf)
    nd = [op for op in g["ops"] if op["op"] == "elem_binary_nd"]
    assert len(nd) == 1 and nd[0]["attrs"]["a_shape"] == [1, 16, 16] and nd[0]["attrs"]["out_shape"] == [4, 16, 16], nd
    assert ca["args"]["attn_bias"] == nd[0]["args"]["y"], (ca, nd[0])

    # GQA cross-attention (seq_q != seq_kv), no mask.
    mod2 = _SdpaGqaCrossNoMask().eval().to(torch.bfloat16)
    ctx = torch.randn(1, 24, 64, dtype=torch.bfloat16)
    g2 = export_torch_module_to_mxgraph(mod2, (x, ctx), "sdpa_gqa_cross")
    _validate_graph_structure(g2)
    ca2 = next(op for op in g2["ops"] if op["op"] == "cross_attn")
    assert ca2["attrs"]["num_heads"] == 4 and ca2["attrs"]["num_kv_heads"] == 2, ca2
    assert ca2["attrs"]["seq_q"] == 16 and ca2["attrs"]["seq_kv"] == 24, ca2
    assert "attn_bias" not in ca2["args"], ca2

    print(
        f"[PASS] torch.export SDPA GQA attn_mask/cross_attn (num_kv_heads=2, mask per query head): "
        f"{[op['op'] for op in g['ops']]}"
    )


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
    _validate_graph_structure(graph)
    ops = [op["op"] for op in graph["ops"]]
    assert "permute" in ops, f"Missing permute; got {ops}"
    assert "softmax" in ops, f"Missing softmax; got {ops}"
    assert "elem_binary_nd" in ops, f"Missing broadcast elem_binary_nd; got {ops}"
    print(f"[PASS] ONNX generic ops: {ops}")


def _run_onnx(nodes, inputs, outputs, initializers, name: str) -> dict:
    assert onnx is not None and helper is not None and TensorProto is not None
    graph_proto = helper.make_graph(nodes, name, inputs, outputs, initializer=initializers)
    model = helper.make_model(graph_proto)
    onnx.checker.check_model(model)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"{name}.onnx"
        onnx.save(model, str(path))
        graph = export_onnx_to_mxgraph(path, name)
    _validate_graph_structure(graph)
    return graph


def test_onnx_gemm_and_matmul() -> None:
    if onnx is None or helper is None or TensorProto is None:
        print("[SKIP] ONNX Gemm/MatMul: 'onnx' package not installed")
        return
    # Case 1: Gemm transB=1, B stored [N,K], alpha=1, C=[N] bias (beta default 1)
    a1 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])
    y1 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 16])
    w1 = helper.make_tensor("w", TensorProto.FLOAT, [16, 8], [0.0] * (16 * 8))
    c1 = helper.make_tensor("c", TensorProto.FLOAT, [16], [0.0] * 16)
    g1 = _run_onnx(
        [helper.make_node("Gemm", ["a", "w", "c"], ["y"], transB=1)],
        [a1], [y1], [w1, c1], "gemm_transb",
    )
    gemm1 = next(op for op in g1["ops"] if op["op"] == "gemm")
    assert gemm1["attrs"]["trans_b"] is True and gemm1["attrs"]["trans_a"] is False, gemm1
    assert gemm1["attrs"]["m"] == 4 and gemm1["attrs"]["n"] == 16 and gemm1["attrs"]["k"] == 8, gemm1["attrs"]
    assert [op["op"] for op in g1["ops"]] == ["gemm", "add_bias"], g1["ops"]

    # Case 2: Gemm transB=0 (ONNX default!), B stored [K,N], alpha=0.5, beta=0.25, C=[N] bias
    a2 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])
    y2 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 16])
    w2 = helper.make_tensor("w", TensorProto.FLOAT, [8, 16], [0.0] * (8 * 16))
    c2 = helper.make_tensor("c", TensorProto.FLOAT, [16], [0.0] * 16)
    g2 = _run_onnx(
        [helper.make_node("Gemm", ["a", "w", "c"], ["y"], alpha=0.5, beta=0.25)],
        [a2], [y2], [w2, c2], "gemm_alpha_beta",
    )
    gemm2 = next(op for op in g2["ops"] if op["op"] == "gemm")
    assert gemm2["attrs"]["trans_b"] is False, gemm2
    assert abs(gemm2["attrs"]["alpha"] - 0.5) < 1e-6, gemm2["attrs"]
    ops2 = [op["op"] for op in g2["ops"]]
    assert ops2 == ["gemm", "elem_binary_bc", "add_bias"], ops2
    beta_op = g2["ops"][1]
    assert beta_op["attrs"]["op_kind"] == "mul" and beta_op["attrs"]["broadcast"] == "scalar", beta_op
    fills = [b["init"] for b in g2["buffers"] if str(b.get("init", "")).startswith("fill:")]
    assert any(abs(float(f[len("fill:"):]) - 0.25) < 1e-6 for f in fills), fills

    # Case 3: 2-D MatMul -> gemm with trans_b=False
    a3 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])
    y3 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 16])
    w3 = helper.make_tensor("w", TensorProto.FLOAT, [8, 16], [0.0] * (8 * 16))
    g3 = _run_onnx([helper.make_node("MatMul", ["a", "w"], ["y"])], [a3], [y3], [w3], "matmul2d")
    gemm3 = next(op for op in g3["ops"] if op["op"] == "gemm")
    assert gemm3["attrs"]["trans_a"] is False and gemm3["attrs"]["trans_b"] is False, gemm3
    assert gemm3["attrs"]["m"] == 4 and gemm3["attrs"]["n"] == 16 and gemm3["attrs"]["k"] == 8, gemm3["attrs"]
    print(f"[PASS] ONNX Gemm(transB/alpha/beta) + MatMul: {ops2}")


def test_onnx_matmul_general() -> None:
    if onnx is None or helper is None or TensorProto is None:
        print("[SKIP] ONNX arbitrary-rank MatMul: 'onnx' package not installed")
        return
    # Case 1: batched MatMul A [2,8,16], constant B [2,16,4] -> two per-batch GEMMs + weight alias slices.
    a1 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 8, 16])
    y1 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8, 4])
    b1 = helper.make_tensor("b", TensorProto.FLOAT, [2, 16, 4], [0.0] * (2 * 16 * 4))
    g1 = _run_onnx([helper.make_node("MatMul", ["a", "b"], ["y"])], [a1], [y1], [b1], "mm_batch_const")
    gemms1 = [op for op in g1["ops"] if op["op"] == "gemm"]
    assert len(gemms1) == 2, f"expected 2 per-batch gemms; got {[o['op'] for o in g1['ops']]}"
    assert all(g["attrs"]["m"] == 8 and g["attrs"]["n"] == 4 and g["attrs"]["k"] == 16 for g in gemms1), gemms1
    b_aliases1 = sorted(
        (int(b["offset_elems"]), b["shape"]) for b in g1["buffers"] if b.get("alias_of") == "w:b"
    )
    assert b_aliases1 == [(0, ["16", "4"]), (64, ["16", "4"])], b_aliases1
    o_aliases1 = sorted(
        (int(b["offset_elems"]), b["shape"]) for b in g1["buffers"] if b.get("alias_of") == "y"
    )
    assert o_aliases1 == [(0, ["8", "4"]), (32, ["8", "4"])], o_aliases1

    # Case 2: batch broadcast A [1,8,16] x B [2,16,4] -> A reused directly, B sliced, output [2,8,4].
    a2 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 8, 16])
    g2 = _run_onnx([helper.make_node("MatMul", ["a", "b"], ["y"])], [a2], [y1], [b1], "mm_batch_bcast")
    gemms2 = [op for op in g2["ops"] if op["op"] == "gemm"]
    assert len(gemms2) == 2 and all(g["args"]["a"] == "a" for g in gemms2), gemms2
    assert all(b.get("alias_of") != "a" for b in g2["buffers"]), g2["buffers"]
    assert next(b for b in g2["buffers"] if b["name"] == "y")["shape"] == ["2", "8", "4"], g2["buffers"]

    # Case 3: vector x matrix [8] x [8,4] -> GEMM [1,8] x [8,4] -> [4].
    av = helper.make_tensor_value_info("a", TensorProto.FLOAT, [8])
    yv = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    bv = helper.make_tensor("b", TensorProto.FLOAT, [8, 4], [0.0] * (8 * 4))
    g3 = _run_onnx([helper.make_node("MatMul", ["a", "b"], ["y"])], [av], [yv], [bv], "mm_vec")
    gemm3 = next(op for op in g3["ops"] if op["op"] == "gemm")
    assert (gemm3["attrs"]["m"], gemm3["attrs"]["k"], gemm3["attrs"]["n"]) == (1, 8, 4), gemm3
    assert next(b for b in g3["buffers"] if b["name"] == "y")["shape"] == ["4"], g3["buffers"]

    # Case 4: matrix x vector [4,8] x [8] -> GEMM [4,8] x [8,1] -> [4].
    am = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])
    ym = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    bvv = helper.make_tensor("b", TensorProto.FLOAT, [8], [0.0] * 8)
    g4 = _run_onnx([helper.make_node("MatMul", ["a", "b"], ["y"])], [am], [ym], [bvv], "mm_matvec")
    gemm4 = next(op for op in g4["ops"] if op["op"] == "gemm")
    assert (gemm4["attrs"]["m"], gemm4["attrs"]["k"], gemm4["attrs"]["n"]) == (4, 8, 1), gemm4
    assert next(b for b in g4["buffers"] if b["name"] == "y")["shape"] == ["4"], g4["buffers"]

    # Case 5: vector x vector [8] x [8] -> rank-0 scalar, lowered as GEMM [1,8] x [8,1] -> 1 element buffer.
    a5 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [8])
    b5 = helper.make_tensor_value_info("b", TensorProto.FLOAT, [8])
    y5 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [])
    g5 = _run_onnx([helper.make_node("MatMul", ["a", "b"], ["y"])], [a5, b5], [y5], [], "mm_vecvec")
    gemm5 = next(op for op in g5["ops"] if op["op"] == "gemm")
    assert (gemm5["attrs"]["m"], gemm5["attrs"]["k"], gemm5["attrs"]["n"]) == (1, 8, 1), gemm5
    assert next(b for b in g5["buffers"] if b["name"] == "y")["shape"] == ["1"], g5["buffers"]
    print(
        f"[PASS] ONNX arbitrary-rank MatMul (batch + broadcast + vec/matvec + vec-vec scalar): "
        f"{[op['op'] for op in g1['ops']]}"
    )


if __name__ == "__main__":
    test_torch_export()
    test_swiglu_fusion()
    test_gqa_causal()
    test_conv_groupnorm_upsample()
    test_scalar_arithmetic()
    test_tensor_alpha_add_sub()
    test_batched_matmul()
    test_sdpa_additive_attn_mask()
    test_sdpa_gqa_mask_and_cross()
    test_onnx_export()
    test_onnx_gemm_and_matmul()
    test_onnx_matmul_general()
    print("ALL EXPORTER REGRESSION TESTS PASSED")
