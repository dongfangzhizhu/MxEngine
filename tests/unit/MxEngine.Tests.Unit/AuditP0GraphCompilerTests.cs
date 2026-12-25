using MxEngine.Nodes.Sdk;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P0-2 gates: the compiler's Pass 1 (dependency DAG / cycle detection / DCE) and
/// Pass 2 (exact liveness Activation Arena) must execute on REAL model graphs that use
/// <c>call</c>, <c>repeat</c>, <c>alias_of</c> and in-place buffer mutation, and external
/// boundary ports must be explicitly enforced.
/// </summary>
public sealed class AuditP0GraphCompilerTests
{
    [Fact]
    public void RealGraph_CallRepeatAliasAndInPlaceWrites_StillRunPass1AndPass2()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "real_control_flow_graph",
          "symbolic_dims": { "layers": 3, "dim": 1024 },
          "buffers": [
            { "name": "x",       "dtype": "f32", "shape": ["dim"] },
            { "name": "out",     "dtype": "f32", "shape": ["dim"] },
            { "name": "cur",     "dtype": "f32", "shape": ["dim"] },
            { "name": "tmp",     "dtype": "f32", "shape": ["dim"] },
            { "name": "scratch", "dtype": "f32", "shape": ["dim"] },
            { "name": "alias",   "dtype": "f32", "shape": ["dim"], "alias_of": "scratch", "offset_elems": "0" },
            { "name": "dead",    "dtype": "f32", "shape": ["dim"] },
            { "name": "state",   "dtype": "f32", "shape": ["dim"], "visibility": "external" }
          ],
          "inputs": ["x", "state"],
          "outputs": ["out"],
          "subgraphs": {
            "layer": {
              "schema_version": 1,
              "name": "layer",
              "ops": [
                { "op": "copy", "args": { "src": "x", "dst": "cur" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "copy", "args": { "src": "cur", "dst": "tmp" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "residual", "args": { "a": "tmp", "b": "state", "y": "cur" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "copy", "args": { "src": "cur", "dst": "scratch" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "residual", "args": { "a": "alias", "b": "scratch", "y": "out" }, "attrs": { "count": "dim", "dtype": "f32" } }
              ]
            }
          },
          "ops": [
            {
              "op": "repeat", "var": "i", "count": "layers",
              "body": [
                { "op": "call", "target": "layer" },
                { "op": "copy", "args": { "src": "out", "dst": "dead" }, "attrs": { "count": "dim", "dtype": "f32" } }
              ]
            }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);

        // Pass 1 DCE eliminated the 3 unrolled copies into the unused 'dead' buffer.
        Assert.Equal(3, compiled.EliminatedDeadOpsCount);
        // Pass 2 exact liveness packed cur/tmp/scratch into a shared arena instead of 3 dedicated buffers.
        Assert.True(compiled.PlannedActivationArenaBytes < compiled.UnaliasedActivationBytes,
            $"Expected Activation Arena savings: planned={compiled.PlannedActivationArenaBytes}, unaliased={compiled.UnaliasedActivationBytes}");
        // External boundary ports are pinned and accessible; private intermediates are protected.
        Assert.NotNull(compiled.GetBuffer("x"));
        Assert.NotNull(compiled.GetBuffer("out"));
        Assert.NotNull(compiled.GetBuffer("state"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("cur"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("dead"));
        compiled.Run();
    }

    [Fact]
    public void Pass1Dce_KeepsOpaqueCustomOpRoot_EliminatesOnlyDeadPureOp()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "dce_conservative_opaque_roots",
          "buffers": [
            { "name": "x",          "dtype": "f32", "shape": ["128"] },
            { "name": "y",          "dtype": "f32", "shape": ["128"] },
            { "name": "dead",       "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_in",  "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_out", "dtype": "f32", "shape": ["128"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "x", "dst": "y" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "silu", "args": { "x": "x", "y": "dead" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "custom_op", "args": { "buf0": "opaque_in", "buf1": "opaque_out" }, "attrs": { "op_name": "opaque_kernel" } }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);

        // The dead pure 'silu' into the private 'dead' buffer is eliminated; the opaque 'custom_op'
        // touches only private buffers and has no reader, yet must be conservatively kept as a DCE root.
        Assert.Equal(1, compiled.EliminatedDeadOpsCount);
        // Plan dispatches exactly the live 'copy' and the 'custom_op' (2 ops).
        Assert.Equal(2, compiled.Plan.OpCount);
        Assert.NotNull(compiled.GetBuffer("y"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("dead"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("opaque_out"));
    }

    [Fact]
    public void RealGraph_ExplicitExternalVisibility_PinsBufferAndPreventsArenaReuse()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "external_visibility_graph",
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["1024"] },
            { "name": "mid", "dtype": "f32", "shape": ["1024"], "visibility": "external" },
            { "name": "y", "dtype": "f32", "shape": ["1024"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "x", "dst": "mid" }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "mid", "dst": "y" }, "attrs": { "count": 1024, "dtype": "f32" } }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);
        Assert.NotNull(compiled.GetBuffer("mid"));
        // x, mid, y are all dedicated external buffers: 3 * 4096 = 12288 bytes.
        Assert.Equal(12288UL, compiled.PlannedActivationArenaBytes);
    }
}
