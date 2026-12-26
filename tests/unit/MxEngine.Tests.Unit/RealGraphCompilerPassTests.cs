using MxEngine.Nodes.Sdk;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P0-2 residual gate: verifies that the REAL plugin model graphs shipped under
/// <c>plugins/*/graphs/*.mxgraph.json</c> (which use <c>call</c> subgraphs, <c>repeat</c> layer
/// loops, <c>alias_of</c> buffer reuse, in-place writes and templated weight names) are actually
/// compiled through Pass 1 (RAW/WAR/WAW dependency DAG + cycle detection + DCE) and Pass 2
/// (exact liveness Activation Arena), expose the pass statistics and enforce the external
/// buffer boundary via <see cref="IGpuCompiledMxGraph.GetBuffer"/>.
/// </summary>
public sealed class RealGraphCompilerPassTests
{
    private readonly ITestOutputHelper _output;

    public RealGraphCompilerPassTests(ITestOutputHelper output) => _output = output;

    /// <summary>Returns a deterministic mock weight buffer for ANY requested weight key (shape-agnostic).</summary>
    private sealed class AnyWeightStore(AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService gpu) : IGpuWeightStore
    {
        private readonly Dictionary<string, IGpuBuffer> _weights = new(StringComparer.Ordinal);

        public string Fingerprint => "real_graph_any_weight_store";

        public IReadOnlyCollection<string> TensorNames => _weights.Keys.ToArray();

        public bool HasWeight(string name) => true;

        public IGpuBuffer GetWeight(string name)
        {
            if (!_weights.TryGetValue(name, out IGpuBuffer? buf))
            {
                buf = gpu.Alloc(GpuMemoryPool.Weight, 4096UL);
                _weights[name] = buf;
            }
            return buf;
        }

        public GpuTensorInfo GetTensorInfo(string name) => new(name, GpuDType.Bf16, [64, 64], 8192UL);

        public void Dispose()
        {
            foreach (IGpuBuffer buf in _weights.Values)
            {
                buf.Dispose();
            }
            _weights.Clear();
        }
    }

    [Theory]
    [InlineData("plugins/sdxl/graphs/sdxl_clip_l.mxgraph.json")]
    [InlineData("plugins/sdxl/graphs/sdxl_clip_g.mxgraph.json")]
    [InlineData("plugins/sdxl/graphs/sdxl_unet2d.mxgraph.json")]
    [InlineData("plugins/sd15-vae/graphs/sd15_unet2d.mxgraph.json")]
    [InlineData("plugins/qwen-image/graphs/qwen_image_21_dit.mxgraph.json")]
    [InlineData("plugins/z-image/graphs/z_image_dit.mxgraph.json")]
    public void RealPluginGraph_CompilesThroughPass1AndPass2_WithStatsAndExternalBoundary(string relativePath)
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()
            ?? throw new InvalidOperationException("Repository root (AGENTS.md + src/) not found.");
        string path = Path.Combine(repoRoot, relativePath.Replace('/', Path.DirectorySeparatorChar));
        Assert.True(File.Exists(path), $"Missing real plugin graph: {path}");

        MxGraphDocument doc = MxGraphDocument.LoadFromFile(path);
        // Z-Image top-level graphs select Dense vs Int8-ConvRot AdaLN branches via plugin-supplied
        // symbolic flags (see ZImagePluginDit). Supply the Int8-ConvRot (0 = convrot variant) selection
        // exactly like the plugin does at runtime.
        var dimOverrides = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string flag in new[]
                 {
                     "has_nr_adaln_convrot", "has_layer_adaln_convrot",
                     "has_nr_adaln_dense", "has_layer_adaln_dense",
                 })
        {
            if (!doc.SymbolicDims.ContainsKey(flag)) dimOverrides[flag] = 0;
        }
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);
        using var weights = new AnyWeightStore(gpu);
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, doc, weights: weights,
            symbolicDimOverrides: dimOverrides.Count > 0 ? dimOverrides : null,
            enableCudaGraph: false);

        _output.WriteLine(
            $"{relativePath}: docOps={doc.Ops.Count} planOps={compiled.Plan.OpCount} " +
            $"eliminatedDead={compiled.EliminatedDeadOpsCount} arena={compiled.PlannedActivationArenaBytes} " +
            $"unaliased={compiled.UnaliasedActivationBytes}");

        // Pass 0: repeat/call control flow is fully unrolled/inlined into the flat op sequence.
        Assert.True(compiled.Plan.OpCount > doc.Ops.Count,
            $"expected flattened plan ops ({compiled.Plan.OpCount}) > top-level doc ops ({doc.Ops.Count})");
        // Pass 1: every real graph compiles without a data-dependency cycle and keeps its live ops.
        Assert.True(compiled.Plan.OpCount > 0, "compiled plan must contain live ops");
        Assert.True(compiled.EliminatedDeadOpsCount >= 0);
        // Unused pure ops must never be retained only because Pass 1 short-circuited; real graphs are
        // hand-authored with no dead ops, so the conservative DCE count must stay 0 (no live ops lost).
        Assert.Equal(0, compiled.EliminatedDeadOpsCount);

        // Pass 2: liveness Activation Arena must run on the flattened real graph and reuse dead
        // intermediates (strictly below the unaliased total); it may never exceed the unaliased total.
        Assert.True(compiled.UnaliasedActivationBytes > 0, "expected non-zero activation footprint on real graph");
        Assert.True(compiled.PlannedActivationArenaBytes < compiled.UnaliasedActivationBytes,
            $"expected arena reuse savings: arena={compiled.PlannedActivationArenaBytes} unaliased={compiled.UnaliasedActivationBytes}");

        // External boundary: declared inputs/outputs are accessible, private intermediates are rejected.
        foreach (string input in doc.Inputs)
        {
            Assert.NotNull(compiled.GetBuffer(input));
        }
        foreach (string output in doc.Outputs)
        {
            Assert.NotNull(compiled.GetBuffer(output));
        }
        string? privateBuffer = doc.Buffers.FirstOrDefault(b =>
            !doc.Inputs.Contains(b.Name) &&
            !doc.Outputs.Contains(b.Name) &&
            b.Visibility is null &&
            b.AliasOf is null &&
            b.Init is null)?.Name;
        if (privateBuffer is not null)
        {
            Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer(privateBuffer));
        }

        // Executing the compiled mock plan must succeed (Pass 1/2 output is structurally valid).
        compiled.Run();
    }
}
