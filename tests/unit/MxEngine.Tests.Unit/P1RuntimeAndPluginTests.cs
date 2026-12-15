using MxEngine.Engine;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Runtime;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class P1RuntimeAndPluginTests
{
    private sealed class DummyStage : IDisposable
    {
        public void Dispose() { }
    }

    private sealed class ArraySumNode : NodeBase
    {
        public override string TypeId => "test.array_sum";
        public override string DisplayName => "Array Sum";
        public override string Category => "Test";
        public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("values", PortTypes.Latent)];
        public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("sum", PortTypes.Number)];

        protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
        {
            float[] arr = context.GetInput<float[]>("values");
            return new Dictionary<string, object?>(StringComparer.Ordinal) { ["sum"] = arr.Sum() };
        }
    }

    [Fact]
    public void StageResidencyManager_RejectsSingleStageExceedingBudget_AndIsThreadSafe()
    {
        const long GiB = 1024L * 1024L * 1024L;
        using var mgr = new StageResidencyManager(vramBudgetBytes: 10 * GiB, ResidencyPolicy.StageOnDemand);

        // Audit P1-02: single stage > budget MUST be rejected instead of silently exceeding budget
        Assert.Throws<InvalidOperationException>(() => mgr.AcquireStage("too_big", 12 * GiB, () => new DummyStage()));
        Assert.Equal(0, mgr.ResidentBytes);

        // Concurrent acquisitions must remain thread-safe
        Parallel.For(0, 16, i =>
        {
            _ = mgr.AcquireStage($"stage_{i % 4}", 2 * GiB, () => new DummyStage());
        });
        Assert.True(mgr.ResidentBytes <= 10 * GiB);
    }

    [Fact]
    public void GraphExecutor_BoundedCacheAndStructuralArraySignature_PreventsCollisionsAndOom()
    {
        var exec = new GraphExecutor(maxCacheEntries: 3);

        // Audit P1-04: two distinct float[] arrays MUST NOT collide via ToString() ("System.Single[]")
        float[] a1 = [1f, 2f, 3f];
        float[] a2 = [10f, 20f, 30f];
        var g1 = new WorkflowGraph(1, [new GraphNodeInstance("n1", new ArraySumNode(), new Dictionary<string, object?> { ["values"] = a1 })], []);
        var g2 = new WorkflowGraph(1, [new GraphNodeInstance("n1", new ArraySumNode(), new Dictionary<string, object?> { ["values"] = a2 })], []);

        var r1 = exec.Execute(g1);
        var r2 = exec.Execute(g2);
        Assert.Equal(6f, (float)r1.Outputs["n1"]["sum"]!);
        Assert.Equal(60f, (float)r2.Outputs["n1"]["sum"]!);
        Assert.Equal(1, r2.ExecutedNodeCount); // must NOT falsely cache-hit g1!

        // Bounded cache eviction check
        for (int i = 0; i < 10; i++)
        {
            var gi = new WorkflowGraph(1, [new GraphNodeInstance("n1", new ArraySumNode(), new Dictionary<string, object?> { ["values"] = new float[] { i } })], []);
            _ = exec.Execute(gi);
        }
        Assert.True(exec.CachedEntryCount <= 3);
    }

    [Fact]
    public void PluginLoader_ValidatesManifestVersionAndBlocksPathEscape()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_plug_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.WriteAllText(Path.Combine(dir, "plugin.json"), """{"manifestVersion": 99, "pluginId": "bad", "version": "1.0", "entryAssembly": "a.dll"}""");
            Assert.Throws<InvalidDataException>(() => PluginLoader.LoadFromDirectory(dir));

            File.WriteAllText(Path.Combine(dir, "plugin.json"), """{"manifestVersion": 1, "pluginId": "esc", "version": "1.0", "entryAssembly": "../escape.dll"}""");
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
