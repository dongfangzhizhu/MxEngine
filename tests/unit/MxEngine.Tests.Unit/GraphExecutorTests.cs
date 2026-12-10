using MxEngine.Engine;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class GraphExecutorTests
{
    [Fact]
    public void Execute_RunsTopologicalOrderAndCachesDeterministicNodes()
    {
        var executor = new GraphExecutor();
        int decodeCalls = 0;
        var mockVae = new StubVaeHandle(() => decodeCalls++);

        var graph = new WorkflowGraph(
            FormatVersion: 1,
            Nodes:
            [
                new("empty", new EmptyLatentNode(), new Dictionary<string, object?>
                {
                    ["width"] = 64,
                    ["height"] = 64,
                    ["batch_size"] = 1,
                    ["channels"] = 128,
                    ["downsample"] = 16,
                    ["model_family"] = "moss-image-dit",
                }),
                new("decode", new VaeDecodeNode(), new Dictionary<string, object?>
                {
                    ["vae"] = mockVae,
                }),
            ],
            Edges:
            [
                new("empty", "latent", "decode", "latent"),
            ]);

        GraphExecutionResult r1 = executor.Execute(graph);
        Assert.Equal(2, r1.ExecutedNodeCount);
        Assert.Equal(0, r1.CachedNodeCount);
        Assert.Equal(1, decodeCalls);

        // Second run with identical graph & inputs hits cache for all deterministic nodes (A-49, A-51, A-52)
        GraphExecutionResult r2 = executor.Execute(graph);
        Assert.Equal(0, r2.ExecutedNodeCount);
        Assert.Equal(2, r2.CachedNodeCount);
        Assert.Equal(1, decodeCalls);
    }

    [Fact]
    public void Execute_RejectsIncompatiblePortTypes()
    {
        var executor = new GraphExecutor();
        var graph = new WorkflowGraph(
            FormatVersion: 1,
            Nodes:
            [
                new("n1", new EmptyLatentNode(), new Dictionary<string, object?>()),
                new("n2", new VaeDecodeNode(), new Dictionary<string, object?>()),
            ],
            Edges:
            [
                // LATENT -> VAE is incompatible!
                new("n1", "latent", "n2", "vae"),
            ]);

        Assert.Throws<InvalidOperationException>(() => executor.Execute(graph));
    }

    private sealed class StubVaeHandle(Action onDecode) : IVaeHandle
    {
        public string Fingerprint => "stub-vae-v1";
        public override string ToString() => Fingerprint;

        public ImagePayload Decode(LatentPayload latent)
        {
            onDecode();
            return new ImagePayload(latent.BatchSize, latent.Height * 16, latent.Width * 16, new float[latent.Height * 16 * latent.Width * 16 * 3]);
        }
    }
}
