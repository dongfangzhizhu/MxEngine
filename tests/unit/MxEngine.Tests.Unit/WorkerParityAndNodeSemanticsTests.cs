using System.Text.RegularExpressions;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.ZImage;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed partial class WorkerParityAndNodeSemanticsTests
{
    [GeneratedRegex(@"static\s+typeId\s*=\s*'([^']+)'")]
    private static partial Regex WebUiTypeIdRegex();

    private sealed class DummyModel : IModelHandle, IMusicConditioningEncoder, IAbcNotationGenerator
    {
        public string ArchitectureId => "test_arch";
        public string Fingerprint => "test_fp";

        public (ConditioningPayload Positive, ConditioningPayload Negative) EncodeMusicConditioning(
            string tags, string lyrics, string? abcNotation)
        {
            var positive = new ConditioningPayload(
                8, 8, new ushort[64], new byte[8],
                new Dictionary<string, object?> { ["tags"] = tags, ["lyrics"] = lyrics, ["abc_notation"] = abcNotation });
            var negative = new ConditioningPayload(
                8, 8, new ushort[64], new byte[8],
                new Dictionary<string, object?> { ["tags"] = "" });
            return (positive, negative);
        }

        public string GenerateAbc(string tags, string lyrics) => "X:1";
    }

    private sealed class DummyVae : IVaeHandle
    {
        public string Fingerprint => "test_vae";
        public ImagePayload Decode(LatentPayload latent) => new(1, 16, 16, new float[16 * 16 * 3]);
    }

    [Fact]
    public void EveryWebUiNodeTypeId_IsRegisteredInWorkerNodeFactory()
    {
        // Audit S0-01: guarantees dragging ANY WebUI node never fails with Unknown node type_id in Worker!
        string dir = AppContext.BaseDirectory;
        string? nodesJs = null;
        for (int i = 0; i < 8; i++)
        {
            string candidate = Path.Combine(dir, "src", "MxEngine.Server", "wwwroot", "js", "nodes.js");
            if (File.Exists(candidate)) { nodesJs = candidate; break; }
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        Assert.NotNull(nodesJs);

        string src = File.ReadAllText(nodesJs!);
        var webUiIds = WebUiTypeIdRegex().Matches(src).Select(m => m.Groups[1].Value).Distinct(StringComparer.Ordinal).ToList();
        Assert.True(webUiIds.Count >= 25, $"Expected >= 25 WebUI nodes, found {webUiIds.Count}");

        IReadOnlyDictionary<string, Func<NodeBase>> workerFactories = MxEngine.Worker.Program.RegisteredNodeFactories;
        foreach (string typeId in webUiIds)
        {
            Assert.True(workerFactories.ContainsKey(typeId), $"WebUI node '{typeId}' is missing from MxEngine.Worker s_nodeFactory (Audit S0-01)!");
            NodeBase inst = workerFactories[typeId]();
            Assert.Equal(typeId, inst.TypeId);
        }
    }

    [Fact]
    public void ModifierAndConditioningNodes_PropagateRealParameters_NeverSilentNoOp()
    {
        // Audit S0-02: verify inputs are attached to ConfiguredModelHandle / ConditioningPayload.Metadata
        var m = new DummyModel();
        var vae = new DummyVae();
        var img = new ImagePayload(1, 64, 64, new float[64 * 64 * 3]);

        var aura = Assert.IsType<ConfiguredModelHandle>(
            new ModelSamplingAuraFlowNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["shift"] = 4.5f }))["model"]);
        Assert.Equal(4.5f, (float)aura.Parameters["sampling_shift"]!);

        var cn = Assert.IsType<ConfiguredModelHandle>(
            new ZImageControlNetApplyNode().Execute(new NodeExecutionContext(new Dictionary<string, object?>
            {
                ["model"] = m, ["vae"] = vae, ["control_image"] = img, ["strength"] = 0.75f, ["control_type"] = "canny",
            }))["model"]);
        Assert.Same(img, cn.Parameters["control_image"]);
        Assert.Equal(0.75f, (float)cn.Parameters["control_strength"]!);
        Assert.Equal("canny", (string)cn.Parameters["control_type"]!);

        var qCache = Assert.IsType<ConfiguredModelHandle>(
            new QwenImage21CacheNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["threshold"] = 0.25f }))["model"]);
        Assert.Equal(0.25f, (float)qCache.Parameters["cache_threshold"]!);
    }
}
