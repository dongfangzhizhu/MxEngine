using System.Text.RegularExpressions;
using MxEngine.Nodes.LongCatAvatar;
using MxEngine.Nodes.MiniMaxH3;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.YuE2;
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
        Assert.True(webUiIds.Count >= 30, $"Expected >= 30 WebUI nodes, found {webUiIds.Count}");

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
        var cond = new ConditioningPayload(64, 4096, new ushort[64 * 4096], new byte[64]);
        var audioCond = new AudioConditioningPayload(32, 1280, new float[32 * 1280]);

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

        var lcCache = Assert.IsType<ConfiguredModelHandle>(
            new LongCatCacheNode().Execute(new NodeExecutionContext(new Dictionary<string, object?>
            {
                ["model"] = m, ["offload_device"] = "cuda", ["cache_dtype"] = "bf16",
            }))["model"]);
        Assert.Equal("cuda", (string)lcCache.Parameters["offload_device"]!);

        var lcVid = new LongCatAvatarToVideoNode().Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["positive"] = cond, ["negative"] = cond, ["vae"] = vae, ["ref_image"] = img, ["audio_cond"] = audioCond, ["mode"] = "two_speakers",
        }));
        var lcPos = Assert.IsType<ConditioningPayload>(lcVid["positive"]);
        Assert.NotNull(lcPos.Metadata);
        Assert.Same(img, lcPos.Metadata!["ref_image"]);
        Assert.Same(audioCond, lcPos.Metadata["audio_cond"]);
        Assert.Equal("two_speakers", lcPos.Metadata["mode"]);

        var qCache = Assert.IsType<ConfiguredModelHandle>(
            new QwenImage21CacheNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["threshold"] = 0.25f }))["model"]);
        Assert.Equal(0.25f, (float)qCache.Parameters["cache_threshold"]!);

        var mmVid = new MiniMaxH3ImageToVideoNode().Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["positive"] = cond, ["vae"] = vae, ["first_frame"] = img,
        }));
        Assert.Same(img, Assert.IsType<ConditioningPayload>(mmVid["positive"]).Metadata!["first_frame"]);

        var yue = new YuE2GenerateMusicNode().Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["model"] = m, ["tags"] = "rock", ["lyrics"] = "la la la",
        }));
        Assert.Equal("rock", Assert.IsType<ConditioningPayload>(yue["positive"]).Metadata!["tags"]);
    }
}
