using MxEngine.Engine;
using MxEngine.Nodes.Core;
using MxEngine.Plugins.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Tokenizers;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class TokenizerAndNodesTests
{
    [Fact]
    public void BpeTokenizer_RoundTripsEnglishChineseAndSpecialTokensWithTruncation()
    {
        // Build a compact byte-level BPE vocab covering all 256 single bytes + merges + special tokens
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        int nextId = 0;
        var used = new bool[256];
        var b2u = new char[256];
        for (int b = '!'; b <= '~'; b++) { b2u[b] = (char)b; used[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { b2u[b] = (char)b; used[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { b2u[b] = (char)b; used[b] = true; }
        int extra = 256;
        for (int b = 0; b < 256; b++) if (!used[b]) b2u[b] = (char)extra++;
        for (int b = 0; b < 256; b++) vocab[b2u[b].ToString()] = nextId++;

        vocab["hi"] = nextId++;
        var specials = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<|im_start|>"] = 248001,
            ["<|im_end|>"] = 248002,
            ["<think>"] = 248003,
        };

        var tok = new BpeTokenizer(vocab, [("h", "i")], specials);
        string formatted = MossImagePromptFormatter.FormatPrompt("hi 你好");
        Assert.Equal("<|im_start|>user\nhi 你好<|im_end|>\n<|im_start|>assistant\n<think>\n", formatted);

        int[] ids = tok.Encode(formatted, maxLength: 4096);
        Assert.Equal(248001, ids[0]);
        Assert.Contains(248002, ids);
        Assert.Contains(248003, ids);
        Assert.Equal(formatted, tok.Decode(ids));

        // Verify hard truncation (V-03)
        int[] truncated = tok.Encode(formatted, maxLength: 5);
        Assert.Equal(5, truncated.Length);
    }

    [Fact]
    public void MossImageLayoutPromptNode_CompilesExactOfficialLayoutExample()
    {
        // Exact example from OpenMOSS/MOSS-Image layout.md:36-70
        // 1536x1024 cup bbox [176, 224, 800, 864] -> center-origin yxyx [-288, -592, 352, 32]
        const string draft = """
        {
          "width": 1536,
          "height": 1024,
          "bbox_coord_space": "abs",
          "bbox_format": "xyxy",
          "summary": { "caption": "Studio campaign for a ceramic cup" },
          "items": [
            { "label": "object", "caption": "Ivory ceramic cup", "bbox": [176, 224, 800, 864] }
          ]
        }
        """;

        var node = new MossImageLayoutPromptNode();
        var outMap = node.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["layout_json"] = draft }));
        string compiled = Assert.IsType<string>(outMap["prompt"]);

        Assert.Contains("[-288,-592,352,32]", compiled, StringComparison.Ordinal);
        Assert.DoesNotContain("\"width\"", compiled, StringComparison.Ordinal);
    }

    [Fact]
    public void GraphExecutor_RunsFullReusableT2iNodePipelineWithCaching()
    {
        var executor = new GraphExecutor();
        var fakeModel = new FakeModelHandle();
        var fakeTe = new FakeTextEncoderHandle();
        var fakeVae = new FakeVaeHandle();
        var fakeSampler = new FakeSamplerService();

        var graph = new WorkflowGraph(
            FormatVersion: 1,
            Nodes:
            [
                new("empty", new EmptyLatentNode(), new Dictionary<string, object?>
                {
                    ["width"] = 128, ["height"] = 128, ["batch_size"] = 1,
                    ["channels"] = 128, ["downsample"] = 16, ["model_family"] = "moss-image-dit",
                }),
                new("pos", new TextEncodeNode(), new Dictionary<string, object?>
                {
                    ["text"] = "A ceramic cup", ["text_encoder"] = fakeTe,
                }),
                new("neg", new TextEncodeNode(), new Dictionary<string, object?>
                {
                    ["text"] = "", ["text_encoder"] = fakeTe,
                }),
                new("sample", new KSamplerNode(), new Dictionary<string, object?>
                {
                    ["model"] = fakeModel, ["seed"] = 42L, ["steps"] = 8, ["cfg"] = 3.0f, ["shift"] = 5.0f,
                }),
                new("decode", new VaeDecodeNode(), new Dictionary<string, object?>
                {
                    ["vae"] = fakeVae,
                }),
            ],
            Edges:
            [
                new("empty", "latent", "sample", "latent"),
                new("pos", "conditioning", "sample", "positive"),
                new("neg", "conditioning", "sample", "negative"),
                new("sample", "latent", "decode", "latent"),
            ]);

        var services = new Dictionary<Type, object> { [typeof(IDiffusionSamplerService)] = fakeSampler };
        GraphExecutionResult r1 = executor.Execute(graph, services);
        Assert.Equal(5, r1.ExecutedNodeCount);
        Assert.Equal(0, r1.CachedNodeCount);
        var img = Assert.IsType<ImagePayload>(r1.Outputs["decode"]["image"]);
        Assert.Equal(128, img.Height);

        GraphExecutionResult r2 = executor.Execute(graph, services);
        Assert.Equal(0, r2.ExecutedNodeCount);
        Assert.Equal(5, r2.CachedNodeCount);
    }

    private sealed class FakeModelHandle : IModelHandle
    {
        public string ArchitectureId => "moss-image-dit";
        public string Fingerprint => "fake-dit";
        public override string ToString() => Fingerprint;
    }

    private sealed class FakeTextEncoderHandle : ITextEncoderHandle
    {
        public string Fingerprint => "fake-qwen35";
        public override string ToString() => Fingerprint;
        public ConditioningPayload Encode(string prompt) => new(4, 4096, new ushort[4 * 4096], [1, 1, 1, 1]);
    }

    private sealed class FakeVaeHandle : IVaeHandle
    {
        public string Fingerprint => "fake-vae";
        public override string ToString() => Fingerprint;
        public ImagePayload Decode(LatentPayload latent) =>
            new(latent.BatchSize, latent.Height * 16, latent.Width * 16, new float[latent.Height * 16 * latent.Width * 16 * 3]);
    }

    private sealed class FakeSamplerService : IDiffusionSamplerService
    {
        public LatentPayload Sample(IModelHandle model, ConditioningPayload positive, ConditioningPayload negative,
            LatentPayload initialLatent, long seed, int steps, float cfgScale, float shift, CancellationToken ct, float denoise = 1.0f, string? uncondSkipLayers = "22") => initialLatent;
    }
}
