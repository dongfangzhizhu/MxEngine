using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins.AceMusic;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// End-to-end integration of the ACE-Music host services and plugin node graph with the real
/// int8 ConvRot checkpoint (ADR-0005 M3-6).
/// </summary>
[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceMusicEndToEndTests
{
    private readonly ITestOutputHelper _output;

    public AceMusicEndToEndTests(ITestOutputHelper output) => _output = output;

    private static string? ResolveCheckpoint()
    {
        Assert.NotNull(GpuTestSupport.FindRepoRoot());
        return GpuTestSupport.ResolveAceCheckpoint();
    }

    private static MxContextHandle CreateContext()
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }

    private static Dictionary<Type, object> BuildServices(MossImageHostServices host) =>
        new()
        {
            [typeof(IModelAssetLoader)] = host,
            [typeof(IDiffusionSamplerService)] = host,
            [typeof(IMusicPlanLlmService)] = host,
            [typeof(IMusicConditioningService)] = host,
            [typeof(IMusicAudioSamplerService)] = host,
            [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
        };

    [Fact]
    public void RegistryAndBundle_DetectAceMusicCombinedCheckpoint()
    {
        string? checkpoint = ResolveCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(checkpoint);
        Assert.True(AceMusicHostService.IsAceMusicCheckpoint(probe));

        ModelFamilyRegistry registry = BuiltInModelFamilies.CreateRegistry(host: null);
        Assert.Equal("ace_music", registry.DetectDiffusionModel(probe)?.FamilyId);
        Assert.Equal("ace_music_text_encoder", registry.DetectTextEncoder(probe)?.FamilyId);
        Assert.Equal("ace_music_audio_vae", registry.DetectVae(probe)?.FamilyId);
        Assert.Equal("ace_music_v1_flash", registry.DetectDiffusionModel(probe)?.ArchitectureId);
    }

    [Fact]
    public void GenerateScore_ProducesYamlPlanAndAbc()
    {
        string? checkpoint = ResolveCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        using MxContextHandle ctx = CreateContext();
        using var host = new MossImageHostServices(ctx);
        IModelBundle bundle = host.LoadBundle(checkpoint);
        IModelHandle model = Assert.IsAssignableFrom<IModelHandle>(bundle.Components[ModelBundleRoles.DiffusionModel]);
        ITextEncoderHandle clip = Assert.IsAssignableFrom<ITextEncoderHandle>(bundle.Components[ModelBundleRoles.TextEncoder]);
        Assert.Equal("ace_music_v1_flash", model.ArchitectureId);
        Assert.NotNull(bundle.Fingerprint);

        var request = new MusicScoreRequest(
            Caption: "upbeat pop",
            Lyrics: "la la la",
            MaxDurationSeconds: 1.0f,
            Seed: 7,
            MaxAbcTokens: 512,
            PlanMode: "generate",
            PlanTemperature: 1.0,
            PlanTopK: 30,
            PlanTopP: 0.9,
            PlanRepetitionPenalty: 1.0,
            PlanPenaltyWindow: 0,
            AbcTemperature: 0.7,
            AbcTopK: 30,
            AbcTopP: 0.9,
            AbcRepetitionPenalty: 1.005,
            AbcPenaltyWindow: 100,
            LoopDepth: 2);
        Stopwatch sw = Stopwatch.StartNew();
        (string abc, string plan) = host.GenerateScore(clip, request);
        sw.Stop();
        _output.WriteLine($"GenerateScore took {sw.Elapsed.TotalSeconds:F1}s; plan length={plan.Length}, abc length={abc.Length}");
        _output.WriteLine("--- plan ---\n" + plan);
        _output.WriteLine("--- abc ---\n" + abc);
        Assert.Contains("duration:", plan, StringComparison.Ordinal);
        Assert.DoesNotContain("<think>", plan, StringComparison.Ordinal);
        Assert.NotEmpty(abc);

        // plan_mode other than generate is rejected explicitly.
        Assert.Throws<NotSupportedException>(() =>
            host.GenerateScore(clip, request with { PlanMode = "use supplied plan" }));
    }

    [Fact]
    public void PluginGraph_TextEncodeSampleDecodeSave_ProducesAudio()
    {
        string? checkpoint = ResolveCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        string outDir = Path.Combine(Path.GetTempPath(), $"mx_ace_e2e_{Guid.NewGuid():N}");
        Directory.CreateDirectory(outDir);
        try
        {
            using MxContextHandle ctx = CreateContext();
            using var host = new MossImageHostServices(ctx);

            var portRegistry = new PortTypeRegistry();
            portRegistry.Register(MusicPortTypes.Clip);
            var executor = new GraphExecutor(portRegistry);

            var nodes = new List<GraphNodeInstance>
            {
                new("ckpt", new AceMusicCheckpointLoaderNode(), new Dictionary<string, object?>
                {
                    ["ckpt_name"] = checkpoint,
                }),
                new("enc", new AceMusicTextEncodeNode(), new Dictionary<string, object?>
                {
                    ["caption"] = "upbeat pop",
                    ["lyrics"] = "la la la",
                    ["duration"] = 1.0f,
                    ["seed"] = 7L,
                    ["use_abc"] = false,
                    ["plan_mode"] = "use supplied plan",
                    ["plan"] = "",
                    ["abc"] = "",
                    ["music_temperature"] = 1.0f,
                    ["music_top_k"] = 100,
                    ["music_top_p"] = 0.95f,
                    ["music_repetition_penalty"] = 1.2f,
                    ["music_penalty_window"] = 50,
                    ["abc_temperature"] = 0.7f,
                    ["abc_top_k"] = 30,
                    ["abc_top_p"] = 0.9f,
                    ["abc_repetition_penalty"] = 1.005f,
                    ["abc_penalty_window"] = 100,
                    ["loop_depth"] = 2,
                }),
                new("lat", new AceMusicEmptyLatentAudioNode(), new Dictionary<string, object?>
                {
                    ["batch_size"] = 1,
                }),
                new("neg", new AceMusicConditioningZeroOutNode(), new Dictionary<string, object?>()),
                new("ks", new AceMusicKSamplerNode(), new Dictionary<string, object?>
                {
                    ["seed"] = 7L,
                    ["steps"] = 4,
                    ["cfg"] = 1.0f,
                    ["sampler_name"] = "ab3",
                    ["scheduler"] = "simple",
                    ["denoise"] = 1.0f,
                }),
                new("vae", new AceMusicVaeDecodeAudioNode(), new Dictionary<string, object?>()),
                new("save", new AceMusicSaveAudioAdvancedNode(), new Dictionary<string, object?>
                {
                    ["filename_prefix"] = Path.Combine(outDir, "ace_e2e"),
                    ["format"] = "wav",
                    ["quality"] = "V0",
                }),
            };
            var edges = new List<GraphEdge>
            {
                new("ckpt", "model", "ks", "model"),
                new("ckpt", "clip", "enc", "clip"),
                new("enc", "conditioning", "neg", "conditioning"),
                new("enc", "conditioning", "ks", "positive"),
                new("neg", "conditioning", "ks", "negative"),
                new("enc", "seconds", "lat", "seconds"),
                new("lat", "latent", "ks", "latent"),
                new("ks", "latent", "vae", "latent"),
                new("ckpt", "vae", "vae", "vae"),
                new("vae", "audio", "save", "audio"),
            };

            Stopwatch sw = Stopwatch.StartNew();
            GraphExecutionResult result = executor.Execute(
                new WorkflowGraph(1, nodes, edges), BuildServices(host));
            sw.Stop();
            _output.WriteLine($"Plugin graph executed {result.ExecutedNodeCount} nodes in {sw.Elapsed.TotalSeconds:F1}s");

            ConditioningPayload cond = Assert.IsType<ConditioningPayload>(result.Outputs["enc"]["conditioning"]);
            float seconds = Assert.IsType<float>(result.Outputs["enc"]["seconds"]);
            int[] codes = Assert.IsType<int[]>(cond.Metadata![MusicContractKeys.AudioCodes]);
            _output.WriteLine($"TextEncode: promptTokens={cond.SequenceLength}, lyricTokens={cond.ExtraTensors![MusicContractKeys.LyricsHidden].Shape[0]}, codes={codes.Length}, seconds={seconds:F2}");
            Assert.InRange(codes.Length, 1, 25);
            Assert.Equal(codes.Length / 25.0f, seconds, 3);

            LatentPayload latent = Assert.IsType<LatentPayload>(result.Outputs["lat"]["latent"]);
            Assert.Equal(1, latent.Height);
            Assert.Equal(codes.Length, latent.Width);

            LatentPayload sampled = Assert.IsType<LatentPayload>(result.Outputs["ks"]["latent"]);
            Assert.Equal(1, sampled.BatchSize);
            Assert.Equal(1, sampled.Height);
            Assert.Equal(latent.Width, sampled.Width);
            Assert.Equal(latent.Data.Length, sampled.Data.Length);
            Assert.Contains(sampled.Data, v => v != 0f);

            AudioPayload audio = Assert.IsType<AudioPayload>(result.Outputs["vae"]["audio"]);
            Assert.Equal(48000, audio.SampleRate);
            Assert.Equal(2, audio.Channels);
            Assert.Equal(sampled.Width * 1920, audio.SamplesInterleaved.Length / 2);
            Assert.Contains(audio.SamplesInterleaved, v => MathF.Abs(v) > 1e-5f);
            Assert.All(audio.SamplesInterleaved, v => Assert.True(float.IsFinite(v)));

            string savedPath = Assert.IsType<string>(result.Outputs["save"]["saved_path"]);
            Assert.True(File.Exists(savedPath), $"Expected saved audio at {savedPath}");
            var codec = new DefaultMediaCodecService();
            AudioPayload readBack = codec.ReadAudio(savedPath);
            Assert.Equal(48000, readBack.SampleRate);
            Assert.Equal(2, readBack.Channels);
            Assert.Equal(audio.SamplesInterleaved.Length, readBack.SamplesInterleaved.Length);
        }
        finally
        {
            try { Directory.Delete(outDir, recursive: true); } catch (IOException) { }
        }
    }
}
