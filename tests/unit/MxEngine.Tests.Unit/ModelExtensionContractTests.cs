using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.TestPlugin;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>Stage-2 model contract tests (E-06..E-11): registry dispatch, bundles, sampler options and media codec.</summary>
public sealed class ModelExtensionContractTests
{
    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Could not locate repository root containing MxEngine.sln.");
    }

    private static string CreateTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_stage2_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void Cleanup(string dir)
    {
        try
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        catch (Exception)
        {
            // collectible ALC file handles may linger until GC on Windows; temp dirs are unique
        }
    }

    private static string WriteSyntheticSafetensors(string dir, string fileName, params string[] tensorNames)
    {
        string path = Path.Combine(dir, fileName);
        using var ms = new MemoryStream();
        long offset = 0;
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            foreach (string name in tensorNames)
            {
                w.WriteStartObject(name);
                w.WriteString("dtype", "F32");
                w.WriteStartArray("shape");
                w.WriteNumberValue(1);
                w.WriteEndArray();
                w.WriteStartArray("data_offsets");
                w.WriteNumberValue(0);
                w.WriteNumberValue(offset);
                w.WriteEndArray();
                w.WriteEndObject();
                offset += 4;
            }
            w.WriteEndObject();
        }
        byte[] header = ms.ToArray();
        using var fs = File.Create(path);
        Span<byte> len = stackalloc byte[8];
        BitConverter.TryWriteBytes(len, (ulong)header.Length);
        fs.Write(len);
        fs.Write(header);
        fs.Write(new byte[offset]);
        return path;
    }

    private static string CreateTestPluginDir()
    {
        string dir = CreateTempDir();
        File.Copy(
            Path.Combine(AppContext.BaseDirectory, "MxEngine.TestPlugin.dll"),
            Path.Combine(dir, "MxEngine.TestPlugin.dll"));
        string manifest = """
        {
          "manifestVersion": 1,
          "pluginId": "com.mxengine.test",
          "version": "0.1.0",
          "entryAssembly": "MxEngine.TestPlugin.dll",
          "format_version": 1,
          "id": "com.mxengine.test",
          "sdkVersionRange": ">=0.1.0 <1.0.0",
          "nodes": ["test.producer", "test.consumer"],
          "license": "Apache-2.0"
        }
        """;
        File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);
        return dir;
    }

    [Fact]
    public void BuiltInRegistry_DetectsExistingFamilies_AndHonorsPluginProviders()
    {
        ModelFamilyRegistry registry = BuiltInModelFamilies.CreateRegistry(host: null);

        var zProbe = new CheckpointProbe("zimage.safetensors", "zimage.safetensors", ["x_embedder.weight"]);
        IDiffusionModelFamilyProvider? zProvider = registry.DetectDiffusionModel(zProbe);
        Assert.NotNull(zProvider);
        Assert.Equal("z_image", zProvider!.FamilyId);
        Assert.Equal("z_image_nitrofusion2", zProvider.ArchitectureId);
        Assert.True(zProvider.EndToEndExecutable);

        var mossProbe = new CheckpointProbe("moss.safetensors", "moss.safetensors", ["video_embedder.bias"]);
        IDiffusionModelFamilyProvider? mossProvider = registry.DetectDiffusionModel(mossProbe);
        Assert.NotNull(mossProvider);
        Assert.Equal("moss_image", mossProvider!.FamilyId);
        Assert.True(mossProvider.EndToEndExecutable);

        var vaeProbe = new CheckpointProbe("qwen_vae.safetensors", "qwen_vae.safetensors", ["decoder.mid.attn_1.weight", "decoder.conv_in.weight"]);
        Assert.Equal("flux_style_image_vae", registry.DetectVae(vaeProbe)?.FamilyId);

        var teProbe = new CheckpointProbe("qwen35.safetensors", "qwen35.safetensors", ["model.language_model.layers.0.weight"]);
        Assert.Equal("qwen35", registry.DetectTextEncoder(teProbe)?.FamilyId);

        // Audit C-2: Experimental audio encoders (Whisper, SheetSage2) are quarantined outside production built-ins.
        var aeProbe = new CheckpointProbe("whisper.safetensors", "whisper.safetensors", ["model.encoder.conv1.weight"]);
        Assert.Null(registry.DetectAudioEncoder(aeProbe));

        // Unknown checkpoints are not claimed by any built-in provider.
        var unknownProbe = new CheckpointProbe("mystery.safetensors", "mystery.safetensors", ["foo.bar"]);
        Assert.Null(registry.DetectDiffusionModel(unknownProbe));

        // Plugin providers extend the same registry; higher priority wins over built-ins.
        registry.Register(new TestDiffusionFamilyProvider());
        var testProbe = new CheckpointProbe("plugin.safetensors", "plugin.safetensors", [TestDiffusionFamilyProvider.SignatureTensor]);
        IDiffusionModelFamilyProvider? testProvider = registry.DetectDiffusionModel(testProbe);
        Assert.NotNull(testProvider);
        Assert.Equal(TestDiffusionFamilyProvider.FamilyIdValue, testProvider!.FamilyId);
        Assert.Equal(TestDiffusionFamilyProvider.ArchitectureIdValue, testProvider.ArchitectureId);

        // Detection-only registries (no host) refuse to materialize built-in handles.
        Assert.Throws<InvalidOperationException>(() =>
            zProvider!.CreateHandle(new ModelFamilyLoadContext("zimage.safetensors", zProbe)));

        // Duplicate family ids in the same component bucket are rejected.
        Assert.Throws<InvalidDataException>(() => registry.Register(new TestDiffusionFamilyProvider()));

        // Provider listing exposes production buckets (Audit C-2: experimental umt5/sheetsage2 quarantined in experimental/).
        Assert.Contains(registry.Providers, p => p.FamilyId == "moss_image" && p.ComponentKind == ModelComponentKind.DiffusionModel);
        Assert.Contains(registry.Providers, p => p.FamilyId == "flux2" && p.ComponentKind == ModelComponentKind.Vae);
        Assert.Contains(registry.Providers, p => p.FamilyId == "qwen35" && p.ComponentKind == ModelComponentKind.TextEncoder);
        Assert.Contains(registry.Providers, p => p.FamilyId == "ace_music_audio_vae" && p.ComponentKind == ModelComponentKind.Vae);
        Assert.NotNull(registry.Find("test_diffusion", ModelComponentKind.DiffusionModel));
    }

    [Fact]
    public void PluginHost_ExposesModelFamilyProviders_AndHostDispatchesToThem()
    {
        string pluginDir = CreateTestPluginDir();
        string workDir = CreateTempDir();
        try
        {
            using PluginHost pluginHost = PluginHost.LoadFromDirectories([pluginDir]);
            Assert.Single(pluginHost.ModelFamilyProviders);
            Assert.Equal(TestDiffusionFamilyProvider.FamilyIdValue, pluginHost.ModelFamilyProviders[0].FamilyId);

            string ckpt = WriteSyntheticSafetensors(workDir, "plugin_model.safetensors", TestDiffusionFamilyProvider.SignatureTensor);
            using var host = new MossImageHostServices(new MxContextHandle(), tokenizer: null, pluginHost.ModelFamilyProviders);

            IModelHandle model = host.LoadDiffusionModel(ckpt);
            Assert.Equal(TestDiffusionFamilyProvider.ArchitectureIdValue, model.ArchitectureId);
            Assert.StartsWith("test-model:", model.Fingerprint, StringComparison.Ordinal);
            Assert.Contains(host.ModelFamilies.Providers, p => p.FamilyId == TestDiffusionFamilyProvider.FamilyIdValue);

            // E-07: composite bundle loading reuses the same registry and owns its components.
            using (IModelBundle bundle = host.LoadBundle(ckpt))
            {
                Assert.NotEmpty(bundle.Fingerprint);
                Assert.True(bundle.Components.ContainsKey(ModelBundleRoles.DiffusionModel));
                Assert.Equal(TestDiffusionFamilyProvider.ArchitectureIdValue,
                    ((IModelHandle)bundle.Components[ModelBundleRoles.DiffusionModel]).ArchitectureId);
                Assert.Equal("plugin_model.safetensors", bundle.Metadata["file_name"]);
            }

            string empty = WriteSyntheticSafetensors(workDir, "empty_model.safetensors", "nothing.useful");
            Assert.Throws<InvalidDataException>(() => host.LoadBundle(empty));
        }
        finally
        {
            Cleanup(pluginDir);
            Cleanup(workDir);
        }
    }

    [Fact]
    public void SamplerOptions_DefaultEulerSimple_UsesLegacySignature_AndRejectsUnknownSampler()
    {
        var fake = new LegacyOnlySampler();
        IDiffusionSamplerService sampler = fake;
        IModelHandle model = new TestModelHandle("m.safetensors");
        var latent = new LatentPayload(new LatentFormatInfo("test", 4, 8, false), 1, 2, 2, new float[16]);
        var cond = new ConditioningPayload(2, 4, new ushort[8], [1, 1]);

        var options = new SamplerOptions(
            SamplerName: SamplerNames.Euler,
            Scheduler: SchedulerNames.Simple,
            Shift: 2.5f,
            Denoise: 0.5f,
            UncondSkipLayers: "3");
        LatentPayload result = sampler.Sample(model, cond, cond, latent, 7, 5, 2.0f, options, CancellationToken.None);
        Assert.Same(latent, result);
        Assert.Equal(7, fake.LastSeed);
        Assert.Equal(5, fake.LastSteps);
        Assert.Equal(2.5f, fake.LastShift);
        Assert.Equal(0.5f, fake.LastDenoise);
        Assert.Equal("3", fake.LastSkipLayers);

        var unsupported = new SamplerOptions(SamplerName: "ab3", Scheduler: SchedulerNames.Simple);
        var ex = Assert.Throws<NotSupportedException>(() =>
            sampler.Sample(model, cond, cond, latent, 1, 4, 1.0f, unsupported, CancellationToken.None));
        Assert.Contains("ab3", ex.Message, StringComparison.Ordinal);

        // KSamplerNode forwards sampler_name/scheduler from workflow widgets to the sampler service.
        var node = new KSamplerNode();
        var services = new Dictionary<Type, object> { [typeof(IDiffusionSamplerService)] = sampler };
        var inputs = new Dictionary<string, object?>
        {
            ["model"] = model,
            ["positive"] = cond,
            ["negative"] = cond,
            ["latent"] = latent,
            ["seed"] = 11L,
            ["steps"] = 3,
            ["cfg"] = 1.0f,
            ["shift"] = 4.0f,
            ["sampler_name"] = "euler",
            ["scheduler"] = "simple",
        };
        IReadOnlyDictionary<string, object?> outputs = node.Execute(new NodeExecutionContext(inputs, services));
        Assert.Same(latent, outputs["latent"]);
        Assert.Equal(11L, fake.LastSeed);
        Assert.Equal(4.0f, fake.LastShift);

        inputs["sampler_name"] = "ab3";
        Assert.Throws<NotSupportedException>(() => node.Execute(new NodeExecutionContext(inputs, services)));
    }

    [Fact]
    public void MediaCodecService_WriteAudio_WritesWavAndRejectsUnsupportedFormatsExplicitly()
    {
        string dir = CreateTempDir();
        try
        {
            var audio = new AudioPayload(16000, 1, new float[1600]);
            var codec = new DefaultMediaCodecService();

            string wavPath = Path.Combine(dir, "out.wav");
            string saved = codec.WriteAudio(audio, wavPath, new AudioWriteOptions(AudioFormats.Wav));
            Assert.Equal(wavPath, saved);
            Assert.True(File.Exists(wavPath));
            AudioPayload readBack = codec.ReadAudio(wavPath);
            Assert.Equal(16000, readBack.SampleRate);
            Assert.Equal(1, readBack.Channels);
            Assert.Equal(1600, readBack.SamplesInterleaved.Length);

            // Unknown formats are rejected explicitly (C-18: no silent fallback to WAV).
            var ex = Assert.Throws<NotSupportedException>(() =>
                codec.WriteAudio(audio, Path.Combine(dir, "out.aiff"), new AudioWriteOptions("aiff")));
            Assert.Contains("aiff", ex.Message, StringComparison.Ordinal);

            // A stub codec relying on the default interface member supports WAV but rejects lossy formats.
            IMediaCodecService stub = new WavOnlyCodec();
            string stubWav = Path.Combine(dir, "stub.wav");
            Assert.Equal(stubWav, stub.WriteAudio(audio, stubWav));
            Assert.Throws<NotSupportedException>(() => stub.WriteAudio(audio, Path.Combine(dir, "stub.mp3")));
        }
        finally
        {
            Cleanup(dir);
        }
    }

    [Fact]
    public void PayloadExtensions_ExposeMetadataAndGenericTensors()
    {
        var format = new LatentFormatInfo("ace_audio", 128, 1, HasTemporalDimension: true, ScaleFactor: 0.5f, ShiftFactor: 0.25f);
        Assert.Equal(0.5f, format.ScaleFactor);
        Assert.Equal(0.25f, format.ShiftFactor);

        var latent = new LatentPayload(format, 1, 1, 32, new float[32], new Dictionary<string, object?> { ["seconds"] = 12.5f });
        Assert.Equal(12.5f, latent.Metadata!["seconds"]);

        var tensor = new TensorPayload("f32", [2, 3], [3, 1], FloatData: new float[6], Metadata: new Dictionary<string, object?> { ["role"] = "lyrics" });
        Assert.Equal(6, tensor.ElementCount);

        var cond = new ConditioningPayload(
            4, 8, new ushort[32], [1, 1, 1, 1],
            Metadata: new Dictionary<string, object?> { ["seconds"] = 3.0f },
            ExtraTensors: new Dictionary<string, TensorPayload> { ["music_tokens"] = tensor });
        Assert.Equal(3.0f, cond.Metadata!["seconds"]);
        Assert.Same(tensor, cond.ExtraTensors!["music_tokens"]);
    }

    private sealed class LegacyOnlySampler : IDiffusionSamplerService
    {
        public long LastSeed { get; private set; }
        public int LastSteps { get; private set; }
        public float LastShift { get; private set; }
        public float LastDenoise { get; private set; }
        public string? LastSkipLayers { get; private set; }

        public LatentPayload Sample(
            IModelHandle model, ConditioningPayload positive, ConditioningPayload negative,
            LatentPayload initialLatent, long seed, int steps, float cfgScale, float shift,
            CancellationToken ct, float denoise = 1.0f, string? uncondSkipLayers = "22")
        {
            LastSeed = seed;
            LastSteps = steps;
            LastShift = shift;
            LastDenoise = denoise;
            LastSkipLayers = uncondSkipLayers;
            return initialLatent;
        }
    }

    private sealed class WavOnlyCodec : IMediaCodecService
    {
        public AudioPayload ReadAudio(string filePath) => throw new NotSupportedException();

        public string WriteWav(AudioPayload audio, string outputPath) => outputPath;

        public string WriteVideo(VideoPayload video, string outputPath, bool preferMp4 = true) => outputPath;
    }
}
