using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Models.YuE2;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.YuE2;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// End-to-end GPU and plugin tests for <c>ComfyUI_YuE2</c>
/// (28L Int8-ConvRot Music DiT �?1D Snake Oobleck Audio VAE �?48 kHz stereo WAV + SheetSage2 BF16).
/// </summary>
[Collection("GpuSerial")]
public sealed class YuE2EndToEndTests
{
    private readonly ITestOutputHelper _output;

    public YuE2EndToEndTests(ITestOutputHelper output) => _output = output;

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

    private static string? ResolveYuE2ModelsDir() =>
        GpuTestSupport.ResolveModelsDir(
            "ComfyUI_YuE2/ComfyUI/models",
            "checkpoints/yue2_3b_int8_convrot.safetensors",
            "audio_encoders/sheetsage2_bf16.safetensors");

    [Fact]
    public void YuE2Plugin_LoadsThreeNodesAndComfyMappings()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.YuE2.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built YuE2 plugin at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_yue2_plugin_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.YuE2.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins-experimental", "yue2", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.YuE2.dll", "MxEngine.Plugins.YuE2.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.yue2", plugin.Manifest.Id);
            Assert.Equal(3, plugin.NodeFactories.Count);
            Assert.Equal("yue2.checkpoint_loader", host.ComfyMappings["CheckpointLoaderSimple"].TypeId);
            Assert.Equal("yue2.audio_latent", host.ComfyMappings["EmptyYuE2LatentAudio"].TypeId);
            Assert.Equal("yue2.vae_decode_audio_tiled", host.ComfyMappings["VAEDecodeAudioTiled"].TypeId);

            var executor = new GraphExecutor(new PortTypeRegistry());
            var result = executor.Execute(
                new WorkflowGraph(1,
                    [new GraphNodeInstance("lat", new YuE2EmptyLatentAudioNode(), new Dictionary<string, object?> { ["seconds"] = 2.0f, ["batch_size"] = 1 })],
                    []),
                new Dictionary<Type, object>());
            LatentPayload lat = Assert.IsType<LatentPayload>(result.Outputs["lat"]["latent"]);
            Assert.Equal(64, lat.Format.Channels);
            Assert.Equal(50, lat.Width);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void YuE2_FullPipeline_RealWeights_DitAndAudioVae_ProducesRealStereoWav()
    {
        string? modelsDir = ResolveYuE2ModelsDir();
        if (modelsDir is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("YuE2 weights missing.");
            _output.WriteLine("Skipping YuE2 E2E test: weights not present.");
            return;
        }

        string ckptPath = Path.Combine(modelsDir, "checkpoints", "yue2_3b_int8_convrot.safetensors");
        string sheetSagePath = Path.Combine(modelsDir, "audio_encoders", "sheetsage2_bf16.safetensors");
        string outDir = Path.Combine(Path.GetTempPath(), $"mx_yue2_e2e_{Guid.NewGuid():N}");
        Directory.CreateDirectory(outDir);
        try
        {
            using MxContextHandle ctx = CreateContext();
            Stopwatch totalSw = Stopwatch.StartNew();

            // 1. 28-layer YuE2 Int8-ConvRot Music DiT (25 latent frames = 1.0s audio @ 25 Hz)
            const int latentFrames = 25;
            float[] latentChFirst = new float[64 * latentFrames];
            using (var dit = YuE2MusicDitPlan.Create(ctx, ckptPath, seqLen: latentFrames))
            {
                ushort[] inputTokens = new ushort[latentFrames * YuE2MusicDitPlan.HiddenDim];
                for (int i = 0; i < inputTokens.Length; i++)
                {
                    inputTokens[i] = ConvRotPlanOps.FloatToBf16(MathF.Sin(i * 0.01f) * 0.1f);
                }
                float[] ditOut = dit.Forward(inputTokens);
                Assert.Equal(latentFrames * 64, ditOut.Length);
                // Batch 14 (YuE2 inf专项): the old combined kernel-smoke test was removed when YuE2
                // was quarantined to experimental/ (e3f016a). Assert finiteness right at the DiT
                // output so any recurrence is attributed to the DiT rather than surfacing as
                // inf downstream in the audio VAE decode.
                Assert.All(ditOut, v => Assert.True(float.IsFinite(v), "YuE2 Music DiT produced non-finite output."));
                for (int t = 0; t < latentFrames; t++)
                {
                    for (int c = 0; c < 64; c++)
                    {
                        latentChFirst[c * latentFrames + t] = ditOut[t * 64 + c];
                    }
                }
            }

            // 2. Real Oobleck 1D Snake Audio VAE Decode (64ch x 25 -> 48000 stereo frames)
            float[] stereoPcm;
            Stopwatch vaeSw = Stopwatch.StartNew();
            using (var vae = YuE2AudioVaeDecoderPlan.LoadAndCompile(ctx, ckptPath, latentFrames, enableCudaGraph: true))
            {
                stereoPcm = vae.DecodeStereo(latentChFirst);
            }
            vaeSw.Stop();

            Assert.Equal(latentFrames * YuE2AudioVaeDecoderPlan.HopSize * 2, stereoPcm.Length);
            Assert.All(stereoPcm, v => Assert.True(float.IsFinite(v)));
            Assert.Contains(stereoPcm, v => MathF.Abs(v) > 1e-4f);

            // 3. Write & read back real 48 kHz stereo WAV via zero-dep DefaultMediaCodecService
            string wavPath = Path.Combine(outDir, "yue2_e2e.wav");
            var codec = new DefaultMediaCodecService();
            codec.WriteAudio(new AudioPayload(YuE2AudioVaeDecoderPlan.SampleRate, 2, stereoPcm), wavPath);
            Assert.True(File.Exists(wavPath));
            AudioPayload readBack = codec.ReadAudio(wavPath);
            Assert.Equal(48000, readBack.SampleRate);
            Assert.Equal(2, readBack.Channels);
            Assert.Equal(stereoPcm.Length, readBack.SamplesInterleaved.Length);

            // 4. Verify SheetSage2 BF16 audio encoder on real weights
            using (var ss = SheetSage2Plan.Create(ctx, sheetSagePath, seqLen: 32))
            {
                ushort[] melIn = new ushort[32 * SheetSage2Plan.HiddenDim];
                float[] ssOut = ss.Forward(melIn);
                Assert.All(ssOut, v => Assert.True(float.IsFinite(v)));
            }

            totalSw.Stop();
            _output.WriteLine($"[YuE2 E2E 1.0s 48kHz Stereo] total={totalSw.Elapsed.TotalSeconds:F2}s, AudioVAE={vaeSw.Elapsed.TotalMilliseconds:F0}ms, wavBytes={new FileInfo(wavPath).Length}");
        }
        finally
        {
            try { Directory.Delete(outDir, recursive: true); } catch (IOException) { }
        }
    }
}
