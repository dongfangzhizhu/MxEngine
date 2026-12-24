using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.ZImage;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Real-weight PyTorch Golden alignment tests for shared Qwen3-4B Text Encoder and FLUX.1 AE VAE Decoder
/// used by Z-Image-V6, Z-Image-ControlNet, Z-Image-Nunchaku, and Qwen-Image 2.1.
/// </summary>
[Collection("GpuSerial")]
public sealed class ZImageGoldenTests
{
    private readonly ITestOutputHelper _output;

    public ZImageGoldenTests(ITestOutputHelper output) => _output = output;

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

    private static string? ResolveZImageModelsDir() =>
        GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Z-Image-V6/ComfyUI/models",
            "text_encoders/qwen_3_4b.safetensors",
            "vae/ae.safetensors");

    [Fact]
    [Trait("Category", "Gpu")]
    public void Qwen3_4B_SharedTextEncoder_MatchesPyTorchGolden()
    {
        string? modelsDir = ResolveZImageModelsDir();
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string goldenPath = Path.Combine(repoRoot, "tools", "golden", "zimage", "qwen3_4b.npz");
        if (modelsDir is null || !File.Exists(goldenPath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image models or qwen3_4b.npz golden missing.");
            _output.WriteLine("Skipping Qwen3-4B golden test: weights or fixture not present.");
            return;
        }

        string tePath = Path.Combine(modelsDir, "text_encoders", "qwen_3_4b.safetensors");
        using var npz = new NpzReader(goldenPath);
        int[] tokenIds = npz.GetInt32("token_ids");
        float[] refHidden = npz.GetFloat32("hidden_penult");

        using MxContextHandle ctx = CreateContext();
        Stopwatch sw = Stopwatch.StartNew();
        using var encoder = Qwen3TextEncoderPlan.LoadFromSafeTensors(ctx, tePath, Qwen3EncoderConfig.ZImageQwen34B);
        ushort[] actualBf16 = encoder.Encode(tokenIds, enableCudaGraph: true);
        sw.Stop();

        Assert.Equal(refHidden.Length, actualBf16.Length);
        double dot = 0, normA = 0, normB = 0, maxAbs = 0;
        for (int i = 0; i < refHidden.Length; i++)
        {
            float a = ConvRotPlanOps.Bf16ToFloat(actualBf16[i]);
            float b = refHidden[i];
            dot += (double)a * b;
            normA += (double)a * a;
            normB += (double)b * b;
            double diff = Math.Abs(a - b);
            if (diff > maxAbs) maxAbs = diff;
        }
        double cosine = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        _output.WriteLine($"[Qwen3-4B Golden] seq={tokenIds.Length}, time={sw.Elapsed.TotalMilliseconds:F1} ms, cosine={cosine:F6}, maxAbs={maxAbs:F4}");
        Assert.True(cosine > 0.999, $"Expected Qwen3-4B cosine > 0.999, got {cosine:F6}");
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void Flux1AeDecoder_SharedVae_MatchesPyTorchGolden()
    {
        string? modelsDir = ResolveZImageModelsDir();
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string goldenPath = Path.Combine(repoRoot, "tools", "golden", "zimage", "flux1_ae.npz");
        if (modelsDir is null || !File.Exists(goldenPath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image models or flux1_ae.npz golden missing.");
            _output.WriteLine("Skipping FLUX.1 AE golden test: weights or fixture not present.");
            return;
        }

        string vaePath = Path.Combine(modelsDir, "vae", "ae.safetensors");
        using var npz = new NpzReader(goldenPath);
        float[] latent = npz.GetFloat32("latent");
        float[] refImg = npz.GetFloat32("image_nhwc");

        using MxContextHandle ctx = CreateContext();
        using var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, vaePath, tensorFilter: k => k.StartsWith("decoder.", StringComparison.Ordinal));
        using var decoder = Flux1AeDecoderPlan.Compile(ctx, weights, latentHeight: 16, latentWidth: 16, enableCudaGraph: true);

        Stopwatch sw = Stopwatch.StartNew();
        float[] actualImg = decoder.Decode(latent);
        sw.Stop();

        Assert.Equal(refImg.Length, actualImg.Length);
        double mse = 0, maxAbs = 0, dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < refImg.Length; i++)
        {
            float a = actualImg[i];
            float b = refImg[i];
            double diff = a - b;
            mse += diff * diff;
            if (Math.Abs(diff) > maxAbs) maxAbs = Math.Abs(diff);
            dot += (double)a * b;
            normA += (double)a * a;
            normB += (double)b * b;
        }
        mse /= refImg.Length;
        double psnr = mse > 0 ? 10.0 * Math.Log10(1.0 / mse) : 99.0;
        double cosine = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        _output.WriteLine($"[FLUX.1 AE Golden] 128x128 decode={sw.Elapsed.TotalMilliseconds:F1} ms, cosine={cosine:F6}, PSNR={psnr:F2} dB, maxAbs={maxAbs:F5}");
        Assert.True(cosine > 0.9995, $"Expected FLUX.1 AE cosine > 0.9995, got {cosine:F6}");
        Assert.True(psnr > 40.0, $"Expected FLUX.1 AE PSNR > 40 dB, got {psnr:F2} dB");
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void ZImage_V6_FullPipeline_1Step_512x512_ProducesRealRgbImage()
    {
        string? modelsDir = ResolveZImageModelsDir();
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string goldenPath = Path.Combine(repoRoot, "tools", "golden", "zimage", "qwen3_4b.npz");
        if (modelsDir is null || !File.Exists(goldenPath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image models or qwen3_4b.npz missing.");
            _output.WriteLine("Skipping Z-Image-V6 E2E test: weights not present.");
            return;
        }

        string tePath = Path.Combine(modelsDir, "text_encoders", "qwen_3_4b.safetensors");
        string ditPath = Path.Combine(modelsDir, "diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string vaePath = Path.Combine(modelsDir, "vae", "ae.safetensors");

        using var npz = new NpzReader(goldenPath);
        int[] tokenIds = npz.GetInt32("token_ids");

        using MxContextHandle ctx = CreateContext();
        Stopwatch totalSw = Stopwatch.StartNew();

        // 1. Text Encode (Qwen3-4B)
        ushort[] capFeats;
        using (var te = Qwen3TextEncoderPlan.LoadFromSafeTensors(ctx, tePath, Qwen3EncoderConfig.ZImageQwen34B))
        {
            capFeats = te.Encode(tokenIds, enableCudaGraph: true);
        }

        // 2. Full Z-Image DiT 1-step Euler (512x512 -> latent 64x64) via official SSOT plugin (Audit H05)
        const int latH = 64, latW = 64;
        float[] sampledLatent;
        Stopwatch ditSw = Stopwatch.StartNew();
        var gpu = new CudaGpuComputeService(ctx);
        using (var dit = new ZImagePluginDitHandle(gpu, ditPath))
        {
            var cond = new ConditioningPayload(tokenIds.Length, 2560, capFeats, new byte[tokenIds.Length]);
            var initLat = new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false), 1, latH, latW, new float[16 * latH * latW]);
            sampledLatent = dit.Sample(
                dit,
                cond,
                null,
                initLat,
                seed: 42L,
                steps: 1,
                cfgScale: 1.0f,
                new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 3.0f, Denoise: 1.0f),
                CancellationToken.None).Data;
        }
        ditSw.Stop();

        // 3. FLUX.1 AE Decode (64x64 -> 512x512 RGB)
        float[] rgb;
        Stopwatch vaeSw = Stopwatch.StartNew();
        using (var vaeWeights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, vaePath, tensorFilter: k => k.StartsWith("decoder.", StringComparison.Ordinal)))
        using (var vae = Flux1AeDecoderPlan.Compile(ctx, vaeWeights, latH, latW, enableCudaGraph: true))
        {
            rgb = vae.Decode(sampledLatent);
        }
        vaeSw.Stop();
        totalSw.Stop();

        Assert.Equal(512 * 512 * 3, rgb.Length);
        Assert.All(rgb, v => Assert.True(float.IsFinite(v)));

        double sum = 0, sumSq = 0;
        for (int i = 0; i < rgb.Length; i++)
        {
            sum += rgb[i];
            sumSq += (double)rgb[i] * rgb[i];
        }
        double mean = sum / rgb.Length;
        double std = Math.Sqrt(Math.Max(0.0, sumSq / rgb.Length - mean * mean));
        _output.WriteLine($"[Z-Image-V6 E2E 512x512 1-step] total={totalSw.Elapsed.TotalSeconds:F2}s, DiT={ditSw.Elapsed.TotalSeconds:F2}s, VAE={vaeSw.Elapsed.TotalMilliseconds:F0}ms, mean={mean:F4}, std={std:F4}");
        Assert.InRange(mean, 0.05, 0.95);
        Assert.True(std > 0.05, $"Expected non-degenerate image std > 0.05, got {std:F4}");
    }

    [Fact]
    public void ZImagePlugin_LoadsFiveNodesAndComfyMappings_AndDetectsRealCheckpoints()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.ZImage.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built Z-Image plugin at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_zimage_plugin_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.ZImage.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "z-image", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.ZImage.dll", "MxEngine.Plugins.ZImage.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.z-image", plugin.Manifest.Id);
            Assert.Equal(5, plugin.NodeFactories.Count);
            Assert.Equal("z_image.unet_loader", host.ComfyMappings["UNETLoader"].TypeId);
            Assert.Equal("z_image.clip_loader", host.ComfyMappings["CLIPLoader"].TypeId);
            Assert.Equal("z_image.vae_loader", host.ComfyMappings["VAELoader"].TypeId);
            Assert.Equal("z_image.aura_flow_shift", host.ComfyMappings["ModelSamplingAuraFlow"].TypeId);
            Assert.Equal("z_image.empty_latent", host.ComfyMappings["EmptySD3LatentImage"].TypeId);

            // Verify EmptyLatent node produces 16-channel 8x-downsampled FLUX.1 AE latent
            var emptyNode = new ZImageEmptyLatentNode();
            var executor = new GraphExecutor(new PortTypeRegistry());
            var result = executor.Execute(
                new WorkflowGraph(1,
                    [new GraphNodeInstance("lat", emptyNode, new Dictionary<string, object?> { ["width"] = 512, ["height"] = 512, ["batch_size"] = 1 })],
                    []),
                new Dictionary<Type, object>());
            LatentPayload lat = Assert.IsType<LatentPayload>(result.Outputs["lat"]["latent"]);
            Assert.Equal(16, lat.Format.Channels);
            Assert.Equal(64, lat.Height);
            Assert.Equal(64, lat.Width);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }
}
