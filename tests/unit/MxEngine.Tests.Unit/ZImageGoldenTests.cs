using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.ZImage;
using MxEngine.Runtime;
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

    private static string? ResolveZImageModelsDir()
    {
        string? root = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT");
        if (string.IsNullOrWhiteSpace(root))
        {
            root = @"E:\baskup";
        }
        string dir = Path.Combine(root, "ComfyUI_Z-Image-V6", "ComfyUI", "models");
        return Directory.Exists(dir) ? dir : null;
    }

    [Fact]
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

        // 2. Full Z-Image DiT 1-step Euler (512x512 -> latent 64x64)
        const int latH = 64, latW = 64;
        float[] sampledLatent;
        Stopwatch ditSw = Stopwatch.StartNew();
        using (var dit = ZImageFullDitPlan.LoadFromSafeTensors(ctx, ditPath))
        {
            sampledLatent = ZImageSampling.SampleEuler(
                dit,
                new float[16 * latH * latW],
                latH,
                latW,
                capFeats,
                tokenIds.Length,
                ReadOnlySpan<ushort>.Empty,
                0,
                steps: 1,
                cfgScale: 1.0f,
                shift: 3.0f,
                seed: 42L,
                enableCudaGraph: true);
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
}
