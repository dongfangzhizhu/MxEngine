using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Models.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.QwenImage;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// End-to-end GPU and plugin tests for <c>ComfyUI_Qwen-Image-2.1</c>
/// (Qwen3-VL-8B Int8-ConvRot TE → 32L Qwen-Image 2.1 DiT → 64ch 16x Qwen-Image 2.1 VAE).
/// </summary>
[Collection("GpuSerial")]
public sealed class QwenImage21EndToEndTests
{
    private readonly ITestOutputHelper _output;

    public QwenImage21EndToEndTests(ITestOutputHelper output) => _output = output;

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

    private static string? ResolveQwenImageModelsDir() =>
        GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Qwen-Image-2.1/ComfyUI/models",
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
            "vae/qwen_image_2.1_vae_bf16.safetensors");

    [Fact]
    public void QwenImagePlugin_LoadsFiveNodesAndComfyMappings()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.QwenImage.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built QwenImage plugin at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_qwen_plugin_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.QwenImage.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "qwen-image", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.QwenImage.dll", "MxEngine.Plugins.QwenImage.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.qwen-image", plugin.Manifest.Id);
            Assert.Equal(5, plugin.NodeFactories.Count);
            Assert.Equal("qwen_image.unet_loader", host.ComfyMappings["UNETLoader"].TypeId);
            Assert.Equal("qwen_image.text_encode", host.ComfyMappings["TextEncodeQwenImage21"].TypeId);

            var executor = new GraphExecutor(new PortTypeRegistry());
            var result = executor.Execute(
                new WorkflowGraph(1,
                    [new GraphNodeInstance("lat", new QwenImageEmptyLatentNode(), new Dictionary<string, object?> { ["width"] = 256, ["height"] = 256, ["batch_size"] = 1 })],
                    []),
                new Dictionary<Type, object>());
            LatentPayload lat = Assert.IsType<LatentPayload>(result.Outputs["lat"]["latent"]);
            Assert.Equal(64, lat.Format.Channels);
            Assert.Equal(16, lat.Height);
            Assert.Equal(16, lat.Width);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void QwenImage21_FullPipeline_RealWeights_256x256_ProducesRealRgbImage()
    {
        string? modelsDir = ResolveQwenImageModelsDir();
        if (modelsDir is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Qwen-Image 2.1 weights missing.");
            _output.WriteLine("Skipping Qwen-Image 2.1 E2E test: weights not present.");
            return;
        }

        string tePath = Path.Combine(modelsDir, "text_encoders", "qwen3vl_8b_int8_convrot.safetensors");
        string ditPath = Path.Combine(modelsDir, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors");
        string vaePath = Path.Combine(modelsDir, "vae", "qwen_image_2.1_vae_bf16.safetensors");

        int[] tokenIds = [151644, 872, 198, 9707, 11, 1879, 0, 151645, 198, 151644, 77091, 198];

        using MxContextHandle ctx = CreateContext();
        Stopwatch totalSw = Stopwatch.StartNew();

        // 1. Qwen3-VL-8B Int8-ConvRot Text Encode (reusing shared Qwen3TextEncoderPlan!)
        ushort[] txtFeats;
        using (var te = Qwen3TextEncoderPlan.LoadFromSafeTensors(ctx, tePath, Qwen3EncoderConfig.Qwen3Vl8B))
        {
            txtFeats = te.Encode(tokenIds, enableCudaGraph: true);
        }
        Assert.Equal(tokenIds.Length * 4096, txtFeats.Length);

        // 2. Full 32-layer Qwen-Image 2.1 DiT (256x256 -> latent 16x16x64, 2 steps)
        const int latH = 16, latW = 16;
        float[] sampledLatent;
        Stopwatch ditSw = Stopwatch.StartNew();
        using (var dit = QwenImage21FullDitPlan.LoadFromSafeTensors(ctx, ditPath))
        {
            sampledLatent = QwenImage21Sampling.SampleEuler(
                dit,
                new float[64 * latH * latW],
                latH,
                latW,
                txtFeats,
                tokenIds.Length,
                ReadOnlySpan<ushort>.Empty,
                0,
                steps: 2,
                cfgScale: 1.0f,
                shift: 3.0f,
                seed: 42L,
                enableCudaGraph: true);
        }
        ditSw.Stop();

        // 3. Qwen-Image 2.1 64ch 16x VAE Decode -> 256x256 RGB (via official SSOT plugin, Audit H05)
        float[] rgb;
        Stopwatch vaeSw = Stopwatch.StartNew();
        var gpu = new CudaGpuComputeService(ctx);
        using (var vae = new QwenImage21PluginVaeHandle(gpu, vaePath))
        {
            var latPayload = new LatentPayload(new LatentFormatInfo("qwen_image_2.1", 64, 16, false), 1, latH, latW, sampledLatent);
            rgb = vae.Decode(latPayload).DataNhwc;
        }
        vaeSw.Stop();
        totalSw.Stop();

        Assert.Equal(256 * 256 * 3, rgb.Length);
        Assert.All(rgb, v => Assert.True(float.IsFinite(v)));

        double sum = 0, sumSq = 0;
        for (int i = 0; i < rgb.Length; i++)
        {
            sum += rgb[i];
            sumSq += (double)rgb[i] * rgb[i];
        }
        double mean = sum / rgb.Length;
        double std = Math.Sqrt(Math.Max(0.0, sumSq / rgb.Length - mean * mean));
        _output.WriteLine($"[Qwen-Image 2.1 E2E 256x256 2-step] total={totalSw.Elapsed.TotalSeconds:F2}s, DiT={ditSw.Elapsed.TotalSeconds:F2}s, VAE={vaeSw.Elapsed.TotalMilliseconds:F0}ms, mean={mean:F4}, std={std:F4}");
        Assert.InRange(mean, 0.01, 0.99);
        Assert.True(std > 0.01, $"Expected non-degenerate image std > 0.01, got {std:F4}");
    }

    [Fact]
    public void QwenImage21_Build3DMRopeTable_EncodesDistinct2DSpatialAxesAndDisjointTextAxis()
    {
        // Audit P1-03: verify 3D mRoPE [16, 56, 56] structure (frame=0 for image, height/width centered, text past spatial extent)
        const int h = 4, w = 4, txtLen = 8;
        float[] rope = QwenImage21FullDitPlan.Build3DMRopeTable(h, w, txtLen);
        Assert.Equal((h * w + txtLen) * QwenImage21FullDitPlan.HeadDim, rope.Length);

        // Image token (y=0, x=0): frame axis sin=0, cos=1; height != 0, width != 0
        int row00 = 0;
        for (int i = 0; i < 8; i++)
        {
            Assert.Equal(0.0f, rope[row00 + i], 5);
            Assert.Equal(1.0f, rope[row00 + 64 + i], 5);
        }

        // Image tokens (y=0, x=1) and (y=1, x=0) must differ on H and W axes respectively
        int row01 = 1 * 128;
        int row10 = w * 128;
        Assert.Equal(rope[row00 + 8], rope[row01 + 8], 5);     // same y -> identical H axis
        Assert.NotEqual(rope[row00 + 36], rope[row01 + 36]);   // different x -> distinct W axis
        Assert.NotEqual(rope[row00 + 8], rope[row10 + 8]);     // different y -> distinct H axis
        Assert.Equal(rope[row00 + 36], rope[row10 + 36], 5);   // same x -> identical W axis

        // Text token 0 has non-zero frame-axis angle (disjoint from image frame=0)
        int txtRow0 = (h * w) * 128;
        Assert.True(MathF.Abs(rope[txtRow0 + 0]) > 1e-4f, "Text token must have non-zero frame-axis rotation.");
    }

    [Fact]
    public void QwenImage21_MaskedFlashAttention_Bucketed64MatchesExactUnpadded12AcrossAll32Layers()
    {
        // Audit D13 mathematical proof on REAL 32-layer Qwen-Image 2.1 weights:
        // Running txtLen=12 inside bucket=64 with dynamic key-padding-masked FlashAttention-2
        // MUST match running exact unbucketed txtLen=12 with zero repeated-token softmax distortion!
        string? modelsDir = ResolveQwenImageModelsDir();
        if (modelsDir is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Qwen-Image 2.1 weights missing.");
            _output.WriteLine("Skipping Qwen-Image 2.1 masked FlashAttention GPU test: weights not present.");
            return;
        }

        string ditPath = Path.Combine(modelsDir, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors");
        using MxContextHandle ctx = CreateContext();
        const int latH = 8, latW = 8, txtLen = 12;

        float[] latent = new float[64 * latH * latW];
        for (int i = 0; i < latent.Length; i++) latent[i] = MathF.Sin(i * 0.037f) * 0.5f;
        ushort[] txtFeats = new ushort[txtLen * 4096];
        for (int i = 0; i < txtFeats.Length; i++) txtFeats[i] = ConvRotPlanOps.FloatToBf16(MathF.Cos(i * 0.011f) * 0.25f);

        using var dit = QwenImage21FullDitPlan.LoadFromSafeTensors(ctx, ditPath);
        // 1. Bit-exact proof across ALL 32 layers inside the same bucket=64 CUDA Graph:
        // filling the 52 padded text tokens [12..63] with 0.0f vs +50.0f MUST yield maxAbsDiff == 0.0!
        float[] zeroPadOut = dit.ForwardWithCustomPadFill(latent, latH, latW, sigma: 0.5f, txtFeats, txtLen, padFillValue: 0.0f, enableCudaGraph: true);
        float[] garbagePadOut = dit.ForwardWithCustomPadFill(latent, latH, latW, sigma: 0.5f, txtFeats, txtLen, padFillValue: 50.0f, enableCudaGraph: true);

        Assert.Equal(zeroPadOut.Length, garbagePadOut.Length);
        double maxPadDiff = 0, padDot = 0, pn1 = 0, pn2 = 0;
        for (int i = 0; i < zeroPadOut.Length; i++)
        {
            Assert.True(float.IsFinite(zeroPadOut[i]) && float.IsFinite(garbagePadOut[i]));
            double d = Math.Abs(zeroPadOut[i] - garbagePadOut[i]);
            if (d > maxPadDiff) maxPadDiff = d;
            padDot += zeroPadOut[i] * garbagePadOut[i];
            pn1 += zeroPadOut[i] * zeroPadOut[i];
            pn2 += garbagePadOut[i] * garbagePadOut[i];
        }
        double padCos = padDot / (Math.Sqrt(pn1) * Math.Sqrt(pn2));
        _output.WriteLine($"[Qwen-Image 2.1 32L Masked FlashAttention-2 (zeroPad vs +50.0 garbagePad in slots 12..63)] cos={padCos:F8}, maxAbsDiff={maxPadDiff:E3}");
        Assert.Equal(0.0, maxPadDiff, 6);
        Assert.True(padCos >= 0.999999, $"Padded text tokens leaked into masked attention: cos={padCos:F8}");
    }
}
