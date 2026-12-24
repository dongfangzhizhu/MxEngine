using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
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
/// (Qwen3-VL-8B Int8-ConvRot TE + 32L declarative plugin Qwen-Image 2.1 DiT + 64ch 16x plugin Qwen-Image 2.1 VAE).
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
    public void QwenImagePlugin_LoadsFiveNodesAndBothDitAndVaeProviders()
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
            Assert.Contains(plugin.ModelFamilyProviders, p => p.FamilyId == "qwen_image_2_1_dit_plugin");
            Assert.Contains(plugin.ModelFamilyProviders, p => p.FamilyId == "qwen_image_21_vae_plugin");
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
    [Trait("Category", "Gpu")]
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
        var gpu = new CudaGpuComputeService(ctx);
        Stopwatch totalSw = Stopwatch.StartNew();

        // 1. Qwen3-VL-8B Int8-ConvRot Text Encode
        ushort[] txtFeats;
        using (var te = Qwen3TextEncoderPlan.LoadFromSafeTensors(ctx, tePath, Qwen3EncoderConfig.Qwen3Vl8B))
        {
            txtFeats = te.Encode(tokenIds, enableCudaGraph: true);
        }
        Assert.Equal(tokenIds.Length * 4096, txtFeats.Length);
        byte[] mask = new byte[tokenIds.Length];
        Array.Fill(mask, (byte)1);
        var posCond = new ConditioningPayload(tokenIds.Length, 4096, txtFeats, mask);

        // 2. Full 32-layer Qwen-Image 2.1 Declarative Plugin DiT (Audit C-1)
        const int latH = 16, latW = 16;
        LatentPayload sampledLatent;
        Stopwatch ditSw = Stopwatch.StartNew();
        using (var dit = new QwenImage21PluginDitHandle(gpu, ditPath))
        {
            var initLat = new LatentPayload(new LatentFormatInfo("qwen_image_2_1", 64, 16, false), 1, latH, latW, new float[64 * latH * latW]);
            sampledLatent = dit.Sample(dit, posCond, null, initLat, seed: 42L, steps: 2, cfgScale: 1.0f, new SamplerOptions(Shift: 3.0f), CancellationToken.None);
        }
        ditSw.Stop();

        // 3. Qwen-Image 2.1 64ch 16x Plugin VAE Decode -> 256x256 RGB
        float[] rgb;
        Stopwatch vaeSw = Stopwatch.StartNew();
        using (var vae = new QwenImage21PluginVaeHandle(gpu, vaePath))
        {
            rgb = vae.Decode(sampledLatent).DataNhwc;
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
        _output.WriteLine($"[Qwen-Image 2.1 Plugin E2E 256x256 2-step] total={totalSw.Elapsed.TotalSeconds:F2}s, DiT={ditSw.Elapsed.TotalSeconds:F2}s, VAE={vaeSw.Elapsed.TotalMilliseconds:F0}ms, mean={mean:F4}, std={std:F4}");
        Assert.InRange(mean, 0.01, 0.99);
        Assert.True(std > 0.01, $"Expected non-degenerate image std > 0.01, got {std:F4}");
    }

    [Fact]
    public void QwenImage21_Build3DMRopeTable_EncodesDistinct2DSpatialAxesAndDisjointTextAxis()
    {
        // Audit P1-03 & C-1: verify 3D mRoPE [16, 56, 56] structure via declarative SDK helper
        const int h = 4, w = 4, txtLen = 8, headDim = 128;
        float[] rope = MxDeclarativeDiffusionHandle.Build3DMRopeNeoX(h, w, txtLen, [16, 56, 56], 10000.0);
        Assert.Equal((h * w + txtLen) * headDim, rope.Length);

        int row00 = 0;
        for (int i = 0; i < 8; i++)
        {
            Assert.Equal(0.0f, rope[row00 + i], 5);
            Assert.Equal(1.0f, rope[row00 + 64 + i], 5);
        }

        int row01 = 1 * 128;
        int row10 = w * 128;
        Assert.Equal(rope[row00 + 8], rope[row01 + 8], 5);
        Assert.NotEqual(rope[row00 + 36], rope[row01 + 36]);
        Assert.NotEqual(rope[row00 + 8], rope[row10 + 8]);
        Assert.Equal(rope[row00 + 36], rope[row10 + 36], 5);

        int txtRow0 = (h * w) * 128;
        Assert.True(MathF.Abs(rope[txtRow0 + 0]) > 1e-4f, "Text token must have non-zero frame-axis rotation.");
    }
}
