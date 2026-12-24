using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Plugins;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins.ZImage;
using MxEngine.Plugins.ZImageNunchaku;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// End-to-end GPU and plugin tests for <c>ComfyUI_Z-Image-Nunchaku</c>
/// (<c>svdq-int4_r32-z-image-turbo.safetensors</c> SVDQuant INT4 CUDA Graph + standalone plugin).
/// </summary>
[Collection("GpuSerial")]
public sealed class ZImageNunchakuEndToEndTests
{
    private readonly ITestOutputHelper _output;

    public ZImageNunchakuEndToEndTests(ITestOutputHelper output) => _output = output;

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

    private static string? ResolveNunchakuPath() =>
        GpuTestSupport.ResolveModelFile(
            "ComfyUI_Z-Image-Nunchaku/ComfyUI/models/diffusion_models",
            "svdq-int4_r32-z-image-turbo.safetensors");

    [Fact]
    public void ZImageNunchakuPlugin_LoadsTwoNodesAndComfyMappings()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.ZImageNunchaku.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built Nunchaku plugin at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_zimage_nunchaku_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.ZImageNunchaku.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "z-image-nunchaku", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.ZImageNunchaku.dll", "MxEngine.Plugins.ZImageNunchaku.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.z-image-nunchaku", plugin.Manifest.Id);
            Assert.Equal(2, plugin.NodeFactories.Count);
            Assert.Equal("z_image_nunchaku.dit_loader", host.ComfyMappings["NunchakuZImageDiTLoader"].TypeId);
            Assert.Equal("z_image_nunchaku.lora_loader", host.ComfyMappings["NunchakuZImageLoraLoader"].TypeId);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void ZImageNunchakuSvdqInt4_RealWeights_512x512ForwardOnGpu()
    {
        string? svdqPath = ResolveNunchakuPath();
        if (svdqPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("svdq-int4_r32-z-image-turbo.safetensors missing.");
            _output.WriteLine("Skipping Z-Image Nunchaku SVDQ INT4 GPU test: weights not present.");
            return;
        }

        using MxContextHandle ctx = CreateContext();
        var gpu = new CudaGpuComputeService(ctx);
        Stopwatch swLoad = Stopwatch.StartNew();
        using var dit = new ZImageNunchakuPluginDitHandle(gpu, svdqPath);
        swLoad.Stop();

        const int latentH = 64, latentW = 64; // 512x512 image
        const int capLen = 32;
        float[] latent = new float[16 * latentH * latentW];
        for (int i = 0; i < latent.Length; i++) latent[i] = MathF.Sin(i * 0.03f) * 0.5f;
        ushort[] capFeats = new ushort[capLen * ZImagePluginDitHandle.CapFeatDim];
        for (int i = 0; i < capFeats.Length; i++) capFeats[i] = ConvRotPlanOps.FloatToBf16(MathF.Cos(i * 0.01f) * 0.25f);
        var cond = new ConditioningPayload(capLen, ZImagePluginDitHandle.CapFeatDim, capFeats, new byte[capLen]);
        var initLat = new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false), 1, latentH, latentW, latent);

        Stopwatch swRun1 = Stopwatch.StartNew();
        float[] out1 = dit.Sample(dit, cond, null, initLat, seed: 42L, steps: 1, cfgScale: 1.0f, new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 3.0f, Denoise: 1.0f), CancellationToken.None).Data;
        swRun1.Stop();

        Stopwatch swRun2 = Stopwatch.StartNew();
        float[] out2 = dit.Sample(dit, cond, null, initLat, seed: 99L, steps: 1, cfgScale: 1.0f, new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 3.0f, Denoise: 1.0f), CancellationToken.None).Data;
        swRun2.Stop();

        Assert.Equal(latent.Length, out1.Length);
        Assert.Equal(latent.Length, out2.Length);
        double absMax = 0, diffSum = 0;
        for (int i = 0; i < out1.Length; i++)
        {
            Assert.True(float.IsFinite(out1[i]) && float.IsFinite(out2[i]));
            if (Math.Abs(out1[i]) > absMax) absMax = Math.Abs(out1[i]);
            diffSum += Math.Abs(out1[i] - out2[i]);
        }
        _output.WriteLine(
            $"[Z-Image Nunchaku SVDQ INT4 r32 34-block CUDA Graph] load={swLoad.Elapsed.TotalSeconds:F2}s, " +
            $"compile+step1={swRun1.Elapsed.TotalSeconds:F2}s, cachedStep2={swRun2.Elapsed.TotalMilliseconds:F1}ms, " +
            $"absMax={absMax:F4}, stepDiffMean={diffSum / out1.Length:F5}");
        Assert.True(absMax > 1e-3, $"Expected non-trivial SVDQ DiT output, got absMax={absMax}");
        Assert.True(diffSum > 0, "Expected different sigma steps to produce distinct outputs.");
    }
}
