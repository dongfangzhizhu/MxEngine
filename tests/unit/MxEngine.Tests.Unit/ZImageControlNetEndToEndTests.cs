using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Models.ZImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.ZImageControlNet;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// End-to-end GPU and plugin tests for <c>ComfyUI_Z-Image-Controlnet</c>
/// (<c>Z-Image-Turbo-Fun-Controlnet-Union.safetensors</c> + zero-Python Canny preprocessor + plugin host).
/// </summary>
[Collection("GpuSerial")]
public sealed class ZImageControlNetEndToEndTests
{
    private readonly ITestOutputHelper _output;

    public ZImageControlNetEndToEndTests(ITestOutputHelper output) => _output = output;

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

    private static string? ResolveControlNetPath()
    {
        string? root = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT");
        if (string.IsNullOrWhiteSpace(root)) root = @"E:\baskup";
        string path = Path.Combine(root, "ComfyUI_Z-Image-Controlnet", "ComfyUI", "models", "model_patches", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors");
        return File.Exists(path) ? path : null;
    }

    [Fact]
    public void ZImageControlNetPlugin_LoadsThreeNodesAndRunsCannyPreprocessor()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.ZImageControlNet.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built ControlNet plugin at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_zimage_cn_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.ZImageControlNet.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "z-image-controlnet", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.ZImageControlNet.dll", "MxEngine.Plugins.ZImageControlNet.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.z-image-controlnet", plugin.Manifest.Id);
            Assert.Equal(3, plugin.NodeFactories.Count);
            Assert.Equal("z_image_controlnet.patch_loader", host.ComfyMappings["ModelPatchLoader"].TypeId);
            Assert.Equal("z_image_controlnet.apply_diffsynth", host.ComfyMappings["QwenImageDiffsynthControlnet"].TypeId);

            // Verify zero-Python Canny preprocessor detects a vertical step edge
            const int w = 16, h = 16;
            float[] stepImg = new float[w * h * 3];
            for (int y = 0; y < h; y++)
                for (int x = w / 2; x < w; x++)
                    stepImg[(y * w + x) * 3] = stepImg[(y * w + x) * 3 + 1] = stepImg[(y * w + x) * 3 + 2] = 1.0f;

            var executor = new GraphExecutor(new PortTypeRegistry());
            var result = executor.Execute(
                new WorkflowGraph(1,
                    [new GraphNodeInstance("canny", new ZImageCannyPreprocessorNode(), new Dictionary<string, object?>
                    {
                        ["image"] = new ImagePayload(1, h, w, stepImg),
                        ["low_threshold"] = 0.1f,
                        ["high_threshold"] = 0.3f,
                    })],
                    []),
                new Dictionary<Type, object>());
            ImagePayload edges = Assert.IsType<ImagePayload>(result.Outputs["canny"]["image"]);
            Assert.Contains(edges.DataNhwc, v => v > 0.9f);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void ZImageControlNetUnion_RealWeights_ComputesFiniteControlHintsOnGpu()
    {
        string? cnPath = ResolveControlNetPath();
        if (cnPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image-Turbo-Fun-Controlnet-Union.safetensors missing.");
            _output.WriteLine("Skipping Z-Image ControlNet GPU test: weights not present.");
            return;
        }

        using MxContextHandle ctx = CreateContext();
        const int seqLen = 64;
        Stopwatch sw = Stopwatch.StartNew();
        using var cn = ZImageControlNetPlan.LoadAndCompile(ctx, cnPath, seqLen: seqLen, enableCudaGraph: true);
        ushort[] patches = new ushort[seqLen * ZImageFullDitPlan.PatchDim];
        for (int i = 0; i < patches.Length; i++) patches[i] = ConvRotPlanOps.FloatToBf16(MathF.Sin(i * 0.05f) * 0.5f);
        ushort[] adaln = ConvRotPlanOps.BuildSinusoidalTimestepBf16(500.0f, dim: 256);

        ushort[] hints = cn.ForwardHints(patches, adaln);
        sw.Stop();

        Assert.Equal(seqLen * ZImageFullDitPlan.HiddenDim, hints.Length);
        double absMax = 0;
        foreach (ushort u in hints)
        {
            float v = ConvRotPlanOps.Bf16ToFloat(u);
            Assert.True(float.IsFinite(v));
            if (Math.Abs(v) > absMax) absMax = Math.Abs(v);
        }
        _output.WriteLine($"[Z-Image ControlNet Union 8-block CUDA Graph] seq={seqLen}, time={sw.Elapsed.TotalSeconds:F2}s, hintAbsMax={absMax:F4}");
        Assert.True(absMax > 1e-4, $"Expected non-zero ControlNet hints, got absMax={absMax}");
    }
}
