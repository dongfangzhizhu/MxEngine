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

    [Fact]
    public void ZImageControlNetUnion_RealWeights_InjectsControlHintsIntoZImageDit_ChangingLatentOutput()
    {
        // Audit P0-04 regression test: prove ControlNet hints are genuinely injected into the Z-Image DiT
        // residual stream during pure-GPU sampling (not discarded), and that distinct control images produce
        // distinct guided latents.
        string? cnPath = ResolveControlNetPath();
        string? root = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT");
        if (string.IsNullOrWhiteSpace(root)) root = @"E:\baskup";
        string ditPath = Path.Combine(root, "ComfyUI_Z-Image-Nunchaku", "ComfyUI", "models", "diffusion_models", "svdq-int4_r32-z-image-turbo.safetensors");
        if (cnPath is null || !File.Exists(ditPath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image ControlNet or Nunchaku DiT weights missing.");
            _output.WriteLine("Skipping Z-Image ControlNet residual injection GPU test: weights not present.");
            return;
        }

        using MxContextHandle ctx = CreateContext();
        const int latH = 16, latW = 16; // 128x128 image -> 8x8 patch tokens = 64
        const int imgH = 128, imgW = 128;
        int hTok = latH / 2, wTok = latW / 2;
        int paddedTok = TokenLengthBucketer.Bucketize(hTok * wTok);

        float[] emptyLat = new float[16 * latH * latW];
        ushort[] cap = new ushort[16 * 2560];
        for (int i = 0; i < cap.Length; i++) cap[i] = ConvRotPlanOps.FloatToBf16(MathF.Cos(i * 0.013f) * 0.1f);

        // Two contrasting structural control images: horizontal split vs checkerboard
        float[] imgA = new float[imgH * imgW * 3];
        float[] imgB = new float[imgH * imgW * 3];
        for (int y = 0; y < imgH; y++)
        {
            for (int x = 0; x < imgW; x++)
            {
                int idx = (y * imgW + x) * 3;
                float vA = y < imgH / 2 ? 1.0f : 0.0f;
                float vB = ((x / 16) + (y / 16)) % 2 == 0 ? 1.0f : 0.0f;
                imgA[idx] = imgA[idx + 1] = imgA[idx + 2] = vA;
                imgB[idx] = imgB[idx + 1] = imgB[idx + 2] = vB;
            }
        }

        ushort[] patchesA = ZImageControlNetPlan.EncodeControlImageToPatches(imgA, imgH, imgW, latH, latW);
        ushort[] patchesB = ZImageControlNetPlan.EncodeControlImageToPatches(imgB, imgH, imgW, latH, latW);

        using var dit = ZImageNunchakuSvdqPlan.LoadFromSafeTensors(ctx, ditPath);
        using var cn = ZImageControlNetPlan.LoadAndCompileForGrid(ctx, cnPath, hTok, wTok, paddedTok, enableCudaGraph: true);

        float[] unguided = ZImageSampling.SampleEuler(
            dit, emptyLat, latH, latW, cap, 16, cap, 16, steps: 2, cfgScale: 1.0f, shift: 3.0f, seed: 42,
            addNoise: true, enableCudaGraph: true);

        float[] guidedA = ZImageSampling.SampleEuler(
            dit, emptyLat, latH, latW, cap, 16, cap, 16, steps: 2, cfgScale: 1.0f, shift: 3.0f, seed: 42,
            addNoise: true, enableCudaGraph: true,
            controlHintProvider: sigma => cn.ForwardHintsScaled(patchesA, ConvRotPlanOps.BuildSinusoidalTimestepBf16(sigma * 1000f, 256), 0.8f));

        float[] guidedB = ZImageSampling.SampleEuler(
            dit, emptyLat, latH, latW, cap, 16, cap, 16, steps: 2, cfgScale: 1.0f, shift: 3.0f, seed: 42,
            addNoise: true, enableCudaGraph: true,
            controlHintProvider: sigma => cn.ForwardHintsScaled(patchesB, ConvRotPlanOps.BuildSinusoidalTimestepBf16(sigma * 1000f, 256), 0.8f));

        double diffA = 0, diffAB = 0;
        for (int i = 0; i < unguided.Length; i++)
        {
            Assert.True(float.IsFinite(guidedA[i]) && float.IsFinite(guidedB[i]));
            diffA += (guidedA[i] - unguided[i]) * (guidedA[i] - unguided[i]);
            diffAB += (guidedA[i] - guidedB[i]) * (guidedA[i] - guidedB[i]);
        }
        double rmseA = Math.Sqrt(diffA / unguided.Length);
        double rmseAB = Math.Sqrt(diffAB / unguided.Length);
        _output.WriteLine($"[ControlNet Injection Verified] RMSE(guidedA vs unguided)={rmseA:F5}, RMSE(guidedA vs guidedB)={rmseAB:F5}");
        Assert.True(rmseA > 1e-3, $"ControlNet had no measurable effect on Z-Image DiT output (RMSE={rmseA:E3}).");
        Assert.True(rmseAB > 1e-4, $"Distinct control images produced indistinguishable outputs (RMSE={rmseAB:E3}).");
    }
}
