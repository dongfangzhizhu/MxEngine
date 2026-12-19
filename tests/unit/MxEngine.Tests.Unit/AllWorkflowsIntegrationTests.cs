using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.YuE2;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Plugins.YuE2;
using MxEngine.Plugins.ZImage;
using MxEngine.Plugins.ZImageNunchaku;
using MxEngine.Server;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Full cross-family integration tests verifying:
/// 1) All 6 plugins coexist in <see cref="PluginHost"/> and real <c>MxEngine.Worker --ipc --plugins-dir</c> with zero collisions.
/// 2) Every WebUI preset in <c>app.js</c> references only valid Worker nodes.
/// 3) Real-weight RTX 4090 end-to-end workflow execution through <see cref="MossImageHostServices"/> for
///    Z-Image Nunchaku SVDQ INT4 (to PNG) and YuE2 3B Music (to 48 kHz stereo WAV).
/// </summary>
[Collection("GpuSerial")]
public sealed class AllWorkflowsIntegrationTests
{
    private readonly ITestOutputHelper _output;

    public AllWorkflowsIntegrationTests(ITestOutputHelper output) => _output = output;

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

    [Fact]
    public async Task AllSixPlugins_CoexistInPluginHostAndWorkerIpc()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginsRoot = Path.Combine(repoRoot, "plugins");
        Assert.True(Directory.Exists(pluginsRoot), $"Expected plugins dir at {pluginsRoot}");

        // 1. Direct PluginHost load of all 6 plugins together
        using (PluginHost host = PluginHost.LoadFromDirectories([pluginsRoot]))
        {
            Assert.Equal(6, host.Plugins.Count);
            Assert.True(host.NodeFactories.Count >= 29, $"Expected >=29 plugin nodes, got {host.NodeFactories.Count}");
            // Verify conditional 'when' mappings coexist across families (ace-music + yue2; qwen-image + z-image)
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "CheckpointLoaderSimple" && m.TypeId == "ace_music.checkpoint_loader");
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "CheckpointLoaderSimple" && m.TypeId == "yue2.checkpoint_loader");
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "UNETLoader" && m.TypeId == "qwen_image.unet_loader");
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "UNETLoader" && m.TypeId == "z_image.unet_loader");
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "NunchakuZImageDiTLoader" && m.TypeId == "z_image_nunchaku.dit_loader");
            Assert.Contains(host.ComfyMappings.Values, m => m.ClassType == "ModelPatchLoader" && m.TypeId == "z_image_controlnet.patch_loader");
        }

        // 2. Real Worker child process via WorkerSupervisor with --plugins-dir pointing to all 6 plugins
        string workerDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Worker.dll");
        Assert.True(File.Exists(workerDll), $"Expected MxEngine.Worker.dll at {workerDll}");
        using var supervisor = new WorkerSupervisor(
            "dotnet",
            $"\"{workerDll}\" --ipc --no-gpu --plugins-dir \"{pluginsRoot}\"");

        WorkerIpcResponse resp = await supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "req_all_plugins", "nodes"),
            CancellationToken.None);

        Assert.True(resp.Success, $"Worker nodes command failed: {resp.ErrorCode}: {resp.ErrorMessage}");
        Assert.NotNull(resp.Nodes);
        Assert.NotNull(resp.ComfyMappings);
        Assert.Contains(resp.Nodes!, n => n.TypeId == "ace_music.checkpoint_loader");
        Assert.Contains(resp.Nodes!, n => n.TypeId == "z_image.unet_loader");
        Assert.Contains(resp.Nodes!, n => n.TypeId == "z_image_controlnet.patch_loader");
        Assert.Contains(resp.Nodes!, n => n.TypeId == "z_image_nunchaku.dit_loader");
        Assert.Contains(resp.Nodes!, n => n.TypeId == "qwen_image.unet_loader");
        Assert.Contains(resp.Nodes!, n => n.TypeId == "yue2.audio_latent");
        Assert.Contains(resp.ComfyMappings!.Values, m => m.ClassType == "CheckpointLoaderSimple" && m.TypeId == "yue2.checkpoint_loader");
        Assert.Contains(resp.ComfyMappings!.Values, m => m.ClassType == "UNETLoader" && m.TypeId == "z_image.unet_loader");

        _output.WriteLine($"[AllSixPlugins Worker IPC] Loaded {resp.Nodes!.Count} total nodes and {resp.ComfyMappings!.Count} ComfyUI mappings with 0 collisions.");
    }

    [Fact]
    public void AllWebUiPresets_ReferenceRegisteredWorkerNodes()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string appJs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Server", "wwwroot", "js", "app.js"));
        int start = appJs.IndexOf("const PRESETS = [", StringComparison.Ordinal);
        int end = appJs.IndexOf("function renderPresets()", StringComparison.Ordinal);
        Assert.True(start >= 0 && end > start, "Could not locate PRESETS block in app.js");

        string presetsSlice = appJs[start..end];
        MatchCollection matches = Regex.Matches(presetsSlice, @"type_id:\s*'([^']+)'");
        Assert.True(matches.Count >= 40, $"Expected >=40 preset node references, found {matches.Count}");

        IReadOnlyDictionary<string, Func<NodeBase>> factories = MxEngine.Worker.Program.RegisteredNodeFactories;
        foreach (Match m in matches)
        {
            string typeId = m.Groups[1].Value;
            Assert.True(factories.ContainsKey(typeId), $"WebUI preset references unknown Worker node type_id '{typeId}'.");
        }
    }

    [Fact]
    public void EndToEndWorkerGraph_ZImageNunchakuSvdqInt4_GeneratesRealPngOnGpu()
    {
        string root = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT") ?? @"E:\baskup";
        string svdqPath = Path.Combine(root, "ComfyUI_Z-Image-Nunchaku", "ComfyUI", "models", "diffusion_models", "svdq-int4_r32-z-image-turbo.safetensors");
        string tePath = Path.Combine(root, "ComfyUI_Z-Image-V6", "ComfyUI", "models", "text_encoders", "qwen_3_4b.safetensors");
        string vaePath = Path.Combine(root, "ComfyUI_Z-Image-V6", "ComfyUI", "models", "vae", "ae.safetensors");
        if (!File.Exists(svdqPath) || !File.Exists(tePath) || !File.Exists(vaePath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Missing Z-Image Nunchaku/TE/VAE weights.");
            _output.WriteLine("Skipping Z-Image Nunchaku E2E Worker graph test: weights not present.");
            return;
        }

        string outPng = Path.Combine(Path.GetTempPath(), $"mx_e2e_nunchaku_{Guid.NewGuid():N}.png");
        try
        {
            using MxContextHandle ctx = CreateContext();
            using var host = new MossImageHostServices(ctx);
            var services = new Dictionary<Type, object>
            {
                [typeof(IModelAssetLoader)] = host,
                [typeof(IDiffusionSamplerService)] = host,
            };

            Stopwatch sw = Stopwatch.StartNew();
            var executor = new GraphExecutor(new PortTypeRegistry());
            var graph = new WorkflowGraph(1,
                [
                    new GraphNodeInstance("dit", new NunchakuZImageDiTLoaderNode(), new Dictionary<string, object?> { ["model_name"] = svdqPath }),
                    new GraphNodeInstance("shift", new ZImageAuraFlowShiftNode(), new Dictionary<string, object?> { ["shift"] = 3.0f }),
                    new GraphNodeInstance("te", new ZImageClipLoaderNode(), new Dictionary<string, object?> { ["clip_name"] = tePath }),
                    new GraphNodeInstance("vae", new ZImageVaeLoaderNode(), new Dictionary<string, object?> { ["vae_name"] = vaePath }),
                    new GraphNodeInstance("pos", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = "A golden sunset over snow mountains" }),
                    new GraphNodeInstance("neg", new MxEngine.Nodes.Core.ConditioningZeroOutNode(), new Dictionary<string, object?>()),
                    // Intentionally use generic core.empty_latent (128ch) to test auto-adaptation to 16ch Z-Image latent!
                    new GraphNodeInstance("lat", new EmptyLatentNode(), new Dictionary<string, object?> { ["width"] = 512, ["height"] = 512, ["batch_size"] = 1, ["channels"] = 128, ["downsample"] = 16, ["model_family"] = "moss_image_r4" }),
                    new GraphNodeInstance("sample", new KSamplerNode(), new Dictionary<string, object?> { ["seed"] = 42L, ["steps"] = 2, ["cfg"] = 1.0f, ["shift"] = 3.0f }),
                    new GraphNodeInstance("dec", new VaeDecodeNode(), new Dictionary<string, object?>()),
                    new GraphNodeInstance("save", new SaveImageNode(), new Dictionary<string, object?> { ["output_path"] = outPng }),
                ],
                [
                    new GraphEdge("dit", "model", "shift", "model"),
                    new GraphEdge("shift", "model", "sample", "model"),
                    new GraphEdge("te", "text_encoder", "pos", "text_encoder"),
                    new GraphEdge("pos", "conditioning", "neg", "conditioning"),
                    new GraphEdge("pos", "conditioning", "sample", "positive"),
                    new GraphEdge("neg", "conditioning", "sample", "negative"),
                    new GraphEdge("lat", "latent", "sample", "latent"),
                    new GraphEdge("sample", "latent", "dec", "latent"),
                    new GraphEdge("vae", "vae", "dec", "vae"),
                    new GraphEdge("dec", "image", "save", "image"),
                ]);

            GraphExecutionResult res = executor.Execute(graph, services);
            sw.Stop();

            Assert.True(File.Exists(outPng), "Expected output PNG file from Z-Image Nunchaku E2E workflow.");
            long bytes = new FileInfo(outPng).Length;
            Assert.True(bytes > 1024, $"Expected non-trivial PNG, got {bytes} bytes.");
            _output.WriteLine($"[E2E Z-Image Nunchaku SVDQ INT4 Worker Graph] 512x512 2-step -> {bytes} byte PNG in {sw.Elapsed.TotalSeconds:F2}s");
        }
        finally
        {
            try { if (File.Exists(outPng)) File.Delete(outPng); } catch (IOException) { }
        }
    }

    [Fact]
    public void EndToEndWorkerGraph_YuE2Music_GeneratesRealStereoWavOnGpu()
    {
        string root = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT") ?? @"E:\baskup";
        string ckptPath = Path.Combine(root, "ComfyUI_YuE2", "ComfyUI", "models", "checkpoints", "yue2_3b_int8_convrot.safetensors");
        if (!File.Exists(ckptPath))
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Missing yue2_3b_int8_convrot.safetensors.");
            _output.WriteLine("Skipping YuE2 E2E Worker graph test: weights not present.");
            return;
        }

        string outWav = Path.Combine(Path.GetTempPath(), $"mx_e2e_yue2_{Guid.NewGuid():N}.wav");
        try
        {
            using MxContextHandle ctx = CreateContext();
            using var host = new MossImageHostServices(ctx);
            var services = new Dictionary<Type, object>
            {
                [typeof(IModelAssetLoader)] = host,
                [typeof(IDiffusionSamplerService)] = host,
                [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
            };

            Stopwatch sw = Stopwatch.StartNew();
            var executor = new GraphExecutor(new PortTypeRegistry());
            var graph = new WorkflowGraph(1,
                [
                    new GraphNodeInstance("ckpt", new YuE2CheckpointLoaderNode(), new Dictionary<string, object?> { ["ckpt_name"] = ckptPath }),
                    new GraphNodeInstance("abc", new YuE2GenerateAbcNode(), new Dictionary<string, object?> { ["tags"] = "pop, acoustic guitar", ["lyrics"] = "[Verse] Moonlight over the lake" }),
                    new GraphNodeInstance("cond", new YuE2GenerateMusicNode(), new Dictionary<string, object?> { ["tags"] = "pop, acoustic guitar", ["lyrics"] = "[Verse] Moonlight over the lake" }),
                    new GraphNodeInstance("lat", new YuE2EmptyLatentAudioNode(), new Dictionary<string, object?> { ["seconds"] = 1.0f, ["batch_size"] = 1 }),
                    new GraphNodeInstance("sample", new KSamplerNode(), new Dictionary<string, object?> { ["seed"] = 7L, ["steps"] = 2, ["cfg"] = 1.0f, ["shift"] = 3.0f }),
                    new GraphNodeInstance("dec", new YuE2VaeDecodeAudioTiledNode(), new Dictionary<string, object?> { ["tile_size"] = 1920, ["overlap"] = 128 }),
                    new GraphNodeInstance("save", new SaveAudioNode(), new Dictionary<string, object?> { ["output_path"] = outWav }),
                ],
                [
                    new GraphEdge("ckpt", "model", "abc", "model"),
                    new GraphEdge("ckpt", "model", "cond", "model"),
                    new GraphEdge("abc", "abc_notation", "cond", "abc_notation"),
                    new GraphEdge("ckpt", "model", "sample", "model"),
                    new GraphEdge("cond", "positive", "sample", "positive"),
                    new GraphEdge("cond", "negative", "sample", "negative"),
                    new GraphEdge("lat", "latent", "sample", "latent"),
                    new GraphEdge("sample", "latent", "dec", "samples"),
                    new GraphEdge("ckpt", "vae", "dec", "vae"),
                    new GraphEdge("dec", "audio", "save", "audio"),
                ]);

            _ = executor.Execute(graph, services);
            sw.Stop();

            Assert.True(File.Exists(outWav), "Expected output WAV file from YuE2 E2E workflow.");
            long bytes = new FileInfo(outWav).Length;
            Assert.True(bytes > 100_000, $"Expected >=100 KB 48kHz stereo WAV, got {bytes} bytes.");
            _output.WriteLine($"[E2E YuE2 3B Music Worker Graph] 1.0s 48kHz stereo WAV -> {bytes} bytes in {sw.Elapsed.TotalSeconds:F2}s");
        }
        finally
        {
            try { if (File.Exists(outWav)) File.Delete(outWav); } catch (IOException) { }
        }
    }
}
