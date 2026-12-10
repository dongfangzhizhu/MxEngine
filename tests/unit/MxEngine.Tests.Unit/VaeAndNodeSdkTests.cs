using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

public sealed class VaeAndNodeSdkTests
{
    private readonly ITestOutputHelper _output;

    public VaeAndNodeSdkTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void PortTypeRegistry_ValidatesBuiltInAndCustomTypes()
    {
        var registry = new PortTypeRegistry();
        Assert.True(registry.AreCompatible(PortTypes.Latent, PortTypes.Latent));
        Assert.False(registry.AreCompatible(PortTypes.Latent, PortTypes.Image));

        registry.Register("CUSTOM_DEPTH");
        Assert.True(registry.AreCompatible("CUSTOM_DEPTH", "CUSTOM_DEPTH"));
    }

    [Fact]
    public void ReusableNodes_EmptyLatentAndRealFlux2SmallVaeDecode_ProduceValidRgbImage()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md"))) { repoRoot = dir.FullName; break; }
            dir = dir.Parent;
        }
        Assert.NotNull(repoRoot);

        string vaePath = Path.GetFullPath(Path.Combine(
            repoRoot!, "..",
            "ComfyUI_MOSS-Image-V3", "ComfyUI", "models", "vae",
            "flux2-vae_small.safetensors"));
        if (!File.Exists(vaePath))
        {
            _output.WriteLine($"Skipping real VAE decode test: {vaePath} not present.");
            return;
        }

        string preset = PlatformServices.IsWindows ? "win-release" : "linux-release";
        string libPath = Path.Combine(repoRoot!, "native", "build", preset, PlatformServices.GetNativeLibraryFileName("mxengine_native"));
        MxNativeMethods.SetNativeLibrarySearchPath(libPath);

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 4UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            // 1. EmptyLatentNode -> 128x128 image => 8x8 patchified latent (128ch)
            var emptyNode = new EmptyLatentNode();
            var emptyOut = emptyNode.Execute(new NodeExecutionContext(new Dictionary<string, object?>
            {
                ["width"] = 128,
                ["height"] = 128,
                ["batch_size"] = 1,
                ["channels"] = 128,
                ["downsample"] = 16,
                ["model_family"] = "moss-image-dit",
            }));
            var latent = Assert.IsType<LatentPayload>(emptyOut["latent"]);
            Assert.Equal(8, latent.Height);
            Assert.Equal(8, latent.Width);
            for (int i = 0; i < latent.Data.Length; i++) latent.Data[i] = MathF.Sin(i * 0.01f) * 0.5f;

            // 2. MossImageVaeLoaderNode -> VaeDecodeNode (cleanly decoupled via SDK IVaeHandle!)
            using var adapter = new LocalVaeLoaderAdapter(ctx);
            var vaeLoaderNode = new MossImageVaeLoaderNode();
            var loaderOut = vaeLoaderNode.Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["vae_path"] = vaePath },
                new Dictionary<Type, object> { [typeof(IModelAssetLoader)] = adapter }));
            var vaeHandle = Assert.IsAssignableFrom<IVaeHandle>(loaderOut["vae"]);

            var decodeNode = new VaeDecodeNode();
            Stopwatch sw = Stopwatch.StartNew();
            var decodeOut1 = decodeNode.Execute(new NodeExecutionContext(new Dictionary<string, object?>
            {
                ["latent"] = latent,
                ["vae"] = vaeHandle,
            }));
            sw.Stop();
            var img1 = Assert.IsType<ImagePayload>(decodeOut1["image"]);

            // Second decode reuses compiled CUDA Graph Plan and verifies bitwise determinism (N-03)
            Stopwatch sw2 = Stopwatch.StartNew();
            var decodeOut2 = decodeNode.Execute(new NodeExecutionContext(new Dictionary<string, object?>
            {
                ["latent"] = latent,
                ["vae"] = vaeHandle,
            }));
            sw2.Stop();
            var img2 = Assert.IsType<ImagePayload>(decodeOut2["image"]);

            Assert.Equal(128, img1.Height);
            Assert.Equal(128, img1.Width);
            Assert.Equal(128 * 128 * 3, img1.DataNhwc.Length);

            double sum = 0.0;
            for (int i = 0; i < img1.DataNhwc.Length; i++)
            {
                float v = img1.DataNhwc[i];
                Assert.True(float.IsFinite(v) && v >= 0f && v <= 1f, $"Pixel out of [0,1] at {i}: {v}");
                Assert.Equal(v, img2.DataNhwc[i]);
                sum += v;
            }
            Assert.True(sum > 0.0, "Decoded image is all zeros.");

            _output.WriteLine(
                $"Flux2-Small VAE Decode (128x128): ops={adapter.LastPlanInfo.OpCount}, cuda_graph={adapter.LastPlanInfo.UsingCudaGraph}, " +
                $"first={sw.Elapsed.TotalMilliseconds:F1} ms, replay={sw2.Elapsed.TotalMilliseconds:F2} ms, mean_rgb={sum / img1.DataNhwc.Length:F4}");
        }
    }

    private sealed class LocalVaeLoaderAdapter(MxContextHandle ctx) : IModelAssetLoader, IDisposable
    {
        private readonly List<IDisposable> _owned = [];
        public MxPlanInfo LastPlanInfo { get; private set; }

        public IModelHandle LoadDiffusionModel(string filePath) => throw new NotSupportedException();

        public ITextEncoderHandle LoadTextEncoder(string filePath) => throw new NotSupportedException();

        public IVaeHandle LoadVae(string filePath)
        {
            var weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath);
            _owned.Add(weights);
            return new Flux2VaeHandle(ctx, weights, this);
        }

        public void Track(IDisposable d, MxPlanInfo info)
        {
            _owned.Add(d);
            LastPlanInfo = info;
        }

        public void Dispose()
        {
            for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
            _owned.Clear();
        }
    }

    private sealed class Flux2VaeHandle(MxContextHandle ctx, ResidentWeightStore weights, LocalVaeLoaderAdapter owner) : IVaeHandle
    {
        private Flux2VaeDecoderPlan? _cachedPlan;
        public string Fingerprint => weights.ModelFingerprint;

        public ImagePayload Decode(LatentPayload latent)
        {
            if (_cachedPlan is null || _cachedPlan.LatentHeight != latent.Height || _cachedPlan.LatentWidth != latent.Width)
            {
                _cachedPlan = Flux2VaeDecoderPlan.Compile(ctx, weights, latent.Height, latent.Width, enableCudaGraph: true);
                owner.Track(_cachedPlan, _cachedPlan.PlanInfo);
            }
            float[] rgb = _cachedPlan.Decode(latent.Data);
            return new ImagePayload(latent.BatchSize, _cachedPlan.ImageHeight, _cachedPlan.ImageWidth, rgb);
        }
    }
}
