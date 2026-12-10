using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class VaeRoundTripRealWeightTests
{
    private readonly ITestOutputHelper _output;

    public VaeRoundTripRealWeightTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void SaveAndLoadImageNodes_LosslessRgbPngRoundTrip()
    {
        const int w = 32, h = 24;
        float[] src = new float[w * h * 3];
        for (int i = 0; i < src.Length; i++) src[i] = (i % 256) / 255.0f;

        string path = Path.Combine(Path.GetTempPath(), $"mxengine_png_rt_{Guid.NewGuid():N}.png");
        try
        {
            var img = new ImagePayload(BatchSize: 1, Height: h, Width: w, DataNhwc: src);
            SaveImageNode.WritePng(img, path);
            ImagePayload loaded = LoadImageNode.ReadPng(path);

            Assert.Equal(w, loaded.Width);
            Assert.Equal(h, loaded.Height);
            for (int i = 0; i < src.Length; i++)
            {
                Assert.True(MathF.Abs(src[i] - loaded.DataNhwc[i]) < 1e-5f, $"Mismatch at {i}: {src[i]} vs {loaded.DataNhwc[i]}");
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void RealFlux2SmallVae_EncodeThenDecodeRoundTrip_PreservesImageWithHighPsnr()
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
            repoRoot!, "..", "ComfyUI_MOSS-Image-V3", "ComfyUI", "models", "vae", "flux2-vae_small.safetensors"));
        if (!File.Exists(vaePath))
        {
            _output.WriteLine("Skipping real-weight VAE round-trip test: flux2-vae_small.safetensors not present.");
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
            VramBudgetBytes = 8UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));

        const int w = 256, h = 256;
        float[] srcPixels = new float[w * h * 3];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float nx = x / (float)(w - 1);
                float ny = y / (float)(h - 1);
                float dx = nx - 0.5f;
                float dy = ny - 0.5f;
                float circle = MathF.Sqrt(dx * dx + dy * dy) < 0.25f ? 0.9f : 0.15f;
                int idx = (y * w + x) * 3;
                srcPixels[idx + 0] = 0.2f + 0.6f * nx;
                srcPixels[idx + 1] = 0.2f + 0.6f * ny;
                srcPixels[idx + 2] = circle;
            }
        }
        var srcImg = new ImagePayload(BatchSize: 1, Height: h, Width: w, DataNhwc: srcPixels);

        using (ctx)
        using (var host = new MossImageHostServices(ctx))
        {
            var executor = new GraphExecutor();
            var graph = new WorkflowGraph(
                FormatVersion: 1,
                Nodes:
                [
                    new("load_vae", new MossImageVaeLoaderNode(), new Dictionary<string, object?> { ["vae_path"] = vaePath }),
                    new("enc", new VaeEncodeNode(), new Dictionary<string, object?> { ["image"] = srcImg }),
                    new("dec", new VaeDecodeNode(), new Dictionary<string, object?>()),
                ],
                Edges:
                [
                    new("load_vae", "vae", "enc", "vae"),
                    new("load_vae", "vae", "dec", "vae"),
                    new("enc", "latent", "dec", "latent"),
                ]);

            var services = new Dictionary<Type, object> { [typeof(IModelAssetLoader)] = host };

            Stopwatch sw = Stopwatch.StartNew();
            GraphExecutionResult res = executor.Execute(graph, services);
            sw.Stop();

            ImagePayload recon = Assert.IsType<ImagePayload>(res.Outputs["dec"]["image"]);
            Assert.Equal(w, recon.Width);
            Assert.Equal(h, recon.Height);

            double mse = 0, dot = 0, na = 0, nb = 0;
            for (int i = 0; i < srcPixels.Length; i++)
            {
                double a = srcPixels[i];
                double b = recon.DataNhwc[i];
                Assert.True(double.IsFinite(b));
                double d = a - b;
                mse += d * d;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            mse /= srcPixels.Length;
            double psnr = 10.0 * Math.Log10(1.0 / Math.Max(mse, 1e-12));
            double cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb));

            _output.WriteLine($"FLUX.2 Small VAE 256x256 Encode->Decode round-trip: PSNR={psnr:F2} dB, cosine={cos:F6}, total={sw.Elapsed.TotalMilliseconds:F1} ms");
            Assert.True(cos >= 0.99, $"Expected VAE round-trip cosine >= 0.99, got {cos:F6}");
            Assert.True(psnr >= 25.0, $"Expected VAE round-trip PSNR >= 25 dB, got {psnr:F2} dB");
        }
    }
}
