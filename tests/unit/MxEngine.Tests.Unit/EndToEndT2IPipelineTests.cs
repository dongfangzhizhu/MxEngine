using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Tokenizers;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class EndToEndT2IPipelineTests
{
    private readonly ITestOutputHelper _output;

    public EndToEndT2IPipelineTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void SaveImageNode_WritesValidPngWithZeroExternalDependencies()
    {
        const int w = 16, h = 12;
        float[] pixels = new float[w * h * 3];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int i = (y * w + x) * 3;
                pixels[i] = x / (float)(w - 1);
                pixels[i + 1] = y / (float)(h - 1);
                pixels[i + 2] = 0.5f;
            }
        }

        string outPath = Path.Combine(Path.GetTempPath(), $"mxengine_unit_test_{Guid.NewGuid():N}.png");
        try
        {
            var img = new ImagePayload(BatchSize: 1, Height: h, Width: w, DataNhwc: pixels);
            SaveImageNode.WritePng(img, outPath);

            byte[] bytes = File.ReadAllBytes(outPath);
            Assert.True(bytes.Length > 33);
            // PNG signature
            Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }, bytes[..8]);
            // IHDR width & height
            Assert.Equal(w, BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(16, 4)));
            Assert.Equal(h, BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(20, 4)));
        }
        finally
        {
            if (File.Exists(outPath)) File.Delete(outPath);
        }
    }

    [Fact]
    public void FullZeroPythonT2IDag_AllThreeRealModelsResidentSimultaneously_ProducesValidPng()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md"))) { repoRoot = dir.FullName; break; }
            dir = dir.Parent;
        }
        Assert.NotNull(repoRoot);

        string modelsRoot = Path.GetFullPath(Path.Combine(repoRoot!, "..", "ComfyUI_MOSS-Image-V3", "ComfyUI", "models"));
        string tePath = Path.Combine(modelsRoot, "text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors");
        string ditPath = Path.Combine(modelsRoot, "diffusion_models", "1111_hina_MOSSImage_R4_int8-convrot.safetensors");
        string vaePath = Path.Combine(modelsRoot, "vae", "flux2-vae_small.safetensors");

        if (!File.Exists(tePath) || !File.Exists(ditPath) || !File.Exists(vaePath))
        {
            _output.WriteLine("Skipping full E2E T2I DAG test: one or more real checkpoints are not present locally.");
            return;
        }

        string preset = PlatformServices.IsWindows ? "win-release" : "linux-release";
        string libPath = Path.Combine(repoRoot!, "native", "build", preset, PlatformServices.GetNativeLibraryFileName("mxengine_native"));
        MxNativeMethods.SetNativeLibrarySearchPath(libPath);

        string tokDir = Path.GetFullPath(Path.Combine(repoRoot!, "..", "ComfyUI_MOSS-Image-V3", "ComfyUI", "comfy", "text_encoders", "qwen35_tokenizer"));
        BpeTokenizer? tokenizer = Directory.Exists(tokDir) ? BpeTokenizer.LoadFromDirectory(tokDir) : null;
        if (tokenizer is not null)
        {
            int[] probe = tokenizer.Encode(MossImagePromptFormatter.FormatPrompt("a red apple"));
            Assert.True(probe.Length >= 8, $"Unexpectedly short BPE token sequence: {probe.Length}");
            _output.WriteLine($"Loaded real Qwen3.5 BpeTokenizer (vocab={tokenizer.VocabSize}), probe tokens=[{string.Join(',', probe)}]");
        }

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL, // 20 GiB budget for all 3 models resident simultaneously
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));

        string outPng = Path.Combine(Path.GetTempPath(), $"mxengine_e2e_t2i_{Guid.NewGuid():N}.png");
        try
        {
            using (ctx)
            using (var host = new MossImageHostServices(ctx, tokenizer))
            {
                var executor = new GraphExecutor();

                var workflow = new WorkflowGraph(
                    FormatVersion: 1,
                    Nodes:
                    [
                        new("load_te", new MossImageTextEncoderLoaderNode(), new Dictionary<string, object?> { ["text_encoder_path"] = tePath }),
                        new("load_dit", new MossImageDitLoaderNode(), new Dictionary<string, object?> { ["checkpoint_path"] = ditPath }),
                        new("load_vae", new MossImageVaeLoaderNode(), new Dictionary<string, object?> { ["vae_path"] = vaePath }),
                        new("pos_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = "a red apple on a wooden table, studio lighting" }),
                        new("neg_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = "" }),
                        new("empty_lat", new EmptyLatentNode(), new Dictionary<string, object?>
                        {
                            ["width"] = 256,
                            ["height"] = 256,
                            ["batch_size"] = 1,
                            ["channels"] = 128,
                            ["downsample"] = 16,
                            ["model_family"] = "moss_image_r4",
                        }),
                        new("sample", new KSamplerNode(), new Dictionary<string, object?>
                        {
                            ["seed"] = 42L,
                            ["steps"] = 4,
                            ["cfg"] = 3.0f,
                            ["shift"] = 5.0f,
                        }),
                        new("decode", new VaeDecodeNode(), new Dictionary<string, object?>()),
                        new("save", new SaveImageNode(), new Dictionary<string, object?> { ["output_path"] = outPng }),
                    ],
                    Edges:
                    [
                        new("load_te", "text_encoder", "pos_enc", "text_encoder"),
                        new("load_te", "text_encoder", "neg_enc", "text_encoder"),
                        new("load_dit", "model", "sample", "model"),
                        new("pos_enc", "conditioning", "sample", "positive"),
                        new("neg_enc", "conditioning", "sample", "negative"),
                        new("empty_lat", "latent", "sample", "latent"),
                        new("sample", "latent", "decode", "latent"),
                        new("load_vae", "vae", "decode", "vae"),
                        new("decode", "image", "save", "image"),
                    ]);

                var services = new Dictionary<Type, object>
                {
                    [typeof(IModelAssetLoader)] = host,
                    [typeof(IDiffusionSamplerService)] = host,
                };

                Stopwatch sw = Stopwatch.StartNew();
                GraphExecutionResult result = executor.Execute(workflow, services);
                sw.Stop();

                Assert.Equal(9, result.ExecutedNodeCount);
                Assert.True(File.Exists(outPng), "Expected SaveImageNode to write PNG file.");

                byte[] pngBytes = File.ReadAllBytes(outPng);
                Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }, pngBytes[..8]);
                Assert.Equal(256, BinaryPrimitives.ReadInt32BigEndian(pngBytes.AsSpan(16, 4)));
                Assert.Equal(256, BinaryPrimitives.ReadInt32BigEndian(pngBytes.AsSpan(20, 4)));

                MxMemStats mem = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                };
                Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref mem));

                _output.WriteLine(
                    $"FULL E2E ZERO-PYTHON MOSS-IMAGE T2I DAG PASSED in {sw.Elapsed.TotalSeconds:F2} s! " +
                    $"Weights={mem.WeightCurrentBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB, " +
                    $"ActPeak={mem.ActivationPeakBytes / (1024.0 * 1024.0):F1} MiB, " +
                    $"PNG={pngBytes.Length} B (256x256 RGB)");
            }
        }
        finally
        {
            if (File.Exists(outPng)) File.Delete(outPng);
        }
    }
}
