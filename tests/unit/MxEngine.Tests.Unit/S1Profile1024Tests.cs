using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Runtime;
using MxEngine.Sampling;
using MxEngine.Tokenizers;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Full S1 (1024x1024) 8-step DMD real-weight generation and per-stage latency profiler.
/// </summary>
[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class S1Profile1024Tests
{
    private readonly ITestOutputHelper _output;

    public S1Profile1024Tests(ITestOutputHelper output)
    {
        _output = output;
    }

    [GpuWeightsFact(Required =
        "ComfyUI_MOSS-Image-V3/ComfyUI/models|text_encoders/qwen3.5_9b_w4a8_gptq.safetensors;" +
        "diffusion_models/1111_hina_MOSSImage_R4_int8-convrot.safetensors;vae/flux2-vae_small.safetensors;" +
        "loras/MOSS-Image-Base-8-steps-dmd.safetensors")]
    public void S1_1024x1024_8StepDmd_GeneratesRealImageAndProfilesEveryStage()
    {
        string modelsRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_MOSS-Image-V3/ComfyUI/models",
            "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
            "diffusion_models/1111_hina_MOSSImage_R4_int8-convrot.safetensors",
            "vae/flux2-vae_small.safetensors",
            "loras/MOSS-Image-Base-8-steps-dmd.safetensors")
            ?? throw new FileNotFoundException("Real MOSS-Image checkpoints not found. Set MXENGINE_MODELS_ROOT.");
        string? repoRoot = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repoRoot);
        string tePath = Path.Combine(modelsRoot, "text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors");
        string ditPath = Path.Combine(modelsRoot, "diffusion_models", "1111_hina_MOSSImage_R4_int8-convrot.safetensors");
        string vaePath = Path.Combine(modelsRoot, "vae", "flux2-vae_small.safetensors");
        string loraPath = Path.Combine(modelsRoot, "loras", "MOSS-Image-Base-8-steps-dmd.safetensors");
        string tokDir = Path.GetFullPath(Path.Combine(repoRoot!, "..", "ComfyUI_MOSS-Image-V3", "ComfyUI", "comfy", "text_encoders", "qwen35_tokenizer"));
        if (!Directory.Exists(tokDir))
        {
            string? alt = GpuTestSupport.ResolveModelsDir(
                "ComfyUI_MOSS-Image-V3/ComfyUI/comfy/text_encoders/qwen35_tokenizer", "vocab.json");
            if (alt is null)
            {
                throw new DirectoryNotFoundException(
                    $"Qwen3.5 tokenizer directory not found at {tokDir} or under MXENGINE_MODELS_ROOT.");
            }
            tokDir = alt;
        }

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 22UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));

        using (ctx)
        {
            BpeTokenizer tokenizer = BpeTokenizer.LoadFromDirectory(tokDir);
            using var host = new MossImageHostServices(ctx, tokenizer);

            Stopwatch loadSw = Stopwatch.StartNew();
            ITextEncoderHandle te = host.LoadTextEncoder(tePath);
            IModelHandle baseDit = host.LoadDiffusionModel(ditPath);
            IModelHandle dmdDit = host.ApplyLora(baseDit, loraPath, strength: 1.0f);
            IVaeHandle vae = host.LoadVae(vaePath);
            loadSw.Stop();

            string prompt = "A cinematic close-up photograph of a red apple with fresh water droplets on a rustic wooden table, warm morning sunlight, shallow depth of field, 8k uhd";
            Stopwatch teSw = Stopwatch.StartNew();
            ConditioningPayload pos = te.Encode(prompt);
            ConditioningPayload neg = te.Encode("");
            teSw.Stop();

            var emptyLatent = new LatentPayload(
                new LatentFormatInfo("moss_image_r4", 128, 16, false),
                BatchSize: 1, Height: 64, Width: 64, Data: new float[64 * 64 * 128]);

            // Warmup + timed 8-step DMD (cfg=1.0, shift=5.0)
            Stopwatch ditSw = Stopwatch.StartNew();
            LatentPayload denoised = host.Sample(dmdDit, pos, neg, emptyLatent, seed: 42, steps: 8, cfgScale: 1.0f, shift: 5.0f, CancellationToken.None);
            ditSw.Stop();

            Stopwatch vaeSw = Stopwatch.StartNew();
            ImagePayload img = vae.Decode(denoised);
            vaeSw.Stop();

            Assert.Equal(1024, img.Width);
            Assert.Equal(1024, img.Height);

            string outPng = Path.Combine(repoRoot!, "bench", "s1_1024_8step_dmd_preview.png");
            Stopwatch pngSw = Stopwatch.StartNew();
            SaveImageNode.WritePng(img, outPng);
            pngSw.Stop();

            // Check image pixel stats
            double sum = 0, sumSq = 0;
            float min = float.MaxValue, max = float.MinValue;
            foreach (float v in img.DataNhwc)
            {
                Assert.True(float.IsFinite(v));
                sum += v;
                sumSq += (double)v * v;
                if (v < min) min = v;
                if (v > max) max = v;
            }
            double mean = sum / img.DataNhwc.Length;
            double std = Math.Sqrt(Math.Max(0, sumSq / img.DataNhwc.Length - mean * mean));

            MxMemStats mem = new() { StructSize = (uint)Marshal.SizeOf<MxMemStats>(), AbiVersion = MxNativeMethods.ExpectedAbiVersion };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref mem));

            _output.WriteLine(
                $"=== S1 1024x1024 8-STEP DMD PROFILE ===\n" +
                $"  Load (TE+DiT+LoRA+VAE): {loadSw.Elapsed.TotalSeconds:F2} s\n" +
                $"  TextEncode (pos+neg):   {teSw.Elapsed.TotalMilliseconds:F1} ms (pos_tokens={pos.SequenceLength})\n" +
                $"  DiT 8-step DMD (cfg=1): {ditSw.Elapsed.TotalMilliseconds:F1} ms ({ditSw.Elapsed.TotalMilliseconds / 8.0:F1} ms/step incl. compile)\n" +
                $"  VAE 1024x1024 Decode:   {vaeSw.Elapsed.TotalMilliseconds:F1} ms (incl. compile)\n" +
                $"  PNG Write (1024x1024):  {pngSw.Elapsed.TotalMilliseconds:F1} ms\n" +
                $"  VRAM Weights={mem.WeightCurrentBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB, ActPeak={mem.ActivationPeakBytes / (1024.0 * 1024.0):F1} MiB\n" +
                $"  Pixels: mean={mean:F4}, std={std:F4}, min={min:F4}, max={max:F4}, path={outPng}");
        }
    }
}
