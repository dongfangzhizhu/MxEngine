using System.Diagnostics;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Interop;
using MxEngine.Models.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.AceMusic;
using MxEngine.Plugins.QwenImage;
using MxEngine.Server;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Strict 3-pillar verification suite proving:
/// (1) High Performance (native Ada FP8 Tensor Core TFLOPS speedup vs BF16, zero-alloc CUDA Graph hot path, pure-GPU ControlNet),
/// (2) Functional Completeness (Z-Image plugin denoise/progress/4ch-adapt/validation, ACE-Music 4 samplers + 4 schedulers + batch=2 + denoise, Qwen-Image 2.1 VAE Encode+Decode PSNR),
/// (3) Plugin Ecosystem (live production Server + Worker with <c>--isolated-plugins</c>, <c>HttpOnly</c> cookie auth, all 7 official plugins, end-to-end isolated execution).
/// </summary>
public sealed class StrictPerformanceFunctionalityPluginTests
{
    private readonly ITestOutputHelper _output;

    public StrictPerformanceFunctionalityPluginTests(ITestOutputHelper output) => _output = output;

    private static MxContextHandle CreateGpuContext(ulong budgetGb = 22)
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = budgetGb * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }

    [Fact]
    public void Perf_NativeAdaFp8TensorCoreGemm_BeatsBf16Gemm_AndHasZeroAllocCudaGraphHotPath()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        const int M = 4096, K = 4096, N = 4096;
        const int Warmup = 5, Iters = 30;
        double flopsPerGemm = 2.0 * M * K * N;

        var rng = new Random(2026);
        ushort[] aBf16 = new ushort[M * K];
        ushort[] bBf16 = new ushort[N * K];
        for (int i = 0; i < aBf16.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
            aBf16[i] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
        }
        for (int i = 0; i < bBf16.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
            bBf16[i] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
        }

        using IGpuBuffer dABf16 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)aBf16.Length * sizeof(ushort));
        using IGpuBuffer dBBf16 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)bBf16.Length * sizeof(ushort));
        using IGpuBuffer dCBf16 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)M * N * sizeof(ushort));
        using IGpuBuffer dAFp8 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)M * K);
        using IGpuBuffer dBFp8 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)N * K);
        using IGpuBuffer dAScale = gpu.Alloc(GpuMemoryPool.Activation, sizeof(float));
        using IGpuBuffer dBScale = gpu.Alloc(GpuMemoryPool.Weight, sizeof(float));
        using IGpuBuffer dCFp8 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)M * N * sizeof(ushort));

        gpu.CopyH2D<ushort>(dABf16, aBf16);
        gpu.CopyH2D<ushort>(dBBf16, bBf16);

        using (IGpuPlanBuilder qpb = gpu.CreatePlanBuilder())
        {
            qpb.AddQuantFp8(dABf16, dAFp8, dAScale, M, K, 0);
            qpb.AddQuantFp8(dBBf16, dBFp8, dBScale, N, K, 0);
            using IGpuPlan qPlan = qpb.Compile(enableCudaGraph: false);
            qPlan.Run();
            gpu.Sync();
        }

        using IGpuPlan bf16Plan = BuildBf16GemmPlan(gpu, dABf16, dBBf16, dCBf16, M, N, K);
        using IGpuPlan fp8Plan = BuildFp8GemmPlan(gpu, dAFp8, dAScale, dBFp8, dBScale, dCFp8, M, N, K);
        using IGpuPlan fp8DynPlan = BuildDynamicFp8LinearPlan(gpu, dABf16, dAFp8, dAScale, dBFp8, dBScale, dCFp8, M, N, K);

        for (int i = 0; i < Warmup; i++) { bf16Plan.Run(); fp8Plan.Run(); fp8DynPlan.Run(); }
        gpu.Sync();

        GpuVramStatus vramBefore = gpu.GetVramStatus();

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < Iters; i++) bf16Plan.Run();
        gpu.Sync();
        double bf16Ms = sw.Elapsed.TotalMilliseconds / Iters;

        sw.Restart();
        for (int i = 0; i < Iters; i++) fp8Plan.Run();
        gpu.Sync();
        double fp8Ms = sw.Elapsed.TotalMilliseconds / Iters;

        sw.Restart();
        for (int i = 0; i < Iters; i++) fp8DynPlan.Run();
        gpu.Sync();
        double fp8DynMs = sw.Elapsed.TotalMilliseconds / Iters;

        GpuVramStatus vramAfter = gpu.GetVramStatus();
        Assert.Equal(vramBefore.WeightPoolBytes, vramAfter.WeightPoolBytes);
        Assert.Equal(vramBefore.ActivationPoolBytes, vramAfter.ActivationPoolBytes);

        ushort[] outBf16 = new ushort[M * N];
        ushort[] outFp8 = new ushort[M * N];
        gpu.CopyD2H<ushort>(outBf16, dCBf16);
        gpu.CopyD2H<ushort>(outFp8, dCFp8);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < outBf16.Length; i += 256)
        {
            float a = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
            float b = BitConverter.UInt32BitsToSingle((uint)outFp8[i] << 16);
            Assert.True(float.IsFinite(a) && float.IsFinite(b));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        double cos = dot / (Math.Sqrt(na * nb) + 1e-12);
        double bf16Tflops = (flopsPerGemm / (bf16Ms * 1e-3)) / 1e12;
        double fp8Tflops = (flopsPerGemm / (fp8Ms * 1e-3)) / 1e12;
        double fp8DynTflops = (flopsPerGemm / (fp8DynMs * 1e-3)) / 1e12;

        _output.WriteLine(
            $"[Perf RTX 4090 4096^3 CUDA Graph] BF16={bf16Ms:F3} ms ({bf16Tflops:F1} TFLOPS) | " +
            $"Native FP8 TC={fp8Ms:F3} ms ({fp8Tflops:F1} TFLOPS, {bf16Ms / fp8Ms:F2}x) | " +
            $"DynQuant+FP8 TC={fp8DynMs:F3} ms ({fp8DynTflops:F1} TFLOPS, {bf16Ms / fp8DynMs:F2}x) | " +
            $"cos={cos:F6}, hotPathAlloc=0B");

        Assert.True(cos >= 0.99, $"Expected FP8 TC GEMM cosine >= 0.99 vs BF16, got {cos:F6}");
        Assert.True(fp8Ms < bf16Ms, $"Expected Native FP8 TC ({fp8Ms:F3} ms) to beat BF16 ({bf16Ms:F3} ms) on RTX 4090!");
        Assert.True(fp8DynMs < bf16Ms, $"Expected DynQuant+FP8 TC ({fp8DynMs:F3} ms) to ALSO beat BF16 ({bf16Ms:F3} ms) on RTX 4090!");

        static IGpuPlan BuildBf16GemmPlan(IGpuComputeService g, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k)
        {
            using IGpuPlanBuilder pb = g.CreatePlanBuilder();
            pb.AddGemm(a, b, c, m, n, k, GpuDType.Bf16, GpuDType.Bf16, GpuDType.Bf16, segmentId: 0);
            return pb.Compile(enableCudaGraph: true);
        }
        static IGpuPlan BuildFp8GemmPlan(IGpuComputeService g, IGpuBuffer a, IGpuBuffer sa, IGpuBuffer b, IGpuBuffer sb, IGpuBuffer c, int m, int n, int k)
        {
            using IGpuPlanBuilder pb = g.CreatePlanBuilder();
            pb.AddFp8Gemm(a, b, c, m, n, k, GpuDType.Fp8E4M3, GpuDType.Fp8E4M3, GpuDType.Bf16, sa, sb, fastAccum: true, segmentId: 0);
            return pb.Compile(enableCudaGraph: true);
        }
        static IGpuPlan BuildDynamicFp8LinearPlan(IGpuComputeService g, IGpuBuffer aBf16, IGpuBuffer aFp8, IGpuBuffer sa, IGpuBuffer bFp8, IGpuBuffer sb, IGpuBuffer c, int m, int n, int k)
        {
            using IGpuPlanBuilder pb = g.CreatePlanBuilder();
            pb.AddQuantFp8(aBf16, aFp8, sa, m, k, 0);
            pb.AddFp8Gemm(aFp8, bFp8, c, m, n, k, GpuDType.Fp8E4M3, GpuDType.Fp8E4M3, GpuDType.Bf16, sa, sb, fastAccum: true, segmentId: 0);
            return pb.Compile(enableCudaGraph: true);
        }
    }

    [Fact]
    public void Parity_ZImagePluginDit_Denoise_Progress_4ChAdapt_Validation_AndZeroCopyControlNet()
    {
        string? tePath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/text_encoders", "qwen_3_4b.safetensors");
        string? ditPath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string? aePath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/vae", "ae.safetensors");
        string? cnPath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-Controlnet/ComfyUI/models/model_patches", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors");
        if (tePath is null || ditPath is null || aePath is null || cnPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image + ControlNet weights required.");
            _output.WriteLine("Skipping Z-Image plugin parity test: weights not present.");
            return;
        }

        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        using PluginHost pluginHost = PluginHost.LoadFromDirectories([
            Path.Combine(repoRoot, "plugins", "z-image"),
            Path.Combine(repoRoot, "plugins", "z-image-controlnet"),
        ]);

        using MxContextHandle ctx = CreateGpuContext();
        using var host = new MossImageHostServices(ctx, pluginHost: pluginHost);
        IDiffusionSamplerService sampler = host;

        ITextEncoderHandle te = host.LoadTextEncoder(tePath);
        IModelHandle dit = host.LoadDiffusionModel(ditPath);
        IVaeHandle vae = host.LoadVae(aePath);
        Assert.Equal("MxEngine.Plugins.ZImage.ZImagePluginDitHandle", dit.GetType().FullName);

        ConditioningPayload cond = te.Encode("A red apple on a wooden desk");
        const int latH = 16, latW = 16; // 128x128

        // 1. Test 4ch -> 16ch EmptyLatent auto-adaptation + OnStepProgress + Denoise=1.0
        var lat4 = new LatentPayload(new LatentFormatInfo("generic_4ch", 4, 8, false), 1, latH, latW, new float[4 * latH * latW]);
        var progressFull = new List<(int Step, int Total)>();
        LatentPayload outFull = sampler.Sample(
            dit, cond, cond, lat4,
            seed: 42, steps: 4, cfgScale: 1.0f,
            new SamplerOptions(SamplerName: "euler", Scheduler: "simple", Shift: 3.0f, Denoise: 1.0f,
                OnStepProgress: (s, t) => progressFull.Add((s, t))),
            CancellationToken.None);
        Assert.Equal(16, outFull.Format.Channels);
        Assert.Equal(4, progressFull.Count);
        Assert.Equal((4, 4), progressFull[^1]);

        // 2. Test partial Denoise = 0.5 (img2img): runs fewer steps (2 of 4) and produces distinct finite output!
        float[] initLat = new float[16 * latH * latW];
        for (int i = 0; i < initLat.Length; i++) initLat[i] = 0.25f * MathF.Sin(i * 0.03f);
        var lat16 = new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false), 1, latH, latW, initLat);
        var progressPartial = new List<(int Step, int Total)>();
        LatentPayload outHalf = sampler.Sample(
            dit, cond, cond, lat16,
            seed: 42, steps: 4, cfgScale: 1.0f,
            new SamplerOptions(SamplerName: "euler", Scheduler: "simple", Shift: 3.0f, Denoise: 0.5f,
                OnStepProgress: (s, t) => progressPartial.Add((s, t))),
            CancellationToken.None);
        Assert.Equal(2, progressPartial.Count);
        Assert.All(outHalf.Data, static v => Assert.True(float.IsFinite(v)));
        double diffSq = 0;
        for (int i = 0; i < outFull.Data.Length; i++) { double d = outFull.Data[i] - outHalf.Data[i]; diffSq += d * d; }
        double rmseDenoise = Math.Sqrt(diffSq / outFull.Data.Length);
        Assert.True(rmseDenoise > 1e-3, $"Denoise=0.5 should differ from Denoise=1.0, RMSE={rmseDenoise}");

        // 3. Test strict validation: unknown sampler throws NotSupportedException, missing control_image throws InvalidOperationException
        Assert.Throws<NotSupportedException>(() => sampler.Sample(
            dit, cond, cond, lat16,
            seed: 42, steps: 2, cfgScale: 1.0f,
            new SamplerOptions(SamplerName: "invalid_sampler", Scheduler: "simple", Shift: 3.0f),
            CancellationToken.None));

        var badCnModel = new ConfiguredModelHandle(dit, "z_image_controlnet_union", new Dictionary<string, object?>
        {
            ["controlnet_patch_path"] = cnPath,
            ["controlnet_strength"] = 0.5f,
            ["controlnet_hint_provider"] = new MxEngine.Plugins.ZImageControlNet.ZImageControlNetPluginHintProvider(host.GpuCompute, cnPath),
        });
        Assert.Throws<InvalidOperationException>(() => sampler.Sample(
            badCnModel, cond, cond, lat16,
            seed: 42, steps: 1, cfgScale: 1.0f,
            new SamplerOptions(Shift: 3.0f),
            CancellationToken.None));

        // 4. Test pure-GPU zero-copy ControlNet (ComputeHintsOnDevice) WITH mismatched input resolution (96x96 -> auto bilinear resize to 128x128!)
        float[] smallImg = new float[96 * 96 * 3];
        for (int i = 0; i < smallImg.Length; i++) smallImg[i] = 0.5f + 0.3f * MathF.Cos(i * 0.02f);
        var cnModel = new ConfiguredModelHandle(dit, "z_image_controlnet_union", new Dictionary<string, object?>
        {
            ["controlnet_patch_path"] = cnPath,
            ["control_image"] = new ImagePayload(1, 96, 96, smallImg),
            ["control_vae"] = vae,
            ["controlnet_strength"] = 0.65f,
            ["controlnet_hint_provider"] = new MxEngine.Plugins.ZImageControlNet.ZImageControlNetPluginHintProvider(host.GpuCompute, cnPath),
        });
        var swCn = Stopwatch.StartNew();
        LatentPayload outCn = sampler.Sample(
            cnModel, cond, cond, lat16,
            seed: 42, steps: 2, cfgScale: 1.0f,
            new SamplerOptions(Shift: 3.0f),
            CancellationToken.None);
        swCn.Stop();
        Assert.All(outCn.Data, static v => Assert.True(float.IsFinite(v)));

        _output.WriteLine(
            $"[G04 ZImagePluginDit Parity] 4ch->16ch=OK, progressFull={progressFull.Count}/4, " +
            $"denoise0.5 steps={progressPartial.Count}/2 (RMSE vs 1.0={rmseDenoise:F4}), " +
            $"strictValidation=OK, bilinearResize+ZeroCopyCN 2-step={swCn.ElapsedMilliseconds} ms");
    }

    [Fact]
    public void Func_AceMusic_MultiSampler_MultiScheduler_Denoise_AndBatch2_AllExecuteOnRealGpu()
    {
        string? ckpt = GpuTestSupport.ResolveAceCheckpoint();
        if (ckpt is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE-Music checkpoint required.");
            _output.WriteLine("Skipping ACE-Music multi-sampler test: checkpoint not present.");
            return;
        }

        using MxContextHandle ctx = CreateGpuContext();
        using var host = new MossImageHostServices(ctx);
        using var ace = new AceMusicHostService(host);

        IModelBundle bundle = ace.LoadCheckpoint(ckpt);
        IModelHandle dit = Assert.IsAssignableFrom<IModelHandle>(bundle.Components[ModelBundleRoles.DiffusionModel]);
        ITextEncoderHandle clip = Assert.IsAssignableFrom<ITextEncoderHandle>(bundle.Components[ModelBundleRoles.TextEncoder]);

        var condReq = new MusicConditioningRequest(
            Caption: "upbeat synthwave",
            Lyrics: "la la la",
            MaxDurationSeconds: 1.0f,
            Seed: 7L,
            UseAbc: false,
            PlanMode: "use supplied plan",
            Plan: "",
            Abc: "",
            MusicTemperature: 1.0,
            MusicTopK: 100,
            MusicTopP: 0.95,
            MusicRepetitionPenalty: 1.2,
            MusicPenaltyWindow: 50,
            AbcTemperature: 0.7,
            AbcTopK: 30,
            AbcTopP: 0.9,
            AbcRepetitionPenalty: 1.005,
            AbcPenaltyWindow: 100,
            LoopDepth: 2);
        (ConditioningPayload pos, float seconds) = ace.Encode(clip, condReq);
        var neg = new ConditioningPayload(
            pos.SequenceLength,
            pos.HiddenDim,
            new ushort[pos.HiddenStatesBf16.Length],
            pos.AttentionMask,
            pos.Metadata,
            pos.ExtraTensors);

        const int aceChannels = 128;
        int frames = Math.Max(1, (int)MathF.Round(seconds * 25.0f));
        var lat1 = new LatentPayload(new LatentFormatInfo("ace_music_v1_flash", aceChannels, 1, true), 1, 1, frames, new float[aceChannels * frames]);

        // Test all 4 unlocked samplers + all 4 unlocked schedulers!
        (string Sampler, string Scheduler)[] combos =
        [
            ("ab3", "simple"),
            ("euler", "normal"),
            ("heun", "sgm_uniform"),
            ("dpmpp_2m", "beta"),
        ];

        foreach ((string samplerName, string schedulerName) in combos)
        {
            var sw = Stopwatch.StartNew();
            LatentPayload sampled = ace.Sample(
                dit, pos, neg, lat1,
                seed: 123, steps: 4, cfg: 1.0f,
                samplerName: samplerName, scheduler: schedulerName, denoise: 1.0f,
                CancellationToken.None);
            sw.Stop();
            Assert.Equal(aceChannels * frames, sampled.Data.Length);
            Assert.All(sampled.Data, static v => Assert.True(float.IsFinite(v)));
            _output.WriteLine($"[G07 ACE-Music {samplerName}/{schedulerName} 4-step] {sw.ElapsedMilliseconds} ms, absMax={sampled.Data.Max(MathF.Abs):F4}");
        }

        // Test partial Denoise = 0.6 + BatchSize = 2!
        float[] initBatch2 = new float[2 * aceChannels * frames];
        for (int i = 0; i < initBatch2.Length; i++) initBatch2[i] = 0.1f * MathF.Sin(i * 0.05f);
        var lat2 = new LatentPayload(new LatentFormatInfo("ace_music_v1_flash", aceChannels, 1, true), 2, 1, frames, initBatch2);
        LatentPayload batchOut = ace.Sample(
            dit, pos, neg, lat2,
            seed: 99, steps: 4, cfg: 1.0f,
            samplerName: "euler", scheduler: "simple", denoise: 0.6f,
            CancellationToken.None);
        Assert.Equal(2, batchOut.BatchSize);
        Assert.Equal(2 * aceChannels * frames, batchOut.Data.Length);
        Assert.All(batchOut.Data, static v => Assert.True(float.IsFinite(v)));
        double bDiff = 0;
        for (int i = 0; i < aceChannels * frames; i++) bDiff += Math.Abs(batchOut.Data[i] - batchOut.Data[aceChannels * frames + i]);
        Assert.True(bDiff > 1.0, $"Expected batch_size=2 outputs to be distinct per-batch seeds, sum|diff|={bDiff}");

        // Negative validation tests
        Assert.Throws<NotSupportedException>(() => ace.Sample(dit, pos, neg, lat1, 1, 2, 1f, "bogus", "simple", 1f, CancellationToken.None));
        Assert.Throws<NotSupportedException>(() => ace.Sample(dit, pos, neg, lat1, 1, 2, 1f, "euler", "bogus_sched", 1f, CancellationToken.None));
        Assert.Throws<ArgumentOutOfRangeException>(() => ace.Sample(dit, pos, neg, lat1, 1, 2, 1f, "euler", "simple", 0.0f, CancellationToken.None));

        _output.WriteLine($"[G07 ACE-Music batch=2 denoise=0.6] b0!=b1 sum|diff|={bDiff:F2}, strictValidation=OK");
    }

    [Fact]
    public void Func_QwenImage21_VaeEncodeDecode_CoreAndPlugin_MeasurePsnrAndLatency()
    {
        string? comfyVae = GpuTestSupport.ResolveModelFile("ComfyUI_Qwen-Image-2.1/ComfyUI/models/vae", "qwen_image_2.1_vae_bf16.safetensors");
        if (comfyVae is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Qwen-Image 2.1 VAE weights required.");
            _output.WriteLine("Skipping Qwen-Image 2.1 VAE Encode+Decode PSNR test: weights not present.");
            return;
        }

        const int h = 128, w = 128;
        float[] srcRgb = new float[h * w * 3];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int p = (y * w + x) * 3;
                srcRgb[p + 0] = 0.2f + 0.6f * (x / (float)(w - 1));
                srcRgb[p + 1] = 0.2f + 0.6f * (y / (float)(h - 1));
                srcRgb[p + 2] = 0.5f + 0.3f * MathF.Sin(x * 0.1f) * MathF.Cos(y * 0.1f);
            }
        }

        using MxContextHandle ctx = CreateGpuContext();

        // 1. Core QwenImage21VaeEncoderPlan + QwenImage21VaeDecoderPlan
        using var enc = QwenImage21VaeEncoderPlan.LoadAndCompile(ctx, comfyVae, h, w);
        using var dec = QwenImage21VaeDecoderPlan.LoadAndCompile(ctx, comfyVae, h / 16, w / 16);
        _ = enc.EncodeRgb(srcRgb); // warmup
        var swEnc = Stopwatch.StartNew();
        float[] lat = enc.EncodeRgb(srcRgb);
        swEnc.Stop();
        _ = dec.DecodeRgb(lat); // warmup
        var swDec = Stopwatch.StartNew();
        float[] recCore = dec.DecodeRgb(lat);
        swDec.Stop();
        (double psnrCore, double cosCore) = ComputePsnrAndCos(srcRgb, recCore);

        // 2. Official Plugin QwenImage21PluginVaeHandle via IGpuComputeService
        var gpu = new CudaGpuComputeService(ctx);
        using var pluginVae = new QwenImage21PluginVaeHandle(gpu, comfyVae);
        LatentPayload pLat = pluginVae.Encode(new ImagePayload(1, h, w, srcRgb));
        ImagePayload pRec = pluginVae.Decode(pLat);
        (double psnrPlugin, double cosPlugin) = ComputePsnrAndCos(srcRgb, pRec.DataNhwc);
        (_, double coreVsPluginCos) = ComputePsnrAndCos(recCore, pRec.DataNhwc);

        _output.WriteLine(
            $"[G07 Qwen-Image 2.1 VAE 128x128 RoundTrip] Core: enc={swEnc.ElapsedMilliseconds}ms dec={swDec.ElapsedMilliseconds}ms " +
            $"PSNR={psnrCore:F2}dB cos={cosCore:F6} | Plugin: PSNR={psnrPlugin:F2}dB cos={cosPlugin:F6} | Core-vs-Plugin cos={coreVsPluginCos:F6}");

        Assert.True(coreVsPluginCos > 0.9999, $"Core and Plugin Qwen2.1 VAE diverged: cos={coreVsPluginCos:F6}");
        Assert.True(psnrCore >= 40.0 && cosCore >= 0.999, $"Expected studio-grade Qwen2.1 VAE round-trip reconstruction (>=40 dB), got PSNR={psnrCore:F2} dB, cos={cosCore:F6}");

        static (double Psnr, double Cos) ComputePsnrAndCos(float[] a, float[] b)
        {
            double mse = 0, dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(float.IsFinite(b[i]));
                double d = a[i] - b[i];
                mse += d * d;
                dot += a[i] * b[i];
                na += a[i] * a[i];
                nb += b[i] * b[i];
            }
            mse /= a.Length;
            double psnr = mse <= 1e-12 ? 99.0 : 10.0 * Math.Log10(1.0 / mse);
            double cos = dot / (Math.Sqrt(na * nb) + 1e-12);
            return (psnr, cos);
        }
    }

    [Fact]
    public async Task Plugin_LiveProductionServerAndWorker_IsolatedPlugins_HttpOnlyCookieAuth_All7Plugins()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginsDir = Path.Combine(repoRoot, "plugins");
        string wwwroot = Path.Combine(repoRoot, "src", "MxEngine.Server", "wwwroot");
        string workerDll = ResolveWorkerDll(repoRoot);
        string tmpDir = Path.Combine(Path.GetTempPath(), $"mx_live_isolated_{Guid.NewGuid():N}");
        string workflows = Path.Combine(tmpDir, "workflows");
        string outputs = Path.Combine(tmpDir, "outputs");
        Directory.CreateDirectory(workflows);
        Directory.CreateDirectory(outputs);

        int port = ReserveFreePort();
        string baseUrl = $"http://127.0.0.1:{port}/";
        string apiKey = "strict-live-test-key-" + Guid.NewGuid().ToString("N");
        var security = new ServerSecurityOptions
        {
            ApiKey = apiKey,
            MaxRequestBodyBytes = 4 * 1024 * 1024,
            MaxRequestsPerMinute = 500,
        };

        try
        {
            // Launch REAL Worker in production --isolated-plugins mode loading ALL 7 official plugins!
            string workerArgs = $"\"{workerDll}\" --ipc --no-gpu --plugins-dir \"{pluginsDir}\" --isolated-plugins";
            using var supervisor = new WorkerSupervisor("dotnet", workerArgs);
            using var server = new MxHttpServer(baseUrl, supervisor, wwwroot, workflows, outputs, security);
            server.Start();

            var cookies = new CookieContainer();
            using var handler = new SocketsHttpHandler { UseProxy = false, CookieContainer = cookies, UseCookies = true };
            using var http = new HttpClient(handler) { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(60) };

            // 1. WebUI HTML serves cleanly with ZERO localStorage API key persistence
            string html = await http.GetStringAsync("/");
            Assert.Contains("auth-modal", html, StringComparison.Ordinal);
            string appJs = await http.GetStringAsync("/js/app.js");
            Assert.DoesNotContain("mxengine_api_key", appJs, StringComparison.Ordinal);
            Assert.DoesNotContain("localStorage", appJs, StringComparison.Ordinal);

            // 2. Unauthenticated /object_info returns 401
            using (HttpResponseMessage unauth = await http.GetAsync("/object_info"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, unauth.StatusCode);
            }

            // 3. Exchange one-time X-API-Key header via POST /api/v1/auth/session -> receives HttpOnly; SameSite=Strict cookie
            using (var loginReq = new HttpRequestMessage(HttpMethod.Post, "/api/v1/auth/session")
            {
                Content = new StringContent("""{"remember":false}""", Encoding.UTF8, "application/json"),
            })
            {
                loginReq.Headers.Add("X-API-Key", apiKey);
                using HttpResponseMessage loginResp = await http.SendAsync(loginReq);
                Assert.Equal(HttpStatusCode.OK, loginResp.StatusCode);
                string setCookie = string.Join("; ", loginResp.Headers.GetValues("Set-Cookie"));
                Assert.Contains("mx_session=", setCookie, StringComparison.Ordinal);
                Assert.Contains("HttpOnly", setCookie, StringComparison.OrdinalIgnoreCase);
                Assert.Contains("SameSite=Strict", setCookie, StringComparison.OrdinalIgnoreCase);
            }

            // 4. Cookie-only (ZERO X-API-Key header!) GET /object_info lists ALL 7 isolated official plugins!
            string objInfoRaw = await http.GetStringAsync("/object_info");
            JsonObject objInfo = JsonNode.Parse(objInfoRaw)!.AsObject();
            string[] expectedPluginNodes =
            [
                "z_image.unet_loader",
                "z_image_controlnet.patch_loader",
                "z_image_nunchaku.dit_loader",
                "qwen_image.unet_loader",
                "ace_music.empty_latent_audio",
                "yue2.checkpoint_loader",
                "sd15.vae_loader",
            ];
            foreach (string nodeType in expectedPluginNodes)
            {
                Assert.True(objInfo.ContainsKey(nodeType), $"Missing isolated plugin node '{nodeType}' in /object_info (total={objInfo.Count})");
            }
            _output.WriteLine($"[Live Server+Worker --isolated-plugins] /object_info returned {objInfo.Count} nodes across all 7 isolated plugins via HttpOnly cookie!");

            // 5. Execute a real isolated plugin node (ace_music.empty_latent_audio) end-to-end over HTTP -> Server -> Worker -> IsolatedPluginProcess -> HTTP!
            string wfJson = """
            {
              "schema_version": 1,
              "nodes": [
                {
                  "id": "n1",
                  "type_id": "ace_music.empty_latent_audio",
                  "inputs": { "seconds": 2.0, "batch_size": 1 }
                }
              ],
              "edges": []
            }
            """;
            using (HttpResponseMessage execResp = await http.PostAsync("/api/v1/workflow", new StringContent(wfJson, Encoding.UTF8, "application/json")))
            {
                string body = await execResp.Content.ReadAsStringAsync();
                Assert.True(execResp.IsSuccessStatusCode, $"Isolated plugin workflow execution failed ({execResp.StatusCode}): {body}");
                Assert.Contains("\"success\":true", body, StringComparison.Ordinal);
                _output.WriteLine($"[Live Server+Worker --isolated-plugins Execution] HTTP {(int)execResp.StatusCode}: {body[..Math.Min(body.Length, 240)]}");
            }

            // 6. Logout revokes HttpOnly session -> subsequent /object_info MUST return 401!
            using (HttpResponseMessage logoutResp = await http.PostAsync("/api/v1/auth/logout", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.OK, logoutResp.StatusCode);
            }
            using (HttpResponseMessage afterLogout = await http.GetAsync("/object_info"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, afterLogout.StatusCode);
            }
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    private static string ResolveWorkerDll(string repoRoot)
    {
        string release = Path.Combine(repoRoot, "src", "MxEngine.Worker", "bin", "Release", "net8.0", "MxEngine.Worker.dll");
        if (File.Exists(release)) return release;
        return Path.Combine(repoRoot, "src", "MxEngine.Worker", "bin", "Debug", "net8.0", "MxEngine.Worker.dll");
    }

    private static int ReserveFreePort()
    {
        using var l = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
        l.Start();
        return ((IPEndPoint)l.LocalEndpoint).Port;
    }
}
