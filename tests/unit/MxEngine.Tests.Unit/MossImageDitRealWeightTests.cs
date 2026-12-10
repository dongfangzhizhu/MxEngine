using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Platform;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class MossImageDitRealWeightTests
{
    private readonly ITestOutputHelper _output;

    public MossImageDitRealWeightTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void RealInt8ConvRotDit42Layers_LoadsCompilesCudaGraphAndRunsDeterministically()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md"))) { repoRoot = dir.FullName; break; }
            dir = dir.Parent;
        }
        Assert.NotNull(repoRoot);

        string checkpointPath = Path.GetFullPath(Path.Combine(
            repoRoot!, "..",
            "ComfyUI_MOSS-Image-V3", "ComfyUI", "models", "diffusion_models",
            "1111_hina_MOSSImage_R4_int8-convrot.safetensors"));
        if (!File.Exists(checkpointPath))
        {
            _output.WriteLine($"Skipping real-weight DiT test: checkpoint not present at {checkpointPath}");
            return;
        }

        string preset = PlatformServices.IsWindows ? "win-release" : "linux-release";
        string libPath = Path.Combine(repoRoot!, "native", "build", preset, PlatformServices.GetNativeLibraryFileName("mxengine_native"));
        try { MxNativeMethods.SetNativeLibrarySearchPath(libPath); } catch (InvalidOperationException) { /* already registered */ }

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 16UL * 1024UL * 1024UL * 1024UL, // 16 GiB explicit budget
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            Stopwatch loadSw = Stopwatch.StartNew();
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, checkpointPath);
            loadSw.Stop();

            double uploadedGiB = weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0);
            _output.WriteLine($"Loaded 42-layer Int8-ConvRot DiT ({uploadedGiB:F2} GiB) in {loadSw.Elapsed.TotalSeconds:F2} s ({uploadedGiB / loadSw.Elapsed.TotalSeconds:F2} GiB/s)");

            const int h = 16, w = 16, textLen = 32; // 256x256 image latent (256 img + 32 text = 288 tokens)
            Stopwatch compileSw = Stopwatch.StartNew();
            using MossImageDitPlan ditPlan = MossImageDitPlan.Compile(
                ctx, weights, latentHeight: h, latentWidth: w, textLength: textLen,
                skipLayers: null, enableCudaGraph: true);
            compileSw.Stop();

            Assert.Equal(1u, ditPlan.PlanInfo.UsingCudaGraph);
            Assert.Equal(44u, ditPlan.PlanInfo.SegmentCount); // seg 0 (embed) + 42 layers + seg 43 (head)

            ushort[] latentIn = new ushort[h * w * 128];
            for (int i = 0; i < latentIn.Length; i++) latentIn[i] = MossImageDitPlan.FloatToBf16(MathF.Sin(i * 0.01f) * 0.5f);
            ushort[] contextIn = new ushort[textLen * 4096];
            for (int i = 0; i < contextIn.Length; i++) contextIn[i] = MossImageDitPlan.FloatToBf16(MathF.Cos(i * 0.007f) * 0.2f);
            float[] rope = MossImageEmbeddings.BuildRope4DTable(h, w, textLen, headDim: 128);

            // Warmup + measure single-step latency & verify bitwise determinism (N-03)
            ushort[] out1 = ditPlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);

            MxMemStats statsBefore = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref statsBefore));

            Stopwatch stepSw = Stopwatch.StartNew();
            ushort[] out2 = ditPlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);
            stepSw.Stop();

            MxMemStats statsAfter = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref statsAfter));

            // Hot-path zero native allocations (C-09, A-22)
            Assert.Equal(statsBefore.TotalAllocCalls, statsAfter.TotalAllocCalls);

            // Bitwise determinism & finite outputs (N-03)
            Assert.Equal(out1.Length, out2.Length);
            double sumAbs = 0.0;
            for (int i = 0; i < out1.Length; i++)
            {
                Assert.Equal(out1[i], out2[i]);
                float f = MossImageDitPlan.Bf16ToFloat(out1[i]);
                Assert.True(float.IsFinite(f), $"Non-finite output at index {i}: {f}");
                sumAbs += Math.Abs(f);
            }
            Assert.True(sumAbs > 0.0, "Output tensor is identically zero.");

            double weightGiB = statsAfter.WeightPeakBytes / (1024.0 * 1024.0 * 1024.0);
            double actMiB = statsAfter.ActivationPeakBytes / (1024.0 * 1024.0);
            _output.WriteLine(
                $"42-layer DiT Plan (256x256, 288 tok): ops={ditPlan.PlanInfo.OpCount}, segments={ditPlan.PlanInfo.SegmentCount}, " +
                $"cuda_graph={ditPlan.PlanInfo.UsingCudaGraph}, compile={compileSw.Elapsed.TotalMilliseconds:F1} ms, " +
                $"step={stepSw.Elapsed.TotalMilliseconds:F2} ms, weight_peak={weightGiB:F2} GiB, act_peak={actMiB:F1} MiB, " +
                $"mean_abs={sumAbs / out1.Length:F4}");

            // Also benchmark S1 target resolution: 1024x1024 (64x64 latent = 4096 img + 32 text = 4128 tokens)
            ditPlan.Dispose();
            const int h1024 = 64, w1024 = 64, t1024 = 32;
            Stopwatch c1024 = Stopwatch.StartNew();
            using MossImageDitPlan plan1024 = MossImageDitPlan.Compile(
                ctx, weights, latentHeight: h1024, latentWidth: w1024, textLength: t1024,
                skipLayers: null, enableCudaGraph: true);
            c1024.Stop();

            ushort[] lat1024 = new ushort[h1024 * w1024 * 128];
            for (int i = 0; i < lat1024.Length; i++) lat1024[i] = MossImageDitPlan.FloatToBf16(MathF.Sin(i * 0.003f) * 0.5f);
            float[] rope1024 = MossImageEmbeddings.BuildRope4DTable(h1024, w1024, t1024, headDim: 128);

            // Warmup + measure 3 steps
            _ = plan1024.RunStep(lat1024, contextIn, timestep: 500.0f, rope1024);
            Stopwatch s1024 = Stopwatch.StartNew();
            ushort[] out1024 = plan1024.RunStep(lat1024, contextIn, timestep: 500.0f, rope1024);
            s1024.Stop();

            MxMemStats st1024 = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref st1024));
            Assert.True(float.IsFinite(MossImageDitPlan.Bf16ToFloat(out1024[0])));
            _output.WriteLine(
                $"42-layer DiT Plan S1 (1024x1024, 4128 tok): cuda_graph={plan1024.PlanInfo.UsingCudaGraph}, " +
                $"compile={c1024.Elapsed.TotalMilliseconds:F1} ms, step={s1024.Elapsed.TotalMilliseconds:F2} ms, " +
                $"weight_peak={st1024.WeightPeakBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB, " +
                $"act_peak={st1024.ActivationPeakBytes / (1024.0 * 1024.0):F1} MiB");
        }
    }
}
