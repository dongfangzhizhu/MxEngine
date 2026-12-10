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
public sealed class Qwen35TextEncoderRealWeightTests
{
    private readonly ITestOutputHelper _output;

    public Qwen35TextEncoderRealWeightTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void RealQwen35_9B_W4A8_LoadsLanguageModelOnlyCompilesCudaGraphAndRunsDeterministically()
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
            "ComfyUI_MOSS-Image-V3", "ComfyUI", "models", "text_encoders",
            "qwen3.5_9b_w4a8_gptq.safetensors"));
        if (!File.Exists(checkpointPath))
        {
            _output.WriteLine($"Skipping real-weight Qwen3.5 test: checkpoint not present at {checkpointPath}");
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
            VramBudgetBytes = 16UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            Stopwatch loadSw = Stopwatch.StartNew();
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpointPath, tensorFilter: Qwen35TextEncoderPlan.LanguageModelOnlyFilter);
            loadSw.Stop();

            double uploadedGiB = weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0);
            _output.WriteLine($"Loaded Qwen3.5-9B W4A8 language_model ({uploadedGiB:F2} GiB) in {loadSw.Elapsed.TotalSeconds:F2} s ({uploadedGiB / loadSw.Elapsed.TotalSeconds:F2} GiB/s)");
            Assert.True(uploadedGiB < 6.5, $"Expected selective language_model weights < 6.5 GiB, got {uploadedGiB:F2} GiB");

            const int seqLen = 64;
            Stopwatch compileSw = Stopwatch.StartNew();
            using Qwen35TextEncoderPlan enc = Qwen35TextEncoderPlan.Compile(ctx, weights, seqLen, enableCudaGraph: true);
            compileSw.Stop();

            Assert.Equal(1u, enc.PlanInfo.UsingCudaGraph);
            Assert.Equal(34u, enc.PlanInfo.SegmentCount); // seg 0 (embed) + 32 layers + seg 33 (final norm)

            int[] tokens = new int[seqLen];
            tokens[0] = 151644; // <|im_start|>
            for (int i = 1; i < seqLen; i++) tokens[i] = 100 + i * 7;

            ushort[] out1 = new ushort[seqLen * Qwen35TextEncoderPlan.HiddenDim];
            ushort[] out2 = new ushort[seqLen * Qwen35TextEncoderPlan.HiddenDim];

            // Warmup
            enc.Encode(tokens, out1);

            MxMemStats statsBefore = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref statsBefore));

            Stopwatch runSw = Stopwatch.StartNew();
            enc.Encode(tokens, out2);
            runSw.Stop();

            MxMemStats statsAfter = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref statsAfter));

            // C-09: zero allocations on hot path
            Assert.Equal(statsBefore.TotalAllocCalls, statsAfter.TotalAllocCalls);

            // N-03: bitwise determinism
            Assert.Equal(out1, out2);

            // Finite + non-degenerate hidden states
            int nonZero = 0;
            double sumSq = 0.0;
            for (int i = 0; i < out2.Length; i++)
            {
                float v = BitConverter.Int32BitsToSingle(out2[i] << 16);
                Assert.True(float.IsFinite(v), $"Non-finite output at index {i}: {v}");
                if (v != 0.0f) nonZero++;
                sumSq += (double)v * v;
            }
            double rms = Math.Sqrt(sumSq / out2.Length);
            _output.WriteLine(
                $"Qwen3.5-9B W4A8 (seq={seqLen}): ops={enc.PlanInfo.OpCount}, segs={enc.PlanInfo.SegmentCount}, " +
                $"cuda_graph={enc.PlanInfo.UsingCudaGraph}, compile={compileSw.Elapsed.TotalMilliseconds:F1} ms, " +
                $"encode={runSw.Elapsed.TotalMilliseconds:F2} ms, act_peak={statsAfter.ActivationPeakBytes / (1024.0 * 1024.0):F1} MiB, " +
                $"rms={rms:F4}, nonZero={nonZero}/{out2.Length}");
            Assert.True(nonZero > out2.Length / 2, $"Expected >50% non-zero elements, got {nonZero}/{out2.Length}");
            Assert.True(rms > 0.01 && rms < 1000.0, $"Unexpected RMS magnitude: {rms}");
        }
    }
}
