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
public sealed class LoraWeightPatchRealWeightTests
{
    private readonly ITestOutputHelper _output;

    public LoraWeightPatchRealWeightTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void Real8StepDmdLora_OverlaysImmutablyInCudaGraphWithoutMutatingBaseWeights()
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
        string ditPath = Path.Combine(modelsRoot, "diffusion_models", "1111_hina_MOSSImage_R4_int8-convrot.safetensors");
        string loraPath = Path.Combine(modelsRoot, "loras", "MOSS-Image-Base-8-steps-dmd.safetensors");
        if (!File.Exists(ditPath) || !File.Exists(loraPath))
        {
            _output.WriteLine("Skipping real-weight 8-step DMD LoRA test: checkpoints not present.");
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
        using (ResidentWeightStore baseWeights = ResidentWeightStore.LoadFromSafeTensors(ctx, ditPath))
        {
            const int h = 16, w = 16, textLen = 32;
            ushort[] latentIn = new ushort[h * w * 128];
            for (int i = 0; i < latentIn.Length; i++) latentIn[i] = MossImageDitPlan.FloatToBf16(MathF.Sin(i * 0.01f) * 0.5f);
            ushort[] contextIn = new ushort[textLen * 4096];
            for (int i = 0; i < contextIn.Length; i++) contextIn[i] = MossImageDitPlan.FloatToBf16(MathF.Cos(i * 0.007f) * 0.2f);
            float[] rope = MossImageEmbeddings.BuildRope4DTable(h, w, textLen, headDim: 128);

            using MossImageDitPlan basePlan = MossImageDitPlan.Compile(ctx, baseWeights, h, w, textLen, enableCudaGraph: true);
            ushort[] baseOut1 = basePlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);

            Stopwatch loadSw = Stopwatch.StartNew();
            using WeightPatch lora = WeightPatch.LoadFromSafeTensors(ctx, loraPath, strength: 1.0f);
            loadSw.Stop();

            Assert.Equal(252, lora.LayerCount); // 42 layers x 6 projections (q,k,v,o,ffn_up_gate,ffn_down)
            Assert.Equal(128, lora.MaxRank);

            Stopwatch compileSw = Stopwatch.StartNew();
            using MossImageDitPlan loraPlan = MossImageDitPlan.Compile(
                ctx, baseWeights, h, w, textLen, skipLayers: null, enableCudaGraph: true, loraPatch: lora);
            compileSw.Stop();

            Assert.Equal(1u, loraPlan.PlanInfo.UsingCudaGraph);

            // Warmup + timed replay
            ushort[] loraOut1 = loraPlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);
            Stopwatch stepSw = Stopwatch.StartNew();
            ushort[] loraOut2 = loraPlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);
            stepSw.Stop();

            // Determinism of LoRA plan (N-03)
            Assert.Equal(loraOut1, loraOut2);

            // Verify A-33: base weights were NEVER mutated
            ushort[] baseOut2 = basePlan.RunStep(latentIn, contextIn, timestep: 500.0f, rope);
            Assert.Equal(baseOut1, baseOut2);

            // Verify LoRA has a real, finite effect on output
            double diffSq = 0.0, normSq = 0.0;
            for (int i = 0; i < baseOut1.Length; i++)
            {
                float a = BitConverter.Int32BitsToSingle(baseOut1[i] << 16);
                float b = BitConverter.Int32BitsToSingle(loraOut1[i] << 16);
                Assert.True(float.IsFinite(b), $"Non-finite LoRA output at {i}: {b}");
                double d = b - a;
                diffSq += d * d;
                normSq += (double)a * a;
            }
            double relDelta = Math.Sqrt(diffSq) / Math.Sqrt(normSq);
            Assert.True(relDelta > 0.01, $"Expected measurable LoRA delta > 1%, got {relDelta:P3}");

            _output.WriteLine(
                $"8-Step DMD LoRA (rank={lora.MaxRank}, layers={lora.LayerCount}, vram={lora.TotalUploadedBytes / (1024.0 * 1024.0):F1} MiB, load={loadSw.Elapsed.TotalSeconds:F2} s): " +
                $"ops={loraPlan.PlanInfo.OpCount}, cuda_graph={loraPlan.PlanInfo.UsingCudaGraph}, compile={compileSw.Elapsed.TotalMilliseconds:F1} ms, " +
                $"step={stepSw.Elapsed.TotalMilliseconds:F2} ms, rel_delta_vs_base={relDelta:P2}");
        }
    }
}
