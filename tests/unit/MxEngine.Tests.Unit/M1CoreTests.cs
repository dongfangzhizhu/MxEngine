using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Platform;
using MxEngine.Runtime;
using MxEngine.Sampling;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class M1CoreTests
{
    [Fact]
    public void BuildTimestepSinusoid_MatchesFp64Reference()
    {
        float[] emb = MossImageEmbeddings.BuildTimestepSinusoid(500.0f, freqDim: 256);
        Assert.Equal(256, emb.Length);
        // i=0 => freq = 10000^0 = 1.0 => cos(500), sin(500)
        Assert.InRange(MathF.Abs(emb[0] - (float)Math.Cos(500.0)), 0f, 1e-6f);
        Assert.InRange(MathF.Abs(emb[128] - (float)Math.Sin(500.0)), 0f, 1e-6f);
    }

    [Fact]
    public void BuildRope4DTable_HasExpectedShapeAndUnitNormPairs()
    {
        float[] rope = MossImageEmbeddings.BuildRope4DTable(latentHeight: 4, latentWidth: 4, textLength: 10, headDim: 128);
        Assert.Equal((16 + 10) * 128, rope.Length);
        // Verify sin^2 + cos^2 == 1 for every pair
        for (int s = 0; s < 26; s++)
        {
            for (int d = 0; d < 64; d++)
            {
                float sn = rope[(s * 128) + d];
                float cs = rope[(s * 128) + 64 + d];
                Assert.InRange(MathF.Abs((sn * sn) + (cs * cs) - 1.0f), 0f, 1e-5f);
            }
        }
    }

    [Fact]
    public void FlowMatchingSd3Schedule_AppliesShift5Correctly()
    {
        var sched = new FlowMatchingSd3Schedule(shift: 5.0f);
        float[] sigmas = sched.ComputeSigmas(50);
        Assert.Equal(51, sigmas.Length);
        Assert.Equal(1.0f, sigmas[0], precision: 5);
        Assert.Equal(0.0f, sigmas[^1], precision: 6);
        // At midpoint i=25, t=0.5 => shifted = 5*0.5 / (1 + 4*0.5) = 2.5 / 3.0 = 0.8333333
        Assert.InRange(MathF.Abs(sigmas[25] - (2.5f / 3.0f)), 0f, 1e-5f);
    }

    [Fact]
    public void CfgDecoratorAndEulerSampler_PassUncondSkipLayer22AndConverge()
    {
        var capturedUncondSkips = new List<IReadOnlyList<int>>();
        var mockEval = new DelegateEvaluator(req =>
        {
            if (req.IsUnconditional)
            {
                capturedUncondSkips.Add(req.SkipLayers);
                return [0.5f, 0.5f];
            }
            return [1.0f, 2.0f];
        });

        var cfg = new CfgEvaluatorDecorator(mockEval, guidanceScale: 3.0f, uncondSkipLayers: [22]);
        float[] sigmas = [1.0f, 0.5f, 0.0f];
        var state = new SamplerState();
        float[] finalLatent = EulerFlowSampler.Sample([2.0f, 4.0f], sigmas, cfg, state);

        // Guided velocity = uncond + 3*(cond - uncond) = [0.5 + 1.5, 0.5 + 4.5] = [2.0, 5.0]
        // Total dt = -1.0 => final = [2.0 - 2.0, 4.0 - 5.0] = [0.0, -1.0]
        Assert.Equal(2, capturedUncondSkips.Count);
        Assert.Equal([22], capturedUncondSkips[0]);
        Assert.InRange(MathF.Abs(finalLatent[0] - 0.0f), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(finalLatent[1] - (-1.0f)), 0f, 1e-5f);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void StartupSelfCheck_PassesOnRtx4090AndProducesJsonReport()
    {
        // Native library resolver is configured by Spike1And3Tests or here
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md"))) { repoRoot = dir.FullName; break; }
            dir = dir.Parent;
        }
        Assert.NotNull(repoRoot);
        string preset = PlatformServices.IsWindows ? "win-release" : "linux-release";
        string libPath = Path.Combine(repoRoot!, "native", "build", preset, PlatformServices.GetNativeLibraryFileName("mxengine_native"));
        try { MxNativeMethods.SetNativeLibrarySearchPath(libPath); } catch (InvalidOperationException) { /* already set */ }

        SelfCheckReport report = StartupSelfCheck.Run(deviceIndex: 0);
        Assert.True(report.Passed, $"Self-check failed: {string.Join("; ", report.Failures)}");
        Assert.True(report.GemmSelfTestPassed);
        Assert.Contains("4090", report.DeviceName, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("\"passed\": true", report.ToJson(), StringComparison.Ordinal);
    }

    private sealed class DelegateEvaluator(Func<ModelEvalRequest, float[]> fn) : IModelEvaluator
    {
        public float[] Evaluate(ModelEvalRequest request) => fn(request);
    }
}
