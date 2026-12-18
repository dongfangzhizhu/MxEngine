using MxEngine.Models.AceMusic;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the ACE-Music ab3 sampler and simple schedule against the official
/// ComfyUI implementation (ADR-0005, <c>tools/golden/ace/sampler.npz</c> + <c>sampler.json</c>).
/// </summary>
public sealed class AceSamplerGoldenTests
{
    private readonly ITestOutputHelper _output;
    public AceSamplerGoldenTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Ab3Sampler_MatchesComfyGolden()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        using var npz = new NpzReader(Path.Combine(goldenDir, "sampler.npz"));
        float[] sigmas = npz.GetFloat32("sigmas");
        float[] noise = npz.GetFloat32("noise");
        float[] expected = npz.GetFloat32("samples");

        float[] simple = AceAb3Sampler.SimpleSigmas(4);
        Assert.Equal(sigmas.Length, simple.Length);
        for (int i = 0; i < sigmas.Length; i++) Assert.Equal(sigmas[i], simple[i]);

        // Stub model backed by the golden eval records: each call must match an eval input/timestep.
        int evalCount = 5;
        var evalInputs = new float[evalCount][];
        var evalOutputs = new float[evalCount][];
        var evalT = new float[evalCount];
        for (int i = 0; i < evalCount; i++)
        {
            evalInputs[i] = npz.GetFloat32($"eval_{i}_input");
            evalOutputs[i] = npz.GetFloat32($"eval_{i}_output");
            evalT[i] = npz.GetFloat32($"eval_{i}_timestep")[0];
        }
        int nextEval = 0;
        float[] Model(float[] x, float t)
        {
            Assert.True(nextEval < evalCount, "Sampler requested more model evaluations than the golden records.");
            int i = nextEval++;
            Assert.Equal(evalT[i], t);
            double maxDiff = 0;
            for (int k = 0; k < x.Length; k++) maxDiff = Math.Max(maxDiff, Math.Abs(x[k] - evalInputs[i][k]));
            _output.WriteLine($"eval {i}: t={t}, input max|d|={maxDiff:E3}");
            Assert.True(maxDiff < 1e-5, $"eval {i} input mismatch (max {maxDiff})");
            return evalOutputs[i];
        }

        float[] actual = AceAb3Sampler.Sample(noise, simple, Model);
        Assert.Equal(evalCount, nextEval);
        Assert.Equal(expected.Length, actual.Length);
        double max = 0, sum = 0;
        for (int k = 0; k < expected.Length; k++)
        {
            double d = Math.Abs(expected[k] - actual[k]);
            if (d > max) max = d;
            sum += d;
        }
        _output.WriteLine($"samples max|d|={max:E3} mean|d|={sum / expected.Length:E3}");
        Assert.True(max < 1e-4 && sum / expected.Length < 1e-5, $"ab3 samples mismatch: max {max}");
    }

    [Fact]
    public void TorchGaussianNoise_MatchesGoldenNoise()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string noisePath = Path.Combine(repo!, "tools", "golden", "ace", "noise.npz");
        using var npz = new NpzReader(noisePath);
        float[] expected = npz.GetFloat32("noise");
        Assert.Equal(128 * 25, expected.Length);

        float[] actual = AceTorchRng.Randn(expected.Length, 42UL);
        double max = 0, sum = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs(expected[i] - actual[i]);
            if (d > max) max = d;
            sum += d;
        }
        _output.WriteLine($"torch noise max|d|={max:E3} mean|d|={sum / expected.Length:E3}");
        Assert.True(max < 1e-5, $"torch randn mismatch: max {max}");

        // Small tensors (< 16 elements) use torch's serial normal_distribution<double> path.
        float[] small = AceTorchRng.Randn(5, 42UL);
        Assert.Equal(5, small.Length);
        Assert.All(small, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void SimpleSchedule_MatchesDocumentedValues()
    {
        float[] s15 = AceAb3Sampler.SimpleSigmas(15);
        Assert.Equal(16, s15.Length);
        Assert.Equal(1.0f, s15[0]);
        Assert.Equal(0.934f, s15[1]);
        Assert.Equal(0.867f, s15[2]);
        Assert.Equal(0.8f, s15[3]);
        Assert.Equal(0.067f, s15[14]);
        Assert.Equal(0.0f, s15[15]);
    }
}
