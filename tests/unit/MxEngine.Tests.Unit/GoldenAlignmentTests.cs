using System.Text.Json;
using MxEngine.Models.MossImage;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden fixture alignment tests verifying exact numerical parity against
/// Apache-2.0 OpenMOSS/MOSS-Image reference outputs (AGENTS.md §7, C-01, C-13).
/// </summary>
public sealed class GoldenAlignmentTests
{
    private readonly ITestOutputHelper _output;

    public GoldenAlignmentTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void MossImageMath_MatchesOpenMossGoldenFixtureWithinStrictTolerance()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md"))) { repoRoot = dir.FullName; break; }
            dir = dir.Parent;
        }
        Assert.NotNull(repoRoot);

        string goldenPath = Path.Combine(repoRoot!, "tests", "golden", "moss_image_math_golden.json");
        Assert.True(File.Exists(goldenPath), $"Golden fixture missing at {goldenPath}");

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(goldenPath));
        JsonElement root = doc.RootElement;
        Assert.Equal(1, root.GetProperty("schema_version").GetInt32());

        // 1. 4D RoPE table alignment
        JsonElement ropeEl = root.GetProperty("rope_4x6_t5");
        float[] refRope = ropeEl.GetProperty("values").EnumerateArray().Select(static e => e.GetSingle()).ToArray();
        float[] gotRope = MossImageEmbeddings.BuildRope4DTable(
            ropeEl.GetProperty("height").GetInt32(),
            ropeEl.GetProperty("width").GetInt32(),
            ropeEl.GetProperty("text_length").GetInt32(),
            ropeEl.GetProperty("head_dim").GetInt32());

        (double ropeCos, double ropeRelL2, double ropeMaxAbs) = Compare(refRope, gotRope);
        _output.WriteLine($"Golden 4D RoPE (4x6 + 5 txt): cos={ropeCos:F9}, rel_l2={ropeRelL2:E3}, max_abs={ropeMaxAbs:E3}");
        Assert.True(ropeCos >= 0.999999, $"RoPE cosine too low: {ropeCos}");
        Assert.True(ropeMaxAbs <= 1e-5, $"RoPE max_abs too high: {ropeMaxAbs}");

        // 2. Timestep sinusoid alignment (t=500, t=950)
        foreach (string key in new[] { "timestep_500", "timestep_950" })
        {
            JsonElement tsEl = root.GetProperty(key);
            float[] refTs = tsEl.GetProperty("values").EnumerateArray().Select(static e => e.GetSingle()).ToArray();
            float[] gotTs = MossImageEmbeddings.BuildTimestepSinusoid(
                tsEl.GetProperty("timestep").GetSingle(),
                tsEl.GetProperty("freq_dim").GetInt32());

            (double tsCos, double tsRelL2, double tsMaxAbs) = Compare(refTs, gotTs);
            _output.WriteLine($"Golden {key}: cos={tsCos:F9}, rel_l2={tsRelL2:E3}, max_abs={tsMaxAbs:E3}");
            Assert.True(tsCos >= 0.999999, $"{key} cosine too low: {tsCos}");
            Assert.True(tsMaxAbs <= 1e-5, $"{key} max_abs too high: {tsMaxAbs}");
        }
    }

    private static (double Cosine, double RelL2, double MaxAbs) Compare(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, na = 0, nb = 0, diffSq = 0, maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double a = expected[i];
            double b = actual[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            double d = Math.Abs(a - b);
            diffSq += d * d;
            if (d > maxAbs) maxAbs = d;
        }
        double cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb));
        double relL2 = Math.Sqrt(diffSq) / Math.Sqrt(na);
        return (cos, relL2, maxAbs);
    }
}
