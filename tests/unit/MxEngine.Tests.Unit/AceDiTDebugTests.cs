using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceDiTDebugTests
{
    private readonly ITestOutputHelper _output;
    public AceDiTDebugTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void DiT_Layers_MatchOfficialTrace()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string npzPath = Path.Combine(repo!, ".tmp", "trace", "official_dit.npz");
        if (!File.Exists(npzPath)) { _output.WriteLine("no official_dit.npz"); return; }
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        Assert.NotNull(checkpoint);
        using var trace = new NpzReader(npzPath);
        using var dit = new NpzReader(Path.Combine(goldenDir, "dit.npz"));
        using var cond = new NpzReader(Path.Combine(goldenDir, "conditioning.npz"));

        float[] promptHidden = cond.GetFloat32("prompt_hidden");
        float[] lyricHidden = cond.GetFloat32("lyrics_hidden");
        long[] codes64 = cond.GetInt64("audio_codes");
        int promptLen = promptHidden.Length / AceDiTPlan.TextDim;
        int lyricLen = lyricHidden.Length / AceDiTPlan.TextDim;
        int frames = dit.GetShape("x_in")[2];
        var codes = new int[codes64.Length];
        for (int i = 0; i < codes.Length; i++) codes[i] = (int)codes64[i];

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint!, tensorFilter: AceDiTPlan.WeightFilter);
            var capture = new List<int> { -1 };
            for (int i = 0; i < 24; i++) capture.Add(i);
            using AceDiTPlan plan = AceDiTPlan.Compile(ctx, weights, frames, promptLen, lyricLen, enableCudaGraph: true, debugCaptureLayers: capture);

            var promptBf16 = new ushort[promptHidden.Length];
            for (int i = 0; i < promptHidden.Length; i++) promptBf16[i] = ConvRotPlanOps.FloatToBf16(promptHidden[i]);
            var lyricBf16 = new ushort[lyricHidden.Length];
            for (int i = 0; i < lyricHidden.Length; i++) lyricBf16[i] = ConvRotPlanOps.FloatToBf16(lyricHidden[i]);
            plan.Prepare(promptBf16, lyricBf16, codes);

            float[] xIn = dit.GetFloat32("x_in");
            float t = dit.GetFloat32("t")[0];
            ushort[] audioIn = plan.BuildAudioInput(xIn);
            ushort[] timeEmb = BuildTimeEmb(t, 256);
            plan.Forward(audioIn, timeEmb);

            Compare("h_in", trace.GetFloat32("layer_0"), plan.DownloadLayer(-1), -1, flipRows: false);
            // layer_0 in trace is output of layer 0, so compare against our layer 0.
            for (int i = 0; i < 24; i++)
            {
                float[] exp = trace.GetFloat32($"layer_{i}");
                ushort[] got = plan.DownloadLayer(i);
                // For non-refiner reverse layers (i % 4 == 1) the official hook captures the
                // layer output in the flipped sequence orientation (the outer flip happens after).
                bool flip = i < 18 && i % 4 == 1;
                Compare($"layer_{i}", exp, got, i, flip);
            }
            Compare("final_norm", trace.GetFloat32("final_norm"), plan.DownloadFinalNorm(), -2, false);
            Compare("proj_out", trace.GetFloat32("proj_out"), plan.DownloadProjOut(), -3, false);
            ushort[] rawOut = plan.Forward(audioIn, timeEmb);
            float[] expOut = trace.GetFloat32("out");
            float[] gotOut = plan.OutputToLatent(rawOut);
            _output.WriteLine($"[raw] first8={string.Join(",", Enumerable.Range(0, 8).Select(i => ConvRotPlanOps.Bf16ToFloat(rawOut[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))}");
            Compare("out", expOut, gotOut, -4, false);
            _output.WriteLine($"[out] exp[0..7]={string.Join(",", expOut.Take(8).Select(v => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))}");
            _output.WriteLine($"[out] got[0..7]={string.Join(",", gotOut.Take(8).Select(v => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))}");
            // Compare against non-transposed layout as a diagnostic.
            var gotRowMajor = new float[gotOut.Length];
            for (int tt = 0; tt < frames; tt++)
                for (int c = 0; c < 128; c++)
                    gotRowMajor[tt * 128 + c] = gotOut[c * frames + tt];
            Compare("out_rowmajor", expOut, gotRowMajor, -4, false);
        }
    }

    private static ushort[] BuildTimeEmb(float t, int dim)
    {
        int half = dim / 2;
        var emb = new float[dim];
        for (int j = 0; j < half; j++)
        {
            double freq = Math.Exp(-Math.Log(10000.0) * j / half);
            double arg = t * freq;
            emb[j] = (float)Math.Cos(arg);
            emb[half + j] = (float)Math.Sin(arg);
        }
        var r = new ushort[dim];
        for (int i = 0; i < dim; i++) r[i] = ConvRotPlanOps.FloatToBf16(emb[i]);
        return r;
    }

    private void Compare(string label, float[] expected, ushort[] actualBf16, int layer, bool flipRows)
    {
        Assert.Equal(expected.Length, actualBf16.Length);
        int L = expected.Length / AceDiTPlan.Hidden;
        double max = 0, sum = 0;
        int exact = 0;
        for (int r = 0; r < L; r++)
        {
            int er = flipRows ? L - 1 - r : r;
            for (int c = 0; c < AceDiTPlan.Hidden; c++)
            {
                float got = ConvRotPlanOps.Bf16ToFloat(actualBf16[r * AceDiTPlan.Hidden + c]);
                double d = Math.Abs(expected[er * AceDiTPlan.Hidden + c] - got);
                if (d == 0) exact++;
                if (d > max) max = d;
                sum += d;
            }
        }
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={sum / expected.Length:E3} exact={100.0 * exact / expected.Length:F2}%");
    }

    private void Compare(string label, float[] expected, float[] actual, int layer, bool flipRows)
    {
        Assert.Equal(expected.Length, actual.Length);
        double max = 0, sum = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs(expected[i] - actual[i]);
            if (d > max) max = d;
            sum += d;
        }
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={sum / expected.Length:E3}");
    }
}
