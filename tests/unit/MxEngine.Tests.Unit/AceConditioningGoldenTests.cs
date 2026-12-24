using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the ACE-Music prompt/lyrics encoders and DiT against the official ComfyUI
/// implementation (ADR-0005, <c>tools/golden/ace/conditioning.npz</c> + <c>dit.npz</c>).
/// </summary>
[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceConditioningGoldenTests
{
    private readonly ITestOutputHelper _output;

    public AceConditioningGoldenTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static string? ResolveCheckpoint(out string goldenDir)
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        return GpuTestSupport.ResolveAceCheckpoint();
    }

    private static MxContextHandle CreateContext()
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }

    private static Func<string, bool> TowerFilter() => name =>
        name.StartsWith("text_encoders.prompt_encoder.", StringComparison.Ordinal) ||
        name.StartsWith("text_encoders.lyrics_encoder.", StringComparison.Ordinal);

    [Fact]
    public void PromptAndLyricsEncoders_MatchComfyGolden()
    {
        string? checkpoint = ResolveCheckpoint(out string goldenDir);
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }
        using JsonDocument cond = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "conditioning.json")));
        string lyricText = cond.RootElement.GetProperty("lyric_text").GetString()!;

        HuggingFaceTokenizer ditTok = HuggingFaceTokenizer.FromJsonBytes(
            SafeTensorsReader.ReadTensorBytes(checkpoint, "text_encoders.ace_dit_tokenizer_json"));
        // The official encode_token_weights takes the caption from the parsed plan meta
        // ("A bright Japanese anime opening theme", without the trailing description) and
        // its prompt template ends at <|endoftext|> without a trailing newline.
        const string actualPromptText =
            "# Instruction\n" + AceMusicConstants.Instruction + "\n\n# Caption\n" +
            "A bright Japanese anime opening theme\n\n# Metas\n- bpm: 172\n- timesignature: 4/4\n" +
            "- keyscale: A major\n- duration: 1 seconds\n<|endoftext|>\n";
        int[] promptIds = ditTok.Encode(actualPromptText);
        int[] lyricIds = ditTok.Encode(lyricText);

        using var npz = new NpzReader(Path.Combine(goldenDir, "conditioning.npz"));
        int[] expLyricIds = npz.GetInt32("lyric_ids");
        Assert.Equal(62, promptIds.Length);
        Assert.Equal(expLyricIds, lyricIds);

        float[] expPrompt = npz.GetFloat32("prompt_hidden");
        float[] expLyric = npz.GetFloat32("lyrics_hidden");
        Assert.Equal(promptIds.Length * AceQwen35Encoder.Hidden, expPrompt.Length);
        Assert.Equal(lyricIds.Length * AceQwen35Encoder.Hidden, expLyric.Length);

        using MxContextHandle ctx = CreateContext();
        Stopwatch sw = Stopwatch.StartNew();
        using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, checkpoint, tensorFilter: TowerFilter());
        sw.Stop();
        _output.WriteLine($"Loaded ACE text towers {weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB in {sw.Elapsed.TotalSeconds:F1}s");

        using var promptEnc = new AceQwen35Encoder(ctx, weights, "text_encoders.prompt_encoder");
        using var lyricEnc = new AceQwen35Encoder(ctx, weights, "text_encoders.lyrics_encoder");

        sw.Restart();
        ushort[] promptBf16 = promptEnc.Encode(promptIds);
        sw.Stop();
        _output.WriteLine($"Prompt encode ({promptIds.Length} tokens): {sw.Elapsed.TotalMilliseconds:F1}ms");
        sw.Restart();
        ushort[] lyricBf16 = lyricEnc.Encode(lyricIds);
        sw.Stop();
        _output.WriteLine($"Lyrics encode ({lyricIds.Length} tokens): {sw.Elapsed.TotalMilliseconds:F1}ms");

        CompareHidden("prompt", expPrompt, promptBf16, maxTol: 3.0, meanTol: 0.2);
        CompareHidden("lyrics", expLyric, lyricBf16, maxTol: 3.0, meanTol: 0.2);
    }

    [Fact]
    public void DiT_PrepareAndForward_MatchComfyGolden()
    {
        string? checkpoint = ResolveCheckpoint(out string goldenDir);
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }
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

        using MxContextHandle ctx = CreateContext();
        Stopwatch sw = Stopwatch.StartNew();
        using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, checkpoint, tensorFilter: AceDiTPlan.WeightFilter);
        sw.Stop();
        _output.WriteLine($"Loaded ACE DiT weights {weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB in {sw.Elapsed.TotalSeconds:F1}s");

        sw.Restart();
        using AceDiTPlan plan = AceDiTPlan.Compile(ctx, weights, frames, promptLen, lyricLen, enableCudaGraph: true);
        sw.Stop();
        _output.WriteLine($"DiT compile: {sw.Elapsed.TotalSeconds:F2}s (seq={plan.SeqLen}, padded={plan.PaddedFrames}, audioStart={plan.AudioStart})");

        ushort[] promptBf16 = ToBf16(promptHidden);
        ushort[] lyricBf16 = ToBf16(lyricHidden);
        plan.Prepare(promptBf16, lyricBf16, codes);

        CompareBf16("text", dit.GetFloat32("text"), plan.DownloadText(), 1.0, 0.02);
        CompareBf16("fixed", dit.GetFloat32("fixed"), plan.DownloadFixed(), 1.0, 0.02);
        CompareBf16("music", dit.GetFloat32("music"), plan.DownloadMusic(), 1.0, 0.02);

        float[] xIn = dit.GetFloat32("x_in"); // [1,128,frames] channel-first
        float t = dit.GetFloat32("t")[0];
        ushort[] audioIn = plan.BuildAudioInput(xIn);
        ushort[] timeEmb = BuildTimestepEmbeddingBf16(t, 256);

        sw.Restart();
        ushort[] outBf16 = plan.Forward(audioIn, timeEmb);
        sw.Stop();
        _output.WriteLine($"DiT forward: {sw.Elapsed.TotalMilliseconds:F1}ms");
        float[] outLatent = plan.OutputToLatent(outBf16);
        CompareBf16("dit_out", dit.GetFloat32("dit_out"), outLatent, 2.0, 0.05);
    }

    private static ushort[] ToBf16(float[] values)
    {
        var r = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++) r[i] = ConvRotPlanOps.FloatToBf16(values[i]);
        return r;
    }

    private static ushort[] BuildTimestepEmbeddingBf16(float t, int dim)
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
        return ToBf16(emb);
    }

    private void CompareHidden(string label, float[] expected, ushort[] actualBf16, double maxTol, double meanTol)
    {
        Assert.Equal(expected.Length, actualBf16.Length);
        double max = 0, sum = 0;
        int exact = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float got = ConvRotPlanOps.Bf16ToFloat(actualBf16[i]);
            double d = Math.Abs(expected[i] - got);
            if (double.IsNaN(d)) { max = double.PositiveInfinity; break; }
            if (d == 0) exact++;
            if (d > max) max = d;
            sum += d;
        }
        double mean = sum / expected.Length;
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={mean:E3} exact={100.0 * exact / expected.Length:F2}%");
        int rows = expected.Length / AceQwen35Encoder.Hidden;
        _output.WriteLine($"[{label}] rows={rows} exp[0,0..4]={string.Join(",", Enumerable.Range(0, 5).Select(i => expected[i].ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))} got[0,0..4]={string.Join(",", Enumerable.Range(0, 5).Select(i => ConvRotPlanOps.Bf16ToFloat(actualBf16[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))}");
        for (int r = 0; r < Math.Min(rows, 4); r++)
        {
            double rm = 0;
            for (int c = 0; c < AceQwen35Encoder.Hidden; c++)
                rm = Math.Max(rm, Math.Abs(expected[r * AceQwen35Encoder.Hidden + c] - ConvRotPlanOps.Bf16ToFloat(actualBf16[r * AceQwen35Encoder.Hidden + c])));
            _output.WriteLine($"[{label}] row {r} max|d|={rm:E3}");
        }
        Assert.True(max <= maxTol && mean <= meanTol, $"{label}: max {max} mean {mean} exceeds tolerance");
    }

    private void CompareBf16(string label, float[] expected, ushort[] actualBf16, double maxTol, double meanTol)
    {
        Assert.Equal(expected.Length, actualBf16.Length);
        double max = 0, sum = 0;
        int exact = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float got = ConvRotPlanOps.Bf16ToFloat(actualBf16[i]);
            double d = Math.Abs(expected[i] - got);
            if (double.IsNaN(d)) { max = double.PositiveInfinity; break; }
            if (d == 0) exact++;
            if (d > max) max = d;
            sum += d;
        }
        double mean = sum / expected.Length;
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={mean:E3} exact={100.0 * exact / expected.Length:F2}%");
        Assert.True(max <= maxTol && mean <= meanTol, $"{label}: max {max} mean {mean} exceeds tolerance");
    }

    private void CompareBf16(string label, float[] expected, float[] actual, double maxTol, double meanTol)
    {
        Assert.Equal(expected.Length, actual.Length);
        double max = 0, sum = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs(expected[i] - actual[i]);
            if (double.IsNaN(d)) { max = double.PositiveInfinity; break; }
            if (d > max) max = d;
            sum += d;
        }
        double mean = sum / expected.Length;
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={mean:E3}");
        Assert.True(max <= maxTol && mean <= meanTol, $"{label}: max {max} mean {mean} exceeds tolerance");
    }
}
