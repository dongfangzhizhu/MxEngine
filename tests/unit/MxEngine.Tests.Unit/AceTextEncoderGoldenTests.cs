using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the ACE-Music text encoder flow (<c>_plan</c> + <c>generate</c> +
/// <c>encode_token_weights</c>) against <c>tools/golden/ace/conditioning.npz</c>.
/// </summary>
[Collection("GpuSerial")]
public sealed class AceTextEncoderGoldenTests
{
    private readonly ITestOutputHelper _output;

    public AceTextEncoderGoldenTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void TextEncode_MatchesComfyGolden()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        using JsonDocument cond = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "conditioning.json")));
        string caption = cond.RootElement.GetProperty("caption").GetString()!;
        string lyrics = cond.RootElement.GetProperty("lyrics").GetString()!;
        string plan = cond.RootElement.GetProperty("plan").GetString()!;
        double duration = cond.RootElement.GetProperty("duration").GetDouble();
        ulong seed = cond.RootElement.GetProperty("seed").GetUInt64();

        using var npz = new NpzReader(Path.Combine(goldenDir, "conditioning.npz"));
        float[] expPrompt = npz.GetFloat32("prompt_hidden");
        float[] expLyric = npz.GetFloat32("lyrics_hidden");
        long[] expCodes64 = npz.GetInt64("audio_codes");
        int[] expLyricIds = npz.GetInt32("lyric_ids");
        float[] oracleLogits = npz.GetFloat32("music_logits");
        int steps = expCodes64.Length;
        int logitCount = oracleLogits.Length / steps;
        var expCodes = new int[steps];
        for (int i = 0; i < steps; i++) expCodes[i] = (int)expCodes64[i];

        (HuggingFaceTokenizer lmTok, HuggingFaceTokenizer ditTok) = AceMusicTextEncoder.LoadTokenizers(checkpoint);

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
            Stopwatch sw = Stopwatch.StartNew();
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint, tensorFilter: AceMusicTextEncoder.WeightFilter);
            sw.Stop();
            _output.WriteLine(
                $"Loaded ACE text encoder weights {weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB in {sw.Elapsed.TotalSeconds:F1}s");

            var lm = new AceMusicFlashLm(ctx, weights, lmTok);
            using var encoder = new AceMusicTextEncoder(ctx, weights, lm, lmTok, ditTok, enableCudaGraph: true);

            // Greedy music stage matches the golden fixture (temperature = 0, penalty retained).
            var request = new AceTextEncodeRequest
            {
                Caption = caption,
                Lyrics = lyrics,
                Plan = plan,
                Duration = duration,
                Seed = seed,
                UseAbc = false,
                Sampling = new AceStageSamplingSet(Music: AceStageSampling.Music with { Temperature = 0.0f }),
            };

            sw.Restart();
            AceTextEncodeResult result = encoder.Encode(request);
            sw.Stop();
            _output.WriteLine($"TextEncode flow: {sw.Elapsed.TotalSeconds:F2}s");

            Assert.Equal(plan, result.Plan);
            const string expectedPromptText =
                "# Instruction\n" + AceMusicConstants.Instruction + "\n\n# Caption\n" +
                "A bright Japanese anime opening theme\n\n# Metas\n- bpm: 172\n- timesignature: 4/4\n" +
                "- keyscale: A major\n- duration: 1 seconds\n<|endoftext|>\n";
            const string expectedLyricText =
                "# Languages\nen\n\n# Lyric\n[Verse 1]\nla la la\n\n[Chorus]\nna na na<|endoftext|>\n";
            Assert.Equal(expectedPromptText, result.PromptText);
            Assert.Equal(expectedLyricText, result.LyricText);
            Assert.Equal(62, result.PromptIds.Length);
            Assert.Equal(expLyricIds, result.LyricIds);
            Assert.Equal(expCodes.Length, result.AudioCodes.Length);
            Assert.Equal(expCodes.Length / 25.0, result.Seconds, 12);
            Assert.Equal(expPrompt.Length, result.PromptHidden.Length);
            Assert.Equal(expLyric.Length, result.LyricsHidden.Length);

            CompareHidden("prompt", expPrompt, result.PromptHidden, maxTol: 3.0, meanTol: 0.2);
            CompareHidden("lyrics", expLyric, result.LyricsHidden, maxTol: 3.0, meanTol: 0.2);

            // The greedy music trajectory is only reproducible while the top-1/top-2 logit margin
            // exceeds the BF16 accumulation noise (~1 ULP). Assert the matching prefix, and require
            // any divergence to occur at a genuine near-tie of the official logits.
            int mismatch = 0;
            while (mismatch < steps && result.AudioCodes[mismatch] == expCodes[mismatch]) mismatch++;
            _output.WriteLine(
                $"music codes match prefix: {mismatch}/{steps}; expected=[{string.Join(",", expCodes)}] actual=[{string.Join(",", result.AudioCodes)}]");
            Assert.True(mismatch >= 16, $"music codes diverged too early at step {mismatch}");
            if (mismatch < steps)
            {
                int baseIdx = mismatch * logitCount;
                int expRow = expCodes[mismatch] + 2;
                int actRow = result.AudioCodes[mismatch] + 2;
                double delta = Math.Abs(oracleLogits[baseIdx + expRow] - oracleLogits[baseIdx + actRow]);
                float top1 = float.NegativeInfinity, top2 = float.NegativeInfinity;
                for (int j = 0; j < logitCount; j++)
                {
                    float v = oracleLogits[baseIdx + j];
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) top2 = v;
                }
                _output.WriteLine(
                    $"first divergence at step {mismatch}: expected {expCodes[mismatch]}, actual {result.AudioCodes[mismatch]}, " +
                    $"oracle logit delta={delta:F3}, oracle top1-top2 margin={top1 - top2:F3}");
                Assert.True(top1 - top2 <= 0.5, $"divergence at step {mismatch} is not a near-tie (margin {top1 - top2})");
                Assert.True(delta <= 0.5, $"actual token logit is far from expected at step {mismatch} (delta {delta})");
            }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void MusicDecode_LogitsMatchOracleTrajectory()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        using var npz = new NpzReader(Path.Combine(goldenDir, "conditioning.npz"));
        int[] prefixIds = npz.GetInt32("music_prefix_ids");
        float[] oracleHeads = npz.GetFloat32("music_head_input");
        float[] oracleLogits = npz.GetFloat32("music_logits");
        long[] oracleTokens64 = npz.GetInt64("music_tokens");
        int steps = oracleTokens64.Length;
        int logitCount = oracleLogits.Length / steps;
        var oracleTokens = new int[steps];
        for (int i = 0; i < steps; i++) oracleTokens[i] = (int)oracleTokens64[i];

        (HuggingFaceTokenizer lmTok, _) = AceMusicTextEncoder.LoadTokenizers(checkpoint);

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 12UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint, tensorFilter: AceMusicFlashLm.WeightFilter);
            var lm = new AceMusicFlashLm(ctx, weights, lmTok);
            using FlashLmSession session = lm.CreateSession(prefixIds, steps, "music", enableCudaGraph: true);
            var sampler = new AceStageSampler("music", steps, 43UL, AceStageSampling.Music with { Temperature = 0f });

            double worstHeadMax = 0, worstLogitMax = 0, sumLogitMean = 0;
            int mismatches = 0;
            for (int i = 0; i < steps; i++)
            {
                FlashLmStepResult step = i == 0
                    ? session.Prefill(prefixIds)
                    : session.Decode(oracleTokens[i - 1] + AceMusicConstants.MusicStart, prefixIds.Length + i - 1);

                double hmax = 0;
                int hbase = i * 2048;
                for (int j = 0; j < 2048; j++)
                {
                    double d = Math.Abs(oracleHeads[hbase + j] - step.HeadInput[j]);
                    if (d > hmax) hmax = d;
                }
                double lmax = 0, lsum = 0;
                int lbase = i * logitCount;
                for (int j = 0; j < logitCount; j++)
                {
                    double d = Math.Abs(oracleLogits[lbase + j] - step.Logits[j]);
                    if (d > lmax) lmax = d;
                    lsum += d;
                }
                double lmean = lsum / logitCount;
                worstHeadMax = Math.Max(worstHeadMax, hmax);
                worstLogitMax = Math.Max(worstLogitMax, lmax);
                sumLogitMean += lmean;

                int token = sampler.SelectToken(step.Logits) - AceMusicConstants.MusicStart;
                bool nearTie = false;
                double delta = 0;
                float margin = 0;
                if (token != oracleTokens[i])
                {
                    mismatches++;
                    if (mismatches == 1)
                    {
                        // Only the first divergence is a valid near-tie probe: afterwards the
                        // sampler's own penalty history no longer matches the oracle trajectory.
                        int expRow = oracleTokens[i] + 2;
                        int actRow = token + 2;
                        delta = Math.Abs(oracleLogits[lbase + expRow] - oracleLogits[lbase + actRow]);
                        float top1 = float.NegativeInfinity, top2 = float.NegativeInfinity;
                        for (int j = 0; j < logitCount; j++)
                        {
                            float v = oracleLogits[lbase + j];
                            if (v > top1) { top2 = top1; top1 = v; }
                            else if (v > top2) top2 = v;
                        }
                        margin = top1 - top2;
                        nearTie = margin <= 0.5 && delta <= 0.5;
                    }
                }
                _output.WriteLine(
                    $"step {i,2}: head max={hmax:F4} logits max={lmax:F4} mean={lmean:F5} " +
                    $"token={token} golden={oracleTokens[i]}{(token != oracleTokens[i] ? $" [nearTie={nearTie} margin={margin:F3} delta={delta:F3}]" : "")}");
                Assert.True(hmax < 1.0, $"step {i}: head_input max diff {hmax} too large");
                Assert.True(lmax < 1.5 && lmean < 0.25, $"step {i}: logits max {lmax} mean {lmean} too large");
                if (token != oracleTokens[i] && mismatches == 1)
                {
                    Assert.True(nearTie, $"step {i}: token mismatch is not a near-tie (margin {margin}, delta {delta})");
                }
            }
            _output.WriteLine(
                $"summary: worst head max={worstHeadMax:F4}, worst logits max={worstLogitMax:F4}, mean logit diff={sumLogitMean / steps:F5}, near-tie mismatches={mismatches}/{steps}");
        }
    }

    private void CompareHidden(string label, float[] expected, ushort[] actualBf16, double maxTol, double meanTol)
    {
        Assert.Equal(expected.Length, actualBf16.Length);
        double max = 0, sum = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float got = ConvRotPlanOps.Bf16ToFloat(actualBf16[i]);
            double d = Math.Abs(expected[i] - got);
            if (double.IsNaN(d)) { max = double.PositiveInfinity; break; }
            if (d > max) max = d;
            sum += d;
        }
        double mean = sum / expected.Length;
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={mean:E3}");
        Assert.True(max <= maxTol && mean <= meanTol, $"{label}: max {max} mean {mean} exceeds tolerance");
    }
}

/// <summary>Unit tests for the ACE-Music plan YAML subset parser (no GPU).</summary>
public sealed class AceYamlTests
{
    [Fact]
    public void ParseMapping_TypicalPlan()
    {
        const string plan =
            "caption: A bright Japanese anime opening theme\n" +
            "bpm: 172\n" +
            "timesignature: 4/4\n" +
            "keyscale: A major\n" +
            "language: en\n" +
            "duration: 1\n";
        Dictionary<string, object?> meta = AceYaml.ParseMapping(plan);
        Assert.Equal("A bright Japanese anime opening theme", meta["caption"]);
        Assert.Equal(172L, meta["bpm"]);
        Assert.Equal("4/4", meta["timesignature"]);
        Assert.Equal("A major", meta["keyscale"]);
        Assert.Equal("en", meta["language"]);
        Assert.Equal(1L, meta["duration"]);
    }

    [Fact]
    public void ParseMapping_QuotesFlowAndNulls()
    {
        const string plan =
            "---\n" +
            "caption: \"Hello: world\"\n" +
            "bpm: 128.5\n" +
            "language: [en, ja]\n" +
            "keyscale: 'C# minor'\n" +
            "empty:\n" +
            "flag: true\n" +
            "...\n";
        Dictionary<string, object?> meta = AceYaml.ParseMapping(plan);
        Assert.Equal("Hello: world", meta["caption"]);
        Assert.Equal(128.5, meta["bpm"]);
        Assert.Equal(new List<object?> { "en", "ja" }, meta["language"]);
        Assert.Equal("C# minor", meta["keyscale"]);
        Assert.Null(meta["empty"]);
        Assert.Equal(true, meta["flag"]);
    }

    [Fact]
    public void ParseMapping_FoldsWrappedCaptionLikePyYaml()
    {
        const string plan =
            "<think>\n" +
            "bpm: 103\n" +
            "caption: An explosive burst of high-energy J-pop, kicking\n" +
            "  off immediately with catchy 'la la la' vocal hooks over bright piano chords and\n" +
            "  shimmering synth arpeggios, then a final chorus.\n" +
            "duration: 1\n" +
            "keyscale: G major\n" +
            "language: zxx\n" +
            "timesignature: 4\n" +
            "</think>\n";
        string body = plan["<think>\n".Length..plan.LastIndexOf("</think>", StringComparison.Ordinal)].Trim();
        Dictionary<string, object?> meta = AceYaml.ParseMapping(body);
        Assert.Equal(103L, meta["bpm"]);
        Assert.Equal(
            "An explosive burst of high-energy J-pop, kicking off immediately with catchy " +
            "'la la la' vocal hooks over bright piano chords and shimmering synth arpeggios, " +
            "then a final chorus.",
            meta["caption"]);
        Assert.Equal(1L, meta["duration"]);
        Assert.Equal("G major", meta["keyscale"]);
        Assert.Equal("zxx", meta["language"]);
        Assert.Equal(4L, meta["timesignature"]);
    }

    [Fact]
    public void ParseMapping_RejectsNonMappingAndMalformed()
    {
        Assert.Throws<FormatException>(() => AceYaml.ParseMapping("- a\n- b\n"));
        Assert.Throws<FormatException>(() => AceYaml.ParseMapping("just a scalar"));
        Assert.Throws<FormatException>(() => AceYaml.ParseMapping(""));
    }

    [Fact]
    public void PyStr_MatchesPythonFormatting()
    {
        Assert.Equal("172", AceYaml.PyStr(172L));
        Assert.Equal("1.0", AceYaml.PyStr(1.0));
        Assert.Equal("True", AceYaml.PyStr(true));
        Assert.Equal("None", AceYaml.PyStr(null));
        Assert.Equal("['en', 'ja']", AceYaml.PyStr(new List<object?> { "en", "ja" }));
    }
}
