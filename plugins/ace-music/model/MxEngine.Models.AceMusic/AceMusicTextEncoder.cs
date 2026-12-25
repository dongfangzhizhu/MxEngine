using System.Globalization;

using System.Text.RegularExpressions;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// Per-stage sampling overrides for the ACE-Music text encoder (docs/model-spec/ace-music.md §3.5).
/// A null stage uses the stage default.
/// </summary>
public sealed record AceStageSamplingSet(
    AceStageSampling? Plan = null,
    AceStageSampling? Abc = null,
    AceStageSampling? Music = null)
{
    /// <summary>Resolves the effective sampling for <paramref name="stage"/>.</summary>
    public AceStageSampling Resolve(string stage) => stage switch
    {
        "plan" => Plan ?? AceStageSampling.Plan,
        "abc" => Abc ?? AceStageSampling.Abc,
        "music" => Music ?? AceStageSampling.Music,
        _ => throw new ArgumentOutOfRangeException(nameof(stage), $"Unknown ACE stage '{stage}'."),
    };
}

/// <summary>Inputs for the ACE-Music text encoder (TextEncodeAceMusicFlash / GenerateABC nodes).</summary>
public sealed record AceTextEncodeRequest
{
    /// <summary>Caption / tags text.</summary>
    public string Caption { get; init; } = "";
    /// <summary>Lyrics text.</summary>
    public string Lyrics { get; init; } = "";
    /// <summary>Optional supplied plan (YAML, with or without <c>&lt;think&gt;</c> tags); empty generates one.</summary>
    public string Plan { get; init; } = "";
    /// <summary>Target duration in seconds.</summary>
    public double Duration { get; init; } = 30.0;
    /// <summary>Random seed (mod 2^64).</summary>
    public ulong Seed { get; init; }
    /// <summary>Whether to include an ABC score in the music prompt.</summary>
    public bool UseAbc { get; init; }
    /// <summary>Optional supplied ABC score (forces <see cref="UseAbc"/> when non-whitespace).</summary>
    public string Abc { get; init; } = "";
    /// <summary>Optional per-stage sampling overrides.</summary>
    public AceStageSamplingSet Sampling { get; init; } = new();
}

/// <summary>Output of <see cref="AceMusicTextEncoder.Encode"/>.</summary>
public sealed record AceTextEncodeResult(
    ushort[] PromptHidden,
    ushort[] LyricsHidden,
    int[] AudioCodes,
    double Seconds,
    string Plan,
    string PromptText,
    string LyricText,
    int[] PromptIds,
    int[] LyricIds);

/// <summary>Output of <see cref="AceMusicTextEncoder.GenerateAbc"/>.</summary>
public sealed record AceGenerateAbcResult(string Plan, string Abc, int[] Ids);

/// <summary>
/// ACE-Music-V1-Flash text encoder: plan generation / YAML parsing, ABC score generation and
/// <c>encode_token_weights</c> (docs/model-spec/ace-music.md §3.6, §3.7). Produces the prompt and
/// lyrics hidden states (BF16, [L, 1024]) plus the generated audio code sequence.
/// </summary>
public sealed class AceMusicTextEncoder : IDisposable
{
    /// <summary>Weight prefix of the prompt encoder tower.</summary>
    public const string PromptPrefix = "text_encoders.prompt_encoder.";
    /// <summary>Weight prefix of the lyrics encoder tower.</summary>
    public const string LyricsPrefix = "text_encoders.lyrics_encoder.";
    /// <summary>Tensor name of the embedded LM tokenizer JSON.</summary>
    public const string LmTokenizerTensor = "text_encoders.ace_lm_tokenizer_json";
    /// <summary>Tensor name of the embedded DiT tokenizer JSON.</summary>
    public const string DitTokenizerTensor = "text_encoders.ace_dit_tokenizer_json";

    /// <summary>Plan stage token limit.</summary>
    public const int PlanTokenLimit = 1024;
    /// <summary>ABC stage token limit used by <c>encode_token_weights</c>.</summary>
    public const int AbcTokenLimit = 8192;
    /// <summary>Maximum prompt tokens fed to the prompt encoder.</summary>
    public const int PromptTokenLimit = 512;
    /// <summary>Maximum lyric tokens fed to the lyrics encoder.</summary>
    public const int LyricTokenLimit = 2048;

    private static readonly Regex s_durationLineRegex = new(@"(?m)^duration:.*$", RegexOptions.CultureInvariant | RegexOptions.Compiled);
    private static readonly Regex s_durationKeyRegex = new(@"(?m)^duration:", RegexOptions.CultureInvariant | RegexOptions.Compiled);
    private static readonly Regex s_planBoundaryRegex = new(@"(?m)^(keyscale|language|timesignature):|</think>", RegexOptions.CultureInvariant | RegexOptions.Compiled);
    private static readonly Regex s_abcHeaderRegex = new(@"(?m)^K:[^\n]*\n", RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly AceMusicFlashLm _lm;
    private readonly HuggingFaceTokenizer _lmTokenizer;
    private readonly HuggingFaceTokenizer _ditTokenizer;
    private readonly bool _enableCudaGraph;
    private AceQwen35Encoder? _promptEncoder;
    private AceQwen35Encoder? _lyricsEncoder;
    private bool _disposed;

    /// <summary>
    /// Creates a text encoder over loaded ACE-Music weights. The LM tower weights
    /// (<c>text_encoders.lm.*</c>) are required; the prompt/lyrics towers are resolved on first use.
    /// </summary>
    public AceMusicTextEncoder(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        AceMusicFlashLm lm,
        HuggingFaceTokenizer lmTokenizer,
        HuggingFaceTokenizer ditTokenizer,
        bool enableCudaGraph = true)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _lm = lm ?? throw new ArgumentNullException(nameof(lm));
        _lmTokenizer = lmTokenizer ?? throw new ArgumentNullException(nameof(lmTokenizer));
        _ditTokenizer = ditTokenizer ?? throw new ArgumentNullException(nameof(ditTokenizer));
        _enableCudaGraph = enableCudaGraph;
    }

    /// <summary>Loads both embedded tokenizers from a checkpoint file.</summary>
    public static (HuggingFaceTokenizer Lm, HuggingFaceTokenizer Dit) LoadTokenizers(string checkpointPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        HuggingFaceTokenizer lm = HuggingFaceTokenizer.FromJsonBytes(SafeTensorsReader.ReadTensorBytes(checkpointPath, LmTokenizerTensor));
        HuggingFaceTokenizer dit = HuggingFaceTokenizer.FromJsonBytes(SafeTensorsReader.ReadTensorBytes(checkpointPath, DitTokenizerTensor));
        return (lm, dit);
    }

    /// <summary>Weight filter covering every unit used by this encoder (LM + prompt + lyrics towers).</summary>
    public static bool WeightFilter(string tensorName) =>
        tensorName.StartsWith(AceMusicFlashLm.WeightPrefix, StringComparison.Ordinal) ||
        tensorName.StartsWith(PromptPrefix, StringComparison.Ordinal) ||
        tensorName.StartsWith(LyricsPrefix, StringComparison.Ordinal);

    /// <summary>Resolves (and generates if needed) the plan, returning the final <c>&lt;think&gt;</c>-wrapped text and parsed mapping.</summary>
    public (string Plan, Dictionary<string, object?> Meta) ResolvePlan(AceTextEncodeRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        string chat = BuildChat(request);
        string durationLine = AceChatTemplate.FormatDurationLine(request.Duration);
        string supplied = request.Plan.Trim();
        if (supplied.Length > 0)
        {
            string body = RemoveSuffix(RemovePrefix(supplied, "<think>"), "</think>").Trim();
            body = s_durationKeyRegex.IsMatch(body)
                ? s_durationLineRegex.Replace(body, durationLine)
                : body + "\n" + durationLine;
            string plan = "<think>\n" + body + "\n</think>";
            return (plan, ParsePlan(plan));
        }

        int[] chatIds = _lmTokenizer.Encode(chat);
        AceStageSampling planSampling = request.Sampling.Resolve("plan");
        Exception? lastError = null;
        for (int attempt = 0; attempt < 5; attempt++)
        {
            ulong seed = unchecked(request.Seed + (ulong)attempt * 1_000_003UL);
            int[] generated = _lm.GenerateStage(chatIds, PlanTokenLimit, "plan", seed, planSampling, _enableCudaGraph);
            string plan = _lmTokenizer.Decode(generated, skipSpecialTokens: false);
            Match field = s_durationLineRegex.Match(plan);
            if (plan.EndsWith("</think>", StringComparison.Ordinal) && (!field.Success || !string.Equals(field.Value, durationLine, StringComparison.Ordinal)))
            {
                Match boundary = field.Success ? field : s_planBoundaryRegex.Match(plan);
                if (boundary.Success)
                {
                    string partial = plan[..boundary.Index] + durationLine + "\n";
                    int[] partialIds = _lmTokenizer.Encode(chat + partial);
                    int[] second = _lm.GenerateStage(partialIds, PlanTokenLimit, "plan", seed, planSampling, _enableCudaGraph);
                    plan = partial + _lmTokenizer.Decode(second, skipSpecialTokens: false);
                }
            }
            try
            {
                if (!plan.EndsWith("</think>", StringComparison.Ordinal))
                {
                    throw new FormatException("ACE Music Flash did not finish the plan.");
                }
                Dictionary<string, object?> meta = ParsePlan(plan);
                return (plan, meta);
            }
            catch (FormatException ex)
            {
                // Keep the rejected text in the error: generated plans are model output, so a
                // diagnosis without the exact YAML is not actionable (AGENTS.md C-18).
                string sample = plan.Length > 1200 ? plan[..1200] + "..." : plan;
                string escaped = sample.Replace("\n", "\\n", StringComparison.Ordinal);
                lastError = new FormatException(
                    $"ACE Music Flash plan attempt {attempt + 1} rejected: {ex.Message} Plan: {escaped}", ex);
                if (attempt == 4) throw lastError;
            }
        }
        throw new FormatException("ACE Music Flash failed to generate a valid plan.", lastError);
    }

    /// <summary>
    /// Runs the GenerateABC flow (plan + ABC score) and returns the LM token ids plus the decoded
    /// plan and ABC strings, mirroring the <c>AceMusicFlashGenerateABC</c> node output.
    /// </summary>
    public AceGenerateAbcResult GenerateAbc(AceTextEncodeRequest request, int maxAbcTokens = AbcTokenLimit)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxAbcTokens);
        ObjectDisposedException.ThrowIf(_disposed, this);

        (string plan, _) = ResolvePlan(request);
        string chat = BuildChat(request);
        string score = GenerateAbcScore(chat, plan, maxAbcTokens, request.Sampling.Resolve("abc"), request.Seed);
        int[] ids = _lmTokenizer.Encode(plan + "\n<abc>\n" + score + "</abc>");
        string text = _lmTokenizer.Decode(ids, skipSpecialTokens: false);
        int split = text.IndexOf("</think>\n<abc>\n", StringComparison.Ordinal);
        if (split < 0)
        {
            throw new InvalidOperationException("Generated ABC token sequence does not contain the expected plan/abc delimiter.");
        }
        string planPart = text[..split];
        string abcPart = text[(split + "</think>\n<abc>\n".Length)..];
        string outPlan = RemovePrefix(planPart, "<think>").Trim();
        string outAbc = RemoveSuffix(abcPart, "</abc>");
        return new AceGenerateAbcResult(outPlan, outAbc, ids);
    }

    /// <summary>
    /// Runs <c>encode_token_weights</c> (docs/model-spec/ace-music.md §3.7): resolves the plan,
    /// optionally generates ABC, generates the music audio codes and encodes the prompt/lyrics text.
    /// </summary>
    public AceTextEncodeResult Encode(AceTextEncodeRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        (string plan, Dictionary<string, object?> meta) = ResolvePlan(request);
        string chat = BuildChat(request);
        string prefix = chat + plan;
        bool effectiveUseAbc = request.UseAbc || !string.IsNullOrWhiteSpace(request.Abc);
        if (effectiveUseAbc)
        {
            string score = request.Abc;
            if (score.Trim().Length == 0)
            {
                score = GenerateAbcScore(chat, plan, AbcTokenLimit, request.Sampling.Resolve("abc"), request.Seed);
            }
            if (score.Length > 0)
            {
                prefix += "\n<abc>\n" + score + "</abc>";
            }
            else
            {
                prefix = prefix.Replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>", StringComparison.Ordinal);
            }
        }

        double framesFloor = Math.Floor(request.Duration * AceMusicConstants.FramesPerSecond);
        int limit = framesFloor >= int.MaxValue ? int.MaxValue : Math.Max(1, (int)framesFloor);
        int[] codes = _lm.GenerateStage(
            _lmTokenizer.Encode(prefix + "\n\n"),
            limit,
            "music",
            unchecked(request.Seed + 1UL),
            request.Sampling.Resolve("music"),
            _enableCudaGraph);
        if (codes.Length == 0)
        {
            throw new InvalidOperationException("ACE Music Flash ended the music sequence before producing audio codes.");
        }
        double seconds = codes.Length / (double)AceMusicConstants.FramesPerSecond;

        string words = AceChatTemplate.ReplaceBracketedWithSpace(request.Lyrics).Trim();
        string language = words.Length > 0
            ? AceYaml.PyStr(meta.TryGetValue("language", out object? lang) ? lang : null).Split(',')[0].Trim()
            : "zxx";
        if (words.Length > 0 && IsUnknownLanguage(language))
        {
            language = "en";
        }

        string caption = request.Caption;
        if (meta.TryGetValue("caption", out object? cap) && cap is string capStr)
        {
            string lowered = capStr.Trim().ToLowerInvariant();
            if (lowered.Length > 0 && lowered != "n/a" && lowered != "none" && lowered != "null")
            {
                caption = capStr;
            }
        }

        string rawMeter = PyOrDefault(meta, "timesignature", "N/A");
        string meter = rawMeter.Replace("time signature", "", StringComparison.Ordinal).Trim();
        string bpm = PyOrDefault(meta, "bpm", "N/A");
        string keyscale = PyOrDefault(meta, "keyscale", "N/A");

        string promptText =
            "# Instruction\n" + AceMusicConstants.Instruction + "\n\n# Caption\n" + caption +
            "\n\n# Metas\n- bpm: " + bpm +
            "\n- timesignature: " + meter +
            "\n- keyscale: " + keyscale +
            "\n- duration: " + ((long)Math.Ceiling(request.Duration)).ToString(CultureInfo.InvariantCulture) + " seconds\n" +
            "<|endoftext|>\n";
        string lyricText = "# Languages\n" + language + "\n\n# Lyric\n" + request.Lyrics + "<|endoftext|>\n";

        int[] promptIds = Take(_ditTokenizer.Encode(promptText), PromptTokenLimit);
        int[] lyricIds = Take(_ditTokenizer.Encode(lyricText), LyricTokenLimit);
        EnsureTowers();
        ushort[] promptHidden = _promptEncoder!.Encode(promptIds);
        ushort[] lyricHidden = _lyricsEncoder!.Encode(lyricIds);
        return new AceTextEncodeResult(
            promptHidden, lyricHidden, codes, seconds, plan, promptText, lyricText, promptIds, lyricIds);
    }

    /// <summary>
    /// Tokenizes and encodes a single prompt text with the DiT tokenizer and prompt tower
    /// (no plan/ABC/music generation). Used by the <c>ITextEncoderHandle.Encode</c> bridge.
    /// </summary>
    public (ushort[] Hidden, int Length) EncodePrompt(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ObjectDisposedException.ThrowIf(_disposed, this);
        int[] ids = Take(_ditTokenizer.Encode(prompt), PromptTokenLimit);
        if (ids.Length == 0)
        {
            throw new InvalidOperationException("Prompt tokenized to zero tokens.");
        }
        EnsureTowers();
        ushort[] hidden = _promptEncoder!.Encode(ids);
        return (hidden, ids.Length);
    }

    /// <summary>Disposes the encoder (weights remain owned by the caller).</summary>
    public void Dispose()
    {
        _disposed = true;
        _promptEncoder?.Dispose();
        _lyricsEncoder?.Dispose();
    }

    private void EnsureTowers()
    {
        _promptEncoder ??= new AceQwen35Encoder(_ctx, _weights, PromptPrefix, _enableCudaGraph);
        _lyricsEncoder ??= new AceQwen35Encoder(_ctx, _weights, LyricsPrefix, _enableCudaGraph);
    }

    private static string BuildChat(AceTextEncodeRequest request)
    {
        bool effectiveUseAbc = request.UseAbc || !string.IsNullOrWhiteSpace(request.Abc);
        return AceChatTemplate.BuildChat(request.Caption, request.Lyrics, effectiveUseAbc);
    }

    private string GenerateAbcScore(string chat, string plan, int limit, AceStageSampling sampling, ulong seed)
    {
        int[] ids = _lm.GenerateStage(
            _lmTokenizer.Encode(chat + plan + "\n<abc>\n"),
            limit,
            "abc",
            seed,
            sampling,
            _enableCudaGraph);
        string score = _lmTokenizer.Decode(ids, skipSpecialTokens: false);
        int end = score.IndexOf("</abc>", StringComparison.Ordinal);
        if (end >= 0)
        {
            return score[..end];
        }
        Match header = s_abcHeaderRegex.Match(score);
        int bar = score.LastIndexOf('|');
        if (header.Success && bar >= header.Index + header.Length)
        {
            return score[..(bar + 1)] + "\n";
        }
        return "";
    }

    private static Dictionary<string, object?> ParsePlan(string plan)
    {
        string text = RemoveSuffix(RemovePrefix(plan, "<think>"), "</think>").Trim();
        return AceYaml.ParseMapping(text);
    }

    private static string PyOrDefault(Dictionary<string, object?> meta, string key, string fallback)
    {
        if (!meta.TryGetValue(key, out object? value) || !IsTruthy(value)) return fallback;
        return AceYaml.PyStr(value);
    }

    private static bool IsTruthy(object? value) => value switch
    {
        null => false,
        bool b => b,
        string s => s.Length > 0,
        long l => l != 0,
        int i => i != 0,
        double d => d != 0.0 && !double.IsNaN(d),
        List<object?> list => list.Count > 0,
        Dictionary<string, object?> map => map.Count > 0,
        _ => true,
    };

    private static bool IsUnknownLanguage(string language) => language.ToLowerInvariant() switch
    {
        "" or "unknown" or "und" or "zxx" or "none" or "null" or "n/a" => true,
        _ => false,
    };

    private static int[] Take(int[] ids, int max) => ids.Length <= max ? ids : ids[..max];

    private static string RemovePrefix(string s, string prefix) =>
        s.StartsWith(prefix, StringComparison.Ordinal) ? s[prefix.Length..] : s;

    private static string RemoveSuffix(string s, string suffix) =>
        s.EndsWith(suffix, StringComparison.Ordinal) ? s[..^suffix.Length] : s;
}
