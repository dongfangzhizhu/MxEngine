using MxEngine.Interop;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music-V1-Flash FlashLM runner: 24-layer Qwen3.5 hybrid language model with the 2x looped
/// core (layers 8..15) and state injection (docs/model-spec/ace-music.md §3).
/// </summary>
public sealed class AceMusicFlashLm
{
    /// <summary>Weight key prefix for the language model unit.</summary>
    public const string WeightPrefix = "text_encoders.lm.";

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly HuggingFaceTokenizer _tokenizer;

    /// <summary>Creates an LM runner over the loaded <c>text_encoders.lm.*</c> weights.</summary>
    public AceMusicFlashLm(MxContextHandle ctx, ResidentWeightStore weights, HuggingFaceTokenizer tokenizer)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
    }

    /// <summary>Selective weight filter loading only the <c>text_encoders.lm.*</c> unit.</summary>
    public static bool WeightFilter(string tensorName) =>
        tensorName.StartsWith(WeightPrefix, StringComparison.Ordinal);

    /// <summary>Creates a session for the given prefix/limit/stage (compiles the prefill and decode plans).</summary>
    public FlashLmSession CreateSession(ReadOnlySpan<int> prefixIds, int limit, string stage, bool enableCudaGraph = true)
    {
        if (prefixIds.Length <= 0)
        {
            throw new ArgumentException("Prefix must contain at least one token.", nameof(prefixIds));
        }
        if (limit <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(limit), "Limit must be positive.");
        }
        int capacity = Math.Min(prefixIds.Length + limit, AceMusicConstants.MaxCapacity);
        if (prefixIds.Length >= capacity)
        {
            throw new ArgumentException("ACE Music Flash prompt exceeds the loop position table.", nameof(prefixIds));
        }
        int effectiveLimit = Math.Min(limit, capacity - prefixIds.Length);
        return new FlashLmSession(_ctx, _weights, prefixIds.Length, effectiveLimit, stage, enableCudaGraph);
    }

    /// <summary>
    /// Runs one ACE generation stage (<c>plan</c>, <c>abc</c> or <c>music</c>) starting from
    /// <paramref name="prefixIds"/> and returns the generated tokens in stage-normalized form
    /// (music: code ids in [0, 32768); plan/abc: raw LM token ids).
    /// </summary>
    public int[] GenerateStage(
        ReadOnlySpan<int> prefixIds,
        int limit,
        string stage,
        ulong seed,
        AceStageSampling? sampling = null,
        bool enableCudaGraph = true)
    {
        bool music = stage == "music";
        if (prefixIds.Length <= 0)
        {
            throw new ArgumentException("Prefix must contain at least one token.", nameof(prefixIds));
        }
        if (limit <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(limit), "Limit must be positive.");
        }
        int capacity = Math.Min(prefixIds.Length + limit, AceMusicConstants.MaxCapacity);
        if (prefixIds.Length >= capacity)
        {
            throw new ArgumentException("ACE Music Flash prompt exceeds the loop position table.", nameof(prefixIds));
        }
        limit = Math.Min(limit, capacity - prefixIds.Length);

        using FlashLmSession session = new(_ctx, _weights, prefixIds.Length, limit, stage, enableCudaGraph);
        var sampler = new AceStageSampler(stage, limit, seed, sampling ?? AceStageSampling.ForStage(stage));

        int[] generated = new int[limit];
        var history = new List<int>(limit);
        int prevToken = 0;
        bool stopped = false;

        for (int i = 0; i < limit; i++)
        {
            FlashLmStepResult step = i == 0
                ? session.Prefill(prefixIds)
                : session.Decode(prevToken, prefixIds.Length + i - 1);
            int token = sampler.SelectToken(step.Logits);
            generated[i] = token;
            prevToken = token;

            if ((i + 1) % 8 == 0 || i + 1 == limit)
            {
                for (int j = history.Count; j <= i; j++)
                {
                    int t = generated[j];
                    if (t == AceMusicConstants.StopEndOfText || t == AceMusicConstants.StopImEnd)
                    {
                        stopped = true;
                        break;
                    }
                    history.Add(music ? t - AceMusicConstants.MusicStart + 2 : t);
                    if (stage == "plan" && t == AceMusicConstants.ThinkEnd)
                    {
                        stopped = true;
                        break;
                    }
                    if (stage == "abc" && DecodeTailContainsAbcEnd(history))
                    {
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
        }

        if (!music)
        {
            return history.ToArray();
        }
        int[] codes = new int[history.Count];
        for (int i = 0; i < codes.Length; i++) codes[i] = history[i] - 2;
        return codes;
    }

    private bool DecodeTailContainsAbcEnd(List<int> history)
    {
        int start = Math.Max(0, history.Count - 8);
        int[] tail = new int[history.Count - start];
        for (int i = 0; i < tail.Length; i++) tail[i] = history[start + i];
        string text = _tokenizer.Decode(tail, skipSpecialTokens: false);
        return text.Contains("</abc>", StringComparison.Ordinal);
    }
}
