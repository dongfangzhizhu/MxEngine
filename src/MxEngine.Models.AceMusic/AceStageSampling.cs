namespace MxEngine.Models.AceMusic;

/// <summary>
/// Per-stage sampling parameters <c>(top_k, top_p, temperature, penalty_window, repetition_penalty)</c>
/// matching <c>SAMPLING_DEFAULTS</c> in docs/model-spec/ace-music.md §3.5.
/// </summary>
public readonly record struct AceStageSampling(
    int TopK,
    float TopP,
    float Temperature,
    int PenaltyWindow,
    float RepetitionPenalty)
{
    /// <summary>Default sampling for the <c>plan</c> stage: (30, 0.9, 1.0, 0, 1.0).</summary>
    public static AceStageSampling Plan => new(30, 0.9f, 1.0f, 0, 1.0f);

    /// <summary>Default sampling for the <c>abc</c> stage: (30, 0.9, 0.7, 100, 1.005).</summary>
    public static AceStageSampling Abc => new(30, 0.9f, 0.7f, 100, 1.005f);

    /// <summary>Default sampling for the <c>music</c> stage: (100, 0.95, 1.0, 50, 1.2).</summary>
    public static AceStageSampling Music => new(100, 0.95f, 1.0f, 50, 1.2f);

    /// <summary>Returns the default sampling parameters for <paramref name="stage"/>.</summary>
    public static AceStageSampling ForStage(string stage) => stage switch
    {
        "plan" => Plan,
        "abc" => Abc,
        "music" => Music,
        _ => throw new ArgumentOutOfRangeException(nameof(stage), $"Unknown ACE stage '{stage}'."),
    };
}
