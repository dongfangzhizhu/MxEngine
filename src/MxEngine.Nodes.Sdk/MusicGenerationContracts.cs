namespace MxEngine.Nodes.Sdk;

/// <summary>Generic port types for multimodal/music generation workflows (AGENTS.md A-48).</summary>
public static class MusicPortTypes
{
    /// <summary>ComfyUI-compatible <c>CLIP</c> port for combined text-encoder bundles.</summary>
    public const string Clip = "CLIP";
}

/// <summary>Well-known model-agnostic conditioning metadata and extra-tensor keys for music generation.</summary>
public static class MusicContractKeys
{
    /// <summary>BF16 lyrics hidden states (<c>[lyricTokens, hidden]</c>) in <see cref="ConditioningPayload.ExtraTensors"/>.</summary>
    public const string LyricsHidden = "lyrics_hidden";
    /// <summary>Generated music token ids (<c>int[]</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string AudioCodes = "audio_codes";
    /// <summary>Real generated duration in seconds (<c>double</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string Seconds = "seconds";
    /// <summary>Resolved structural plan text (<c>string</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string Plan = "plan";
    /// <summary>Prompt template text (<c>string</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string PromptText = "prompt_text";
    /// <summary>Lyric template text (<c>string</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string LyricText = "lyric_text";
    /// <summary>Prompt token count (<c>int</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string PromptTokens = "prompt_tokens";
    /// <summary>Lyric token count (<c>int</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string LyricTokens = "lyric_tokens";
}

/// <summary>Sampling parameters for autoregressive symbolic score / structural plan generation.</summary>
public sealed record MusicScoreRequest(
    string Caption,
    string Lyrics,
    float MaxDurationSeconds,
    long Seed,
    int MaxAbcTokens,
    string PlanMode,
    double PlanTemperature,
    int PlanTopK,
    double PlanTopP,
    double PlanRepetitionPenalty,
    int PlanPenaltyWindow,
    double AbcTemperature,
    int AbcTopK,
    double AbcTopP,
    double AbcRepetitionPenalty,
    int AbcPenaltyWindow,
    int LoopDepth);

/// <summary>Model-agnostic host service for autoregressive symbolic score (ABC) and plan generation.</summary>
public interface IMusicPlanLlmService
{
    /// <summary>Generates a symbolic ABC score and structural plan from caption + lyrics.</summary>
    (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, MusicScoreRequest request);
}

/// <summary>Request parameters for <see cref="IMusicConditioningService.Encode"/>.</summary>
public sealed record MusicConditioningRequest(
    string Caption,
    string Lyrics,
    float MaxDurationSeconds,
    long Seed,
    bool UseAbc,
    string PlanMode,
    string? Plan,
    string? Abc,
    double MusicTemperature,
    int MusicTopK,
    double MusicTopP,
    double MusicRepetitionPenalty,
    int MusicPenaltyWindow,
    double AbcTemperature,
    int AbcTopK,
    double AbcTopP,
    double AbcRepetitionPenalty,
    int AbcPenaltyWindow,
    int LoopDepth);

/// <summary>Model-agnostic host service that encodes caption + lyrics + score/plan into music conditioning and duration.</summary>
public interface IMusicConditioningService
{
    /// <summary>Encodes music conditioning and returns the resolved duration in seconds.</summary>
    (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, MusicConditioningRequest request);
}

/// <summary>Model-agnostic host sampler contract for multi-step audio latent diffusion samplers (e.g. AB3 / flow).</summary>
public interface IMusicAudioSamplerService
{
    /// <summary>Runs the audio latent denoising loop.</summary>
    LatentPayload Sample(
        IModelHandle model,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload latent,
        long seed,
        int steps,
        float cfg,
        string samplerName,
        string scheduler,
        float denoise,
        CancellationToken cancellationToken);
}
