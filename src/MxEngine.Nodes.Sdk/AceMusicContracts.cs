namespace MxEngine.Nodes.Sdk;

/// <summary>Port types used by the ACE-Music workflow (A-48: extensible port types).</summary>
public static class AceMusicPortTypes
{
    /// <summary>ComfyUI <c>CLIP</c> port (the combined checkpoint's text-encoder bundle).</summary>
    public const string Clip = "CLIP";
}

/// <summary>Well-known conditioning metadata / extra-tensor keys produced by ACE-Music text encoding.</summary>
public static class AceMusicContractKeys
{
    /// <summary>BF16 lyrics hidden states (<c>[lyricTokens, 1024]</c>) in <see cref="ConditioningPayload.ExtraTensors"/>.</summary>
    public const string LyricsHidden = "lyrics_hidden";
    /// <summary>Generated music token ids (<c>int[]</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string AudioCodes = "audio_codes";
    /// <summary>Real generated duration in seconds (<c>double</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
    public const string Seconds = "seconds";
    /// <summary>Resolved plan text (<c>string</c>) in <see cref="ConditioningPayload.Metadata"/>.</summary>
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

/// <summary>
/// Capability for a combined checkpoint that bundles DiT + text encoders + audio VAE in one safetensors
/// file (ComfyUI <c>CheckpointLoaderSimple</c>).
/// </summary>
public interface IAceMusicCheckpointHandle
{
    /// <summary>Gets the checkpoint fingerprint.</summary>
    string Fingerprint { get; }

    /// <summary>Gets the bundled diffusion model handle.</summary>
    IModelHandle Model { get; }

    /// <summary>Gets the bundled text-encoder bundle handle.</summary>
    ITextEncoderHandle Clip { get; }

    /// <summary>Gets the bundled audio VAE handle.</summary>
    IVaeHandle Vae { get; }
}

/// <summary>Host loader contract for combined ACE-Music checkpoints.</summary>
public interface IAceMusicCheckpointLoader
{
    /// <summary>Loads a combined checkpoint and exposes its three sub-handles.</summary>
    IAceMusicCheckpointHandle LoadCheckpoint(string checkpointPath);
}

/// <summary>Sampling parameters for the autoregressive ABC/YAML-plan generator.</summary>
public sealed record AceMusicScoreRequest(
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

/// <summary>Host service for the autoregressive "Generate ABC" node.</summary>
public interface IAceMusicLlmService
{
    /// <summary>Generates an ABC score and a YAML plan from caption + lyrics.</summary>
    (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, AceMusicScoreRequest request);
}

/// <summary>Request parameters for <see cref="IAceMusicConditioningService.Encode"/>.</summary>
public sealed record AceMusicConditioningRequest(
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

/// <summary>Host service that turns caption + lyrics + ABC + plan into ACE-Music conditioning and real duration.</summary>
public interface IAceMusicConditioningService
{
    /// <summary>Encodes the ACE-Music conditioning and returns the real generated duration in seconds.</summary>
    (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, AceMusicConditioningRequest request);
}

/// <summary>Host sampler contract for ACE-Music's <c>KSampler</c> (sampler <c>ab3</c>, scheduler <c>simple</c>).</summary>
public interface IAceMusicSamplerService
{
    /// <summary>Runs the ACE-Music denoising loop.</summary>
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

/// <summary>Capability for an audio VAE that decodes an audio latent into a waveform.</summary>
public interface IAceMusicAudioVaeHandle
{
    /// <summary>Decodes an audio latent into an <see cref="AudioPayload"/>.</summary>
    AudioPayload DecodeAudio(LatentPayload latent);
}
