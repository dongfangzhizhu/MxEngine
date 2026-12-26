using MxEngine.Interop;
using MxEngine.Models.Abstractions;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music DiT handle loading the diffusion-model tensors from a combined checkpoint and caching
/// compiled plans keyed by frame, prompt and lyric lengths (ADR-0005, A-40).
/// </summary>
public sealed class AceMusicDiTHandle : IModelHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly BoundedLruCache<(int Frames, int PromptLen, int LyricLen), AceDiTPlan> _plans = new(capacity: 2);
    private readonly ModelStateMachine _state;
    private bool _disposed;

    /// <summary>Initializes the ACE-Music DiT handle and loads its tensors from the combined checkpoint.</summary>
    public AceMusicDiTHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _state = new ModelStateMachine(AceMusicModelFamily.ArchitectureIdValue);
        _state.Transition(ModelRuntimeState.Loading);
        try
        {
            _weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath, tensorFilter: AceDiTPlan.WeightFilter);
            _state.Transition(ModelRuntimeState.Ready);
        }
        catch (Exception ex)
        {
            if (_state.State == ModelRuntimeState.Loading)
            {
                _state.Fault(string.IsNullOrWhiteSpace(ex.Message) ? ex.GetType().Name : ex.Message);
            }

            _state.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public string ArchitectureId => _state.ArchitectureId;
    /// <summary>Gets the current lifetime state of the A-38 runtime state machine.</summary>
    public ModelRuntimeState RuntimeState => _state.State;
    /// <inheritdoc />
    public string Fingerprint => _weights.ModelFingerprint;

    /// <summary>Marks the A-38 runtime state machine as executing for the lifetime of the returned scope.</summary>
    public IDisposable BeginExecutionScope() => _state.BeginExecution();

    /// <summary>Gets or compiles a cached ACE-Music DiT plan for the given frame, prompt and lyric lengths.</summary>
    public AceDiTPlan GetOrCompilePlan(int frames, int promptLen, int lyricLen)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _plans.GetOrAdd((frames, promptLen, lyricLen), key =>
            AceDiTPlan.Compile(_ctx, _weights, key.Frames, key.PromptLen, key.LyricLen, enableCudaGraph: true));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plans.Dispose();
        _weights.Dispose();
        if (_state.State != ModelRuntimeState.Disposed)
        {
            if (_state.State == ModelRuntimeState.Ready)
            {
                _state.BeginUnload();
            }

            _state.Dispose();
        }
    }
}

/// <summary>ACE-Music audio VAE handle decoding audio latents into interleaved stereo PCM via cached chunked decoders.</summary>
public sealed class AceMusicAudioVaeHandle : IVaeHandle, IAudioVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly BoundedLruCache<int, AceMusicVaeDecoder> _decoders = new(capacity: 2);
    private bool _disposed;

    /// <summary>Initializes the ACE-Music audio VAE handle and loads its tensors from the combined checkpoint.</summary>
    public AceMusicAudioVaeHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath, tensorFilter: AceMusicVaeDecoder.WeightFilter);
    }

    /// <inheritdoc />
    public string Fingerprint => _weights.ModelFingerprint;

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent) =>
        throw new NotSupportedException("ACE-Music audio VAE only supports audio decoding (use IAudioVaeHandle.DecodeAudio).");

    /// <inheritdoc />
    public LatentPayload Encode(ImagePayload image) =>
        throw new NotSupportedException("ACE-Music audio VAE does not support image encoding.");

    /// <inheritdoc />
    public AudioPayload DecodeAudio(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.BatchSize != 1)
        {
            throw new NotSupportedException($"ACE-Music audio VAE decoding supports batch_size=1 only (got {latent.BatchSize}).");
        }
        if (latent.Height != 1)
        {
            throw new ArgumentException(
                $"ACE-Music audio latents use Height=1 and Width=frames (got Height={latent.Height}, Width={latent.Width}).",
                nameof(latent));
        }
        int frames = latent.Width;
        if (frames <= 0 || latent.Data.Length != AceMusicVaeDecoder.LatentChannels * frames)
        {
            throw new ArgumentException(
                $"ACE-Music audio latent shape mismatch: expected {AceMusicVaeDecoder.LatentChannels} x {frames} elements.",
                nameof(latent));
        }

        int chunkFrames = Math.Min(frames, AceMusicVaeDecoder.MaxChunkFrames);
        AceMusicVaeDecoder decoder = _decoders.GetOrAdd(chunkFrames, k =>
            AceMusicVaeDecoder.Compile(_ctx, _weights, k, enableCudaGraph: true));
        float[] planar = decoder.Decode(latent.Data, frames);
        int samples = frames * AceMusicVaeDecoder.SamplesPerFrame;
        var interleaved = new float[samples * 2];
        for (int i = 0; i < samples; i++)
        {
            interleaved[i * 2] = planar[i];
            interleaved[i * 2 + 1] = planar[samples + i];
        }
        return new AudioPayload(AceMusicVaeDecoder.SampleRate, 2, interleaved);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoders.Dispose();
        _weights.Dispose();
    }
}

/// <summary>ACE-Music text encoder handle wrapping the Flash language model, prompt/lyrics towers and tokenizers (ADR-0005).</summary>
public sealed class AceMusicClipHandle : ITextEncoderHandle, IDisposable
{
    private readonly ResidentWeightStore _weights;
    private readonly AceMusicTextEncoder _encoder;
    private bool _disposed;

    /// <summary>Initializes the ACE-Music text encoder handle, loading tokenizers and the Flash LM from the combined checkpoint.</summary>
    public AceMusicClipHandle(MxContextHandle ctx, string filePath)
    {
        _weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath, tensorFilter: AceMusicTextEncoder.WeightFilter);
        try
        {
            (HuggingFaceTokenizer lmTok, HuggingFaceTokenizer ditTok) = AceMusicTextEncoder.LoadTokenizers(filePath);
            var lm = new AceMusicFlashLm(ctx, _weights, lmTok);
            _encoder = new AceMusicTextEncoder(ctx, _weights, lm, lmTok, ditTok, enableCudaGraph: true);
        }
        catch
        {
            _weights.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public string Fingerprint => _weights.ModelFingerprint;

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        (ushort[] hidden, int len) = _encoder.EncodePrompt(prompt);
        byte[] mask = new byte[len];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(len, AceQwen35Encoder.Hidden, hidden, mask);
    }

    /// <summary>Generates an ABC score and plan from the supplied music score request via the Flash LM.</summary>
    public (string Abc, string Plan) GenerateScore(MusicScoreRequest r)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(r);
        RequireLoopDepth(r.LoopDepth);
        if (!string.Equals((r.PlanMode ?? string.Empty).Trim(), "generate", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException(
                $"GenerateABC only supports plan_mode='generate' (got '{r.PlanMode}'); supplied plans are handled by TextEncode.");
        }
        var sampling = new AceStageSamplingSet(
            Plan: new AceStageSampling(
                r.PlanTopK, (float)r.PlanTopP, (float)r.PlanTemperature, r.PlanPenaltyWindow, (float)r.PlanRepetitionPenalty),
            Abc: new AceStageSampling(
                r.AbcTopK, (float)r.AbcTopP, (float)r.AbcTemperature, r.AbcPenaltyWindow, (float)r.AbcRepetitionPenalty));
        var request = new AceTextEncodeRequest
        {
            Caption = r.Caption ?? string.Empty,
            Lyrics = r.Lyrics ?? string.Empty,
            Duration = r.MaxDurationSeconds,
            Seed = unchecked((ulong)r.Seed),
            UseAbc = false,
            Plan = string.Empty,
            Sampling = sampling,
        };
        AceGenerateAbcResult result = _encoder.GenerateAbc(request, r.MaxAbcTokens);
        return (result.Abc, result.Plan);
    }

    /// <summary>Encodes a music conditioning request into a prompt/lyrics conditioning payload and audio codes.</summary>
    public (ConditioningPayload Conditioning, float Seconds) EncodeConditioning(MusicConditioningRequest r)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(r);
        RequireLoopDepth(r.LoopDepth);

        bool useSuppliedPlan = string.Equals(
            (r.PlanMode ?? string.Empty).Trim(), "use supplied plan", StringComparison.OrdinalIgnoreCase);
        var sampling = new AceStageSamplingSet(
            Abc: new AceStageSampling(
                r.AbcTopK, (float)r.AbcTopP, (float)r.AbcTemperature, r.AbcPenaltyWindow, (float)r.AbcRepetitionPenalty),
            Music: new AceStageSampling(
                r.MusicTopK, (float)r.MusicTopP, (float)r.MusicTemperature, r.MusicPenaltyWindow, (float)r.MusicRepetitionPenalty));
        var request = new AceTextEncodeRequest
        {
            Caption = r.Caption ?? string.Empty,
            Lyrics = r.Lyrics ?? string.Empty,
            Plan = useSuppliedPlan ? (r.Plan ?? string.Empty) : string.Empty,
            Duration = r.MaxDurationSeconds,
            Seed = unchecked((ulong)r.Seed),
            UseAbc = r.UseAbc,
            Abc = r.Abc ?? string.Empty,
            Sampling = sampling,
        };
        AceTextEncodeResult result = _encoder.Encode(request);
        int promptLen = result.PromptIds.Length;
        int lyricLen = result.LyricIds.Length;
        if (result.PromptHidden.Length != promptLen * AceQwen35Encoder.Hidden ||
            result.LyricsHidden.Length != lyricLen * AceQwen35Encoder.Hidden)
        {
            throw new InvalidOperationException("ACE-Music text encoder returned unexpected hidden-state sizes.");
        }

        byte[] mask = new byte[promptLen];
        Array.Fill(mask, (byte)1);
        var metadata = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            [MusicContractKeys.AudioCodes] = result.AudioCodes,
            [MusicContractKeys.Seconds] = result.Seconds,
            [MusicContractKeys.Plan] = result.Plan,
            [MusicContractKeys.PromptText] = result.PromptText,
            [MusicContractKeys.LyricText] = result.LyricText,
            [MusicContractKeys.PromptTokens] = promptLen,
            [MusicContractKeys.LyricTokens] = lyricLen,
        };
        var extras = new Dictionary<string, TensorPayload>(StringComparer.Ordinal)
        {
            [MusicContractKeys.LyricsHidden] = new TensorPayload(
                "bf16",
                [lyricLen, AceQwen35Encoder.Hidden],
                [AceQwen35Encoder.Hidden, 1],
                Bf16Data: result.LyricsHidden),
        };
        var conditioning = new ConditioningPayload(
            promptLen, AceQwen35Encoder.Hidden, result.PromptHidden, mask, metadata, extras);
        return (conditioning, (float)result.Seconds);
    }

    private static void RequireLoopDepth(int loopDepth)
    {
        if (loopDepth != AceMusicConstants.LoopDepth)
        {
            throw new NotSupportedException(
                $"ACE-Music-V1-Flash was compiled for loop_depth={AceMusicConstants.LoopDepth} (got {loopDepth}).");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _encoder.Dispose();
        _weights.Dispose();
    }
}
