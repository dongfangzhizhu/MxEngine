using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Standalone ACE-Music-V1-Flash host service (ADR-0005, Audit P0-05, P2-03): combined checkpoint loading
/// (bounded LRU cache), autoregressive plan/ABC generation, text conditioning, ab3 sampling and audio VAE decoding.
/// Decoupled from <see cref="MossImageHostServices"/> so ACE-Music is a self-contained family service.
/// </summary>
public sealed class AceMusicHostService : IAceMusicCheckpointLoader, IAceMusicLlmService, IAceMusicConditioningService, IAceMusicSamplerService, IDisposable
{
    private readonly IModelAssetLoader _bundleLoader;
    private readonly BoundedLruCache<string, AceMusicCheckpointHandle> _aceCheckpoints = new(capacity: 1, StringComparer.Ordinal);
    private bool _disposed;

    /// <summary>Creates a standalone ACE-Music host service backed by <paramref name="bundleLoader"/>.</summary>
    public AceMusicHostService(IModelAssetLoader bundleLoader) =>
        _bundleLoader = bundleLoader ?? throw new ArgumentNullException(nameof(bundleLoader));

    /// <summary>Detects the ACE-Music combined checkpoint layout (DiT + LM + prompt/lyrics towers + audio VAE).</summary>
    public static bool IsAceMusicCheckpoint(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasPrefix("model.diffusion_model.") &&
               probe.HasPrefix("text_encoders.lm.") &&
               probe.HasPrefix("text_encoders.prompt_encoder.") &&
               probe.HasPrefix("text_encoders.lyrics_encoder.") &&
               probe.HasPrefix("vae.");
    }

    /// <summary>Materializes the ACE-Music DiT handle.</summary>
    internal static IModelHandle CreateDiffusionHandle(MxContextHandle ctx, ModelFamilyLoadContext context) =>
        new AceMusicDiTHandle(ctx, context.FilePath);

    /// <summary>Materializes the ACE-Music text encoder bundle handle (LM + prompt/lyrics towers + tokenizers).</summary>
    internal static ITextEncoderHandle CreateTextEncoderHandle(MxContextHandle ctx, ModelFamilyLoadContext context) =>
        new AceMusicClipHandle(ctx, context.FilePath);

    /// <summary>Materializes the ACE-Music audio VAE handle.</summary>
    internal static IVaeHandle CreateVaeHandle(MxContextHandle ctx, ModelFamilyLoadContext context) =>
        new AceMusicAudioVaeHandle(ctx, context.FilePath);

    /// <inheritdoc />
    public IAceMusicCheckpointHandle LoadCheckpoint(string checkpointPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);

        string key = Path.GetFullPath(checkpointPath);
        if (_aceCheckpoints.TryGet(key, out AceMusicCheckpointHandle? cached))
        {
            return cached;
        }

        return _aceCheckpoints.GetOrAdd(key, fullPath =>
        {
            IModelBundle bundle = _bundleLoader.LoadBundle(fullPath);
            try
            {
                if (!bundle.Components.TryGetValue(ModelBundleRoles.DiffusionModel, out object? modelObj) ||
                    modelObj is not IModelHandle model)
                {
                    throw new InvalidDataException("ACE-Music checkpoint bundle is missing the diffusion_model component.");
                }
                if (!bundle.Components.TryGetValue(ModelBundleRoles.TextEncoder, out object? clipObj) ||
                    clipObj is not ITextEncoderHandle clip)
                {
                    throw new InvalidDataException("ACE-Music checkpoint bundle is missing the text_encoder component.");
                }
                if (!bundle.Components.TryGetValue(ModelBundleRoles.Vae, out object? vaeObj) ||
                    vaeObj is not IVaeHandle vae)
                {
                    throw new InvalidDataException("ACE-Music checkpoint bundle is missing the vae component.");
                }

                return new AceMusicCheckpointHandle(bundle, model, clip, vae);
            }
            catch
            {
                bundle.Dispose();
                throw;
            }
        });
    }

    /// <inheritdoc />
    public (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, AceMusicScoreRequest request)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        AceMusicClipHandle handle = RequireAceClip(clip);
        return handle.GenerateScore(request);
    }

    /// <inheritdoc />
    public (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, AceMusicConditioningRequest request)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        AceMusicClipHandle handle = RequireAceClip(clip);
        return handle.EncodeConditioning(request);
    }

    /// <inheritdoc />
    public LatentPayload Sample(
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
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(positive);
        ArgumentNullException.ThrowIfNull(negative);
        ArgumentNullException.ThrowIfNull(latent);

        IModelHandle effectiveModel = MossImageHostServices.UnwrapModel(model);
        if (effectiveModel is not AceMusicDiTHandle dit)
        {
            throw new InvalidOperationException(
                $"ACE-Music sampler requires an ACE-Music diffusion model handle (got {model.GetType().Name}).");
        }
        if (!string.Equals(samplerName, "ab3", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"ACE-Music sampler supports only 'ab3' (got '{samplerName}').");
        }
        if (!string.Equals(scheduler, "simple", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"ACE-Music sampler supports only the 'simple' scheduler (got '{scheduler}').");
        }
        if (MathF.Abs(denoise - 1.0f) > 1e-4f)
        {
            throw new NotSupportedException($"ACE-Music ab3 sampling supports only denoise=1.0 (got {denoise}).");
        }
        if (latent.BatchSize != 1)
        {
            throw new NotSupportedException($"ACE-Music audio latent sampling supports batch_size=1 only (got {latent.BatchSize}).");
        }
        if (latent.Height != 1)
        {
            throw new ArgumentException(
                $"ACE-Music audio latents use Height=1 and Width=frames (got Height={latent.Height}, Width={latent.Width}).",
                nameof(latent));
        }
        if (steps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");
        }

        int frames = latent.Width;
        if (frames <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latent), "Latent frame count must be positive.");
        }
        int latentElems = AceDiTPlan.LatentDim * frames;
        if (latent.Data.Length != latentElems)
        {
            throw new ArgumentException(
                $"ACE-Music audio latent data length mismatch: expected {latentElems}, got {latent.Data.Length}.",
                nameof(latent));
        }

        int promptLen = positive.SequenceLength;
        if (positive.HiddenDim != AceQwen35Encoder.Hidden || positive.HiddenStatesBf16.Length != promptLen * AceQwen35Encoder.Hidden)
        {
            throw new ArgumentException("ACE-Music positive conditioning prompt hidden state shape mismatch.", nameof(positive));
        }
        (ushort[] lyricsHidden, int lyricLen) = ReadAceLyricsHidden(positive);
        int[] codes = ReadAceAudioCodes(positive);

        AceDiTPlan plan = dit.GetOrCompilePlan(frames, promptLen, lyricLen);
        plan.Prepare(positive.HiddenStatesBf16, lyricsHidden, codes);

        bool useCfg = MathF.Abs(cfg - 1.0f) >= 1e-6f;
        AceDiTPlan? uncondPlan = null;
        if (useCfg)
        {
            int negPromptLen = negative.SequenceLength;
            if (negative.HiddenDim != AceQwen35Encoder.Hidden ||
                negative.HiddenStatesBf16.Length != negPromptLen * AceQwen35Encoder.Hidden)
            {
                throw new ArgumentException("ACE-Music negative conditioning prompt hidden state shape mismatch.", nameof(negative));
            }
            (ushort[] negLyrics, int negLyricLen) = ReadAceLyricsHidden(negative);
            uncondPlan = dit.GetOrCompilePlan(frames, negPromptLen, negLyricLen);
            uncondPlan.Prepare(negative.HiddenStatesBf16, negLyrics, codes);
        }

        // prepare_noise = torch.randn([1, 128, frames], dtype=float32, generator=manual_seed(seed), device="cpu")
        float[] noise = AceTorchRng.Randn(latentElems, unchecked((ulong)seed));
        float[] sigmas = AceAb3Sampler.SimpleSigmas(steps);

        float[] Evaluate(float[] x, float t)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] cond = EvaluateAceDiT(plan, x, t);
            if (!useCfg || uncondPlan is null)
            {
                return cond;
            }
            float[] uncond = EvaluateAceDiT(uncondPlan, x, t);
            var mixed = new float[x.Length];
            for (int k = 0; k < mixed.Length; k++)
            {
                mixed[k] = uncond[k] + cfg * (cond[k] - uncond[k]);
            }
            return mixed;
        }

        float[] sampled = AceAb3Sampler.Sample(noise, sigmas, Evaluate);
        return latent with { Data = sampled };
    }

    private static float[] EvaluateAceDiT(AceDiTPlan plan, float[] x, float t)
    {
        ushort[] audioIn = plan.BuildAudioInput(x);
        ushort[] timeEmb = AceDiTPlan.BuildTimestepEmbeddingBf16(t);
        ushort[] outBf16 = plan.Forward(audioIn, timeEmb);
        float[] outLatent = plan.OutputToLatent(outBf16);
        var denoised = new float[x.Length];
        for (int k = 0; k < x.Length; k++)
        {
            denoised[k] = x[k] - outLatent[k] * t;
        }
        return denoised;
    }

    private static (ushort[] Lyrics, int Length) ReadAceLyricsHidden(ConditioningPayload cond)
    {
        if (cond.ExtraTensors is not null &&
            cond.ExtraTensors.TryGetValue(AceMusicContractKeys.LyricsHidden, out TensorPayload? tensor) &&
            tensor.Bf16Data is not null &&
            tensor.Shape.Count == 2)
        {
            int len = tensor.Shape[0];
            int dim = tensor.Shape[1];
            if (dim != AceQwen35Encoder.Hidden || len <= 0 || tensor.Bf16Data.Length != len * dim)
            {
                throw new InvalidDataException(
                    $"ACE-Music lyrics_hidden tensor has invalid shape [{len}, {dim}] or length {tensor.Bf16Data.Length}.");
            }
            return (tensor.Bf16Data, len);
        }
        throw new InvalidDataException("ACE-Music conditioning is missing the 'lyrics_hidden' extra tensor.");
    }

    private static int[] ReadAceAudioCodes(ConditioningPayload cond)
    {
        if (cond.Metadata is not null &&
            cond.Metadata.TryGetValue(AceMusicContractKeys.AudioCodes, out object? raw) &&
            raw is not null)
        {
            int[]? codes = raw switch
            {
                int[] a => a,
                long[] l => Array.ConvertAll(l, static v => checked((int)v)),
                IReadOnlyList<int> li => li.ToArray(),
                _ => null,
            };
            if (codes is not null && codes.Length > 0)
            {
                return codes;
            }
        }
        throw new InvalidDataException("ACE-Music conditioning is missing the 'audio_codes' metadata entry.");
    }

    private static AceMusicClipHandle RequireAceClip(ITextEncoderHandle clip)
    {
        ArgumentNullException.ThrowIfNull(clip);
        if (clip is not AceMusicClipHandle handle)
        {
            throw new InvalidOperationException(
                $"ACE-Music text encoding requires an ACE-Music CLIP handle (got {clip.GetType().Name}).");
        }
        return handle;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _aceCheckpoints.Dispose();
    }

    private sealed class AceMusicCheckpointHandle(
        IModelBundle bundle,
        IModelHandle model,
        ITextEncoderHandle clip,
        IVaeHandle vae) : IAceMusicCheckpointHandle, IDisposable
    {
        public string Fingerprint => bundle.Fingerprint;
        public IModelHandle Model => model;
        public ITextEncoderHandle Clip => clip;
        public IVaeHandle Vae => vae;
        /// <inheritdoc />
    public void Dispose() => bundle.Dispose();
    }

    private sealed class AceMusicDiTHandle : IModelHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BoundedLruCache<(int Frames, int PromptLen, int LyricLen), AceDiTPlan> _plans = new(capacity: 2);
        private bool _disposed;

        public AceMusicDiTHandle(MxContextHandle ctx, string filePath)
        {
            _ctx = ctx;
            _weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath, tensorFilter: AceDiTPlan.WeightFilter);
        }

        public string ArchitectureId => "ace_music_v1_flash";
        public string Fingerprint => _weights.ModelFingerprint;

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
        }
    }

    private sealed class AceMusicAudioVaeHandle : IVaeHandle, IAceMusicAudioVaeHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BoundedLruCache<int, AceMusicVaeDecoder> _decoders = new(capacity: 2);
        private bool _disposed;

        public AceMusicAudioVaeHandle(MxContextHandle ctx, string filePath)
        {
            _ctx = ctx;
            _weights = ResidentWeightStore.LoadFromSafeTensors(ctx, filePath, tensorFilter: AceMusicVaeDecoder.WeightFilter);
        }

        public string Fingerprint => _weights.ModelFingerprint;

        public ImagePayload Decode(LatentPayload latent) =>
            throw new NotSupportedException("ACE-Music audio VAE only supports audio decoding (use IAceMusicAudioVaeHandle.DecodeAudio).");

        public LatentPayload Encode(ImagePayload image) =>
            throw new NotSupportedException("ACE-Music audio VAE does not support image encoding.");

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

    private sealed class AceMusicClipHandle : ITextEncoderHandle, IDisposable
    {
        private readonly ResidentWeightStore _weights;
        private readonly AceMusicTextEncoder _encoder;
        private bool _disposed;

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

        public string Fingerprint => _weights.ModelFingerprint;

        public ConditioningPayload Encode(string prompt)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            (ushort[] hidden, int len) = _encoder.EncodePrompt(prompt);
            byte[] mask = new byte[len];
            Array.Fill(mask, (byte)1);
            return new ConditioningPayload(len, AceQwen35Encoder.Hidden, hidden, mask);
        }

        public (string Abc, string Plan) GenerateScore(AceMusicScoreRequest r)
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

        public (ConditioningPayload Conditioning, float Seconds) EncodeConditioning(AceMusicConditioningRequest r)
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
                [AceMusicContractKeys.AudioCodes] = result.AudioCodes,
                [AceMusicContractKeys.Seconds] = result.Seconds,
                [AceMusicContractKeys.Plan] = result.Plan,
                [AceMusicContractKeys.PromptText] = result.PromptText,
                [AceMusicContractKeys.LyricText] = result.LyricText,
                [AceMusicContractKeys.PromptTokens] = promptLen,
                [AceMusicContractKeys.LyricTokens] = lyricLen,
            };
            var extras = new Dictionary<string, TensorPayload>(StringComparer.Ordinal)
            {
                [AceMusicContractKeys.LyricsHidden] = new TensorPayload(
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
}
