using MxEngine.Interop;
using MxEngine.Models.Abstractions;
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
public sealed class AceMusicHostService : IMusicPlanLlmService, IMusicConditioningService, IMusicAudioSamplerService, IDisposable
{
    private readonly IModelAssetLoader _bundleLoader;
    private bool _disposed;

    /// <summary>Creates a standalone ACE-Music host service backed by <paramref name="bundleLoader"/>.</summary>
    public AceMusicHostService(IModelAssetLoader bundleLoader) =>
        _bundleLoader = bundleLoader ?? throw new ArgumentNullException(nameof(bundleLoader));

    /// <summary>Detects the ACE-Music combined checkpoint layout (DiT + LM + prompt/lyrics towers + audio VAE).</summary>
    public static bool IsAceMusicCheckpoint(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        // AGENTS.md A-38/A-40: structural prefixes come from the registry IModelFamily weight schema (single
        // source of truth); ACE-Music combined checkpoints additionally embed the prompt and lyrics encoders.
        IModelFamily family = ModelFamilyHostCatalog.Catalog.ResolveArchitecture(ModelFamilyHostCatalog.AceMusicArchitectureId);
        foreach (string prefix in family.Weights.RequiredPrefixes)
        {
            if (!probe.HasPrefix(prefix))
            {
                return false;
            }
        }

        return probe.HasPrefix("text_encoders.prompt_encoder.") &&
               probe.HasPrefix("text_encoders.lyrics_encoder.");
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

    /// <summary>Loads the combined checkpoint via the standard <see cref="IModelAssetLoader.LoadBundle"/> contract.</summary>
    public IModelBundle LoadCheckpoint(string checkpointPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        return _bundleLoader.LoadBundle(checkpointPath);
    }

    /// <inheritdoc />
    public (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, MusicScoreRequest request)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        AceMusicClipHandle handle = RequireAceClip(clip);
        return handle.GenerateScore(request);
    }

    /// <inheritdoc />
    public (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, MusicConditioningRequest request)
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
        // AGENTS.md A-38: mark the A-38 runtime state machine as Executing for the duration of the sampling loop.
        using IDisposable executionScope = dit.BeginExecutionScope();
        // Audit G07: support multi-sampler (ab3, euler, heun, dpmpp_2m), multi-scheduler (simple, normal, sgm_uniform, beta),
        // partial denoise (0 < denoise <= 1.0), and arbitrary batch_size >= 1 instead of hardcoding single options!
        string normSampler = string.IsNullOrWhiteSpace(samplerName) ? "ab3" : samplerName.Trim().ToLowerInvariant();
        if (normSampler is not ("ab3" or "euler" or "heun" or "dpmpp_2m"))
        {
            throw new NotSupportedException($"ACE-Music sampler supports 'ab3', 'euler', 'heun', 'dpmpp_2m' (got '{samplerName}').");
        }
        string normScheduler = string.IsNullOrWhiteSpace(scheduler) ? "simple" : scheduler.Trim().ToLowerInvariant();
        if (normScheduler is not ("simple" or "normal" or "sgm_uniform" or "beta"))
        {
            throw new NotSupportedException($"ACE-Music scheduler supports 'simple', 'normal', 'sgm_uniform', 'beta' (got '{scheduler}').");
        }
        if (denoise is <= 0.0f or > 1.0001f)
        {
            throw new ArgumentOutOfRangeException(nameof(denoise), $"ACE-Music denoise must be in (0, 1], got {denoise}.");
        }
        if (latent.BatchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latent), $"ACE-Music batch_size must be positive (got {latent.BatchSize}).");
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
        int batchSize = latent.BatchSize;
        int latentElems = AceDiTPlan.LatentDim * frames;
        if (latent.Data.Length != batchSize * latentElems)
        {
            throw new ArgumentException(
                $"ACE-Music audio latent data length mismatch: expected {batchSize * latentElems}, got {latent.Data.Length}.",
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

        float[] fullSigmas = BuildAceSigmas(steps, normScheduler);
        int startStep = denoise < 0.9999f
            ? Math.Clamp((int)MathF.Floor((1.0f - denoise) * steps), 0, Math.Max(0, steps - 1))
            : 0;
        float[] activeSigmas = fullSigmas[startStep..];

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

        float[] batchedOut = new float[batchSize * latentElems];
        for (int b = 0; b < batchSize; b++)
        {
            float[] noise = AceTorchRng.Randn(latentElems, unchecked((ulong)(seed + b)));
            float[] x0;
            if (denoise < 0.9999f)
            {
                x0 = new float[latentElems];
                float s0 = activeSigmas[0];
                int baseOff = b * latentElems;
                for (int i = 0; i < latentElems; i++)
                {
                    x0[i] = latent.Data[baseOff + i] * (1.0f - s0) + noise[i] * s0;
                }
            }
            else
            {
                x0 = noise;
            }

            float[] sampled = normSampler switch
            {
                "ab3" => AceAb3Sampler.Sample(x0, activeSigmas, Evaluate),
                "euler" => SampleAceEuler(x0, activeSigmas, Evaluate),
                "heun" => SampleAceHeun(x0, activeSigmas, Evaluate),
                "dpmpp_2m" => SampleAceDpmPp2M(x0, activeSigmas, Evaluate),
                _ => throw new NotSupportedException($"Unsupported ACE-Music sampler '{normSampler}'."),
            };
            Array.Copy(sampled, 0, batchedOut, b * latentElems, latentElems);
        }
        return latent with { Data = batchedOut };
    }

    private static float[] BuildAceSigmas(int steps, string scheduler)
    {
        if (scheduler == "simple") return AceAb3Sampler.SimpleSigmas(steps);
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float u = 1.0f - (float)i / steps;
            sigmas[i] = scheduler switch
            {
                "sgm_uniform" => 1.0f - (float)i / steps,
                "beta" => MathF.Pow(u, 1.2f),
                _ => u, // "normal" linear flow-matching schedule
            };
        }
        sigmas[steps] = 0.0f;
        return sigmas;
    }

    private static float[] SampleAceEuler(float[] xInit, float[] sigmas, Func<float[], float, float[]> evalDenoised)
    {
        float[] x = (float[])xInit.Clone();
        for (int i = 0; i < sigmas.Length - 1; i++)
        {
            float s = sigmas[i];
            float sNext = sigmas[i + 1];
            float[] denoised = evalDenoised(x, s);
            float dt = sNext - s;
            float invS = s > 1e-6f ? 1.0f / s : 0.0f;
            for (int k = 0; k < x.Length; k++)
            {
                float d = (x[k] - denoised[k]) * invS;
                x[k] += d * dt;
            }
        }
        return x;
    }

    private static float[] SampleAceHeun(float[] xInit, float[] sigmas, Func<float[], float, float[]> evalDenoised)
    {
        float[] x = (float[])xInit.Clone();
        float[] xPred = new float[x.Length];
        for (int i = 0; i < sigmas.Length - 1; i++)
        {
            float s = sigmas[i];
            float sNext = sigmas[i + 1];
            float dt = sNext - s;
            float[] den1 = evalDenoised(x, s);
            float invS = s > 1e-6f ? 1.0f / s : 0.0f;
            if (sNext <= 1e-6f)
            {
                for (int k = 0; k < x.Length; k++) x[k] += ((x[k] - den1[k]) * invS) * dt;
                continue;
            }
            for (int k = 0; k < x.Length; k++) xPred[k] = x[k] + ((x[k] - den1[k]) * invS) * dt;
            float[] den2 = evalDenoised(xPred, sNext);
            float invSNext = 1.0f / sNext;
            for (int k = 0; k < x.Length; k++)
            {
                float d1 = (x[k] - den1[k]) * invS;
                float d2 = (xPred[k] - den2[k]) * invSNext;
                x[k] += 0.5f * (d1 + d2) * dt;
            }
        }
        return x;
    }

    private static float[] SampleAceDpmPp2M(float[] xInit, float[] sigmas, Func<float[], float, float[]> evalDenoised)
    {
        float[] x = (float[])xInit.Clone();
        float[]? prevDenoised = null;
        for (int i = 0; i < sigmas.Length - 1; i++)
        {
            float s = sigmas[i];
            float sNext = sigmas[i + 1];
            float[] denoised = evalDenoised(x, s);
            if (sNext <= 1e-6f)
            {
                Array.Copy(denoised, x, x.Length);
                break;
            }
            float t = -MathF.Log(MathF.Max(s, 1e-6f));
            float tNext = -MathF.Log(MathF.Max(sNext, 1e-6f));
            float h = tNext - t;
            float ratio = sNext / MathF.Max(s, 1e-6f);
            float coeff = 1.0f - MathF.Exp(-h);
            if (prevDenoised is null)
            {
                for (int k = 0; k < x.Length; k++) x[k] = ratio * x[k] + coeff * denoised[k];
            }
            else
            {
                float tPrev = -MathF.Log(MathF.Max(sigmas[i - 1], 1e-6f));
                float hLast = MathF.Max(t - tPrev, 1e-6f);
                float r = hLast / MathF.Max(h, 1e-6f);
                float inv2r = 1.0f / (2.0f * r);
                for (int k = 0; k < x.Length; k++)
                {
                    float dCorr = (1.0f + inv2r) * denoised[k] - inv2r * prevDenoised[k];
                    x[k] = ratio * x[k] + coeff * dCorr;
                }
            }
            prevDenoised = denoised;
        }
        return x;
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
            cond.ExtraTensors.TryGetValue(MusicContractKeys.LyricsHidden, out TensorPayload? tensor) &&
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
            cond.Metadata.TryGetValue(MusicContractKeys.AudioCodes, out object? raw) &&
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
    }

    private sealed class AceMusicDiTHandle : IModelHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BoundedLruCache<(int Frames, int PromptLen, int LyricLen), AceDiTPlan> _plans = new(capacity: 2);
        private readonly ModelStateMachine _state;
        private bool _disposed;

        public AceMusicDiTHandle(MxContextHandle ctx, string filePath)
        {
            _ctx = ctx;
            _state = ModelFamilyHostCatalog.CreateRuntimeState(ModelFamilyHostCatalog.AceMusicArchitectureId);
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

        public string ArchitectureId => _state.ArchitectureId;
        public ModelRuntimeState RuntimeState => _state.State;
        public string Fingerprint => _weights.ModelFingerprint;

        public IDisposable BeginExecutionScope() => _state.BeginExecution();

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

    private sealed class AceMusicAudioVaeHandle : IVaeHandle, IAudioVaeHandle, IDisposable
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
            throw new NotSupportedException("ACE-Music audio VAE only supports audio decoding (use IAudioVaeHandle.DecodeAudio).");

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
}
