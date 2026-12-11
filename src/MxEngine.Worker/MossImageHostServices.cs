using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Sampling;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Composition-root host runtime services bridging <c>MxEngine.Nodes.Sdk</c> contracts
/// (<see cref="IModelAssetLoader"/>, <see cref="IDiffusionSamplerService"/>) to GPU-native
/// Qwen3.5-9B, MOSS-Image 42-layer DiT, and FLUX.2 Small VAE CUDA Graph Plans (AGENTS.md A-01..A-03, A-40, A-44).
/// </summary>
public sealed class MossImageHostServices : IModelAssetLoader, IDiffusionSamplerService, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly BpeTokenizer? _tokenizer;
    private readonly List<IDisposable> _ownedResources = new();
    private bool _disposed;

    /// <summary>Initializes MOSS-Image host services bound to an active CUDA context.</summary>
    public MossImageHostServices(MxContextHandle ctx, BpeTokenizer? tokenizer = null)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _tokenizer = tokenizer;
    }

    /// <inheritdoc />
    public IModelHandle LoadDiffusionModel(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(_ctx, filePath);
        var handle = new MossImageDitModelHandle(_ctx, weights);
        _ownedResources.Add(handle);
        return handle;
    }

    /// <inheritdoc />
    public IVaeHandle LoadVae(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(_ctx, filePath);
        var handle = new Flux2VaeModelHandle(_ctx, weights);
        _ownedResources.Add(handle);
        return handle;
    }

    /// <inheritdoc />
    public ITextEncoderHandle LoadTextEncoder(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
            _ctx,
            filePath,
            tensorFilter: Qwen35TextEncoderPlan.LanguageModelOnlyFilter);
        var handle = new Qwen35TextEncoderHandle(_ctx, weights, _tokenizer);
        _ownedResources.Add(handle);
        return handle;
    }

    /// <inheritdoc />
    public IModelHandle ApplyLora(IModelHandle baseModel, string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (baseModel is not MossImageDitModelHandle ditHandle)
        {
            throw new InvalidOperationException($"Unsupported base model handle type for LoRA: {baseModel.GetType().Name}");
        }

        WeightPatch patch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
        _ownedResources.Add(patch);
        var patched = ditHandle.WithLoraPatch(patch);
        _ownedResources.Add(patched);
        return patched;
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle model,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        float shift,
        CancellationToken cancellationToken,
        float denoise = 1.0f,
        string? uncondSkipLayers = "22")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (model is not MossImageDitModelHandle ditHandle)
        {
            throw new InvalidOperationException($"Unsupported diffusion model handle type: {model.GetType().Name}");
        }
        if (denoise <= 0.0f || denoise > 1.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(denoise), "Denoise must be in (0, 1].");
        }

        // Deterministic Box-Muller Gaussian initial noise on CPU (AGENTS.md V-15, N-03)
        float[] noise = GenerateGaussianNoise(initialLatent.Data.Length, seed);
        var schedule = new FlowMatchingSd3Schedule(shift);
        float[] sigmas = schedule.ComputeSigmas(steps);

        int startStep = denoise >= 0.9999f ? 0 : Math.Clamp((int)MathF.Floor((1.0f - denoise) * steps), 0, steps - 1);
        float[] startLatent;
        if (startStep == 0 && denoise >= 0.9999f)
        {
            startLatent = noise;
        }
        else
        {
            // Flow-Matching Img2Img forward noising: x_t = (1 - sigma) * x_0 + sigma * noise (V-09)
            float s0 = sigmas[startStep];
            float oneMinusS0 = 1.0f - s0;
            startLatent = new float[noise.Length];
            for (int j = 0; j < noise.Length; j++)
            {
                startLatent[j] = oneMinusS0 * initialLatent.Data[j] + s0 * noise[j];
            }
        }

        int h = initialLatent.Height;
        int w = initialLatent.Width;
        long elemCount = startLatent.Length;
        bool useCfg = MathF.Abs(cfgScale - 1.0f) >= 1e-6f;

        MossImageDitPlan condPlan = ditHandle.GetOrCompilePlan(h, w, positive.SequenceLength, skipLayer22: false);
        float[] ropePos = MossImageEmbeddings.BuildRope4DTable(h, w, positive.SequenceLength, headDim: 128);
        condPlan.SetStaticInputs(positive.HiddenStatesBf16, ropePos);

        MossImageDitPlan? uncondPlan = null;
        if (useCfg)
        {
            bool skip22 = !string.IsNullOrWhiteSpace(uncondSkipLayers) &&
                          uncondSkipLayers.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                              .Contains("22", StringComparer.Ordinal);
            uncondPlan = ditHandle.GetOrCompilePlan(h, w, negative.SequenceLength, skipLayer22: skip22);
            float[] ropeNeg = positive.SequenceLength == negative.SequenceLength
                ? ropePos
                : MossImageEmbeddings.BuildRope4DTable(h, w, negative.SequenceLength, headDim: 128);
            uncondPlan.SetStaticInputs(negative.HiddenStatesBf16, ropeNeg);
        }

        // Pure-GPU hot-path Euler+CFG sampling loop: zero per-step D2H/H2D latent round-trips, zero per-step sync (C-09)
        MxStatus st = MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, (ulong)elemCount * sizeof(float), out IntPtr dLatentF32);
        if (st != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Failed to allocate GPU sampling latent buffer: {st}");
        }

        try
        {
            st = MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dLatentF32, startLatent);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"H2D initial noise failed: {st}");

            for (int i = startStep; i < sigmas.Length - 1; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float sigma = sigmas[i];
                float dt = sigmas[i + 1] - sigma;
                float t = sigma * 1000.0f;

                st = MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, condPlan.LatentInDeviceBuffer, elemCount);
                if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerF32ToBf16(cond) failed: {st}");
                condPlan.RunStepOnDevice(t);

                if (useCfg && uncondPlan is not null)
                {
                    st = MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, uncondPlan.LatentInDeviceBuffer, elemCount);
                    if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerF32ToBf16(uncond) failed: {st}");
                    uncondPlan.RunStepOnDevice(t);
                    st = MxNativeMethods.SamplerEulerStep(
                        _ctx, dLatentF32, condPlan.LatentOutDeviceBuffer, uncondPlan.LatentOutDeviceBuffer, cfgScale, dt, elemCount);
                }
                else
                {
                    st = MxNativeMethods.SamplerEulerStep(
                        _ctx, dLatentF32, condPlan.LatentOutDeviceBuffer, IntPtr.Zero, 1.0f, dt, elemCount);
                }
                if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerEulerStep failed: {st}");
            }

            float[] denoised = new float[elemCount];
            st = MxNativeMethods.CopySpanD2HAsync<float>(_ctx, denoised, dLatentF32);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"D2H denoised latent failed: {st}");
            st = MxNativeMethods.ContextSync(_ctx);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"ContextSync after sampling failed: {st}");

            return initialLatent with { Data = denoised };
        }
        finally
        {
            _ = MxNativeMethods.BufFree(_ctx, dLatentF32);
        }
    }

    private static float[] GenerateGaussianNoise(int count, long seed)
    {
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] result = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            result[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count)
            {
                result[i + 1] = (float)(r * Math.Sin(theta));
            }
        }
        return result;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int i = _ownedResources.Count - 1; i >= 0; i--)
        {
            _ownedResources[i].Dispose();
        }
        _ownedResources.Clear();
    }

    private sealed class MossImageDitModelHandle : IModelHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly bool _ownsWeights;
        private readonly WeightPatch? _loraPatch;
        private readonly Dictionary<(int H, int W, int TextLen, bool Skip22), MossImageDitPlan> _planCache = new();

        public string ArchitectureId => "moss_image_dit_42l";
        public string Fingerprint => _loraPatch is null
            ? _weights.ModelFingerprint
            : $"{_weights.ModelFingerprint}+lora:{_loraPatch.PatchFingerprint}";

        public MossImageDitModelHandle(MxContextHandle ctx, ResidentWeightStore weights, WeightPatch? loraPatch = null, bool ownsWeights = true)
        {
            _ctx = ctx;
            _weights = weights;
            _loraPatch = loraPatch;
            _ownsWeights = ownsWeights;
        }

        public MossImageDitModelHandle WithLoraPatch(WeightPatch patch) =>
            new(_ctx, _weights, patch, ownsWeights: false);

        public MossImageDitPlan GetOrCompilePlan(int h, int w, int textLen, bool skipLayer22)
        {
            var key = (h, w, textLen, skipLayer22);
            if (!_planCache.TryGetValue(key, out MossImageDitPlan? plan))
            {
                plan = MossImageDitPlan.Compile(
                    _ctx,
                    _weights,
                    latentHeight: h,
                    latentWidth: w,
                    textLength: textLen,
                    skipLayers: skipLayer22 ? new HashSet<int> { 22 } : null,
                    enableCudaGraph: true,
                    loraPatch: _loraPatch);
                _planCache[key] = plan;
            }
            return plan;
        }

        public void Dispose()
        {
            foreach (MossImageDitPlan p in _planCache.Values) p.Dispose();
            _planCache.Clear();
            if (_ownsWeights)
            {
                _weights.Dispose();
            }
        }
    }

    private sealed class Flux2VaeModelHandle : IVaeHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly Dictionary<(int H, int W), Flux2VaeDecoderPlan> _decCache = new();
        private readonly Dictionary<(int H, int W), Flux2VaeEncoderPlan> _encCache = new();

        public string Fingerprint => _weights.ModelFingerprint;

        public Flux2VaeModelHandle(MxContextHandle ctx, ResidentWeightStore weights)
        {
            _ctx = ctx;
            _weights = weights;
        }

        public ImagePayload Decode(LatentPayload latent)
        {
            var key = (latent.Height, latent.Width);
            if (!_decCache.TryGetValue(key, out Flux2VaeDecoderPlan? plan))
            {
                plan = Flux2VaeDecoderPlan.Compile(_ctx, _weights, latent.Height, latent.Width, enableCudaGraph: true);
                _decCache[key] = plan;
            }

            float[] imgNhwc = plan.Decode(latent.Data);
            return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, imgNhwc);
        }

        public LatentPayload Encode(ImagePayload image)
        {
            var key = (image.Height, image.Width);
            if (!_encCache.TryGetValue(key, out Flux2VaeEncoderPlan? plan))
            {
                plan = Flux2VaeEncoderPlan.Compile(_ctx, _weights, image.Height, image.Width, enableCudaGraph: true);
                _encCache[key] = plan;
            }

            float[] latent = plan.Encode(image.DataNhwc);
            var format = new LatentFormatInfo("moss_image_r4", 128, 16, HasTemporalDimension: false);
            return new LatentPayload(format, image.BatchSize, plan.LatentHeight, plan.LatentWidth, latent);
        }

        public void Dispose()
        {
            foreach (Flux2VaeDecoderPlan p in _decCache.Values) p.Dispose();
            _decCache.Clear();
            foreach (Flux2VaeEncoderPlan p in _encCache.Values) p.Dispose();
            _encCache.Clear();
            _weights.Dispose();
        }
    }

    private sealed class Qwen35TextEncoderHandle : ITextEncoderHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BpeTokenizer? _tokenizer;
        private readonly Dictionary<int, Qwen35TextEncoderPlan> _planCache = new();

        public string Fingerprint => _weights.ModelFingerprint;

        public Qwen35TextEncoderHandle(MxContextHandle ctx, ResidentWeightStore weights, BpeTokenizer? tokenizer)
        {
            _ctx = ctx;
            _weights = weights;
            _tokenizer = tokenizer;
        }

        public ConditioningPayload Encode(string prompt)
        {
            string formatted = MossImagePromptFormatter.FormatPrompt(prompt);
            int[] tokenIds;
            if (_tokenizer is not null)
            {
                tokenIds = _tokenizer.Encode(formatted, maxLength: MossImagePromptFormatter.MaxTokenLength);
            }
            else
            {
                // Deterministic UTF-8 byte fallback when no external tokenizer.json is supplied
                byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(formatted);
                int len = Math.Clamp(utf8.Length, 1, MossImagePromptFormatter.MaxTokenLength);
                tokenIds = new int[len];
                for (int i = 0; i < len; i++) tokenIds[i] = utf8[i] + 100;
            }

            int seqLen = tokenIds.Length;
            if (!_planCache.TryGetValue(seqLen, out Qwen35TextEncoderPlan? plan))
            {
                plan = Qwen35TextEncoderPlan.Compile(_ctx, _weights, seqLen, enableCudaGraph: true);
                _planCache[seqLen] = plan;
            }

            ushort[] hiddenBf16 = new ushort[seqLen * Qwen35TextEncoderPlan.HiddenDim];
            plan.Encode(tokenIds, hiddenBf16);
            byte[] mask = new byte[seqLen];
            Array.Fill(mask, (byte)1);

            return new ConditioningPayload(seqLen, Qwen35TextEncoderPlan.HiddenDim, hiddenBf16, mask);
        }

        public void Dispose()
        {
            foreach (Qwen35TextEncoderPlan p in _planCache.Values) p.Dispose();
            _planCache.Clear();
            _weights.Dispose();
        }
    }
}
