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
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (model is not MossImageDitModelHandle ditHandle)
        {
            throw new InvalidOperationException($"Unsupported diffusion model handle type: {model.GetType().Name}");
        }

        // Deterministic Box-Muller Gaussian initial noise on CPU (AGENTS.md V-15, N-03)
        float[] noise = GenerateGaussianNoise(initialLatent.Data.Length, seed);
        var schedule = new FlowMatchingSd3Schedule(shift);
        float[] sigmas = schedule.ComputeSigmas(steps);

        var baseEvaluator = new MossImageDitEvaluator(
            ditHandle,
            initialLatent.Height,
            initialLatent.Width,
            positive,
            negative);
        var cfgEvaluator = new CfgEvaluatorDecorator(baseEvaluator, cfgScale, uncondSkipLayers: [22]);
        var state = new SamplerState();

        float[] denoised = EulerFlowSampler.Sample(noise, sigmas, cfgEvaluator, state, cancellationToken);
        return initialLatent with { Data = denoised };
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

    private sealed class MossImageDitEvaluator : IModelEvaluator
    {
        private readonly MossImageDitModelHandle _handle;
        private readonly int _h;
        private readonly int _w;
        private readonly ConditioningPayload _pos;
        private readonly ConditioningPayload _neg;
        private readonly float[] _ropePos;
        private readonly float[] _ropeNeg;

        public MossImageDitEvaluator(
            MossImageDitModelHandle handle,
            int h,
            int w,
            ConditioningPayload pos,
            ConditioningPayload neg)
        {
            _handle = handle;
            _h = h;
            _w = w;
            _pos = pos;
            _neg = neg;
            _ropePos = MossImageEmbeddings.BuildRope4DTable(h, w, pos.SequenceLength, headDim: 128);
            _ropeNeg = pos.SequenceLength == neg.SequenceLength
                ? _ropePos
                : MossImageEmbeddings.BuildRope4DTable(h, w, neg.SequenceLength, headDim: 128);
        }

        public float[] Evaluate(ModelEvalRequest request)
        {
            ConditioningPayload cond = request.IsUnconditional ? _neg : _pos;
            float[] rope = request.IsUnconditional ? _ropeNeg : _ropePos;
            bool skip22 = request.SkipLayers.Contains(22);

            MossImageDitPlan plan = _handle.GetOrCompilePlan(_h, _w, cond.SequenceLength, skip22);

            ReadOnlySpan<float> latF32 = request.Latent.Span;
            ushort[] latBf16 = new ushort[latF32.Length];
            for (int i = 0; i < latF32.Length; i++)
            {
                latBf16[i] = MossImageDitPlan.FloatToBf16(latF32[i]);
            }

            // MOSS-Image flow-matching timestep scaling: t = sigma * 1000.0f (V-09)
            ushort[] outBf16 = plan.RunStep(latBf16, cond.HiddenStatesBf16, timestep: request.Sigma * 1000.0f, rope);

            float[] outF32 = new float[outBf16.Length];
            for (int i = 0; i < outBf16.Length; i++)
            {
                outF32[i] = BitConverter.Int32BitsToSingle(outBf16[i] << 16);
            }
            return outF32;
        }
    }

    private sealed class Flux2VaeModelHandle : IVaeHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly Dictionary<(int H, int W), Flux2VaeDecoderPlan> _planCache = new();

        public string Fingerprint => _weights.ModelFingerprint;

        public Flux2VaeModelHandle(MxContextHandle ctx, ResidentWeightStore weights)
        {
            _ctx = ctx;
            _weights = weights;
        }

        public ImagePayload Decode(LatentPayload latent)
        {
            var key = (latent.Height, latent.Width);
            if (!_planCache.TryGetValue(key, out Flux2VaeDecoderPlan? plan))
            {
                plan = Flux2VaeDecoderPlan.Compile(_ctx, _weights, latent.Height, latent.Width, enableCudaGraph: true);
                _planCache[key] = plan;
            }

            float[] imgNhwc = plan.Decode(latent.Data);
            return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, imgNhwc);
        }

        public void Dispose()
        {
            foreach (Flux2VaeDecoderPlan p in _planCache.Values) p.Dispose();
            _planCache.Clear();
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
