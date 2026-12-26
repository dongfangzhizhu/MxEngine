using MxEngine.Interop;
using MxEngine.Models.Abstractions;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Models.MossImage;

/// <summary>
/// MOSS-Image DiT model handle owning resident weights, the A-38 runtime state machine and a bounded
/// LRU plan cache (cond + uncond) with optional LoRA weight patch overlay (A-33, A-40).
/// </summary>
public sealed class MossImageDitModelHandle : IModelHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly bool _ownsWeights;
    private readonly WeightPatch? _loraPatch;
    // Audit P0-01: bounded LRU PlanCache (capacity=2: cond + uncond) with Dispose() eviction to prevent OOM
    private readonly BoundedLruCache<(int H, int W, int TextLen, string SkipKey), MossImageDitPlan> _planCache = new(capacity: 2);

    private readonly ModelStateMachine _state;

    /// <inheritdoc />
    public string ArchitectureId => _state.ArchitectureId;
    /// <summary>Gets the current lifetime state of the A-38 runtime state machine.</summary>
    public ModelRuntimeState RuntimeState => _state.State;
    /// <inheritdoc />
    public string Fingerprint => _loraPatch is null
        ? _weights.ModelFingerprint
        : $"{_weights.ModelFingerprint}+lora:{_loraPatch.PatchFingerprint}";

    /// <summary>Initializes a DiT handle over already-loaded resident weights and runtime state.</summary>
    public MossImageDitModelHandle(MxContextHandle ctx, ResidentWeightStore weights, ModelStateMachine state, WeightPatch? loraPatch = null, bool ownsWeights = true)
    {
        _ctx = ctx;
        _weights = weights;
        _state = state;
        _loraPatch = loraPatch;
        _ownsWeights = ownsWeights;
    }

    /// <summary>Creates a view that shares the base weights and compiles plans with <paramref name="patch"/> applied (A-33).</summary>
    public MossImageDitModelHandle WithLoraPatch(WeightPatch patch)
    {
        ModelStateMachine state = new ModelStateMachine(MossImageModelFamily.ArchitectureIdValue);
        state.Transition(ModelRuntimeState.Loading);
        state.Transition(ModelRuntimeState.Ready);
        return new(_ctx, _weights, state, patch, ownsWeights: false);
    }

    /// <summary>Marks the A-38 runtime state machine as executing for the lifetime of the returned scope.</summary>
    public IDisposable BeginExecutionScope() => _state.BeginExecution();

    /// <summary>Gets or compiles a cached DiT plan for the requested latent shape, text length and skip-layer set.</summary>
    public MossImageDitPlan GetOrCompilePlan(int h, int w, int textLen, HashSet<int>? skipLayers)
    {
        string skipKey = skipLayers is { Count: > 0 }
            ? string.Join(',', skipLayers.OrderBy(static x => x))
            : string.Empty;
        var key = (h, w, textLen, skipKey);
        return _planCache.GetOrAdd(key, _ => MossImageDitPlan.Compile(
            _ctx,
            _weights,
            latentHeight: h,
            latentWidth: w,
            textLength: textLen,
            skipLayers: skipLayers,
            enableCudaGraph: true,
            loraPatch: _loraPatch));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _planCache.Dispose();
        if (_ownsWeights)
        {
            _weights.Dispose();
        }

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

/// <summary>FLUX.2 VAE handle owning resident weights and bounded LRU caches of compiled decoder and encoder plans (V-08).</summary>
public sealed class Flux2VaeModelHandle : IVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly BoundedLruCache<(int H, int W), Flux2VaeDecoderPlan> _decCache = new(capacity: 2);
    private readonly BoundedLruCache<(int H, int W), Flux2VaeEncoderPlan> _encCache = new(capacity: 2);

    /// <inheritdoc />
    public string Fingerprint => _weights.ModelFingerprint;

    /// <summary>Initializes a VAE handle over already-loaded resident weights.</summary>
    public Flux2VaeModelHandle(MxContextHandle ctx, ResidentWeightStore weights)
    {
        _ctx = ctx;
        _weights = weights;
    }

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        var key = (latent.Height, latent.Width);
        Flux2VaeDecoderPlan plan = _decCache.GetOrAdd(key, k =>
            Flux2VaeDecoderPlan.Compile(_ctx, _weights, k.H, k.W, enableCudaGraph: true));

        float[] imgNhwc = plan.Decode(latent.Data);
        return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, imgNhwc);
    }

    /// <inheritdoc />
    public LatentPayload Encode(ImagePayload image)
    {
        var key = (image.Height, image.Width);
        Flux2VaeEncoderPlan plan = _encCache.GetOrAdd(key, k =>
            Flux2VaeEncoderPlan.Compile(_ctx, _weights, k.H, k.W, enableCudaGraph: true));

        float[] latent = plan.Encode(image.DataNhwc);
        var format = new LatentFormatInfo("moss_image_r4", 128, 16, HasTemporalDimension: false);
        return new LatentPayload(format, image.BatchSize, plan.LatentHeight, plan.LatentWidth, latent);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _decCache.Dispose();
        _encCache.Dispose();
        _weights.Dispose();
    }
}

/// <summary>Qwen3.5 text encoder handle owning resident weights, an optional BPE tokenizer and a bounded LRU cache of bucketed encoder plans (V-01, V-02).</summary>
public sealed class Qwen35TextEncoderHandle : ITextEncoderHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly BpeTokenizer? _tokenizer;
    // Audit P0-01: bucketed token length + bounded LRU cache prevents OOM on repeated varied prompts
    private readonly BoundedLruCache<int, Qwen35TextEncoderPlan> _planCache = new(capacity: 2);

    /// <inheritdoc />
    public string Fingerprint => _weights.ModelFingerprint;

    /// <summary>Initializes a text encoder handle over already-loaded resident weights and an optional tokenizer.</summary>
    public Qwen35TextEncoderHandle(MxContextHandle ctx, ResidentWeightStore weights, BpeTokenizer? tokenizer)
    {
        _ctx = ctx;
        _weights = weights;
        _tokenizer = tokenizer;
    }

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        string formatted = MossImagePromptFormatter.FormatPrompt(prompt);
        int[] rawIds;
        if (_tokenizer is not null)
        {
            rawIds = _tokenizer.Encode(formatted, maxLength: MossImagePromptFormatter.MaxTokenLength);
        }
        else
        {
            // Deterministic UTF-8 byte fallback when no external tokenizer.json is supplied
            byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(formatted);
            int len = Math.Clamp(utf8.Length, 1, MossImagePromptFormatter.MaxTokenLength);
            rawIds = new int[len];
            for (int i = 0; i < len; i++) rawIds[i] = utf8[i] + 100;
        }

        int actualLen = rawIds.Length;
        int bucketLen = TokenLengthBucketer.Bucketize(actualLen);
        int[] paddedIds = new int[bucketLen];
        Array.Copy(rawIds, paddedIds, actualLen);

        Qwen35TextEncoderPlan plan = _planCache.GetOrAdd(bucketLen, len =>
            Qwen35TextEncoderPlan.Compile(_ctx, _weights, len, enableCudaGraph: true));

        ushort[] hiddenBf16 = new ushort[bucketLen * Qwen35TextEncoderPlan.HiddenDim];
        plan.Encode(paddedIds, hiddenBf16);
        byte[] mask = new byte[bucketLen];
        for (int i = 0; i < actualLen; i++) mask[i] = 1;

        return new ConditioningPayload(bucketLen, Qwen35TextEncoderPlan.HiddenDim, hiddenBf16, mask);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _planCache.Dispose();
        _weights.Dispose();
    }
}
