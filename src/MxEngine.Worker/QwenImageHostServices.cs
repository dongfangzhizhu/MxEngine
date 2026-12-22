using MxEngine.Interop;
using MxEngine.Models.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>Standalone Qwen-Image 2.1 host service (Audit P2-03).</summary>
internal static class QwenImageHostService
{
    public static LatentPayload Sample(
        QwenImage21DitModelHandle ditHandle,
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        float shift,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (MossImageHostServices.TryGetModifierFloat(wrappedModel, "sampling_shift", out float modShift) && modShift > 0f)
        {
            shift = modShift;
        }
        LatentPayload targetLatent = MossImageHostServices.AdaptEmptyLatentIfNeeded(
            initialLatent, targetChannels: QwenImage21FullDitPlan.LatentChannels, targetDownsample: 16, targetFamily: "qwen_image_2_1");
        if (targetLatent.Format.Channels != QwenImage21FullDitPlan.LatentChannels)
        {
            throw new InvalidOperationException(
                $"Qwen-Image 2.1 expects 64-channel latents, got {targetLatent.Format.Channels} channels.");
        }

        float[] sampled = QwenImage21Sampling.SampleEuler(
            ditHandle.Plan,
            targetLatent.Data,
            targetLatent.Height,
            targetLatent.Width,
            positive.HiddenStatesBf16,
            positive.SequenceLength,
            negative.HiddenStatesBf16,
            negative.SequenceLength,
            steps,
            cfgScale,
            shift,
            seed,
            enableCudaGraph: true,
            cancellationToken: cancellationToken);

        return new LatentPayload(targetLatent.Format, targetLatent.BatchSize, targetLatent.Height, targetLatent.Width, sampled);
    }
}

/// <summary>Production GPU-backed Qwen-Image 2.1 DiT handle wrapping <see cref="QwenImage21FullDitPlan"/>.</summary>
internal sealed class QwenImage21DitModelHandle : IExecutableDiffusionHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private QwenImage21FullDitPlan? _plan;
    private bool _disposed;

    public QwenImage21DitModelHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }
    public string ArchitectureId => "qwen_image_2_1";

    public LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        float shift,
        float denoise,
        string? uncondSkipLayers,
        CancellationToken cancellationToken) =>
        QwenImageHostService.Sample(this, wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, shift, cancellationToken);

    public QwenImage21FullDitPlan Plan
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _plan ??= QwenImage21FullDitPlan.LoadFromSafeTensors(_ctx, _filePath);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan?.Dispose();
        _plan = null;
    }
}

/// <summary>Production GPU-backed Qwen3-VL-8B Text Encoder handle wrapping <see cref="Qwen3TextEncoderPlan"/>.</summary>
internal sealed class Qwen3VlTextEncoderHandle : ITextEncoderHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly BpeTokenizer? _tokenizer;
    private Qwen3TextEncoderPlan? _plan;
    private bool _disposed;

    public Qwen3VlTextEncoderHandle(MxContextHandle ctx, string filePath, BpeTokenizer? tokenizer)
    {
        _ctx = ctx;
        _filePath = filePath;
        _tokenizer = tokenizer;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }

    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _plan ??= Qwen3TextEncoderPlan.LoadFromSafeTensors(_ctx, _filePath, Qwen3EncoderConfig.Qwen3Vl8B);
        string formatted = $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        int[] ids = _tokenizer is not null ? _tokenizer.Encode(formatted, 512) : [];
        if (ids.Length == 0) ids = [151644, 872, 198, 151645, 198, 151644, 77091, 198];
        ushort[] hidden = _plan.Encode(ids, enableCudaGraph: true);
        byte[] mask = new byte[ids.Length];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(ids.Length, Qwen3EncoderConfig.Qwen3Vl8B.HiddenDim, hidden, mask);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan?.Dispose();
        _plan = null;
    }
}

/// <summary>Production GPU-backed Qwen-Image 2.1 VAE handle wrapping <see cref="QwenImage21VaeDecoderPlan"/>.</summary>
internal sealed class QwenImage21VaeHandle : IVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly BoundedLruCache<(int H, int W), QwenImage21VaeDecoderPlan> _decoderCache = new(2);
    private bool _disposed;

    public QwenImage21VaeHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }

    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        QwenImage21VaeDecoderPlan plan = _decoderCache.GetOrAdd(
            (latent.Height, latent.Width),
            key => QwenImage21VaeDecoderPlan.LoadAndCompile(_ctx, _filePath, key.H, key.W, enableCudaGraph: true));
        float[] rgb = plan.DecodeRgb(latent.Data);
        return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, rgb);
    }

    public LatentPayload Encode(ImagePayload image) =>
        throw new NotSupportedException("QwenImage21VaeHandle currently implements Decode; Encode is tracked for Image-Edit.");

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
    }
}
