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

/// <summary>Production GPU-backed Qwen-Image 2.1 DiT handle wrapping <see cref="QwenImage21FullDitPlan"/> with real LoRA bypass (Audit E07).</summary>
internal sealed class QwenImage21DitModelHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly WeightPatch? _ownedLoraPatch;
    private readonly BoundedLruCache<string, QwenImage21DitModelHandle>? _loraOverlays;
    private QwenImage21FullDitPlan? _plan;
    private bool _disposed;

    public QwenImage21DitModelHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        _loraOverlays = new BoundedLruCache<string, QwenImage21DitModelHandle>(capacity: 2, StringComparer.Ordinal);
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    private QwenImage21DitModelHandle(MxContextHandle ctx, string filePath, QwenImage21FullDitPlan overlayPlan, WeightPatch ownedLoraPatch)
    {
        _ctx = ctx;
        _filePath = filePath;
        _plan = overlayPlan;
        _ownedLoraPatch = ownedLoraPatch;
        Fingerprint = overlayPlan.Fingerprint;
    }

    public string Fingerprint { get; }
    public string ArchitectureId => "qwen_image_2_1";

    public IModelHandle ApplyLora(string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(loraPath);
        if (MathF.Abs(strength) < 1e-6f) return this;
        string key = $"{Path.GetFullPath(loraPath)}|{strength:R}";
        if (_loraOverlays is not null)
        {
            return _loraOverlays.GetOrAdd(key, _ =>
            {
                WeightPatch patch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
                return new QwenImage21DitModelHandle(_ctx, _filePath, Plan.CreateWithLora(patch), patch);
            });
        }
        WeightPatch directPatch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
        return new QwenImage21DitModelHandle(_ctx, _filePath, Plan.CreateWithLora(directPatch), directPatch);
    }

    public LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken) =>
        QwenImageHostService.Sample(this, wrappedModel, positive, negative ?? positive, initialLatent, seed, steps, cfgScale, options.Shift, cancellationToken);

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
        _loraOverlays?.Dispose();
        _plan?.Dispose();
        _plan = null;
        _ownedLoraPatch?.Dispose();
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

/// <summary>Production GPU-backed Qwen-Image 2.1 VAE handle wrapping <see cref="QwenImage21VaeDecoderPlan"/> and <see cref="QwenImage21VaeEncoderPlan"/> (Audit G07).</summary>
internal sealed class QwenImage21VaeHandle : IVaeHandle, IDisposable
{
    private static readonly LatentFormatInfo s_qwenLatentFormat = new("qwen_image_2.1", 64, 16, false, 1.0f, 0.0f);

    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly BoundedLruCache<(int H, int W), QwenImage21VaeDecoderPlan> _decoderCache = new(2);
    private readonly BoundedLruCache<(int H, int W), QwenImage21VaeEncoderPlan> _encoderCache = new(2);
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

    public LatentPayload Encode(ImagePayload image)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(image);
        QwenImage21VaeEncoderPlan plan = _encoderCache.GetOrAdd(
            (image.Height, image.Width),
            key => QwenImage21VaeEncoderPlan.LoadAndCompile(_ctx, _filePath, key.H, key.W, enableCudaGraph: true));
        int imgElems = image.Height * image.Width * 3;
        int latElems = 64 * plan.LatentHeight * plan.LatentWidth;
        float[] allLatents = new float[image.BatchSize * latElems];
        for (int b = 0; b < image.BatchSize; b++)
        {
            float[] encoded = plan.EncodeRgb(image.DataNhwc.AsSpan(b * imgElems, imgElems));
            Array.Copy(encoded, 0, allLatents, b * latElems, latElems);
        }
        return new LatentPayload(s_qwenLatentFormat, image.BatchSize, plan.LatentHeight, plan.LatentWidth, allLatents);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
        _encoderCache.Dispose();
    }
}
