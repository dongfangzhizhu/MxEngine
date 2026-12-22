using MxEngine.Interop;
using MxEngine.Models.ZImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Standalone Z-Image / NitroFusion2 / Nunchaku SVDQ INT4 + ControlNet Union host service
/// (Audit P0-04, P1-03, P2-03). Uses pure-GPU Euler sampling with genuine per-step ControlNet
/// residual hint injection into the Z-Image DiT stream.
/// </summary>
internal static class ZImageHostService
{
    public static LatentPayload Sample(
        MxContextHandle ctx,
        IModelHandle baseZImageHandle,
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
            initialLatent, targetChannels: 16, targetDownsample: 8, targetFamily: "z_image_flux1_ae");
        int latH = targetLatent.Height;
        int latW = targetLatent.Width;
        if (targetLatent.Format.Channels != 16)
        {
            throw new InvalidOperationException(
                $"Z-Image expects 16-channel latents (FLUX.1 AE), got {targetLatent.Format.Channels} channels.");
        }

        // Audit P0-04: real ControlNet Union per-step residual injection into Z-Image DiT.
        ZImageControlNetPlan? controlNet = null;
        Func<float, ushort[]>? controlHintProvider = null;
        try
        {
            if (MossImageHostServices.TryGetModifierString(wrappedModel, "controlnet_patch_path", out string? cnPath) &&
                !string.IsNullOrWhiteSpace(cnPath))
            {
                if (!File.Exists(cnPath))
                {
                    throw new FileNotFoundException($"Z-Image ControlNet Union patch file not found: '{cnPath}'.", cnPath);
                }

                float strength = MossImageHostServices.TryGetModifierFloat(wrappedModel, "controlnet_strength", out float s)
                    ? s
                    : 1.0f;

                if (MathF.Abs(strength) > 1e-6f)
                {
                    if (!MossImageHostServices.TryGetModifierObject(wrappedModel, "control_image", out object? rawImg) ||
                        rawImg is not ImagePayload controlImage)
                    {
                        throw new InvalidOperationException(
                            "Z-Image ControlNet Union requires a non-null control_image (ImagePayload); silent zero-input fallback is prohibited (AGENTS.md C-18).");
                    }

                    int hTok = Math.Max(1, latH / 2);
                    int wTok = Math.Max(1, latW / 2);
                    int imgTok = hTok * wTok;
                    int paddedImgTok = TokenLengthBucketer.Bucketize(imgTok);

                    controlNet = ZImageControlNetPlan.LoadAndCompileForGrid(
                        ctx, cnPath, hTok, wTok, paddedSeqLen: paddedImgTok, enableCudaGraph: true);

                    ushort[] controlPatches = ZImageControlNetPlan.EncodeControlImageToPatches(
                        controlImage.DataNhwc, controlImage.Height, controlImage.Width, latH, latW);
                    ushort[] paddedPatches = new ushort[paddedImgTok * ZImageFullDitPlan.PatchDim];
                    Array.Copy(controlPatches, paddedPatches, Math.Min(controlPatches.Length, paddedPatches.Length));

                    ZImageControlNetPlan cnRef = controlNet;
                    controlHintProvider = sigma =>
                    {
                        float t = sigma * 1000.0f;
                        ushort[] adaln = ConvRotPlanOps.BuildSinusoidalTimestepBf16(t, dim: 256);
                        return cnRef.ForwardHintsScaled(paddedPatches, adaln, strength);
                    };
                }
            }

            float[] sampled = baseZImageHandle switch
            {
                ZImageDitModelHandle ditHandle => ZImageSampling.SampleEuler(
                    ditHandle.Plan,
                    targetLatent.Data,
                    latH,
                    latW,
                    positive.HiddenStatesBf16,
                    positive.SequenceLength,
                    negative.HiddenStatesBf16,
                    negative.SequenceLength,
                    steps,
                    cfgScale,
                    shift,
                    seed,
                    addNoise: true,
                    enableCudaGraph: true,
                    controlHintProvider: controlHintProvider,
                    cancellationToken: cancellationToken),
                ZImageNunchakuDitModelHandle nunchakuHandle => ZImageSampling.SampleEuler(
                    nunchakuHandle.Plan,
                    targetLatent.Data,
                    latH,
                    latW,
                    positive.HiddenStatesBf16,
                    positive.SequenceLength,
                    negative.HiddenStatesBf16,
                    negative.SequenceLength,
                    steps,
                    cfgScale,
                    shift,
                    seed,
                    addNoise: true,
                    enableCudaGraph: true,
                    controlHintProvider: controlHintProvider,
                    cancellationToken: cancellationToken),
                _ => throw new InvalidOperationException($"Unsupported Z-Image handle type: {baseZImageHandle.GetType().Name}"),
            };

            return new LatentPayload(
                targetLatent.Format,
                targetLatent.BatchSize,
                latH,
                latW,
                sampled);
        }
        finally
        {
            controlNet?.Dispose();
        }
    }
}

/// <summary>Production GPU-backed Nunchaku SVDQuant INT4 Z-Image DiT handle wrapping <see cref="ZImageNunchakuSvdqPlan"/>.</summary>
internal sealed class ZImageNunchakuDitModelHandle : IExecutableDiffusionHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private ZImageNunchakuSvdqPlan? _plan;
    private bool _disposed;

    public ZImageNunchakuDitModelHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }
    public string ArchitectureId => "z_image_nunchaku_svdq_int4";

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
        ZImageHostService.Sample(_ctx, this, wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, shift, cancellationToken);

    public ZImageNunchakuSvdqPlan Plan
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _plan ??= ZImageNunchakuSvdqPlan.LoadFromSafeTensors(_ctx, _filePath);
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

/// <summary>Production GPU-backed Z-Image / NitroFusion2 DiT handle wrapping <see cref="ZImageFullDitPlan"/>.</summary>
internal sealed class ZImageDitModelHandle : IExecutableDiffusionHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private ZImageFullDitPlan? _plan;
    private bool _disposed;

    public ZImageDitModelHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }
    public string ArchitectureId => "z_image_nitrofusion2";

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
        ZImageHostService.Sample(_ctx, this, wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, shift, cancellationToken);

    public ZImageFullDitPlan Plan
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _plan ??= ZImageFullDitPlan.LoadFromSafeTensors(_ctx, _filePath);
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

/// <summary>Production GPU-backed Qwen3-4B Text Encoder handle wrapping <see cref="Qwen3TextEncoderPlan"/>.</summary>
internal sealed class Qwen3TextEncoderHandle : ITextEncoderHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly BpeTokenizer? _tokenizer;
    private Qwen3TextEncoderPlan? _plan;
    private bool _disposed;

    public Qwen3TextEncoderHandle(MxContextHandle ctx, string filePath, BpeTokenizer? tokenizer)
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
        _plan ??= Qwen3TextEncoderPlan.LoadFromSafeTensors(_ctx, _filePath, Qwen3EncoderConfig.ZImageQwen34B);
        string formatted = $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        int[] ids = _tokenizer is not null ? _tokenizer.Encode(formatted, 512) : [];
        if (ids.Length == 0) ids = [151644, 872, 198, 151645, 198, 151644, 77091, 198];
        ushort[] hidden = _plan.Encode(ids, enableCudaGraph: true);
        byte[] mask = new byte[ids.Length];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(ids.Length, Qwen3EncoderConfig.ZImageQwen34B.HiddenDim, hidden, mask);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan?.Dispose();
        _plan = null;
    }
}

/// <summary>Production GPU-backed FLUX.1 AE (<c>ae.safetensors</c>) VAE handle wrapping <see cref="Flux1AeDecoderPlan"/>.</summary>
internal sealed class Flux1AeVaeHandle : IVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private ResidentWeightStore? _weights;
    private readonly BoundedLruCache<(int H, int W), Flux1AeDecoderPlan> _decoderCache = new(2);
    private bool _disposed;

    public Flux1AeVaeHandle(MxContextHandle ctx, string filePath)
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
        _weights ??= ResidentWeightStore.LoadFromSafeTensors(
            _ctx, _filePath, tensorFilter: k => k.StartsWith("decoder.", StringComparison.Ordinal));
        Flux1AeDecoderPlan plan = _decoderCache.GetOrAdd(
            (latent.Height, latent.Width),
            key => Flux1AeDecoderPlan.Compile(_ctx, _weights, key.H, key.W, enableCudaGraph: true));
        float[] rgb = plan.Decode(latent.Data);
        return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, rgb);
    }

    public LatentPayload Encode(ImagePayload image) =>
        throw new NotSupportedException("Flux1AeVaeHandle currently implements Decode; Encode is tracked for Img2Img.");

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
        _weights?.Dispose();
        _weights = null;
    }
}
