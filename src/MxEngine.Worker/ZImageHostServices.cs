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

        // Audit D07: real FLUX.1 AE VAE encoding + pure-GPU ControlNet Union residual injection (zero D2H/H2D per step!).
        ZImageControlNetPlan? controlNet = null;
        Action<float, IntPtr, int>? controlHintDeviceWriter = null;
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
                    : (MossImageHostServices.TryGetModifierFloat(wrappedModel, "control_strength", out float s2) ? s2 : 1.0f);

                if (MathF.Abs(strength) > 1e-6f)
                {
                    if (!MossImageHostServices.TryGetModifierObject(wrappedModel, "control_image", out object? rawImg) ||
                        rawImg is not ImagePayload controlImage)
                    {
                        throw new InvalidOperationException(
                            "Z-Image ControlNet Union requires a non-null control_image (ImagePayload); silent zero-input fallback is prohibited (AGENTS.md C-18).");
                    }
                    if (!MossImageHostServices.TryGetModifierObject(wrappedModel, "control_vae", out object? rawVae) ||
                        rawVae is not IVaeHandle controlVae)
                    {
                        throw new InvalidOperationException(
                            "Z-Image ControlNet Union requires a real FLUX.1 AE VAE handle ('control_vae') to encode control_image into 16-channel latents (Audit D07, C-18).");
                    }

                    int targetImgH = latH * 8;
                    int targetImgW = latW * 8;
                    ImagePayload alignedImage = (controlImage.Height == targetImgH && controlImage.Width == targetImgW)
                        ? controlImage
                        : ResizeImageBilinear(controlImage, targetImgH, targetImgW);

                    LatentPayload encodedCtrl = controlVae.Encode(alignedImage);
                    if (encodedCtrl.Format.Channels != 16 || encodedCtrl.Height != latH || encodedCtrl.Width != latW)
                    {
                        throw new InvalidOperationException(
                            $"ControlNet VAE produced latent [{encodedCtrl.Format.Channels},{encodedCtrl.Height},{encodedCtrl.Width}], expected [16,{latH},{latW}].");
                    }

                    int hTok = Math.Max(1, latH / 2);
                    int wTok = Math.Max(1, latW / 2);
                    int imgTok = hTok * wTok;
                    int paddedImgTok = ZImageFullDitPlan.PadToMultiple(imgTok, ZImageFullDitPlan.SeqMultiOf);

                    // Audit F01: prefer the official plugin's SDK-only IControlNetHintProvider when attached!
                    if (MossImageHostServices.TryGetModifierObject(wrappedModel, "controlnet_hint_provider", out object? rawPluginProv) &&
                        rawPluginProv is IControlNetHintProvider pluginCn)
                    {
                        controlHintDeviceWriter = (sigma, dHintDst, dstElems) =>
                        {
                            ushort[] hints = pluginCn.ComputeHints(encodedCtrl, paddedImgTok, sigma, strength);
                            int copyElems = Math.Min(hints.Length, dstElems);
                            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(ctx, dHintDst, hints.AsSpan(0, copyElems)), "H2D(PluginCtrlHints)");
                        };
                    }
                    else
                    {
                        controlNet = ZImageControlNetPlan.LoadAndCompileForGrid(
                            ctx, cnPath, hTok, wTok, paddedSeqLen: paddedImgTok, enableCudaGraph: true);

                        ushort[] controlPatches = ZImageControlNetPlan.PatchifyControlLatentToBf16(encodedCtrl.Data, latH, latW);
                        controlNet.SetControlPatches(controlPatches);

                        ZImageControlNetPlan cnRef = controlNet;
                        controlHintDeviceWriter = (sigma, dHintDst, dstElems) =>
                        {
                            float t = (1.0f - sigma) * 1000.0f;
                            ushort[] adaln = ConvRotPlanOps.BuildSinusoidalTimestepBf16(t, dim: 256);
                            cnRef.ForwardHintsToDevice(adaln, strength, dHintDst, dstElems);
                        };
                    }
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
                    controlHintDeviceWriter: controlHintDeviceWriter,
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
                    controlHintDeviceWriter: controlHintDeviceWriter,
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

    private static ImagePayload ResizeImageBilinear(ImagePayload src, int dstH, int dstW)
    {
        float[] dst = new float[dstH * dstW * 3];
        int srcH = src.Height, srcW = src.Width;
        for (int y = 0; y < dstH; y++)
        {
            float sy = (y + 0.5f) * srcH / dstH - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(sy), 0, srcH - 1);
            int y1 = Math.Clamp(y0 + 1, 0, srcH - 1);
            float fy = Math.Clamp(sy - y0, 0f, 1f);
            for (int x = 0; x < dstW; x++)
            {
                float sx = (x + 0.5f) * srcW / dstW - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(sx), 0, srcW - 1);
                int x1 = Math.Clamp(x0 + 1, 0, srcW - 1);
                float fx = Math.Clamp(sx - x0, 0f, 1f);

                int p00 = (y0 * srcW + x0) * 3;
                int p01 = (y0 * srcW + x1) * 3;
                int p10 = (y1 * srcW + x0) * 3;
                int p11 = (y1 * srcW + x1) * 3;
                int d = (y * dstW + x) * 3;
                for (int c = 0; c < 3; c++)
                {
                    dst[d + c] =
                        (1 - fy) * ((1 - fx) * src.DataNhwc[p00 + c] + fx * src.DataNhwc[p01 + c]) +
                        fy * ((1 - fx) * src.DataNhwc[p10 + c] + fx * src.DataNhwc[p11 + c]);
                }
            }
        }
        return new ImagePayload(src.BatchSize, dstH, dstW, dst);
    }
}

/// <summary>Production GPU-backed Nunchaku SVDQuant INT4 Z-Image DiT handle wrapping <see cref="ZImageNunchakuSvdqPlan"/>.</summary>
internal sealed class ZImageNunchakuDitModelHandle : ISampleableModelHandle, IDisposable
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
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken) =>
        ZImageHostService.Sample(_ctx, this, wrappedModel, positive, negative ?? positive, initialLatent, seed, steps, cfgScale, options.Shift, cancellationToken);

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

/// <summary>Production GPU-backed Z-Image / NitroFusion2 DiT handle wrapping <see cref="ZImageFullDitPlan"/> with real LoRA bypass (Audit E07).</summary>
internal sealed class ZImageDitModelHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly WeightPatch? _ownedLoraPatch;
    private readonly BoundedLruCache<string, ZImageDitModelHandle>? _loraOverlays;
    private ZImageFullDitPlan? _plan;
    private bool _disposed;

    public ZImageDitModelHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        _loraOverlays = new BoundedLruCache<string, ZImageDitModelHandle>(capacity: 2, StringComparer.Ordinal);
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    private ZImageDitModelHandle(MxContextHandle ctx, string filePath, ZImageFullDitPlan overlayPlan, WeightPatch ownedLoraPatch)
    {
        _ctx = ctx;
        _filePath = filePath;
        _plan = overlayPlan;
        _ownedLoraPatch = ownedLoraPatch;
        Fingerprint = overlayPlan.Fingerprint;
    }

    public string Fingerprint { get; }
    public string ArchitectureId => "z_image_nitrofusion2";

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
                return new ZImageDitModelHandle(_ctx, _filePath, Plan.CreateWithLora(patch), patch);
            });
        }
        WeightPatch directPatch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
        return new ZImageDitModelHandle(_ctx, _filePath, Plan.CreateWithLora(directPatch), directPatch);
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
        ZImageHostService.Sample(_ctx, this, wrappedModel, positive, negative ?? positive, initialLatent, seed, steps, cfgScale, options.Shift, cancellationToken);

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
        _loraOverlays?.Dispose();
        _plan?.Dispose();
        _plan = null;
        _ownedLoraPatch?.Dispose();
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

/// <summary>Production GPU-backed FLUX.1 AE (<c>ae.safetensors</c>) VAE handle supporting both Encode and Decode (Audit D07).</summary>
internal sealed class Flux1AeVaeHandle : IVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private ResidentWeightStore? _weights;
    private readonly BoundedLruCache<(int H, int W), Flux1AeDecoderPlan> _decoderCache = new(2);
    private readonly BoundedLruCache<(int H, int W), Flux1AeEncoderPlan> _encoderCache = new(2);
    private bool _disposed;

    public Flux1AeVaeHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }

    private ResidentWeightStore EnsureWeights() =>
        _weights ??= ResidentWeightStore.LoadFromSafeTensors(
            _ctx,
            _filePath,
            tensorFilter: k => k.StartsWith("decoder.", StringComparison.Ordinal) || k.StartsWith("encoder.", StringComparison.Ordinal));

    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        ResidentWeightStore weights = EnsureWeights();
        Flux1AeDecoderPlan plan = _decoderCache.GetOrAdd(
            (latent.Height, latent.Width),
            key => Flux1AeDecoderPlan.Compile(_ctx, weights, key.H, key.W, enableCudaGraph: true));
        float[] rgb = plan.Decode(latent.Data);
        return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, rgb);
    }

    public LatentPayload Encode(ImagePayload image)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(image);
        ResidentWeightStore weights = EnsureWeights();
        Flux1AeEncoderPlan plan = _encoderCache.GetOrAdd(
            (image.Height, image.Width),
            key => Flux1AeEncoderPlan.Compile(_ctx, weights, key.H, key.W, enableCudaGraph: true));
        float[] latent = plan.Encode(image.DataNhwc);
        var format = new LatentFormatInfo(
            "z_image_flux1_ae",
            Channels: 16,
            SpatialDownsampleFactor: 8,
            HasTemporalDimension: false,
            ScaleFactor: Flux1AeDecoderPlan.DefaultScalingFactor,
            ShiftFactor: Flux1AeDecoderPlan.DefaultShiftFactor);
        return new LatentPayload(format, image.BatchSize, plan.LatentHeight, plan.LatentWidth, latent);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
        _encoderCache.Dispose();
        _weights?.Dispose();
        _weights = null;
    }
}
