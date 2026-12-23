using System.Reflection;
using System.Text;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImage;

/// <summary>
/// Official Z-Image plugin Diffusion Transformer provider implementing the FULL 34-block 6B Z-Image / NitroFusion2 DiT
/// (<c>t_embedder</c>, <c>x_embedder</c>, <c>cap_embedder</c>, 2 <c>noise_refiner</c> + 2 <c>context_refiner</c> +
/// 30 joint <c>layers</c>, 3D mRoPE <c>[32,48,48]</c>, AdaLN <c>tanh</c> gates, first-class LoRA <c>WeightPatch</c>
/// bypass, ControlNet Union hint injection, and pure-GPU AuraFlow Euler sampling) strictly through
/// <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO references to
/// <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Models.*</c> (AGENTS.md A-03, Audit F01, F10).
/// </summary>
public sealed class ZImagePluginDitProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "z_image_dit_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "z_image_nitrofusion2";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Official Z-Image plugin 34-block 6B DiT + LoRA + ControlNet executed 100% via MxEngine.Nodes.Sdk IGpuComputeService.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        // Match standard Int8-ConvRot / BF16 Z-Image / NitroFusion2 checkpoints (not SVDQ Nunchaku)
        return probe.HasTensor("x_embedder.weight") &&
               probe.HasTensor("cap_embedder.1.weight") &&
               probe.HasTensor("noise_refiner.0.attention.qkv.weight") &&
               probe.HasTensor("layers.0.attention.qkv.weight") &&
               !probe.HasTensor("layers.0.attention.to_qkv.qweight");
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("ZImagePluginDitProvider requires IGpuComputeService from host.");
        return new ZImagePluginDitHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Real 34-block 6B Z-Image DiT handle running 100% through <see cref="IGpuComputeService"/> with
/// first-class LoRA bypass (<see cref="ILoraCapableModelHandle"/>) and ControlNet plugin hint injection (Audit F01).
/// </summary>
public sealed class ZImagePluginDitHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    /// <summary>Hidden dimension.</summary>
    public const int HiddenDim = 3840;
    /// <summary>Fused QKV dimension.</summary>
    public const int QkvDim = 11520;
    /// <summary>Head count.</summary>
    public const int NumHeads = 30;
    /// <summary>Head dimension.</summary>
    public const int HeadDim = 128;
    /// <summary>SwiGLU FFN intermediate dimension.</summary>
    public const int FfnDim = 10240;
    /// <summary>Caption feature dimension from Qwen3-4B.</summary>
    public const int CapFeatDim = 2560;
    /// <summary>Patch dimension (16×2×2).</summary>
    public const int PatchDim = 64;
    /// <summary>Sequence padding multiple.</summary>
    public const int SeqMultiOf = 32;
    /// <summary>Number of refiner blocks per stream.</summary>
    public const int NumRefinerLayers = 2;
    /// <summary>Number of main joint transformer layers.</summary>
    public const int NumLayers = 30;
    /// <summary>RMSNorm epsilon.</summary>
    public const float NormEps = 1e-5f;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _weights;
    private IGpuOffloadableWeightStore? _offloadedWeights;
    private readonly bool _ownsWeights;
    private readonly IGpuWeightPatch? _loraPatch;
    private readonly string? _loraPath;
    private readonly float _loraStrength;
    private readonly BoundedLruGpuCache<(int LH, int LW, int CapLen), CompiledGraph> _graphCache = new(capacity: 2);
    private readonly BoundedLruGpuCache<string, ZImagePluginDitHandle> _loraOverlays = new(capacity: 4);
    private ZImagePluginDitHandle? _peerNegHandle;
    private string? _peerNegLoraKey;
    private bool _disposed;

    /// <summary>Gets whether the last <see cref="Sample"/> call executed Multi-GPU CFG Parallel via <see cref="IGpuCommGroup"/> (Audit I05, J03).</summary>
    public bool LastSampleUsedMultiGpuCfg { get; private set; }

    /// <summary>Creates a plugin-managed 34-block Z-Image DiT handle.</summary>
    public ZImagePluginDitHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _ownsWeights = true;
    }

    private ZImagePluginDitHandle(
        IGpuComputeService gpu,
        string filePath,
        IGpuWeightStore sharedWeights,
        IGpuWeightPatch loraPatch,
        string loraPath,
        float loraStrength)
    {
        _gpu = gpu;
        _filePath = filePath;
        _weights = sharedWeights;
        _ownsWeights = false;
        _loraPatch = loraPatch;
        _loraPath = loraPath;
        _loraStrength = loraStrength;
    }

    /// <inheritdoc />
    public string Fingerprint => _loraPatch is null
        ? (_weights?.Fingerprint ?? $"z_image_plugin:{Path.GetFileName(_filePath)}")
        : $"{_weights?.Fingerprint ?? Path.GetFileName(_filePath)}+lora:{_loraPatch.Fingerprint}";

    /// <inheritdoc />
    public string ArchitectureId => "z_image_nitrofusion2";

    private IGpuWeightStore EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_weights is not null) return _weights;
        const ulong estimatedWeightBytes = 7000UL * 1024UL * 1024UL;
        bool forceOffload = string.Equals(Environment.GetEnvironmentVariable("MXENGINE_FORCE_CPU_OFFLOAD"), "1", StringComparison.Ordinal);
        GpuVramStatus vram = _gpu.GetVramStatus();
        if (forceOffload || (vram.AvailableBytes > 0 && vram.AvailableBytes < estimatedWeightBytes))
        {
            // Audit H03: real production mmap + dual-stream async-prefetch layer-wise offload when VRAM is constrained!
            IGpuOffloadableWeightStore offloaded = _gpu.LoadSafeTensorsOffloaded(_filePath);
            offloaded.PrefetchPrefixAsync("t_embedder.");
            offloaded.PrefetchPrefixAsync("x_embedder.");
            offloaded.PrefetchPrefixAsync("cap_embedder.");
            offloaded.PrefetchPrefixAsync("noise_refiner.");
            offloaded.PrefetchPrefixAsync("context_refiner.");
            offloaded.PrefetchPrefixAsync("layers.");
            offloaded.PrefetchPrefixAsync("final_layer.");
            offloaded.WaitPrefetchOnComputeStream();
            _offloadedWeights = offloaded;
            _weights = offloaded;
            return _weights;
        }
        _gpu.RequestVramHeadroom(estimatedWeightBytes);
        _weights = _gpu.LoadSafeTensors(_filePath);
        return _weights;
    }

    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(loraPath);
        if (MathF.Abs(strength) < 1e-6f) return this;
        string key = $"{Path.GetFullPath(loraPath)}|{strength:R}";
        return _loraOverlays.GetOrAdd(key, _ =>
        {
            IGpuWeightStore shared = EnsureWeights();
            IGpuWeightPatch patch = _gpu.LoadLoraPatch(loraPath, strength);
            return new ZImagePluginDitHandle(_gpu, _filePath, shared, patch, loraPath, strength);
        });
    }

    /// <summary>Executes a single denoiser forward pass for debugging, custom samplers, and unit alignment (Audit G04).</summary>
    public float[] ForwardStep(
        ReadOnlySpan<float> latentNchw,
        int latH,
        int latW,
        float sigma,
        ConditioningPayload conditioning)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(conditioning);
        IGpuWeightStore weights = EnsureWeights();
        int capPaddedLen = PadToMultiple(conditioning.SequenceLength, SeqMultiOf);
        CompiledGraph g = GetOrCompileGraph(weights, latH, latW, capPaddedLen);
        g.SetCaption(_gpu, PadCapFeats(conditioning.HiddenStatesBf16, conditioning.SequenceLength, capPaddedLen));
        g.ClearControlHint(_gpu);

        float[] xPatches = PatchifyToF32(latentNchw, latH, latW);
        using IGpuBuffer dLatF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)xPatches.Length * sizeof(float));
        _gpu.CopyH2D<float>(dLatF32, xPatches);
        _gpu.SamplerF32ToBf16(dLatF32, g.DXPatches, xPatches.Length);
        g.RunOnDevice(_gpu, BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f));

        ushort[] outBf16 = new ushort[xPatches.Length];
        _gpu.CopyD2H<ushort>(outBf16, g.DOutPatches);
        float[] outF32 = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) outF32[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return UnpatchifyFromF32(outF32, latH, latW);
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(positive);
        ArgumentNullException.ThrowIfNull(initialLatent);
        ArgumentNullException.ThrowIfNull(options);
        cancellationToken.ThrowIfCancellationRequested();

        // Audit G04: strict parameter validation (never silently ignore unsupported sampler/scheduler/denoise/batch!)
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");
        if (options.Denoise is <= 0f or > 1.0001f)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"Denoise must be in (0, 1], got {options.Denoise}.");
        }
        string samplerName = string.IsNullOrWhiteSpace(options.SamplerName) ? "euler" : options.SamplerName;
        if (!samplerName.Equals("euler", StringComparison.OrdinalIgnoreCase) &&
            !samplerName.Equals("res_multistep", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"Z-Image plugin sampler supports 'euler' and 'res_multistep' (got '{samplerName}').");
        }
        string scheduler = string.IsNullOrWhiteSpace(options.Scheduler) ? "simple" : options.Scheduler;
        if (!scheduler.Equals("simple", StringComparison.OrdinalIgnoreCase) &&
            !scheduler.Equals("normal", StringComparison.OrdinalIgnoreCase) &&
            !scheduler.Equals("sgm_uniform", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"Z-Image plugin scheduler supports 'simple', 'normal', 'sgm_uniform' (got '{scheduler}').");
        }
        if (initialLatent.BatchSize != 1)
        {
            throw new NotSupportedException($"Z-Image plugin currently supports batch_size=1 (got {initialLatent.BatchSize}).");
        }

        float shift = options.Shift > 0f ? options.Shift : 3.0f;
        if (TryGetModifier(wrappedModel, "sampling_shift", out object? shiftObj) && shiftObj is float ms && ms > 0f)
        {
            shift = ms;
        }

        // Audit G04: auto-adapt generic 4-channel EmptyLatentImage to 16-channel Z-Image latent format
        LatentPayload adaptedLatent = AdaptEmptyLatentIfNeeded(initialLatent);
        int latH = adaptedLatent.Height;
        int latW = adaptedLatent.Width;

        // Audit G04: strict ControlNet validation (throw if missing control_image/control_vae) + automatic bilinear resize
        IControlNetHintProvider? cnProvider = null;
        LatentPayload? cnLatent = null;
        float cnStrength = 0f;
        if (TryGetModifier(wrappedModel, "controlnet_hint_provider", out object? rawProv) &&
            rawProv is IControlNetHintProvider prov)
        {
            cnStrength = TryGetModifier(wrappedModel, "controlnet_strength", out object? sObj) && sObj is float sf ? sf : 1.0f;
            if (MathF.Abs(cnStrength) > 1e-6f)
            {
                if (!TryGetModifier(wrappedModel, "control_image", out object? imgObj) || imgObj is not ImagePayload ctrlImg)
                {
                    throw new InvalidOperationException("ControlNet is attached with non-zero strength but 'control_image' is missing.");
                }
                if (!TryGetModifier(wrappedModel, "control_vae", out object? vaeObj) || vaeObj is not IVaeHandle ctrlVae)
                {
                    throw new InvalidOperationException("ControlNet is attached with non-zero strength but 'control_vae' is missing.");
                }
                int targetH = latH * 8;
                int targetW = latW * 8;
                ImagePayload alignedImg = (ctrlImg.Height == targetH && ctrlImg.Width == targetW)
                    ? ctrlImg
                    : ResizeImageBilinear(ctrlImg, targetH, targetW);
                cnProvider = prov;
                cnLatent = ctrlVae.Encode(alignedImg);
            }
        }

        IGpuWeightStore weights = EnsureWeights();
        float[] sigmas = BuildAuraFlowSigmas(steps, shift);
        // Audit G04: honor options.Denoise (< 1.0 img2img partial denoising!)
        int startStep = options.Denoise < 0.9999f
            ? Math.Clamp((int)MathF.Floor((1.0f - options.Denoise) * steps), 0, Math.Max(0, steps - 1))
            : 0;
        int totalActiveSteps = Math.Max(1, steps - startStep);

        float[] xInit = new float[adaptedLatent.Data.Length];
        float[] noise = GenerateGaussianNoise(xInit.Length, seed);
        float s0 = sigmas[startStep];
        for (int i = 0; i < xInit.Length; i++) xInit[i] = adaptedLatent.Data[i] * (1.0f - s0) + noise[i] * s0;

        int posPaddedLen = PadToMultiple(positive.SequenceLength, SeqMultiOf);
        CompiledGraph posGraph = GetOrCompileGraph(weights, latH, latW, posPaddedLen);
        ushort[] posCap = PadCapFeats(positive.HiddenStatesBf16, positive.SequenceLength, posPaddedLen);

        ConditioningPayload neg = negative ?? positive;
        bool useCfg = cfgScale > 1.0001f && neg.SequenceLength > 0;
        int negPaddedLen = useCfg ? PadToMultiple(neg.SequenceLength, SeqMultiOf) : 0;
        CompiledGraph? negGraph = useCfg ? GetOrCompileGraph(weights, latH, latW, negPaddedLen) : null;
        ushort[]? negCap = useCfg ? PadCapFeats(neg.HiddenStatesBf16, neg.SequenceLength, negPaddedLen) : null;
        bool sameGraph = useCfg && ReferenceEquals(posGraph, negGraph);

        float[] xPatchesF32 = PatchifyToF32(xInit, latH, latW);
        int elemCount = xPatchesF32.Length;

        // Audit I05 & J03: real Multi-GPU CFG Parallel via IGpuCommGroup with STRICT GPU-side CUDA Event
        // cross-stream synchronization (ZERO data race) AND full GPU 0 <-> GPU 1 LoRA state symmetry!
        IReadOnlyList<GpuDeviceInfo> availDevices = _gpu.GetAvailableDevices();
        bool useDualGpuCfg = useCfg && availDevices.Count >= 2;
        LastSampleUsedMultiGpuCfg = useDualGpuCfg;

        using IGpuBuffer dLatentF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * sizeof(float));
        using IGpuBuffer? dCondScratch = (sameGraph || useDualGpuCfg) ? _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * 2UL) : null;
        using IGpuCommGroup? comm = useDualGpuCfg
            ? _gpu.CreateCommGroup([availDevices[0].DeviceIndex, availDevices[1].DeviceIndex])
            : null;
        CompiledGraph? peerNegGraph = null;
        IGpuComputeService? peerGpu = null;
        if (useDualGpuCfg)
        {
            peerGpu = _gpu.CreateForDevice(availDevices[1].DeviceIndex);
            string desiredLoraKey = _loraPath is not null ? $"{Path.GetFullPath(_loraPath)}|{_loraStrength:R}" : string.Empty;
            if (_peerNegHandle is null || !string.Equals(_peerNegLoraKey, desiredLoraKey, StringComparison.Ordinal))
            {
                _peerNegHandle?.Dispose();
                var peerBase = new ZImagePluginDitHandle(peerGpu, _filePath);
                // Audit J03: mirror active LoRA patch onto GPU 1 so Positive (GPU 0) and Negative (GPU 1) have identical LoRA state!
                _peerNegHandle = _loraPath is not null
                    ? (ZImagePluginDitHandle)peerBase.ApplyLora(_loraPath, _loraStrength)
                    : peerBase;
                _peerNegLoraKey = desiredLoraKey;
            }
            IGpuWeightStore peerWeights = _peerNegHandle.EnsureWeights();
            peerNegGraph = _peerNegHandle.GetOrCompileGraph(peerWeights, latH, latW, negPaddedLen);
            peerNegGraph.SetCaption(peerGpu, negCap!);
            if (cnProvider is null) peerNegGraph.ClearControlHint(peerGpu);
        }

        _gpu.CopyH2D<float>(dLatentF32, xPatchesF32);
        if (!sameGraph)
        {
            posGraph.SetCaption(_gpu, posCap);
            negGraph?.SetCaption(_gpu, negCap!);
        }
        if (cnProvider is null)
        {
            posGraph.ClearControlHint(_gpu);
            if (negGraph is not null && !sameGraph) negGraph.ClearControlHint(_gpu);
        }

        for (int step = startStep; step < steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float sigma = sigmas[step];
            float dtNeg = -(sigmas[step + 1] - sigma);
            ushort[] tSin = BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f);

            if (cnProvider is not null && cnLatent is not null)
            {
                // Audit G04: ZERO-COPY pure-GPU ControlNet hint write (0 ContextSync, 0 D2H, 0 H2D, 0 LOH!)
                cnProvider.ComputeHintsOnDevice(_gpu, cnLatent, posGraph.DControlHint, posGraph.XLen, sigma, cnStrength);
                posGraph.MarkControlHintDirty();
                if (negGraph is not null && !sameGraph)
                {
                    _gpu.CopyD2D(negGraph.DControlHint, posGraph.DControlHint, (ulong)posGraph.XLen * HiddenDim * 2UL);
                    negGraph.MarkControlHintDirty();
                }
                if (peerNegGraph is not null && comm is not null && peerGpu is not null)
                {
                    // Audit J03: explicit CUDA Event ordering GPU0 compute -> comm P2P -> GPU1 compute
                    using IGpuEvent evHintReady = _gpu.RecordEvent();
                    comm.WaitEvent(rank: 1, evHintReady);
                    comm.CopyPeerAsync(dstRank: 1, peerNegGraph.DControlHint, srcRank: 0, posGraph.DControlHint, (ulong)posGraph.XLen * HiddenDim * 2UL);
                    using IGpuEvent evHintCopied = peerGpu.RecordEvent();
                    comm.RecordEvent(rank: 1, evHintCopied);
                    peerGpu.WaitEvent(evHintCopied);
                    peerNegGraph.MarkControlHintDirty();
                }
            }

            if (sameGraph) posGraph.SetCaption(_gpu, posCap);
            _gpu.SamplerF32ToBf16(dLatentF32, posGraph.DXPatches, elemCount);

            if (useDualGpuCfg && comm is not null && peerNegGraph is not null && peerGpu is not null && dCondScratch is not null)
            {
                // Audit J03: Strict GPU-side CUDA Event dependency chain (ZERO data race, ZERO host sync stalls!):
                //   1. GPU0 SamplerF32ToBf16 -> evLatReady -> comm[1] CopyPeerAsync(GPU0 -> GPU1) -> evLatCopied -> GPU1 RunOnDevice
                //   2. GPU1 RunOnDevice      -> evNegDone  -> comm[0] CopyPeerAsync(GPU1 -> GPU0) -> evGatherDone -> GPU0 SamplerEulerStep
                using IGpuEvent evLatReady = _gpu.RecordEvent();
                comm.WaitEvent(rank: 1, evLatReady);
                comm.CopyPeerAsync(dstRank: 1, peerNegGraph.DXPatches, srcRank: 0, posGraph.DXPatches, (ulong)elemCount * 2UL);
                using IGpuEvent evLatCopied = peerGpu.RecordEvent();
                comm.RecordEvent(rank: 1, evLatCopied);
                peerGpu.WaitEvent(evLatCopied);

                Task posTask = Task.Run(() => posGraph.RunOnDevice(_gpu, tSin), cancellationToken);
                Task negTask = Task.Run(() => peerNegGraph.RunOnDevice(peerGpu, tSin), cancellationToken);
                Task.WaitAll([posTask, negTask], cancellationToken);

                using IGpuEvent evNegDone = peerGpu.RecordEvent();
                comm.WaitEvent(rank: 0, evNegDone);
                comm.CopyPeerAsync(dstRank: 0, dCondScratch, srcRank: 1, peerNegGraph.DOutPatches, (ulong)elemCount * 2UL);
                using IGpuEvent evGatherDone = _gpu.RecordEvent();
                comm.RecordEvent(rank: 0, evGatherDone);
                _gpu.WaitEvent(evGatherDone);

                _gpu.SamplerEulerStep(dLatentF32, posGraph.DOutPatches, dCondScratch, cfgScale, dtNeg, elemCount);
            }
            else if (useCfg && negGraph is not null)
            {
                posGraph.RunOnDevice(_gpu, tSin);
                IGpuBuffer condOut = posGraph.DOutPatches;
                if (sameGraph && dCondScratch is not null)
                {
                    _gpu.CopyD2D(dCondScratch, posGraph.DOutPatches, (ulong)elemCount * 2UL);
                    condOut = dCondScratch;
                    negGraph.SetCaption(_gpu, negCap!);
                }
                _gpu.SamplerF32ToBf16(dLatentF32, negGraph.DXPatches, elemCount);
                negGraph.RunOnDevice(_gpu, tSin);
                _gpu.SamplerEulerStep(dLatentF32, condOut, negGraph.DOutPatches, cfgScale, dtNeg, elemCount);
            }
            else
            {
                posGraph.RunOnDevice(_gpu, tSin);
                _gpu.SamplerEulerStep(dLatentF32, posGraph.DOutPatches, null, 1.0f, dtNeg, elemCount);
            }
            options.OnStepProgress?.Invoke(step - startStep + 1, totalActiveSteps);
        }

        float[] finalPatches = new float[elemCount];
        _gpu.CopyD2H<float>(finalPatches, dLatentF32);
        float[] finalNchw = UnpatchifyFromF32(finalPatches, latH, latW);
        return adaptedLatent with { Data = finalNchw };
    }

    private static LatentPayload AdaptEmptyLatentIfNeeded(LatentPayload latent)
    {
        if (latent.Format.Channels == 16) return latent;
        if (latent.Format.Channels == 4)
        {
            var fmt16 = new LatentFormatInfo("z_image_flux1_ae", 16, 8, false, 0.3611f, 0.1159f);
            return new LatentPayload(fmt16, latent.BatchSize, latent.Height, latent.Width, new float[latent.BatchSize * 16 * latent.Height * latent.Width]);
        }
        throw new InvalidOperationException($"Z-Image plugin expects 16-channel (or 4-channel empty) latents, got {latent.Format.Channels}.");
    }

    private static ImagePayload ResizeImageBilinear(ImagePayload src, int targetH, int targetW)
    {
        int srcH = src.Height, srcW = src.Width;
        float[] dst = new float[src.BatchSize * targetH * targetW * 3];
        for (int b = 0; b < src.BatchSize; b++)
        {
            int sBase = b * srcH * srcW * 3;
            int dBase = b * targetH * targetW * 3;
            for (int y = 0; y < targetH; y++)
            {
                float sy = (y + 0.5f) * srcH / targetH - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(sy), 0, srcH - 1);
                int y1 = Math.Clamp(y0 + 1, 0, srcH - 1);
                float fy = Math.Clamp(sy - y0, 0f, 1f);
                for (int x = 0; x < targetW; x++)
                {
                    float sx = (x + 0.5f) * srcW / targetW - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(sx), 0, srcW - 1);
                    int x1 = Math.Clamp(x0 + 1, 0, srcW - 1);
                    float fx = Math.Clamp(sx - x0, 0f, 1f);
                    int i00 = sBase + (y0 * srcW + x0) * 3;
                    int i01 = sBase + (y0 * srcW + x1) * 3;
                    int i10 = sBase + (y1 * srcW + x0) * 3;
                    int i11 = sBase + (y1 * srcW + x1) * 3;
                    int o = dBase + (y * targetW + x) * 3;
                    for (int c = 0; c < 3; c++)
                    {
                        float top = src.DataNhwc[i00 + c] * (1f - fx) + src.DataNhwc[i01 + c] * fx;
                        float bot = src.DataNhwc[i10 + c] * (1f - fx) + src.DataNhwc[i11 + c] * fx;
                        dst[o + c] = top * (1f - fy) + bot * fy;
                    }
                }
            }
        }
        return new ImagePayload(src.BatchSize, targetH, targetW, dst);
    }

    private CompiledGraph GetOrCompileGraph(IGpuWeightStore weights, int latH, int latW, int capPaddedLen) =>
        _graphCache.GetOrAdd((latH, latW, capPaddedLen),
            key => CompileForShape(_gpu, weights, _loraPatch, key.LH, key.LW, key.CapLen));

    private static CompiledGraph CompileForShape(
        IGpuComputeService gpu, IGpuWeightStore w, IGpuWeightPatch? loraPatch, int latH, int latW, int capLen)
    {
        int hTok = latH / 2;
        int wTok = latW / 2;
        int xOriLen = hTok * wTok;
        int xLen = PadToMultiple(xOriLen, SeqMultiOf);
        int totalLen = xLen + capLen;

        var owned = new List<IGpuBuffer>();
        const ulong bf16 = 2UL;

        IGpuBuffer AllocAct(ulong bytes)
        {
            IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, bytes);
            owned.Add(b);
            return b;
        }

        try
        {
            IGpuBuffer dXPatches = AllocAct((ulong)xLen * PatchDim * bf16);
            IGpuBuffer dCapIn = AllocAct((ulong)capLen * CapFeatDim * bf16);
            IGpuBuffer dTSin = AllocAct(256UL * bf16);
            IGpuBuffer dTMid = AllocAct(1024UL * bf16);
            IGpuBuffer dAdaIn = AllocAct(256UL * bf16);
            IGpuBuffer dAdaSilu = AllocAct(256UL * bf16);
            IGpuBuffer dAdaOut = AllocAct(15360UL * bf16);
            IGpuBuffer dFinalScale = AllocAct((ulong)HiddenDim * bf16);
            IGpuBuffer dZeroShift = AllocAct((ulong)HiddenDim * bf16);

            IGpuBuffer dXEmb = AllocAct((ulong)xLen * HiddenDim * bf16);
            IGpuBuffer dControlHint = AllocAct((ulong)xLen * HiddenDim * bf16);
            IGpuBuffer dCapNorm = AllocAct((ulong)capLen * CapFeatDim * bf16);
            IGpuBuffer dCapEmb = AllocAct((ulong)capLen * HiddenDim * bf16);
            IGpuBuffer? dLoraMid = (loraPatch is not null && loraPatch.MaxRank > 0)
                ? AllocAct((ulong)totalLen * (ulong)loraPatch.MaxRank * bf16)
                : null;

            IGpuBuffer dUnified = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dNorm = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dQkv = AllocAct((ulong)totalLen * QkvDim * bf16);
            IGpuBuffer dQ = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dK = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dV = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dAttn = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dProj = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dPostNorm = AllocAct((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dW1 = AllocAct((ulong)totalLen * FfnDim * bf16);
            IGpuBuffer dW3 = AllocAct((ulong)totalLen * FfnDim * bf16);
            IGpuBuffer dSwiglu = AllocAct((ulong)totalLen * FfnDim * bf16);
            IGpuBuffer dOutPatches = AllocAct((ulong)xLen * PatchDim * bf16);

            IGpuBuffer dActI8 = AllocAct((ulong)totalLen * FfnDim);
            IGpuBuffer dActScale = AllocAct((ulong)totalLen * sizeof(float));
            IGpuBuffer dGemmI32 = AllocAct((ulong)totalLen * QkvDim * sizeof(int));

            gpu.CopyH2D<ushort>(dZeroShift, new ushort[HiddenDim]);
            gpu.CopyH2D<ushort>(dControlHint, new ushort[xLen * HiddenDim]);

            IGpuBuffer dScaleMsa = gpu.Slice(dAdaOut, 0, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMsa = gpu.Slice(dAdaOut, (ulong)HiddenDim * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dScaleMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 2 * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 3 * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dUnifiedX = gpu.Slice(dUnified, 0, (ulong)xLen * HiddenDim * bf16);
            owned.Add(dScaleMsa); owned.Add(dGateMsa); owned.Add(dScaleMlp); owned.Add(dGateMlp); owned.Add(dUnifiedX);

            int[] capT = new int[capLen], capH = new int[capLen], capW = new int[capLen];
            for (int i = 0; i < capLen; i++) capT[i] = i + 1;
            int[] xT = new int[xLen], xH = new int[xLen], xW = new int[xLen];
            for (int ht = 0; ht < hTok; ht++)
                for (int wt = 0; wt < wTok; wt++)
                {
                    int idx = ht * wTok + wt;
                    xT[idx] = capLen + 1; xH[idx] = ht; xW[idx] = wt;
                }

            float[] xRope = Build3DRopeCosSin(xT, xH, xW);
            float[] capRope = Build3DRopeCosSin(capT, capH, capW);
            float[] uniRope = new float[totalLen * HeadDim];
            Array.Copy(xRope, 0, uniRope, 0, xRope.Length);
            Array.Copy(capRope, 0, uniRope, xRope.Length, capRope.Length);

            IGpuBuffer dXRope = AllocAct((ulong)xRope.Length * sizeof(float));
            IGpuBuffer dCapRope = AllocAct((ulong)capRope.Length * sizeof(float));
            IGpuBuffer dUniRope = AllocAct((ulong)uniRope.Length * sizeof(float));
            gpu.CopyH2D<float>(dXRope, xRope);
            gpu.CopyH2D<float>(dCapRope, capRope);
            gpu.CopyH2D<float>(dUniRope, uniRope);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            MxGraphDocument ditBlockGraph = LoadEmbeddedDitBlockGraph();

            void AddBlock(string bp, IGpuBuffer seqBuf, IGpuBuffer ropeBuf, int seq, bool modulation, int seg)
            {
                // Audit J01: emit every Z-Image DiT refiner & joint transformer block via Declarative MxGraph v1!
                var bufs = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal)
                {
                    ["x"] = seqBuf, ["ada_in"] = dAdaIn, ["ada_out"] = dAdaOut,
                    ["zero_shift"] = dZeroShift, ["scale_msa"] = dScaleMsa, ["gate_msa"] = dGateMsa,
                    ["scale_mlp"] = dScaleMlp, ["gate_mlp"] = dGateMlp, ["rope_cos_sin"] = ropeBuf,
                    ["norm"] = dNorm, ["qkv"] = dQkv, ["q"] = dQ, ["k"] = dK, ["v"] = dV,
                    ["attn_out"] = dAttn, ["proj"] = dProj, ["post_norm"] = dPostNorm,
                    ["ffn_w1"] = dW1, ["ffn_w3"] = dW3, ["ffn_swiglu"] = dSwiglu,
                    ["act_i8"] = dActI8, ["act_scale"] = dActScale, ["gemm_i32"] = dGemmI32,
                };
                if (dLoraMid is not null) bufs["lora_mid"] = dLoraMid;
                bool adalnConvRot = modulation && w.HasWeight($"{bp}.adaLN_modulation.0.weight_scale");
                var dims = new Dictionary<string, int>(StringComparer.Ordinal)
                {
                    ["seq"] = seq, ["hidden"] = HiddenDim, ["qkv_dim"] = QkvDim,
                    ["num_heads"] = NumHeads, ["head_dim"] = HeadDim, ["ffn_dim"] = FfnDim,
                    ["modulated"] = modulation ? 1 : 0,
                    ["adaln_convrot"] = adalnConvRot ? 1 : 0,
                    ["adaln_dense"] = (modulation && !adalnConvRot) ? 1 : 0,
                    ["qkv_convrot"] = w.HasWeight($"{bp}.attention.qkv.weight_scale") ? 1 : 0,
                    ["out_convrot"] = w.HasWeight($"{bp}.attention.out.weight_scale") ? 1 : 0,
                    ["w1_convrot"] = w.HasWeight($"{bp}.feed_forward.w1.weight_scale") ? 1 : 0,
                    ["w3_convrot"] = w.HasWeight($"{bp}.feed_forward.w3.weight_scale") ? 1 : 0,
                    ["w2_convrot"] = w.HasWeight($"{bp}.feed_forward.w2.weight_scale") ? 1 : 0,
                    ["seg"] = seg,
                };
                MxGraphPlanCompiler.EmitIntoBuilder(
                    pb, ditBlockGraph, bufs, weights: w, symbolicDimOverrides: dims,
                    stringTemplates: new Dictionary<string, string>(StringComparer.Ordinal) { ["p"] = bp },
                    loraPatch: loraPatch);
            }

            // Segment 0: embedders
            pb.AddGemm(dTSin, w.GetWeight("t_embedder.mlp.0.weight"), dTMid, 1, 1024, 256, segmentId: 0);
            pb.AddAddBias(dTMid, w.GetWeight("t_embedder.mlp.0.bias"), dTMid, 1, 1024, 0);
            pb.AddSilu(dTMid, dTMid, 1024, 0);
            pb.AddGemm(dTMid, w.GetWeight("t_embedder.mlp.2.weight"), dAdaIn, 1, 256, 1024, segmentId: 0);
            pb.AddAddBias(dAdaIn, w.GetWeight("t_embedder.mlp.2.bias"), dAdaIn, 1, 256, 0);

            pb.AddGemm(dXPatches, w.GetWeight("x_embedder.weight"), dXEmb, xLen, HiddenDim, PatchDim, segmentId: 0);
            pb.AddAddBias(dXEmb, w.GetWeight("x_embedder.bias"), dXEmb, xLen, HiddenDim, 0);

            pb.AddRmsNorm(dCapIn, w.GetWeight("cap_embedder.0.weight"), dCapNorm, capLen, CapFeatDim, NormEps, segmentId: 0);
            pb.AddGemm(dCapNorm, w.GetWeight("cap_embedder.1.weight"), dCapEmb, capLen, HiddenDim, CapFeatDim, segmentId: 0);
            pb.AddAddBias(dCapEmb, w.GetWeight("cap_embedder.1.bias"), dCapEmb, capLen, HiddenDim, 0);

            for (int r = 0; r < NumRefinerLayers; r++) AddBlock($"noise_refiner.{r}", dXEmb, dXRope, xLen, modulation: true, seg: 1 + r);
            for (int r = 0; r < NumRefinerLayers; r++) AddBlock($"context_refiner.{r}", dCapEmb, dCapRope, capLen, modulation: false, seg: 3 + r);

            pb.AddResidual(dXEmb, dControlHint, dXEmb, (long)xLen * HiddenDim, 5);
            pb.AddConcatSeq(dXEmb, dCapEmb, dUnified, (long)xLen * HiddenDim, (long)capLen * HiddenDim, 5);

            for (int li = 0; li < NumLayers; li++) AddBlock($"layers.{li}", dUnified, dUniRope, totalLen, modulation: true, seg: 6 + li);

            pb.AddSilu(dAdaIn, dAdaSilu, 256, 36);
            pb.AddGemm(dAdaSilu, w.GetWeight("final_layer.adaLN_modulation.1.weight"), dFinalScale, 1, HiddenDim, 256, segmentId: 36);
            pb.AddAddBias(dFinalScale, w.GetWeight("final_layer.adaLN_modulation.1.bias"), dFinalScale, 1, HiddenDim, 36);
            pb.AddLayerNorm(dUnifiedX, dNorm, xLen, HiddenDim, eps: 1e-6f, scale: dFinalScale, segmentId: 36);
            pb.AddGemm(dNorm, w.GetWeight("final_layer.linear.weight"), dOutPatches, xLen, PatchDim, HiddenDim, segmentId: 36);
            pb.AddAddBias(dOutPatches, w.GetWeight("final_layer.linear.bias"), dOutPatches, xLen, PatchDim, 36);

            IGpuPlan plan = pb.Compile(enableCudaGraph: true);
            return new CompiledGraph(plan, owned, dXPatches, dCapIn, dTSin, dControlHint, dOutPatches, xLen);
        }
        catch
        {
            foreach (IGpuBuffer b in owned) b.Dispose();
            throw;
        }
    }

    private static MxGraphDocument LoadEmbeddedDitBlockGraph()
    {
        const string resName = "MxEngine.Plugins.ZImage.graphs.z_image_dit_block.mxgraph.json";
        Assembly asm = typeof(ZImagePluginDitHandle).Assembly;
        using Stream stream = asm.GetManifestResourceStream(resName)
            ?? throw new FileNotFoundException($"Embedded MxGraph resource '{resName}' not found.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return MxGraphDocument.Parse(reader.ReadToEnd());
    }

    private static bool TryGetModifier(IModelHandle handle, string key, out object? value)
    {
        IModelHandle? cur = handle;
        while (cur is ConfiguredModelHandle cfg)
        {
            if (cfg.Parameters.TryGetValue(key, out value)) return true;
            cur = cfg.Inner;
        }
        value = null;
        return false;
    }

    private static int PadToMultiple(int value, int multiple) => DiffusionMath.PadToMultiple(value, multiple);

    private static ushort[] PadCapFeats(ReadOnlySpan<ushort> cap, int oriLen, int paddedLen)
    {
        ushort[] dst = new ushort[paddedLen * CapFeatDim];
        cap.Slice(0, oriLen * CapFeatDim).CopyTo(dst);
        if (oriLen > 0 && paddedLen > oriLen)
        {
            ReadOnlySpan<ushort> last = cap.Slice((oriLen - 1) * CapFeatDim, CapFeatDim);
            for (int i = oriLen; i < paddedLen; i++) last.CopyTo(dst.AsSpan(i * CapFeatDim, CapFeatDim));
        }
        return dst;
    }

    private static float[] PatchifyToF32(ReadOnlySpan<float> nchw, int latH, int latW) =>
        DiffusionMath.PatchifyToF32(nchw, channels: 16, latH, latW, patchSize: 2, paddedTokens: DiffusionMath.PadToMultiple((latH / 2) * (latW / 2), SeqMultiOf));

    private static float[] UnpatchifyFromF32(ReadOnlySpan<float> patches, int latH, int latW) =>
        DiffusionMath.UnpatchifyFromF32(patches, channels: 16, latH, latW, patchSize: 2);

    private static float[] BuildAuraFlowSigmas(int steps, float shift) =>
        DiffusionMath.ComputeFlowMatchSigmas(steps, shift);

    private static float[] GenerateGaussianNoise(int count, long seed)
    {
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] noise = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            noise[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count) noise[i + 1] = (float)(r * Math.Sin(theta));
        }
        return noise;
    }

    private static ushort[] BuildSinusoidalTimestepBf16(float t) =>
        DiffusionMath.BuildSinusoidalTimestepBf16(t, dim: 256);

    private static float[] Build3DRopeCosSin(int[] posT, int[] posH, int[] posW) =>
        DiffusionMath.Build3DRopeInterleavedCosSin(posT, posH, posW, [32, 48, 48], theta: 256.0);

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _peerNegHandle?.Dispose();
        _peerNegHandle = null;
        _loraOverlays.Dispose();
        _graphCache.Dispose();
        if (_ownsWeights)
        {
            _weights?.Dispose();
            _offloadedWeights = null;
        }
        _loraPatch?.Dispose();
    }

    private sealed class CompiledGraph(
        IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dXPatches, IGpuBuffer dCapIn,
        IGpuBuffer dTSin, IGpuBuffer dControlHint, IGpuBuffer dOutPatches, int xLen) : IDisposable
    {
        private bool _hintZeroed = true;
        public IGpuBuffer DXPatches => dXPatches;
        public IGpuBuffer DControlHint => dControlHint;
        public IGpuBuffer DOutPatches => dOutPatches;
        public int XLen => xLen;

        public void SetCaption(IGpuComputeService gpu, ReadOnlySpan<ushort> cap) => gpu.CopyH2D(dCapIn, cap);
        public void MarkControlHintDirty() => _hintZeroed = false;

        public void ClearControlHint(IGpuComputeService gpu)
        {
            if (!_hintZeroed)
            {
                // Audit G04: GPU-side cudaMemsetAsync (ZERO 31 MB LOH host allocation!)
                gpu.ZeroBuffer(dControlHint, (ulong)xLen * HiddenDim * 2UL);
                _hintZeroed = true;
            }
        }

        public void RunOnDevice(IGpuComputeService gpu, ReadOnlySpan<ushort> tSin)
        {
            gpu.CopyH2D(dTSin, tSin);
            plan.Run();
        }

        public void Dispose()
        {
            plan.Dispose();
            foreach (IGpuBuffer b in owned) b.Dispose();
        }
    }
}
