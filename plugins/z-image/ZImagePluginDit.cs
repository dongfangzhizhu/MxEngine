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
    private readonly bool _ownsWeights;
    private readonly IGpuWeightPatch? _loraPatch;
    private readonly Dictionary<(int LH, int LW, int CapLen), CompiledGraph> _graphCache = new();
    private readonly Dictionary<string, ZImagePluginDitHandle> _loraOverlays = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <summary>Creates a plugin-managed 34-block Z-Image DiT handle.</summary>
    public ZImagePluginDitHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _ownsWeights = true;
    }

    private ZImagePluginDitHandle(IGpuComputeService gpu, string filePath, IGpuWeightStore sharedWeights, IGpuWeightPatch loraPatch)
    {
        _gpu = gpu;
        _filePath = filePath;
        _weights = sharedWeights;
        _ownsWeights = false;
        _loraPatch = loraPatch;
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
        _gpu.RequestVramHeadroom(7000UL * 1024UL * 1024UL);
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
        if (_loraOverlays.TryGetValue(key, out ZImagePluginDitHandle? existing)) return existing;
        IGpuWeightStore shared = EnsureWeights();
        IGpuWeightPatch patch = _gpu.LoadLoraPatch(loraPath, strength);
        var overlay = new ZImagePluginDitHandle(_gpu, _filePath, shared, patch);
        _loraOverlays[key] = overlay;
        return overlay;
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
        cancellationToken.ThrowIfCancellationRequested();

        float shift = options.Shift > 0f ? options.Shift : 3.0f;
        if (TryGetModifier(wrappedModel, "sampling_shift", out object? shiftObj) && shiftObj is float ms && ms > 0f)
        {
            shift = ms;
        }

        int latH = initialLatent.Height;
        int latW = initialLatent.Width;
        if (initialLatent.Format.Channels != 16)
        {
            throw new InvalidOperationException($"Z-Image plugin expects 16-channel latents, got {initialLatent.Format.Channels}.");
        }

        // Resolve optional official ControlNet plugin provider (Audit F01: zero orphan code!)
        IControlNetHintProvider? cnProvider = null;
        LatentPayload? cnLatent = null;
        float cnStrength = 0f;
        if (TryGetModifier(wrappedModel, "controlnet_hint_provider", out object? rawProv) &&
            rawProv is IControlNetHintProvider prov)
        {
            cnStrength = TryGetModifier(wrappedModel, "controlnet_strength", out object? sObj) && sObj is float sf ? sf : 1.0f;
            if (MathF.Abs(cnStrength) > 1e-6f &&
                TryGetModifier(wrappedModel, "control_image", out object? imgObj) && imgObj is ImagePayload ctrlImg &&
                TryGetModifier(wrappedModel, "control_vae", out object? vaeObj) && vaeObj is IVaeHandle ctrlVae)
            {
                cnProvider = prov;
                cnLatent = ctrlVae.Encode(ctrlImg);
            }
        }

        IGpuWeightStore weights = EnsureWeights();
        float[] sigmas = BuildAuraFlowSigmas(steps, shift);
        float[] xInit = new float[initialLatent.Data.Length];
        float[] noise = GenerateGaussianNoise(xInit.Length, seed);
        float s0 = sigmas[0];
        for (int i = 0; i < xInit.Length; i++) xInit[i] = initialLatent.Data[i] * (1.0f - s0) + noise[i] * s0;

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

        using IGpuBuffer dLatentF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * sizeof(float));
        using IGpuBuffer? dCondScratch = sameGraph ? _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * 2UL) : null;

        _gpu.CopyH2D<float>(dLatentF32, xPatchesF32);
        if (!sameGraph)
        {
            posGraph.SetCaption(_gpu, posCap);
            negGraph?.SetCaption(_gpu, negCap!);
        }
        if (cnProvider is null)
        {
            posGraph.SetControlHint(_gpu, default);
            if (negGraph is not null && !sameGraph) negGraph.SetControlHint(_gpu, default);
        }

        for (int step = 0; step < steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float sigma = sigmas[step];
            float dtNeg = -(sigmas[step + 1] - sigma);
            ushort[] tSin = BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f);

            if (cnProvider is not null && cnLatent is not null)
            {
                ushort[] hints = cnProvider.ComputeHints(cnLatent, posGraph.XLen, sigma, cnStrength);
                posGraph.SetControlHint(_gpu, hints);
                if (negGraph is not null && !sameGraph) negGraph.SetControlHint(_gpu, hints);
            }

            if (sameGraph) posGraph.SetCaption(_gpu, posCap);
            _gpu.SamplerF32ToBf16(dLatentF32, posGraph.DXPatches, elemCount);
            posGraph.RunOnDevice(_gpu, tSin);

            if (useCfg && negGraph is not null)
            {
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
                _gpu.SamplerEulerStep(dLatentF32, posGraph.DOutPatches, null, 1.0f, dtNeg, elemCount);
            }
        }

        float[] finalPatches = new float[elemCount];
        _gpu.CopyD2H<float>(finalPatches, dLatentF32);
        float[] finalNchw = UnpatchifyFromF32(finalPatches, latH, latW);
        return initialLatent with { Data = finalNchw };
    }

    private CompiledGraph GetOrCompileGraph(IGpuWeightStore weights, int latH, int latW, int capPaddedLen)
    {
        var key = (latH, latW, capPaddedLen);
        if (_graphCache.TryGetValue(key, out CompiledGraph? existing)) return existing;
        if (_graphCache.Count >= 2)
        {
            var oldest = _graphCache.Keys.First();
            _graphCache[oldest].Dispose();
            _graphCache.Remove(oldest);
        }
        CompiledGraph compiled = CompileForShape(_gpu, weights, _loraPatch, latH, latW, capPaddedLen);
        _graphCache[key] = compiled;
        return compiled;
    }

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

            void LinearMaybeConvRot(string prefix, IGpuBuffer x, IGpuBuffer y, int rows, int inDim, int outDim, int seg, bool hasBias = false)
            {
                if (w.HasWeight($"{prefix}.weight_scale"))
                {
                    pb.AddConvRotLinear(w, prefix, x, y, dActI8, dActScale, dGemmI32, rows, inDim, outDim, seg, hasBias);
                }
                else
                {
                    pb.AddGemm(x, w.GetWeight($"{prefix}.weight"), y, rows, outDim, inDim, segmentId: seg);
                    if (hasBias && w.HasWeight($"{prefix}.bias")) pb.AddAddBias(y, w.GetWeight($"{prefix}.bias"), y, rows, outDim, seg);
                }
            }

            void AddLora(string key, IGpuBuffer x, IGpuBuffer y, int rows, int seg)
            {
                if (loraPatch is not null && dLoraMid is not null && loraPatch.HasLayer(key))
                {
                    pb.AddLoraLinearBypass(loraPatch, key, x, y, dLoraMid, rows, seg);
                }
            }

            void AddBlock(string bp, IGpuBuffer seqBuf, IGpuBuffer ropeBuf, int seq, bool modulation, int seg)
            {
                if (modulation)
                {
                    LinearMaybeConvRot($"{bp}.adaLN_modulation.0", dAdaIn, dAdaOut, 1, 256, 15360, seg, hasBias: true);
                    pb.AddTanh(dGateMsa, dGateMsa, HiddenDim, seg);
                    pb.AddTanh(dGateMlp, dGateMlp, HiddenDim, seg);
                    pb.AddRmsNorm(seqBuf, w.GetWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, NormEps, dZeroShift, dScaleMsa, seg);
                }
                else
                {
                    pb.AddRmsNorm(seqBuf, w.GetWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, NormEps, segmentId: seg);
                }

                LinearMaybeConvRot($"{bp}.attention.qkv", dNorm, dQkv, seq, HiddenDim, QkvDim, seg);
                AddLora($"{bp}.attention.qkv", dNorm, dQkv, seq, seg);
                pb.AddSplitQkv(dQkv, dQ, dK, dV, seq, HiddenDim, seg);
                AddLora($"{bp}.attention.to_q", dNorm, dQ, seq, seg);
                AddLora($"{bp}.attention.to_k", dNorm, dK, seq, seg);
                AddLora($"{bp}.attention.to_v", dNorm, dV, seq, seg);

                pb.AddRmsNorm(dQ, w.GetWeight($"{bp}.attention.q_norm.weight"), dQ, seq * NumHeads, HeadDim, NormEps, segmentId: seg);
                pb.AddRmsNorm(dK, w.GetWeight($"{bp}.attention.k_norm.weight"), dK, seq * NumHeads, HeadDim, NormEps, segmentId: seg);
                pb.AddRopeInterleaved(dQ, ropeBuf, dQ, seq, NumHeads, HeadDim, seg);
                pb.AddRopeInterleaved(dK, ropeBuf, dK, seq, NumHeads, HeadDim, seg);
                pb.AddSdpa(dQ, dK, dV, dAttn, seq, NumHeads, HeadDim, seg);
                LinearMaybeConvRot($"{bp}.attention.out", dAttn, dProj, seq, HiddenDim, HiddenDim, seg);
                AddLora($"{bp}.attention.out", dAttn, dProj, seq, seg);
                AddLora($"{bp}.attention.to_out.0", dAttn, dProj, seq, seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.attention_norm2.weight"), dPostNorm, seq, HiddenDim, NormEps, segmentId: seg);
                if (modulation) pb.AddResidualGate(seqBuf, dPostNorm, dGateMsa, seqBuf, seq, HiddenDim, seg);
                else pb.AddResidual(seqBuf, dPostNorm, seqBuf, (long)seq * HiddenDim, seg);

                if (modulation)
                    pb.AddRmsNorm(seqBuf, w.GetWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, NormEps, dZeroShift, dScaleMlp, seg);
                else
                    pb.AddRmsNorm(seqBuf, w.GetWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, NormEps, segmentId: seg);

                LinearMaybeConvRot($"{bp}.feed_forward.w1", dNorm, dW1, seq, HiddenDim, FfnDim, seg);
                AddLora($"{bp}.feed_forward.w1", dNorm, dW1, seq, seg);
                LinearMaybeConvRot($"{bp}.feed_forward.w3", dNorm, dW3, seq, HiddenDim, FfnDim, seg);
                AddLora($"{bp}.feed_forward.w3", dNorm, dW3, seq, seg);
                pb.AddSwigluPair(dW1, dW3, dSwiglu, (long)seq * FfnDim, seg);
                LinearMaybeConvRot($"{bp}.feed_forward.w2", dSwiglu, dProj, seq, FfnDim, HiddenDim, seg);
                AddLora($"{bp}.feed_forward.w2", dSwiglu, dProj, seq, seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seq, HiddenDim, NormEps, segmentId: seg);
                if (modulation) pb.AddResidualGate(seqBuf, dPostNorm, dGateMlp, seqBuf, seq, HiddenDim, seg);
                else pb.AddResidual(seqBuf, dPostNorm, seqBuf, (long)seq * HiddenDim, seg);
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

    private static int PadToMultiple(int value, int multiple) => ((value + multiple - 1) / multiple) * multiple;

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

    private static float[] PatchifyToF32(ReadOnlySpan<float> nchw, int latH, int latW)
    {
        int hTok = latH / 2, wTok = latW / 2;
        int xLen = PadToMultiple(hTok * wTok, SeqMultiOf);
        float[] patches = new float[xLen * PatchDim];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int dstBase = (ht * wTok + wt) * PatchDim;
                int idx = 0;
                for (int c = 0; c < 16; c++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            patches[dstBase + idx++] = nchw[(c * latH + ht * 2 + dy) * latW + wt * 2 + dx];
            }
        return patches;
    }

    private static float[] UnpatchifyFromF32(ReadOnlySpan<float> patches, int latH, int latW)
    {
        int hTok = latH / 2, wTok = latW / 2;
        float[] output = new float[16 * latH * latW];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int srcBase = (ht * wTok + wt) * PatchDim;
                int idx = 0;
                for (int c = 0; c < 16; c++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            output[(c * latH + ht * 2 + dy) * latW + wt * 2 + dx] = patches[srcBase + idx++];
            }
        return output;
    }

    private static float[] BuildAuraFlowSigmas(int steps, float shift)
    {
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float t = 1.0f - (float)i / steps;
            sigmas[i] = (shift * t) / (1.0f + (shift - 1.0f) * t);
        }
        sigmas[steps] = 0.0f;
        return sigmas;
    }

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

    private static ushort[] BuildSinusoidalTimestepBf16(float t)
    {
        const int dim = 256;
        const int half = dim / 2;
        ushort[] dst = new ushort[dim];
        double logMax = Math.Log(10000.0);
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-logMax * i / half);
            double arg = t * freq;
            dst[i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Cos(arg)) >> 16);
            dst[half + i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Sin(arg)) >> 16);
        }
        return dst;
    }

    private static float[] Build3DRopeCosSin(int[] posT, int[] posH, int[] posW)
    {
        int seq = posT.Length;
        int[] axes = [32, 48, 48];
        double[][] invFreqs = new double[3][];
        for (int a = 0; a < 3; a++)
        {
            int half = axes[a] / 2;
            invFreqs[a] = new double[half];
            for (int i = 0; i < half; i++) invFreqs[a][i] = 1.0 / Math.Pow(256.0, (2.0 * i) / axes[a]);
        }
        float[] table = new float[seq * HeadDim];
        for (int s = 0; s < seq; s++)
        {
            int dst = s * HeadDim;
            int[] coords = [posT[s], posH[s], posW[s]];
            for (int a = 0; a < 3; a++)
            {
                int half = axes[a] / 2;
                for (int i = 0; i < half; i++)
                {
                    double ang = coords[a] * invFreqs[a][i];
                    table[dst++] = (float)Math.Cos(ang);
                    table[dst++] = (float)Math.Sin(ang);
                }
            }
        }
        return table;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (ZImagePluginDitHandle o in _loraOverlays.Values) o.Dispose();
        _loraOverlays.Clear();
        foreach (CompiledGraph g in _graphCache.Values) g.Dispose();
        _graphCache.Clear();
        if (_ownsWeights) _weights?.Dispose();
        _loraPatch?.Dispose();
    }

    private sealed class CompiledGraph(
        IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dXPatches, IGpuBuffer dCapIn,
        IGpuBuffer dTSin, IGpuBuffer dControlHint, IGpuBuffer dOutPatches, int xLen) : IDisposable
    {
        private bool _hintZeroed = true;
        public IGpuBuffer DXPatches => dXPatches;
        public IGpuBuffer DOutPatches => dOutPatches;
        public int XLen => xLen;

        public void SetCaption(IGpuComputeService gpu, ReadOnlySpan<ushort> cap) => gpu.CopyH2D(dCapIn, cap);

        public void SetControlHint(IGpuComputeService gpu, ReadOnlySpan<ushort> hint)
        {
            if (hint.IsEmpty)
            {
                if (!_hintZeroed)
                {
                    gpu.CopyH2D<ushort>(dControlHint, new ushort[xLen * HiddenDim]);
                    _hintZeroed = true;
                }
            }
            else
            {
                gpu.CopyH2D(dControlHint, hint);
                _hintZeroed = false;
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
