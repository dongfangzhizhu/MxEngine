using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.ZImage;

/// <summary>
/// Full, spec-faithful L0 CUDA Graph implementation of <c>ZImageTransformer2DModel</c> / NitroFusion2
/// (<c>docs/model-spec/z-image.md</c>):
/// <c>t_embedder</c>, <c>x_embedder</c>, <c>cap_embedder</c>, 2 <c>noise_refiner</c> blocks,
/// 2 <c>context_refiner</c> blocks, 30 joint <c>layers</c>, 3D mRoPE (<c>axes=[32,48,48], theta=256</c>),
/// <c>tanh</c> AdaLN gates, post-attention/FFN RMSNorms, and <c>final_layer</c> + unpatchify.
/// </summary>
public sealed class ZImageFullDitPlan : IDisposable
{
    /// <summary>Hidden dimension of Z-Image DiT.</summary>
    public const int HiddenDim = 3840;
    /// <summary>Fused QKV dimension (<c>3 * 3840</c>).</summary>
    public const int QkvDim = 11520;
    /// <summary>Number of attention heads.</summary>
    public const int NumHeads = 30;
    /// <summary>Dimension per head.</summary>
    public const int HeadDim = 128;
    /// <summary>SwiGLU FFN intermediate dimension.</summary>
    public const int FfnDim = 10240;
    /// <summary>Caption feature dimension from Qwen3-4B.</summary>
    public const int CapFeatDim = 2560;
    /// <summary>Patch dimension (<c>16 * 2 * 2</c>).</summary>
    public const int PatchDim = 64;
    /// <summary>Sequence padding multiple (<c>SEQ_MULTI_OF</c>).</summary>
    public const int SeqMultiOf = 32;
    /// <summary>Number of refiner blocks per stream.</summary>
    public const int NumRefinerLayers = 2;
    /// <summary>Number of main joint transformer layers.</summary>
    public const int NumLayers = 30;
    /// <summary>RMSNorm epsilon used by Z-Image DiT.</summary>
    public const float NormEps = 1e-5f;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly WeightPatch? _loraPatch;
    private readonly bool _ownsWeights;
    private readonly BoundedLruCache<(int LH, int LW, int CapLen), CompiledGraph> _graphCache;
    private bool _disposed;

    /// <summary>Gets the model weight (plus optional LoRA overlay) fingerprint.</summary>
    public string Fingerprint => _loraPatch is null
        ? _weights.ModelFingerprint
        : $"{_weights.ModelFingerprint}+lora:{_loraPatch.PatchFingerprint}";

    private ZImageFullDitPlan(MxContextHandle ctx, ResidentWeightStore weights, WeightPatch? loraPatch, bool ownsWeights, int maxCachedShapes)
    {
        _ctx = ctx;
        _weights = weights;
        _loraPatch = loraPatch;
        _ownsWeights = ownsWeights;
        _graphCache = new BoundedLruCache<(int, int, int), CompiledGraph>(maxCachedShapes);
    }

    /// <summary>Loads an Int8-ConvRot Z-Image / NitroFusion2 checkpoint into GPU weight pool.</summary>
    public static ZImageFullDitPlan LoadFromSafeTensors(MxContextHandle ctx, string weightsPath, int maxCachedShapes = 2, WeightPatch? loraPatch = null)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath);
        return new ZImageFullDitPlan(ctx, weights, loraPatch, ownsWeights: true, maxCachedShapes);
    }

    /// <summary>
    /// Creates a LoRA-overlaid view sharing this plan's immutable base weights in VRAM with zero weight duplication
    /// (AGENTS.md A-33, Audit E07).
    /// </summary>
    public ZImageFullDitPlan CreateWithLora(WeightPatch loraPatch, int maxCachedShapes = 2)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(loraPatch);
        return new ZImageFullDitPlan(_ctx, _weights, loraPatch, ownsWeights: false, maxCachedShapes);
    }

    /// <summary>
    /// Runs one full Z-Image DiT forward pass with optional ControlNet residual hint injection (<c>[xPaddedLen, 3840]</c> BF16).
    /// </summary>
    public float[] Forward(
        ReadOnlySpan<float> latentNchw,
        int latentH,
        int latentW,
        float sigma,
        ReadOnlySpan<ushort> capFeatsBf16,
        int capOriLen,
        bool enableCudaGraph = true,
        ReadOnlySpan<ushort> controlHintBf16 = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateInputs(latentNchw.Length, latentH, latentW, capFeatsBf16.Length, capOriLen);

        int capPaddedLen = PadToMultiple(capOriLen, SeqMultiOf);
        CompiledGraph g = _graphCache.GetOrAdd((latentH, latentW, capPaddedLen),
            key => CompileForShape(key.LH, key.LW, key.CapLen, enableCudaGraph));

        ushort[] xPatches = PatchifyToBf16(latentNchw, latentH, latentW);
        ushort[] capPadded = PadCapFeats(capFeatsBf16, capOriLen, capPaddedLen);
        float tScaled = (1.0f - sigma) * 1000.0f;
        ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16(tScaled, dim: 256, maxPeriod: 10000.0f);

        ushort[] outPatches = g.Run(xPatches, capPadded, tSin, controlHintBf16);
        return UnpatchifyFromBf16(outPatches, latentH, latentW);
    }

    /// <summary>
    /// Executes pure-GPU Flow-Matching AuraFlow Euler sampling (AGENTS.md C-09, Audit P1-03):
    /// patchifies once before the loop, runs all steps on GPU device memory with zero per-step CPU/GPU latent round-trips,
    /// injects optional per-step ControlNet hints at the actual step timestep, and unpatchifies once at the end.
    /// </summary>
    public float[] SampleEulerOnGpu(
        ReadOnlySpan<float> initialLatentNchw,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posCapBf16,
        int posCapOriLen,
        ReadOnlySpan<ushort> negCapBf16,
        int negCapOriLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool addNoise = true,
        int startStep = 0,
        int endStep = -1,
        bool enableCudaGraph = true,
        Func<float, ushort[]?>? controlHintProvider = null,
        Action<int, int>? onStepProgress = null,
        Action<float, IntPtr, int>? controlHintDeviceWriter = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateInputs(initialLatentNchw.Length, latentH, latentW, posCapBf16.Length, posCapOriLen);
        int actualEnd = endStep < 0 ? steps : Math.Min(endStep, steps);
        float[] sigmas = ZImageSampling.BuildAuraFlowSigmas(steps, shift);

        float[] xInitNchw = new float[initialLatentNchw.Length];
        if (addNoise)
        {
            float[] noise = ZImageSampling.GenerateGaussianNoise(initialLatentNchw.Length, seed);
            float s0 = sigmas[startStep];
            for (int i = 0; i < xInitNchw.Length; i++)
                xInitNchw[i] = initialLatentNchw[i] * (1.0f - s0) + noise[i] * s0;
        }
        else
        {
            initialLatentNchw.CopyTo(xInitNchw);
        }

        bool useCfg = cfgScale > 1.0001f && negCapOriLen > 0;
        int posPaddedLen = PadToMultiple(posCapOriLen, SeqMultiOf);
        CompiledGraph posGraph = _graphCache.GetOrAdd((latentH, latentW, posPaddedLen),
            key => CompileForShape(key.LH, key.LW, key.CapLen, enableCudaGraph));
        ushort[] posCapPadded = PadCapFeats(posCapBf16, posCapOriLen, posPaddedLen);

        CompiledGraph? negGraph = null;
        ushort[]? negCapPadded = null;
        if (useCfg)
        {
            int negPaddedLen = PadToMultiple(negCapOriLen, SeqMultiOf);
            negGraph = _graphCache.GetOrAdd((latentH, latentW, negPaddedLen),
                key => CompileForShape(key.LH, key.LW, key.CapLen, enableCudaGraph));
            negCapPadded = PadCapFeats(negCapBf16, negCapOriLen, negPaddedLen);
        }

        float[] xPatchesF32 = PatchifyToF32(xInitNchw, latentH, latentW);
        float[] finalPatchesF32 = RunEulerLoopOnGpuCore(
            _ctx, posGraph, posCapPadded, negGraph, negCapPadded,
            xPatchesF32, sigmas, startStep, actualEnd, cfgScale,
            controlHintProvider, controlHintDeviceWriter, onStepProgress, cancellationToken);
        return UnpatchifyFromF32(finalPatchesF32, latentH, latentW);
    }

    internal static void ValidateInputs(int latentLen, int latentH, int latentW, int capLen, int capOriLen)
    {
        if (latentH <= 0 || (latentH & 1) != 0 || latentW <= 0 || (latentW & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(latentH), "latentH and latentW must be positive even integers.");
        if (latentLen != 16 * latentH * latentW)
            throw new ArgumentException($"Expected {16 * latentH * latentW} latent floats, got {latentLen}.", nameof(latentLen));
        if (capOriLen <= 0 || capLen != capOriLen * CapFeatDim)
            throw new ArgumentException("capFeatsBf16 length must equal capOriLen * 2560.", nameof(capLen));
    }

    /// <summary>Pads <paramref name="len"/> up to the nearest multiple of <paramref name="multiple"/>.</summary>
    public static int PadToMultiple(int len, int multiple) =>
        len + (((-len % multiple) + multiple) % multiple);

    internal static ushort[] PadCapFeats(ReadOnlySpan<ushort> capFeatsBf16, int capOriLen, int capPaddedLen)
    {
        ushort[] capPadded = new ushort[capPaddedLen * CapFeatDim];
        capFeatsBf16.CopyTo(capPadded);
        for (int p = 0; p < capPaddedLen - capOriLen; p++)
            capFeatsBf16.Slice((capOriLen - 1) * CapFeatDim, CapFeatDim)
                .CopyTo(capPadded.AsSpan((capOriLen + p) * CapFeatDim, CapFeatDim));
        return capPadded;
    }

    internal static float[] PatchifyToF32(ReadOnlySpan<float> latentNchw, int latentH, int latentW)
    {
        int hTok = latentH / 2, wTok = latentW / 2;
        int xOriLen = hTok * wTok;
        int xPaddedLen = PadToMultiple(xOriLen, SeqMultiOf);
        float[] patches = new float[xPaddedLen * PatchDim];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int dstBase = (ht * wTok + wt) * PatchDim;
                int idx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                            patches[dstBase + idx++] = latentNchw[(c * latentH + r) * latentW + col];
                    }
                }
            }
        for (int p = 0; p < xPaddedLen - xOriLen; p++)
            Array.Copy(patches, (xOriLen - 1) * PatchDim, patches, (xOriLen + p) * PatchDim, PatchDim);
        return patches;
    }

    internal static ushort[] PatchifyToBf16(ReadOnlySpan<float> latentNchw, int latentH, int latentW)
    {
        float[] f32 = PatchifyToF32(latentNchw, latentH, latentW);
        ushort[] bf16 = new ushort[f32.Length];
        for (int i = 0; i < f32.Length; i++) bf16[i] = ConvRotPlanOps.FloatToBf16(f32[i]);
        return bf16;
    }

    internal static float[] UnpatchifyFromBf16(ReadOnlySpan<ushort> patches, int latentH, int latentW)
    {
        int hTok = latentH / 2, wTok = latentW / 2;
        float[] output = new float[16 * latentH * latentW];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int srcBase = (ht * wTok + wt) * PatchDim;
                int idx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                            output[(c * latentH + r) * latentW + col] = ConvRotPlanOps.Bf16ToFloat(patches[srcBase + idx++]);
                    }
                }
            }
        return output;
    }

    internal static float[] UnpatchifyFromF32(ReadOnlySpan<float> patches, int latentH, int latentW)
    {
        int hTok = latentH / 2, wTok = latentW / 2;
        float[] output = new float[16 * latentH * latentW];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int srcBase = (ht * wTok + wt) * PatchDim;
                int idx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                            output[(c * latentH + r) * latentW + col] = patches[srcBase + idx++];
                    }
                }
            }
        return output;
    }

    internal interface IZImageDeviceGraph
    {
        IntPtr XPatchesIn { get; }
        IntPtr OutPatches { get; }
        IntPtr ControlHintIn { get; }
        int ControlHintElements { get; }
        void SetCaption(ReadOnlySpan<ushort> capPadded);
        void SetControlHint(ReadOnlySpan<ushort> controlHintBf16);
        void MarkControlHintDirty();
        void RunOnDevice(ReadOnlySpan<ushort> tSin);
    }

    internal static float[] RunEulerLoopOnGpuCore(
        MxContextHandle ctx,
        IZImageDeviceGraph posGraph,
        ushort[] posCapPadded,
        IZImageDeviceGraph? negGraph,
        ushort[]? negCapPadded,
        float[] xPatchesF32,
        float[] sigmas,
        int startStep,
        int actualEnd,
        float cfgScale,
        Func<float, ushort[]?>? controlHintProvider,
        Action<float, IntPtr, int>? controlHintDeviceWriter,
        Action<int, int>? onStepProgress,
        CancellationToken cancellationToken)
    {
        long elemCount = xPatchesF32.Length;
        bool useCfg = cfgScale > 1.0001f && negGraph is not null && negCapPadded is not null;
        bool sameGraphForCfg = useCfg && ReferenceEquals(posGraph, negGraph);

        ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)elemCount * sizeof(float), out IntPtr dLatentF32), "BufAlloc(ZImageLatF32)");
        IntPtr dCondScratch = IntPtr.Zero;
        if (sameGraphForCfg)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)elemCount * 2UL, out dCondScratch), "BufAlloc(ZImageCondScratch)");
        }

        try
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, dLatentF32, xPatchesF32), "H2D(ZImageLatF32)");
            if (!sameGraphForCfg)
            {
                posGraph.SetCaption(posCapPadded);
                negGraph?.SetCaption(negCapPadded!);
            }

            if (controlHintProvider is null && controlHintDeviceWriter is null)
            {
                posGraph.SetControlHint(default);
                if (negGraph is not null && !sameGraphForCfg) negGraph.SetControlHint(default);
            }

            int totalSteps = Math.Max(1, actualEnd - startStep);
            for (int step = startStep; step < actualEnd; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float sigma = sigmas[step];
                float dtNeg = -(sigmas[step + 1] - sigma); // Z-Image velocity is v_pred = -model_out
                ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f, dim: 256, maxPeriod: 10000.0f);

                if (controlHintDeviceWriter is not null)
                {
                    // Pure-GPU ControlNet hint write (Audit D07, C-09: zero D2H/H2D round-trip!)
                    controlHintDeviceWriter(sigma, posGraph.ControlHintIn, posGraph.ControlHintElements);
                    posGraph.MarkControlHintDirty();
                    if (negGraph is not null && !sameGraphForCfg)
                    {
                        ConvRotPlanOps.Check(
                            MxNativeMethods.BufCopyD2DAsync(ctx, negGraph.ControlHintIn, posGraph.ControlHintIn, (ulong)posGraph.ControlHintElements * 2UL),
                            "D2D(CtrlHintNeg)");
                        negGraph.MarkControlHintDirty();
                    }
                }
                else if (controlHintProvider is not null)
                {
                    ushort[]? hint = controlHintProvider(sigma);
                    ReadOnlySpan<ushort> hintSpan = hint is not null ? hint : default;
                    posGraph.SetControlHint(hintSpan);
                    if (negGraph is not null && !sameGraphForCfg) negGraph.SetControlHint(hintSpan);
                }

                if (sameGraphForCfg) posGraph.SetCaption(posCapPadded);
                ConvRotPlanOps.Check(MxNativeMethods.SamplerF32ToBf16(ctx, dLatentF32, posGraph.XPatchesIn, elemCount), "SamplerF32ToBf16(pos)");
                posGraph.RunOnDevice(tSin);

                if (useCfg && negGraph is not null)
                {
                    IntPtr condOut = posGraph.OutPatches;
                    if (sameGraphForCfg)
                    {
                        // Audit D07 / C-09: pure async GPU D2D copy (zero host sync / zero D2H / zero H2D!)
                        ConvRotPlanOps.Check(MxNativeMethods.BufCopyD2DAsync(ctx, dCondScratch, posGraph.OutPatches, (ulong)elemCount * 2UL), "D2D(condSave)");
                        condOut = dCondScratch;
                        negGraph.SetCaption(negCapPadded!);
                    }
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerF32ToBf16(ctx, dLatentF32, negGraph.XPatchesIn, elemCount), "SamplerF32ToBf16(neg)");
                    negGraph.RunOnDevice(tSin);
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerEulerStep(ctx, dLatentF32, condOut, negGraph.OutPatches, cfgScale, dtNeg, elemCount), "SamplerEulerStep(cfg)");
                }
                else
                {
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerEulerStep(ctx, dLatentF32, posGraph.OutPatches, IntPtr.Zero, 1.0f, dtNeg, elemCount), "SamplerEulerStep(nocfg)");
                }
                onStepProgress?.Invoke(step - startStep + 1, totalSteps);
            }

            float[] denoised = new float[elemCount];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(ctx, denoised, dLatentF32), "D2H(ZImageFinal)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "Sync(ZImageFinal)");
            return denoised;
        }
        finally
        {
            if (dCondScratch != IntPtr.Zero) _ = MxNativeMethods.BufFree(ctx, dCondScratch);
            _ = MxNativeMethods.BufFree(ctx, dLatentF32);
        }
    }

    /// <summary>Builds interleaved 3D mRoPE <c>(cos, sin)</c> table for Z-Image (<c>axes=[32,48,48], theta=256</c>).</summary>
    public static float[] Build3DRopeCosSin(int[] posT, int[] posH, int[] posW, double theta = 256.0)
    {
        int seq = posT.Length;
        int[] axesDims = [32, 48, 48];
        float[] table = new float[seq * HeadDim];

        double[][] invFreqs = new double[3][];
        for (int a = 0; a < 3; a++)
        {
            int half = axesDims[a] / 2;
            invFreqs[a] = new double[half];
            for (int i = 0; i < half; i++)
            {
                invFreqs[a][i] = 1.0 / Math.Pow(theta, (2.0 * i) / axesDims[a]);
            }
        }

        for (int s = 0; s < seq; s++)
        {
            int dst = s * HeadDim;
            int[] coords = [posT[s], posH[s], posW[s]];
            for (int a = 0; a < 3; a++)
            {
                int half = axesDims[a] / 2;
                double coord = coords[a];
                for (int i = 0; i < half; i++)
                {
                    double ang = coord * invFreqs[a][i];
                    table[dst++] = (float)Math.Cos(ang);
                    table[dst++] = (float)Math.Sin(ang);
                }
            }
        }
        return table;
    }

    private CompiledGraph CompileForShape(int latentH, int latentW, int capLen, bool enableCudaGraph)
    {
        int hTok = latentH / 2;
        int wTok = latentW / 2;
        int xOriLen = hTok * wTok;
        int xPadLen = ((-xOriLen % SeqMultiOf) + SeqMultiOf) % SeqMultiOf;
        int xLen = xOriLen + xPadLen;
        int totalLen = xLen + capLen;

        var owned = new List<IntPtr>();
        const ulong bf16 = 2UL;

        IntPtr dXPatches = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * PatchDim * bf16, owned);
        IntPtr dCapIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * CapFeatDim * bf16, owned);
        IntPtr dTSin = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dTMid = ConvRotPlanOps.AllocAct(_ctx, 1024UL * bf16, owned);
        IntPtr dAdaIn = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dAdaSilu = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dAdaOut = ConvRotPlanOps.AllocAct(_ctx, 15360UL * bf16, owned);
        IntPtr dFinalScale = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);
        IntPtr dZeroShift = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);

        IntPtr dXEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * HiddenDim * bf16, owned);
        IntPtr dControlHint = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * HiddenDim * bf16, owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, dControlHint, new ushort[xLen * HiddenDim]), "H2D(ZeroCtrlHint)");
        IntPtr dCapNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * CapFeatDim * bf16, owned);
        IntPtr dCapEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * HiddenDim * bf16, owned);
        IntPtr dLoraMid = (_loraPatch is not null && _loraPatch.MaxRank > 0)
            ? ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * (ulong)_loraPatch.MaxRank * bf16, owned)
            : IntPtr.Zero;
        IntPtr dUnified = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);

        IntPtr dNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dQkv = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * QkvDim * bf16, owned);
        IntPtr dQ = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dK = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dV = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dAttn = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dProj = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dPostNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * HiddenDim * bf16, owned);
        IntPtr dW1 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnDim * bf16, owned);
        IntPtr dW3 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnDim * bf16, owned);
        IntPtr dSwiglu = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnDim * bf16, owned);
        IntPtr dOutPatches = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * PatchDim * bf16, owned);

        IntPtr dActI8 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnDim, owned);
        IntPtr dActScale = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * sizeof(float), owned);
        IntPtr dGemmI32 = ConvRotPlanOps.AllocAct(_ctx, (ulong)Math.Max((long)totalLen * QkvDim, 15360L) * sizeof(int), owned);

        // Slice AdaLN chunks [3840 each]
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, dZeroShift, new ushort[HiddenDim]), "H2D(ZeroShift)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, 0, (ulong)HiddenDim * bf16, out IntPtr dScaleMsa), "Slice(scaleMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)HiddenDim * bf16, (ulong)HiddenDim * bf16, out IntPtr dGateMsa), "Slice(gateMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)HiddenDim * 2 * bf16, (ulong)HiddenDim * bf16, out IntPtr dScaleMlp), "Slice(scaleMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)HiddenDim * 3 * bf16, (ulong)HiddenDim * bf16, out IntPtr dGateMlp), "Slice(gateMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dUnified, 0, (ulong)xLen * HiddenDim * bf16, out IntPtr dUnifiedX), "Slice(unifiedX)");
        owned.Add(dScaleMsa);
        owned.Add(dGateMsa);
        owned.Add(dScaleMlp);
        owned.Add(dGateMlp);
        owned.Add(dUnifiedX);

        // Precompute static 3D mRoPE tables for x, cap, and unified=[x, cap]
        int[] capT = new int[capLen], capH = new int[capLen], capW = new int[capLen];
        for (int i = 0; i < capLen; i++) capT[i] = i + 1;

        int[] xT = new int[xLen], xH = new int[xLen], xW = new int[xLen];
        for (int ht = 0; ht < hTok; ht++)
        {
            for (int wt = 0; wt < wTok; wt++)
            {
                int idx = ht * wTok + wt;
                xT[idx] = capLen + 1;
                xH[idx] = ht;
                xW[idx] = wt;
            }
        }

        float[] xRopeHost = Build3DRopeCosSin(xT, xH, xW);
        float[] capRopeHost = Build3DRopeCosSin(capT, capH, capW);
        float[] uniRopeHost = new float[totalLen * HeadDim];
        Array.Copy(xRopeHost, 0, uniRopeHost, 0, xRopeHost.Length);
        Array.Copy(capRopeHost, 0, uniRopeHost, xRopeHost.Length, capRopeHost.Length);

        IntPtr dXRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)xRopeHost.Length * sizeof(float), owned);
        IntPtr dCapRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)capRopeHost.Length * sizeof(float), owned);
        IntPtr dUniRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)uniRopeHost.Length * sizeof(float), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dXRope, xRopeHost), "H2D(xRope)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dCapRope, capRopeHost), "H2D(capRope)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dUniRope, uniRopeHost), "H2D(uniRope)");

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate(ZImageFullDiT)");
        try
        {
            void AddBias(IntPtr x, string biasKey, int rows, int cols, int seg)
            {
                var bd = new MxAddBiasDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    Cols = cols,
                    SegmentId = seg,
                    X = x,
                    Bias = _weights.GetRequiredWeight(biasKey),
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddBias(plan, in bd), $"bias({biasKey})");
            }

            void AddResGate(IntPtr x, IntPtr res, IntPtr gate, int rows, int seg)
            {
                var gd = new MxResidualGateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    HiddenDim = HiddenDim,
                    SegmentId = seg,
                    X = x,
                    Residual = res,
                    Gate = gate,
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in gd), "res_gate");
            }

            void AddBlock(string bp, IntPtr seqBuf, IntPtr ropeBuf, int seq, bool modulation, int seg)
            {
                if (modulation)
                {
                    ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.adaLN_modulation.0", dAdaIn, dAdaOut, dActI8, dActScale, dGemmI32, 1, 256, 15360, seg, hasBias: true);
                    ConvRotPlanOps.AddTanh(plan, dGateMsa, dGateMsa, HiddenDim, seg);
                    ConvRotPlanOps.AddTanh(plan, dGateMlp, dGateMlp, HiddenDim, seg);
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, seg, NormEps, dZeroShift, dScaleMsa);
                }
                else
                {
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, seg, NormEps);
                }

                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attention.qkv", dNorm, dQkv, dActI8, dActScale, dGemmI32, seq, HiddenDim, QkvDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.qkv", dNorm, dQkv, dLoraMid, seq, seg);
                var sp = new MxSplitQkvDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = seq,
                    Dim = HiddenDim,
                    SegmentId = seg,
                    Qkv = dQkv,
                    Q = dQ,
                    K = dK,
                    V = dV,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSplitQkv(plan, in sp), $"{bp}.split_qkv");
                // Also support diffusers-style split Q/K/V LoRA adapters (Audit E07)
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.to_q", dNorm, dQ, dLoraMid, seq, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.to_k", dNorm, dK, dLoraMid, seq, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.to_v", dNorm, dV, dLoraMid, seq, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dQ, _weights.GetRequiredWeight($"{bp}.attention.q_norm.weight"), dQ, seq * NumHeads, HeadDim, seg, NormEps);
                ConvRotPlanOps.AddRmsNorm(plan, dK, _weights.GetRequiredWeight($"{bp}.attention.k_norm.weight"), dK, seq * NumHeads, HeadDim, seg, NormEps);
                ConvRotPlanOps.AddRopeInterleaved(plan, dQ, ropeBuf, dQ, seq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddRopeInterleaved(plan, dK, ropeBuf, dK, seq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddFlashSdpa(plan, dQ, dK, dV, dAttn, seq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attention.out", dAttn, dProj, dActI8, dActScale, dGemmI32, seq, HiddenDim, HiddenDim, seg);
                if (!ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.out", dAttn, dProj, dLoraMid, seq, seg))
                {
                    ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attention.to_out.0", dAttn, dProj, dLoraMid, seq, seg);
                }
                ConvRotPlanOps.AddRmsNorm(plan, dProj, _weights.GetRequiredWeight($"{bp}.attention_norm2.weight"), dPostNorm, seq, HiddenDim, seg, NormEps);
                if (modulation) AddResGate(seqBuf, dPostNorm, dGateMsa, seq, seg);
                else ConvRotPlanOps.AddResidual(plan, seqBuf, dPostNorm, seqBuf, (long)seq * HiddenDim, seg);

                if (modulation)
                {
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, seg, NormEps, dZeroShift, dScaleMlp);
                }
                else
                {
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, seg, NormEps);
                }
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.feed_forward.w1", dNorm, dW1, dActI8, dActScale, dGemmI32, seq, HiddenDim, FfnDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.feed_forward.w1", dNorm, dW1, dLoraMid, seq, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.feed_forward.w3", dNorm, dW3, dActI8, dActScale, dGemmI32, seq, HiddenDim, FfnDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.feed_forward.w3", dNorm, dW3, dLoraMid, seq, seg);
                ConvRotPlanOps.AddSwigluPair(plan, dW1, dW3, dSwiglu, (long)seq * FfnDim, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.feed_forward.w2", dSwiglu, dProj, dActI8, dActScale, dGemmI32, seq, FfnDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.feed_forward.w2", dSwiglu, dProj, dLoraMid, seq, seg);
                ConvRotPlanOps.AddRmsNorm(plan, dProj, _weights.GetRequiredWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seq, HiddenDim, seg, NormEps);
                if (modulation) AddResGate(seqBuf, dPostNorm, dGateMlp, seq, seg);
                else ConvRotPlanOps.AddResidual(plan, seqBuf, dPostNorm, seqBuf, (long)seq * HiddenDim, seg);
            }

            // Segment 0: t_embedder, x_embedder, cap_embedder
            ConvRotPlanOps.AddBf16Gemm(plan, dTSin, _weights.GetRequiredWeight("t_embedder.mlp.0.weight"), dTMid, 1, 1024, 256, 0, "t_emb.0");
            AddBias(dTMid, "t_embedder.mlp.0.bias", 1, 1024, 0);
            ConvRotPlanOps.AddSilu(plan, dTMid, dTMid, 1024, 0);
            ConvRotPlanOps.AddBf16Gemm(plan, dTMid, _weights.GetRequiredWeight("t_embedder.mlp.2.weight"), dAdaIn, 1, 256, 1024, 0, "t_emb.2");
            AddBias(dAdaIn, "t_embedder.mlp.2.bias", 1, 256, 0);

            ConvRotPlanOps.AddBf16Gemm(plan, dXPatches, _weights.GetRequiredWeight("x_embedder.weight"), dXEmb, xLen, HiddenDim, PatchDim, 0, "x_emb");
            AddBias(dXEmb, "x_embedder.bias", xLen, HiddenDim, 0);

            ConvRotPlanOps.AddRmsNorm(plan, dCapIn, _weights.GetRequiredWeight("cap_embedder.0.weight"), dCapNorm, capLen, CapFeatDim, 0, NormEps);
            ConvRotPlanOps.AddBf16Gemm(plan, dCapNorm, _weights.GetRequiredWeight("cap_embedder.1.weight"), dCapEmb, capLen, HiddenDim, CapFeatDim, 0, "cap_emb");
            AddBias(dCapEmb, "cap_embedder.1.bias", capLen, HiddenDim, 0);

            // Segments 1..2: noise_refiner (image tokens)
            for (int r = 0; r < NumRefinerLayers; r++)
            {
                AddBlock($"noise_refiner.{r}", dXEmb, dXRope, xLen, modulation: true, seg: 1 + r);
            }

            // Segments 3..4: context_refiner (caption tokens)
            for (int r = 0; r < NumRefinerLayers; r++)
            {
                AddBlock($"context_refiner.{r}", dCapEmb, dCapRope, capLen, modulation: false, seg: 3 + r);
            }

            // Inject optional ControlNet Union residual hint directly into image token stream on GPU (Audit P0-04)
            ConvRotPlanOps.AddResidual(plan, dXEmb, dControlHint, dXEmb, (long)xLen * HiddenDim, 5);

            // Concat [xEmb, capEmb] -> unified
            var concat = new MxConcatSeqDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                CountA = (long)xLen * HiddenDim,
                CountB = (long)capLen * HiddenDim,
                SegmentId = 5,
                A = dXEmb,
                B = dCapEmb,
                Out = dUnified,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(plan, in concat), "concat_x_cap");

            // Segments 6..35: 30 main joint layers
            for (int li = 0; li < NumLayers; li++)
            {
                AddBlock($"layers.{li}", dUnified, dUniRope, totalLen, modulation: true, seg: 6 + li);
            }

            // Segment 36: FinalLayer on image slice unified[0..xLen)
            ConvRotPlanOps.AddSilu(plan, dAdaIn, dAdaSilu, 256, 36);
            ConvRotPlanOps.AddBf16Gemm(plan, dAdaSilu, _weights.GetRequiredWeight("final_layer.adaLN_modulation.1.weight"), dFinalScale, 1, HiddenDim, 256, 36, "final.adaln");
            AddBias(dFinalScale, "final_layer.adaLN_modulation.1.bias", 1, HiddenDim, 36);
            ConvRotPlanOps.AddLayerNorm(plan, dUnifiedX, dNorm, xLen, HiddenDim, 36, eps: 1e-6f, scale: dFinalScale);
            ConvRotPlanOps.AddBf16Gemm(plan, dNorm, _weights.GetRequiredWeight("final_layer.linear.weight"), dOutPatches, xLen, PatchDim, HiddenDim, 36, "final.linear");
            AddBias(dOutPatches, "final_layer.linear.bias", xLen, PatchDim, 36);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(ZImageFullDiT)");
            return new CompiledGraph(_ctx, plan, owned, dXPatches, dCapIn, dTSin, dControlHint, dOutPatches, xLen);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(_ctx, b);
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _graphCache.Dispose();
        if (_ownsWeights) _weights.Dispose();
    }

    private sealed class CompiledGraph : IZImageDeviceGraph, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly MxPlanHandle _plan;
        private readonly List<IntPtr> _owned;
        private readonly IntPtr _dXPatches;
        private readonly IntPtr _dCapIn;
        private readonly IntPtr _dTSin;
        private readonly IntPtr _dControlHint;
        private readonly IntPtr _dOutPatches;
        private readonly int _xLen;
        private bool _hasNonZeroHint;
        private bool _disposed;

        public CompiledGraph(MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> owned,
            IntPtr dXPatches, IntPtr dCapIn, IntPtr dTSin, IntPtr dControlHint, IntPtr dOutPatches, int xLen)
        {
            _ctx = ctx;
            _plan = plan;
            _owned = owned;
            _dXPatches = dXPatches;
            _dCapIn = dCapIn;
            _dTSin = dTSin;
            _dControlHint = dControlHint;
            _dOutPatches = dOutPatches;
            _xLen = xLen;
        }

        public IntPtr XPatchesIn => _dXPatches;
        public IntPtr OutPatches => _dOutPatches;
        public IntPtr ControlHintIn => _dControlHint;
        public int ControlHintElements => _xLen * HiddenDim;
        public void MarkControlHintDirty() => _hasNonZeroHint = true;

        public void SetCaption(ReadOnlySpan<ushort> capPadded) =>
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dCapIn, capPadded), "H2D(capPadded)");

        public void SetControlHint(ReadOnlySpan<ushort> controlHintBf16)
        {
            if (controlHintBf16.IsEmpty)
            {
                if (_hasNonZeroHint)
                {
                    ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dControlHint, new ushort[_xLen * HiddenDim]), "H2D(ZeroCtrlHint)");
                    _hasNonZeroHint = false;
                }
                return;
            }
            if (controlHintBf16.Length != _xLen * HiddenDim)
                throw new ArgumentException($"ControlNet hint length {controlHintBf16.Length} != expected {_xLen * HiddenDim}.", nameof(controlHintBf16));
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dControlHint, controlHintBf16), "H2D(CtrlHint)");
            _hasNonZeroHint = true;
        }

        public void RunOnDevice(ReadOnlySpan<ushort> tSin)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTSin, tSin), "H2D(tSin)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(ZImageFullDiT)");
        }

        public ushort[] Run(ReadOnlySpan<ushort> xPatches, ReadOnlySpan<ushort> capPadded, ReadOnlySpan<ushort> tSin, ReadOnlySpan<ushort> controlHintBf16)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dXPatches, xPatches), "H2D(xPatches)");
            SetCaption(capPadded);
            SetControlHint(controlHintBf16);
            RunOnDevice(tSin);
            ushort[] outPatches = new ushort[_xLen * PatchDim];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outPatches, _dOutPatches), "D2H(outPatches)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(ZImageFullDiT)");
            return outPatches;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _plan.Dispose();
            foreach (IntPtr b in _owned) MxNativeMethods.BufFree(_ctx, b);
            _owned.Clear();
        }
    }
}
