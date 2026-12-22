using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

[assembly: InternalsVisibleTo("MxEngine.Tests.Unit")]

namespace MxEngine.Models.QwenImage;

/// <summary>
/// Full, end-to-end L0 CUDA Graph DiT for <c>Qwen-Image 2.1</c> (<c>qwen_image_2.1_int8_convrot.safetensors</c>):
/// <c>img_in (64→4096)</c>, <c>txt_in (4096→4096)</c>, <c>time_text_embed</c>, shared <c>modulation.1 (4096→16384)</c>,
/// 32 Int8-ConvRot transformer blocks with QK-RMSNorm + 3D mRoPE (<c>[16, 56, 56]</c>, <c>theta=10000</c>) +
/// PTX FlashAttention-2 + SwiGLU (<c>gate_up/out</c>), and <c>norm_out.linear</c> + <c>proj_out (4096→64)</c>.
/// Implements token-length bucketing (<see cref="TokenLengthBucketer"/>) and pure-GPU Euler sampling
/// with zero per-step CPU/GPU latent transfers (AGENTS.md C-09, Audit P1-03).
/// </summary>
public sealed class QwenImage21FullDitPlan : IDisposable
{
    /// <summary>Latent channel count (64 channels, 16x spatial downsample).</summary>
    public const int LatentChannels = 64;
    /// <summary>Hidden dimension.</summary>
    public const int HiddenDim = 4096;
    /// <summary>Attention head count.</summary>
    public const int NumHeads = 32;
    /// <summary>Dimension per head.</summary>
    public const int HeadDim = 128;
    /// <summary>3D mRoPE axis split [frame=16, height=56, width=56] summing to <see cref="HeadDim"/>.</summary>
    public static readonly int[] MRopeAxes = [16, 56, 56];
    /// <summary>SwiGLU FFN intermediate dimension.</summary>
    public const int FfnDim = 12288;
    /// <summary>Number of transformer blocks.</summary>
    public const int NumLayers = 32;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly WeightPatch? _loraPatch;
    private readonly bool _ownsWeights;
    private readonly BoundedLruCache<(int LH, int LW, int TxtBucket), CompiledGraph> _graphCache;
    private bool _disposed;

    /// <summary>Gets the model weight (plus optional LoRA overlay) fingerprint.</summary>
    public string Fingerprint => _loraPatch is null
        ? _weights.ModelFingerprint
        : $"{_weights.ModelFingerprint}+lora:{_loraPatch.PatchFingerprint}";

    private QwenImage21FullDitPlan(MxContextHandle ctx, ResidentWeightStore weights, WeightPatch? loraPatch, bool ownsWeights, int maxCachedShapes)
    {
        _ctx = ctx;
        _weights = weights;
        _loraPatch = loraPatch;
        _ownsWeights = ownsWeights;
        _graphCache = new BoundedLruCache<(int, int, int), CompiledGraph>(maxCachedShapes);
    }

    /// <summary>Loads <c>qwen_image_2.1_int8_convrot.safetensors</c> into GPU weight pool.</summary>
    public static QwenImage21FullDitPlan LoadFromSafeTensors(MxContextHandle ctx, string weightsPath, int maxCachedShapes = 2, WeightPatch? loraPatch = null)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath);
        return new QwenImage21FullDitPlan(ctx, weights, loraPatch, ownsWeights: true, maxCachedShapes);
    }

    /// <summary>
    /// Creates a LoRA-overlaid view sharing this plan's immutable base weights in VRAM with zero weight duplication
    /// (AGENTS.md A-33, Audit E07).
    /// </summary>
    public QwenImage21FullDitPlan CreateWithLora(WeightPatch loraPatch, int maxCachedShapes = 2)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(loraPatch);
        return new QwenImage21FullDitPlan(_ctx, _weights, loraPatch, ownsWeights: false, maxCachedShapes);
    }

    /// <summary>
    /// Builds the Qwen-Image 2.1 3D mRoPE table (<c>axes=[16, 56, 56]</c>, <c>theta=10000</c>) in
    /// NeoX half-split <c>[sin(0..63), cos(0..63)]</c> layout for <c>[img(H*W), txt(txtLen)]</c> tokens (Audit P1-03).
    /// </summary>
    public static float[] Build3DMRopeTable(int latentH, int latentW, int txtLen, double theta = 10000.0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(latentH);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(latentW);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(txtLen);

        int imgSeq = latentH * latentW;
        int totalSeq = imgSeq + txtLen;
        const int half = HeadDim / 2; // 64
        const int halfT = 8;          // 16 / 2
        const int halfH = 28;         // 56 / 2
        const int halfW = 28;         // 56 / 2

        double[] invT = new double[halfT];
        for (int i = 0; i < halfT; i++) invT[i] = 1.0 / Math.Pow(theta, (2.0 * i) / 16.0);
        double[] invH = new double[halfH];
        for (int i = 0; i < halfH; i++) invH[i] = 1.0 / Math.Pow(theta, (2.0 * i) / 56.0);
        double[] invW = new double[halfW];
        for (int i = 0; i < halfW; i++) invW[i] = 1.0 / Math.Pow(theta, (2.0 * i) / 56.0);

        float[] table = new float[totalSeq * HeadDim];
        int hCenter = latentH / 2;
        int wCenter = latentW / 2;

        // Image tokens: (frame=0, y - H/2, x - W/2)
        for (int y = 0; y < latentH; y++)
        {
            double py = y - hCenter;
            for (int x = 0; x < latentW; x++)
            {
                double px = x - wCenter;
                int row = (y * latentW + x) * HeadDim;
                for (int i = 0; i < halfT; i++)
                {
                    table[row + i] = 0.0f;            // sin(0)
                    table[row + half + i] = 1.0f;     // cos(0)
                }
                for (int i = 0; i < halfH; i++)
                {
                    double a = py * invH[i];
                    table[row + halfT + i] = (float)Math.Sin(a);
                    table[row + half + halfT + i] = (float)Math.Cos(a);
                }
                for (int i = 0; i < halfW; i++)
                {
                    double a = px * invW[i];
                    table[row + halfT + halfH + i] = (float)Math.Sin(a);
                    table[row + half + halfT + halfH + i] = (float)Math.Cos(a);
                }
            }
        }

        // Text tokens: sequential 1D index starting past image spatial extent on all 3 axes
        int txtStartPos = Math.Max(latentH - hCenter, latentW - wCenter) + 1;
        for (int t = 0; t < txtLen; t++)
        {
            double p = txtStartPos + t;
            int row = (imgSeq + t) * HeadDim;
            for (int i = 0; i < halfT; i++)
            {
                double a = p * invT[i];
                table[row + i] = (float)Math.Sin(a);
                table[row + half + i] = (float)Math.Cos(a);
            }
            for (int i = 0; i < halfH; i++)
            {
                double a = p * invH[i];
                table[row + halfT + i] = (float)Math.Sin(a);
                table[row + half + halfT + i] = (float)Math.Cos(a);
            }
            for (int i = 0; i < halfW; i++)
            {
                double a = p * invW[i];
                table[row + halfT + halfH + i] = (float)Math.Sin(a);
                table[row + half + halfT + halfH + i] = (float)Math.Cos(a);
            }
        }

        return table;
    }

    /// <summary>Runs one full 32-layer Qwen-Image 2.1 DiT forward pass with masked FlashAttention-2 (Audit D13).</summary>
    public float[] Forward(
        ReadOnlySpan<float> latentNchw,
        int latentH,
        int latentW,
        float sigma,
        ReadOnlySpan<ushort> txtFeatsBf16,
        int txtLen,
        bool enableCudaGraph = true,
        bool useBucketing = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int imgSeq = latentH * latentW;
        ValidateInputs(latentNchw.Length, imgSeq, txtFeatsBf16.Length, txtLen);

        int txtBucket = useBucketing ? TokenLengthBucketer.Bucketize(txtLen) : txtLen;
        CompiledGraph g = _graphCache.GetOrAdd((latentH, latentW, txtBucket),
            key => CompileForShape(key.LH, key.LW, key.TxtBucket, enableCudaGraph));

        ushort[] txtPadded = PadTextFeats(txtFeatsBf16, txtLen, txtBucket);

        // NCHW [64, H, W] -> [H*W, 64] BF16
        ushort[] imgTokens = new ushort[imgSeq * LatentChannels];
        for (int s = 0; s < imgSeq; s++)
        {
            int dst = s * LatentChannels;
            for (int c = 0; c < LatentChannels; c++)
            {
                imgTokens[dst + c] = ConvRotPlanOps.FloatToBf16(latentNchw[c * imgSeq + s]);
            }
        }

        ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16(sigma * 1000.0f, dim: 256, maxPeriod: 10000.0f);
        ushort[] outTokens = g.Run(imgTokens, txtPadded, txtLen, tSin);

        // [H*W, 64] BF16 -> NCHW [64, H, W] FP32
        float[] output = new float[LatentChannels * imgSeq];
        for (int s = 0; s < imgSeq; s++)
        {
            int src = s * LatentChannels;
            for (int c = 0; c < LatentChannels; c++)
            {
                output[c * imgSeq + s] = ConvRotPlanOps.Bf16ToFloat(outTokens[src + c]);
            }
        }
        return output;
    }

    /// <summary>
    /// Executes pure-GPU Flow-Matching Euler sampling for Qwen-Image 2.1 (AGENTS.md C-09, Audit P1-03):
    /// keeps the FP32 latent 100% resident on GPU across all sampling steps with zero per-step D2H/H2D latent copies,
    /// bucketed text lengths, and true 3D mRoPE.
    /// </summary>
    public float[] SampleEulerOnGpu(
        ReadOnlySpan<float> initialLatentNchw,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posTxtBf16,
        int posTxtLen,
        ReadOnlySpan<ushort> negTxtBf16,
        int negTxtLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool enableCudaGraph = true,
        Action<int, int>? onStepProgress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int imgSeq = latentH * latentW;
        ValidateInputs(initialLatentNchw.Length, imgSeq, posTxtBf16.Length, posTxtLen);

        float[] sigmas = QwenImage21Sampling.BuildSigmas(steps, shift);
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] noiseNchw = new float[initialLatentNchw.Length];
        for (int i = 0; i < noiseNchw.Length; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            noiseNchw[i] = (float)(mag * Math.Cos(theta));
            if (i + 1 < noiseNchw.Length) noiseNchw[i + 1] = (float)(mag * Math.Sin(theta));
        }

        // Convert NCHW [64, H, W] -> token-major [H*W, 64] FP32 ONCE before the GPU loop
        float[] xTokensF32 = new float[imgSeq * LatentChannels];
        for (int s = 0; s < imgSeq; s++)
        {
            int dst = s * LatentChannels;
            for (int c = 0; c < LatentChannels; c++)
            {
                xTokensF32[dst + c] = noiseNchw[c * imgSeq + s];
            }
        }

        bool useCfg = cfgScale > 1.0001f && negTxtLen > 0;
        int posBucket = TokenLengthBucketer.Bucketize(posTxtLen);
        CompiledGraph posGraph = _graphCache.GetOrAdd((latentH, latentW, posBucket),
            key => CompileForShape(key.LH, key.LW, key.TxtBucket, enableCudaGraph));
        ushort[] posTxtPadded = PadTextFeats(posTxtBf16, posTxtLen, posBucket);

        CompiledGraph? negGraph = null;
        ushort[]? negTxtPadded = null;
        if (useCfg)
        {
            int negBucket = TokenLengthBucketer.Bucketize(negTxtLen);
            negGraph = _graphCache.GetOrAdd((latentH, latentW, negBucket),
                key => CompileForShape(key.LH, key.LW, key.TxtBucket, enableCudaGraph));
            negTxtPadded = PadTextFeats(negTxtBf16, negTxtLen, negBucket);
        }

        long elemCount = xTokensF32.Length;
        bool sameGraphForCfg = useCfg && ReferenceEquals(posGraph, negGraph);

        ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, (ulong)elemCount * sizeof(float), out IntPtr dLatentF32), "BufAlloc(QwenLatF32)");
        IntPtr dCondScratch = IntPtr.Zero;
        if (sameGraphForCfg)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, (ulong)elemCount * 2UL, out dCondScratch), "BufAlloc(QwenCondScratch)");
        }

        try
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dLatentF32, xTokensF32), "H2D(QwenLatF32)");
            if (!sameGraphForCfg)
            {
                posGraph.SetText(posTxtPadded, posTxtLen);
                negGraph?.SetText(negTxtPadded!, negTxtLen);
            }

            for (int step = 0; step < steps; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float sigma = sigmas[step];
                float dt = sigmas[step + 1] - sigma;
                ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16(sigma * 1000.0f, dim: 256, maxPeriod: 10000.0f);

                if (sameGraphForCfg) posGraph.SetText(posTxtPadded, posTxtLen);
                ConvRotPlanOps.Check(MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, posGraph.ImgInDevicePtr, elemCount), "SamplerF32ToBf16(QwenPos)");
                posGraph.RunOnDevice(tSin);

                if (useCfg && negGraph is not null)
                {
                    IntPtr condOut = posGraph.ImgOutDevicePtr;
                    if (sameGraphForCfg)
                    {
                        // Audit D07/C-09: pure async GPU D2D copy (zero host sync / zero D2H / zero H2D!)
                        ConvRotPlanOps.Check(MxNativeMethods.BufCopyD2DAsync(_ctx, dCondScratch, posGraph.ImgOutDevicePtr, (ulong)elemCount * 2UL), "D2D(QwenCondSave)");
                        condOut = dCondScratch;
                        negGraph.SetText(negTxtPadded!, negTxtLen);
                    }
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, negGraph.ImgInDevicePtr, elemCount), "SamplerF32ToBf16(QwenNeg)");
                    negGraph.RunOnDevice(tSin);
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerEulerStep(_ctx, dLatentF32, condOut, negGraph.ImgOutDevicePtr, cfgScale, dt, elemCount), "SamplerEulerStep(QwenCfg)");
                }
                else
                {
                    ConvRotPlanOps.Check(MxNativeMethods.SamplerEulerStep(_ctx, dLatentF32, posGraph.ImgOutDevicePtr, IntPtr.Zero, 1.0f, dt, elemCount), "SamplerEulerStep(QwenNoCfg)");
                }
                onStepProgress?.Invoke(step + 1, steps);
            }

            float[] finalTokensF32 = new float[elemCount];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, finalTokensF32, dLatentF32), "D2H(QwenFinal)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "Sync(QwenFinal)");

            // [H*W, 64] FP32 -> NCHW [64, H, W] FP32 ONCE after the GPU loop
            float[] outputNchw = new float[LatentChannels * imgSeq];
            for (int s = 0; s < imgSeq; s++)
            {
                int src = s * LatentChannels;
                for (int c = 0; c < LatentChannels; c++)
                {
                    outputNchw[c * imgSeq + s] = finalTokensF32[src + c];
                }
            }
            return outputNchw;
        }
        finally
        {
            if (dCondScratch != IntPtr.Zero) _ = MxNativeMethods.BufFree(_ctx, dCondScratch);
            _ = MxNativeMethods.BufFree(_ctx, dLatentF32);
        }
    }

    private static void ValidateInputs(int latentLen, int imgSeq, int txtLenElems, int txtLen)
    {
        if (latentLen != LatentChannels * imgSeq)
        {
            throw new ArgumentException($"Expected {LatentChannels * imgSeq} latent floats, got {latentLen}.", nameof(latentLen));
        }
        if (txtLen <= 0 || txtLenElems != txtLen * HiddenDim)
        {
            throw new ArgumentException("txtFeatsBf16 length must equal txtLen * 4096.", nameof(txtLenElems));
        }
    }

    /// <summary>
    /// Diagnostic helper for Audit D13 proving that arbitrary values in padded text slots
    /// <c>[txtLen..bucketLen)</c> have EXACTLY ZERO effect across all 32 masked FlashAttention-2 layers.
    /// </summary>
    internal float[] ForwardWithCustomPadFill(
        ReadOnlySpan<float> latentNchw,
        int latentH,
        int latentW,
        float sigma,
        ReadOnlySpan<ushort> txtFeatsBf16,
        int txtLen,
        float padFillValue,
        bool enableCudaGraph = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int imgSeq = latentH * latentW;
        ValidateInputs(latentNchw.Length, imgSeq, txtFeatsBf16.Length, txtLen);

        int txtBucket = TokenLengthBucketer.Bucketize(txtLen);
        CompiledGraph g = _graphCache.GetOrAdd((latentH, latentW, txtBucket),
            key => CompileForShape(key.LH, key.LW, key.TxtBucket, enableCudaGraph));

        ushort[] txtPadded = new ushort[txtBucket * HiddenDim];
        txtFeatsBf16.Slice(0, txtLen * HiddenDim).CopyTo(txtPadded);
        ushort fillBf16 = ConvRotPlanOps.FloatToBf16(padFillValue);
        for (int i = txtLen * HiddenDim; i < txtPadded.Length; i++) txtPadded[i] = fillBf16;

        ushort[] imgTokens = new ushort[imgSeq * LatentChannels];
        for (int s = 0; s < imgSeq; s++)
        {
            int dst = s * LatentChannels;
            for (int c = 0; c < LatentChannels; c++)
                imgTokens[dst + c] = ConvRotPlanOps.FloatToBf16(latentNchw[c * imgSeq + s]);
        }

        ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16(sigma * 1000.0f, dim: 256, maxPeriod: 10000.0f);
        ushort[] outTokens = g.Run(imgTokens, txtPadded, txtLen, tSin);

        float[] output = new float[LatentChannels * imgSeq];
        for (int s = 0; s < imgSeq; s++)
        {
            int src = s * LatentChannels;
            for (int c = 0; c < LatentChannels; c++)
                output[c * imgSeq + s] = ConvRotPlanOps.Bf16ToFloat(outTokens[src + c]);
        }
        return output;
    }

    /// <summary>Zero-pads text embeddings to <paramref name="bucketLen"/>; masked FlashAttention-2 excludes padded keys (Audit D13).</summary>
    private static ushort[] PadTextFeats(ReadOnlySpan<ushort> txtFeatsBf16, int txtLen, int bucketLen)
    {
        ushort[] padded = new ushort[bucketLen * HiddenDim];
        txtFeatsBf16.Slice(0, txtLen * HiddenDim).CopyTo(padded);
        return padded;
    }

    private CompiledGraph CompileForShape(int latentH, int latentW, int txtLen, bool enableCudaGraph)
    {
        int imgSeq = latentH * latentW;
        int totalSeq = imgSeq + txtLen;
        var owned = new List<IntPtr>();
        const ulong bf16 = 2UL;

        IntPtr dImgIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)imgSeq * LatentChannels * bf16, owned);
        IntPtr dTxtIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)txtLen * HiddenDim * bf16, owned);
        IntPtr dValidSeqLen = ConvRotPlanOps.AllocAct(_ctx, sizeof(int), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<int>(_ctx, dValidSeqLen, [totalSeq]), "H2D(InitValidSeqLen)");
        IntPtr dTSin = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dTEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);
        IntPtr dTEmb2 = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);
        IntPtr dModOut = ConvRotPlanOps.AllocAct(_ctx, 16384UL * bf16, owned);
        IntPtr dFinalScale = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);
        IntPtr dZeroShift = ConvRotPlanOps.AllocAct(_ctx, (ulong)HiddenDim * bf16, owned);

        IntPtr dImgEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)imgSeq * HiddenDim * bf16, owned);
        IntPtr dTxtNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)txtLen * HiddenDim * bf16, owned);
        IntPtr dTxtMid = ConvRotPlanOps.AllocAct(_ctx, (ulong)txtLen * HiddenDim * bf16, owned);
        IntPtr dTxtEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)txtLen * HiddenDim * bf16, owned);
        IntPtr dHidden = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dQ = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dK = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dV = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dAttn = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dProj = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * HiddenDim * bf16, owned);
        IntPtr dGateUp = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * (FfnDim * 2) * bf16, owned);
        IntPtr dGate = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * FfnDim * bf16, owned);
        IntPtr dUp = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * FfnDim * bf16, owned);
        IntPtr dSwiglu = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * FfnDim * bf16, owned);
        IntPtr dImgOut = ConvRotPlanOps.AllocAct(_ctx, (ulong)imgSeq * LatentChannels * bf16, owned);

        IntPtr dActI8 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * FfnDim, owned);
        IntPtr dActScale = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * sizeof(float), owned);
        IntPtr dGemmI32 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * (FfnDim * 2) * sizeof(int), owned);
        IntPtr dLoraMid = (_loraPatch is not null && _loraPatch.MaxRank > 0)
            ? ConvRotPlanOps.AllocAct(_ctx, (ulong)totalSeq * (ulong)_loraPatch.MaxRank * bf16, owned)
            : IntPtr.Zero;

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, dZeroShift, new ushort[HiddenDim]), "H2D(ZeroShift)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dModOut, 0, (ulong)HiddenDim * bf16, out IntPtr dScaleMsa), "Slice(sMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dModOut, (ulong)HiddenDim * bf16, (ulong)HiddenDim * bf16, out IntPtr dGateMsa), "Slice(gMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dModOut, (ulong)HiddenDim * 2 * bf16, (ulong)HiddenDim * bf16, out IntPtr dScaleMlp), "Slice(sMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dModOut, (ulong)HiddenDim * 3 * bf16, (ulong)HiddenDim * bf16, out IntPtr dGateMlp), "Slice(gMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dHidden, 0, (ulong)imgSeq * HiddenDim * bf16, out IntPtr dHiddenImg), "Slice(hImg)");
        owned.Add(dScaleMsa);
        owned.Add(dGateMsa);
        owned.Add(dScaleMlp);
        owned.Add(dGateMlp);
        owned.Add(dHiddenImg);

        // Audit P1-03: True 3D mRoPE [16, 56, 56] instead of 1D NeoX RoPE
        float[] ropeHost = Build3DMRopeTable(latentH, latentW, txtLen, 10000.0);
        IntPtr dRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)ropeHost.Length * sizeof(float), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dRope, ropeHost), "H2D(QwenImg3DMRope)");

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate(QwenImg21)");
        try
        {
            // Segment 0: img_in, txt_in, time_text_embed, shared modulation.1
            ConvRotPlanOps.AddBf16Gemm(plan, dImgIn, _weights.GetRequiredWeight("img_in.weight"), dImgEmb, imgSeq, HiddenDim, LatentChannels, 0, "img_in");
            ConvRotPlanOps.AddRmsNorm(plan, dTxtIn, _weights.GetRequiredWeight("txt_in.text_norm.weight"), dTxtNorm, txtLen, HiddenDim, 0, 1e-6f);
            ConvRotPlanOps.AddBf16Gemm(plan, dTxtNorm, _weights.GetRequiredWeight("txt_in.in_layer.weight"), dTxtMid, txtLen, HiddenDim, HiddenDim, 0, "txt_in.0");
            ConvRotPlanOps.AddSilu(plan, dTxtMid, dTxtMid, (long)txtLen * HiddenDim, 0);
            ConvRotPlanOps.AddBf16Gemm(plan, dTxtMid, _weights.GetRequiredWeight("txt_in.out_layer.weight"), dTxtEmb, txtLen, HiddenDim, HiddenDim, 0, "txt_in.1");

            ConvRotPlanOps.AddBf16Gemm(plan, dTSin, _weights.GetRequiredWeight("time_text_embed.timestep_embedder.linear_1.weight"), dTEmb, 1, HiddenDim, 256, 0, "t_emb.1");
            ConvRotPlanOps.AddSilu(plan, dTEmb, dTEmb, HiddenDim, 0);
            ConvRotPlanOps.AddBf16Gemm(plan, dTEmb, _weights.GetRequiredWeight("time_text_embed.timestep_embedder.linear_2.weight"), dTEmb2, 1, HiddenDim, HiddenDim, 0, "t_emb.2");
            ConvRotPlanOps.AddSilu(plan, dTEmb2, dTEmb, HiddenDim, 0);
            ConvRotPlanOps.AddBf16Gemm(plan, dTEmb, _weights.GetRequiredWeight("modulation.1.weight"), dModOut, 1, 16384, HiddenDim, 0, "mod.1");

            var concat = new MxConcatSeqDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SegmentId = 0,
                CountA = (long)imgSeq * HiddenDim,
                CountB = (long)txtLen * HiddenDim,
                A = dImgEmb,
                B = dTxtEmb,
                Out = dHidden,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(plan, in concat), "concat_img_txt");

            // Segments 1..32: 32 Int8-ConvRot transformer blocks
            for (int li = 0; li < NumLayers; li++)
            {
                int seg = li + 1;
                string bp = $"transformer_blocks.{li}";

                ConvRotPlanOps.AddLayerNorm(plan, dHidden, dNorm, totalSeq, HiddenDim, seg, eps: 1e-6f, shift: dZeroShift, scale: dScaleMsa);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_q", dNorm, dQ, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attn.to_q", dNorm, dQ, dLoraMid, totalSeq, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_k", dNorm, dK, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attn.to_k", dNorm, dK, dLoraMid, totalSeq, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_v", dNorm, dV, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attn.to_v", dNorm, dV, dLoraMid, totalSeq, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dQ, _weights.GetRequiredWeight($"{bp}.attn.norm_q.weight"), dQ, totalSeq * NumHeads, HeadDim, seg, 1e-6f);
                ConvRotPlanOps.AddRmsNorm(plan, dK, _weights.GetRequiredWeight($"{bp}.attn.norm_k.weight"), dK, totalSeq * NumHeads, HeadDim, seg, 1e-6f);
                ConvRotPlanOps.AddRope(plan, dQ, dRope, dQ, totalSeq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddRope(plan, dK, dRope, dK, totalSeq, NumHeads, HeadDim, seg);
                // Audit D13: true dynamic key-padding-masked FlashAttention-2 (CUDA-Graph compatible, zero softmax distortion!)
                var sdpaMasked = new MxSdpaMaskedDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSdpaMaskedDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SeqLen = totalSeq,
                    NumHeads = NumHeads,
                    HeadDim = HeadDim,
                    SegmentId = seg,
                    Q = dQ,
                    K = dK,
                    V = dV,
                    Out = dAttn,
                    ValidSeqLenI32 = dValidSeqLen,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSdpaMasked(plan, in sdpaMasked), $"{bp}.sdpa_masked");
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_out.0", dAttn, dProj, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.attn.to_out.0", dAttn, dProj, dLoraMid, totalSeq, seg);
                var g1 = new MxResidualGateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = totalSeq,
                    HiddenDim = HiddenDim,
                    SegmentId = seg,
                    X = dHidden,
                    Residual = dProj,
                    Gate = dGateMsa,
                    Out = dHidden,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in g1), $"{bp}.res_attn");

                ConvRotPlanOps.AddLayerNorm(plan, dHidden, dNorm, totalSeq, HiddenDim, seg, eps: 1e-6f, shift: dZeroShift, scale: dScaleMlp);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.img_mlp.gate_up", dNorm, dGateUp, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, FfnDim * 2, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.img_mlp.gate_up", dNorm, dGateUp, dLoraMid, totalSeq, seg);

                var sGate = new MxCopySubmatrixDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = totalSeq,
                    Cols = FfnDim,
                    SrcStrideCols = FfnDim * 2,
                    SrcRowOffset = 0,
                    SrcColOffset = 0,
                    SegmentId = seg,
                    Src = dGateUp,
                    Out = dGate,
                };
                var sUp = sGate with { SrcColOffset = FfnDim, Out = dUp };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(plan, in sGate), $"{bp}.split_gate");
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(plan, in sUp), $"{bp}.split_up");
                ConvRotPlanOps.AddSwigluPair(plan, dGate, dUp, dSwiglu, (long)totalSeq * FfnDim, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.img_mlp.out", dSwiglu, dProj, dActI8, dActScale, dGemmI32, totalSeq, FfnDim, HiddenDim, seg);
                ConvRotPlanOps.AddLoraBypass(plan, _loraPatch, $"{bp}.img_mlp.out", dSwiglu, dProj, dLoraMid, totalSeq, seg);
                var g2 = g1 with { Gate = dGateMlp };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in g2), $"{bp}.res_mlp");
            }

            // Segment 33: norm_out.linear + proj_out on image slice
            ConvRotPlanOps.AddBf16Gemm(plan, dTEmb, _weights.GetRequiredWeight("norm_out.linear.weight"), dFinalScale, 1, HiddenDim, HiddenDim, 33, "norm_out.lin");
            ConvRotPlanOps.AddLayerNorm(plan, dHiddenImg, dNorm, imgSeq, HiddenDim, 33, eps: 1e-6f, scale: dFinalScale);
            ConvRotPlanOps.AddBf16Gemm(plan, dNorm, _weights.GetRequiredWeight("proj_out.weight"), dImgOut, imgSeq, LatentChannels, HiddenDim, 33, "proj_out");

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(QwenImg21)");
            return new CompiledGraph(_ctx, plan, owned, dImgIn, dTxtIn, dValidSeqLen, dTSin, dImgOut, imgSeq, txtLen);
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

    private sealed class CompiledGraph : IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly MxPlanHandle _plan;
        private readonly List<IntPtr> _owned;
        private readonly IntPtr _dImgIn;
        private readonly IntPtr _dTxtIn;
        private readonly IntPtr _dValidSeqLen;
        private readonly IntPtr _dTSin;
        private readonly IntPtr _dImgOut;
        private readonly int _imgSeq;
        private readonly int _txtBucket;
        private bool _disposed;

        public IntPtr ImgInDevicePtr => _dImgIn;
        public IntPtr ImgOutDevicePtr => _dImgOut;

        public CompiledGraph(MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> owned,
            IntPtr dImgIn, IntPtr dTxtIn, IntPtr dValidSeqLen, IntPtr dTSin, IntPtr dImgOut, int imgSeq, int txtBucket)
        {
            _ctx = ctx;
            _plan = plan;
            _owned = owned;
            _dImgIn = dImgIn;
            _dTxtIn = dTxtIn;
            _dValidSeqLen = dValidSeqLen;
            _dTSin = dTSin;
            _dImgOut = dImgOut;
            _imgSeq = imgSeq;
            _txtBucket = txtBucket;
        }

        public void SetText(ReadOnlySpan<ushort> txtPadded, int actualTxtLen)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTxtIn, txtPadded), "H2D(qTxtIn)");
            int clampedTxt = Math.Clamp(actualTxtLen, 1, _txtBucket);
            int validSeq = _imgSeq + clampedTxt;
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<int>(_ctx, _dValidSeqLen, [validSeq]), "H2D(qValidSeqLen)");
        }

        public void RunOnDevice(ReadOnlySpan<ushort> tSin)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTSin, tSin), "H2D(qTSin)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(QwenImg21)");
        }

        public ushort[] Run(ReadOnlySpan<ushort> imgTokens, ReadOnlySpan<ushort> txtTokens, int actualTxtLen, ReadOnlySpan<ushort> tSin)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dImgIn, imgTokens), "H2D(qImgIn)");
            SetText(txtTokens, actualTxtLen);
            RunOnDevice(tSin);
            ushort[] outTokens = new ushort[_imgSeq * LatentChannels];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outTokens, _dImgOut), "D2H(qImgOut)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(QwenImg21)");
            return outTokens;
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
