using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.QwenImage;

/// <summary>
/// Full, end-to-end L0 CUDA Graph DiT for <c>Qwen-Image 2.1</c> (<c>qwen_image_2.1_int8_convrot.safetensors</c>):
/// <c>img_in (64→4096)</c>, <c>txt_in (4096→4096)</c>, <c>time_text_embed</c>, shared <c>modulation.1 (4096→16384)</c>,
/// 32 Int8-ConvRot transformer blocks with QK-RMSNorm + RoPE + PTX FlashAttention-2 + SwiGLU (<c>gate_up/out</c>),
/// and <c>norm_out.linear</c> + <c>proj_out (4096→64)</c>.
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
    /// <summary>SwiGLU FFN intermediate dimension.</summary>
    public const int FfnDim = 12288;
    /// <summary>Number of transformer blocks.</summary>
    public const int NumLayers = 32;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly bool _ownsWeights;
    private readonly BoundedLruCache<(int LH, int LW, int TxtLen), CompiledGraph> _graphCache;
    private bool _disposed;

    /// <summary>Gets the model weight fingerprint.</summary>
    public string Fingerprint => _weights.ModelFingerprint;

    private QwenImage21FullDitPlan(MxContextHandle ctx, ResidentWeightStore weights, bool ownsWeights, int maxCachedShapes)
    {
        _ctx = ctx;
        _weights = weights;
        _ownsWeights = ownsWeights;
        _graphCache = new BoundedLruCache<(int, int, int), CompiledGraph>(maxCachedShapes);
    }

    /// <summary>Loads <c>qwen_image_2.1_int8_convrot.safetensors</c> into GPU weight pool.</summary>
    public static QwenImage21FullDitPlan LoadFromSafeTensors(MxContextHandle ctx, string weightsPath, int maxCachedShapes = 2)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath);
        return new QwenImage21FullDitPlan(ctx, weights, ownsWeights: true, maxCachedShapes);
    }

    /// <summary>Runs one full 32-layer Qwen-Image 2.1 DiT forward pass.</summary>
    public float[] Forward(
        ReadOnlySpan<float> latentNchw,
        int latentH,
        int latentW,
        float sigma,
        ReadOnlySpan<ushort> txtFeatsBf16,
        int txtLen,
        bool enableCudaGraph = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int imgSeq = latentH * latentW;
        if (latentNchw.Length != LatentChannels * imgSeq)
        {
            throw new ArgumentException($"Expected {LatentChannels * imgSeq} latent floats, got {latentNchw.Length}.", nameof(latentNchw));
        }
        if (txtLen <= 0 || txtFeatsBf16.Length != txtLen * HiddenDim)
        {
            throw new ArgumentException("txtFeatsBf16 length must equal txtLen * 4096.", nameof(txtFeatsBf16));
        }

        CompiledGraph g = _graphCache.GetOrAdd((latentH, latentW, txtLen),
            key => CompileForShape(key.LH, key.LW, key.TxtLen, enableCudaGraph));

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
        ushort[] outTokens = g.Run(imgTokens, txtFeatsBf16, tSin);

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

    private CompiledGraph CompileForShape(int latentH, int latentW, int txtLen, bool enableCudaGraph)
    {
        int imgSeq = latentH * latentW;
        int totalSeq = imgSeq + txtLen;
        var owned = new List<IntPtr>();
        const ulong bf16 = 2UL;

        IntPtr dImgIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)imgSeq * LatentChannels * bf16, owned);
        IntPtr dTxtIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)txtLen * HiddenDim * bf16, owned);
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

        float[] ropeHost = ConvRotPlanOps.BuildNeoXRopeSinCosTable(totalSeq, HeadDim, 10000.0);
        IntPtr dRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)ropeHost.Length * sizeof(float), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dRope, ropeHost), "H2D(QwenImgRope)");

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
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_k", dNorm, dK, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_v", dNorm, dV, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dQ, _weights.GetRequiredWeight($"{bp}.attn.norm_q.weight"), dQ, totalSeq * NumHeads, HeadDim, seg, 1e-6f);
                ConvRotPlanOps.AddRmsNorm(plan, dK, _weights.GetRequiredWeight($"{bp}.attn.norm_k.weight"), dK, totalSeq * NumHeads, HeadDim, seg, 1e-6f);
                ConvRotPlanOps.AddRope(plan, dQ, dRope, dQ, totalSeq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddRope(plan, dK, dRope, dK, totalSeq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddFlashSdpa(plan, dQ, dK, dV, dAttn, totalSeq, NumHeads, HeadDim, seg);
                ConvRotPlanOps.AddConvRotLinear(plan, _weights, $"{bp}.attn.to_out.0", dAttn, dProj, dActI8, dActScale, dGemmI32, totalSeq, HiddenDim, HiddenDim, seg);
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
                var g2 = g1 with { Gate = dGateMlp };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in g2), $"{bp}.res_mlp");
            }

            // Segment 33: norm_out.linear + proj_out on image slice
            ConvRotPlanOps.AddBf16Gemm(plan, dTEmb, _weights.GetRequiredWeight("norm_out.linear.weight"), dFinalScale, 1, HiddenDim, HiddenDim, 33, "norm_out.lin");
            ConvRotPlanOps.AddLayerNorm(plan, dHiddenImg, dNorm, imgSeq, HiddenDim, 33, eps: 1e-6f, scale: dFinalScale);
            ConvRotPlanOps.AddBf16Gemm(plan, dNorm, _weights.GetRequiredWeight("proj_out.weight"), dImgOut, imgSeq, LatentChannels, HiddenDim, 33, "proj_out");

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(QwenImg21)");
            return new CompiledGraph(_ctx, plan, owned, dImgIn, dTxtIn, dTSin, dImgOut, imgSeq);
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
        private readonly IntPtr _dTSin;
        private readonly IntPtr _dImgOut;
        private readonly int _imgSeq;
        private bool _disposed;

        public CompiledGraph(MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> owned,
            IntPtr dImgIn, IntPtr dTxtIn, IntPtr dTSin, IntPtr dImgOut, int imgSeq)
        {
            _ctx = ctx;
            _plan = plan;
            _owned = owned;
            _dImgIn = dImgIn;
            _dTxtIn = dTxtIn;
            _dTSin = dTSin;
            _dImgOut = dImgOut;
            _imgSeq = imgSeq;
        }

        public ushort[] Run(ReadOnlySpan<ushort> imgTokens, ReadOnlySpan<ushort> txtTokens, ReadOnlySpan<ushort> tSin)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dImgIn, imgTokens), "H2D(qImgIn)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTxtIn, txtTokens), "H2D(qTxtIn)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTSin, tSin), "H2D(qTSin)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(QwenImg21)");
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
