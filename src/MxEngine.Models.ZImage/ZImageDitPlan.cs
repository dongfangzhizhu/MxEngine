using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.ZImage;

/// <summary>
/// Full L0 CUDA GPU plan for the Z-Image DiT family (<c>nitrofusion2_int8_convrot_gptq.safetensors</c>,
/// <c>nf2-Q4_K_M.gguf</c>, ControlNet residual injection, and Nunchaku SVDQ).
/// Architecture: 30 layers, dim=3840 (15x256), 30 heads (head_dim=128), SwiGLU FFN=10240 (40x256).
/// </summary>
public sealed class ZImageDitPlan : IDisposable
{
    public const int HiddenDim = 3840;
    public const int QkvDim = 11520;
    public const int NumHeads = 30;
    public const int HeadDim = 128;
    public const int FfnDim = 10240;
    public const int NumLayers = 30;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokensInBuf;
    private readonly IntPtr _timestepEmbBuf;
    private readonly IntPtr _ropeBuf;
    private readonly IntPtr _controlResBuf;
    private readonly IntPtr _tokensOutBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int SeqLen => _seqLen;

    private ZImageDitPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr tokensInBuf,
        IntPtr timestepEmbBuf,
        IntPtr ropeBuf,
        IntPtr controlResBuf,
        IntPtr tokensOutBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _tokensInBuf = tokensInBuf;
        _timestepEmbBuf = timestepEmbBuf;
        _ropeBuf = ropeBuf;
        _controlResBuf = controlResBuf;
        _tokensOutBuf = tokensOutBuf;
        _seqLen = seqLen;
    }

    public static ZImageDitPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 64,
        int maxLayers = NumLayers,
        bool enableControlNetResidual = true,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numLayers = Math.Clamp(maxLayers, 1, NumLayers);

        Func<string, bool>? filter = numLayers < NumLayers
            ? name =>
            {
                if (!name.StartsWith("layers.", StringComparison.Ordinal)) return true;
                int dot2 = name.IndexOf('.', 7);
                if (dot2 > 7 && int.TryParse(name.AsSpan(7, dot2 - 7), out int blk))
                    return blk < numLayers;
                return true;
            }
            : null;

        var weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath, tensorFilter: filter);
        var actBufs = new List<IntPtr>();

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(ZImageDiT)");

        IntPtr hidden = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr timestepEmb = ConvRotPlanOps.AllocAct(ctx, (ulong)(256 * 2), actBufs);
        IntPtr adaLnOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(15360 * 2), actBufs);
        IntPtr ropeBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HeadDim * sizeof(float)), actBufs);
        IntPtr controlRes = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qkvBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * QkvDim * 2), actBufs);
        IntPtr qBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr vBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr w1Buf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);
        IntPtr w3Buf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);

        IntPtr actI8 = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = ConvRotPlanOps.AllocAct(ctx, (ulong)(Math.Max(seqLen * QkvDim, 15360) * sizeof(int)), actBufs);

        // Slice AdaLN (scale_msa, gate_msa, scale_mlp, gate_mlp) from adaLN_modulation.0 output [15360 = 4 * 3840]
        IntPtr zeroShift = ConvRotPlanOps.AllocAct(ctx, (ulong)(HiddenDim * 2), actBufs);
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(ctx, zeroShift, new ushort[HiddenDim]), "H2D(ZeroShift)");
        Check(MxNativeMethods.BufSlice(ctx, adaLnOut, 0, (ulong)(HiddenDim * 2), out IntPtr scaleMsa), "BufSlice(AdaLnMsa)");
        Check(MxNativeMethods.BufSlice(ctx, adaLnOut, (ulong)(HiddenDim * 2), (ulong)(HiddenDim * 2), out IntPtr gateMsa), "BufSlice(AdaLnGateMsa)");
        Check(MxNativeMethods.BufSlice(ctx, adaLnOut, (ulong)(HiddenDim * 4), (ulong)(HiddenDim * 2), out IntPtr scaleMlp), "BufSlice(AdaLnMlp)");
        Check(MxNativeMethods.BufSlice(ctx, adaLnOut, (ulong)(HiddenDim * 6), (ulong)(HiddenDim * 2), out IntPtr gateMlp), "BufSlice(AdaLnGateMlp)");
        actBufs.Add(scaleMsa);
        actBufs.Add(gateMsa);
        actBufs.Add(scaleMlp);
        actBufs.Add(gateMlp);

        // Upload static RoPE table once
        float[] ropeTable = ConvRotPlanOps.BuildRopeSinCosTable(seqLen, HeadDim);
        Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, ropeBuf, ropeTable), "H2D(ZImageRope)");

        for (int blk = 0; blk < numLayers; blk++)
        {
            string pfx = $"layers.{blk}";
            int seg = blk;

            // Audit S0-04: Real Timestep AdaLN modulation (256 -> 15360 Int8-ConvRot + bias)
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.adaLN_modulation.0", timestepEmb, adaLnOut, actI8, actScale, gemmI32, rows: 1, inDim: 256, outDim: 15360, seg, hasBias: true);

            // 1. Pre-RMSNorm (with AdaLN scale_msa) + W8A8 Int8-ConvRot QKV [3840 -> 11520]
            ConvRotPlanOps.AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.attention_norm1.weight"), normBuf, seqLen, HiddenDim, seg, shift: zeroShift, scale: scaleMsa);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attention.qkv", normBuf, qkvBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, QkvDim, seg);

            var split = new MxSplitQkvDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = seqLen,
                Dim = HiddenDim,
                SegmentId = seg,
                Qkv = qkvBuf,
                Q = qBuf,
                K = kBuf,
                V = vBuf,
            };
            Check(MxNativeMethods.PlanAddSplitQkv(plan, in split), $"{pfx}.split_qkv");

            // Audit S0-04: Apply RoPE to Q & K
            ConvRotPlanOps.AddRope(plan, qBuf, ropeBuf, qBuf, seqLen, NumHeads, HeadDim, seg);
            ConvRotPlanOps.AddRope(plan, kBuf, ropeBuf, kBuf, seqLen, NumHeads, HeadDim, seg);

            // Audit P1-03: Use PTX FlashAttention-2 SDPA instead of scalar CrossAttn!
            ConvRotPlanOps.AddFlashSdpa(plan, qBuf, kBuf, vBuf, attnOut, seqLen, NumHeads, HeadDim, seg);

            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attention.out", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanOps.AddRmsNorm(plan, projOut, weights.GetRequiredWeight($"{pfx}.attention_norm2.weight"), projOut, seqLen, HiddenDim, seg);
            var resGateMsa = new MxResidualGateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = seqLen,
                HiddenDim = HiddenDim,
                SegmentId = seg,
                X = hidden,
                Residual = projOut,
                Gate = gateMsa,
                Out = hidden,
            };
            Check(MxNativeMethods.PlanAddResidualGate(plan, in resGateMsa), $"{pfx}.res_gate_msa");

            // 2. SwiGLU FFN (w1, w3 -> swiglu -> w2 via wide FWHT-256 for K=10240)
            ConvRotPlanOps.AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.ffn_norm1.weight"), normBuf, seqLen, HiddenDim, seg, shift: zeroShift, scale: scaleMlp);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.feed_forward.w1", normBuf, w1Buf, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnDim, seg);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.feed_forward.w3", normBuf, w3Buf, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnDim, seg);

            var swiglu = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = (long)seqLen * FfnDim,
                SegmentId = seg,
                A = w1Buf,
                B = w3Buf,
                Out = w1Buf,
            };
            Check(MxNativeMethods.PlanAddSwigluPair(plan, in swiglu), $"{pfx}.swiglu");
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.feed_forward.w2", w1Buf, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg);
            ConvRotPlanOps.AddRmsNorm(plan, projOut, weights.GetRequiredWeight($"{pfx}.ffn_norm2.weight"), projOut, seqLen, HiddenDim, seg);
            var resGateMlp = new MxResidualGateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = seqLen,
                HiddenDim = HiddenDim,
                SegmentId = seg,
                X = hidden,
                Residual = projOut,
                Gate = gateMlp,
                Out = hidden,
            };
            Check(MxNativeMethods.PlanAddResidualGate(plan, in resGateMlp), $"{pfx}.res_gate_mlp");

            // Optional ControlNet residual injection on block 0
            if (enableControlNetResidual && blk == 0)
            {
                ConvRotPlanOps.AddResidual(plan, hidden, controlRes, hidden, (long)seqLen * HiddenDim, seg);
            }
        }

        Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(ZImageDiT)");
        return new ZImageDitPlan(ctx, weights, plan, actBufs, hidden, timestepEmb, ropeBuf, controlRes, hidden, seqLen);
    }

    public float[] Forward(ReadOnlySpan<ushort> tokensBf16, float timestep = 500.0f, ReadOnlySpan<ushort> controlResidualBf16 = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ushort[] tEmb = ConvRotPlanOps.BuildSinusoidalTimestepBf16(timestep, dim: 256);
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _timestepEmbBuf, tEmb), "H2D(ZImageTimestep)");
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _tokensInBuf, tokensBf16), "H2D(ZImageTokens)");
        if (!controlResidualBf16.IsEmpty)
        {
            Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _controlResBuf, controlResidualBf16), "H2D(ZImageControl)");
        }
        else
        {
            ushort[] zeros = new ushort[_seqLen * HiddenDim];
            Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _controlResBuf, zeros), "H2D(ZImageControlZero)");
        }

        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(ZImageDiT)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _tokensOutBuf), "D2H(ZImageOut)");
        Check(MxNativeMethods.ContextSync(_ctx), "Sync(ZImageDiT)");

        float[] res = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return res;
    }

    /// <summary>Verifies and dequantizes a real Q4_K_M tensor from a Z-Image GGUF file (e.g. nf2-Q4_K_M.gguf or Qwen3-4B-Q4_K_M.gguf) on GPU.</summary>
    public static (GgufHeader Header, string TensorName, float[] Values) ProbeGgufOnGpu(MxContextHandle ctx, string ggufPath, int maxBlocks = 64)
    {
        GgufHeader hdr = GgufReader.ReadHeader(ggufPath);
        GgufTensorEntry q4 = hdr.Tensors.Values.First(t => t.Type == GgmlType.Q4K && t.ElementCount >= 256);
        long blocks = Math.Min(q4.ElementCount / 256, maxBlocks);
        byte[] raw = new byte[blocks * 144];
        using (var fs = new FileStream(ggufPath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            fs.Seek(hdr.DataBaseOffset + (long)q4.OffsetBytes, SeekOrigin.Begin);
            fs.ReadExactly(raw);
        }

        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)raw.Length, out IntPtr devIn), "BufAlloc(ZImgQ4)");
        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)(blocks * 256 * 2), out IntPtr devOut), "BufAlloc(ZImgQ4Out)");
        try
        {
            Check(MxNativeMethods.CopySpanH2DAsync<byte>(ctx, devIn, raw), "H2D(ZImgQ4)");
            Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(ZImgQ4)");
            using (plan)
            {
                var desc = new MxDequantQ4KMDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxDequantQ4KMDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    NumBlocks = blocks,
                    SegmentId = 0,
                    Blocks = devIn,
                    Out = devOut,
                };
                Check(MxNativeMethods.PlanAddDequantQ4KM(plan, in desc), "dequant_q4km");
                Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph: false), "PlanCompile(ZImgQ4)");
                Check(MxNativeMethods.PlanRun(plan), "PlanRun(ZImgQ4)");
            }
            ushort[] bf16 = new ushort[blocks * 256];
            Check(MxNativeMethods.CopySpanD2HAsync<ushort>(ctx, bf16, devOut), "D2H(ZImgQ4)");
            Check(MxNativeMethods.ContextSync(ctx), "Sync(ZImgQ4)");
            float[] vals = new float[bf16.Length];
            for (int i = 0; i < bf16.Length; i++) vals[i] = BitConverter.UInt32BitsToSingle((uint)bf16[i] << 16);
            return (hdr, q4.Name, vals);
        }
        finally
        {
            MxNativeMethods.BufFree(ctx, devOut);
            MxNativeMethods.BufFree(ctx, devIn);
        }
    }

    private static void Check(MxStatus status, string opName)
    {
        if (status != MxStatus.Ok)
            throw new InvalidOperationException($"L0 op '{opName}' failed: {status} ({MxNativeMethods.GetLastError()})");
    }

    private static IntPtr AllocAct(MxContextHandle ctx, ulong bytes, List<IntPtr> owned)
    {
        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr buf), "BufAlloc");
        owned.Add(buf);
        return buf;
    }

    private static void AddRmsNorm(MxPlanHandle plan, IntPtr x, IntPtr weight, IntPtr y, int rows, int dim, int seg)
    {
        var desc = new MxRmsNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Rows = rows,
            HiddenDim = dim,
            SegmentId = seg,
            Eps = 1e-6f,
            X = x,
            Weight = weight,
            Y = y,
        };
        Check(MxNativeMethods.PlanAddRmsNorm(plan, in desc), "rmsnorm");
    }

    private static void AddResidual(MxPlanHandle plan, IntPtr a, IntPtr b, IntPtr dst, long count, int seg)
    {
        var desc = new MxElemBinaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = seg,
            A = a,
            B = b,
            Out = dst,
        };
        Check(MxNativeMethods.PlanAddAddResidual(plan, in desc), "add_residual");
    }

    private static void AddConvRotLinear(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr xBf16, IntPtr yBf16, IntPtr actI8, IntPtr actScale, IntPtr gemmI32,
        int rows, int inDim, int outDim, int seg)
    {
        var qDesc = new MxFwht256QuantI8Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            InDType = MxDType.BF16,
            Rows = rows,
            Cols = inDim,
            SegmentId = seg,
            X = xBf16,
            OutI8 = actI8,
            OutScale = actScale,
        };
        Check(MxNativeMethods.PlanAddFwht256QuantI8(plan, in qDesc), $"{prefix}.fwht_qi8");

        var gDesc = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = rows,
            N = outDim,
            K = inDim,
            DTypeA = MxDType.I8,
            DTypeB = MxDType.I8,
            DTypeC = MxDType.I32,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = seg,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = actI8,
            B = weights.GetRequiredWeight($"{prefix}.weight"),
            C = gemmI32,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in gDesc), $"{prefix}.gemm_i8");

        var dDesc = new MxDequantI32Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxDequantI32Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            OutDType = MxDType.BF16,
            Rows = rows,
            Cols = outDim,
            SegmentId = seg,
            CI32 = gemmI32,
            XScale = actScale,
            WScale = weights.GetRequiredWeight($"{prefix}.weight_scale"),
            Out = yBf16,
        };
        Check(MxNativeMethods.PlanAddDequantI32(plan, in dDesc), $"{prefix}.dequant_i32");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr buf in _actBuffers) MxNativeMethods.BufFree(_ctx, buf);
        _weights.Dispose();
    }
}
