using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.QwenImage;

/// <summary>
/// Full L0 CUDA GPU plan for Qwen-Image 2.1 / 2.1-V4 Int8-ConvRot 32-block DiT
/// (<c>qwen_image_2.1_int8_convrot.safetensors</c>, 6.76 GB, 649 tensors).
/// Architecture: dim=4096 (16x256), 32 heads (head_dim=128), SwiGLU MLP (gate_up=24576, out=12288=48x256).
/// </summary>
public sealed class QwenImage21DitPlan : IDisposable
{
    public const int HiddenDim = 4096;
    public const int NumHeads = 32;
    public const int HeadDim = 128;
    public const int FfnGateUpDim = 24576;
    public const int FfnDim = 12288;
    public const int NumBlocks = 32;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _patchInBuf;
    private readonly IntPtr _patchOutBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int SeqLen => _seqLen;

    private QwenImage21DitPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr patchInBuf,
        IntPtr patchOutBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _patchInBuf = patchInBuf;
        _patchOutBuf = patchOutBuf;
        _seqLen = seqLen;
    }

    public static QwenImage21DitPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 64,
        int maxBlocks = NumBlocks,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numBlocks = Math.Clamp(maxBlocks, 1, NumBlocks);

        Func<string, bool>? filter = numBlocks < NumBlocks
            ? name =>
            {
                if (!name.StartsWith("transformer_blocks.", StringComparison.Ordinal)) return true;
                int dot2 = name.IndexOf('.', 19);
                if (dot2 > 19 && int.TryParse(name.AsSpan(19, dot2 - 19), out int blk))
                    return blk < numBlocks;
                return true;
            }
            : null;

        var weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath, tensorFilter: filter);
        var actBufs = new List<IntPtr>();

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(QwenImage21)");

        IntPtr patchIn = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * 64 * 2), actBufs);
        IntPtr ropeBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HeadDim * sizeof(float)), actBufs);
        IntPtr hidden = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr vBuf = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr ffnUpGate = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * 2), actBufs);
        IntPtr ffnAct = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);
        IntPtr patchOut = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * 64 * 2), actBufs);

        IntPtr actI8 = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = ConvRotPlanOps.AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * sizeof(int)), actBufs);

        float[] ropeTable = ConvRotPlanOps.BuildRopeSinCosTable(seqLen, HeadDim);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, ropeBuf, ropeTable), "H2D(QwenImg21Rope)");

        // img_in: [seqLen, 64] -> [seqLen, 4096] (BF16 GEMM)
        ConvRotPlanOps.AddBf16Gemm(plan, patchIn, weights.GetRequiredWeight("img_in.weight"), hidden, seqLen, HiddenDim, 64, segmentId: 0);

        for (int blk = 0; blk < numBlocks; blk++)
        {
            string pfx = $"transformer_blocks.{blk}";
            int seg = blk + 1;

            // Pre-LayerNorm + W8A8 Int8-ConvRot Q/K/V + RoPE + PTX FlashAttention-2 SDPA (Audit P1-03, S0-04)
            ConvRotPlanOps.AddLayerNorm(plan, hidden, normBuf, seqLen, HiddenDim, seg);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_q", normBuf, qBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_k", normBuf, kBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_v", normBuf, vBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);

            ConvRotPlanOps.AddRope(plan, qBuf, ropeBuf, qBuf, seqLen, NumHeads, HeadDim, seg);
            ConvRotPlanOps.AddRope(plan, kBuf, ropeBuf, kBuf, seqLen, NumHeads, HeadDim, seg);
            ConvRotPlanOps.AddFlashSdpa(plan, qBuf, kBuf, vBuf, attnOut, seqLen, NumHeads, HeadDim, seg);

            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_out.0", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanOps.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // MLP: img_mlp.gate_up [4096 -> 24576] -> SiTU -> img_mlp.out [12288 -> 4096] (wide FWHT-256!)
            ConvRotPlanOps.AddLayerNorm(plan, hidden, normBuf, seqLen, HiddenDim, seg);
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.img_mlp.gate_up", normBuf, ffnUpGate, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnGateUpDim, seg);

            var situ = new MxSituDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSituDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = seqLen,
                FfnDim = FfnDim,
                SegmentId = seg,
                UpGate = ffnUpGate,
                Out = ffnAct,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddSitu(plan, in situ), $"{pfx}.mlp.act");
            ConvRotPlanOps.AddConvRotLinear(plan, weights, $"{pfx}.img_mlp.out", ffnAct, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg);
            ConvRotPlanOps.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        // proj_out: [seqLen, 4096] -> [seqLen, 64]
        ConvRotPlanOps.AddLayerNorm(plan, hidden, normBuf, seqLen, HiddenDim, numBlocks + 1);
        ConvRotPlanOps.AddBf16Gemm(plan, normBuf, weights.GetRequiredWeight("proj_out.weight"), patchOut, seqLen, 64, HiddenDim, numBlocks + 1);

        Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(QwenImage21)");
        return new QwenImage21DitPlan(ctx, weights, plan, actBufs, patchIn, patchOut, seqLen);
    }

    public float[] Forward(ReadOnlySpan<ushort> patchTokensBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _patchInBuf, patchTokensBf16), "H2D(QwenImg21)");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(QwenImg21)");

        ushort[] outBf16 = new ushort[_seqLen * 64];
        Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _patchOutBuf), "D2H(QwenImg21)");
        Check(MxNativeMethods.ContextSync(_ctx), "Sync(QwenImg21)");

        float[] res = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return res;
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

    private static void AddBf16Gemm(MxPlanHandle plan, IntPtr a, IntPtr b, IntPtr c, int m, int n, int k, int seg)
    {
        var g = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = m,
            N = n,
            K = k,
            DTypeA = MxDType.BF16,
            DTypeB = MxDType.BF16,
            DTypeC = MxDType.BF16,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = seg,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = a,
            B = b,
            C = c,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in g), "bf16_gemm");
    }

    private static void AddLayerNorm(MxPlanHandle plan, IntPtr x, IntPtr y, int rows, int dim, int seg)
    {
        var desc = new MxLayerNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxLayerNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Rows = rows,
            HiddenDim = dim,
            SegmentId = seg,
            Eps = 1e-6f,
            X = x,
            Y = y,
        };
        Check(MxNativeMethods.PlanAddLayerNorm(plan, in desc), "layernorm");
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
