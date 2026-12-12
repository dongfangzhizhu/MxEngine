using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MiniMaxH3;

/// <summary>
/// Full L0 CUDA GPU plan for MiniMax-H3-V8 HyperFlow Flash Int8-ConvRot Joint Video+Audio DiT
/// (supports both <c>minimax_h3_fl2va_hyperflow_flash_int8_convrot.safetensors</c> and
/// <c>minimax_h3_ref2va_hyperflow_flash_int8_convrot.safetensors</c>).
/// Architecture: dim=5376 (21x256), 56 heads (head_dim=128, QKV=21504, out_proj=5376x7168),
/// SwiGLU MLP (fc1=28672x5376, fc2=5376x14336 via unlimited-width FWHT-256 W8A8 Tensor Cores).
/// </summary>
public sealed class MiniMaxH3DitPlan : IDisposable
{
    public const int HiddenDim = 5376;
    public const int QkvDim = 21504;     // 3 * 7168 (56 heads * 128)
    public const int AttnDim = 7168;     // 56 * 128
    public const int NumHeads = 56;
    public const int HeadDim = 128;
    public const int FfnGateUpDim = 28672; // 2 * 14336
    public const int FfnDim = 14336;
    public const int DefaultBlocks = 30;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokensInBuf;
    private readonly IntPtr _tokensOutBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int SeqLen => _seqLen;

    private MiniMaxH3DitPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr tokensInBuf,
        IntPtr tokensOutBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _tokensInBuf = tokensInBuf;
        _tokensOutBuf = tokensOutBuf;
        _seqLen = seqLen;
    }

    public static MiniMaxH3DitPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 64,
        int maxBlocks = DefaultBlocks,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numBlocks = Math.Clamp(maxBlocks, 1, DefaultBlocks);

        Func<string, bool>? filter = numBlocks < DefaultBlocks
            ? name =>
            {
                if (!name.StartsWith("blocks.", StringComparison.Ordinal)) return true;
                int dot2 = name.IndexOf('.', 7);
                if (dot2 > 7 && int.TryParse(name.AsSpan(7, dot2 - 7), out int blk))
                    return blk < numBlocks;
                return true;
            }
            : null;

        var weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath, tensorFilter: filter);
        var actBufs = new List<IntPtr>();

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(MiniMaxH3DiT)");

        IntPtr hidden = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qkvBuf = AllocAct(ctx, (ulong)(seqLen * QkvDim * 2), actBufs);
        IntPtr qBuf = AllocAct(ctx, (ulong)(seqLen * AttnDim * 2), actBufs);
        IntPtr kBuf = AllocAct(ctx, (ulong)(seqLen * AttnDim * 2), actBufs);
        IntPtr vBuf = AllocAct(ctx, (ulong)(seqLen * AttnDim * 2), actBufs);
        IntPtr attnOut = AllocAct(ctx, (ulong)(seqLen * AttnDim * 2), actBufs);
        IntPtr projOut = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr ffnUpGate = AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * 2), actBufs);
        IntPtr ffnAct = AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);

        // Shared W8A8 Int8-ConvRot scratch (max K = 14336, max N = 28672) + factorized rank scratch
        IntPtr actI8 = AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * sizeof(int)), actBufs);
        IntPtr rankTmp = AllocAct(ctx, (ulong)(seqLen * 4096 * 2), actBufs);

        float attnScale = 1.0f / MathF.Sqrt(HeadDim);

        for (int blk = 0; blk < numBlocks; blk++)
        {
            string pfx = $"blocks.{blk}";
            int seg = blk;

            // 1. Pre-RMSNorm + Attention QKV (supports both fused Int8-ConvRot qkv_proj and factorized q/k/v_proj)
            AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.norm1.weight"), normBuf, seqLen, HiddenDim, seg);
            if (weights.HasWeight($"{pfx}.attn.qkv_proj.weight"))
            {
                AddLinearAuto(plan, weights, $"{pfx}.attn.qkv_proj", normBuf, qkvBuf, actI8, actScale, gemmI32, rankTmp, seqLen, HiddenDim, QkvDim, seg);
                var split = new MxSplitQkvDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = seqLen,
                    Dim = AttnDim,
                    SegmentId = seg,
                    Qkv = qkvBuf,
                    Q = qBuf,
                    K = kBuf,
                    V = vBuf,
                };
                Check(MxNativeMethods.PlanAddSplitQkv(plan, in split), $"{pfx}.split_qkv");
            }
            else
            {
                AddLinearAuto(plan, weights, $"{pfx}.attn.q_proj", normBuf, qBuf, actI8, actScale, gemmI32, rankTmp, seqLen, HiddenDim, AttnDim, seg);
                AddLinearAuto(plan, weights, $"{pfx}.attn.k_proj", normBuf, kBuf, actI8, actScale, gemmI32, rankTmp, seqLen, HiddenDim, AttnDim, seg);
                AddLinearAuto(plan, weights, $"{pfx}.attn.v_proj", normBuf, vBuf, actI8, actScale, gemmI32, rankTmp, seqLen, HiddenDim, AttnDim, seg);
            }

            var attn = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = seqLen,
                SeqKv = seqLen,
                NumHeads = NumHeads,
                HeadDim = HeadDim,
                SegmentId = seg,
                Scale = attnScale,
                Q = qBuf,
                K = kBuf,
                V = vBuf,
                AttnBias = IntPtr.Zero,
                Out = attnOut,
            };
            Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), $"{pfx}.attn");

            // out_proj [7168 -> 5376] + residual (auto Int8-ConvRot or BF16 factorized)
            AddLinearAuto(plan, weights, $"{pfx}.attn.out_proj", attnOut, projOut, actI8, actScale, gemmI32, rankTmp, seqLen, AttnDim, HiddenDim, seg);
            AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // 2. Pre-RMSNorm + SwiGLU MLP (fc1: 5376->28672, situ: 28672->14336, fc2: 14336->5376)
            AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.norm2.weight"), normBuf, seqLen, HiddenDim, seg);
            AddLinearAuto(plan, weights, $"{pfx}.mlp.fc1", normBuf, ffnUpGate, actI8, actScale, gemmI32, rankTmp, seqLen, HiddenDim, FfnGateUpDim, seg);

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
            Check(MxNativeMethods.PlanAddSitu(plan, in situ), $"{pfx}.mlp.act");

            AddLinearAuto(plan, weights, $"{pfx}.mlp.fc2", ffnAct, projOut, actI8, actScale, gemmI32, rankTmp, seqLen, FfnDim, HiddenDim, seg);
            AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        // Final norm
        AddRmsNorm(plan, hidden, weights.GetRequiredWeight("final_layer.norm.weight"), normBuf, seqLen, HiddenDim, numBlocks);

        Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(MiniMaxH3DiT)");
        return new MiniMaxH3DitPlan(ctx, weights, plan, actBufs, hidden, normBuf, seqLen);
    }

    public float[] Forward(ReadOnlySpan<ushort> jointTokensBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _tokensInBuf, jointTokensBf16), "H2D(MiniMaxTokens)");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(MiniMaxH3DiT)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _tokensOutBuf), "D2H(MiniMaxOut)");
        Check(MxNativeMethods.ContextSync(_ctx), "Sync(MiniMaxH3DiT)");

        float[] res = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return res;
    }

    internal static void Check(MxStatus status, string opName)
    {
        if (status != MxStatus.Ok)
            throw new InvalidOperationException($"L0 op '{opName}' failed: {status} ({MxNativeMethods.GetLastError()})");
    }

    internal static IntPtr AllocAct(MxContextHandle ctx, ulong bytes, List<IntPtr> owned)
    {
        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr buf), "BufAlloc(Act)");
        owned.Add(buf);
        return buf;
    }

    internal static void AddRmsNorm(MxPlanHandle plan, IntPtr x, IntPtr weight, IntPtr y, int rows, int dim, int seg)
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
            Shift = IntPtr.Zero,
            Scale = IntPtr.Zero,
            Y = y,
        };
        Check(MxNativeMethods.PlanAddRmsNorm(plan, in desc), "rmsnorm");
    }

    internal static void AddResidual(MxPlanHandle plan, IntPtr a, IntPtr b, IntPtr dst, long count, int seg)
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

    internal static void AddLinearAuto(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr xBf16, IntPtr yBf16, IntPtr actI8, IntPtr actScale, IntPtr gemmI32, IntPtr rankTmp,
        int rows, int inDim, int outDim, int seg)
    {
        if (weights.HasWeight($"{prefix}.weight") && weights.HasWeight($"{prefix}.weight_scale"))
        {
            AddConvRotLinear(plan, weights, prefix, xBf16, yBf16, actI8, actScale, gemmI32, rows, inDim, outDim, seg);
            return;
        }

        // Factorized HyperFlow BF16 low-rank layer: down [rank, inDim], up [outDim, rank]
        var downEntry = weights.Header.Tensors[$"{prefix}.down.weight"];
        int rank = (int)downEntry.Shape[0];

        var gDown = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = rows,
            N = rank,
            K = inDim,
            DTypeA = MxDType.BF16,
            DTypeB = MxDType.BF16,
            DTypeC = MxDType.BF16,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = seg,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = xBf16,
            B = weights.GetRequiredWeight($"{prefix}.down.weight"),
            C = rankTmp,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in gDown), $"{prefix}.down");

        var gUp = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = rows,
            N = outDim,
            K = rank,
            DTypeA = MxDType.BF16,
            DTypeB = MxDType.BF16,
            DTypeC = MxDType.BF16,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = seg,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = rankTmp,
            B = weights.GetRequiredWeight($"{prefix}.up.weight"),
            C = yBf16,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in gUp), $"{prefix}.up");
    }

    internal static void AddConvRotLinear(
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
