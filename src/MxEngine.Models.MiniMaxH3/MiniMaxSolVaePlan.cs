using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MiniMaxH3;

/// <summary>
/// Full L0 CUDA GPU plan for MiniMax-H3 SolVAE Int8-ConvRot 24-block Transformer Video Decoder
/// (<c>minimax_h3_sol_vae_int8_convrot.safetensors</c>, 1.99 GB, dim=2048, 16 heads, FFN=8192).
/// </summary>
public sealed class MiniMaxSolVaePlan : IDisposable
{
    public const int HiddenDim = 2048;
    public const int QkvDim = 6144;
    public const int NumHeads = 16;
    public const int HeadDim = 128;
    public const int FfnGateUpDim = 16384;
    public const int FfnDim = 8192;
    public const int NumBlocks = 24;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokensInBuf;
    private readonly IntPtr _tokensOutBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;

    private MiniMaxSolVaePlan(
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

    public static MiniMaxSolVaePlan CreateDecoder(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 64,
        int maxBlocks = NumBlocks,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numBlocks = Math.Clamp(maxBlocks, 1, NumBlocks);

        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath, tensorFilter: name => name.StartsWith("decoder.", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();

        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(SolVAE)");

        IntPtr hidden = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qkvBuf = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * QkvDim * 2), actBufs);
        IntPtr qBuf = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr vBuf = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr ffnUpGate = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * 2), actBufs);
        IntPtr ffnAct = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);

        IntPtr actI8 = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * sizeof(int)), actBufs);

        float attnScale = 1.0f / MathF.Sqrt(HeadDim);

        for (int blk = 0; blk < numBlocks; blk++)
        {
            string pfx = $"decoder.blocks.{blk}";
            int seg = blk;

            // Pre-LayerNorm + W8A8 Int8-ConvRot QKV [2048 -> 6144]
            var ln1 = new MxLayerNormDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxLayerNormDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = seqLen,
                HiddenDim = HiddenDim,
                SegmentId = seg,
                Eps = 1e-6f,
                X = hidden,
                Y = normBuf,
            };
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddLayerNorm(plan, in ln1), $"{pfx}.ln1");

            MiniMaxH3DitPlan.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_qkv", normBuf, qkvBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, QkvDim, seg);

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
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddSplitQkv(plan, in split), $"{pfx}.split_qkv");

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
                Out = attnOut,
            };
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), $"{pfx}.attn");

            MiniMaxH3DitPlan.AddConvRotLinear(plan, weights, $"{pfx}.attn.to_out", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            MiniMaxH3DitPlan.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // FFN: W8A8 Int8-ConvRot w1 [2048->16384] -> SiTU -> w2 [8192->2048]
            var ln2 = ln1;
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddLayerNorm(plan, in ln2), $"{pfx}.ln2");
            MiniMaxH3DitPlan.AddConvRotLinear(plan, weights, $"{pfx}.ff.w1", normBuf, ffnUpGate, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnGateUpDim, seg);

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
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddSitu(plan, in situ), $"{pfx}.ff.act");
            MiniMaxH3DitPlan.AddConvRotLinear(plan, weights, $"{pfx}.ff.w2", ffnAct, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg);
            MiniMaxH3DitPlan.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(SolVAE)");
        return new MiniMaxSolVaePlan(ctx, weights, plan, actBufs, hidden, hidden, seqLen);
    }

    public float[] DecodeTokens(ReadOnlySpan<ushort> tokensBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _tokensInBuf, tokensBf16), "H2D(SolVAE)");
        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(SolVAE)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _tokensOutBuf), "D2H(SolVAE)");
        MiniMaxH3DitPlan.Check(MxNativeMethods.ContextSync(_ctx), "Sync(SolVAE)");

        float[] res = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return res;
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
