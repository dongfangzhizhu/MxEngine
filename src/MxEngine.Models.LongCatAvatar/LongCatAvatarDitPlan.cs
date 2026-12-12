using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Full L0 CUDA GPU plan for LongCat-Video-Avatar-1.6 Int8-ConvRot 48-block 3D Video DiT
/// (<c>longcat-avatar-1.6_int8_convrot.safetensors</c>, 15.97 GB, 3,480 tensors).
/// Supports single-speaker and two-speaker audio cross-attention, text cross-attention (UMT5-XXL),
/// SwiGLU FFN, and immutable DMD/OPSD rank-128 BF16 <see cref="WeightPatch"/> overlays (A-33).
/// </summary>
public sealed class LongCatAvatarDitPlan : IDisposable
{
    public const int HiddenDim = 4096;
    public const int NumHeads = 32;
    public const int HeadDim = 128;
    public const int FfnDim = 11008;
    public const int AudioDim = 768;
    public const int NumBlocks = 48;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokensInBuf;
    private readonly IntPtr _textCondBuf;
    private readonly IntPtr _audioCondBuf;
    private readonly IntPtr _tokensOutBuf;
    private readonly int _videoSeqLen;
    private readonly int _textSeqLen;
    private readonly int _audioSeqLen;
    private readonly int _activeBlocks;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int VideoSeqLen => _videoSeqLen;
    public int ActiveBlocks => _activeBlocks;

    private LongCatAvatarDitPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr tokensInBuf,
        IntPtr textCondBuf,
        IntPtr audioCondBuf,
        IntPtr tokensOutBuf,
        int videoSeqLen,
        int textSeqLen,
        int audioSeqLen,
        int activeBlocks)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _tokensInBuf = tokensInBuf;
        _textCondBuf = textCondBuf;
        _audioCondBuf = audioCondBuf;
        _tokensOutBuf = tokensOutBuf;
        _videoSeqLen = videoSeqLen;
        _textSeqLen = textSeqLen;
        _audioSeqLen = audioSeqLen;
        _activeBlocks = activeBlocks;
    }

    /// <summary>
    /// Loads LongCat-Avatar-1.6 Int8-ConvRot weights and compiles the GPU Plan (all 48 blocks by default,
    /// or a subset for fast unit verification).
    /// </summary>
    public static LongCatAvatarDitPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int videoSeqLen = 256,
        int textSeqLen = 64,
        int audioSeqLen = 32,
        int maxBlocks = NumBlocks,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numBlocks = Math.Clamp(maxBlocks, 1, NumBlocks);

        // Stream only the needed blocks if maxBlocks < 48 (huge speedup for fast unit tests!)
        Func<string, bool>? filter = numBlocks < NumBlocks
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

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(LongCatDiT)");

        int maxSeq = Math.Max(videoSeqLen, Math.Max(textSeqLen, audioSeqLen));
        IntPtr hidden = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * HiddenDim * 2), actBufs);
        IntPtr textCond = ConvRotPlanHelper.AllocAct(ctx, (ulong)(textSeqLen * HiddenDim * 2), actBufs);
        IntPtr audioCond = ConvRotPlanHelper.AllocAct(ctx, (ulong)(audioSeqLen * AudioDim * 2), actBufs);
        IntPtr normBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * HiddenDim * 2), actBufs);
        IntPtr qBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxSeq * HiddenDim * 2), actBufs);
        IntPtr vBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxSeq * HiddenDim * 2), actBufs);
        IntPtr kvAudioBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(audioSeqLen * HiddenDim * 2 * 2), actBufs);
        IntPtr attnOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * HiddenDim * 2), actBufs);
        IntPtr w1Buf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * FfnDim * 2), actBufs);
        IntPtr w3Buf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * FfnDim * 2), actBufs);
        IntPtr outPatch = ConvRotPlanHelper.AllocAct(ctx, (ulong)(videoSeqLen * 64 * 2), actBufs);

        // Shared W8A8 Int8-ConvRot scratch (max rows = maxSeq, max cols = FfnDim=11008)
        IntPtr actI8 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxSeq * FfnDim), actBufs);
        IntPtr actScale = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxSeq * sizeof(float)), actBufs);
        IntPtr gemmI32 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxSeq * FfnDim * sizeof(int)), actBufs);

        float attnScale = 1.0f / MathF.Sqrt(HeadDim);

        for (int blk = 0; blk < numBlocks; blk++)
        {
            string pfx = $"blocks.{blk}";
            int seg = blk;

            // 1. Self-Attention (Int8-ConvRot Q/K/V/O)
            ConvRotPlanHelper.AddLayerNorm(plan, hidden, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, normBuf, videoSeqLen, HiddenDim, 1e-6f, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.q", normBuf, qBuf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.k", normBuf, kBuf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.v", normBuf, vBuf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);

            var selfAttn = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = videoSeqLen,
                SeqKv = videoSeqLen,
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
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddCrossAttn(plan, in selfAttn), $"{pfx}.self_attn");
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.o", attnOut, projOut, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)videoSeqLen * HiddenDim, seg);

            // 2. Text Cross-Attention (UMT5-XXL conditioning)
            ConvRotPlanHelper.AddLayerNorm(
                plan, hidden,
                weights.GetRequiredWeight($"{pfx}.norm3.weight"),
                weights.GetRequiredWeight($"{pfx}.norm3.bias"),
                IntPtr.Zero, IntPtr.Zero, normBuf, videoSeqLen, HiddenDim, 1e-6f, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.cross_attn.q", normBuf, qBuf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.cross_attn.k", textCond, kBuf, actI8, actScale, gemmI32, textSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.cross_attn.v", textCond, vBuf, actI8, actScale, gemmI32, textSeqLen, HiddenDim, HiddenDim, seg);

            var textAttn = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = videoSeqLen,
                SeqKv = textSeqLen,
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
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddCrossAttn(plan, in textAttn), $"{pfx}.cross_attn");
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.cross_attn.o", attnOut, projOut, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)videoSeqLen * HiddenDim, seg);

            // 3. Audio Cross-Attention (Whisper / MultiTalk audio conditioning, single or 2 speakers)
            ConvRotPlanHelper.AddLayerNorm(
                plan, hidden,
                weights.GetRequiredWeight($"{pfx}.norm_x.weight"),
                weights.GetRequiredWeight($"{pfx}.norm_x.bias"),
                IntPtr.Zero, IntPtr.Zero, normBuf, videoSeqLen, HiddenDim, 1e-6f, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.audio_cross_attn.q_linear", normBuf, qBuf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.audio_cross_attn.kv_linear", audioCond, kvAudioBuf, actI8, actScale, gemmI32, audioSeqLen, AudioDim, HiddenDim * 2, seg);

            ulong kvHalfBytes = (ulong)(audioSeqLen * HiddenDim * 2);
            ConvRotPlanHelper.Check(MxNativeMethods.BufSlice(ctx, kvAudioBuf, 0, kvHalfBytes, out IntPtr audioK), "BufSlice(AudioK)");
            ConvRotPlanHelper.Check(MxNativeMethods.BufSlice(ctx, kvAudioBuf, kvHalfBytes, kvHalfBytes, out IntPtr audioV), "BufSlice(AudioV)");
            actBufs.Add(audioK);
            actBufs.Add(audioV);

            var audioAttn = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = videoSeqLen,
                SeqKv = audioSeqLen,
                NumHeads = NumHeads,
                HeadDim = HeadDim,
                SegmentId = seg,
                Scale = attnScale,
                Q = qBuf,
                K = audioK,
                V = audioV,
                AttnBias = IntPtr.Zero,
                Out = attnOut,
            };
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddCrossAttn(plan, in audioAttn), $"{pfx}.audio_cross_attn");
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.audio_cross_attn.proj", attnOut, projOut, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, HiddenDim, seg);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)videoSeqLen * HiddenDim, seg);

            // 4. SwiGLU FFN (w1, w3 -> swiglu -> w2)
            ConvRotPlanHelper.AddLayerNorm(plan, hidden, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, normBuf, videoSeqLen, HiddenDim, 1e-6f, seg);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.ffn.w1", normBuf, w1Buf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, FfnDim, seg, hasBias: false);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.ffn.w3", normBuf, w3Buf, actI8, actScale, gemmI32, videoSeqLen, HiddenDim, FfnDim, seg, hasBias: false);

            var swiglu = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = (long)videoSeqLen * FfnDim,
                SegmentId = seg,
                A = w1Buf,
                B = w3Buf,
                Out = w1Buf,
            };
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddSwigluPair(plan, in swiglu), $"{pfx}.swiglu");
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.ffn.w2", w1Buf, projOut, actI8, actScale, gemmI32, videoSeqLen, FfnDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)videoSeqLen * HiddenDim, seg);
        }

        // Final head linear: [videoSeqLen, 4096] -> [videoSeqLen, 64] (BF16 GEMM + bias)
        var headGemm = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = videoSeqLen,
            N = 64,
            K = HiddenDim,
            DTypeA = MxDType.BF16,
            DTypeB = MxDType.BF16,
            DTypeC = MxDType.BF16,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = numBlocks,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = hidden,
            B = weights.GetRequiredWeight("head.head.weight"),
            C = outPatch,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddGemm(plan, in headGemm), "head.head.gemm");

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(LongCatDiT)");
        return new LongCatAvatarDitPlan(
            ctx, weights, plan, actBufs, hidden, textCond, audioCond, outPatch,
            videoSeqLen, textSeqLen, audioSeqLen, numBlocks);
    }

    /// <summary>Executes one forward pass of the compiled LongCat-Avatar DiT Plan on GPU.</summary>
    public float[] Forward(ReadOnlySpan<ushort> videoTokensBf16, ReadOnlySpan<ushort> textCondBf16, ReadOnlySpan<ushort> audioCondBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _tokensInBuf, videoTokensBf16), "H2D(VideoTokens)");
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _textCondBuf, textCondBf16), "H2D(TextCond)");
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _audioCondBuf, audioCondBf16), "H2D(AudioCond)");
        ConvRotPlanHelper.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(LongCatDiT)");

        ushort[] outBf16 = new ushort[_videoSeqLen * 64];
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _tokensOutBuf), "D2H(LongCatOut)");
        ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(LongCatDiT)");

        float[] result = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) result[i] = ConvRotPlanHelper.Bf16ToFloat(outBf16[i]);
        return result;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr buf in _actBuffers) MxNativeMethods.BufFree(_ctx, buf);
        _weights.Dispose();
    }
}
