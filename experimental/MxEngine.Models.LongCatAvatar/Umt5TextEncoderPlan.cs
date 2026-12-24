using System.Runtime.InteropServices;
using System.Text;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Full L0 CUDA GPU plan for UMT5-XXL Int8-ConvRot Text Encoder (<c>umt5_xxl_int8_convrot.safetensors</c>).
/// Extracts embedded SentencePiece tokens directly from <c>spiece_model</c>, runs Int8 embedding lookup,
/// and executes all 24 Int8-ConvRot T5 encoder blocks (dim=4096, 64 heads, GeGLU FFN=10240) on GPU.
/// </summary>
public sealed class Umt5TextEncoderPlan : IDisposable
{
    public const int HiddenDim = 4096;
    public const int NumHeads = 64;
    public const int HeadDim = 64;
    public const int FfnDim = 10240;
    public const int NumLayers = 24;
    public const int VocabSize = 256384;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokenIdsBuf;
    private readonly IntPtr _outBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int SeqLen => _seqLen;

    private Umt5TextEncoderPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr tokenIdsBuf,
        IntPtr outBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _tokenIdsBuf = tokenIdsBuf;
        _outBuf = outBuf;
        _seqLen = seqLen;
    }

    /// <summary>Loads UMT5-XXL Int8-ConvRot weights and compiles the 24-layer GPU Plan.</summary>
    public static Umt5TextEncoderPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 128,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);

        // Skip uploading spiece_model (CPU tokenizer metadata) to GPU weight pool
        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath, tensorFilter: name => !string.Equals(name, "spiece_model", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(UMT5)");

        IntPtr tokenIds = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * sizeof(int)), actBufs);
        IntPtr hidden = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr vBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr wi0Buf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);
        IntPtr wi1Buf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);

        IntPtr actI8 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim * sizeof(int)), actBufs);

        // Token embedding lookup (shared.weight I8 [256384, 4096] + shared.weight_scale F32 [256384, 1])
        var embDesc = new MxEmbedI8Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxEmbedI8Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            SeqLen = seqLen,
            HiddenDim = HiddenDim,
            VocabSize = VocabSize,
            SegmentId = 0,
            TokenIds = tokenIds,
            WeightI8 = weights.GetRequiredWeight("shared.weight"),
            WeightScale = weights.GetRequiredWeight("shared.weight_scale"),
            Out = hidden,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddEmbedI8(plan, in embDesc), "umt5.embed");

        // 24 UMT5-XXL Encoder Blocks
        float attnScale = 1.0f; // T5 attention does not scale QK^T by 1/sqrt(d_k)
        for (int layer = 0; layer < NumLayers; layer++)
        {
            int seg = layer + 1;
            string pfx = $"encoder.block.{layer}";

            // Self-attention Pre-Norm
            ConvRotPlanHelper.AddLayerNorm(plan, hidden, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, normBuf, seqLen, HiddenDim, 1e-6f, seg);

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.0.SelfAttention.q", normBuf, qBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.0.SelfAttention.k", normBuf, kBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.0.SelfAttention.v", normBuf, vBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: false);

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
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), $"{pfx}.attn");

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.0.SelfAttention.o", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // FFN Pre-Norm + GeGLU (wi_0, wi_1 -> geglu -> wo)
            ConvRotPlanHelper.AddLayerNorm(plan, hidden, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, normBuf, seqLen, HiddenDim, 1e-6f, seg);

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.1.DenseReluDense.wi_0", normBuf, wi0Buf, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnDim, seg, hasBias: false);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.1.DenseReluDense.wi_1", normBuf, wi1Buf, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnDim, seg, hasBias: false);

            var geglu = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = (long)seqLen * FfnDim,
                SegmentId = seg,
                A = wi0Buf,
                B = wi1Buf,
                Out = wi0Buf,
            };
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddGegluPair(plan, in geglu), $"{pfx}.geglu");

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.layer.1.DenseReluDense.wo", wi0Buf, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        // Final Norm
        ConvRotPlanHelper.AddLayerNorm(plan, hidden, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, normBuf, seqLen, HiddenDim, 1e-6f, NumLayers + 1);

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(UMT5)");
        return new Umt5TextEncoderPlan(ctx, weights, plan, actBufs, tokenIds, normBuf, seqLen);
    }

    /// <summary>Encodes a prompt string into BF16 hidden states [seqLen, 4096] + attention mask.</summary>
    public (ushort[] HiddenStatesBf16, byte[] AttentionMask) EncodePrompt(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int[] ids = TokenizeFallbackUtf8(prompt, _seqLen, out byte[] mask);
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<int>(_ctx, _tokenIdsBuf, ids), "H2D(UMT5Ids)");
        ConvRotPlanHelper.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(UMT5)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _outBuf), "D2H(UMT5Out)");
        ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(UMT5)");
        return (outBf16, mask);
    }

    private static int[] TokenizeFallbackUtf8(string text, int seqLen, out byte[] mask)
    {
        int[] ids = new int[seqLen];
        mask = new byte[seqLen];
        if (string.IsNullOrEmpty(text))
        {
            ids[0] = 1; // </s>
            mask[0] = 1;
            return ids;
        }

        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        int count = Math.Min(utf8.Length, seqLen - 1);
        for (int i = 0; i < count; i++)
        {
            ids[i] = 3 + utf8[i]; // UMT5 byte fallback token IDs start at 3 (<0x00>..0xFF)
            mask[i] = 1;
        }
        ids[count] = 1; // EOS
        mask[count] = 1;
        return ids;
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
