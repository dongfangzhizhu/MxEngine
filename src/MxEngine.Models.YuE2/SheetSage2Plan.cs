using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.YuE2;

/// <summary>
/// L0 CUDA GPU plan for SheetSage2 Audio-to-ABC Transformer (<c>sheetsage2_bf16.safetensors</c>, 1.29 GB, dim=512).
/// </summary>
public sealed class SheetSage2Plan : IDisposable
{
    public const int HiddenDim = 512;
    public const int NumHeads = 8;
    public const int HeadDim = 64;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _inBuf;
    private readonly IntPtr _outBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;

    private SheetSage2Plan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr inBuf,
        IntPtr outBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _inBuf = inBuf;
        _outBuf = outBuf;
        _seqLen = seqLen;
    }

    public static SheetSage2Plan Create(MxContextHandle ctx, string weightsPath, int seqLen = 64, bool enableCudaGraph = true)
    {
        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath, tensorFilter: name => name.StartsWith("decoder.layernorm_embedding", StringComparison.Ordinal) ||
                                                    name.StartsWith("decoder.layers.0.encoder_attn", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();
        YuE2MusicDitPlan.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(SheetSage2)");

        IntPtr x = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr norm = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr q = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr k = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr v = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr y = YuE2MusicDitPlan.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);

        var ln = new MxLayerNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxLayerNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Rows = seqLen,
            HiddenDim = HiddenDim,
            SegmentId = 0,
            Eps = 1e-5f,
            X = x,
            Weight = weights.GetRequiredWeight("decoder.layernorm_embedding.weight"),
            Bias = weights.GetRequiredWeight("decoder.layernorm_embedding.bias"),
            Y = norm,
        };
        YuE2MusicDitPlan.Check(MxNativeMethods.PlanAddLayerNorm(plan, in ln), "sheetsage2.ln");

        AddBf16Gemm(plan, norm, weights.GetRequiredWeight("decoder.layers.0.encoder_attn.q_proj.weight"), q, seqLen, HiddenDim, HiddenDim, 0);
        AddBf16Gemm(plan, norm, weights.GetRequiredWeight("decoder.layers.0.encoder_attn.k_proj.weight"), k, seqLen, HiddenDim, HiddenDim, 0);
        AddBf16Gemm(plan, norm, weights.GetRequiredWeight("decoder.layers.0.encoder_attn.v_proj.weight"), v, seqLen, HiddenDim, HiddenDim, 0);

        var attn = new MxCrossAttnDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            SeqQ = seqLen,
            SeqKv = seqLen,
            NumHeads = NumHeads,
            HeadDim = HeadDim,
            SegmentId = 0,
            Scale = 1.0f / MathF.Sqrt(HeadDim),
            Q = q,
            K = k,
            V = v,
            Out = attnOut,
        };
        YuE2MusicDitPlan.Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), "sheetsage2.attn");
        AddBf16Gemm(plan, attnOut, weights.GetRequiredWeight("decoder.layers.0.encoder_attn.out_proj.weight"), y, seqLen, HiddenDim, HiddenDim, 0);

        YuE2MusicDitPlan.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(SheetSage2)");
        return new SheetSage2Plan(ctx, weights, plan, actBufs, x, y, seqLen);
    }

    public float[] Forward(ReadOnlySpan<ushort> featuresBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        YuE2MusicDitPlan.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _inBuf, featuresBf16), "H2D(SheetSage2)");
        YuE2MusicDitPlan.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(SheetSage2)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        YuE2MusicDitPlan.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _outBuf), "D2H(SheetSage2)");
        YuE2MusicDitPlan.Check(MxNativeMethods.ContextSync(_ctx), "Sync(SheetSage2)");

        float[] res = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
        return res;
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
        YuE2MusicDitPlan.Check(MxNativeMethods.PlanAddGemm(plan, in g), "sheetsage2.gemm");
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
