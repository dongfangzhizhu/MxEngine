using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.YuE2;

/// <summary>
/// Full L0 CUDA GPU plan for YuE2 3B Int8-ConvRot Music Generation Transformer
/// (<c>yue2_3b_int8_convrot.safetensors</c>, 3.69 GB, 28 layers, dim=2048, GQA qkv=4096, FFN=6144, llm2vae=64).
/// </summary>
public sealed class YuE2MusicDitPlan : IDisposable
{
    public const int HiddenDim = 2048;
    public const int QkvDim = 4096;   // 16 Q heads (2048) + 8 K heads (1024) + 8 V heads (1024)
    public const int NumHeads = 8;    // grouped view for fast symmetric cross_attn kernel
    public const int HeadDim = 128;
    public const int FfnGateUpDim = 12288;
    public const int FfnDim = 6144;
    public const int LatentDim = 64;
    public const int NumLayers = 28;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _tokensInBuf;
    private readonly IntPtr _latentOutBuf;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int SeqLen => _seqLen;

    private YuE2MusicDitPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr tokensInBuf,
        IntPtr latentOutBuf,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _tokensInBuf = tokensInBuf;
        _latentOutBuf = latentOutBuf;
        _seqLen = seqLen;
    }

    public static YuE2MusicDitPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int seqLen = 64,
        int maxLayers = NumLayers,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        int numLayers = Math.Clamp(maxLayers, 1, NumLayers);

        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath,
            tensorFilter: name => name.StartsWith("model.diffusion_model.", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(YuE2)");

        IntPtr hidden = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qkvBuf = AllocAct(ctx, (ulong)(seqLen * QkvDim * 2), actBufs);
        IntPtr attnOut = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr ffnUpGate = AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * 2), actBufs);
        IntPtr ffnAct = AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);
        IntPtr latentOut = AllocAct(ctx, (ulong)(seqLen * LatentDim * 2), actBufs);

        IntPtr actI8 = AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = AllocAct(ctx, (ulong)(seqLen * FfnGateUpDim * sizeof(int)), actBufs);

        // Slice Q/K/V views from qkvBuf ([seqLen, 4096] -> 1024-wide slices for 8 heads x 128)
        ulong quarterBytes = (ulong)(seqLen * 1024 * 2);
        Check(MxNativeMethods.BufSlice(ctx, qkvBuf, 0, quarterBytes, out IntPtr qView), "BufSlice(Q)");
        Check(MxNativeMethods.BufSlice(ctx, qkvBuf, quarterBytes * 2, quarterBytes, out IntPtr kView), "BufSlice(K)");
        Check(MxNativeMethods.BufSlice(ctx, qkvBuf, quarterBytes * 3, quarterBytes, out IntPtr vView), "BufSlice(V)");
        actBufs.Add(qView);
        actBufs.Add(kView);
        actBufs.Add(vView);

        // Add learned latent positional embeddings
        IntPtr posEmb = weights.GetRequiredWeight("model.diffusion_model.latent_pos_embed.pe");
        AddResidual(plan, hidden, posEmb, hidden, (long)seqLen * HiddenDim, seg: 0);

        float attnScale = 1.0f / MathF.Sqrt(HeadDim);

        for (int blk = 0; blk < numLayers; blk++)
        {
            string pfx = $"model.diffusion_model.model.layers.{blk}";
            int seg = blk + 1;

            // Pre-RMSNorm + Int8-ConvRot QKV [2048 -> 4096]
            AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.input_layernorm.weight"), normBuf, seqLen, HiddenDim, seg);
            AddConvRotLinear(plan, weights, $"{pfx}.self_attn.qkv_proj", normBuf, qkvBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, QkvDim, seg);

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
                Q = qView,
                K = kView,
                V = vView,
                Out = attnOut,
            };
            Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), $"{pfx}.attn");

            AddConvRotLinear(plan, weights, $"{pfx}.self_attn.o_proj", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg);
            AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // Post-Attention RMSNorm + Int8-ConvRot SwiGLU MLP (gate_up: 2048->12288, down: 6144->2048)
            AddRmsNorm(plan, hidden, weights.GetRequiredWeight($"{pfx}.post_attention_layernorm.weight"), normBuf, seqLen, HiddenDim, seg);
            AddConvRotLinear(plan, weights, $"{pfx}.mlp.gate_up_proj", normBuf, ffnUpGate, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnGateUpDim, seg);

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
            AddConvRotLinear(plan, weights, $"{pfx}.mlp.down_proj", ffnAct, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg);
            AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        // Output projection llm2vae: [seqLen, 2048] -> [seqLen, 64] (Int8-ConvRot)
        AddConvRotLinear(plan, weights, "model.diffusion_model.llm2vae", hidden, latentOut, actI8, actScale, gemmI32, seqLen, HiddenDim, LatentDim, numLayers + 1);

        Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(YuE2)");
        return new YuE2MusicDitPlan(ctx, weights, plan, actBufs, hidden, latentOut, seqLen);
    }

    public float[] Forward(ReadOnlySpan<ushort> tokensBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _tokensInBuf, tokensBf16), "H2D(YuE2)");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(YuE2)");

        ushort[] outBf16 = new ushort[_seqLen * LatentDim];
        Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _latentOutBuf), "D2H(YuE2)");
        Check(MxNativeMethods.ContextSync(_ctx), "Sync(YuE2)");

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
