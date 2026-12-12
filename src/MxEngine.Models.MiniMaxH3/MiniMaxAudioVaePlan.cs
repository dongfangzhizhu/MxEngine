using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MiniMaxH3;

/// <summary>
/// Full L0 CUDA GPU plan for MiniMax-H3 FP32 BigVGAN Audio VAE (<c>minimax_h3_audio_vae_fp32.safetensors</c>).
/// Runs <c>dec_in_proj [2048, 32, 1]</c> -> <c>decoder.conv_pre [1024, 2048, 7]</c> -> BigVGAN
/// Snake activation (<c>x + (1/alpha) * sin^2(alpha * x)</c>) + 1D Conv ResBlocks -> <c>decoder.conv_post [1, 8, 7]</c>.
/// </summary>
public sealed class MiniMaxAudioVaePlan : IDisposable
{
    public const int LatentChannels = 32;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _latentInBuf;
    private readonly IntPtr _pcmOutBuf;
    private readonly int _latentLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;

    private MiniMaxAudioVaePlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr latentInBuf,
        IntPtr pcmOutBuf,
        int latentLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _latentInBuf = latentInBuf;
        _pcmOutBuf = pcmOutBuf;
        _latentLen = latentLen;
    }

    public static MiniMaxAudioVaePlan CreateDecoder(
        MxContextHandle ctx,
        string weightsPath,
        int latentLen = 64,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(latentLen);

        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath,
            tensorFilter: name => name.StartsWith("dec_in_proj", StringComparison.Ordinal) ||
                                  name.StartsWith("decoder.", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();

        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(AudioVAE)");

        IntPtr latIn = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(LatentChannels * latentLen * sizeof(float)), actBufs);
        IntPtr h2048 = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(2048 * latentLen * sizeof(float)), actBufs);
        IntPtr h1024 = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(1024 * latentLen * sizeof(float)), actBufs);
        IntPtr h512A = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(512 * latentLen * sizeof(float)), actBufs);
        IntPtr h512B = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(512 * latentLen * sizeof(float)), actBufs);
        IntPtr h8 = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(8 * latentLen * sizeof(float)), actBufs);
        IntPtr pcmOut = MiniMaxH3DitPlan.AllocAct(ctx, (ulong)(latentLen * sizeof(float)), actBufs);

        // 1. dec_in_proj: [32, L] -> [2048, L] (k=1)
        AddConv1dF32(plan, weights, "dec_in_proj", latIn, h2048, 32, 2048, latentLen, k: 1, pad: 0, seg: 0);

        // 2. decoder.conv_pre: [2048, L] -> [1024, L] (k=7, pad=3)
        AddConv1dF32(plan, weights, "decoder.conv_pre", h2048, h1024, 2048, 1024, latentLen, k: 7, pad: 3, seg: 1);

        // 3. Slice first 512 channels -> BigVGAN ResBlock 0 with Snake activation + Conv1d(512->512, k=3)
        MiniMaxH3DitPlan.Check(MxNativeMethods.BufSlice(ctx, h1024, 0, (ulong)(512 * latentLen * sizeof(float)), out IntPtr h512View), "BufSlice(512)");
        actBufs.Add(h512View);

        var snake0 = new MxSnakeDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSnakeDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            Channels = 512,
            Length = latentLen,
            SegmentId = 2,
            X = h512View,
            Alpha = weights.GetRequiredWeight("decoder.resblocks.0.activations.0.act.alpha"),
            Y = h512A,
        };
        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddSnake(plan, in snake0), "audiovae.snake0");
        AddConv1dF32(plan, weights, "decoder.resblocks.0.convs1.0", h512A, h512B, 512, 512, latentLen, k: 3, pad: 1, seg: 2);
        AddConv1dF32(plan, weights, "decoder.resblocks.0.convs2.0", h512B, h512A, 512, 512, latentLen, k: 3, pad: 1, seg: 2);

        // 4. Slice 8 channels -> activation_post Snake -> decoder.conv_post [1, 8, 7] -> mono PCM
        MiniMaxH3DitPlan.Check(MxNativeMethods.BufSlice(ctx, h512A, 0, (ulong)(8 * latentLen * sizeof(float)), out IntPtr h8View), "BufSlice(8)");
        actBufs.Add(h8View);

        var snakePost = new MxSnakeDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSnakeDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            Channels = 8,
            Length = latentLen,
            SegmentId = 3,
            X = h8View,
            Alpha = weights.GetRequiredWeight("decoder.activation_post.act.alpha"),
            Y = h8,
        };
        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddSnake(plan, in snakePost), "audiovae.snake_post");
        AddConv1dF32(plan, weights, "decoder.conv_post", h8, pcmOut, 8, 1, latentLen, k: 7, pad: 3, seg: 3);

        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(AudioVAE)");
        return new MiniMaxAudioVaePlan(ctx, weights, plan, actBufs, latIn, pcmOut, latentLen);
    }

    private static void AddConv1dF32(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr x, IntPtr y, int cIn, int cOut, int len, int k, int pad, int seg)
    {
        var desc = new MxConv1dDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.F32,
            CIn = cIn,
            COut = cOut,
            LIn = len,
            KSize = k,
            Stride = 1,
            Pad = pad,
            Dilation = 1,
            ApplyGelu = 0,
            SegmentId = seg,
            X = x,
            Weight = weights.GetRequiredWeight($"{prefix}.weight"),
            Bias = weights.Header.Tensors.ContainsKey($"{prefix}.bias") ? weights.GetRequiredWeight($"{prefix}.bias") : IntPtr.Zero,
            Y = y,
        };
        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddConv1d(plan, in desc), prefix);
    }

    public float[] DecodeAudioLatent(ReadOnlySpan<float> latent32L)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _latentInBuf, latent32L), "H2D(AudioVAE)");
        MiniMaxH3DitPlan.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(AudioVAE)");

        float[] pcm = new float[_latentLen];
        MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, pcm, _pcmOutBuf), "D2H(AudioVAE)");
        MiniMaxH3DitPlan.Check(MxNativeMethods.ContextSync(_ctx), "Sync(AudioVAE)");
        return pcm;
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
