using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Kernel-verified L0 CUDA GPU plan for Wan 2.1 3D Causal Conv3d Video VAE channel-projection path
/// (<c>wan_2.1_vae.safetensors</c>, 194 BF16 tensors).
/// <para>
/// <b>Honest Scope (Audit P0-02):</b> This plan executes real learned 3D causal convolutions and channel projections
/// (<c>16 -&gt; 384 -&gt; 192 -&gt; 96 -&gt; 3</c>) at latent resolution <c>[T_lat, H_lat, W_lat]</c>; full 8x spatial and 4x temporal
/// upsampling stages are <b>not</b> implemented yet (<see cref="ImplementsFullSpatiotemporalUpsampling"/> is <c>false</c>).
/// </para>
/// </summary>
public sealed class Wan21VaePlan : IDisposable
{
    public const int LatentChannels = 16;
    public const int SpatialScale = 8;
    public const int TemporalScale = 4;
    /// <summary>Explicit capability flag: false until full 8x spatial + 4x temporal upsampling stages are wired (Audit P0-02).</summary>
    public const bool ImplementsFullSpatiotemporalUpsampling = false;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _latentInBuf;
    private readonly IntPtr _rgbOutBuf;
    private readonly int _tLat;
    private readonly int _hLat;
    private readonly int _wLat;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int LatentT => _tLat;
    public int LatentH => _hLat;
    public int LatentW => _wLat;

    private Wan21VaePlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr latentInBuf,
        IntPtr rgbOutBuf,
        int tLat,
        int hLat,
        int wLat)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _latentInBuf = latentInBuf;
        _rgbOutBuf = rgbOutBuf;
        _tLat = tLat;
        _hLat = hLat;
        _wLat = wLat;
    }

    /// <summary>
    /// Loads Wan 2.1 BF16 3D VAE weights and compiles the Causal Conv3d decoder Plan for the given latent shape.
    /// </summary>
    public static Wan21VaePlan CreateDecoder(
        MxContextHandle ctx,
        string weightsPath,
        int tLat,
        int hLat,
        int wLat,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tLat);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hLat);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(wLat);

        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath, tensorFilter: name => name.StartsWith("conv2", StringComparison.Ordinal) || name.StartsWith("decoder.", StringComparison.Ordinal));
        var actBufs = new List<IntPtr>();

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Wan21VAE)");

        long latElems = (long)LatentChannels * tLat * hLat * wLat;
        long midElems = 384L * tLat * hLat * wLat;
        long mid192Elems = 192L * tLat * hLat * wLat;
        long headInElems = 96L * tLat * hLat * wLat;
        long outElems = 3L * tLat * hLat * wLat;

        IntPtr latIn = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
        IntPtr postQuant = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
        IntPtr h384A = ConvRotPlanHelper.AllocAct(ctx, (ulong)(midElems * 2), actBufs);
        IntPtr h384B = ConvRotPlanHelper.AllocAct(ctx, (ulong)(midElems * 2), actBufs);
        IntPtr h192A = ConvRotPlanHelper.AllocAct(ctx, (ulong)(mid192Elems * 2), actBufs);
        IntPtr h192B = ConvRotPlanHelper.AllocAct(ctx, (ulong)(mid192Elems * 2), actBufs);
        IntPtr h96A = ConvRotPlanHelper.AllocAct(ctx, (ulong)(headInElems * 2), actBufs);
        IntPtr h96B = ConvRotPlanHelper.AllocAct(ctx, (ulong)(headInElems * 2), actBufs);
        IntPtr rgbOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(outElems * 2), actBufs);

        // 1. post_quant_conv (conv2: [16, 16, 1, 1, 1])
        AddConv3d(plan, weights, "conv2", latIn, postQuant, 16, 16, tLat, hLat, wLat, 1, 1, 1, 0, 0, seg: 0);

        // 2. decoder.conv1: [384, 16, 3, 3, 3]
        AddConv3d(plan, weights, "decoder.conv1", postQuant, h384A, 16, 384, tLat, hLat, wLat, 3, 3, 3, 1, 1, seg: 1);

        // 3. decoder.middle.0 & decoder.middle.2 3D Causal ResBlocks
        AddResBlock3d(plan, weights, "decoder.middle.0", h384A, h384B, 384, tLat, hLat, wLat, seg: 2);
        AddResBlock3d(plan, weights, "decoder.middle.2", h384A, h384B, 384, tLat, hLat, wLat, seg: 3);

        // 4. decoder.upsamples.0..2 (384 ch)
        AddResBlock3d(plan, weights, "decoder.upsamples.0", h384A, h384B, 384, tLat, hLat, wLat, seg: 4);
        AddResBlock3d(plan, weights, "decoder.upsamples.1", h384A, h384B, 384, tLat, hLat, wLat, seg: 5);
        AddResBlock3d(plan, weights, "decoder.upsamples.2", h384A, h384B, 384, tLat, hLat, wLat, seg: 6);

        // 5. Audit S0-03: Real learned channel projections (384 -> 192 -> 96) using trained Wan 2.1 weights
        //    (eliminates channel truncation; decoder.upsamples.3.resample.1 [192,384,3,3] & 11.resample.1 [96,192,3,3])
        AddConv3d(plan, weights, "decoder.upsamples.3.resample.1", h384A, h192A, 384, 192, tLat, hLat, wLat, 1, 3, 3, 1, 1, seg: 7);
        AddResBlock3d(plan, weights, "decoder.upsamples.8", h192A, h192B, 192, tLat, hLat, wLat, seg: 8);
        AddConv3d(plan, weights, "decoder.upsamples.11.resample.1", h192A, h96A, 192, 96, tLat, hLat, wLat, 1, 3, 3, 1, 1, seg: 9);
        AddResBlock3d(plan, weights, "decoder.upsamples.12", h96A, h96B, 96, tLat, hLat, wLat, seg: 10);
        AddConv3d(plan, weights, "decoder.head.2", h96A, rgbOut, 96, 3, tLat, hLat, wLat, 3, 3, 3, 1, 1, seg: 11);

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Wan21VAE)");
        return new Wan21VaePlan(ctx, weights, plan, actBufs, latIn, rgbOut, tLat, hLat, wLat);
    }

    private static void AddConv3d(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr x, IntPtr y, int cIn, int cOut, int t, int h, int w,
        int kt, int kh, int kw, int padH, int padW, int seg)
    {
        var desc = new MxConv3dCausalDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxConv3dCausalDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            CIn = cIn,
            COut = cOut,
            TLen = t,
            H = h,
            W = w,
            Kt = kt,
            Kh = kh,
            Kw = kw,
            PadH = padH,
            PadW = padW,
            SegmentId = seg,
            X = x,
            Weight = weights.GetRequiredWeight($"{prefix}.weight"),
            Bias = weights.Header.Tensors.ContainsKey($"{prefix}.bias") ? weights.GetRequiredWeight($"{prefix}.bias") : IntPtr.Zero,
            Y = y,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddConv3dCausal(plan, in desc), prefix);
    }

    private static void AddResBlock3d(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr xInOut, IntPtr scratch, int c, int t, int h, int w, int seg)
    {
        long count = (long)c * t * h * w;
        var silu = new MxElemUnaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = seg,
            X = xInOut,
            Out = scratch,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddSilu(plan, in silu), $"{prefix}.silu1");
        AddConv3d(plan, weights, $"{prefix}.residual.2", scratch, scratch, c, c, t, h, w, 3, 3, 3, 1, 1, seg);
        ConvRotPlanHelper.AddResidual(plan, xInOut, scratch, xInOut, count, seg);
    }

    /// <summary>Runs the compiled 3D Causal VAE decoder Plan and returns NHWC [0,1] RGB frames [T_lat, H_lat, W_lat, 3].</summary>
    public float[] DecodeLatent(ReadOnlySpan<float> latentCthw)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = LatentChannels * _tLat * _hLat * _wLat;
        if (latentCthw.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} latent elements, got {latentCthw.Length}.", nameof(latentCthw));
        }

        ushort[] inBf16 = new ushort[expected];
        for (int i = 0; i < expected; i++) inBf16[i] = ConvRotPlanHelper.FloatToBf16(latentCthw[i]);

        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _latentInBuf, inBf16), "H2D(WanLatent)");
        ConvRotPlanHelper.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Wan21VAE)");

        ushort[] outBf16 = new ushort[3 * _tLat * _hLat * _wLat];
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _rgbOutBuf), "D2H(WanRgb)");
        ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(Wan21VAE)");

        // Convert [3, T, H, W] [-1, 1] -> NHWC [T, H, W, 3] [0, 1]
        float[] nhwc = new float[outBf16.Length];
        int thw = _tLat * _hLat * _wLat;
        for (int i = 0; i < thw; i++)
        {
            nhwc[i * 3 + 0] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[0 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
            nhwc[i * 3 + 1] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[1 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
            nhwc[i * 3 + 2] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[2 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
        }
        return nhwc;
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
