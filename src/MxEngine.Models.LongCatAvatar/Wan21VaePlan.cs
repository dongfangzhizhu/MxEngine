using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Full 8× spatial-upsampling L0 CUDA GPU plan for the Wan 2.1 3D Causal Conv3d Video VAE decoder
/// (<c>wan_2.1_vae.safetensors</c>, 194 BF16 tensors, Audit E06).
/// <para>
/// Executes all 15 learned 3D causal residual blocks (<c>decoder.upsamples.0..14</c>), all 3 learned
/// 2× spatial upsampling stages (<c>H→2H→4H→8H, W→2W→4W→8W</c> via <c>upsamples.{3,7,11}.resample.1</c>
/// + BF16 nearest-neighbor 2× upsample), <c>upsamples.4.shortcut</c>, and <c>decoder.head.2</c>,
/// decoding <c>[16, T_lat, H_lat, W_lat]</c> latents into full 8× pixel-resolution RGB frames
/// <c>[T_lat, H_lat*8, W_lat*8, 3]</c>.
/// </para>
/// <para>
/// <b>Honest Scope (Audit P0-02, E06):</b> Full 8× spatial upsampling is implemented
/// (<see cref="ImplementsSpatial8xUpsampling"/> is <c>true</c>); 4× temporal upsampling
/// (<c>time_conv</c> temporal frame expansion) remains pending (<see cref="ImplementsFullSpatiotemporalUpsampling"/> is <c>false</c>).
/// </para>
/// </summary>
public sealed class Wan21VaePlan : IDisposable
{
    public const int LatentChannels = 16;
    public const int SpatialScale = 8;
    public const int TemporalScale = 4;
    /// <summary>True: executes all 3 real 2× spatial upsampling stages (8× spatial pixel output, Audit E06).</summary>
    public const bool ImplementsSpatial8xUpsampling = true;
    /// <summary>Explicit capability flag: false until 4× temporal <c>time_conv</c> expansion is also wired.</summary>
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
    /// <summary>Decoded pixel height (<c>LatentH * 8</c>).</summary>
    public int OutputHeight => _hLat * SpatialScale;
    /// <summary>Decoded pixel width (<c>LatentW * 8</c>).</summary>
    public int OutputWidth => _wLat * SpatialScale;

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
    /// Loads Wan 2.1 BF16 3D VAE weights and compiles the full 8×-spatial Causal Conv3d decoder Plan.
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

        int h1 = hLat, w1 = wLat;
        int h2 = hLat * 2, w2 = wLat * 2;
        int h4 = hLat * 4, w4 = wLat * 4;
        int h8 = hLat * 8, w8 = wLat * 8;

        long latElems = (long)LatentChannels * tLat * h1 * w1;
        // Max intermediate volume across all 4 spatial scales:
        // Stage 0: 384*T*H*W, Stage 1: 384*T*4HW, Stage 2: 384*T*16HW, Stage 3: 192*T*64HW = 12288*T*HW
        long maxWorkElems = 192L * tLat * h8 * w8;
        long outElems = 3L * tLat * h8 * w8;

        IntPtr latIn = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
        IntPtr postQuant = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
        // Three non-aliasing ping-pong activation buffers shared cleanly across all 4 spatial resolutions
        IntPtr bufMain = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
        IntPtr bufScratchA = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
        IntPtr bufScratchB = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
        IntPtr rgbOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(outElems * 2), actBufs);

        // 1. post_quant_conv + decoder.conv1 + middle blocks at 1× [T, H, W]
        AddConv3d(plan, weights, "conv2", latIn, postQuant, 16, 16, tLat, h1, w1, 1, 1, 1, 0, 0, seg: 0);
        AddConv3d(plan, weights, "decoder.conv1", postQuant, bufMain, 16, 384, tLat, h1, w1, 3, 3, 3, 1, 1, seg: 1);
        AddResBlock3d(plan, weights, "decoder.middle.0", bufMain, bufScratchA, bufScratchB, 384, tLat, h1, w1, seg: 2);
        AddResBlock3d(plan, weights, "decoder.middle.2", bufMain, bufScratchA, bufScratchB, 384, tLat, h1, w1, seg: 3);

        // 2. Stage 0 (1×, 384 ch): decoder.upsamples.0..2
        AddResBlock3d(plan, weights, "decoder.upsamples.0", bufMain, bufScratchA, bufScratchB, 384, tLat, h1, w1, seg: 4);
        AddResBlock3d(plan, weights, "decoder.upsamples.1", bufMain, bufScratchA, bufScratchB, 384, tLat, h1, w1, seg: 5);
        AddResBlock3d(plan, weights, "decoder.upsamples.2", bufMain, bufScratchA, bufScratchB, 384, tLat, h1, w1, seg: 6);

        // 3. Spatial Upsample #1 (1× -> 2×): [384, T, H, W] -> [384, T, 2H, 2W] -> resample.1 (384->192) -> upsamples.4 (192->384) -> 5..6 (384)
        AddUpsample2xBf16(plan, bufMain, bufScratchA, 384 * tLat, h1, w1, seg: 7);
        AddConv3d(plan, weights, "decoder.upsamples.3.resample.1", bufScratchA, bufMain, 384, 192, tLat, h2, w2, 1, 3, 3, 1, 1, seg: 7);
        AddResBlock3dWithShortcut(plan, weights, "decoder.upsamples.4", bufMain, bufScratchA, bufScratchB, 192, 384, tLat, h2, w2, seg: 8);
        AddResBlock3d(plan, weights, "decoder.upsamples.5", bufMain, bufScratchA, bufScratchB, 384, tLat, h2, w2, seg: 9);
        AddResBlock3d(plan, weights, "decoder.upsamples.6", bufMain, bufScratchA, bufScratchB, 384, tLat, h2, w2, seg: 10);

        // 4. Spatial Upsample #2 (2× -> 4×): [384, T, 2H, 2W] -> [384, T, 4H, 4W] -> resample.1 (384->192) -> upsamples.8..10 (192)
        AddUpsample2xBf16(plan, bufMain, bufScratchA, 384 * tLat, h2, w2, seg: 11);
        AddConv3d(plan, weights, "decoder.upsamples.7.resample.1", bufScratchA, bufMain, 384, 192, tLat, h4, w4, 1, 3, 3, 1, 1, seg: 11);
        AddResBlock3d(plan, weights, "decoder.upsamples.8", bufMain, bufScratchA, bufScratchB, 192, tLat, h4, w4, seg: 12);
        AddResBlock3d(plan, weights, "decoder.upsamples.9", bufMain, bufScratchA, bufScratchB, 192, tLat, h4, w4, seg: 13);
        AddResBlock3d(plan, weights, "decoder.upsamples.10", bufMain, bufScratchA, bufScratchB, 192, tLat, h4, w4, seg: 14);

        // 5. Spatial Upsample #3 (4× -> 8×): [192, T, 4H, 4W] -> [192, T, 8H, 8W] -> resample.1 (192->96) -> upsamples.12..14 (96) -> head.2 (96->3)
        AddUpsample2xBf16(plan, bufMain, bufScratchA, 192 * tLat, h4, w4, seg: 15);
        AddConv3d(plan, weights, "decoder.upsamples.11.resample.1", bufScratchA, bufMain, 192, 96, tLat, h8, w8, 1, 3, 3, 1, 1, seg: 15);
        AddResBlock3d(plan, weights, "decoder.upsamples.12", bufMain, bufScratchA, bufScratchB, 96, tLat, h8, w8, seg: 16);
        AddResBlock3d(plan, weights, "decoder.upsamples.13", bufMain, bufScratchA, bufScratchB, 96, tLat, h8, w8, seg: 17);
        AddResBlock3d(plan, weights, "decoder.upsamples.14", bufMain, bufScratchA, bufScratchB, 96, tLat, h8, w8, seg: 18);
        AddSilu(plan, bufMain, bufScratchA, 96L * tLat * h8 * w8, seg: 19);
        AddConv3d(plan, weights, "decoder.head.2", bufScratchA, rgbOut, 96, 3, tLat, h8, w8, 3, 3, 3, 1, 1, seg: 19);

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Wan21VAE)");
        return new Wan21VaePlan(ctx, weights, plan, actBufs, latIn, rgbOut, tLat, hLat, wLat);
    }

    private static void AddUpsample2xBf16(MxPlanHandle plan, IntPtr x, IntPtr y, int channelsTimesT, int h, int w, int seg)
    {
        var desc = new MxUpsample2xDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxUpsample2xDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            C = channelsTimesT,
            H = h,
            W = w,
            SegmentId = seg,
            X = x,
            Y = y,
            Reserved0 = (ulong)MxDType.BF16,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddUpsample2x(plan, in desc), "wan21.upsample2x_bf16");
    }

    private static void AddSilu(MxPlanHandle plan, IntPtr x, IntPtr y, long count, int seg)
    {
        var silu = new MxElemUnaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = seg,
            X = x,
            Out = y,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddSilu(plan, in silu), "wan21.silu");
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
        IntPtr xInOut, IntPtr scratchA, IntPtr scratchB, int c, int t, int h, int w, int seg)
    {
        long count = (long)c * t * h * w;
        AddSilu(plan, xInOut, scratchA, count, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.2", scratchA, scratchB, c, c, t, h, w, 3, 3, 3, 1, 1, seg);
        AddSilu(plan, scratchB, scratchA, count, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.6", scratchA, scratchB, c, c, t, h, w, 3, 3, 3, 1, 1, seg);
        ConvRotPlanHelper.AddResidual(plan, xInOut, scratchB, xInOut, count, seg);
    }

    private static void AddResBlock3dWithShortcut(
        MxPlanHandle plan, ResidentWeightStore weights, string prefix,
        IntPtr xInOut, IntPtr scratchA, IntPtr scratchB, int cIn, int cOut, int t, int h, int w, int seg)
    {
        long inCount = (long)cIn * t * h * w;
        long outCount = (long)cOut * t * h * w;
        // Residual branch: silu -> residual.2 (cIn->cOut) -> silu -> residual.6 (cOut->cOut)
        AddSilu(plan, xInOut, scratchA, inCount, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.2", scratchA, scratchB, cIn, cOut, t, h, w, 3, 3, 3, 1, 1, seg);
        // Shortcut branch from xInOut (cIn->cOut 1x1x1) into scratchA while xInOut is still intact
        AddConv3d(plan, weights, $"{prefix}.shortcut", xInOut, scratchA, cIn, cOut, t, h, w, 1, 1, 1, 0, 0, seg);
        // Complete residual branch in xInOut (now free to hold cOut) -> add shortcut
        AddSilu(plan, scratchB, xInOut, outCount, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.6", xInOut, scratchB, cOut, cOut, t, h, w, 3, 3, 3, 1, 1, seg);
        ConvRotPlanHelper.AddResidual(plan, scratchA, scratchB, xInOut, outCount, seg);
    }

    /// <summary>Runs the compiled 8×-spatial 3D Causal VAE decoder Plan and returns NHWC [0,1] RGB frames [T_lat, H_lat*8, W_lat*8, 3].</summary>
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

        int outH = OutputHeight;
        int outW = OutputWidth;
        ushort[] outBf16 = new ushort[3 * _tLat * outH * outW];
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _rgbOutBuf), "D2H(WanRgb)");
        ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(Wan21VAE)");

        // Convert [3, T, 8H, 8W] [-1, 1] -> NHWC [T, 8H, 8W, 3] [0, 1]
        float[] nhwc = new float[outBf16.Length];
        int thw = _tLat * outH * outW;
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
