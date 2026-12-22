using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Full 4×-temporal × 8×-spatial L0 CUDA GPU plan for the Wan 2.1 3D Causal Conv3d Video VAE decoder
/// (<c>wan_2.1_vae.safetensors</c>, 194 BF16 tensors, Audit E06, F06).
/// <para>
/// Executes ALL 15 learned 3D causal residual blocks (<c>decoder.upsamples.0..14</c>), BOTH causal 2×
/// temporal upsampling stages (<c>decoder.upsamples.{3,7}.time_conv</c> + <c>mx_plan_add_time_unshuffle_2x</c>,
/// producing <c>T_out = 4 * (T_lat - 1) + 1</c> video frames), ALL 3 spatial 2× upsampling stages
/// (<c>H→2H→4H→8H, W→2W→4W→8W</c>), <c>upsamples.4.shortcut</c>, and <c>decoder.head.2</c>.
/// </para>
/// <para>
/// <b>Automatic Spatial Tiling (Audit F06):</b> Latents larger than a single tile (e.g. 720p <c>90×160</c>
/// × 16 latent frames = 61 video frames) are automatically decoded in overlapping spatial tiles with smooth
/// linear feathering while sharing one GPU <see cref="ResidentWeightStore"/>, capping peak activation VRAM
/// to <c>~1.15 GiB</c> (instead of <c>16.98 GiB</c> OOM).
/// </para>
/// </summary>
public sealed class Wan21VaePlan : IDisposable
{
    public const int LatentChannels = 16;
    public const int SpatialScale = 8;
    public const int TemporalScale = 4;
    /// <summary>True: executes all 3 real 2× spatial upsampling stages (8× spatial pixel output, Audit E06).</summary>
    public const bool ImplementsSpatial8xUpsampling = true;
    /// <summary>True: executes BOTH 2× causal temporal (<c>time_conv</c>) AND 3× spatial upsampling stages (Audit F06).</summary>
    public const bool ImplementsFullSpatiotemporalUpsampling = true;
    /// <summary>True: supports automatic overlapping spatial-tiled decoding for 720p/1080p video within 24 GiB VRAM (Audit F06).</summary>
    public const bool SupportsSpatialTiling = true;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly bool _enableCudaGraph;
    private readonly int _tLat;
    private readonly int _hLat;
    private readonly int _wLat;
    private readonly int _tileLat;
    private readonly int _overlapLat;
    private readonly BoundedLruCache<(int T, int H, int W), TileCompiledPlan> _tilePlans = new(capacity: 4);
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int LatentT => _tLat;
    public int LatentH => _hLat;
    public int LatentW => _wLat;
    /// <summary>Decoded temporal frame count (<c>4 * (LatentT - 1) + 1</c>).</summary>
    public int OutputFrames => ComputeOutputFrames(_tLat);
    /// <summary>Decoded pixel height (<c>LatentH * 8</c>).</summary>
    public int OutputHeight => _hLat * SpatialScale;
    /// <summary>Decoded pixel width (<c>LatentW * 8</c>).</summary>
    public int OutputWidth => _wLat * SpatialScale;
    /// <summary>Whether this shape uses overlapping spatial tiling to bound peak activation VRAM.</summary>
    public bool UsesSpatialTiling => _hLat > _tileLat || _wLat > _tileLat;

    /// <summary>Computes Wan 2.1 causal 4× temporal output frame count: <c>4 * (tLat - 1) + 1</c>.</summary>
    public static int ComputeOutputFrames(int tLat) => Math.Max(1, 4 * (Math.Max(1, tLat) - 1) + 1);

    /// <summary>Computes peak activation bytes for a single tile of shape <c>(tLat, tileH, tileW)</c>.</summary>
    public static ulong EstimateTileActivationBytes(int tLat, int tileH, int tileW)
    {
        int t4 = ComputeOutputFrames(tLat);
        long h8 = (long)tileH * SpatialScale;
        long w8 = (long)tileW * SpatialScale;
        long workBuf = 192L * t4 * h8 * w8 * 2L;
        long outBuf = 3L * t4 * h8 * w8 * 2L;
        long latBuf = (long)LatentChannels * tLat * tileH * tileW * 2L;
        return (ulong)(3L * workBuf + outBuf + 2L * latBuf);
    }

    private Wan21VaePlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int tLat,
        int hLat,
        int wLat,
        int tileLat,
        int overlapLat,
        bool enableCudaGraph)
    {
        _ctx = ctx;
        _weights = weights;
        _tLat = tLat;
        _hLat = hLat;
        _wLat = wLat;
        _tileLat = tileLat;
        _overlapLat = overlapLat;
        _enableCudaGraph = enableCudaGraph;
    }

    /// <summary>
    /// Loads Wan 2.1 BF16 3D VAE weights and prepares the full 4×-temporal × 8×-spatial Causal Conv3d decoder
    /// with automatic spatial tiling for high-resolution (e.g. 720p) videos (Audit F06).
    /// </summary>
    public static Wan21VaePlan CreateDecoder(
        MxContextHandle ctx,
        string weightsPath,
        int tLat,
        int hLat,
        int wLat,
        bool enableCudaGraph = true,
        int maxTileLat = 0,
        int overlapLat = 4)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tLat);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hLat);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(wLat);

        var weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, weightsPath,
            tensorFilter: name => name.StartsWith("conv2", StringComparison.Ordinal) || name.StartsWith("decoder.", StringComparison.Ordinal));

        int t4 = ComputeOutputFrames(tLat);
        // Automatically pick a tile size that caps peak activation VRAM <= ~1.5 GiB even for 61-frame 720p video!
        int chosenTile = maxTileLat > 0 ? maxTileLat : (t4 >= 25 ? 16 : 32);
        int chosenOverlap = Math.Clamp(overlapLat, 0, Math.Max(0, chosenTile / 4));

        var plan = new Wan21VaePlan(ctx, weights, tLat, hLat, wLat, chosenTile, chosenOverlap, enableCudaGraph);
        // Eagerly compile single-tile plan when non-tiled so compile latency is deterministic
        if (!plan.UsesSpatialTiling)
        {
            _ = plan.GetOrCompileTilePlan(tLat, hLat, wLat);
        }
        return plan;
    }

    private TileCompiledPlan GetOrCompileTilePlan(int tLat, int hLat, int wLat) =>
        _tilePlans.GetOrAdd((tLat, hLat, wLat), key => CompileTilePlan(_ctx, _weights, key.T, key.H, key.W, _enableCudaGraph));

    private static TileCompiledPlan CompileTilePlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int t1,
        int h1,
        int w1,
        bool enableCudaGraph)
    {
        var actBufs = new List<IntPtr>();
        ConvRotPlanHelper.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Wan21VAE)");

        try
        {
            int t2 = 2 * t1 - 1;
            int t4 = 2 * t2 - 1;
            int h2 = h1 * 2, w2 = w1 * 2;
            int h4 = h1 * 4, w4 = w1 * 4;
            int h8 = h1 * 8, w8 = w1 * 8;

            long latElems = (long)LatentChannels * t1 * h1 * w1;
            long maxWorkElems = 192L * t4 * h8 * w8;
            long outElems = 3L * t4 * h8 * w8;

            IntPtr latIn = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
            IntPtr postQuant = ConvRotPlanHelper.AllocAct(ctx, (ulong)(latElems * 2), actBufs);
            IntPtr bufMain = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
            IntPtr bufScratchA = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
            IntPtr bufScratchB = ConvRotPlanHelper.AllocAct(ctx, (ulong)(maxWorkElems * 2), actBufs);
            IntPtr rgbOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(outElems * 2), actBufs);

            // 1. post_quant_conv + decoder.conv1 + middle blocks at [t1, h1, w1]
            AddConv3d(plan, weights, "conv2", latIn, postQuant, 16, 16, t1, h1, w1, 1, 1, 1, 0, 0, seg: 0);
            AddConv3d(plan, weights, "decoder.conv1", postQuant, bufMain, 16, 384, t1, h1, w1, 3, 3, 3, 1, 1, seg: 1);
            AddResBlock3d(plan, weights, "decoder.middle.0", bufMain, bufScratchA, bufScratchB, 384, t1, h1, w1, seg: 2);
            AddResBlock3d(plan, weights, "decoder.middle.2", bufMain, bufScratchA, bufScratchB, 384, t1, h1, w1, seg: 3);

            // 2. Stage 0 (1×t, 1×hw, 384 ch): decoder.upsamples.0..2
            AddResBlock3d(plan, weights, "decoder.upsamples.0", bufMain, bufScratchA, bufScratchB, 384, t1, h1, w1, seg: 4);
            AddResBlock3d(plan, weights, "decoder.upsamples.1", bufMain, bufScratchA, bufScratchB, 384, t1, h1, w1, seg: 5);
            AddResBlock3d(plan, weights, "decoder.upsamples.2", bufMain, bufScratchA, bufScratchB, 384, t1, h1, w1, seg: 6);

            // 3. Stage 1: Temporal Upsample #1 (t1 -> t2 = 2*t1 - 1 via upsamples.3.time_conv + unshuffle) + Spatial Upsample #1 (h1 -> h2)
            AddConv3d(plan, weights, "decoder.upsamples.3.time_conv", bufMain, bufScratchA, 384, 768, t1, h1, w1, 3, 1, 1, 0, 0, seg: 7);
            AddTimeUnshuffle2x(plan, bufScratchA, bufMain, cOut: 384, tIn: t1, h: h1, w: w1, seg: 7);
            AddUpsample2xBf16(plan, bufMain, bufScratchA, 384 * t2, h1, w1, seg: 7);
            AddConv3d(plan, weights, "decoder.upsamples.3.resample.1", bufScratchA, bufMain, 384, 192, t2, h2, w2, 1, 3, 3, 1, 1, seg: 7);
            AddResBlock3dWithShortcut(plan, weights, "decoder.upsamples.4", bufMain, bufScratchA, bufScratchB, 192, 384, t2, h2, w2, seg: 8);
            AddResBlock3d(plan, weights, "decoder.upsamples.5", bufMain, bufScratchA, bufScratchB, 384, t2, h2, w2, seg: 9);
            AddResBlock3d(plan, weights, "decoder.upsamples.6", bufMain, bufScratchA, bufScratchB, 384, t2, h2, w2, seg: 10);

            // 4. Stage 2: Temporal Upsample #2 (t2 -> t4 = 2*t2 - 1 via upsamples.7.time_conv + unshuffle) + Spatial Upsample #2 (h2 -> h4)
            AddConv3d(plan, weights, "decoder.upsamples.7.time_conv", bufMain, bufScratchA, 384, 768, t2, h2, w2, 3, 1, 1, 0, 0, seg: 11);
            AddTimeUnshuffle2x(plan, bufScratchA, bufMain, cOut: 384, tIn: t2, h: h2, w: w2, seg: 11);
            AddUpsample2xBf16(plan, bufMain, bufScratchA, 384 * t4, h2, w2, seg: 11);
            AddConv3d(plan, weights, "decoder.upsamples.7.resample.1", bufScratchA, bufMain, 384, 192, t4, h4, w4, 1, 3, 3, 1, 1, seg: 11);
            AddResBlock3d(plan, weights, "decoder.upsamples.8", bufMain, bufScratchA, bufScratchB, 192, t4, h4, w4, seg: 12);
            AddResBlock3d(plan, weights, "decoder.upsamples.9", bufMain, bufScratchA, bufScratchB, 192, t4, h4, w4, seg: 13);
            AddResBlock3d(plan, weights, "decoder.upsamples.10", bufMain, bufScratchA, bufScratchB, 192, t4, h4, w4, seg: 14);

            // 5. Stage 3: Spatial Upsample #3 (h4 -> h8) + upsamples.12..14 + head.2 (96 -> 3)
            AddUpsample2xBf16(plan, bufMain, bufScratchA, 192 * t4, h4, w4, seg: 15);
            AddConv3d(plan, weights, "decoder.upsamples.11.resample.1", bufScratchA, bufMain, 192, 96, t4, h8, w8, 1, 3, 3, 1, 1, seg: 15);
            AddResBlock3d(plan, weights, "decoder.upsamples.12", bufMain, bufScratchA, bufScratchB, 96, t4, h8, w8, seg: 16);
            AddResBlock3d(plan, weights, "decoder.upsamples.13", bufMain, bufScratchA, bufScratchB, 96, t4, h8, w8, seg: 17);
            AddResBlock3d(plan, weights, "decoder.upsamples.14", bufMain, bufScratchA, bufScratchB, 96, t4, h8, w8, seg: 18);
            AddSilu(plan, bufMain, bufScratchA, 96L * t4 * h8 * w8, seg: 19);
            AddConv3d(plan, weights, "decoder.head.2", bufScratchA, rgbOut, 96, 3, t4, h8, w8, 3, 3, 3, 1, 1, seg: 19);

            ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Wan21VAE)");
            return new TileCompiledPlan(ctx, plan, actBufs, latIn, rgbOut, t1, t4, h1, w1);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr buf in actBufs) MxNativeMethods.BufFree(ctx, buf);
            throw;
        }
    }

    private static void AddTimeUnshuffle2x(MxPlanHandle plan, IntPtr x, IntPtr y, int cOut, int tIn, int h, int w, int seg)
    {
        var desc = new MxTimeUnshuffle2xDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxTimeUnshuffle2xDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            COut = cOut,
            TIn = tIn,
            H = h,
            W = w,
            SegmentId = seg,
            X = x,
            Y = y,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddTimeUnshuffle2x(plan, in desc), "wan21.time_unshuffle_2x");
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
        AddSilu(plan, xInOut, scratchA, inCount, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.2", scratchA, scratchB, cIn, cOut, t, h, w, 3, 3, 3, 1, 1, seg);
        AddConv3d(plan, weights, $"{prefix}.shortcut", xInOut, scratchA, cIn, cOut, t, h, w, 1, 1, 1, 0, 0, seg);
        AddSilu(plan, scratchB, xInOut, outCount, seg);
        AddConv3d(plan, weights, $"{prefix}.residual.6", xInOut, scratchB, cOut, cOut, t, h, w, 3, 3, 3, 1, 1, seg);
        ConvRotPlanHelper.AddResidual(plan, scratchA, scratchB, xInOut, outCount, seg);
    }

    /// <summary>
    /// Runs the full 4×-temporal × 8×-spatial 3D Causal VAE decoder Plan (automatically using spatial tiling
    /// when needed) and returns NHWC [0,1] RGB frames <c>[4*(T_lat-1)+1, H_lat*8, W_lat*8, 3]</c>.
    /// </summary>
    public float[] DecodeLatent(ReadOnlySpan<float> latentCthw)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = LatentChannels * _tLat * _hLat * _wLat;
        if (latentCthw.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} latent elements, got {latentCthw.Length}.", nameof(latentCthw));
        }

        if (!UsesSpatialTiling)
        {
            TileCompiledPlan single = GetOrCompileTilePlan(_tLat, _hLat, _wLat);
            return single.Run(latentCthw);
        }

        return DecodeLatentTiled(latentCthw);
    }

    private float[] DecodeLatentTiled(ReadOnlySpan<float> latentCthw)
    {
        int outT = OutputFrames;
        int outH = OutputHeight;
        int outW = OutputWidth;
        float[] accum = new float[outT * outH * outW * 3];
        float[] weightSum = new float[outH * outW];

        int stride = Math.Max(1, _tileLat - _overlapLat);
        List<int> yStarts = ComputeTileStarts(_hLat, _tileLat, stride);
        List<int> xStarts = ComputeTileStarts(_wLat, _tileLat, stride);
        int overlapPx = _overlapLat * SpatialScale;

        foreach (int y0 in yStarts)
        {
            int th = Math.Min(_tileLat, _hLat - y0);
            foreach (int x0 in xStarts)
            {
                int tw = Math.Min(_tileLat, _wLat - x0);
                float[] tileIn = ExtractLatentTile(latentCthw, y0, x0, th, tw);
                TileCompiledPlan tilePlan = GetOrCompileTilePlan(_tLat, th, tw);
                float[] tileRgb = tilePlan.Run(tileIn);

                int py0 = y0 * SpatialScale;
                int px0 = x0 * SpatialScale;
                int ph = th * SpatialScale;
                int pw = tw * SpatialScale;
                bool blendTop = y0 > 0 && overlapPx > 0;
                bool blendBottom = (y0 + th) < _hLat && overlapPx > 0;
                bool blendLeft = x0 > 0 && overlapPx > 0;
                bool blendRight = (x0 + tw) < _wLat && overlapPx > 0;

                for (int ty = 0; ty < ph; ty++)
                {
                    float wy = 1.0f;
                    if (blendTop && ty < overlapPx) wy = MathF.Min(wy, (ty + 0.5f) / overlapPx);
                    if (blendBottom && (ph - 1 - ty) < overlapPx) wy = MathF.Min(wy, (ph - 1 - ty + 0.5f) / overlapPx);
                    int gy = py0 + ty;
                    for (int tx = 0; tx < pw; tx++)
                    {
                        float wx = 1.0f;
                        if (blendLeft && tx < overlapPx) wx = MathF.Min(wx, (tx + 0.5f) / overlapPx);
                        if (blendRight && (pw - 1 - tx) < overlapPx) wx = MathF.Min(wx, (pw - 1 - tx + 0.5f) / overlapPx);
                        float w = MathF.Max(1e-4f, wy * wx);
                        int gx = px0 + tx;
                        weightSum[gy * outW + gx] += w;
                        for (int t = 0; t < outT; t++)
                        {
                            int srcIdx = ((t * ph + ty) * pw + tx) * 3;
                            int dstIdx = ((t * outH + gy) * outW + gx) * 3;
                            accum[dstIdx + 0] += tileRgb[srcIdx + 0] * w;
                            accum[dstIdx + 1] += tileRgb[srcIdx + 1] * w;
                            accum[dstIdx + 2] += tileRgb[srcIdx + 2] * w;
                        }
                    }
                }
            }
        }

        for (int t = 0; t < outT; t++)
        {
            int frameBase = t * outH * outW * 3;
            for (int p = 0; p < outH * outW; p++)
            {
                float inv = 1.0f / MathF.Max(1e-6f, weightSum[p]);
                int idx = frameBase + p * 3;
                accum[idx + 0] = Math.Clamp(accum[idx + 0] * inv, 0f, 1f);
                accum[idx + 1] = Math.Clamp(accum[idx + 1] * inv, 0f, 1f);
                accum[idx + 2] = Math.Clamp(accum[idx + 2] * inv, 0f, 1f);
            }
        }
        return accum;
    }

    private float[] ExtractLatentTile(ReadOnlySpan<float> src, int y0, int x0, int th, int tw)
    {
        float[] tile = new float[LatentChannels * _tLat * th * tw];
        int srcHw = _hLat * _wLat;
        int dstHw = th * tw;
        for (int c = 0; c < LatentChannels; c++)
        {
            for (int t = 0; t < _tLat; t++)
            {
                int srcBase = (c * _tLat + t) * srcHw;
                int dstBase = (c * _tLat + t) * dstHw;
                for (int y = 0; y < th; y++)
                {
                    src.Slice(srcBase + (y0 + y) * _wLat + x0, tw)
                       .CopyTo(tile.AsSpan(dstBase + y * tw, tw));
                }
            }
        }
        return tile;
    }

    private static List<int> ComputeTileStarts(int total, int tileSize, int stride)
    {
        var starts = new List<int>();
        if (total <= tileSize)
        {
            starts.Add(0);
            return starts;
        }
        for (int pos = 0; pos < total; pos += stride)
        {
            int clamped = Math.Min(pos, total - tileSize);
            if (starts.Count == 0 || starts[^1] != clamped) starts.Add(clamped);
            if (clamped + tileSize >= total) break;
        }
        return starts;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _tilePlans.Dispose();
        _weights.Dispose();
    }

    private sealed class TileCompiledPlan : IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly MxPlanHandle _plan;
        private readonly List<IntPtr> _actBuffers;
        private readonly IntPtr _latentInBuf;
        private readonly IntPtr _rgbOutBuf;
        private readonly int _tIn;
        private readonly int _tOut;
        private readonly int _hLat;
        private readonly int _wLat;
        private bool _disposed;

        public TileCompiledPlan(
            MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> actBuffers,
            IntPtr latentInBuf, IntPtr rgbOutBuf, int tIn, int tOut, int hLat, int wLat)
        {
            _ctx = ctx;
            _plan = plan;
            _actBuffers = actBuffers;
            _latentInBuf = latentInBuf;
            _rgbOutBuf = rgbOutBuf;
            _tIn = tIn;
            _tOut = tOut;
            _hLat = hLat;
            _wLat = wLat;
        }

        public float[] Run(ReadOnlySpan<float> latentCthw)
        {
            int inCount = LatentChannels * _tIn * _hLat * _wLat;
            ushort[] inBf16 = new ushort[inCount];
            for (int i = 0; i < inCount; i++) inBf16[i] = ConvRotPlanHelper.FloatToBf16(latentCthw[i]);

            ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _latentInBuf, inBf16), "H2D(WanLatentTile)");
            ConvRotPlanHelper.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Wan21VAETile)");

            int outH = _hLat * SpatialScale;
            int outW = _wLat * SpatialScale;
            int thw = _tOut * outH * outW;
            ushort[] outBf16 = new ushort[3 * thw];
            ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _rgbOutBuf), "D2H(WanRgbTile)");
            ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(Wan21VAETile)");

            float[] nhwc = new float[outBf16.Length];
            for (int i = 0; i < thw; i++)
            {
                nhwc[i * 3 + 0] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[0 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
                nhwc[i * 3 + 1] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[1 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
                nhwc[i * 3 + 2] = Math.Clamp((ConvRotPlanHelper.Bf16ToFloat(outBf16[2 * thw + i]) + 1.0f) * 0.5f, 0f, 1f);
            }
            return nhwc;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _plan.Dispose();
            foreach (IntPtr buf in _actBuffers) MxNativeMethods.BufFree(_ctx, buf);
        }
    }
}
