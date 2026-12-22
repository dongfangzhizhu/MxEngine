using System.Runtime.InteropServices;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Shared TF32 Tensor Core CUDA Graph encoder for FLUX.1 AutoencoderKL (<c>ae.safetensors</c>, Audit D07).
/// Encodes <c>NHWC [H, W, 3]</c> FP32 sRGB <c>[0, 1]</c> images into real 16-channel FLUX.1 latents
/// <c>NCHW [16, H/8, W/8]</c> scaled by <c>(mu - shiftFactor) * scalingFactor</c>
/// (<c>scalingFactor = 0.3611</c>, <c>shiftFactor = 0.1159</c>), matching <see cref="Flux1AeDecoderPlan"/>.
/// </summary>
public sealed class Flux1AeEncoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dImageIn;
    private readonly IntPtr _dMomentsOut;
    private readonly float _scalingFactor;
    private readonly float _shiftFactor;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata.</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the input image height in pixels (multiple of 8).</summary>
    public int ImageHeight { get; }

    /// <summary>Gets the input image width in pixels (multiple of 8).</summary>
    public int ImageWidth { get; }

    /// <summary>Gets the output latent height (<c>ImageHeight / 8</c>).</summary>
    public int LatentHeight => ImageHeight / 8;

    /// <summary>Gets the output latent width (<c>ImageWidth / 8</c>).</summary>
    public int LatentWidth => ImageWidth / 8;

    private Flux1AeEncoderPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dImageIn,
        IntPtr dMomentsOut,
        MxPlanInfo planInfo,
        int imageHeight,
        int imageWidth,
        float scalingFactor,
        float shiftFactor)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dImageIn = dImageIn;
        _dMomentsOut = dMomentsOut;
        PlanInfo = planInfo;
        ImageHeight = imageHeight;
        ImageWidth = imageWidth;
        _scalingFactor = scalingFactor;
        _shiftFactor = shiftFactor;
    }

    /// <summary>Compiles the full <c>ae.safetensors</c> FP32/TF32 encoder into a single CUDA Graph Plan.</summary>
    public static Flux1AeEncoderPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore vaeWeights,
        int imageHeight,
        int imageWidth,
        float scalingFactor = Flux1AeDecoderPlan.DefaultScalingFactor,
        float shiftFactor = Flux1AeDecoderPlan.DefaultShiftFactor,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(vaeWeights);
        if (imageHeight <= 0 || imageWidth <= 0 || (imageHeight % 8) != 0 || (imageWidth % 8) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(imageHeight), "Image dimensions must be positive multiples of 8.");
        }
        if (!vaeWeights.HasWeight("encoder.conv_in.weight") || !vaeWeights.HasWeight("encoder.conv_out.weight"))
        {
            throw new InvalidDataException("Expected FLUX.1 ae.safetensors encoder.* weights.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocF32(long elems)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)elems * sizeof(float), out IntPtr b), "BufAlloc(Flux1AeEnc)");
            owned.Add(b);
            return b;
        }

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Flux1AeEnc)");
        try
        {
            int h0 = imageHeight;
            int w0 = imageWidth;
            int h1 = h0 / 2;
            int w1 = w0 / 2;
            int h2 = h1 / 2;
            int w2 = w1 / 2;
            int h3 = h2 / 2; // LatentHeight
            int w3 = w2 / 2; // LatentWidth

            IntPtr dImageIn = AllocF32(3L * h0 * w0);
            IntPtr dMomentsOut = AllocF32(32L * h3 * w3);

            long maxElems = Math.Max(Math.Max(128L * h0 * w0, 256L * h1 * w1), 512L * h2 * w2);
            IntPtr dCur = AllocF32(maxElems);
            IntPtr dTmp1 = AllocF32(maxElems);
            IntPtr dTmp2 = AllocF32(maxElems);
            IntPtr dShort = AllocF32(maxElems);

            long midElems = 512L * h3 * w3;
            IntPtr dMidQ = AllocF32(midElems);
            IntPtr dMidK = AllocF32(midElems);
            IntPtr dMidV = AllocF32(midElems);
            IntPtr dMidAttn = AllocF32(midElems);

            void AddGn(int seg, int c, int h, int w, IntPtr x, string prefix, IntPtr y, bool silu)
            {
                MxGroupNormDesc d = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxGroupNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = c,
                    H = h,
                    W = w,
                    NumGroups = 32,
                    ApplySilu = silu ? 1 : 0,
                    SegmentId = seg,
                    Eps = 1e-6f,
                    X = x,
                    Weight = vaeWeights.GetRequiredWeight($"{prefix}.weight"),
                    Bias = vaeWeights.GetRequiredWeight($"{prefix}.bias"),
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddGroupNorm(plan, in d), $"gn({prefix})");
            }

            void AddConv(int seg, int cIn, int cOut, int h, int w, int k, int pad, IntPtr x, string prefix, IntPtr y)
            {
                MxConv2dDesc d = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn,
                    COut = cOut,
                    H = h,
                    W = w,
                    KSize = k,
                    Pad = pad,
                    SegmentId = seg,
                    X = x,
                    Weight = vaeWeights.GetRequiredWeight($"{prefix}.weight"),
                    Bias = vaeWeights.GetRequiredWeight($"{prefix}.bias"),
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2d(plan, in d), $"conv2d({prefix})");
            }

            void AddConvS2(int seg, int cIn, int cOut, int h, int w, IntPtr x, string prefix, IntPtr y)
            {
                MxConv2dDesc d = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn,
                    COut = cOut,
                    H = h,
                    W = w,
                    KSize = 3,
                    Pad = 0,
                    SegmentId = seg,
                    X = x,
                    Weight = vaeWeights.GetRequiredWeight($"{prefix}.weight"),
                    Bias = vaeWeights.GetRequiredWeight($"{prefix}.bias"),
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2dS2(plan, in d), $"conv2d_s2({prefix})");
            }

            void AddResidual(int seg, long count, IntPtr a, IntPtr b, IntPtr outBuf)
            {
                MxElemBinaryDesc d = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32,
                    SegmentId = seg,
                    Count = count,
                    A = a,
                    B = b,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "add_residual(Flux1AeEnc)");
            }

            void AddResnet(int seg, int cIn, int cOut, int h, int w, string prefix)
            {
                AddGn(seg, cIn, h, w, dCur, $"{prefix}.norm1", dTmp1, silu: true);
                AddConv(seg, cIn, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv1", dTmp2);
                AddGn(seg, cOut, h, w, dTmp2, $"{prefix}.norm2", dTmp1, silu: true);
                AddConv(seg, cOut, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv2", dTmp2);

                if (cIn != cOut)
                {
                    AddConv(seg, cIn, cOut, h, w, 1, 0, dCur, $"{prefix}.nin_shortcut", dShort);
                    AddResidual(seg, (long)cOut * h * w, dShort, dTmp2, dCur);
                }
                else
                {
                    AddResidual(seg, (long)cOut * h * w, dCur, dTmp2, dCur);
                }
            }

            // Segment 0: NHWC [0,1] -> NCHW [-1,1] + conv_in (3 -> 128)
            var inConv = new MxNchwToNhwcDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h0,
                W = w0,
                SegmentId = 0,
                XNchw = dImageIn,
                YNhwc = dTmp1,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddNhwcToNchw(plan, in inConv), "nhwc_to_nchw(Flux1AeEnc)");
            AddConv(0, 3, 128, h0, w0, 3, 1, dTmp1, "encoder.conv_in", dCur);

            // Segment 1: down.0 (128 @ h0,w0 -> downsample to h1,w1)
            AddResnet(1, 128, 128, h0, w0, "encoder.down.0.block.0");
            AddResnet(1, 128, 128, h0, w0, "encoder.down.0.block.1");
            AddConvS2(1, 128, 128, h0, w0, dCur, "encoder.down.0.downsample.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 2: down.1 (128 -> 256 @ h1,w1 -> downsample to h2,w2)
            AddResnet(2, 128, 256, h1, w1, "encoder.down.1.block.0");
            AddResnet(2, 256, 256, h1, w1, "encoder.down.1.block.1");
            AddConvS2(2, 256, 256, h1, w1, dCur, "encoder.down.1.downsample.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 3: down.2 (256 -> 512 @ h2,w2 -> downsample to h3,w3)
            AddResnet(3, 256, 512, h2, w2, "encoder.down.2.block.0");
            AddResnet(3, 512, 512, h2, w2, "encoder.down.2.block.1");
            AddConvS2(3, 512, 512, h2, w2, dCur, "encoder.down.2.downsample.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 4: down.3 (512 @ h3,w3, no downsample)
            AddResnet(4, 512, 512, h3, w3, "encoder.down.3.block.0");
            AddResnet(4, 512, 512, h3, w3, "encoder.down.3.block.1");

            // Segment 5: mid (block_1 -> attn_1 -> block_2)
            AddResnet(5, 512, 512, h3, w3, "encoder.mid.block_1");
            AddGn(5, 512, h3, w3, dCur, "encoder.mid.attn_1.norm", dTmp1, silu: false);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.q", dMidQ);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.k", dMidK);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.v", dMidV);
            MxVaeAttnDesc attnDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = 512,
                SpatialLen = h3 * w3,
                SegmentId = 5,
                Q = dMidQ,
                K = dMidK,
                V = dMidV,
                Out = dMidAttn,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "vae_attn(Flux1AeEnc)");
            AddConv(5, 512, 512, h3, w3, 1, 0, dMidAttn, "encoder.mid.attn_1.proj_out", dTmp2);
            AddResidual(5, 512L * h3 * w3, dCur, dTmp2, dCur);
            AddResnet(5, 512, 512, h3, w3, "encoder.mid.block_2");

            // Segment 6: norm_out + conv_out (512 -> 32: [mean(16), logvar(16)])
            AddGn(6, 512, h3, w3, dCur, "encoder.norm_out", dTmp1, silu: true);
            AddConv(6, 512, 32, h3, w3, 3, 1, dTmp1, "encoder.conv_out", dMomentsOut);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Flux1AeEnc)");
            MxPlanInfo info = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo(Flux1AeEnc)");

            return new Flux1AeEncoderPlan(ctx, plan, owned, dImageIn, dMomentsOut, info, imageHeight, imageWidth, scalingFactor, shiftFactor);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>
    /// Encodes <c>NHWC [ImageHeight, ImageWidth, 3]</c> FP32 sRGB <c>[0, 1]</c> into a scaled
    /// <c>NCHW [16, LatentHeight, LatentWidth]</c> FLUX.1 posterior-mean latent.
    /// </summary>
    public float[] Encode(ReadOnlySpan<float> imageNhwc)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expectedIn = ImageHeight * ImageWidth * 3;
        if (imageNhwc.Length != expectedIn)
        {
            throw new ArgumentException($"Expected {expectedIn} NHWC floats, got {imageNhwc.Length}.", nameof(imageNhwc));
        }

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dImageIn, imageNhwc), "H2D(Flux1AeEncImg)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Flux1AeEnc)");

        // Copy only the first 16 channels (posterior mean mu) out of the 32-channel [mu, logvar] output.
        int latentElems = 16 * LatentHeight * LatentWidth;
        float[] latent = new float[latentElems];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, latent, _dMomentsOut), "D2H(Flux1AeEncMu)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Flux1AeEnc)");

        for (int i = 0; i < latentElems; i++)
        {
            latent[i] = (latent[i] - _shiftFactor) * _scalingFactor;
        }
        return latent;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr b in _ownedBuffers) MxNativeMethods.BufFree(_ctx, b);
        _ownedBuffers.Clear();
    }
}
