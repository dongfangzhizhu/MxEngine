using System.Runtime.InteropServices;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Shared, high-performance TF32 Tensor Core CUDA Graph decoder for FLUX.1 AutoencoderKL (<c>ae.safetensors</c>).
/// Reused across Z-Image-V6, Z-Image-ControlNet, Z-Image-Nunchaku, and FLUX.1-compatible image pipelines.
/// Decodes <c>NCHW [16, H/8, W/8]</c> FP32 latents into <c>NHWC [H, W, 3]</c> FP32 sRGB <c>[0, 1]</c>.
/// </summary>
public sealed class Flux1AeDecoderPlan : IDisposable
{
    /// <summary>Standard FLUX.1 AE latent scaling factor.</summary>
    public const float DefaultScalingFactor = 0.3611f;

    /// <summary>Standard FLUX.1 AE latent shift factor.</summary>
    public const float DefaultShiftFactor = 0.1159f;

    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dLatentIn;
    private readonly IntPtr _dImageOut;
    private readonly float _scalingFactor;
    private readonly float _shiftFactor;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata.</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the input latent height (<c>ImageHeight / 8</c>).</summary>
    public int LatentHeight { get; }

    /// <summary>Gets the input latent width (<c>ImageWidth / 8</c>).</summary>
    public int LatentWidth { get; }

    /// <summary>Gets the output image height in pixels.</summary>
    public int ImageHeight => LatentHeight * 8;

    /// <summary>Gets the output image width in pixels.</summary>
    public int ImageWidth => LatentWidth * 8;

    private Flux1AeDecoderPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dLatentIn,
        IntPtr dImageOut,
        MxPlanInfo planInfo,
        int latentHeight,
        int latentWidth,
        float scalingFactor,
        float shiftFactor)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dLatentIn = dLatentIn;
        _dImageOut = dImageOut;
        PlanInfo = planInfo;
        LatentHeight = latentHeight;
        LatentWidth = latentWidth;
        _scalingFactor = scalingFactor;
        _shiftFactor = shiftFactor;
    }

    /// <summary>Compiles the full <c>ae.safetensors</c> FP32/TF32 decoder into a single CUDA Graph Plan.</summary>
    public static Flux1AeDecoderPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore vaeWeights,
        int latentHeight,
        int latentWidth,
        float scalingFactor = DefaultScalingFactor,
        float shiftFactor = DefaultShiftFactor,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(vaeWeights);
        if (latentHeight <= 0 || latentWidth <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latentHeight), "Latent dimensions must be > 0.");
        }
        if (!vaeWeights.HasWeight("decoder.mid.block_1.conv1.weight"))
        {
            throw new InvalidDataException("Expected FLUX.1 ae.safetensors decoder.* weights.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocF32(long elems)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)elems * sizeof(float), out IntPtr b), "BufAlloc(Flux1AE)");
            owned.Add(b);
            return b;
        }

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Flux1AE)");
        try
        {
            int h0 = latentHeight;
            int w0 = latentWidth;
            int h1 = h0 * 2;
            int w1 = w0 * 2;
            int h2 = h1 * 2;
            int w2 = w1 * 2;
            int h3 = h2 * 2;
            int w3 = w2 * 2;

            IntPtr dLatentIn = AllocF32(16L * h0 * w0);
            IntPtr dImageOut = AllocF32(3L * h3 * w3);

            // Peak spatial elements across decoder stages: max(512*h1*w1, 256*h2*w2, 256*h3*w3)
            long maxElems = Math.Max(Math.Max(512L * h1 * w1, 512L * h2 * w2), 256L * h3 * w3);
            IntPtr dCur = AllocF32(maxElems);
            IntPtr dTmp1 = AllocF32(maxElems);
            IntPtr dTmp2 = AllocF32(maxElems);
            IntPtr dShort = AllocF32(maxElems);

            long midElems = 512L * h0 * w0;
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
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "add_residual(Flux1AE)");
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

            void AddUpsample(int seg, int c, int h, int w, string convPrefix)
            {
                MxUpsample2xDesc us = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxUpsample2xDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = c,
                    H = h,
                    W = w,
                    SegmentId = seg,
                    X = dCur,
                    Y = dTmp1,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddUpsample2x(plan, in us), $"upsample2x({convPrefix})");
                AddConv(seg, c, c, h * 2, w * 2, 3, 1, dTmp1, convPrefix, dCur);
            }

            // Segment 0: conv_in (16 -> 512)
            AddConv(0, 16, 512, h0, w0, 3, 1, dLatentIn, "decoder.conv_in", dCur);

            // Segment 1: mid (block_1 -> attn_1 -> block_2)
            AddResnet(1, 512, 512, h0, w0, "decoder.mid.block_1");
            AddGn(1, 512, h0, w0, dCur, "decoder.mid.attn_1.norm", dTmp1, silu: false);
            AddConv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.q", dMidQ);
            AddConv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.k", dMidK);
            AddConv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.v", dMidV);
            MxVaeAttnDesc attnDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = 512,
                SpatialLen = h0 * w0,
                SegmentId = 1,
                Q = dMidQ,
                K = dMidK,
                V = dMidV,
                Out = dMidAttn,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "vae_attn(Flux1AE)");
            AddConv(1, 512, 512, h0, w0, 1, 0, dMidAttn, "decoder.mid.attn_1.proj_out", dTmp2);
            AddResidual(1, 512L * h0 * w0, dCur, dTmp2, dCur);
            AddResnet(1, 512, 512, h0, w0, "decoder.mid.block_2");

            // Segment 2: up.3 (512 -> 512, upsample h0 -> h1)
            AddResnet(2, 512, 512, h0, w0, "decoder.up.3.block.0");
            AddResnet(2, 512, 512, h0, w0, "decoder.up.3.block.1");
            AddResnet(2, 512, 512, h0, w0, "decoder.up.3.block.2");
            AddUpsample(2, 512, h0, w0, "decoder.up.3.upsample.conv");

            // Segment 3: up.2 (512 -> 512, upsample h1 -> h2)
            AddResnet(3, 512, 512, h1, w1, "decoder.up.2.block.0");
            AddResnet(3, 512, 512, h1, w1, "decoder.up.2.block.1");
            AddResnet(3, 512, 512, h1, w1, "decoder.up.2.block.2");
            AddUpsample(3, 512, h1, w1, "decoder.up.2.upsample.conv");

            // Segment 4: up.1 (512 -> 256, upsample h2 -> h3)
            AddResnet(4, 512, 256, h2, w2, "decoder.up.1.block.0");
            AddResnet(4, 256, 256, h2, w2, "decoder.up.1.block.1");
            AddResnet(4, 256, 256, h2, w2, "decoder.up.1.block.2");
            AddUpsample(4, 256, h2, w2, "decoder.up.1.upsample.conv");

            // Segment 5: up.0 (256 -> 128, no upsample)
            AddResnet(5, 256, 128, h3, w3, "decoder.up.0.block.0");
            AddResnet(5, 128, 128, h3, w3, "decoder.up.0.block.1");
            AddResnet(5, 128, 128, h3, w3, "decoder.up.0.block.2");

            // Segment 6: norm_out + conv_out (128 -> 3) + NCHW -> NHWC [0, 1]
            AddGn(6, 128, h3, w3, dCur, "decoder.norm_out", dTmp1, silu: true);
            AddConv(6, 128, 3, h3, w3, 3, 1, dTmp1, "decoder.conv_out", dTmp2);
            MxNchwToNhwcDesc outDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h3,
                W = w3,
                SegmentId = 6,
                XNchw = dTmp2,
                YNhwc = dImageOut,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddNchwToNhwc(plan, in outDesc), "nchw_to_nhwc(Flux1AE)");

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Flux1AE)");
            MxPlanInfo info = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo(Flux1AE)");

            return new Flux1AeDecoderPlan(ctx, plan, owned, dLatentIn, dImageOut, info, latentHeight, latentWidth, scalingFactor, shiftFactor);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Decodes <c>NCHW [16, LatentHeight, LatentWidth]</c> latent into <c>NHWC [ImageHeight, ImageWidth, 3]</c> FP32 sRGB <c>[0, 1]</c>.</summary>
    public float[] Decode(ReadOnlySpan<float> latentNchw)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = 16 * LatentHeight * LatentWidth;
        if (latentNchw.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} latent floats, got {latentNchw.Length}.", nameof(latentNchw));
        }

        float[] scaled = new float[expected];
        float invScale = 1.0f / _scalingFactor;
        for (int i = 0; i < expected; i++)
        {
            scaled[i] = latentNchw[i] * invScale + _shiftFactor;
        }

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _dLatentIn, scaled), "H2D(Flux1AeLatent)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Flux1AE)");
        float[] image = new float[ImageHeight * ImageWidth * 3];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, image, _dImageOut), "D2H(Flux1AeImage)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Flux1AE)");
        return image;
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
