using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Standalone, reusable FLUX.2 Small VAE Encoder Plan (AGENTS.md A-40, A-15, V-08, V-12).
/// Encodes <c>NHWC [16*lh, 16*lw, 3]</c> FP32 sRGB <c>[0, 1]</c> images into 128-channel 2x2-patchified
/// BN-normalized latents <c>[lh*lw, 128]</c> inside a single TF32 Tensor Core CUDA Graph.
/// </summary>
public sealed class Flux2VaeEncoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dImageIn;
    private readonly IntPtr _dLatentOut;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata.</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the input image height in pixels.</summary>
    public int ImageHeight { get; }

    /// <summary>Gets the input image width in pixels.</summary>
    public int ImageWidth { get; }

    /// <summary>Gets the output patchified latent height (<c>ImageHeight / 16</c>).</summary>
    public int LatentHeight { get; }

    /// <summary>Gets the output patchified latent width (<c>ImageWidth / 16</c>).</summary>
    public int LatentWidth { get; }

    private Flux2VaeEncoderPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dImageIn,
        IntPtr dLatentOut,
        MxPlanInfo planInfo,
        int imageHeight,
        int imageWidth)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dImageIn = dImageIn;
        _dLatentOut = dLatentOut;
        PlanInfo = planInfo;
        ImageHeight = imageHeight;
        ImageWidth = imageWidth;
        LatentHeight = imageHeight / 16;
        LatentWidth = imageWidth / 16;
    }

    /// <summary>
    /// Compiles the full <c>flux2-vae_small.safetensors</c> encoder into a single CUDA Graph Plan.
    /// </summary>
    public static Flux2VaeEncoderPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore vaeWeights,
        int imageHeight,
        int imageWidth,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(vaeWeights);
        if (imageHeight <= 0 || imageWidth <= 0 || (imageHeight % 16) != 0 || (imageWidth % 16) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(imageHeight), "Image dimensions must be positive multiples of 16.");
        }

        if (!vaeWeights.Header.Tensors.ContainsKey("encoder.conv_in.weight"))
        {
            throw new InvalidDataException("Expected diffusers-format flux2-vae_small.safetensors encoder weights.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocF32(long count)
        {
            Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)count * sizeof(float), out IntPtr b), "BufAlloc(VAE Enc)");
            owned.Add(b);
            return b;
        }

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(VAE Enc)");
        try
        {
            int h0 = imageHeight;
            int w0 = imageWidth;
            int h1 = h0 / 2;
            int w1 = w0 / 2;
            int h2 = h1 / 2;
            int w2 = w1 / 2;
            int h3 = h2 / 2; // = 2 * lh
            int w3 = w2 / 2; // = 2 * lw
            int lh = imageHeight / 16;
            int lw = imageWidth / 16;

            IntPtr dImageIn = AllocF32((long)h0 * w0 * 3);
            IntPtr dLatentOut = AllocF32((long)lh * lw * 128);

            // Max spatial activation elements: max(128*h0*w0, 256*h1*w1, 512*h2*w2)
            long maxElems = Math.Max(128L * h0 * w0, Math.Max(256L * h1 * w1, 512L * h2 * w2));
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
                Check(MxNativeMethods.PlanAddGroupNorm(plan, in d), "PlanAddGroupNorm");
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
                Check(MxNativeMethods.PlanAddConv2d(plan, in d), "PlanAddConv2d");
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
                Check(MxNativeMethods.PlanAddConv2dS2(plan, in d), "PlanAddConv2dS2");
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
                Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "PlanAddAddResidual(VAE Enc)");
            }

            void AddResnet(int seg, string prefix, int cIn, int cOut, int h, int w, bool hasShortcut)
            {
                AddGn(seg, cIn, h, w, dCur, $"{prefix}.norm1", dTmp1, silu: true);
                AddConv(seg, cIn, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv1", dTmp2);
                AddGn(seg, cOut, h, w, dTmp2, $"{prefix}.norm2", dTmp1, silu: true);
                AddConv(seg, cOut, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv2", dTmp2);
                if (hasShortcut)
                {
                    AddConv(seg, cIn, cOut, h, w, 1, 0, dCur, $"{prefix}.conv_shortcut", dShort);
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
            Check(MxNativeMethods.PlanAddNhwcToNchw(plan, in inConv), "PlanAddNhwcToNchw");
            AddConv(0, 3, 128, h0, w0, 3, 1, dTmp1, "encoder.conv_in", dCur);

            // Segment 1: down_blocks.0 (128 @ h0,w0 -> downsample to h1,w1)
            AddResnet(1, "encoder.down_blocks.0.resnets.0", 128, 128, h0, w0, hasShortcut: false);
            AddResnet(1, "encoder.down_blocks.0.resnets.1", 128, 128, h0, w0, hasShortcut: false);
            AddConvS2(1, 128, 128, h0, w0, dCur, "encoder.down_blocks.0.downsamplers.0.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 2: down_blocks.1 (128 -> 256 @ h1,w1 -> downsample to h2,w2)
            AddResnet(2, "encoder.down_blocks.1.resnets.0", 128, 256, h1, w1, hasShortcut: true);
            AddResnet(2, "encoder.down_blocks.1.resnets.1", 256, 256, h1, w1, hasShortcut: false);
            AddConvS2(2, 256, 256, h1, w1, dCur, "encoder.down_blocks.1.downsamplers.0.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 3: down_blocks.2 (256 -> 512 @ h2,w2 -> downsample to h3,w3)
            AddResnet(3, "encoder.down_blocks.2.resnets.0", 256, 512, h2, w2, hasShortcut: true);
            AddResnet(3, "encoder.down_blocks.2.resnets.1", 512, 512, h2, w2, hasShortcut: false);
            AddConvS2(3, 512, 512, h2, w2, dCur, "encoder.down_blocks.2.downsamplers.0.conv", dTmp1);
            (dCur, dTmp1) = (dTmp1, dCur);

            // Segment 4: down_blocks.3 (512 @ h3,w3, no downsampler)
            AddResnet(4, "encoder.down_blocks.3.resnets.0", 512, 512, h3, w3, hasShortcut: false);
            AddResnet(4, "encoder.down_blocks.3.resnets.1", 512, 512, h3, w3, hasShortcut: false);

            // Segment 5: mid_block (resnet.0 -> spatial attn -> resnet.1) @ 512, h3, w3
            AddResnet(5, "encoder.mid_block.resnets.0", 512, 512, h3, w3, hasShortcut: false);
            AddGn(5, 512, h3, w3, dCur, "encoder.mid_block.attentions.0.group_norm", dTmp1, silu: false);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid_block.attentions.0.to_q", dMidQ);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid_block.attentions.0.to_k", dMidK);
            AddConv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid_block.attentions.0.to_v", dMidV);
            var attnDesc = new MxVaeAttnDesc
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
            Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "PlanAddVaeAttn(Enc)");
            AddConv(5, 512, 512, h3, w3, 1, 0, dMidAttn, "encoder.mid_block.attentions.0.to_out.0", dTmp2);
            AddResidual(5, 512L * h3 * w3, dCur, dTmp2, dCur);
            AddResnet(5, "encoder.mid_block.resnets.1", 512, 512, h3, w3, hasShortcut: false);

            // Segment 6: conv_norm_out + conv_out (512 -> 64) + quant_conv (64 -> 64) + 2x2 patchify & BN norm
            AddGn(6, 512, h3, w3, dCur, "encoder.conv_norm_out", dTmp1, silu: true);
            AddConv(6, 512, 64, h3, w3, 3, 1, dTmp1, "encoder.conv_out", dTmp2);
            AddConv(6, 64, 64, h3, w3, 1, 0, dTmp2, "quant_conv", dCur);

            var patchDesc = new MxVaeUnpatchDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeUnpatchDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = lh,
                W = lw,
                LayoutTokens = 1,
                SegmentId = 6,
                BnEps = 1e-4f,
                X = dCur,
                BnMean = vaeWeights.GetRequiredWeight("bn.running_mean"),
                BnVar = vaeWeights.GetRequiredWeight("bn.running_var"),
                OutNchw = dLatentOut,
            };
            Check(MxNativeMethods.PlanAddVaePatchify(plan, in patchDesc), "PlanAddVaePatchify");

            Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(VAE Enc)");
            var info = new MxPlanInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo(VAE Enc)");

            return new Flux2VaeEncoderPlan(ctx, plan, owned, dImageIn, dLatentOut, info, imageHeight, imageWidth);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) _ = MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Encodes an <c>NHWC [ImageHeight, ImageWidth, 3]</c> FP32 [0,1] image into a <c>[LatentHeight*LatentWidth, 128]</c> latent.</summary>
    public float[] Encode(ReadOnlySpan<float> imageNhwc)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expectedIn = ImageHeight * ImageWidth * 3;
        if (imageNhwc.Length != expectedIn)
        {
            throw new ArgumentException($"Expected {expectedIn} NHWC floats, got {imageNhwc.Length}.", nameof(imageNhwc));
        }

        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dImageIn, imageNhwc), "H2D image");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(VAE Enc)");

        float[] latent = new float[LatentHeight * LatentWidth * 128];
        Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, latent, _dLatentOut), "D2H latent");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(VAE Enc)");
        return latent;
    }

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Flux2VaeEncoderPlan {op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr b in _ownedBuffers) _ = MxNativeMethods.BufFree(_ctx, b);
        _ownedBuffers.Clear();
    }
}
