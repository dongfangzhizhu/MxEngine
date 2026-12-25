using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Standalone, reusable FLUX.2 Small VAE Decoder unit (AGENTS.md A-40, A-15, V-08).
/// Decodes 128-channel 2x2-patchified latents <c>[H*W, 128]</c> into <c>NHWC [16*H, 16*W, 3]</c> FP32 sRGB <c>[0, 1]</c>.
/// </summary>
public sealed class Flux2VaeDecoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dLatentIn;
    private readonly IntPtr _dImageOut;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata.</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the output image height in pixels (<c>16 * latentHeight</c>).</summary>
    public int ImageHeight { get; }

    /// <summary>Gets the output image width in pixels (<c>16 * latentWidth</c>).</summary>
    public int ImageWidth { get; }

    /// <summary>Gets the input patchified latent height.</summary>
    public int LatentHeight { get; }

    /// <summary>Gets the input patchified latent width.</summary>
    public int LatentWidth { get; }

    private Flux2VaeDecoderPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dLatentIn,
        IntPtr dImageOut,
        MxPlanInfo planInfo,
        int latentHeight,
        int latentWidth)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dLatentIn = dLatentIn;
        _dImageOut = dImageOut;
        PlanInfo = planInfo;
        LatentHeight = latentHeight;
        LatentWidth = latentWidth;
        ImageHeight = latentHeight * 16;
        ImageWidth = latentWidth * 16;
    }

    /// <summary>
    /// Compiles the full <c>flux2-vae_small.safetensors</c> FP32 decoder into a single CUDA Graph Plan.
    /// </summary>
    public static Flux2VaeDecoderPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore vaeWeights,
        int latentHeight,
        int latentWidth,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(vaeWeights);
        if (latentHeight <= 0 || latentWidth <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latentHeight), "Latent dimensions must be > 0.");
        }

        // Verify flux2-vae_small key layout (diffusers naming: decoder.mid_block / decoder.up_blocks)
        if (!vaeWeights.Header.Tensors.ContainsKey("decoder.mid_block.resnets.0.conv1.weight"))
        {
            throw new InvalidDataException("Expected diffusers-format flux2-vae_small.safetensors weights.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocF32(long elems)
        {
            Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)elems * sizeof(float), out IntPtr b), "BufAlloc(VAE)");
            owned.Add(b);
            return b;
        }

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(VAE)");
        try
        {
            int h0 = latentHeight * 2;  // 2x unpatchify
            int w0 = latentWidth * 2;
            int h1 = h0 * 2;            // up_blocks.0
            int w1 = w0 * 2;
            int h2 = h1 * 2;            // up_blocks.1
            int w2 = w1 * 2;
            int h3 = h2 * 2;            // up_blocks.2 (16x latent = final image)
            int w3 = w2 * 2;

            IntPtr dLatentIn = AllocF32((long)latentHeight * latentWidth * 128);
            IntPtr dImageOut = AllocF32((long)h3 * w3 * 3);

            // Ping-pong activation buffers sized to peak spatial tensor:
            // Max elements across decoder stages: max(384*h2*w2, 192*h3*w3, 96*h3*w3)
            long maxElems = Math.Max(384L * h2 * w2, 192L * h3 * w3);
            IntPtr dCur = AllocF32(maxElems);
            IntPtr dTmp1 = AllocF32(maxElems);
            IntPtr dTmp2 = AllocF32(maxElems);
            IntPtr dShort = AllocF32(maxElems);

            // Mid-block attention scratch [384, h0*w0]
            long midElems = 384L * h0 * w0;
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
                Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "PlanAddAddResidual(VAE)");
            }

            void AddResnet(int seg, int cIn, int cOut, int h, int w, string prefix)
            {
                AddGn(seg, cIn, h, w, dCur, $"{prefix}.norm1", dTmp1, silu: true);
                AddConv(seg, cIn, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv1", dTmp2);
                AddGn(seg, cOut, h, w, dTmp2, $"{prefix}.norm2", dTmp1, silu: true);
                AddConv(seg, cOut, cOut, h, w, 3, 1, dTmp1, $"{prefix}.conv2", dTmp2);

                if (cIn != cOut)
                {
                    AddConv(seg, cIn, cOut, h, w, 1, 0, dCur, $"{prefix}.conv_shortcut", dShort);
                    AddResidual(seg, (long)cOut * h * w, dShort, dTmp2, dCur);
                }
                else
                {
                    AddResidual(seg, (long)cOut * h * w, dCur, dTmp2, dCur);
                }
            }

            // === Segment 0: BN denorm + 2x2 unpatchify + post_quant_conv + conv_in ===
            MxVaeUnpatchDesc upDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeUnpatchDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = latentHeight,
                W = latentWidth,
                LayoutTokens = 1,
                SegmentId = 0,
                BnEps = 1e-4f,
                X = dLatentIn,
                BnMean = vaeWeights.GetRequiredWeight("bn.running_mean"),
                BnVar = vaeWeights.GetRequiredWeight("bn.running_var"),
                OutNchw = dTmp1,
            };
            Check(MxNativeMethods.PlanAddVaeUnpatchify(plan, in upDesc), "PlanAddVaeUnpatchify");
            AddConv(0, 32, 32, h0, w0, 1, 0, dTmp1, "post_quant_conv", dTmp2);
            AddConv(0, 32, 384, h0, w0, 3, 1, dTmp2, "decoder.conv_in", dCur);

            // === Segment 1: mid_block (resnet0 -> attn0 -> resnet1) ===
            AddResnet(1, 384, 384, h0, w0, "decoder.mid_block.resnets.0");

            // Mid-block spatial self-attention (1x1 convs = linear on [384, h0*w0])
            AddGn(1, 384, h0, w0, dCur, "decoder.mid_block.attentions.0.group_norm", dTmp1, silu: false);
            AddConv(1, 384, 384, h0, w0, 1, 0, dTmp1, "decoder.mid_block.attentions.0.to_q", dMidQ);
            AddConv(1, 384, 384, h0, w0, 1, 0, dTmp1, "decoder.mid_block.attentions.0.to_k", dMidK);
            AddConv(1, 384, 384, h0, w0, 1, 0, dTmp1, "decoder.mid_block.attentions.0.to_v", dMidV);
            MxVaeAttnDesc attnDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = 384,
                SpatialLen = h0 * w0,
                SegmentId = 1,
                Q = dMidQ,
                K = dMidK,
                V = dMidV,
                Out = dMidAttn,
            };
            Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "PlanAddVaeAttn");
            AddConv(1, 384, 384, h0, w0, 1, 0, dMidAttn, "decoder.mid_block.attentions.0.to_out.0", dTmp2);
            AddResidual(1, 384L * h0 * w0, dCur, dTmp2, dCur);

            AddResnet(1, 384, 384, h0, w0, "decoder.mid_block.resnets.1");

            // === Segment 2..5: up_blocks.0..3 ===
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
                Check(MxNativeMethods.PlanAddUpsample2x(plan, in us), "PlanAddUpsample2x");
                AddConv(seg, c, c, h * 2, w * 2, 3, 1, dTmp1, convPrefix, dCur);
            }

            // up_blocks.0: 384 -> 384, upsample h0 -> h1
            AddResnet(2, 384, 384, h0, w0, "decoder.up_blocks.0.resnets.0");
            AddResnet(2, 384, 384, h0, w0, "decoder.up_blocks.0.resnets.1");
            AddResnet(2, 384, 384, h0, w0, "decoder.up_blocks.0.resnets.2");
            AddUpsample(2, 384, h0, w0, "decoder.up_blocks.0.upsamplers.0.conv");

            // up_blocks.1: 384 -> 384, upsample h1 -> h2
            AddResnet(3, 384, 384, h1, w1, "decoder.up_blocks.1.resnets.0");
            AddResnet(3, 384, 384, h1, w1, "decoder.up_blocks.1.resnets.1");
            AddResnet(3, 384, 384, h1, w1, "decoder.up_blocks.1.resnets.2");
            AddUpsample(3, 384, h1, w1, "decoder.up_blocks.1.upsamplers.0.conv");

            // up_blocks.2: 384 -> 192, upsample h2 -> h3
            AddResnet(4, 384, 192, h2, w2, "decoder.up_blocks.2.resnets.0");
            AddResnet(4, 192, 192, h2, w2, "decoder.up_blocks.2.resnets.1");
            AddResnet(4, 192, 192, h2, w2, "decoder.up_blocks.2.resnets.2");
            AddUpsample(4, 192, h2, w2, "decoder.up_blocks.2.upsamplers.0.conv");

            // up_blocks.3: 192 -> 96 (no upsample)
            AddResnet(5, 192, 96, h3, w3, "decoder.up_blocks.3.resnets.0");
            AddResnet(5, 96, 96, h3, w3, "decoder.up_blocks.3.resnets.1");
            AddResnet(5, 96, 96, h3, w3, "decoder.up_blocks.3.resnets.2");

            // === Segment 6: conv_norm_out + SiLU + conv_out + NCHW->NHWC RGB [0, 1] (A-15) ===
            AddGn(6, 96, h3, w3, dCur, "decoder.conv_norm_out", dTmp1, silu: true);
            AddConv(6, 96, 3, h3, w3, 3, 1, dTmp1, "decoder.conv_out", dTmp2);
            MxNchwToNhwcDesc rgbDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h3,
                W = w3,
                SegmentId = 6,
                XNchw = dTmp2,
                YNhwc = dImageOut,
            };
            Check(MxNativeMethods.PlanAddNchwToNhwc(plan, in rgbDesc), "PlanAddNchwToNhwc");

            Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(VAE)");
            MxPlanInfo info = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo(VAE)");

            return new Flux2VaeDecoderPlan(ctx, plan, owned, dLatentIn, dImageOut, info, latentHeight, latentWidth);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) _ = MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Decodes a <c>[latentHeight * latentWidth * 128]</c> FP32 latent into NHWC <c>[0, 1]</c> sRGB floats.</summary>
    public float[] Decode(ReadOnlySpan<float> latentTokensF32)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = LatentHeight * LatentWidth * 128;
        if (latentTokensF32.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} latent elements, got {latentTokensF32.Length}.", nameof(latentTokensF32));
        }

        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dLatentIn, latentTokensF32), "H2D VAE latent");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(VAE)");

        float[] imageNhwc = new float[ImageHeight * ImageWidth * 3];
        Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, imageNhwc, _dImageOut), "D2H VAE image");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(VAE)");
        return imageNhwc;
    }

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"{op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        for (int i = _ownedBuffers.Count - 1; i >= 0; i--)
        {
            _ = MxNativeMethods.BufFree(_ctx, _ownedBuffers[i]);
        }
        _ownedBuffers.Clear();
    }
}
