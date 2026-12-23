using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.QwenImage;

/// <summary>
/// GPU TF32 Tensor Core CUDA Graph decoder for <c>qwen_image_2.1_vae_bf16.safetensors</c>
/// (64-channel 16x-downsampled RGBA/RGB image VAE: <c>1152 → 1152 → 576 → 288 → 144 → 4</c>).
/// Converts BF16 SafeTensors decoder weights to FP32 on load so all spatial convolutions run on TF32 Tensor Cores.
/// </summary>
public sealed class QwenImage21VaeDecoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dLatentIn;
    private readonly IntPtr _dRgbaOut;
    private bool _disposed;

    /// <summary>Gets input latent height (<c>ImageHeight / 16</c>).</summary>
    public int LatentHeight { get; }
    /// <summary>Gets input latent width (<c>ImageWidth / 16</c>).</summary>
    public int LatentWidth { get; }
    /// <summary>Gets output image height in pixels.</summary>
    public int ImageHeight => LatentHeight * 16;
    /// <summary>Gets output image width in pixels.</summary>
    public int ImageWidth => LatentWidth * 16;

    private QwenImage21VaeDecoderPlan(
        MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> ownedBuffers,
        IntPtr dLatentIn, IntPtr dRgbaOut, int latentHeight, int latentWidth)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dLatentIn = dLatentIn;
        _dRgbaOut = dRgbaOut;
        LatentHeight = latentHeight;
        LatentWidth = latentWidth;
    }

    /// <summary>Loads <c>qwen_image_2.1_vae_bf16.safetensors</c> decoder weights (BF16→FP32) and compiles a CUDA Graph Plan.</summary>
    public static QwenImage21VaeDecoderPlan LoadAndCompile(
        MxContextHandle ctx,
        string vaePath,
        int latentHeight,
        int latentWidth,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(vaePath);
        if (latentHeight <= 0 || latentWidth <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latentHeight), "Latent dimensions must be > 0.");
        }

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(vaePath);
        var owned = new List<IntPtr>();
        var weightsF32 = new Dictionary<string, IntPtr>(StringComparer.Ordinal);

        using FileStream fs = File.OpenRead(vaePath);
        foreach ((string name, SafeTensorEntry info) in header.Tensors)
        {
            if (!name.StartsWith("decoder.", StringComparison.Ordinal) &&
                name != "conv2.weight" && name != "conv2.bias")
            {
                continue;
            }
            if (name.Contains("time_conv", StringComparison.Ordinal)) continue;

            byte[] raw = new byte[info.ByteLength];
            fs.Position = header.DataBaseOffset + info.DataOffsetStart;
            fs.ReadExactly(raw);

            float[] f32;
            if (string.Equals(info.DType, "BF16", StringComparison.OrdinalIgnoreCase))
            {
                int count = (int)(info.ByteLength / 2);
                f32 = new float[count];
                for (int i = 0; i < count; i++)
                {
                    ushort bits = (ushort)(raw[2 * i] | (raw[2 * i + 1] << 8));
                    f32[i] = ConvRotPlanOps.Bf16ToFloat(bits);
                }
            }
            else if (string.Equals(info.DType, "F32", StringComparison.OrdinalIgnoreCase))
            {
                f32 = new float[info.ByteLength / 4];
                Buffer.BlockCopy(raw, 0, f32, 0, raw.Length);
            }
            else
            {
                continue;
            }

            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)f32.Length * sizeof(float), out IntPtr buf), $"BufAlloc({name})");
            owned.Add(buf);
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, buf, f32), $"H2D({name})");
            weightsF32[name] = buf;
        }

        IntPtr AllocF32(long elems)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float), out IntPtr b), "BufAlloc(QwenVae)");
            owned.Add(b);
            return b;
        }

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Qwen21VAE)");
        try
        {
            int h0 = latentHeight, w0 = latentWidth;
            int h1 = h0 * 2, w1 = w0 * 2;
            int h2 = h1 * 2, w2 = w1 * 2;
            int h3 = h2 * 2, w3 = w2 * 2;
            int h4 = h3 * 2, w4 = w3 * 2;

            IntPtr dLatentIn = AllocF32(64L * h0 * w0);
            IntPtr dRgbaOut = AllocF32(4L * h4 * w4);

            // Peak spatial elements across stages: max(1152*h2*w2, 576*h3*w3, 288*h4*w4)
            long maxElems = Math.Max(Math.Max(1152L * h2 * w2, 576L * h3 * w3), 288L * h4 * w4);
            IntPtr dCur = AllocF32(maxElems);
            IntPtr dTmp1 = AllocF32(maxElems);
            IntPtr dTmp2 = AllocF32(maxElems);
            IntPtr dShort = AllocF32(maxElems);
            IntPtr dStageSkip = AllocF32(maxElems);

            IntPtr dZeroBias = AllocF32(1152);
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, dZeroBias, new float[1152]), "H2D(ZeroBias)");

            void AddConv(int seg, int cIn, int cOut, int h, int w, int k, int pad, IntPtr x, string prefix, IntPtr y)
            {
                var d = new MxConv2dDesc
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
                    Weight = weightsF32[$"{prefix}.weight"],
                    Bias = weightsF32.TryGetValue($"{prefix}.bias", out IntPtr b) ? b : dZeroBias,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2d(plan, in d), $"qvae.conv({prefix})");
            }

            void AddNorm(int seg, int c, int h, int w, IntPtr x, string gammaKey, IntPtr y, bool silu)
            {
                // Qwen-Image 2.1 / Wan 2.1 VAE uses channel-wise spatial RMS_norm (num_groups = 0).
                var d = new MxGroupNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxGroupNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = c,
                    H = h,
                    W = w,
                    NumGroups = 0,
                    ApplySilu = silu ? 1 : 0,
                    SegmentId = seg,
                    Eps = 1e-12f,
                    X = x,
                    Weight = weightsF32[gammaKey],
                    Bias = dZeroBias,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddGroupNorm(plan, in d), $"qvae.rmsnorm({gammaKey})");
            }

            void AddRes(int seg, long count, IntPtr a, IntPtr b, IntPtr dst)
            {
                var d = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32,
                    SegmentId = seg,
                    Count = count,
                    A = a,
                    B = b,
                    Out = dst,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "qvae.res");
            }

            void AddResBlock(int seg, int cIn, int cOut, int h, int w, string prefix)
            {
                AddNorm(seg, cIn, h, w, dCur, $"{prefix}.residual.0.gamma", dTmp1, silu: true);
                AddConv(seg, cIn, cOut, h, w, 3, 1, dTmp1, $"{prefix}.residual.2", dTmp2);
                AddNorm(seg, cOut, h, w, dTmp2, $"{prefix}.residual.3.gamma", dTmp1, silu: true);
                AddConv(seg, cOut, cOut, h, w, 3, 1, dTmp1, $"{prefix}.residual.6", dTmp2);
                if (cIn != cOut)
                {
                    AddConv(seg, cIn, cOut, h, w, 1, 0, dCur, $"{prefix}.shortcut", dShort);
                    AddRes(seg, (long)cOut * h * w, dShort, dTmp2, dCur);
                }
                else
                {
                    AddRes(seg, (long)cOut * h * w, dCur, dTmp2, dCur);
                }
            }

            void AddUpsample(int seg, int c, int h, int w, string resamplePrefix)
            {
                var us = new MxUpsample2xDesc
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
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddUpsample2x(plan, in us), $"qvae.up({resamplePrefix})");
                AddConv(seg, c, c, h * 2, w * 2, 3, 1, dTmp1, resamplePrefix, dCur);
            }

            // Segment 0: conv2 (64->64 1x1) + decoder.conv1 (64->1152 3x3) + middle blocks (ResBlock + SelfAttn + ResBlock)
            AddConv(0, 64, 64, h0, w0, 1, 0, dLatentIn, "conv2", dTmp1);
            AddConv(0, 64, 1152, h0, w0, 3, 1, dTmp1, "decoder.conv1", dCur);
            AddResBlock(0, 1152, 1152, h0, w0, "decoder.middle.0");
            if (weightsF32.ContainsKey("decoder.middle.1.to_qkv.weight"))
            {
                int midC = 1152, midHw = h0 * w0;
                IntPtr dQkv = AllocF32(3L * midC * midHw);
                AddNorm(0, midC, h0, w0, dCur, "decoder.middle.1.norm.gamma", dTmp1, silu: false);
                AddConv(0, midC, 3 * midC, h0, w0, 1, 0, dTmp1, "decoder.middle.1.to_qkv", dQkv);
                ulong strideBytes = (ulong)midC * (ulong)midHw * sizeof(float);
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, 0, strideBytes, out IntPtr dQ), "BufSlice(qvae.mid.q)");
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, strideBytes, strideBytes, out IntPtr dK), "BufSlice(qvae.mid.k)");
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, 2 * strideBytes, strideBytes, out IntPtr dV), "BufSlice(qvae.mid.v)");
                owned.Add(dQ); owned.Add(dK); owned.Add(dV);
                var attnDesc = new MxVaeAttnDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = midC,
                    SpatialLen = midHw,
                    SegmentId = 0,
                    Q = dQ,
                    K = dK,
                    V = dV,
                    Out = dTmp2,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "qvae.mid_attn");
                AddConv(0, midC, midC, h0, w0, 1, 0, dTmp2, "decoder.middle.1.proj", dTmp1);
                AddRes(0, (long)midC * midHw, dCur, dTmp1, dCur);
            }
            AddResBlock(0, 1152, 1152, h0, w0, "decoder.middle.2");

            void AddDupUpShortcut(int seg, int cIn, int cOut, int hIn, int wIn, int fs, int ft)
            {
                var d = new MxVaeResShortcutDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxVaeResShortcutDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Mode = 1, CIn = cIn, COut = cOut, HIn = hIn, WIn = wIn, FactorS = fs, FactorT = ft, SegmentId = seg,
                    X = dCur, Y = dStageSkip,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeResShortcut(plan, in d), $"qvae.dupup({cIn}->{cOut})");
            }

            // Stage 0 (is_residual=true): 1152 -> 1152, upsample h0->h1 (fs=2, ft=2)
            AddDupUpShortcut(1, 1152, 1152, h0, w0, fs: 2, ft: 2);
            AddResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.0");
            AddResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.1");
            AddResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.2");
            AddUpsample(1, 1152, h0, w0, "decoder.upsamples.0.upsamples.3.resample.1");
            AddRes(1, (long)1152 * h1 * w1, dCur, dStageSkip, dCur);

            // Stage 1 (is_residual=true): 1152 -> 1152, upsample h1->h2 (fs=2, ft=2)
            AddDupUpShortcut(2, 1152, 1152, h1, w1, fs: 2, ft: 2);
            AddResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.0");
            AddResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.1");
            AddResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.2");
            AddUpsample(2, 1152, h1, w1, "decoder.upsamples.1.upsamples.3.resample.1");
            AddRes(2, (long)1152 * h2 * w2, dCur, dStageSkip, dCur);

            // Stage 2 (is_residual=true): 1152 -> 576, upsample h2->h3 (fs=2, ft=2)
            AddDupUpShortcut(3, 1152, 576, h2, w2, fs: 2, ft: 2);
            AddResBlock(3, 1152, 576, h2, w2, "decoder.upsamples.2.upsamples.0");
            AddResBlock(3, 576, 576, h2, w2, "decoder.upsamples.2.upsamples.1");
            AddResBlock(3, 576, 576, h2, w2, "decoder.upsamples.2.upsamples.2");
            AddUpsample(3, 576, h2, w2, "decoder.upsamples.2.upsamples.3.resample.1");
            AddRes(3, (long)576 * h3 * w3, dCur, dStageSkip, dCur);

            // Stage 3 (is_residual=true): 576 -> 288, upsample h3->h4 (fs=2, ft=1)
            AddDupUpShortcut(4, 576, 288, h3, w3, fs: 2, ft: 1);
            AddResBlock(4, 576, 288, h3, w3, "decoder.upsamples.3.upsamples.0");
            AddResBlock(4, 288, 288, h3, w3, "decoder.upsamples.3.upsamples.1");
            AddResBlock(4, 288, 288, h3, w3, "decoder.upsamples.3.upsamples.2");
            AddUpsample(4, 288, h3, w3, "decoder.upsamples.3.upsamples.3.resample.1");
            AddRes(4, (long)288 * h4 * w4, dCur, dStageSkip, dCur);

            // Stage 4: 288->144 + head (144->4 RGBA)
            AddResBlock(5, 288, 144, h4, w4, "decoder.upsamples.4.upsamples.0");
            AddResBlock(5, 144, 144, h4, w4, "decoder.upsamples.4.upsamples.1");
            AddResBlock(5, 144, 144, h4, w4, "decoder.upsamples.4.upsamples.2");
            AddNorm(5, 144, h4, w4, dCur, "decoder.head.0.gamma", dTmp1, silu: true);
            AddConv(5, 144, 4, h4, w4, 3, 1, dTmp1, "decoder.head.2", dRgbaOut);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Qwen21VAE)");
            return new QwenImage21VaeDecoderPlan(ctx, plan, owned, dLatentIn, dRgbaOut, latentHeight, latentWidth);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Decodes NCHW <c>[64, H/16, W/16]</c> latent into NHWC <c>[H, W, 3]</c> FP32 sRGB <c>[0, 1]</c>.</summary>
    public float[] DecodeRgb(ReadOnlySpan<float> latentNchw)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expected = 64 * LatentHeight * LatentWidth;
        if (latentNchw.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} latent floats, got {latentNchw.Length}.", nameof(latentNchw));
        }

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _dLatentIn, latentNchw), "H2D(QwenVaeLatent)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Qwen21VAE)");
        int hw = ImageHeight * ImageWidth;
        float[] rgbaNchw = new float[4 * hw];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, rgbaNchw, _dRgbaOut), "D2H(QwenVaeOut)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Qwen21VAE)");

        float[] rgbNhwc = new float[hw * 3];
        for (int p = 0; p < hw; p++)
        {
            rgbNhwc[3 * p + 0] = Math.Clamp((rgbaNchw[0 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
            rgbNhwc[3 * p + 1] = Math.Clamp((rgbaNchw[1 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
            rgbNhwc[3 * p + 2] = Math.Clamp((rgbaNchw[2 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
        }
        return rgbNhwc;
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
