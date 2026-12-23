using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.QwenImage;

/// <summary>
/// GPU TF32 Tensor Core CUDA Graph encoder for <c>qwen_image_2.1_vae_bf16.safetensors</c> (Audit G07).
/// Maps NHWC <c>[H, W, 3]</c> sRGB images (padded to 4ch RGBA <c>[-1, 1]</c>) through 4 stride-2 spatial
/// downsamples (<c>4 → 96 → 192 → 384 → 768 → 128</c> + <c>conv1</c>) to 64-channel <c>[64, H/16, W/16]</c>
/// mean latents for genuine Qwen-Image 2.1 img2img and image editing.
/// </summary>
public sealed class QwenImage21VaeEncoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dRgbaIn;
    private readonly IntPtr _dMomentsOut;
    private bool _disposed;

    /// <summary>Gets input image height in pixels (multiple of 16).</summary>
    public int ImageHeight { get; }
    /// <summary>Gets input image width in pixels (multiple of 16).</summary>
    public int ImageWidth { get; }
    /// <summary>Gets output latent height (<c>ImageHeight / 16</c>).</summary>
    public int LatentHeight => ImageHeight / 16;
    /// <summary>Gets output latent width (<c>ImageWidth / 16</c>).</summary>
    public int LatentWidth => ImageWidth / 16;

    private QwenImage21VaeEncoderPlan(
        MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> ownedBuffers,
        IntPtr dRgbaIn, IntPtr dMomentsOut, int imageHeight, int imageWidth)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dRgbaIn = dRgbaIn;
        _dMomentsOut = dMomentsOut;
        ImageHeight = imageHeight;
        ImageWidth = imageWidth;
    }

    /// <summary>Loads <c>qwen_image_2.1_vae_bf16.safetensors</c> encoder weights (BF16→FP32) and compiles a CUDA Graph.</summary>
    public static QwenImage21VaeEncoderPlan LoadAndCompile(
        MxContextHandle ctx,
        string vaePath,
        int imageHeight,
        int imageWidth,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(vaePath);
        if (imageHeight <= 0 || imageWidth <= 0 || (imageHeight % 16) != 0 || (imageWidth % 16) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(imageHeight), "Qwen-Image 2.1 VAE encoder dimensions must be positive multiples of 16.");
        }

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(vaePath);
        var owned = new List<IntPtr>();
        var weightsF32 = new Dictionary<string, IntPtr>(StringComparer.Ordinal);

        using FileStream fs = File.OpenRead(vaePath);
        foreach ((string name, SafeTensorEntry info) in header.Tensors)
        {
            if (!name.StartsWith("encoder.", StringComparison.Ordinal) &&
                name != "conv1.weight" && name != "conv1.bias")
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
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float), out IntPtr b), "BufAlloc(QwenVaeEnc)");
            owned.Add(b);
            return b;
        }

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Qwen21VaeEnc)");
        try
        {
            int h4 = imageHeight, w4 = imageWidth;
            int h3 = h4 / 2, w3 = w4 / 2;
            int h2 = h3 / 2, w2 = w3 / 2;
            int h1 = h2 / 2, w1 = w2 / 2;
            int h0 = h1 / 2, w0 = w1 / 2;

            IntPtr dRgbaIn = AllocF32(4L * h4 * w4);
            IntPtr dMomentsOut = AllocF32(128L * h0 * w0);

            long maxElems = Math.Max(Math.Max(96L * h4 * w4, 192L * h3 * w3), Math.Max(384L * h2 * w2, 768L * h1 * w1));
            IntPtr dCur = AllocF32(maxElems);
            IntPtr dTmp1 = AllocF32(maxElems);
            IntPtr dTmp2 = AllocF32(maxElems);
            IntPtr dShort = AllocF32(maxElems);
            IntPtr dStageSkip = AllocF32(maxElems);

            IntPtr dZeroBias = AllocF32(1024);
            ConvRotPlanOps.Check(MxNativeMethods.BufMemsetZeroAsync(ctx, dZeroBias, 1024UL * sizeof(float)), "Zero(EncBias)");

            void AddConv(int seg, int cIn, int cOut, int h, int w, int k, int pad, IntPtr x, string prefix, IntPtr y)
            {
                var d = new MxConv2dDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn, COut = cOut, H = h, W = w, KSize = k, Pad = pad, SegmentId = seg,
                    X = x,
                    Weight = weightsF32[$"{prefix}.weight"],
                    Bias = weightsF32.TryGetValue($"{prefix}.bias", out IntPtr b) ? b : dZeroBias,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2d(plan, in d), $"qenc.conv({prefix})");
            }

            void AddConvS2(int seg, int cIn, int cOut, int h, int w, IntPtr x, string prefix, IntPtr y)
            {
                var d = new MxConv2dDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn, COut = cOut, H = h, W = w, KSize = 3, Pad = 1, SegmentId = seg,
                    X = x,
                    Weight = weightsF32[$"{prefix}.weight"],
                    Bias = weightsF32.TryGetValue($"{prefix}.bias", out IntPtr b) ? b : dZeroBias,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2dS2(plan, in d), $"qenc.convs2({prefix})");
            }

            void AddNorm(int seg, int c, int h, int w, IntPtr x, string gammaKey, IntPtr y, bool silu)
            {
                // Qwen-Image 2.1 / Wan 2.1 VAE uses channel-wise spatial RMS_norm (num_groups = 0).
                var d = new MxGroupNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxGroupNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = c, H = h, W = w, NumGroups = 0, ApplySilu = silu ? 1 : 0, SegmentId = seg, Eps = 1e-12f,
                    X = x, Weight = weightsF32[gammaKey], Bias = dZeroBias, Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddGroupNorm(plan, in d), $"qenc.rmsnorm({gammaKey})");
            }

            void AddRes(int seg, long count, IntPtr a, IntPtr b, IntPtr dst)
            {
                var d = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32, SegmentId = seg, Count = count, A = a, B = b, Out = dst,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "qenc.res");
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

            void AddDownsample(int seg, int c, int h, int w, string resamplePrefix)
            {
                AddConvS2(seg, c, c, h, w, dCur, resamplePrefix, dTmp1);
                (dCur, dTmp1) = (dTmp1, dCur);
            }

            void AddAvgDownShortcut(int seg, int cIn, int cOut, int hIn, int wIn, int fs, int ft)
            {
                var d = new MxVaeResShortcutDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxVaeResShortcutDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Mode = 0, CIn = cIn, COut = cOut, HIn = hIn, WIn = wIn, FactorS = fs, FactorT = ft, SegmentId = seg,
                    X = dCur, Y = dStageSkip,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeResShortcut(plan, in d), $"qenc.avgdown({cIn}->{cOut})");
            }

            // Input stem: 4ch RGBA -> 96ch
            AddConv(0, 4, 96, h4, w4, 3, 1, dRgbaIn, "encoder.conv1", dCur);

            // Stage 0 (is_residual=true): 96 -> 96, downsample h4->h3 (fs=2, ft=1)
            AddAvgDownShortcut(1, 96, 96, h4, w4, fs: 2, ft: 1);
            AddResBlock(1, 96, 96, h4, w4, "encoder.downsamples.0.downsamples.0");
            AddResBlock(1, 96, 96, h4, w4, "encoder.downsamples.0.downsamples.1");
            AddDownsample(1, 96, h4, w4, "encoder.downsamples.0.downsamples.2.resample.1");
            AddRes(1, (long)96 * h3 * w3, dCur, dStageSkip, dCur);

            // Stage 1 (is_residual=true): 96 -> 192, downsample h3->h2 (fs=2, ft=2)
            AddAvgDownShortcut(2, 96, 192, h3, w3, fs: 2, ft: 2);
            AddResBlock(2, 96, 192, h3, w3, "encoder.downsamples.1.downsamples.0");
            AddResBlock(2, 192, 192, h3, w3, "encoder.downsamples.1.downsamples.1");
            AddDownsample(2, 192, h3, w3, "encoder.downsamples.1.downsamples.2.resample.1");
            AddRes(2, (long)192 * h2 * w2, dCur, dStageSkip, dCur);

            // Stage 2 (is_residual=true): 192 -> 384, downsample h2->h1 (fs=2, ft=2)
            AddAvgDownShortcut(3, 192, 384, h2, w2, fs: 2, ft: 2);
            AddResBlock(3, 192, 384, h2, w2, "encoder.downsamples.2.downsamples.0");
            AddResBlock(3, 384, 384, h2, w2, "encoder.downsamples.2.downsamples.1");
            AddDownsample(3, 384, h2, w2, "encoder.downsamples.2.downsamples.2.resample.1");
            AddRes(3, (long)384 * h1 * w1, dCur, dStageSkip, dCur);

            // Stage 3 (is_residual=true): 384 -> 768, downsample h1->h0 (fs=2, ft=2)
            AddAvgDownShortcut(4, 384, 768, h1, w1, fs: 2, ft: 2);
            AddResBlock(4, 384, 768, h1, w1, "encoder.downsamples.3.downsamples.0");
            AddResBlock(4, 768, 768, h1, w1, "encoder.downsamples.3.downsamples.1");
            AddDownsample(4, 768, h1, w1, "encoder.downsamples.3.downsamples.2.resample.1");
            AddRes(4, (long)768 * h0 * w0, dCur, dStageSkip, dCur);

            // Stage 4 (is_residual=true): 768 -> 768 (no downsample, identity shortcut) + middle blocks + head + conv1
            AddAvgDownShortcut(5, 768, 768, h0, w0, fs: 1, ft: 1);
            AddResBlock(5, 768, 768, h0, w0, "encoder.downsamples.4.downsamples.0");
            AddResBlock(5, 768, 768, h0, w0, "encoder.downsamples.4.downsamples.1");
            AddRes(5, (long)768 * h0 * w0, dCur, dStageSkip, dCur);
            AddResBlock(5, 768, 768, h0, w0, "encoder.middle.0");
            if (weightsF32.ContainsKey("encoder.middle.1.to_qkv.weight"))
            {
                int midC = 768, midHw = h0 * w0;
                IntPtr dQkv = AllocF32(3L * midC * midHw);
                AddNorm(5, midC, h0, w0, dCur, "encoder.middle.1.norm.gamma", dTmp1, silu: false);
                AddConv(5, midC, 3 * midC, h0, w0, 1, 0, dTmp1, "encoder.middle.1.to_qkv", dQkv);
                ulong strideBytes = (ulong)midC * (ulong)midHw * sizeof(float);
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, 0, strideBytes, out IntPtr dQ), "BufSlice(qenc.mid.q)");
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, strideBytes, strideBytes, out IntPtr dK), "BufSlice(qenc.mid.k)");
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQkv, 2 * strideBytes, strideBytes, out IntPtr dV), "BufSlice(qenc.mid.v)");
                owned.Add(dQ); owned.Add(dK); owned.Add(dV);
                var attnDesc = new MxVaeAttnDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    C = midC,
                    SpatialLen = midHw,
                    SegmentId = 5,
                    Q = dQ,
                    K = dK,
                    V = dV,
                    Out = dTmp2,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddVaeAttn(plan, in attnDesc), "qenc.mid_attn");
                AddConv(5, midC, midC, h0, w0, 1, 0, dTmp2, "encoder.middle.1.proj", dTmp1);
                AddRes(5, (long)midC * midHw, dCur, dTmp1, dCur);
            }
            AddResBlock(5, 768, 768, h0, w0, "encoder.middle.2");
            AddNorm(5, 768, h0, w0, dCur, "encoder.head.0.gamma", dTmp1, silu: true);
            AddConv(5, 768, 128, h0, w0, 3, 1, dTmp1, "encoder.head.2", dTmp2);
            AddConv(5, 128, 128, h0, w0, 1, 0, dTmp2, "conv1", dMomentsOut);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Qwen21VaeEnc)");
            return new QwenImage21VaeEncoderPlan(ctx, plan, owned, dRgbaIn, dMomentsOut, imageHeight, imageWidth);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Encodes NHWC <c>[H, W, 3]</c> sRGB <c>[0, 1]</c> image into NCHW <c>[64, H/16, W/16]</c> mean latent.</summary>
    public float[] EncodeRgb(ReadOnlySpan<float> rgbNhwc)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int hw = ImageHeight * ImageWidth;
        if (rgbNhwc.Length != hw * 3)
        {
            throw new ArgumentException($"Expected {hw * 3} RGB floats, got {rgbNhwc.Length}.", nameof(rgbNhwc));
        }

        float[] rgbaNchw = new float[4 * hw];
        for (int p = 0; p < hw; p++)
        {
            rgbaNchw[0 * hw + p] = rgbNhwc[3 * p + 0] * 2.0f - 1.0f;
            rgbaNchw[1 * hw + p] = rgbNhwc[3 * p + 1] * 2.0f - 1.0f;
            rgbaNchw[2 * hw + p] = rgbNhwc[3 * p + 2] * 2.0f - 1.0f;
            rgbaNchw[3 * hw + p] = 1.0f;
        }

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _dRgbaIn, rgbaNchw), "H2D(QwenVaeEncIn)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Qwen21VaeEnc)");
        int latHw = LatentHeight * LatentWidth;
        float[] moments = new float[128 * latHw];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, moments, _dMomentsOut), "D2H(QwenVaeEncOut)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Qwen21VaeEnc)");

        // Return first 64 channels (posterior mean mu)
        float[] meanLatent = new float[64 * latHw];
        Array.Copy(moments, 0, meanLatent, 0, meanLatent.Length);
        return meanLatent;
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
