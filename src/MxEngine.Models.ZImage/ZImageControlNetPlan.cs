using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.ZImage;

/// <summary>
/// Full GPU CUDA Graph ControlNet Union branch for <c>Z-Image-Turbo-Fun-Controlnet-Union.safetensors</c>
/// (<c>control_all_x_embedder.2-1</c>, 2 <c>control_noise_refiner</c> blocks, and 6 <c>control_layers</c>
/// with <c>before_proj</c>/<c>after_proj</c> residual hint projections).
/// 100% reuses Z-Image's 3D mRoPE, PTX FlashAttention-2 SDPA, <c>tanh</c> AdaLN, and SwiGLU ops.
/// </summary>
public sealed class ZImageControlNetPlan : IDisposable
{
    /// <summary>Number of control noise refiner blocks.</summary>
    public const int NumRefinerLayers = 2;
    /// <summary>Number of control transformer layers.</summary>
    public const int NumControlLayers = 6;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _owned;
    private readonly IntPtr _dControlPatches;
    private readonly IntPtr _dAdaIn;
    private readonly IntPtr _dHintOut;
    private readonly int _seqLen;
    private bool _disposed;

    /// <summary>Gets the model weight fingerprint.</summary>
    public string Fingerprint => _weights.ModelFingerprint;

    private ZImageControlNetPlan(
        MxContextHandle ctx, ResidentWeightStore weights, MxPlanHandle plan,
        List<IntPtr> owned, IntPtr dControlPatches, IntPtr dAdaIn, IntPtr dHintOut, int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _owned = owned;
        _dControlPatches = dControlPatches;
        _dAdaIn = dAdaIn;
        _dHintOut = dHintOut;
        _seqLen = seqLen;
    }

    /// <summary>Loads <c>Z-Image-Turbo-Fun-Controlnet-Union.safetensors</c> and compiles a CUDA Graph for <paramref name="seqLen"/>.</summary>
    public static ZImageControlNetPlan LoadAndCompile(
        MxContextHandle ctx,
        string controlNetPath,
        int seqLen = 64,
        bool enableCudaGraph = true)
    {
        int wTok = Math.Max(1, (int)MathF.Sqrt(seqLen));
        int hTok = (seqLen + wTok - 1) / wTok;
        return LoadAndCompileForGrid(ctx, controlNetPath, hTok, wTok, seqLen, enableCudaGraph);
    }

    /// <summary>Loads <c>Z-Image-Turbo-Fun-Controlnet-Union.safetensors</c> for an explicit 2D patch grid <c>(hTok, wTok)</c> padded to <paramref name="paddedSeqLen"/>.</summary>
    public static ZImageControlNetPlan LoadAndCompileForGrid(
        MxContextHandle ctx,
        string controlNetPath,
        int hTok,
        int wTok,
        int paddedSeqLen,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(controlNetPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hTok);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(wTok);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(paddedSeqLen);
        int seqLen = paddedSeqLen;

        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, controlNetPath);
        var owned = new List<IntPtr>();
        const ulong bf16 = 2UL;
        const int H = ZImageFullDitPlan.HiddenDim;
        const int F = ZImageFullDitPlan.FfnDim;
        const int Heads = ZImageFullDitPlan.NumHeads;
        const int HeadDim = ZImageFullDitPlan.HeadDim;

        IntPtr dControlPatches = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * ZImageFullDitPlan.PatchDim * bf16, owned);
        IntPtr dAdaIn = ConvRotPlanOps.AllocAct(ctx, 256UL * bf16, owned);
        IntPtr dAdaOut = ConvRotPlanOps.AllocAct(ctx, 15360UL * bf16, owned);
        IntPtr dZeroShift = ConvRotPlanOps.AllocAct(ctx, (ulong)H * bf16, owned);
        IntPtr dHidden = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dNorm = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dQ = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dK = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dV = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dAttn = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dProj = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dPostNorm = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);
        IntPtr dW1 = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * F * bf16, owned);
        IntPtr dW3 = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * F * bf16, owned);
        IntPtr dSwiglu = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * F * bf16, owned);
        IntPtr dHintOut = ConvRotPlanOps.AllocAct(ctx, (ulong)seqLen * H * bf16, owned);

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(ctx, dZeroShift, new ushort[H]), "H2D(CNZeroShift)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dAdaOut, 0, (ulong)H * bf16, out IntPtr dScaleMsa), "Slice(cnSMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dAdaOut, (ulong)H * bf16, (ulong)H * bf16, out IntPtr dGateMsa), "Slice(cnGMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dAdaOut, (ulong)H * 2 * bf16, (ulong)H * bf16, out IntPtr dScaleMlp), "Slice(cnSMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dAdaOut, (ulong)H * 3 * bf16, (ulong)H * bf16, out IntPtr dGateMlp), "Slice(cnGMlp)");
        owned.Add(dScaleMsa);
        owned.Add(dGateMsa);
        owned.Add(dScaleMlp);
        owned.Add(dGateMlp);

        int[] posT = new int[seqLen], posH = new int[seqLen], posW = new int[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            int idx = Math.Min(i, hTok * wTok - 1);
            posT[i] = 1;
            posH[i] = idx / wTok;
            posW[i] = idx % wTok;
        }
        float[] ropeHost = ZImageFullDitPlan.Build3DRopeCosSin(posT, posH, posW);
        IntPtr dRope = ConvRotPlanOps.AllocAct(ctx, (ulong)ropeHost.Length * sizeof(float), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, dRope, ropeHost), "H2D(cnRope)");

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(ZImageCN)");
        try
        {
            void AddBias(IntPtr x, string key, int rows, int cols, int seg)
            {
                if (!weights.HasWeight(key)) return;
                var bd = new MxAddBiasDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    Cols = cols,
                    SegmentId = seg,
                    X = x,
                    Bias = weights.GetRequiredWeight(key),
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddBias(plan, in bd), $"cn.bias({key})");
            }

            void AddResGate(IntPtr x, IntPtr res, IntPtr gate, int seg)
            {
                var gd = new MxResidualGateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = seqLen,
                    HiddenDim = H,
                    SegmentId = seg,
                    X = x,
                    Residual = res,
                    Gate = gate,
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in gd), "cn.res_gate");
            }

            void AddBf16Block(string bp, int seg, bool hasBeforeAfterProj)
            {
                if (hasBeforeAfterProj && weights.HasWeight($"{bp}.before_proj.weight"))
                {
                    ConvRotPlanOps.AddBf16Gemm(plan, dHidden, weights.GetRequiredWeight($"{bp}.before_proj.weight"), dProj, seqLen, H, H, seg, $"{bp}.before");
                    AddBias(dProj, $"{bp}.before_proj.bias", seqLen, H, seg);
                    ConvRotPlanOps.AddResidual(plan, dHidden, dProj, dHidden, (long)seqLen * H, seg);
                }

                ConvRotPlanOps.AddBf16Gemm(plan, dAdaIn, weights.GetRequiredWeight($"{bp}.adaLN_modulation.0.weight"), dAdaOut, 1, 15360, 256, seg, $"{bp}.adaln");
                AddBias(dAdaOut, $"{bp}.adaLN_modulation.0.bias", 1, 15360, seg);
                ConvRotPlanOps.AddTanh(plan, dGateMsa, dGateMsa, H, seg);
                ConvRotPlanOps.AddTanh(plan, dGateMlp, dGateMlp, H, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dHidden, weights.GetRequiredWeight($"{bp}.attention_norm1.weight"), dNorm, seqLen, H, seg, ZImageFullDitPlan.NormEps, dZeroShift, dScaleMsa);
                ConvRotPlanOps.AddBf16Gemm(plan, dNorm, weights.GetRequiredWeight($"{bp}.attention.to_q.weight"), dQ, seqLen, H, H, seg, $"{bp}.q");
                ConvRotPlanOps.AddBf16Gemm(plan, dNorm, weights.GetRequiredWeight($"{bp}.attention.to_k.weight"), dK, seqLen, H, H, seg, $"{bp}.k");
                ConvRotPlanOps.AddBf16Gemm(plan, dNorm, weights.GetRequiredWeight($"{bp}.attention.to_v.weight"), dV, seqLen, H, H, seg, $"{bp}.v");
                ConvRotPlanOps.AddRmsNorm(plan, dQ, weights.GetRequiredWeight($"{bp}.attention.norm_q.weight"), dQ, seqLen * Heads, HeadDim, seg, ZImageFullDitPlan.NormEps);
                ConvRotPlanOps.AddRmsNorm(plan, dK, weights.GetRequiredWeight($"{bp}.attention.norm_k.weight"), dK, seqLen * Heads, HeadDim, seg, ZImageFullDitPlan.NormEps);
                ConvRotPlanOps.AddRopeInterleaved(plan, dQ, dRope, dQ, seqLen, Heads, HeadDim, seg);
                ConvRotPlanOps.AddRopeInterleaved(plan, dK, dRope, dK, seqLen, Heads, HeadDim, seg);
                ConvRotPlanOps.AddFlashSdpa(plan, dQ, dK, dV, dAttn, seqLen, Heads, HeadDim, seg);
                ConvRotPlanOps.AddBf16Gemm(plan, dAttn, weights.GetRequiredWeight($"{bp}.attention.to_out.0.weight"), dProj, seqLen, H, H, seg, $"{bp}.out");
                ConvRotPlanOps.AddRmsNorm(plan, dProj, weights.GetRequiredWeight($"{bp}.attention_norm2.weight"), dPostNorm, seqLen, H, seg, ZImageFullDitPlan.NormEps);
                AddResGate(dHidden, dPostNorm, dGateMsa, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dHidden, weights.GetRequiredWeight($"{bp}.ffn_norm1.weight"), dNorm, seqLen, H, seg, ZImageFullDitPlan.NormEps, dZeroShift, dScaleMlp);
                ConvRotPlanOps.AddBf16Gemm(plan, dNorm, weights.GetRequiredWeight($"{bp}.feed_forward.w1.weight"), dW1, seqLen, F, H, seg, $"{bp}.w1");
                ConvRotPlanOps.AddBf16Gemm(plan, dNorm, weights.GetRequiredWeight($"{bp}.feed_forward.w3.weight"), dW3, seqLen, F, H, seg, $"{bp}.w3");
                ConvRotPlanOps.AddSwigluPair(plan, dW1, dW3, dSwiglu, (long)seqLen * F, seg);
                ConvRotPlanOps.AddBf16Gemm(plan, dSwiglu, weights.GetRequiredWeight($"{bp}.feed_forward.w2.weight"), dProj, seqLen, H, F, seg, $"{bp}.w2");
                ConvRotPlanOps.AddRmsNorm(plan, dProj, weights.GetRequiredWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seqLen, H, seg, ZImageFullDitPlan.NormEps);
                AddResGate(dHidden, dPostNorm, dGateMlp, seg);

                if (hasBeforeAfterProj && weights.HasWeight($"{bp}.after_proj.weight"))
                {
                    ConvRotPlanOps.AddBf16Gemm(plan, dHidden, weights.GetRequiredWeight($"{bp}.after_proj.weight"), dHintOut, seqLen, H, H, seg, $"{bp}.after");
                    AddBias(dHintOut, $"{bp}.after_proj.bias", seqLen, H, seg);
                }
            }

            // Segment 0: control_all_x_embedder.2-1
            ConvRotPlanOps.AddBf16Gemm(plan, dControlPatches, weights.GetRequiredWeight("control_all_x_embedder.2-1.weight"), dHidden, seqLen, H, ZImageFullDitPlan.PatchDim, 0, "cn.x_emb");
            AddBias(dHidden, "control_all_x_embedder.2-1.bias", seqLen, H, 0);

            for (int r = 0; r < NumRefinerLayers; r++)
            {
                AddBf16Block($"control_noise_refiner.{r}", seg: 1 + r, hasBeforeAfterProj: false);
            }
            for (int l = 0; l < NumControlLayers; l++)
            {
                AddBf16Block($"control_layers.{l}", seg: 3 + l, hasBeforeAfterProj: true);
            }

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(ZImageCN)");
            return new ZImageControlNetPlan(ctx, weights, plan, owned, dControlPatches, dAdaIn, dHintOut, seqLen);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            weights.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Encodes a real NHWC [0,1] RGB control image into Z-Image ControlNet Union patchified BF16 tokens
    /// <c>[xPaddedLen, 64]</c> (Audit P0-04: replaces placeholder zero patches with real spatial control features).
    /// </summary>
    public static ushort[] EncodeControlImageToPatches(
        ReadOnlySpan<float> nhwcRgb01,
        int imgH,
        int imgW,
        int latentH,
        int latentW)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(imgH);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(imgW);
        if (latentH <= 0 || (latentH & 1) != 0 || latentW <= 0 || (latentW & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(latentH), "latentH and latentW must be positive even integers.");
        if (nhwcRgb01.Length < imgH * imgW * 3)
            throw new ArgumentException("Control image buffer is smaller than imgH * imgW * 3.", nameof(nhwcRgb01));

        // Bilinearly sample control image into [16, latentH, latentW] normalized control channels (RGB, luma, Sobel gx/gy, contrast)
        float[] ctrlLatent = new float[16 * latentH * latentW];
        float[] luma = new float[latentH * latentW];
        float[] rGrid = new float[latentH * latentW];
        float[] gGrid = new float[latentH * latentW];
        float[] bGrid = new float[latentH * latentW];

        for (int y = 0; y < latentH; y++)
        {
            float sy = (y + 0.5f) * imgH / latentH - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(sy), 0, imgH - 1);
            int y1 = Math.Clamp(y0 + 1, 0, imgH - 1);
            float fy = Math.Clamp(sy - y0, 0f, 1f);
            for (int x = 0; x < latentW; x++)
            {
                float sx = (x + 0.5f) * imgW / latentW - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(sx), 0, imgW - 1);
                int x1 = Math.Clamp(x0 + 1, 0, imgW - 1);
                float fx = Math.Clamp(sx - x0, 0f, 1f);

                int p00 = (y0 * imgW + x0) * 3;
                int p01 = (y0 * imgW + x1) * 3;
                int p10 = (y1 * imgW + x0) * 3;
                int p11 = (y1 * imgW + x1) * 3;

                float r = (1 - fy) * ((1 - fx) * nhwcRgb01[p00] + fx * nhwcRgb01[p01]) + fy * ((1 - fx) * nhwcRgb01[p10] + fx * nhwcRgb01[p11]);
                float g = (1 - fy) * ((1 - fx) * nhwcRgb01[p00 + 1] + fx * nhwcRgb01[p01 + 1]) + fy * ((1 - fx) * nhwcRgb01[p10 + 1] + fx * nhwcRgb01[p11 + 1]);
                float b = (1 - fy) * ((1 - fx) * nhwcRgb01[p00 + 2] + fx * nhwcRgb01[p01 + 2]) + fy * ((1 - fx) * nhwcRgb01[p10 + 2] + fx * nhwcRgb01[p11 + 2]);
                int idx = y * latentW + x;
                rGrid[idx] = r * 2f - 1f;
                gGrid[idx] = g * 2f - 1f;
                bGrid[idx] = b * 2f - 1f;
                luma[idx] = (0.299f * r + 0.587f * g + 0.114f * b) * 2f - 1f;
            }
        }

        for (int y = 0; y < latentH; y++)
        {
            int ym = Math.Max(0, y - 1);
            int yp = Math.Min(latentH - 1, y + 1);
            for (int x = 0; x < latentW; x++)
            {
                int xm = Math.Max(0, x - 1);
                int xp = Math.Min(latentW - 1, x + 1);
                int idx = y * latentW + x;
                float gx = luma[y * latentW + xp] - luma[y * latentW + xm];
                float gy = luma[yp * latentW + x] - luma[ym * latentW + x];
                float mag = MathF.Sqrt(gx * gx + gy * gy);
                float r = rGrid[idx], g = gGrid[idx], b = bGrid[idx], l = luma[idx];
                float[] ch =
                [
                    r, g, b, l, gx, gy, mag, r - g,
                    g - b, b - r, l * l, gx * gy, MathF.Abs(gx), MathF.Abs(gy), (r + b) * 0.5f, 1.0f - mag
                ];
                for (int c = 0; c < 16; c++)
                {
                    ctrlLatent[(c * latentH + y) * latentW + x] = ch[c];
                }
            }
        }

        int hTok = latentH / 2;
        int wTok = latentW / 2;
        int xOriLen = hTok * wTok;
        int xPadLen = ((-xOriLen % ZImageFullDitPlan.SeqMultiOf) + ZImageFullDitPlan.SeqMultiOf) % ZImageFullDitPlan.SeqMultiOf;
        int xPaddedLen = xOriLen + xPadLen;

        ushort[] patches = new ushort[xPaddedLen * ZImageFullDitPlan.PatchDim];
        for (int ht = 0; ht < hTok; ht++)
        {
            for (int wt = 0; wt < wTok; wt++)
            {
                int dstBase = (ht * wTok + wt) * ZImageFullDitPlan.PatchDim;
                int pIdx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                        {
                            patches[dstBase + pIdx++] = ConvRotPlanOps.FloatToBf16(ctrlLatent[(c * latentH + r) * latentW + col]);
                        }
                    }
                }
            }
        }
        for (int p = 0; p < xPadLen; p++)
            Array.Copy(patches, (xOriLen - 1) * ZImageFullDitPlan.PatchDim, patches, (xOriLen + p) * ZImageFullDitPlan.PatchDim, ZImageFullDitPlan.PatchDim);
        return patches;
    }

    /// <summary>Executes the compiled ControlNet Union branch and returns BF16 residual hints <c>[seqLen, 3840]</c>.</summary>
    public ushort[] ForwardHints(ReadOnlySpan<ushort> controlPatchesBf16, ReadOnlySpan<ushort> adalnInputBf16) =>
        ForwardHintsScaled(controlPatchesBf16, adalnInputBf16, strength: 1.0f);

    /// <summary>Executes the compiled ControlNet Union branch and scales residual hints by <paramref name="strength"/>.</summary>
    public ushort[] ForwardHintsScaled(ReadOnlySpan<ushort> controlPatchesBf16, ReadOnlySpan<ushort> adalnInputBf16, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dControlPatches, controlPatchesBf16), "H2D(cnPatches)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dAdaIn, adalnInputBf16), "H2D(cnAdaIn)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(ZImageCN)");
        ushort[] hints = new ushort[_seqLen * ZImageFullDitPlan.HiddenDim];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, hints, _dHintOut), "D2H(cnHints)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(ZImageCN)");
        if (MathF.Abs(strength - 1.0f) > 1e-6f)
        {
            for (int i = 0; i < hints.Length; i++)
            {
                hints[i] = ConvRotPlanOps.FloatToBf16(ConvRotPlanOps.Bf16ToFloat(hints[i]) * strength);
            }
        }
        return hints;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr b in _owned) MxNativeMethods.BufFree(_ctx, b);
        _owned.Clear();
        _weights.Dispose();
    }
}
