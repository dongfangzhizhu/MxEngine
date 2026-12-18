using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.ZImage;

/// <summary>
/// Full 34-block L0 CUDA Graph implementation of <c>NunchakuZImageTransformer2DModel</c>
/// (SVDQuant INT4 + rank-32 low-rank branch, e.g. <c>svdq-int4_r32-z-image-turbo.safetensors</c>).
/// Keeps all 136 linear layers resident in packed INT4 (~3.36 GB VRAM) and dequantizes on-the-fly
/// into a single shared 157 MB BF16 scratch buffer inside the activation arena before cuBLASLt
/// BF16 Tensor Core GEMM + rank-32 LoRA residual fusion — all captured inside one CUDA Graph.
/// </summary>
public sealed class ZImageNunchakuSvdqPlan : IDisposable
{
    /// <summary>SVDQuant quantization group size.</summary>
    public const int GroupSize = 64;
    /// <summary>SVDQuant low-rank branch rank.</summary>
    public const int LoraRank = 32;
    /// <summary>Fused SwiGLU up+gate projection width (<c>2 * 10240</c>).</summary>
    public const int FfnGateUpDim = ZImageFullDitPlan.FfnDim * 2;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly Dictionary<string, IntPtr> _transposedProjDown;
    private readonly BoundedLruCache<(int LH, int LW, int CapLen), CompiledGraph> _graphCache;
    private bool _disposed;

    /// <summary>Gets the model weight fingerprint.</summary>
    public string Fingerprint => _weights.ModelFingerprint;

    private ZImageNunchakuSvdqPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        Dictionary<string, IntPtr> transposedProjDown,
        int maxCachedShapes)
    {
        _ctx = ctx;
        _weights = weights;
        _transposedProjDown = transposedProjDown;
        _graphCache = new BoundedLruCache<(int, int, int), CompiledGraph>(maxCachedShapes);
    }

    /// <summary>Loads an SVDQuant INT4 Nunchaku Z-Image checkpoint into GPU weight pool (~3.4 GB VRAM).</summary>
    public static ZImageNunchakuSvdqPlan LoadFromSafeTensors(MxContextHandle ctx, string weightsPath, int maxCachedShapes = 2)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);

        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath);
        Dictionary<string, IntPtr> transposed = new(StringComparer.Ordinal);
        try
        {
            // Transpose all [K, R] proj_down tensors once on load to [R, K] BF16 for direct cuBLASLt GEMM.
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(weightsPath);
            using FileStream fs = new(weightsPath, FileMode.Open, FileAccess.Read, FileShare.Read);
            foreach (KeyValuePair<string, SafeTensorEntry> kv in header.Tensors)
            {
                if (!kv.Key.EndsWith(".proj_down", StringComparison.Ordinal)) continue;
                SafeTensorEntry entry = kv.Value;
                if (entry.Shape.Count != 2) continue;
                int k = checked((int)entry.Shape[0]);
                int r = checked((int)entry.Shape[1]);
                byte[] raw = new byte[k * r * 2];
                fs.Seek(header.DataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);
                fs.ReadExactly(raw);

                ReadOnlySpan<ushort> src = MemoryMarshal.Cast<byte, ushort>(raw);
                ushort[] dst = new ushort[r * k];
                for (int row = 0; row < k; row++)
                {
                    int srcRow = row * r;
                    for (int col = 0; col < r; col++)
                    {
                        dst[col * k + row] = src[srcRow + col];
                    }
                }

                ConvRotPlanOps.Check(
                    MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)dst.Length * 2UL, out IntPtr dBuf),
                    $"BufAlloc({kv.Key}.T)");
                transposed[kv.Key] = dBuf;
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(ctx, dBuf, dst), $"H2D({kv.Key}.T)");
            }
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "ContextSync(NunchakuLoad)");
            return new ZImageNunchakuSvdqPlan(ctx, weights, transposed, maxCachedShapes);
        }
        catch
        {
            foreach (IntPtr b in transposed.Values) MxNativeMethods.BufFree(ctx, b);
            weights.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs one full 34-block Nunchaku SVDQ INT4 Z-Image DiT forward pass.
    /// </summary>
    public float[] Forward(
        ReadOnlySpan<float> latentNchw,
        int latentH,
        int latentW,
        float sigma,
        ReadOnlySpan<ushort> capFeatsBf16,
        int capOriLen,
        bool enableCudaGraph = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (latentH <= 0 || (latentH & 1) != 0 || latentW <= 0 || (latentW & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(latentH), "latentH and latentW must be positive even integers.");
        if (latentNchw.Length != 16 * latentH * latentW)
            throw new ArgumentException($"Expected {16 * latentH * latentW} latent floats, got {latentNchw.Length}.", nameof(latentNchw));
        if (capOriLen <= 0 || capFeatsBf16.Length != capOriLen * ZImageFullDitPlan.CapFeatDim)
            throw new ArgumentException("capFeatsBf16 length must equal capOriLen * 2560.", nameof(capFeatsBf16));

        int capPadLen = ((-capOriLen % ZImageFullDitPlan.SeqMultiOf) + ZImageFullDitPlan.SeqMultiOf) % ZImageFullDitPlan.SeqMultiOf;
        int capPaddedLen = capOriLen + capPadLen;

        CompiledGraph g = _graphCache.GetOrAdd((latentH, latentW, capPaddedLen),
            key => CompileForShape(key.LH, key.LW, key.CapLen, enableCudaGraph));

        int hTok = latentH / 2;
        int wTok = latentW / 2;
        int xOriLen = hTok * wTok;
        int xPadLen = ((-xOriLen % ZImageFullDitPlan.SeqMultiOf) + ZImageFullDitPlan.SeqMultiOf) % ZImageFullDitPlan.SeqMultiOf;
        int xPaddedLen = xOriLen + xPadLen;

        ushort[] xPatches = new ushort[xPaddedLen * ZImageFullDitPlan.PatchDim];
        for (int ht = 0; ht < hTok; ht++)
        {
            for (int wt = 0; wt < wTok; wt++)
            {
                int tok = ht * wTok + wt;
                int dstBase = tok * ZImageFullDitPlan.PatchDim;
                int idx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                        {
                            xPatches[dstBase + idx++] = ConvRotPlanOps.FloatToBf16(latentNchw[(c * latentH + r) * latentW + col]);
                        }
                    }
                }
            }
        }
        for (int p = 0; p < xPadLen; p++)
            Array.Copy(xPatches, (xOriLen - 1) * ZImageFullDitPlan.PatchDim, xPatches, (xOriLen + p) * ZImageFullDitPlan.PatchDim, ZImageFullDitPlan.PatchDim);

        ushort[] capPadded = new ushort[capPaddedLen * ZImageFullDitPlan.CapFeatDim];
        capFeatsBf16.CopyTo(capPadded);
        for (int p = 0; p < capPadLen; p++)
            capFeatsBf16.Slice((capOriLen - 1) * ZImageFullDitPlan.CapFeatDim, ZImageFullDitPlan.CapFeatDim)
                .CopyTo(capPadded.AsSpan((capOriLen + p) * ZImageFullDitPlan.CapFeatDim, ZImageFullDitPlan.CapFeatDim));

        float tScaled = (1.0f - sigma) * 1000.0f;
        ushort[] tSin = ConvRotPlanOps.BuildSinusoidalTimestepBf16(tScaled, dim: 256, maxPeriod: 10000.0f);

        ushort[] outPatches = g.Run(xPatches, capPadded, tSin);

        float[] output = new float[16 * latentH * latentW];
        for (int ht = 0; ht < hTok; ht++)
        {
            for (int wt = 0; wt < wTok; wt++)
            {
                int tok = ht * wTok + wt;
                int srcBase = tok * ZImageFullDitPlan.PatchDim;
                int idx = 0;
                for (int ph = 0; ph < 2; ph++)
                {
                    int r = ht * 2 + ph;
                    for (int pw = 0; pw < 2; pw++)
                    {
                        int col = wt * 2 + pw;
                        for (int c = 0; c < 16; c++)
                        {
                            output[(c * latentH + r) * latentW + col] = ConvRotPlanOps.Bf16ToFloat(outPatches[srcBase + idx++]);
                        }
                    }
                }
            }
        }
        return output;
    }

    private CompiledGraph CompileForShape(int latentH, int latentW, int capLen, bool enableCudaGraph)
    {
        const int H = ZImageFullDitPlan.HiddenDim;
        const int Qkv = ZImageFullDitPlan.QkvDim;
        const int Ffn = ZImageFullDitPlan.FfnDim;
        const int Cap = ZImageFullDitPlan.CapFeatDim;
        const int Patch = ZImageFullDitPlan.PatchDim;
        const int Heads = ZImageFullDitPlan.NumHeads;
        const int Hd = ZImageFullDitPlan.HeadDim;
        const float Eps = ZImageFullDitPlan.NormEps;

        int hTok = latentH / 2;
        int wTok = latentW / 2;
        int xOriLen = hTok * wTok;
        int xLen = xOriLen + (((-xOriLen % ZImageFullDitPlan.SeqMultiOf) + ZImageFullDitPlan.SeqMultiOf) % ZImageFullDitPlan.SeqMultiOf);
        int totalLen = xLen + capLen;
        const ulong bf16 = 2UL;
        List<IntPtr> owned = [];

        IntPtr dXPatches = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * Patch * bf16, owned);
        IntPtr dCapIn = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * Cap * bf16, owned);
        IntPtr dTSin = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dTMid = ConvRotPlanOps.AllocAct(_ctx, 1024UL * bf16, owned);
        IntPtr dAdaIn = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dAdaSilu = ConvRotPlanOps.AllocAct(_ctx, 256UL * bf16, owned);
        IntPtr dAdaOut = ConvRotPlanOps.AllocAct(_ctx, 15360UL * bf16, owned);
        IntPtr dFinalScale = ConvRotPlanOps.AllocAct(_ctx, (ulong)H * bf16, owned);
        IntPtr dZeroShift = ConvRotPlanOps.AllocAct(_ctx, (ulong)H * bf16, owned);

        IntPtr dXEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * H * bf16, owned);
        IntPtr dCapNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * Cap * bf16, owned);
        IntPtr dCapEmb = ConvRotPlanOps.AllocAct(_ctx, (ulong)capLen * H * bf16, owned);
        IntPtr dUnified = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);

        IntPtr dNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dQkv = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * Qkv * bf16, owned);
        IntPtr dQ = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dK = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dV = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dAttn = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dProj = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dPostNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * H * bf16, owned);
        IntPtr dFfnGateUp = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnGateUpDim * bf16, owned);
        IntPtr dW1 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * Ffn * bf16, owned);
        IntPtr dW3 = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * Ffn * bf16, owned);
        IntPtr dSwiglu = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * Ffn * bf16, owned);
        IntPtr dOutPatches = ConvRotPlanOps.AllocAct(_ctx, (ulong)xLen * Patch * bf16, owned);

        // Single reusable BF16 dequant scratch (max layer = 20480 x 3840 = 157 MB) + rank-32 LoRA scratch
        IntPtr dWeightScratch = ConvRotPlanOps.AllocAct(_ctx, (ulong)FfnGateUpDim * H * bf16, owned);
        IntPtr dLoraMid = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * LoraRank * bf16, owned);
        IntPtr dLoraOut = ConvRotPlanOps.AllocAct(_ctx, (ulong)totalLen * FfnGateUpDim * bf16, owned);

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, dZeroShift, new ushort[H]), "H2D(ZeroShift)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, 0, (ulong)H * bf16, out IntPtr dScaleMsa), "Slice(scaleMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)H * bf16, (ulong)H * bf16, out IntPtr dGateMsa), "Slice(gateMsa)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)H * 2 * bf16, (ulong)H * bf16, out IntPtr dScaleMlp), "Slice(scaleMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dAdaOut, (ulong)H * 3 * bf16, (ulong)H * bf16, out IntPtr dGateMlp), "Slice(gateMlp)");
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(_ctx, dUnified, 0, (ulong)xLen * H * bf16, out IntPtr dUnifiedX), "Slice(unifiedX)");
        owned.Add(dScaleMsa);
        owned.Add(dGateMsa);
        owned.Add(dScaleMlp);
        owned.Add(dGateMlp);
        owned.Add(dUnifiedX);

        int[] capT = new int[capLen], capH = new int[capLen], capW = new int[capLen];
        for (int i = 0; i < capLen; i++) capT[i] = i + 1;
        int[] xT = new int[xLen], xH = new int[xLen], xW = new int[xLen];
        for (int ht = 0; ht < hTok; ht++)
        {
            for (int wt = 0; wt < wTok; wt++)
            {
                int idx = ht * wTok + wt;
                xT[idx] = capLen + 1;
                xH[idx] = ht;
                xW[idx] = wt;
            }
        }
        float[] xRopeHost = ZImageFullDitPlan.Build3DRopeCosSin(xT, xH, xW);
        float[] capRopeHost = ZImageFullDitPlan.Build3DRopeCosSin(capT, capH, capW);
        float[] uniRopeHost = new float[totalLen * Hd];
        Array.Copy(xRopeHost, 0, uniRopeHost, 0, xRopeHost.Length);
        Array.Copy(capRopeHost, 0, uniRopeHost, xRopeHost.Length, capRopeHost.Length);

        IntPtr dXRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)xRopeHost.Length * sizeof(float), owned);
        IntPtr dCapRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)capRopeHost.Length * sizeof(float), owned);
        IntPtr dUniRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)uniRopeHost.Length * sizeof(float), owned);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dXRope, xRopeHost), "H2D(xRope)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dCapRope, capRopeHost), "H2D(capRope)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dUniRope, uniRopeHost), "H2D(uniRope)");

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate(ZImageNunchakuSvdq)");
        try
        {
            void AddBias(IntPtr x, string biasKey, int rows, int cols, int seg)
            {
                var bd = new MxAddBiasDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    Cols = cols,
                    SegmentId = seg,
                    X = x,
                    Bias = _weights.GetRequiredWeight(biasKey),
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddBias(plan, in bd), $"bias({biasKey})");
            }

            void AddResGate(IntPtr x, IntPtr res, IntPtr gate, int rows, int seg)
            {
                var gd = new MxResidualGateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    HiddenDim = H,
                    SegmentId = seg,
                    X = x,
                    Residual = res,
                    Gate = gate,
                    Out = x,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(plan, in gd), "res_gate");
            }

            void AddSvdqLinear(string prefix, IntPtr x, IntPtr outBuf, int m, int k, int n, int seg)
            {
                var dq = new MxSvdqInt4DequantDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSvdqInt4DequantDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = n,
                    Cols = k,
                    GroupSize = GroupSize,
                    SegmentId = seg,
                    QWeight = _weights.GetRequiredWeight($"{prefix}.qweight"),
                    WScales = _weights.GetRequiredWeight($"{prefix}.wscales"),
                    SmoothFactor = _weights.GetRequiredWeight($"{prefix}.smooth_factor"),
                    Out = dWeightScratch,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSvdqInt4DequantBf16(plan, in dq), $"svdq_dq({prefix})");
                ConvRotPlanOps.AddBf16Gemm(plan, x, dWeightScratch, outBuf, m, n, k, seg, $"{prefix}.main");

                // Rank-32 low-rank branch: out += (x @ proj_down) @ proj_up^T
                IntPtr projDownT = _transposedProjDown[$"{prefix}.proj_down"];
                IntPtr projUp = _weights.GetRequiredWeight($"{prefix}.proj_up");
                ConvRotPlanOps.AddBf16Gemm(plan, x, projDownT, dLoraMid, m, LoraRank, k, seg, $"{prefix}.lora_down");
                ConvRotPlanOps.AddBf16Gemm(plan, dLoraMid, projUp, dLoraOut, m, n, LoraRank, seg, $"{prefix}.lora_up");
                ConvRotPlanOps.AddResidual(plan, outBuf, dLoraOut, outBuf, (long)m * n, seg);
            }

            void AddBlock(string bp, IntPtr seqBuf, IntPtr ropeBuf, int seq, bool modulation, int seg)
            {
                if (modulation)
                {
                    ConvRotPlanOps.AddBf16Gemm(plan, dAdaIn, _weights.GetRequiredWeight($"{bp}.adaLN_modulation.0.weight"), dAdaOut, 1, 15360, 256, seg, $"{bp}.adaln");
                    AddBias(dAdaOut, $"{bp}.adaLN_modulation.0.bias", 1, 15360, seg);
                    ConvRotPlanOps.AddTanh(plan, dGateMsa, dGateMsa, H, seg);
                    ConvRotPlanOps.AddTanh(plan, dGateMlp, dGateMlp, H, seg);
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.attention_norm1.weight"), dNorm, seq, H, seg, Eps, dZeroShift, dScaleMsa);
                }
                else
                {
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.attention_norm1.weight"), dNorm, seq, H, seg, Eps);
                }

                AddSvdqLinear($"{bp}.attention.to_qkv", dNorm, dQkv, seq, H, Qkv, seg);
                var sp = new MxSplitQkvDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = seq,
                    Dim = H,
                    SegmentId = seg,
                    Qkv = dQkv,
                    Q = dQ,
                    K = dK,
                    V = dV,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSplitQkv(plan, in sp), $"{bp}.split_qkv");

                ConvRotPlanOps.AddRmsNorm(plan, dQ, _weights.GetRequiredWeight($"{bp}.attention.norm_q.weight"), dQ, seq * Heads, Hd, seg, Eps);
                ConvRotPlanOps.AddRmsNorm(plan, dK, _weights.GetRequiredWeight($"{bp}.attention.norm_k.weight"), dK, seq * Heads, Hd, seg, Eps);
                ConvRotPlanOps.AddRopeInterleaved(plan, dQ, ropeBuf, dQ, seq, Heads, Hd, seg);
                ConvRotPlanOps.AddRopeInterleaved(plan, dK, ropeBuf, dK, seq, Heads, Hd, seg);
                ConvRotPlanOps.AddFlashSdpa(plan, dQ, dK, dV, dAttn, seq, Heads, Hd, seg);
                AddSvdqLinear($"{bp}.attention.to_out.0", dAttn, dProj, seq, H, H, seg);
                ConvRotPlanOps.AddRmsNorm(plan, dProj, _weights.GetRequiredWeight($"{bp}.attention_norm2.weight"), dPostNorm, seq, H, seg, Eps);
                if (modulation) AddResGate(seqBuf, dPostNorm, dGateMsa, seq, seg);
                else ConvRotPlanOps.AddResidual(plan, seqBuf, dPostNorm, seqBuf, (long)seq * H, seg);

                if (modulation)
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, H, seg, Eps, dZeroShift, dScaleMlp);
                else
                    ConvRotPlanOps.AddRmsNorm(plan, seqBuf, _weights.GetRequiredWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, H, seg, Eps);

                AddSvdqLinear($"{bp}.feed_forward.net.0.proj", dNorm, dFfnGateUp, seq, H, FfnGateUpDim, seg);
                var copyW1 = new MxCopySubmatrixDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = seq,
                    Cols = Ffn,
                    SrcStrideCols = FfnGateUpDim,
                    SrcRowOffset = 0,
                    SrcColOffset = 0,
                    SegmentId = seg,
                    Src = dFfnGateUp,
                    Out = dW1,
                };
                var copyW3 = copyW1;
                copyW3.SrcColOffset = Ffn;
                copyW3.Out = dW3;
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(plan, in copyW1), $"{bp}.ffn.split_w1");
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(plan, in copyW3), $"{bp}.ffn.split_w3");
                ConvRotPlanOps.AddSwigluPair(plan, dW1, dW3, dSwiglu, (long)seq * Ffn, seg);
                AddSvdqLinear($"{bp}.feed_forward.net.2", dSwiglu, dProj, seq, Ffn, H, seg);
                ConvRotPlanOps.AddRmsNorm(plan, dProj, _weights.GetRequiredWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seq, H, seg, Eps);
                if (modulation) AddResGate(seqBuf, dPostNorm, dGateMlp, seq, seg);
                else ConvRotPlanOps.AddResidual(plan, seqBuf, dPostNorm, seqBuf, (long)seq * H, seg);
            }

            // Segment 0: t_embedder, all_x_embedder.2-1, cap_embedder
            ConvRotPlanOps.AddBf16Gemm(plan, dTSin, _weights.GetRequiredWeight("t_embedder.mlp.0.weight"), dTMid, 1, 1024, 256, 0, "t_emb.0");
            AddBias(dTMid, "t_embedder.mlp.0.bias", 1, 1024, 0);
            ConvRotPlanOps.AddSilu(plan, dTMid, dTMid, 1024, 0);
            ConvRotPlanOps.AddBf16Gemm(plan, dTMid, _weights.GetRequiredWeight("t_embedder.mlp.2.weight"), dAdaIn, 1, 256, 1024, 0, "t_emb.2");
            AddBias(dAdaIn, "t_embedder.mlp.2.bias", 1, 256, 0);

            ConvRotPlanOps.AddBf16Gemm(plan, dXPatches, _weights.GetRequiredWeight("all_x_embedder.2-1.weight"), dXEmb, xLen, H, Patch, 0, "x_emb");
            AddBias(dXEmb, "all_x_embedder.2-1.bias", xLen, H, 0);

            ConvRotPlanOps.AddRmsNorm(plan, dCapIn, _weights.GetRequiredWeight("cap_embedder.0.weight"), dCapNorm, capLen, Cap, 0, Eps);
            ConvRotPlanOps.AddBf16Gemm(plan, dCapNorm, _weights.GetRequiredWeight("cap_embedder.1.weight"), dCapEmb, capLen, H, Cap, 0, "cap_emb");
            AddBias(dCapEmb, "cap_embedder.1.bias", capLen, H, 0);

            for (int r = 0; r < ZImageFullDitPlan.NumRefinerLayers; r++)
                AddBlock($"noise_refiner.{r}", dXEmb, dXRope, xLen, modulation: true, seg: 1 + r);
            for (int r = 0; r < ZImageFullDitPlan.NumRefinerLayers; r++)
                AddBlock($"context_refiner.{r}", dCapEmb, dCapRope, capLen, modulation: false, seg: 3 + r);

            var concat = new MxConcatSeqDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                CountA = (long)xLen * H,
                CountB = (long)capLen * H,
                SegmentId = 5,
                A = dXEmb,
                B = dCapEmb,
                Out = dUnified,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(plan, in concat), "concat_x_cap");

            for (int li = 0; li < ZImageFullDitPlan.NumLayers; li++)
                AddBlock($"layers.{li}", dUnified, dUniRope, totalLen, modulation: true, seg: 6 + li);

            // Segment 36: all_final_layer.2-1
            ConvRotPlanOps.AddSilu(plan, dAdaIn, dAdaSilu, 256, 36);
            ConvRotPlanOps.AddBf16Gemm(plan, dAdaSilu, _weights.GetRequiredWeight("all_final_layer.2-1.adaLN_modulation.1.weight"), dFinalScale, 1, H, 256, 36, "final.adaln");
            AddBias(dFinalScale, "all_final_layer.2-1.adaLN_modulation.1.bias", 1, H, 36);
            ConvRotPlanOps.AddLayerNorm(plan, dUnifiedX, dNorm, xLen, H, 36, eps: 1e-6f, scale: dFinalScale);
            ConvRotPlanOps.AddBf16Gemm(plan, dNorm, _weights.GetRequiredWeight("all_final_layer.2-1.linear.weight"), dOutPatches, xLen, Patch, H, 36, "final.linear");
            AddBias(dOutPatches, "all_final_layer.2-1.linear.bias", xLen, Patch, 36);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(ZImageNunchakuSvdq)");
            return new CompiledGraph(_ctx, plan, owned, dXPatches, dCapIn, dTSin, dOutPatches, xLen);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(_ctx, b);
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _graphCache.Dispose();
        foreach (IntPtr b in _transposedProjDown.Values) MxNativeMethods.BufFree(_ctx, b);
        _weights.Dispose();
    }

    private sealed class CompiledGraph : IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly MxPlanHandle _plan;
        private readonly List<IntPtr> _owned;
        private readonly IntPtr _dXPatches, _dCapIn, _dTSin, _dOutPatches;
        private readonly int _xLen;

        public CompiledGraph(MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> owned,
            IntPtr dXPatches, IntPtr dCapIn, IntPtr dTSin, IntPtr dOutPatches, int xLen)
        {
            _ctx = ctx; _plan = plan; _owned = owned;
            _dXPatches = dXPatches; _dCapIn = dCapIn; _dTSin = dTSin; _dOutPatches = dOutPatches; _xLen = xLen;
        }

        public ushort[] Run(ushort[] xPatches, ushort[] capPadded, ushort[] tSin)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dXPatches, xPatches), "H2D(xPatches)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dCapIn, capPadded), "H2D(capIn)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dTSin, tSin), "H2D(tSin)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(ZImageNunchakuSvdq)");
            ushort[] outPatches = new ushort[_xLen * ZImageFullDitPlan.PatchDim];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outPatches, _dOutPatches), "D2H(outPatches)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "Sync(ZImageNunchakuSvdq)");
            return outPatches;
        }

        public void Dispose()
        {
            _plan.Dispose();
            foreach (IntPtr b in _owned) MxNativeMethods.BufFree(_ctx, b);
        }
    }
}
