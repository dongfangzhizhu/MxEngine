using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Compiled single-step execution Plan for the full 42-layer MOSS-Image DiT (AGENTS.md A-24..A-29, A-37).
/// Supports both dense BF16 and Int8-ConvRot checkpoints with shared model code and optional skipped layers (V-07).
/// </summary>
public sealed class MossImageDitPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dLatentIn;
    private readonly IntPtr _dContextIn;
    private readonly IntPtr _dTimeEmbIn;
    private readonly IntPtr _dRopeIn;
    private readonly IntPtr _dLatentOut;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata (op count, segment count, CUDA Graph status).</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the latent height (in patchified 16x tokens).</summary>
    public int LatentHeight { get; }

    /// <summary>Gets the latent width (in patchified 16x tokens).</summary>
    public int LatentWidth { get; }

    /// <summary>Gets the text sequence length.</summary>
    public int TextLength { get; }

    /// <summary>Gets the device buffer handle for BF16 latent input (zero-copy GPU sampling loop).</summary>
    public IntPtr LatentInDeviceBuffer => _dLatentIn;

    /// <summary>Gets the device buffer handle for BF16 velocity output (zero-copy GPU sampling loop).</summary>
    public IntPtr LatentOutDeviceBuffer => _dLatentOut;

    /// <summary>Gets the model configuration.</summary>
    public MossImageDitConfig Config { get; }

    private MossImageDitPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dLatentIn,
        IntPtr dContextIn,
        IntPtr dTimeEmbIn,
        IntPtr dRopeIn,
        IntPtr dLatentOut,
        MxPlanInfo planInfo,
        MossImageDitConfig config,
        int latentHeight,
        int latentWidth,
        int textLength)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dLatentIn = dLatentIn;
        _dContextIn = dContextIn;
        _dTimeEmbIn = dTimeEmbIn;
        _dRopeIn = dRopeIn;
        _dLatentOut = dLatentOut;
        PlanInfo = planInfo;
        Config = config;
        LatentHeight = latentHeight;
        LatentWidth = latentWidth;
        TextLength = textLength;
    }

    /// <summary>
    /// Compiles a complete MOSS-Image DiT forward pass into a single L0 <c>mx_plan</c> (with optional CUDA Graph capture).
    /// </summary>
    public static MossImageDitPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int latentHeight,
        int latentWidth,
        int textLength,
        IReadOnlySet<int>? skipLayers = null,
        bool enableCudaGraph = true,
        WeightPatch? loraPatch = null)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);

        MossImageDitConfig cfg = MossImageModelFamily.InspectDitHeader(weights.Header);
        if (!cfg.HasFusedQkv && cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot)
        {
            throw new InvalidDataException("Expected fused proj.qkv for int8-convrot DiT checkpoint.");
        }

        // Validate .comfy_quant metadata on quantized layers (A-36)
        if (cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot)
        {
            if (!weights.TryGetMetadataBytes("layers.0.proj.qkv.comfy_quant", out byte[] metaBytes))
            {
                throw new InvalidDataException("Missing layers.0.proj.qkv.comfy_quant metadata.");
            }
            LayerQuantMetadata meta = QuantMetadataParser.Parse(metaBytes, "layers.0.proj.qkv.comfy_quant");
            if (meta.Scheme != MxQuantScheme.Int8ConvRot)
            {
                throw new InvalidDataException($"Unexpected quant scheme {meta.Scheme} for DiT.");
            }
        }

        const MxDType dt = MxDType.BF16;
        const ulong elemBytes = 2UL; // BF16
        const float eps = 1e-6f;
        int imgSeq = latentHeight * latentWidth;
        int totalSeq = imgSeq + textLength;
        int dim = cfg.Dim;
        int ffnDim = cfg.FfnDim;
        int heads = cfg.NumHeads;
        int headDim = cfg.HeadDim;

        var owned = new List<IntPtr>();
        IntPtr AllocAct(ulong bytes)
        {
            Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, bytes, out IntPtr b), "BufAlloc(Act)");
            owned.Add(b);
            return b;
        }
        IntPtr Slice(IntPtr parent, ulong offsetBytes, ulong sizeBytes)
        {
            Check(MxNativeMethods.BufSlice(ctx, parent, offsetBytes, sizeBytes, out IntPtr v), "BufSlice");
            owned.Add(v);
            return v;
        }

        Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate");
        try
        {
            // Fixed Plan input/output buffers
            IntPtr dLatentIn = AllocAct((ulong)imgSeq * (ulong)cfg.LatentChannels * elemBytes);
            IntPtr dContextIn = AllocAct((ulong)textLength * (ulong)cfg.TextDim * elemBytes);
            IntPtr dTimeEmbIn = AllocAct((ulong)cfg.FreqDim * elemBytes);
            IntPtr dRopeIn = AllocAct((ulong)totalSeq * (ulong)headDim * sizeof(float));
            IntPtr dLatentOut = AllocAct((ulong)imgSeq * (ulong)cfg.LatentChannels * elemBytes);

            // Activation working buffers (reused across all 42 layers; zero allocation on hot path)
            IntPtr dT0 = AllocAct((ulong)dim * elemBytes);
            IntPtr dT1 = AllocAct((ulong)dim * elemBytes);
            IntPtr dMod = AllocAct(6UL * (ulong)dim * elemBytes);
            IntPtr dHeadMod = AllocAct(2UL * (ulong)dim * elemBytes);

            IntPtr dShiftA = Slice(dMod, 0UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dScaleA = Slice(dMod, 1UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dGateA = Slice(dMod, 2UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dShiftF = Slice(dMod, 3UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dScaleF = Slice(dMod, 4UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dGateF = Slice(dMod, 5UL * (ulong)dim * elemBytes, (ulong)dim * elemBytes);

            IntPtr dHeadShift = Slice(dHeadMod, 0UL, (ulong)dim * elemBytes);
            IntPtr dHeadScale = Slice(dHeadMod, (ulong)dim * elemBytes, (ulong)dim * elemBytes);
            IntPtr dTextRope = Slice(dRopeIn, (ulong)imgSeq * (ulong)headDim * sizeof(float), (ulong)textLength * (ulong)headDim * sizeof(float));

            IntPtr dVideo = AllocAct((ulong)imgSeq * (ulong)dim * elemBytes);
            IntPtr dText = AllocAct((ulong)textLength * (ulong)dim * elemBytes);
            IntPtr dTextTmp = AllocAct((ulong)textLength * (ulong)dim * elemBytes);
            IntPtr dTextQkv = AllocAct((ulong)textLength * 3UL * (ulong)dim * elemBytes);
            IntPtr dTextQ = AllocAct((ulong)textLength * (ulong)dim * elemBytes);
            IntPtr dTextK = AllocAct((ulong)textLength * (ulong)dim * elemBytes);
            IntPtr dTextV = AllocAct((ulong)textLength * (ulong)dim * elemBytes);
            IntPtr dTextUp = AllocAct((ulong)textLength * (ulong)ffnDim * elemBytes);
            IntPtr dTextGate = AllocAct((ulong)textLength * (ulong)ffnDim * elemBytes);
            IntPtr dTextAct = AllocAct((ulong)textLength * (ulong)ffnDim * elemBytes);

            IntPtr dX = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dY = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dYRot = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dQkv = AllocAct((ulong)totalSeq * 3UL * (ulong)dim * elemBytes);
            IntPtr dQ = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dK = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dV = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dAttn = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dAttnRot = AllocAct((ulong)totalSeq * (ulong)dim * elemBytes);
            IntPtr dUg = AllocAct((ulong)totalSeq * 2UL * (ulong)ffnDim * elemBytes);
            IntPtr dAct = AllocAct((ulong)totalSeq * (ulong)ffnDim * elemBytes);
            IntPtr dActRot = AllocAct((ulong)totalSeq * (ulong)ffnDim * elemBytes);

            // W8A8 INT8 Tensor Core activation scratch buffers (reused across all 168 quantized linears; eliminates 96 MiB weight dequant!)
            IntPtr dXQuantI8 = cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot
                ? AllocAct((ulong)totalSeq * (ulong)ffnDim) // max inCols = ffnDim (8192), 1 byte/elem
                : IntPtr.Zero;
            IntPtr dXQuantScale = cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot
                ? AllocAct((ulong)totalSeq * sizeof(float))
                : IntPtr.Zero;
            IntPtr dGemmI32 = cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot
                ? AllocAct((ulong)totalSeq * 2UL * (ulong)ffnDim * sizeof(int)) // max outCols = 2*ffnDim (16384), 4 bytes/elem
                : IntPtr.Zero;
            IntPtr dLoraMid = loraPatch is not null && loraPatch.MaxRank > 0
                ? AllocAct((ulong)totalSeq * (ulong)loraPatch.MaxRank * elemBytes)
                : IntPtr.Zero;

            // Helpers to emit ops
            void AddGemmEx(int seg, int m, int n, int k, IntPtr a, IntPtr b, IntPtr c, float alpha, float beta)
            {
                MxGemmDesc gd = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    M = m,
                    N = n,
                    K = k,
                    DTypeA = dt,
                    DTypeB = dt,
                    DTypeC = dt,
                    TransA = 0,
                    TransB = 1,
                    QuantScheme = MxQuantScheme.None,
                    SegmentId = seg,
                    Alpha = alpha,
                    Beta = beta,
                    A = a,
                    B = b,
                    C = c,
                };
                Check(MxNativeMethods.PlanAddGemm(plan, in gd), "PlanAddGemm");
            }

            void AddGemm(int seg, int m, int n, int k, IntPtr a, IntPtr b, IntPtr c) =>
                AddGemmEx(seg, m, n, k, a, b, c, 1.0f, 0.0f);

            void AddLoraBypass(int seg, int rows, IntPtr x, string loraKey, IntPtr outBuf)
            {
                if (loraPatch is null || !loraPatch.TryGetLayer(loraKey, out LoraLayerEntry lora))
                {
                    return;
                }
                AddGemmEx(seg, rows, lora.Rank, lora.InDim, x, lora.DownBufferBf16, dLoraMid, 1.0f, 0.0f);
                AddGemmEx(seg, rows, lora.OutDim, lora.Rank, dLoraMid, lora.UpBufferBf16, outBuf, lora.Scale, 1.0f);
            }

            void AddBias(int seg, int rows, int cols, IntPtr x, IntPtr bias, IntPtr outBuf)
            {
                MxAddBiasDesc bd = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    Rows = rows,
                    Cols = cols,
                    SegmentId = seg,
                    X = x,
                    Bias = bias,
                    Out = outBuf,
                };
                Check(MxNativeMethods.PlanAddAddBias(plan, in bd), "PlanAddAddBias");
            }

            void AddLinearWithBias(int seg, int rows, int outCols, int inCols, IntPtr x, string weightPrefix, IntPtr outBuf)
            {
                AddGemm(seg, rows, outCols, inCols, x, weights.GetRequiredWeight($"{weightPrefix}.weight"), outBuf);
                AddBias(seg, rows, outCols, outBuf, weights.GetRequiredWeight($"{weightPrefix}.bias"), outBuf);
            }

            void AddConvRotOrDenseLinear(int seg, int rows, int outCols, int inCols, IntPtr x, IntPtr unusedRot, string weightPrefix, IntPtr outBuf)
            {
                _ = unusedRot;
                if (cfg.PrimaryQuantScheme == MxQuantScheme.Int8ConvRot)
                {
                    // P-08 #1: Fused FWHT-256 + dynamic per-row INT8 quant -> native INT8 Tensor Core GEMM -> I32 dequant
                    MxFwht256QuantI8Desc fq = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8Desc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        InDType = dt,
                        Rows = rows,
                        Cols = inCols,
                        SegmentId = seg,
                        X = x,
                        OutI8 = dXQuantI8,
                        OutScale = dXQuantScale,
                    };
                    Check(MxNativeMethods.PlanAddFwht256QuantI8(plan, in fq), "PlanAddFwht256QuantI8");

                    MxGemmDesc i8mm = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        M = rows,
                        N = outCols,
                        K = inCols,
                        DTypeA = MxDType.I8,
                        DTypeB = MxDType.I8,
                        DTypeC = MxDType.I32,
                        TransA = 0,
                        TransB = 1,
                        QuantScheme = MxQuantScheme.None,
                        SegmentId = seg,
                        Alpha = 1.0f,
                        Beta = 0.0f,
                        A = dXQuantI8,
                        B = weights.GetRequiredWeight($"{weightPrefix}.weight"),
                        C = dGemmI32,
                    };
                    Check(MxNativeMethods.PlanAddGemm(plan, in i8mm), "PlanAddGemm(INT8)");

                    MxDequantI32Desc dq32 = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxDequantI32Desc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        OutDType = dt,
                        Rows = rows,
                        Cols = outCols,
                        SegmentId = seg,
                        CI32 = dGemmI32,
                        XScale = dXQuantScale,
                        WScale = weights.GetRequiredWeight($"{weightPrefix}.weight_scale"),
                        Out = outBuf,
                    };
                    Check(MxNativeMethods.PlanAddDequantI32(plan, in dq32), "PlanAddDequantI32");
                }
                else
                {
                    AddGemm(seg, rows, outCols, inCols, x, weights.GetRequiredWeight($"{weightPrefix}.weight"), outBuf);
                }
            }

            void AddRmsNorm(int seg, int rows, int hidden, IntPtr x, IntPtr w, IntPtr shift, IntPtr scale, IntPtr y)
            {
                MxRmsNormDesc rd = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    Rows = rows,
                    HiddenDim = hidden,
                    SegmentId = seg,
                    Eps = eps,
                    X = x,
                    Weight = w,
                    Shift = shift,
                    Scale = scale,
                    Y = y,
                };
                Check(MxNativeMethods.PlanAddRmsNorm(plan, in rd), "PlanAddRmsNorm");
            }

            void AddResidualGate(int seg, int rows, int hidden, IntPtr x, IntPtr res, IntPtr gate, IntPtr outBuf)
            {
                MxResidualGateDesc rg = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    Rows = rows,
                    HiddenDim = hidden,
                    SegmentId = seg,
                    X = x,
                    Residual = res,
                    Gate = gate,
                    Out = outBuf,
                };
                Check(MxNativeMethods.PlanAddResidualGate(plan, in rg), "PlanAddResidualGate");
            }

            void AddSplitQkv(int seg, int rows, int d, IntPtr qkv, IntPtr q, IntPtr k, IntPtr v)
            {
                MxSplitQkvDesc sq = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    Rows = rows,
                    Dim = d,
                    SegmentId = seg,
                    Qkv = qkv,
                    Q = q,
                    K = k,
                    V = v,
                };
                Check(MxNativeMethods.PlanAddSplitQkv(plan, in sq), "PlanAddSplitQkv");
            }

            void AddRope(int seg, int seq, IntPtr x, IntPtr rope, IntPtr outBuf)
            {
                MxRopeDesc rp = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxRopeDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    SeqLen = seq,
                    NumHeads = heads,
                    HeadDim = headDim,
                    SegmentId = seg,
                    X = x,
                    RopeSinCos = rope,
                    Out = outBuf,
                };
                Check(MxNativeMethods.PlanAddRope(plan, in rp), "PlanAddRope");
            }

            void AddSdpa(int seg, int seq, IntPtr q, IntPtr k, IntPtr v, IntPtr outBuf)
            {
                MxSdpaDesc sd = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxSdpaDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    SeqLen = seq,
                    NumHeads = heads,
                    HeadDim = headDim,
                    SegmentId = seg,
                    Q = q,
                    K = k,
                    V = v,
                    Out = outBuf,
                };
                Check(MxNativeMethods.PlanAddSdpa(plan, in sd), "PlanAddSdpa");
            }

            // === Segment 0: Time embedding + Modulations + Video/Text Embedders ===
            AddLinearWithBias(0, 1, dim, cfg.FreqDim, dTimeEmbIn, "time_embedding.0", dT0);
            MxElemUnaryDesc siluDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = dt,
                SegmentId = 0,
                Count = dim,
                X = dT0,
                Out = dT0,
            };
            Check(MxNativeMethods.PlanAddSilu(plan, in siluDesc), "PlanAddSilu");
            AddLinearWithBias(0, 1, dim, dim, dT0, "time_embedding.2", dT1);
            AddLinearWithBias(0, 1, 6 * dim, dim, dT1, "shared_block_modulation", dMod);
            AddLinearWithBias(0, 1, 2 * dim, dim, dT1, "video_head_modulation", dHeadMod);

            // Video embedder
            AddLinearWithBias(0, imgSeq, dim, cfg.LatentChannels, dLatentIn, "video_embedder", dVideo);

            // Text embedder: proj + 2 BF16 refiner blocks
            AddLinearWithBias(0, textLength, dim, cfg.TextDim, dContextIn, "text_embedder.proj", dText);
            for (int tb = 0; tb < 2; tb++)
            {
                string p = $"text_embedder.blocks.{tb}";
                AddRmsNorm(0, textLength, dim, dText, weights.GetRequiredWeight($"{p}.norm1.weight"), IntPtr.Zero, IntPtr.Zero, dTextTmp);
                AddLinearWithBias(0, textLength, 3 * dim, dim, dTextTmp, $"{p}.qkv", dTextQkv);
                AddSplitQkv(0, textLength, dim, dTextQkv, dTextQ, dTextK, dTextV);
                AddRmsNorm(0, textLength * heads, headDim, dTextQ, weights.GetRequiredWeight($"{p}.q_norm.weight"), IntPtr.Zero, IntPtr.Zero, dTextQ);
                AddRmsNorm(0, textLength * heads, headDim, dTextK, weights.GetRequiredWeight($"{p}.k_norm.weight"), IntPtr.Zero, IntPtr.Zero, dTextK);
                AddRope(0, textLength, dTextQ, dTextRope, dTextQ);
                AddRope(0, textLength, dTextK, dTextRope, dTextK);
                AddSdpa(0, textLength, dTextQ, dTextK, dTextV, dTextTmp);
                AddLinearWithBias(0, textLength, dim, dim, dTextTmp, $"{p}.proj", dTextQ);
                MxElemBinaryDesc resAddQ = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    SegmentId = 0,
                    Count = (long)textLength * dim,
                    A = dText,
                    B = dTextQ,
                    Out = dText,
                };
                Check(MxNativeMethods.PlanAddAddResidual(plan, in resAddQ), "PlanAddAddResidual(text attn)");
                MxElemBinaryDesc resAdd = resAddQ with { B = dTextTmp };

                AddRmsNorm(0, textLength, dim, dText, weights.GetRequiredWeight($"{p}.norm2.weight"), IntPtr.Zero, IntPtr.Zero, dTextTmp);
                AddLinearWithBias(0, textLength, ffnDim, dim, dTextTmp, $"{p}.ffn_up", dTextUp);
                AddLinearWithBias(0, textLength, ffnDim, dim, dTextTmp, $"{p}.ffn_gate", dTextGate);
                MxElemBinaryDesc situPair = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    SegmentId = 0,
                    Count = (long)textLength * ffnDim,
                    A = dTextUp,
                    B = dTextGate,
                    Out = dTextAct,
                };
                Check(MxNativeMethods.PlanAddSituPair(plan, in situPair), "PlanAddSituPair");
                AddLinearWithBias(0, textLength, dim, ffnDim, dTextAct, $"{p}.ffn_down", dTextTmp);
                Check(MxNativeMethods.PlanAddAddResidual(plan, in resAdd), "PlanAddAddResidual(text ffn)");
            }

            // Concat [video, text] -> dX
            MxConcatSeqDesc catDesc = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = dt,
                SegmentId = 0,
                CountA = (long)imgSeq * dim,
                CountB = (long)textLength * dim,
                A = dVideo,
                B = dText,
                Out = dX,
            };
            Check(MxNativeMethods.PlanAddConcatSeq(plan, in catDesc), "PlanAddConcatSeq");

            // === Segments 1..42: 42 Single-Stream Transformer Blocks (A-27) ===
            for (int layer = 0; layer < cfg.NumLayers; layer++)
            {
                if (skipLayers is not null && skipLayers.Contains(layer))
                {
                    continue; // V-07: e.g. skip layer 22 on unconditional CFG branch
                }

                int seg = layer + 1;
                string lp = $"layers.{layer}";

                AddRmsNorm(seg, totalSeq, dim, dX, weights.GetRequiredWeight($"{lp}.norm1.weight"), dShiftA, dScaleA, dY);
                AddConvRotOrDenseLinear(seg, totalSeq, 3 * dim, dim, dY, dYRot, $"{lp}.proj.qkv", dQkv);
                AddSplitQkv(seg, totalSeq, dim, dQkv, dQ, dK, dV);
                AddLoraBypass(seg, totalSeq, dY, $"{lp}.proj.q", dQ);
                AddLoraBypass(seg, totalSeq, dY, $"{lp}.proj.k", dK);
                AddLoraBypass(seg, totalSeq, dY, $"{lp}.proj.v", dV);
                AddRmsNorm(seg, totalSeq * heads, headDim, dQ, weights.GetRequiredWeight($"{lp}.q_norm.weight"), IntPtr.Zero, IntPtr.Zero, dQ);
                AddRmsNorm(seg, totalSeq * heads, headDim, dK, weights.GetRequiredWeight($"{lp}.k_norm.weight"), IntPtr.Zero, IntPtr.Zero, dK);
                AddRope(seg, totalSeq, dQ, dRopeIn, dQ);
                AddRope(seg, totalSeq, dK, dRopeIn, dK);
                AddSdpa(seg, totalSeq, dQ, dK, dV, dAttn);
                AddConvRotOrDenseLinear(seg, totalSeq, dim, dim, dAttn, dAttnRot, $"{lp}.proj.o", dY);
                AddLoraBypass(seg, totalSeq, dAttn, $"{lp}.proj.o", dY);
                AddResidualGate(seg, totalSeq, dim, dX, dY, dGateA, dX);

                AddRmsNorm(seg, totalSeq, dim, dX, weights.GetRequiredWeight($"{lp}.norm2.weight"), dShiftF, dScaleF, dY);
                AddConvRotOrDenseLinear(seg, totalSeq, 2 * ffnDim, dim, dY, dYRot, $"{lp}.proj.ffn_up_gate", dUg);
                AddLoraBypass(seg, totalSeq, dY, $"{lp}.proj.ffn_up_gate", dUg);
                MxSituDesc situDesc = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxSituDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = dt,
                    Rows = totalSeq,
                    FfnDim = ffnDim,
                    SegmentId = seg,
                    UpGate = dUg,
                    Out = dAct,
                };
                Check(MxNativeMethods.PlanAddSitu(plan, in situDesc), "PlanAddSitu");
                AddConvRotOrDenseLinear(seg, totalSeq, dim, ffnDim, dAct, dActRot, $"{lp}.proj.ffn_down", dY);
                AddLoraBypass(seg, totalSeq, dAct, $"{lp}.proj.ffn_down", dY);
                AddResidualGate(seg, totalSeq, dim, dX, dY, dGateF, dX);
            }

            // === Segment 43: Final Video Head ===
            int headSeg = cfg.NumLayers + 1;
            IntPtr dXVideo = Slice(dX, 0UL, (ulong)imgSeq * (ulong)dim * elemBytes);
            AddRmsNorm(headSeg, imgSeq, dim, dXVideo, weights.GetRequiredWeight("final_norm_video.weight"), dHeadShift, dHeadScale, dVideo);
            AddGemm(headSeg, imgSeq, cfg.LatentChannels, dim, dVideo, weights.GetRequiredWeight("final_linear_video.weight"), dLatentOut);

            Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(42-layer DiT)");

            MxPlanInfo info = new()
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo");

            return new MossImageDitPlan(
                ctx, plan, owned,
                dLatentIn, dContextIn, dTimeEmbIn, dRopeIn, dLatentOut,
                info, cfg, latentHeight, latentWidth, textLength);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned)
            {
                _ = MxNativeMethods.BufFree(ctx, b);
            }
            throw;
        }
    }

    /// <summary>
    /// Uploads static per-generation <paramref name="contextBf16"/> and <paramref name="ropeTable"/> once
    /// before a multi-step GPU sampling loop (eliminates redundant PCIe traffic across 8-50 steps).
    /// </summary>
    public void SetStaticInputs(ReadOnlySpan<ushort> contextBf16, ReadOnlySpan<float> ropeTable)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dContextIn, contextBf16), "H2D static context");
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dRopeIn, ropeTable), "H2D static rope");
    }

    /// <summary>
    /// Executes one denoising step asynchronously on GPU using already-populated <see cref="LatentInDeviceBuffer"/>
    /// and static context/RoPE buffers (zero D2H/H2D latent round-trip, zero host sync, C-09).
    /// </summary>
    public void RunStepOnDevice(float timestep)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float[] timeF32 = MossImageEmbeddings.BuildTimestepSinusoid(timestep, Config.FreqDim);
        Span<ushort> timeBf16 = stackalloc ushort[timeF32.Length];
        for (int i = 0; i < timeF32.Length; i++)
        {
            timeBf16[i] = FloatToBf16(timeF32[i]);
        }
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dTimeEmbIn, timeBf16), "H2D timeEmb");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(42-layer DiT on-device)");
    }

    /// <summary>
    /// Runs one denoising evaluation step on the compiled 42-layer DiT Plan.
    /// Inputs/outputs are BF16 bit-patterns (<see cref="ushort"/>); RoPE is F32.
    /// </summary>
    public ushort[] RunStep(
        ReadOnlySpan<ushort> latentBf16,
        ReadOnlySpan<ushort> contextBf16,
        float timestep,
        ReadOnlySpan<float> ropeTable)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        float[] timeF32 = MossImageEmbeddings.BuildTimestepSinusoid(timestep, Config.FreqDim);
        ushort[] timeBf16 = new ushort[timeF32.Length];
        for (int i = 0; i < timeF32.Length; i++)
        {
            timeBf16[i] = FloatToBf16(timeF32[i]);
        }

        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dLatentIn, latentBf16), "H2D latent");
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dContextIn, contextBf16), "H2D context");
        Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _dTimeEmbIn, timeBf16), "H2D timeEmb");
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dRopeIn, ropeTable), "H2D rope");

        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(42-layer DiT)");

        ushort[] output = new ushort[LatentHeight * LatentWidth * Config.LatentChannels];
        Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, output, _dLatentOut), "D2H latentOut");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync");
        return output;
    }

    /// <summary>Converts an IEEE FP32 value to BF16 (round-to-nearest-even).</summary>
    public static ushort FloatToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint lsb = (bits >> 16) & 1u;
        return (ushort)((bits + 0x7FFFu + lsb) >> 16);
    }

    /// <summary>Converts a BF16 bit-pattern to IEEE FP32.</summary>
    public static float Bf16ToFloat(ushort value) => BitConverter.UInt32BitsToSingle((uint)value << 16);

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
