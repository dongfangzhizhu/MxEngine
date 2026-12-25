using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music-V1-Flash DiT (docs/model-spec/ace-music.md §5): 24 hybrid Qwen3.5 layers with
/// bidirectional GQA / GatedDeltaNet, reverse-sequence linear layers (i % 4 == 1) and
/// RefinerBlock cross-attention (i &gt;= 18) over 16 refiner slots.
/// </summary>
public sealed class AceDiTPlan : IDisposable
{
    public const int Hidden = 2048;
    public const int MlpDim = 6144;
    public const int LatentDim = 128;
    public const int NumLayers = 24;
    public const int ConvDim = 6144;
    public const int ValueDim = 2048;
    public const int QHeads = 8;
    public const int KvHeads = 2;
    public const int HeadDim = 256;
    public const int RefinerHeads = 16;
    public const int RefinerWidth = 128;
    public const int RefinerSlots = 16;
    public const int TextDim = 1024;
    public const int PrepareCols = 6144;
    public const int ProjInCols = 8192;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _preparePlan;
    private readonly MxPlanHandle _forwardPlan;
    private readonly List<IntPtr> _owned = [];

    private readonly IntPtr _dPromptIn, _dLyricIn, _dPromptProj, _dLyricProj, _dTextRows, _dText;
    private readonly IntPtr _dSrc, _dMaskIds, _dMaskOut, _dTimeIds, _dTimeOut, _dSrcProj, _dFixed;
    private readonly IntPtr _dCodeIds, _dMusicEmb, _dMusic;
    private readonly IntPtr _dAudioIn, _dTimeEmbIn, _dTargetProj, _dCatIn, _dProjIn, _dAudio;
    private readonly IntPtr _dTimeHid, _dTimeRow;
    private readonly IntPtr _dH, _dFlip, _dNorm, _dProj, _dConv, _dZ, _dA, _dB, _dAttn, _dMixOut;
    private readonly IntPtr _dQGate, _dKIn, _dVIn, _dGqaOut, _dQRot, _dKCache, _dVCache;
    private readonly IntPtr _dQFull, _dQFullFlip, _dQAudio, _dUpdate, _dFlipMix;
    private readonly IntPtr _dGate, _dUp, _dSw, _dMlp;
    private readonly IntPtr _dFinalNorm, _dProjOut, _dOut;
    private readonly IntPtr _dActI8, _dActScale, _dGemm;
    private readonly IntPtr[] _dConvStates = new IntPtr[NumLayers];
    private readonly IntPtr[] _dRecStates = new IntPtr[NumLayers];
    private readonly IntPtr[] _dRefScaleVec = new IntPtr[NumLayers];
    private readonly IntPtr[] _refKeyViews = new IntPtr[NumLayers];
    private readonly IntPtr[] _refValViews = new IntPtr[NumLayers];
    private readonly Dictionary<int, IntPtr> _capture = new();
    private readonly int _seqLenForCapture;
    private readonly byte[] _zeroConvState;
    private readonly byte[] _zeroRecState;
    private readonly int[] _codeIds;
    private bool _disposed;

    /// <summary>Number of latent frames per generation.</summary>
    public int Frames { get; }
    /// <summary>Padded frame count (<c>frames + frames % 2</c>).</summary>
    public int PaddedFrames { get; }
    /// <summary>Prompt token count.</summary>
    public int PromptLen { get; }
    /// <summary>Lyric token count.</summary>
    public int LyricLen { get; }
    /// <summary>Total sequence length including text, time and audio rows.</summary>
    public int SeqLen { get; }
    /// <summary>Row index of the first audio token.</summary>
    public int AudioStart { get; }

    private AceDiTPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle preparePlan,
        MxPlanHandle forwardPlan,
        int frames, int promptLen, int lyricLen,
        List<IntPtr> owned,
        IntPtr dPromptIn, IntPtr dLyricIn, IntPtr dPromptProj, IntPtr dLyricProj, IntPtr dTextRows, IntPtr dText,
        IntPtr dSrc, IntPtr dMaskIds, IntPtr dMaskOut, IntPtr dTimeIds, IntPtr dTimeOut, IntPtr dSrcProj, IntPtr dFixed,
        IntPtr dCodeIds, IntPtr dMusicEmb, IntPtr dMusic,
        IntPtr dAudioIn, IntPtr dTimeEmbIn, IntPtr dTargetProj, IntPtr dCatIn, IntPtr dProjIn, IntPtr dAudio,
        IntPtr dTimeHid, IntPtr dTimeRow,
        IntPtr dH, IntPtr dFlip, IntPtr dNorm, IntPtr dProj, IntPtr dConv, IntPtr dZ, IntPtr dA, IntPtr dB, IntPtr dAttn, IntPtr dMixOut,
        IntPtr dQGate, IntPtr dKIn, IntPtr dVIn, IntPtr dGqaOut, IntPtr dQRot, IntPtr dKCache, IntPtr dVCache,
        IntPtr dQFull, IntPtr dQFullFlip, IntPtr dQAudio, IntPtr dUpdate, IntPtr dFlipMix,
        IntPtr dGate, IntPtr dUp, IntPtr dSw, IntPtr dMlp,
        IntPtr dFinalNorm, IntPtr dProjOut, IntPtr dOut,
        IntPtr dActI8, IntPtr dActScale, IntPtr dGemm,
        IntPtr[] dConvStates, IntPtr[] dRecStates, IntPtr[] dRefScaleVec, IntPtr[] refKeyViews, IntPtr[] refValViews,
        byte[] zeroConvState, byte[] zeroRecState, int[] codeIds, Dictionary<int, IntPtr> capture, int seqLenForCapture)
    {
        _ctx = ctx; _weights = weights; _preparePlan = preparePlan; _forwardPlan = forwardPlan;
        Frames = frames; PaddedFrames = frames + (frames % 2); PromptLen = promptLen; LyricLen = lyricLen;
        SeqLen = promptLen + lyricLen + 2 + PaddedFrames;
        AudioStart = promptLen + lyricLen + 2;
        _owned = owned;
        _capture = capture;
        _seqLenForCapture = seqLenForCapture;
        _dPromptIn = dPromptIn; _dLyricIn = dLyricIn; _dPromptProj = dPromptProj; _dLyricProj = dLyricProj; _dTextRows = dTextRows; _dText = dText;
        _dSrc = dSrc; _dMaskIds = dMaskIds; _dMaskOut = dMaskOut; _dTimeIds = dTimeIds; _dTimeOut = dTimeOut; _dSrcProj = dSrcProj; _dFixed = dFixed;
        _dCodeIds = dCodeIds; _dMusicEmb = dMusicEmb; _dMusic = dMusic;
        _dAudioIn = dAudioIn; _dTimeEmbIn = dTimeEmbIn; _dTargetProj = dTargetProj; _dCatIn = dCatIn; _dProjIn = dProjIn; _dAudio = dAudio;
        _dTimeHid = dTimeHid; _dTimeRow = dTimeRow;
        _dH = dH; _dFlip = dFlip; _dNorm = dNorm; _dProj = dProj; _dConv = dConv; _dZ = dZ; _dA = dA; _dB = dB; _dAttn = dAttn; _dMixOut = dMixOut;
        _dQGate = dQGate; _dKIn = dKIn; _dVIn = dVIn; _dGqaOut = dGqaOut; _dQRot = dQRot; _dKCache = dKCache; _dVCache = dVCache;
        _dQFull = dQFull; _dQFullFlip = dQFullFlip; _dQAudio = dQAudio; _dUpdate = dUpdate; _dFlipMix = dFlipMix;
        _dGate = dGate; _dUp = dUp; _dSw = dSw; _dMlp = dMlp;
        _dFinalNorm = dFinalNorm; _dProjOut = dProjOut; _dOut = dOut;
        _dActI8 = dActI8; _dActScale = dActScale; _dGemm = dGemm;
        _dConvStates = dConvStates; _dRecStates = dRecStates; _dRefScaleVec = dRefScaleVec;
        _refKeyViews = refKeyViews; _refValViews = refValViews;
        _zeroConvState = zeroConvState; _zeroRecState = zeroRecState; _codeIds = codeIds;
    }

    /// <summary>Tensor filter matching the DiT weights (<c>model.diffusion_model.*</c>).</summary>
    public static bool WeightFilter(string name) => name.StartsWith("model.diffusion_model.", StringComparison.Ordinal);

    /// <summary>
    /// Builds the sinusoidal timestep embedding (docs/model-spec/ace-music.md §5):
    /// <c>cos/sin(t * exp(-ln(10000) * j / (dim/2)))</c> in BF16.
    /// </summary>
    public static ushort[] BuildTimestepEmbeddingBf16(float t, int dim = 256)
    {
        if (dim <= 0 || (dim & 1) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dim), "Timestep embedding dimension must be a positive even number.");
        }
        int half = dim / 2;
        var bf16 = new ushort[dim];
        for (int j = 0; j < half; j++)
        {
            double freq = Math.Exp(-Math.Log(10000.0) * j / half);
            double arg = t * freq;
            bf16[j] = ConvRotPlanOps.FloatToBf16((float)Math.Cos(arg));
            bf16[half + j] = ConvRotPlanOps.FloatToBf16((float)Math.Sin(arg));
        }
        return bf16;
    }

    private const string Prefix = "model.diffusion_model.";

    /// <summary>Compiles the prepare + forward plans for a fixed (frames, promptLen, lyricLen) shape.</summary>
    public static AceDiTPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int frames,
        int promptLen,
        int lyricLen,
        bool enableCudaGraph = true,
        IReadOnlyCollection<int>? debugCaptureLayers = null)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        if (frames <= 0 || promptLen <= 0 || lyricLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(frames), "frames/promptLen/lyricLen must be positive.");

        int padded = frames + (frames % 2);
        int textRows = promptLen + lyricLen + 1;
        int seqLen = textRows + 1 + padded;
        int audioStart = textRows + 1; // context + time row precede the audio rows
        int S = padded;
        int L = seqLen;

        var owned = new List<IntPtr>();
        IntPtr Alloc(ulong bytes)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr b), "BufAlloc");
            owned.Add(b);
            return b;
        }
        const ulong bf16 = 2UL;
        ulong su = (ulong)S, lu = (ulong)L, tu = (ulong)textRows;

        // Prepare buffers
        IntPtr dPromptIn = Alloc((ulong)promptLen * TextDim * bf16);
        IntPtr dLyricIn = Alloc((ulong)lyricLen * TextDim * bf16);
        IntPtr dPromptProj = Alloc((ulong)promptLen * Hidden * bf16);
        IntPtr dLyricProj = Alloc((ulong)lyricLen * Hidden * bf16);
        IntPtr dTextRows = Alloc((ulong)(promptLen + lyricLen) * Hidden * bf16);
        IntPtr dText = Alloc(tu * Hidden * bf16);
        IntPtr dSrc = Alloc(su * LatentDim * bf16);
        IntPtr dMaskIds = Alloc(su * sizeof(int));
        IntPtr dMaskOut = Alloc(su * Hidden * bf16);
        IntPtr dTimeIds = Alloc(su * sizeof(int));
        IntPtr dTimeOut = Alloc(su * Hidden * bf16);
        IntPtr dSrcProj = Alloc(su * Hidden * bf16);
        IntPtr dFixed = Alloc(su * PrepareCols * bf16);
        IntPtr dCodeIds = Alloc(su * sizeof(int));
        IntPtr dMusicEmb = Alloc(su * 512 * bf16);
        IntPtr dMusic = Alloc(su * Hidden * bf16);

        // Forward buffers
        IntPtr dAudioIn = Alloc(su * LatentDim * bf16);
        IntPtr dTimeEmbIn = Alloc(256 * bf16);
        IntPtr dTargetProj = Alloc(su * Hidden * bf16);
        IntPtr dCatIn = Alloc(su * ProjInCols * bf16);
        IntPtr dProjIn = Alloc(su * Hidden * bf16);
        IntPtr dAudio = Alloc(su * Hidden * bf16);
        IntPtr dTimeHid = Alloc(Hidden * bf16);
        IntPtr dTimeRow = Alloc(Hidden * bf16);
        IntPtr dH = Alloc(lu * Hidden * bf16);
        IntPtr dFlip = Alloc(lu * Hidden * bf16);
        IntPtr dNorm = Alloc(lu * Hidden * bf16);
        IntPtr dProj = Alloc(lu * ConvDim * bf16);
        IntPtr dConv = Alloc(lu * ConvDim * bf16);
        IntPtr dZ = Alloc(lu * ValueDim * bf16);
        IntPtr dA = Alloc(lu * 16 * bf16);
        IntPtr dB = Alloc(lu * 16 * bf16);
        IntPtr dAttn = Alloc(lu * ValueDim * bf16);
        IntPtr dMixOut = Alloc(lu * Hidden * bf16);
        IntPtr dQGate = Alloc(lu * (QHeads * 2 * HeadDim) * bf16);
        IntPtr dKIn = Alloc(lu * (KvHeads * HeadDim) * bf16);
        IntPtr dVIn = Alloc(lu * (KvHeads * HeadDim) * bf16);
        IntPtr dGqaOut = Alloc(lu * ValueDim * bf16);
        IntPtr dQRot = Alloc(lu * Hidden * bf16);
        IntPtr dKCache = Alloc(lu * KvHeads * HeadDim * bf16);
        IntPtr dVCache = Alloc(lu * KvHeads * HeadDim * bf16);
        IntPtr dQFull = Alloc(lu * ValueDim * bf16);
        IntPtr dQFullFlip = Alloc(lu * ValueDim * bf16);
        IntPtr dQAudio = Alloc(su * ValueDim * bf16);
        IntPtr dUpdate = Alloc(su * Hidden * bf16);
        IntPtr dFlipMix = Alloc(lu * Hidden * bf16);
        IntPtr dGate = Alloc(lu * MlpDim * bf16);
        IntPtr dUp = Alloc(lu * MlpDim * bf16);
        IntPtr dSw = Alloc(lu * MlpDim * bf16);
        IntPtr dMlp = Alloc(lu * Hidden * bf16);
        IntPtr dFinalNorm = Alloc((ulong)frames * Hidden * bf16);
        IntPtr dProjOut = Alloc((ulong)frames * Hidden * bf16);
        IntPtr dOut = Alloc((ulong)frames * LatentDim * bf16);
        IntPtr dActI8 = Alloc(lu * ConvDim);
        IntPtr dActScale = Alloc(lu * sizeof(float));
        IntPtr dGemm = Alloc(lu * ConvDim * sizeof(int));

        IntPtr[] convStates = new IntPtr[NumLayers];
        IntPtr[] recStates = new IntPtr[NumLayers];
        IntPtr[] refScaleVec = new IntPtr[NumLayers];
        IntPtr[] refKeyViews = new IntPtr[NumLayers];
        IntPtr[] refValViews = new IntPtr[NumLayers];
        for (int i = 0; i < NumLayers; i++)
        {
            convStates[i] = IntPtr.Zero;
            recStates[i] = IntPtr.Zero;
            refScaleVec[i] = IntPtr.Zero;
            refKeyViews[i] = IntPtr.Zero;
            refValViews[i] = IntPtr.Zero;
        }
        byte[] zeroConv = new byte[ConvDim * 3 * 2];
        byte[] zeroRec = new byte[16 * 128 * 128 * 4];
        var capture = new Dictionary<int, IntPtr>();
        if (debugCaptureLayers is not null)
        {
            foreach (int id in debugCaptureLayers) capture[id] = Alloc(lu * Hidden * bf16);
        }

        // Per-layer streaming states for GatedDeltaNet layers and refiner bank weights/scales.
        var refScaleHost = new ushort[NumLayers][];
        for (int i = 0; i < NumLayers; i++)
        {
            if (!AceMusicConstants.IsSelfAttentionLayer(i))
            {
                convStates[i] = Alloc((ulong)ConvDim * 3 * bf16);
                recStates[i] = Alloc(16UL * 128 * 128 * sizeof(float));
            }
            if (i >= 18)
            {
                string lp0 = $"{Prefix}layers.{i}";
                refKeyViews[i] = weights.GetRequiredWeight(lp0 + ".refiner_key");
                refValViews[i] = weights.GetRequiredWeight(lp0 + ".refiner_value");
                float scale = ReadWeightFloat(ctx, weights, lp0 + ".refiner_scale");
                ushort sb = ConvRotPlanOps.FloatToBf16(scale);
                var vec = new ushort[Hidden];
                Array.Fill(vec, sb);
                refScaleVec[i] = Alloc(Hidden * bf16);
                refScaleHost[i] = vec;
            }
        }

        // Precompute per-shape constant host inputs: silence source rows, mask ids, time ids.
        var maskIds = new int[S];
        var timeIds = new int[S];
        for (int p = 0; p < S; p++)
        {
            maskIds[p] = p < frames ? 1 : 0;
            timeIds[p] = (p % 5 == 0) ? Math.Min(p / 5 + 1, 4095) : 0;
        }
        ushort[] srcBf16 = ReadWeightFloatsAsBf16(ctx, weights, Prefix + "silence_latents", 0, S * LatentDim);
        ushort[]? tailBf16 = null;
        if ((frames & 1) == 1)
        {
            // The odd-frame tail is silence_latents[0][frames], which equals prepare row `frames` of dSrc.
            tailBf16 = new ushort[LatentDim];
            Array.Copy(srcBf16, frames * LatentDim, tailBf16, 0, LatentDim);
        }

        MxPlanHandle? preparePlan = null;
        MxPlanHandle? forwardPlan = null;
        try
        {
            // ---------------- Prepare plan ----------------
            ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out preparePlan), "PlanCreate(DiT prepare)");
            int pseg = 0;
            void AddBf16LinWithBias(MxPlanHandle pl, IntPtr x, string keyPrefix, IntPtr y, int rows, int inDim, int outDim, int seg, bool bias)
            {
                ConvRotPlanOps.AddBf16Gemm(pl, x, weights.GetRequiredWeight(keyPrefix + ".weight"), y, rows, outDim, inDim, seg, keyPrefix);
                if (bias)
                {
                    var b = new MxAddBiasDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        DType = MxDType.BF16,
                        Rows = rows,
                        Cols = outDim,
                        SegmentId = seg,
                        X = y,
                        Bias = weights.GetRequiredWeight(keyPrefix + ".bias"),
                        Out = y,
                    };
                    ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddBias(pl, in b), keyPrefix + ".bias");
                }
            }
            void AddConcatRows(MxPlanHandle pl, IntPtr a, long countA, IntPtr b, long countB, IntPtr outBuf, int seg)
            {
                var c = new MxConcatSeqDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    CountA = countA,
                    CountB = countB,
                    A = a,
                    B = b,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(pl, in c), "concat_seq");
            }
            void AddEmbed(MxPlanHandle pl, IntPtr ids, IntPtr table, IntPtr outBuf, int rows, int dim, int vocab, int seg)
            {
                var e = new MxEmbedBf16Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = rows,
                    Dim = dim,
                    VocabSize = vocab,
                    Base = 0,
                    SegmentId = seg,
                    Ids = ids,
                    Table = table,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddEmbedBf16(pl, in e), "embed_bf16");
            }

            AddBf16LinWithBias(preparePlan, dPromptIn, Prefix + "prompt_proj", dPromptProj, promptLen, TextDim, Hidden, pseg, bias: true);
            AddBf16LinWithBias(preparePlan, dLyricIn, Prefix + "lyric_proj", dLyricProj, lyricLen, TextDim, Hidden, pseg, bias: true);
            AddConcatRows(preparePlan, dPromptProj, (long)promptLen * Hidden, dLyricProj, (long)lyricLen * Hidden, dTextRows, pseg);
            AddConcatRows(preparePlan, dTextRows, (long)(promptLen + lyricLen) * Hidden, weights.GetRequiredWeight(Prefix + "vocal_ref_encoder.null_token"), Hidden, dText, pseg);

            AddBf16LinWithBias(preparePlan, dSrc, Prefix + "src_proj", dSrcProj, S, LatentDim, Hidden, pseg, bias: true);
            AddEmbed(preparePlan, dMaskIds, weights.GetRequiredWeight(Prefix + "embeddings.mask_embed.weight"), dMaskOut, S, Hidden, 2, pseg);
            AddEmbed(preparePlan, dTimeIds, weights.GetRequiredWeight(Prefix + "embeddings.time_embed.weight"), dTimeOut, S, Hidden, 4096, pseg);
            {
                var cc = new MxConcatColsDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConcatColsDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = S,
                    TotalCols = PrepareCols,
                    NumSrc = 3,
                    SegmentId = pseg,
                    SrcCol0 = Hidden,
                    SrcCol1 = Hidden,
                    SrcCol2 = Hidden,
                    SrcCol3 = 0,
                    Src0 = dSrcProj,
                    Src1 = dMaskOut,
                    Src2 = dTimeOut,
                    Src3 = IntPtr.Zero,
                    Out = dFixed,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatCols(preparePlan, in cc), "concat_cols(fixed)");
            }
            AddEmbed(preparePlan, dCodeIds, weights.GetRequiredWeight(Prefix + "embeddings.hk_music_token_embed.weight"), dMusicEmb, S, 512, 32768, pseg);
            AddBf16LinWithBias(preparePlan, dMusicEmb, Prefix + "embeddings.hk_music_token_pair_proj", dMusic, S, 512, Hidden, pseg, bias: false);

            // Upload constants and zero ids before PlanCompile: with CUDA Graph enabled PlanCompile
            // executes the plan eagerly once, and these buffers must hold valid data for that run.
            var zeroIds = new int[S];
            var zeroPrompt = new ushort[promptLen * TextDim];
            var zeroLyric = new ushort[lyricLen * TextDim];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dSrc, (ReadOnlySpan<ushort>)srcBf16), "H2D(src)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dMaskIds, (ReadOnlySpan<int>)maskIds), "H2D(mask_ids)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dTimeIds, (ReadOnlySpan<int>)timeIds), "H2D(time_ids)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dCodeIds, (ReadOnlySpan<int>)zeroIds), "H2D(zero code ids)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dPromptIn, (ReadOnlySpan<ushort>)zeroPrompt), "H2D(zero prompt)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dLyricIn, (ReadOnlySpan<ushort>)zeroLyric), "H2D(zero lyric)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(prepare const)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(preparePlan, enableCudaGraph), "PlanCompile(DiT prepare)");

            // ---------------- Forward plan ----------------
            ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out forwardPlan), "PlanCreate(DiT forward)");
            int seg = 0;
            void Rms(IntPtr x, string key, IntPtr y, int rows, int segId)
            {
                var d = new MxRmsNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    HiddenDim = Hidden,
                    SegmentId = segId,
                    Eps = AceMusicConstants.RmsNormEps,
                    X = x,
                    Weight = weights.GetRequiredWeight(key),
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddRmsNormUnitOffset(plan: forwardPlan, in d), $"rmsnorm({key})");
            }
            void Lin(IntPtr x, string keyPrefix, IntPtr y, int rows, int inDim, int outDim, int segId)
                => ConvRotPlanOps.AddConvRotLinear(forwardPlan, weights, keyPrefix, x, y, dActI8, dActScale, dGemm, rows, inDim, outDim, segId);
            void Bf16Lin(IntPtr x, string keyPrefix, IntPtr y, int rows, int inDim, int outDim, int segId, bool bias)
                => AddBf16LinWithBias(forwardPlan, x, keyPrefix, y, rows, inDim, outDim, segId, bias);
            void Residual(IntPtr a, IntPtr b, IntPtr dst, long count, int segId)
                => ConvRotPlanOps.AddResidual(forwardPlan, a, b, dst, count, segId);
            void Flip(IntPtr src, IntPtr dst, int segId)
            {
                var f = new MxSeqFlipDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxSeqFlipDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = L,
                    Width = Hidden,
                    SegmentId = segId,
                    X = src,
                    Out = dst,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSeqFlip(forwardPlan, in f), "seq_flip");
            }
            void Swiglu(IntPtr gate, IntPtr up, IntPtr outBuf, int rows, int segId)
            {
                var sw = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = segId,
                    Count = (long)rows * MlpDim,
                    A = gate,
                    B = up,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSwigluPair(forwardPlan, in sw), "swiglu_pair");
            }
            void AddMlp(IntPtr x, string lp, int segId)
            {
                Rms(x, lp + ".post_attention_layernorm.weight", dNorm, L, segId);
                Lin(dNorm, lp + ".mlp.gate_proj", dGate, L, Hidden, MlpDim, segId);
                Lin(dNorm, lp + ".mlp.up_proj", dUp, L, Hidden, MlpDim, segId);
                Swiglu(dGate, dUp, dSw, L, segId);
                Lin(dSw, lp + ".mlp.down_proj", dMlp, L, MlpDim, Hidden, segId);
                Residual(x, dMlp, x, (long)L * Hidden, segId);
            }
            int curLayer = -1;
            void RefinerUpdate(IntPtr mixBuf, int layer, int segId)
            {
                ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, mixBuf, (ulong)audioStart * Hidden * bf16, su * Hidden * bf16, out IntPtr audioView), "BufSlice(mix_audio)");
                owned.Add(audioView);
                var rg = new MxResidualGateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = S,
                    HiddenDim = Hidden,
                    SegmentId = segId,
                    X = audioView,
                    Residual = dUpdate,
                    Gate = refScaleVec[layer],
                    Out = audioView,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddResidualGate(forwardPlan, in rg), "residual_gate(refiner)");
            }
            void AddDeltaMix(IntPtr normIn, string ap, int segId, bool extractQ, IntPtr qOut)
            {
                Lin(normIn, ap + ".in_proj_qkv", dProj, L, Hidden, ConvDim, segId);
                Lin(normIn, ap + ".in_proj_z", dZ, L, Hidden, ValueDim, segId);
                Bf16Lin(normIn, ap + ".in_proj_a", dA, L, Hidden, 16, segId, bias: false);
                Bf16Lin(normIn, ap + ".in_proj_b", dB, L, Hidden, 16, segId, bias: false);
                var conv = new MxConv1dK4StateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv1dK4StateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = L,
                    Channels = ConvDim,
                    SegmentId = segId,
                    X = dProj,
                    Weight = weights.GetRequiredWeight(ap + ".conv1d.weight"),
                    State = convStates[curLayer],
                    Out = dConv,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv1dK4State(forwardPlan, in conv), "conv1d_k4_state");
                var dn = new MxDeltaNetStateDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxDeltaNetStateDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = L,
                    SegmentId = segId,
                    QkvConv = dConv,
                    ZGate = dZ,
                    AIn = dA,
                    BIn = dB,
                    ALog = weights.GetRequiredWeight(ap + ".A_log"),
                    DtBias = weights.GetRequiredWeight(ap + ".dt_bias"),
                    NormW = weights.GetRequiredWeight(ap + ".norm.weight"),
                    State = recStates[curLayer],
                    Out = dAttn,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddDeltaNetState(forwardPlan, in dn), "deltanet_state");
                Lin(dAttn, ap + ".out_proj", dMixOut, L, ValueDim, Hidden, segId);
                if (extractQ)
                {
                    var cs = new MxCopySubmatrixDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        Rows = L,
                        Cols = ValueDim,
                        SrcStrideCols = ConvDim,
                        SrcRowOffset = 0,
                        SrcColOffset = 0,
                        SegmentId = segId,
                        Src = dConv,
                        Out = qOut,
                    };
                    ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(forwardPlan, in cs), "copy_submatrix(q)");
                }
            }
            void AddGqaMix(IntPtr normIn, string ap, int segId, bool bidirectional, bool emitQRot, IntPtr qRotOut)
            {
                Lin(normIn, ap + ".q_proj", dQGate, L, Hidden, QHeads * 2 * HeadDim, segId);
                Lin(normIn, ap + ".k_proj", dKIn, L, Hidden, KvHeads * HeadDim, segId);
                Lin(normIn, ap + ".v_proj", dVIn, L, Hidden, KvHeads * HeadDim, segId);
                var gqa = new MxGqaAttnCacheDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxGqaAttnCacheDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = L,
                    StartPos = 0,
                    Capacity = L,
                    Causal = bidirectional ? 0 : 1,
                    SegmentId = segId,
                    QAndGate = dQGate,
                    KIn = dKIn,
                    VIn = dVIn,
                    QNormW = weights.GetRequiredWeight(ap + ".q_norm.weight"),
                    KNormW = weights.GetRequiredWeight(ap + ".k_norm.weight"),
                    KCache = dKCache,
                    VCache = dVCache,
                    Out = dGqaOut,
                    QRotOut = emitQRot ? qRotOut : IntPtr.Zero,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddGqaAttnCache(forwardPlan, in gqa), "gqa_attn_cache");
                Lin(dGqaOut, ap + ".o_proj", dMixOut, L, ValueDim, Hidden, segId);
            }

            // 1. Audio embedding + proj_in + music
            Bf16Lin(dAudioIn, Prefix + "target_proj", dTargetProj, S, LatentDim, Hidden, seg, bias: true);
            {
                var cc = new MxConcatColsDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConcatColsDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = S,
                    TotalCols = ProjInCols,
                    NumSrc = 2,
                    SegmentId = seg,
                    SrcCol0 = Hidden,
                    SrcCol1 = PrepareCols,
                    SrcCol2 = 0,
                    SrcCol3 = 0,
                    Src0 = dTargetProj,
                    Src1 = dFixed,
                    Src2 = IntPtr.Zero,
                    Src3 = IntPtr.Zero,
                    Out = dCatIn,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatCols(forwardPlan, in cc), "concat_cols(proj_in)");
            }
            Bf16Lin(dCatIn, Prefix + "proj_in", dProjIn, S, ProjInCols, Hidden, seg, bias: true);
            Residual(dProjIn, dMusic, dAudio, (long)S * Hidden, seg);

            // 2. timestep mlp (1 row)
            Bf16Lin(dTimeEmbIn, Prefix + "t_embed.mlp.0", dTimeHid, 1, 256, Hidden, seg, bias: true);
            {
                var silu = new MxElemUnaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    Count = Hidden,
                    X = dTimeHid,
                    Out = dTimeHid,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddSilu(forwardPlan, in silu), "silu(t_embed)");
            }
            Bf16Lin(dTimeHid, Prefix + "t_embed.mlp.2", dTimeRow, 1, Hidden, Hidden, seg, bias: true);

            // 3. h = concat(context, time, audio)
            // Stage context+time into dFlip (L rows), then concat with audio into dH.
            {
                var c1 = new MxConcatSeqDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    CountA = (long)textRows * Hidden,
                    CountB = Hidden,
                    A = dText,
                    B = dTimeRow,
                    Out = dFlip,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(forwardPlan, in c1), "concat_seq(text+time)");
            }
            {
                var c2 = new MxConcatSeqDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    CountA = (long)(textRows + 1) * Hidden,
                    CountB = (long)S * Hidden,
                    A = dFlip,
                    B = dAudio,
                    Out = dH,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConcatSeq(forwardPlan, in c2), "concat_seq(h)");
            }

            // 4. layers
            void CaptureH(int id, int segId)
            {
                if (!capture.TryGetValue(id, out IntPtr cap)) return;
                var cs = new MxCopySubmatrixDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = L,
                    Cols = Hidden,
                    SrcStrideCols = Hidden,
                    SrcRowOffset = 0,
                    SrcColOffset = 0,
                    SegmentId = segId,
                    Src = dH,
                    Out = cap,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddCopySubmatrix(forwardPlan, in cs), $"capture({id})");
            }
            CaptureH(-1, seg);
            for (int i = 0; i < NumLayers; i++)
            {
                curLayer = i;
                seg++;
                string lp = $"{Prefix}layers.{i}";
                bool reverse = (i % 4) == 1;
                if (i < 18)
                {
                    IntPtr x = dH;
                    if (reverse)
                    {
                        Flip(dH, dFlip, seg);
                        x = dFlip;
                    }
                    Rms(x, lp + ".input_layernorm.weight", dNorm, L, seg);
                    if (!AceMusicConstants.IsSelfAttentionLayer(i))
                        AddDeltaMix(dNorm, lp + ".linear_attn", seg, extractQ: false, IntPtr.Zero);
                    else
                        AddGqaMix(dNorm, lp + ".self_attn", seg, bidirectional: true, emitQRot: false, IntPtr.Zero);
                    Residual(x, dMixOut, x, (long)L * Hidden, seg);
                    AddMlp(x, lp, seg);
                    if (reverse) Flip(dFlip, dH, seg);
                }
                else
                {
                    // RefinerBlock
                    IntPtr mixBuf;
                    IntPtr qFull;
                    if (!AceMusicConstants.IsSelfAttentionLayer(i))
                    {
                        if (reverse)
                        {
                            Flip(dH, dFlip, seg);
                            Rms(dFlip, lp + ".input_layernorm.weight", dNorm, L, seg);
                        }
                        else
                        {
                            Rms(dH, lp + ".input_layernorm.weight", dNorm, L, seg);
                        }
                        AddDeltaMix(dNorm, lp + ".linear_attn", seg, extractQ: true, qOut: dQFull);
                        if (reverse)
                        {
                            Flip(dMixOut, dFlipMix, seg);
                            Flip(dQFull, dQFullFlip, seg);
                            mixBuf = dFlipMix;
                            qFull = dQFullFlip;
                        }
                        else
                        {
                            mixBuf = dMixOut;
                            qFull = dQFull;
                        }
                        // q_audio view: rows [audioStart, L) of qFull
                        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, qFull, (ulong)audioStart * ValueDim * bf16, su * ValueDim * bf16, out IntPtr qAudioView), "BufSlice(q_audio)");
                        owned.Add(qAudioView);
                        var attn = new MxCrossAttnDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            DType = MxDType.BF16,
                            SeqQ = S,
                            SeqKv = RefinerSlots,
                            NumHeads = RefinerHeads,
                            HeadDim = RefinerWidth,
                            SegmentId = seg,
                            Scale = 1.0f / MathF.Sqrt(RefinerWidth),
                            Q = qAudioView,
                            K = refKeyViews[i],
                            V = refValViews[i],
                            Out = dUpdate,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddCrossAttn(forwardPlan, in attn), "cross_attn(refiner)");
                        RefinerUpdate(mixBuf, i, seg);
                    }
                    else
                    {
                        Rms(dH, lp + ".input_layernorm.weight", dNorm, L, seg);
                        AddGqaMix(dNorm, lp + ".self_attn", seg, bidirectional: true, emitQRot: true, qRotOut: dQRot);
                        mixBuf = dMixOut;
                        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dQRot, (ulong)audioStart * Hidden * bf16, su * Hidden * bf16, out IntPtr qAudioView), "BufSlice(q_audio_self)");
                        owned.Add(qAudioView);
                        var attn = new MxCrossAttnDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            DType = MxDType.BF16,
                            SeqQ = S,
                            SeqKv = RefinerSlots,
                            NumHeads = QHeads,
                            HeadDim = HeadDim,
                            SegmentId = seg,
                            Scale = 1.0f / MathF.Sqrt(HeadDim),
                            Q = qAudioView,
                            K = refKeyViews[i],
                            V = refValViews[i],
                            Out = dUpdate,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddCrossAttn(forwardPlan, in attn), "cross_attn(refiner_self)");
                        RefinerUpdate(mixBuf, i, seg);
                    }
                    Residual(dH, mixBuf, dH, (long)L * Hidden, seg);
                    AddMlp(dH, lp, seg);
                }
                CaptureH(i, seg);
            }

            // 5. final norm + proj_out + flow_head on audio rows only
            seg++;
            ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dH, (ulong)audioStart * Hidden * bf16, (ulong)frames * Hidden * bf16, out IntPtr hAudioView), "BufSlice(h_audio)");
            owned.Add(hAudioView);
            Rms(hAudioView, Prefix + "final_norm.weight", dFinalNorm, frames, seg);
            Bf16Lin(dFinalNorm, Prefix + "proj_out", dProjOut, frames, Hidden, Hidden, seg, bias: true);
            Bf16Lin(dProjOut, Prefix + "flow_head", dOut, frames, Hidden, LatentDim, seg, bias: true);

            // Forward constants / zeros before PlanCompile (eager run when CUDA Graph is enabled).
            var zeroAudio = new ushort[S * LatentDim];
            var zeroTime = new ushort[256];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dAudioIn, (ReadOnlySpan<ushort>)zeroAudio), "H2D(zero audio)");
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, dTimeEmbIn, (ReadOnlySpan<ushort>)zeroTime), "H2D(zero time)");
            for (int i = 0; i < NumLayers; i++)
            {
                if (convStates[i] == IntPtr.Zero) continue;
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, convStates[i], (ReadOnlySpan<byte>)zeroConv), "zero conv");
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, recStates[i], (ReadOnlySpan<byte>)zeroRec), "zero rec");
            }
            for (int i = 18; i < NumLayers; i++)
            {
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(ctx, refScaleVec[i], (ReadOnlySpan<ushort>)refScaleHost[i]), "H2D(ref_scale)");
            }
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(DiT const)");

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(forwardPlan, enableCudaGraph), "PlanCompile(DiT forward)");

            var plan = new AceDiTPlan(ctx, weights, preparePlan, forwardPlan, frames, promptLen, lyricLen, owned,
                dPromptIn, dLyricIn, dPromptProj, dLyricProj, dTextRows, dText,
                dSrc, dMaskIds, dMaskOut, dTimeIds, dTimeOut, dSrcProj, dFixed,
                dCodeIds, dMusicEmb, dMusic,
                dAudioIn, dTimeEmbIn, dTargetProj, dCatIn, dProjIn, dAudio, dTimeHid, dTimeRow,
                dH, dFlip, dNorm, dProj, dConv, dZ, dA, dB, dAttn, dMixOut,
                dQGate, dKIn, dVIn, dGqaOut, dQRot, dKCache, dVCache,
                dQFull, dQFullFlip, dQAudio, dUpdate, dFlipMix,
                dGate, dUp, dSw, dMlp, dFinalNorm, dProjOut, dOut,
                dActI8, dActScale, dGemm, convStates, recStates, refScaleVec, refKeyViews, refValViews,
                zeroConv, zeroRec, new int[S], capture, L);
            plan._tailBf16 = tailBf16;
            return plan;
        }
        catch
        {
            preparePlan?.Dispose();
            forwardPlan?.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    private ushort[]? _tailBf16;

    /// <summary>Runs the prepare plan with BF16 prompt/lyric hidden states and generated audio codes.</summary>
    public void Prepare(ReadOnlySpan<ushort> promptBf16, ReadOnlySpan<ushort> lyricsBf16, ReadOnlySpan<int> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (promptBf16.Length != PromptLen * TextDim) throw new ArgumentException("prompt hidden size mismatch", nameof(promptBf16));
        if (lyricsBf16.Length != LyricLen * TextDim) throw new ArgumentException("lyrics hidden size mismatch", nameof(lyricsBf16));
        if (codes.Length <= 0) throw new ArgumentException("codes empty", nameof(codes));
        int[] codeIds = _codeIds;
        for (int p = 0; p < PaddedFrames; p++)
            codeIds[p] = codes[Math.Min(p, codes.Length - 1)];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dPromptIn, promptBf16), "H2D(prompt)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dLyricIn, lyricsBf16), "H2D(lyrics)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dCodeIds, (ReadOnlySpan<int>)codeIds), "H2D(code_ids)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(prepare in)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_preparePlan), "PlanRun(prepare)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(prepare out)");
    }

    /// <summary>
    /// Runs one DiT forward step. <paramref name="audioInBf16"/> is the transposed padded latent
    /// [PaddedFrames, 128] BF16 (row-major), <paramref name="timeEmbBf16"/> is the 256-dim
    /// sinusoidal timestep embedding in BF16. Returns [Frames, 128] BF16 rows.
    /// </summary>
    public ushort[] Forward(ReadOnlySpan<ushort> audioInBf16, ReadOnlySpan<ushort> timeEmbBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (audioInBf16.Length != PaddedFrames * LatentDim) throw new ArgumentException("audio input size mismatch", nameof(audioInBf16));
        if (timeEmbBf16.Length != 256) throw new ArgumentException("time embedding size mismatch", nameof(timeEmbBf16));
        // Zero streaming states before each step
        for (int i = 0; i < NumLayers; i++)
        {
            if (_dConvStates[i] != IntPtr.Zero)
            {
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dConvStates[i], (ReadOnlySpan<byte>)_zeroConvState), "zero conv");
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dRecStates[i], (ReadOnlySpan<byte>)_zeroRecState), "zero rec");
            }
        }
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dAudioIn, audioInBf16), "H2D(audio)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTimeEmbIn, timeEmbBf16), "H2D(time)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(fwd in)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_forwardPlan), "PlanRun(DiT)");
        var result = new ushort[Frames * LatentDim];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(_ctx, result.AsSpan(), _dOut), "D2H(dit out)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(dit out)");
        return result;
    }

    /// <summary>Convenience: converts a [128, Frames] FP32 latent to the padded BF16 [PaddedFrames, 128] input.</summary>
    public ushort[] BuildAudioInput(ReadOnlySpan<float> latentChFirst)
    {
        if (latentChFirst.Length != LatentDim * Frames) throw new ArgumentException("latent shape mismatch", nameof(latentChFirst));
        var outp = new ushort[PaddedFrames * LatentDim];
        for (int t = 0; t < Frames; t++)
        {
            for (int c = 0; c < LatentDim; c++)
                outp[t * LatentDim + c] = ConvRotPlanOps.FloatToBf16(latentChFirst[c * Frames + t]);
        }
        if (PaddedFrames > Frames && _tailBf16 is not null)
        {
            Array.Copy(_tailBf16, 0, outp, Frames * LatentDim, LatentDim);
        }
        return outp;
    }

    /// <summary>Converts a [Frames, 128] BF16 DiT output to the FP32 [128, Frames] latent layout.</summary>
    public float[] OutputToLatent(ReadOnlySpan<ushort> ditOutBf16)
    {
        if (ditOutBf16.Length != Frames * LatentDim) throw new ArgumentException("dit out size mismatch", nameof(ditOutBf16));
        var latent = new float[LatentDim * Frames];
        for (int t = 0; t < Frames; t++)
        {
            for (int c = 0; c < LatentDim; c++)
                latent[c * Frames + t] = ConvRotPlanOps.Bf16ToFloat(ditOutBf16[t * LatentDim + c]);
        }
        return latent;
    }

    /// <summary>Downloads the prepared text context [PromptLen+LyricLen+1, 2048] BF16 (diagnostics).</summary>
    public ushort[] DownloadText() => DownloadBf16(_dText, (PromptLen + LyricLen + 1) * Hidden);

    /// <summary>Downloads the prepared fixed tensor [PaddedFrames, 6144] BF16 (diagnostics).</summary>
    public ushort[] DownloadFixed() => DownloadBf16(_dFixed, PaddedFrames * PrepareCols);

    /// <summary>Downloads the prepared music tensor [PaddedFrames, 2048] BF16 (diagnostics).</summary>
    public ushort[] DownloadMusic() => DownloadBf16(_dMusic, PaddedFrames * Hidden);

    /// <summary>Diagnostic: downloads captured hidden state for layer id (-1 = layer-0 input).</summary>
    public ushort[] DownloadLayer(int layer)
    {
        if (!_capture.TryGetValue(layer, out IntPtr cap))
            throw new InvalidOperationException($"Layer {layer} was not captured (pass debugCaptureLayers to Compile).");
        return DownloadBf16(cap, _seqLenForCapture * Hidden);
    }

    /// <summary>Diagnostic: downloads the final_norm output for the audio rows.</summary>
    public ushort[] DownloadFinalNorm() => DownloadBf16(_dFinalNorm, Frames * Hidden);

    /// <summary>Diagnostic: downloads the proj_out output for the audio rows.</summary>
    public ushort[] DownloadProjOut() => DownloadBf16(_dProjOut, Frames * Hidden);

    private ushort[] DownloadBf16(IntPtr buf, int count)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var result = new ushort[count];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(_ctx, result.AsSpan(), buf), "D2H(download)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(download)");
        return result;
    }

    /// <summary>Releases the compiled plans and activation buffers.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _preparePlan.Dispose();
        _forwardPlan.Dispose();
        foreach (IntPtr b in _owned) MxNativeMethods.BufFree(_ctx, b);
    }

    private static float ReadWeightFloat(MxContextHandle ctx, ResidentWeightStore weights, string key)
    {
        IntPtr w = weights.GetRequiredWeight(key);
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, w, 0, 4, out IntPtr view), "BufSlice(scalar)");
        try
        {
            float[] buf = new float[1];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(ctx, buf.AsSpan(), view), "D2H(scalar)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(scalar)");
            return buf[0];
        }
        finally
        {
            MxNativeMethods.BufFree(ctx, view);
        }
    }

    private static ushort[] ReadWeightFloatsAsBf16(MxContextHandle ctx, ResidentWeightStore weights, string key, int offsetElements, int count)
    {
        IntPtr w = weights.GetRequiredWeight(key);
        ulong off = (ulong)offsetElements * sizeof(float);
        ulong size = (ulong)count * sizeof(float);
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, w, off, size, out IntPtr view), "BufSlice(silence)");
        try
        {
            float[] buf = new float[count];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(ctx, buf.AsSpan(), view), "D2H(silence)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(silence)");
            var outp = new ushort[count];
            for (int i = 0; i < count; i++) outp[i] = ConvRotPlanOps.FloatToBf16(buf[i]);
            return outp;
        }
        finally
        {
            MxNativeMethods.BufFree(ctx, view);
        }
    }
}
