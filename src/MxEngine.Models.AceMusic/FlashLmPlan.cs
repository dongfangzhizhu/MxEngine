using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// Per-visit cache/state buffer pointers shared by the FlashLM prefill and decode plans.
/// Entries are <see cref="IntPtr.Zero"/> for visits that do not use the corresponding state kind.
/// </summary>
internal sealed class FlashLmStateBuffers
{
    public IntPtr[] ConvStates { get; } = new IntPtr[AceMusicConstants.VisitCount];
    public IntPtr[] RecurrentStates { get; } = new IntPtr[AceMusicConstants.VisitCount];
    public IntPtr[] KCache { get; } = new IntPtr[AceMusicConstants.VisitCount];
    public IntPtr[] VCache { get; } = new IntPtr[AceMusicConstants.VisitCount];
}

/// <summary>
/// One compiled FlashLM Plan (either the full-prefix prefill plan or the single-token decode plan).
/// </summary>
internal sealed class FlashLmPlan : IDisposable
{
    private const string LmPrefix = "text_encoders.lm.";
    private const int Hidden = AceMusicConstants.Hidden;
    private const int MlpDim = AceMusicConstants.MlpDim;
    private const int ConvDim = AceMusicConstants.ConvDim;
    private const int Vocab = AceMusicConstants.Vocab;
    private const int MusicRows = 2 + (AceMusicConstants.Vocab - AceMusicConstants.MusicStart);

    private readonly MxContextHandle _ctx;
    private readonly List<IntPtr> _owned;
    private MxPlanHandle? _plan;
    private bool _disposed;

    /// <summary>Compiled plan handle.</summary>
    public MxPlanHandle Handle => _plan!;

    /// <summary>Device buffer holding the I32 token ids fed to the plan.</summary>
    public IntPtr TokensBuffer { get; }

    /// <summary>Device buffer holding the I32 decode position override.</summary>
    public IntPtr PositionBuffer { get; }

    /// <summary>Device buffer holding the BF16 final RMSNorm output [1, 2048].</summary>
    public IntPtr HeadInputBuffer { get; }

    /// <summary>Device buffer holding the BF16 logits [LogitCount].</summary>
    public IntPtr LogitsBuffer { get; }

    /// <summary>Number of logits produced by the plan for the configured stage.</summary>
    public int LogitCount { get; }

    /// <summary>Number of rows processed by the plan (prefix length for prefill, 1 for decode).</summary>
    public int Rows { get; }

    /// <summary>Compiled plan metadata.</summary>
    public MxPlanInfo Info { get; }

    private FlashLmPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> owned,
        IntPtr tokens,
        IntPtr pos,
        IntPtr headInput,
        IntPtr logits,
        int logitCount,
        int rows,
        MxPlanInfo info)
    {
        _ctx = ctx;
        _plan = plan;
        _owned = owned;
        TokensBuffer = tokens;
        PositionBuffer = pos;
        HeadInputBuffer = headInput;
        LogitsBuffer = logits;
        LogitCount = logitCount;
        Rows = rows;
        Info = info;
    }

    /// <summary>Returns the logits row count for <paramref name="stage"/>.</summary>
    public static int GetLogitCount(string stage) => stage switch
    {
        "plan" => Vocab,
        "abc" => AceMusicConstants.StopEndOfText,
        "music" => MusicRows,
        _ => throw new ArgumentOutOfRangeException(nameof(stage), $"Unknown ACE stage '{stage}'."),
    };

    /// <summary>
    /// Compiles a FlashLM plan for <paramref name="rows"/> rows. When <paramref name="usePosBuf"/> is
    /// true the plan is the decode plan and reads the position from a device-side I32[1] buffer.
    /// </summary>
    public static FlashLmPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        FlashLmStateBuffers states,
        int rows,
        int capacity,
        bool usePosBuf,
        string stage,
        bool enableCudaGraph,
        IntPtr traceBuffer = default)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(states);
        if (rows <= 0 || capacity <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), "rows and capacity must be positive.");
        }
        if (!weights.HasWeight($"{LmPrefix}embed_tokens.weight") || !weights.HasWeight($"{LmPrefix}norm.weight"))
        {
            throw new InvalidDataException("Weights do not contain required text_encoders.lm.* tensors.");
        }

        var owned = new List<IntPtr>();
        IntPtr Alloc(ulong bytes)
        {
            MxStatus s = MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr b);
            Check(s, $"BufAlloc(Activation, {bytes})");
            owned.Add(b);
            return b;
        }

        int logitCount = GetLogitCount(stage);
        ulong bf16 = 2UL;
        ulong r = (ulong)rows;

        MxPlanHandle? plan = null;
        try
        {
            Check(MxNativeMethods.PlanCreate(ctx, out plan), "PlanCreate");

            IntPtr dTokens = Alloc(r * sizeof(int));
            IntPtr dPos = Alloc(sizeof(int));
            IntPtr dX = Alloc(r * Hidden * bf16);
            IntPtr dNorm = Alloc(r * Hidden * bf16);
            IntPtr dInitial = Alloc(r * Hidden * bf16);
            IntPtr dProj = Alloc(r * Hidden * bf16);
            IntPtr dQkvOut = Alloc(r * MlpDim * bf16);
            IntPtr dQkvConv = Alloc(r * MlpDim * bf16);
            IntPtr dSwiglu = Alloc(r * MlpDim * bf16);
            IntPtr dZ = Alloc(r * Hidden * bf16);
            IntPtr dAttnOut = Alloc(r * Hidden * bf16);
            IntPtr dAIn = Alloc(r * AceMusicConstants.ValueHeads * bf16);
            IntPtr dBIn = Alloc(r * AceMusicConstants.ValueHeads * bf16);
            IntPtr dQGate = Alloc(r * (AceMusicConstants.QHeads * 2 * AceMusicConstants.HeadDim) * bf16);
            IntPtr dKIn = Alloc(r * (AceMusicConstants.KvHeads * AceMusicConstants.HeadDim) * bf16);
            IntPtr dVIn = Alloc(r * (AceMusicConstants.KvHeads * AceMusicConstants.HeadDim) * bf16);
            IntPtr dHeadInput = Alloc(Hidden * bf16);
            IntPtr dLogits = Alloc((ulong)logitCount * bf16);
            IntPtr actI8 = Alloc(r * MlpDim);
            IntPtr actScale = Alloc(r * sizeof(float));
            IntPtr gemmI32 = Alloc(r * MlpDim * sizeof(int));

            int seg = 0;
            var visitLayers = AceMusicConstants.BuildVisitLayers();
            var coreStarts = AceMusicConstants.BuildCoreStarts();

            void AddRmsNormUnit(IntPtr x, string wKey, IntPtr y, int normRows, int segId)
            {
                var d = new MxRmsNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = normRows,
                    HiddenDim = Hidden,
                    SegmentId = segId,
                    Eps = AceMusicConstants.RmsNormEps,
                    X = x,
                    Weight = weights.GetRequiredWeight(wKey),
                    Y = y,
                };
                Check(MxNativeMethods.PlanAddRmsNormUnitOffset(plan, in d), $"PlanAddRmsNormUnitOffset({wKey})");
            }

            void AddEmbed(IntPtr ids, string tableKey, int tableRows, IntPtr y, int seqLen, int segId)
            {
                var d = new MxEmbedBf16Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = seqLen,
                    Dim = Hidden,
                    VocabSize = tableRows,
                    Base = 0,
                    SegmentId = segId,
                    Ids = ids,
                    Table = weights.GetRequiredWeight(tableKey),
                    Out = y,
                };
                Check(MxNativeMethods.PlanAddEmbedBf16(plan, in d), $"PlanAddEmbedBf16({tableKey})");
            }

            void AddStateInject(int first, int segId)
            {
                var d = new MxStateInjectDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxStateInjectDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Rows = rows,
                    HiddenDim = Hidden,
                    First = first,
                    SegmentId = segId,
                    Eps = AceMusicConstants.StateInjectEps,
                    X = dX,
                    Initial = dInitial,
                    WriteRaw = dProj,
                    Scale = weights.GetRequiredWeight($"{LmPrefix}scale"),
                    Decay = weights.GetRequiredWeight($"{LmPrefix}decay"),
                    Out = dX,
                };
                Check(MxNativeMethods.PlanAddStateInject(plan, in d), "PlanAddStateInject");
            }

            void AddBf16Linear(IntPtr x, string wKey, IntPtr y, int outDim, int inDim, int segId)
            {
                ConvRotPlanOps.AddBf16Gemm(plan, x, weights.GetRequiredWeight(wKey), y, rows, outDim, inDim, segId, wKey);
            }

            void AddConvRotLinear(IntPtr x, string prefix, IntPtr y, int inDim, int outDim, int segId)
            {
                ConvRotPlanOps.AddConvRotLinear(plan, weights, prefix, x, y, actI8, actScale, gemmI32, rows, inDim, outDim, segId);
            }

            // Segment 0: token embedding + initial-state rows (positions 0..rows-1 for prefill,
            // or the single decode position row when usePosBuf is true).
            AddEmbed(dTokens, $"{LmPrefix}embed_tokens.weight", Vocab, dX, rows, seg);
            AddEmbed(usePosBuf ? dPos : IntPtr.Zero, $"{LmPrefix}initial_state.weight", AceMusicConstants.MaxCapacity,
                dInitial, rows, seg);

            for (int visit = 0; visit < visitLayers.Length; visit++)
            {
                int li = visitLayers[visit];
                seg++;
                string lp = $"{LmPrefix}layers.{li}";

                bool isInject = Array.IndexOf(coreStarts, visit) >= 0;
                if (isInject)
                {
                    bool first = visit == coreStarts[0];
                    if (first)
                    {
                        AddBf16Linear(dX, $"{LmPrefix}projection.weight", dProj, Hidden, Hidden, seg);
                    }
                    AddStateInject(first ? 1 : 0, seg);
                }

                AddRmsNormUnit(dX, $"{lp}.input_layernorm.weight", dNorm, rows, seg);

                if (!AceMusicConstants.IsSelfAttentionLayer(li))
                {
                    string ap = $"{lp}.linear_attn";
                    AddConvRotLinear(dNorm, $"{ap}.in_proj_qkv", dQkvOut, Hidden, ConvDim, seg);
                    AddConvRotLinear(dNorm, $"{ap}.in_proj_z", dZ, Hidden, Hidden, seg);
                    AddBf16Linear(dNorm, $"{ap}.in_proj_a.weight", dAIn, AceMusicConstants.ValueHeads, Hidden, seg);
                    AddBf16Linear(dNorm, $"{ap}.in_proj_b.weight", dBIn, AceMusicConstants.ValueHeads, Hidden, seg);

                    var conv = new MxConv1dK4StateDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxConv1dK4StateDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        SeqLen = rows,
                        Channels = ConvDim,
                        SegmentId = seg,
                        X = dQkvOut,
                        Weight = weights.GetRequiredWeight($"{ap}.conv1d.weight"),
                        State = states.ConvStates[visit],
                        Out = dQkvConv,
                    };
                    Check(MxNativeMethods.PlanAddConv1dK4State(plan, in conv), $"PlanAddConv1dK4State({ap})");

                    var dn = new MxDeltaNetStateDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxDeltaNetStateDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        SeqLen = rows,
                        SegmentId = seg,
                        QkvConv = dQkvConv,
                        ZGate = dZ,
                        AIn = dAIn,
                        BIn = dBIn,
                        ALog = weights.GetRequiredWeight($"{ap}.A_log"),
                        DtBias = weights.GetRequiredWeight($"{ap}.dt_bias"),
                        NormW = weights.GetRequiredWeight($"{ap}.norm.weight"),
                        State = states.RecurrentStates[visit],
                        Out = dAttnOut,
                    };
                    Check(MxNativeMethods.PlanAddDeltaNetState(plan, in dn), $"PlanAddDeltaNetState({ap})");

                    AddConvRotLinear(dAttnOut, $"{ap}.out_proj", dNorm, Hidden, Hidden, seg);
                }
                else
                {
                    string ap = $"{lp}.self_attn";
                    AddConvRotLinear(dNorm, $"{ap}.q_proj", dQGate, Hidden, AceMusicConstants.QHeads * 2 * AceMusicConstants.HeadDim, seg);
                    AddConvRotLinear(dNorm, $"{ap}.k_proj", dKIn, Hidden, AceMusicConstants.KvHeads * AceMusicConstants.HeadDim, seg);
                    AddConvRotLinear(dNorm, $"{ap}.v_proj", dVIn, Hidden, AceMusicConstants.KvHeads * AceMusicConstants.HeadDim, seg);

                    var gqa = new MxGqaAttnCacheDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxGqaAttnCacheDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        SeqLen = rows,
                        StartPos = 0,
                        Capacity = capacity,
                        Causal = 1,
                        SegmentId = seg,
                        QAndGate = dQGate,
                        KIn = dKIn,
                        VIn = dVIn,
                        QNormW = weights.GetRequiredWeight($"{ap}.q_norm.weight"),
                        KNormW = weights.GetRequiredWeight($"{ap}.k_norm.weight"),
                        KCache = states.KCache[visit],
                        VCache = states.VCache[visit],
                        Out = dAttnOut,
                        PosBuf = usePosBuf ? dPos : IntPtr.Zero,
                    };
                    Check(MxNativeMethods.PlanAddGqaAttnCache(plan, in gqa), $"PlanAddGqaAttnCache({ap})");

                    AddConvRotLinear(dAttnOut, $"{ap}.o_proj", dNorm, Hidden, Hidden, seg);
                }

                ConvRotPlanOps.AddResidual(plan, dX, dNorm, dX, (long)rows * Hidden, seg);

                // Golden fixtures are captured from lm.generate_stage without the combined-linear
                // prefetch path, so the reference runs the unfused eager MLP: RMSNorm -> BF16 ->
                // gate/up ConvRot quant, BF16 SwiGLU -> down_proj ConvRot quant.
                AddRmsNormUnit(dX, $"{lp}.post_attention_layernorm.weight", dNorm, rows, seg);
                AddConvRotLinear(dNorm, $"{lp}.mlp.gate_proj", dQkvOut, Hidden, MlpDim, seg);
                AddConvRotLinear(dNorm, $"{lp}.mlp.up_proj", dQkvConv, Hidden, MlpDim, seg);

                var sw = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    Count = (long)rows * MlpDim,
                    A = dQkvOut,
                    B = dQkvConv,
                    Out = dSwiglu,
                };
                Check(MxNativeMethods.PlanAddSwigluPair(plan, in sw), $"PlanAddSwigluPair({lp})");
                AddConvRotLinear(dSwiglu, $"{lp}.mlp.down_proj", dNorm, MlpDim, Hidden, seg);

                ConvRotPlanOps.AddResidual(plan, dX, dNorm, dX, (long)rows * Hidden, seg);

                // Optional per-visit hidden-state trace (debug/golden alignment): each visit slot
                // starts zeroed by the caller, so slot += dX records the post-layer hidden state.
                if (traceBuffer != IntPtr.Zero)
                {
                    Check(MxNativeMethods.BufSlice(ctx, traceBuffer,
                        (ulong)visit * r * Hidden * bf16, r * Hidden * bf16, out IntPtr slot), "BufSlice(trace)");
                    owned.Add(slot);
                    ConvRotPlanOps.AddResidual(plan, slot, dX, slot, (long)rows * Hidden, seg);
                }
            }

            // Final RMSNorm on the last position only (zero-copy view over the last row of dX;
            // buffers are mx_buf handles, so views must go through BufSlice, not raw pointer math).
            seg++;
            Check(MxNativeMethods.BufSlice(ctx, dX, (ulong)(rows - 1) * Hidden * 2, (ulong)Hidden * 2, out IntPtr lastRow),
                "BufSlice(lastRow)");
            owned.Add(lastRow);
            AddRmsNormUnit(lastRow, $"{LmPrefix}norm.weight", dHeadInput, 1, seg);

            // Logits: head_input [1, 2048] against the appropriate embed_tokens rows.
            seg++;
            IntPtr embedTable = weights.GetRequiredWeight($"{LmPrefix}embed_tokens.weight");
            IntPtr table = embedTable;
            if (stage == "music")
            {
                // Rows: STOPS[0], STOPS[1], then MusicStart..Vocab-1.
                AddLogitsGemv(ctx, plan, dHeadInput, embedTable, dLogits, 1, Hidden, seg, owned,
                    AceMusicConstants.StopEndOfText);
                AddLogitsGemv(ctx, plan, dHeadInput, embedTable, dLogits, 1, Hidden, seg, owned,
                    AceMusicConstants.StopImEnd, outRowOffset: 1);
                AddLogitsGemv(ctx, plan, dHeadInput, embedTable, dLogits, Vocab - AceMusicConstants.MusicStart, Hidden, seg, owned,
                    AceMusicConstants.MusicStart, outRowOffset: 2);
            }
            else
            {
                AddLogitsGemv(ctx, plan, dHeadInput, table, dLogits, logitCount, Hidden, seg, owned, 0);
            }

            int[] zeroTokens = new int[rows];
            int[] zeroPos = new int[1];
            ReadOnlySpan<int> zeroTokensSpan = zeroTokens;
            ReadOnlySpan<int> zeroPosSpan = zeroPos;
            Check(MxNativeMethods.CopySpanH2DAsync(ctx, dTokens, zeroTokensSpan), "zero tokens");
            Check(MxNativeMethods.CopySpanH2DAsync(ctx, dPos, zeroPosSpan), "zero pos");
            Check(MxNativeMethods.ContextSync(ctx), "sync zero");
            Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile");
            var info = new MxPlanInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo");

            return new FlashLmPlan(ctx, plan, owned, dTokens, dPos, dHeadInput, dLogits, logitCount, rows, info);
        }
        catch
        {
            plan?.Dispose();
            foreach (IntPtr b in owned)
            {
                _ = MxNativeMethods.BufFree(ctx, b);
            }
            throw;
        }
    }

    private static void AddLogitsGemv(
        MxContextHandle ctx,
        MxPlanHandle plan,
        IntPtr x,
        IntPtr embedTable,
        IntPtr logits,
        int rows,
        int k,
        int seg,
        List<IntPtr> owned,
        int tableRowStart,
        int outRowOffset = 0)
    {
        ulong rowBytes = (ulong)k * 2;
        IntPtr table = embedTable;
        IntPtr outPtr = logits;
        if (tableRowStart > 0)
        {
            Check(MxNativeMethods.BufSlice(ctx, embedTable, (ulong)tableRowStart * rowBytes, (ulong)rows * rowBytes, out table), "BufSlice(embed)");
            owned.Add(table);
        }
        if (outRowOffset > 0)
        {
            Check(MxNativeMethods.BufSlice(ctx, logits, (ulong)outRowOffset * 2, (ulong)rows * 2, out outPtr), "BufSlice(logits)");
            owned.Add(outPtr);
        }
        var d = new MxLogitsGemvBf16Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxLogitsGemvBf16Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            Rows = rows,
            K = k,
            SegmentId = seg,
            X = x,
            Table = table,
            Out = outPtr,
        };
        Check(MxNativeMethods.PlanAddLogitsGemvBf16(plan, in d), "PlanAddLogitsGemvBf16");
    }

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"FlashLmPlan {op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan?.Dispose();
        _plan = null;
        foreach (IntPtr b in _owned)
        {
            _ = MxNativeMethods.BufFree(_ctx, b);
        }
        _owned.Clear();
    }
}
