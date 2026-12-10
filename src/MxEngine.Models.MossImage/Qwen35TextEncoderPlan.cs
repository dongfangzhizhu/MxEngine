using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Standalone, reusable Qwen3.5-9B W4A8-GPTQ Text Encoder Plan (AGENTS.md V-01, V-02, A-24, A-27, A-29).
/// Compiles all 32 hybrid layers (24 Gated DeltaNet <c>linear_attn</c> + 8 causal GQA <c>self_attn</c>)
/// into a single CUDA Graph Plan producing <c>[seqLen, 4096]</c> BF16 conditioning embeddings.
/// </summary>
public sealed class Qwen35TextEncoderPlan : IDisposable
{
    /// <summary>Total transformer layers in Qwen3.5-9B (V-01).</summary>
    public const int NumLayers = 32;

    /// <summary>Hidden dimension of Qwen3.5-9B (V-01).</summary>
    public const int HiddenDim = 4096;

    /// <summary>MLP intermediate dimension of Qwen3.5-9B (V-01).</summary>
    public const int MlpDim = 12288;

    /// <summary>Vocabulary size of Qwen3.5-9B (V-01).</summary>
    public const int VocabSize = 248320;

    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dTokenIds;
    private readonly IntPtr _dOutput;
    private bool _disposed;

    /// <summary>Gets the compiled Plan metadata.</summary>
    public MxPlanInfo PlanInfo { get; }

    /// <summary>Gets the compiled sequence length.</summary>
    public int SeqLen { get; }

    /// <summary>Gets the device buffer handle holding the <c>[SeqLen, 4096]</c> BF16 output embeddings.</summary>
    public IntPtr OutputDeviceBuffer => _dOutput;

    /// <summary>
    /// Selective weight filter for <see cref="ResidentWeightStore.LoadFromSafeTensors"/> that loads only
    /// <c>model.language_model.*</c> tensors, skipping <c>model.visual.*</c>, <c>mtp.*</c>, and <c>lm_head.*</c> (~2.5 GiB saved).
    /// </summary>
    public static bool LanguageModelOnlyFilter(string tensorName) =>
        tensorName.StartsWith("model.language_model.", StringComparison.Ordinal);

    private Qwen35TextEncoderPlan(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> ownedBuffers,
        IntPtr dTokenIds,
        IntPtr dOutput,
        MxPlanInfo planInfo,
        int seqLen)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dTokenIds = dTokenIds;
        _dOutput = dOutput;
        PlanInfo = planInfo;
        SeqLen = seqLen;
    }

    /// <summary>
    /// Compiles the full 32-layer Qwen3.5-9B text encoder into a single CUDA Graph Plan for <paramref name="seqLen"/> tokens.
    /// </summary>
    public static Qwen35TextEncoderPlan Compile(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int seqLen,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        if (seqLen <= 0 || seqLen > 4096)
        {
            throw new ArgumentOutOfRangeException(nameof(seqLen), "Sequence length must be in [1, 4096].");
        }

        if (!weights.HasWeight("model.language_model.embed_tokens.weight") ||
            !weights.HasWeight("model.language_model.norm.weight"))
        {
            throw new InvalidDataException("Weights do not contain required Qwen3.5 language_model tensors.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocAct(ulong bytes)
        {
            MxStatus s = MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, bytes, out IntPtr b);
            Check(s, $"BufAlloc(Activation, {bytes})");
            owned.Add(b);
            return b;
        }

        MxPlanHandle? plan = null;
        try
        {
            Check(MxNativeMethods.PlanCreate(ctx, out plan), "PlanCreate");

            const ulong bf16 = 2UL;
            ulong seq = (ulong)seqLen;

            IntPtr dTokenIds = AllocAct(seq * sizeof(int));
            IntPtr dX = AllocAct(seq * HiddenDim * bf16);
            IntPtr dNorm = AllocAct(seq * HiddenDim * bf16);
            IntPtr dRot = AllocAct(seq * HiddenDim * bf16);
            IntPtr dWScratch = AllocAct((ulong)MlpDim * HiddenDim * bf16); // 96 MiB single shared dequant scratch
            IntPtr dQkv = AllocAct(seq * 8192UL * bf16);
            IntPtr dQkvConv = AllocAct(seq * 8192UL * bf16);
            IntPtr dZ = AllocAct(seq * HiddenDim * bf16);
            IntPtr dA = AllocAct(seq * 32UL * bf16);
            IntPtr dB = AllocAct(seq * 32UL * bf16);
            IntPtr dK = AllocAct(seq * 1024UL * bf16);
            IntPtr dV = AllocAct(seq * 1024UL * bf16);
            IntPtr dAttnOut = AllocAct(seq * HiddenDim * bf16);
            IntPtr dGate = AllocAct(seq * MlpDim * bf16);
            IntPtr dUp = AllocAct(seq * MlpDim * bf16);
            IntPtr dSwiglu = AllocAct(seq * MlpDim * bf16);
            IntPtr dOut = AllocAct(seq * HiddenDim * bf16);

            void AddRmsNormUnit(IntPtr x, string wKey, IntPtr y, int seg)
            {
                var d = new MxRmsNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = seqLen,
                    HiddenDim = HiddenDim,
                    SegmentId = seg,
                    Eps = 1e-6f,
                    X = x,
                    Weight = weights.GetRequiredWeight(wKey),
                    Y = y,
                };
                Check(MxNativeMethods.PlanAddRmsNormUnitOffset(plan, in d), $"PlanAddRmsNormUnitOffset({wKey})");
            }

            void AddFwht(IntPtr x, IntPtr y, int rows, int cols, int seg)
            {
                var d = new MxFwht256Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxFwht256Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    Cols = cols,
                    SegmentId = seg,
                    X = x,
                    Out = y,
                };
                Check(MxNativeMethods.PlanAddFwht256(plan, in d), "PlanAddFwht256");
            }

            void AddLinearW4A8(IntPtr xRot, string prefix, IntPtr y, int outDim, int inDim, int seg)
            {
                var dq = new MxDequantW4A8Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxDequantW4A8Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    OutDType = MxDType.BF16,
                    Rows = outDim,
                    Cols = inDim,
                    SegmentId = seg,
                    WeightPacked = weights.GetRequiredWeight($"{prefix}.weight"),
                    Codebook = weights.GetRequiredWeight($"{prefix}.weight_codebook"),
                    SChannel = weights.GetRequiredWeight($"{prefix}.weight_s_channel"),
                    SRelFp8 = weights.GetRequiredWeight($"{prefix}.weight_s_rel"),
                    Out = dWScratch,
                };
                Check(MxNativeMethods.PlanAddDequantW4A8(plan, in dq), $"PlanAddDequantW4A8({prefix})");

                var g = new MxGemmDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    M = seqLen,
                    N = outDim,
                    K = inDim,
                    DTypeA = MxDType.BF16,
                    DTypeB = MxDType.BF16,
                    DTypeC = MxDType.BF16,
                    TransA = 0,
                    TransB = 1,
                    QuantScheme = MxQuantScheme.None,
                    SegmentId = seg,
                    Alpha = 1.0f,
                    Beta = 0.0f,
                    A = xRot,
                    B = dWScratch,
                    C = y,
                };
                Check(MxNativeMethods.PlanAddGemm(plan, in g), $"PlanAddGemm({prefix})");
            }

            void AddLinearBf16(IntPtr x, string wKey, IntPtr y, int outDim, int inDim, int seg)
            {
                var g = new MxGemmDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    M = seqLen,
                    N = outDim,
                    K = inDim,
                    DTypeA = MxDType.BF16,
                    DTypeB = MxDType.BF16,
                    DTypeC = MxDType.BF16,
                    TransA = 0,
                    TransB = 1,
                    QuantScheme = MxQuantScheme.None,
                    SegmentId = seg,
                    Alpha = 1.0f,
                    Beta = 0.0f,
                    A = x,
                    B = weights.GetRequiredWeight(wKey),
                    C = y,
                };
                Check(MxNativeMethods.PlanAddGemm(plan, in g), $"PlanAddGemm({wKey})");
            }

            void AddResidual(IntPtr a, IntPtr b, IntPtr y, long count, int seg)
            {
                var d = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    Count = count,
                    A = a,
                    B = b,
                    Out = y,
                };
                Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "PlanAddAddResidual");
            }

            // Segment 0: Embed lookup (I8 ConvRot) -> FWHT-256 into dX
            {
                var emb = new MxEmbedI8Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedI8Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = seqLen,
                    HiddenDim = HiddenDim,
                    VocabSize = VocabSize,
                    SegmentId = 0,
                    TokenIds = dTokenIds,
                    WeightI8 = weights.GetRequiredWeight("model.language_model.embed_tokens.weight"),
                    WeightScale = weights.GetRequiredWeight("model.language_model.embed_tokens.weight_scale"),
                    Out = dNorm,
                };
                Check(MxNativeMethods.PlanAddEmbedI8(plan, in emb), "PlanAddEmbedI8");
                AddFwht(dNorm, dX, seqLen, HiddenDim, seg: 0);
            }

            // Segments 1..32: 32 Hybrid Transformer Layers
            for (int layer = 0; layer < NumLayers; layer++)
            {
                int seg = layer + 1;
                string lp = $"model.language_model.layers.{layer}";

                // Pre-attention RMSNorm + FWHT-256
                AddRmsNormUnit(dX, $"{lp}.input_layernorm.weight", dNorm, seg);
                AddFwht(dNorm, dRot, seqLen, HiddenDim, seg);

                if (layer % 4 != 3)
                {
                    // Gated DeltaNet linear_attn (24 layers)
                    string ap = $"{lp}.linear_attn";
                    AddLinearW4A8(dRot, $"{ap}.in_proj_qkv", dQkv, 8192, HiddenDim, seg);
                    AddLinearW4A8(dRot, $"{ap}.in_proj_z", dZ, HiddenDim, HiddenDim, seg);
                    AddLinearBf16(dNorm, $"{ap}.in_proj_a.weight", dA, 32, HiddenDim, seg);
                    AddLinearBf16(dNorm, $"{ap}.in_proj_b.weight", dB, 32, HiddenDim, seg);

                    var conv = new MxConv1dK4Desc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxConv1dK4Desc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        DType = MxDType.BF16,
                        SeqLen = seqLen,
                        Channels = 8192,
                        SegmentId = seg,
                        X = dQkv,
                        Weight = weights.GetRequiredWeight($"{ap}.conv1d.weight"),
                        Out = dQkvConv,
                    };
                    Check(MxNativeMethods.PlanAddConv1dK4(plan, in conv), $"PlanAddConv1dK4({ap})");

                    var dn = new MxDeltaNetDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxDeltaNetDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        SeqLen = seqLen,
                        SegmentId = seg,
                        QkvConv = dQkvConv,
                        ZGate = dZ,
                        AIn = dA,
                        BIn = dB,
                        ALog = weights.GetRequiredWeight($"{ap}.A_log"),
                        DtBias = weights.GetRequiredWeight($"{ap}.dt_bias"),
                        NormW = weights.GetRequiredWeight($"{ap}.norm.weight"),
                        Out = dAttnOut,
                    };
                    Check(MxNativeMethods.PlanAddDeltaNet(plan, in dn), $"PlanAddDeltaNet({ap})");

                    AddFwht(dAttnOut, dRot, seqLen, HiddenDim, seg);
                    AddLinearW4A8(dRot, $"{ap}.out_proj", dNorm, HiddenDim, HiddenDim, seg);
                }
                else
                {
                    // Causal GQA self_attn (8 layers: 3, 7, 11, 15, 19, 23, 27, 31)
                    string ap = $"{lp}.self_attn";
                    AddLinearW4A8(dRot, $"{ap}.q_proj", dQkv, 8192, HiddenDim, seg);
                    AddLinearW4A8(dRot, $"{ap}.k_proj", dK, 1024, HiddenDim, seg);
                    AddLinearW4A8(dRot, $"{ap}.v_proj", dV, 1024, HiddenDim, seg);

                    var gqa = new MxQwen35GqaDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxQwen35GqaDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        SeqLen = seqLen,
                        SegmentId = seg,
                        QAndGate = dQkv,
                        KAll = dK,
                        VAll = dV,
                        QNormW = weights.GetRequiredWeight($"{ap}.q_norm.weight"),
                        KNormW = weights.GetRequiredWeight($"{ap}.k_norm.weight"),
                        Out = dAttnOut,
                    };
                    Check(MxNativeMethods.PlanAddQwen35Gqa(plan, in gqa), $"PlanAddQwen35Gqa({ap})");

                    AddFwht(dAttnOut, dRot, seqLen, HiddenDim, seg);
                    AddLinearW4A8(dRot, $"{ap}.o_proj", dNorm, HiddenDim, HiddenDim, seg);
                }

                // Attention residual: dX = dX + dNorm
                AddResidual(dX, dNorm, dX, (long)seqLen * HiddenDim, seg);

                // Post-attention RMSNorm + SwiGLU MLP
                AddRmsNormUnit(dX, $"{lp}.post_attention_layernorm.weight", dNorm, seg);
                AddFwht(dNorm, dRot, seqLen, HiddenDim, seg);
                AddLinearW4A8(dRot, $"{lp}.mlp.gate_proj", dGate, MlpDim, HiddenDim, seg);
                AddLinearW4A8(dRot, $"{lp}.mlp.up_proj", dUp, MlpDim, HiddenDim, seg);

                var sw = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    SegmentId = seg,
                    Count = (long)seqLen * MlpDim,
                    A = dGate,
                    B = dUp,
                    Out = dSwiglu,
                };
                Check(MxNativeMethods.PlanAddSwigluPair(plan, in sw), $"PlanAddSwigluPair({lp})");

                AddFwht(dSwiglu, dUp, seqLen, MlpDim, seg);
                AddLinearW4A8(dUp, $"{lp}.mlp.down_proj", dNorm, HiddenDim, MlpDim, seg);

                // MLP residual: dX = dX + dNorm
                AddResidual(dX, dNorm, dX, (long)seqLen * HiddenDim, seg);
            }

            // Segment 33: Final RMSNorm
            AddRmsNormUnit(dX, "model.language_model.norm.weight", dOut, seg: NumLayers + 1);

            Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile");
            var info = new MxPlanInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Check(MxNativeMethods.PlanGetInfo(plan, ref info), "PlanGetInfo");

            return new Qwen35TextEncoderPlan(ctx, plan, owned, dTokenIds, dOut, info, seqLen);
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

    /// <summary>
    /// Runs the compiled 32-layer Qwen3.5-9B text encoder and copies the <c>[SeqLen, 4096]</c> BF16 hidden states to <paramref name="outputBf16"/>.
    /// </summary>
    public void Encode(ReadOnlySpan<int> tokenIds, Span<ushort> outputBf16)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenIds.Length != SeqLen)
        {
            throw new ArgumentException($"Expected {SeqLen} token IDs, got {tokenIds.Length}.", nameof(tokenIds));
        }
        int expectedOut = SeqLen * HiddenDim;
        if (outputBf16.Length != expectedOut)
        {
            throw new ArgumentException($"Expected {expectedOut} BF16 elements, got {outputBf16.Length}.", nameof(outputBf16));
        }

        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTokenIds, tokenIds), "CopySpanH2D(tokenIds)");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Qwen35)");
        Check(MxNativeMethods.CopySpanD2HAsync(_ctx, outputBf16, _dOutput), "CopySpanD2H(output)");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Qwen35)");
    }

    /// <summary>
    /// Runs the compiled plan on GPU without copying the output back to host (zero-copy feed to DiT).
    /// </summary>
    public void EncodeToDevice(ReadOnlySpan<int> tokenIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenIds.Length != SeqLen)
        {
            throw new ArgumentException($"Expected {SeqLen} token IDs, got {tokenIds.Length}.", nameof(tokenIds));
        }

        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTokenIds, tokenIds), "CopySpanH2D(tokenIds)");
        Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Qwen35)");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Qwen35)");
    }

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Qwen35TextEncoderPlan {op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr b in _ownedBuffers)
        {
            _ = MxNativeMethods.BufFree(_ctx, b);
        }
        _ownedBuffers.Clear();
    }
}
