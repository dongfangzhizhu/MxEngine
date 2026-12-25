using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// Qwen3.5-1B-style text encoder used for ACE-Music prompt and lyrics towers
/// (docs/model-spec/ace-music.md §4). 24 hybrid layers, hidden 1024, MLP 3584, vocab 248320,
/// ConvRot int8 linear layers, causal GQA at layers 3/7/11/15/19/23 and GatedDeltaNet elsewhere.
/// </summary>
public sealed class AceQwen35Encoder : IDisposable
{
    public const int NumLayers = 24;
    public const int Hidden = 1024;
    public const int MlpDim = 3584;
    public const int Vocab = 248320;
    public const int ConvDim = 6144;
    public const int ValueDim = 2048;
    public const int QHeads = 8;
    public const int KvHeads = 2;
    public const int HeadDim = 256;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly string _prefix;
    private readonly bool _enableCudaGraph;
    private bool _disposed;

    /// <summary>Creates an encoder over the given weight store and tensor prefix.</summary>
    public AceQwen35Encoder(MxContextHandle ctx, ResidentWeightStore weights, string prefix, bool enableCudaGraph = false)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentException.ThrowIfNullOrWhiteSpace(prefix);
        _ctx = ctx;
        _weights = weights;
        _prefix = prefix.EndsWith('.') ? prefix : prefix + ".";
        _enableCudaGraph = enableCudaGraph;
        if (!weights.HasWeight(_prefix + "embed_tokens.weight"))
            throw new InvalidDataException($"Weights do not contain {_prefix}embed_tokens.weight");
    }

    /// <summary>Tensor filter matching the given encoder tower.</summary>
    public static Func<string, bool> FilterFor(string prefix)
    {
        string p = prefix.EndsWith('.') ? prefix : prefix + ".";
        return name => name.StartsWith(p, StringComparison.Ordinal);
    }

    /// <summary>
    /// Encodes <paramref name="ids"/> (no padding) and returns BF16 hidden states [ids.Length, 1024]
    /// (bit patterns) after the final RMSNorm.
    /// </summary>
    public ushort[] Encode(ReadOnlySpan<int> ids)
        => EncodeCore(ids, NumLayers, applyFinalNorm: true);

    /// <summary>Diagnostic: encodes only the first <paramref name="numLayers"/> layers.</summary>
    internal ushort[] EncodeDebug(ReadOnlySpan<int> ids, int numLayers, bool applyFinalNorm)
        => EncodeCore(ids, numLayers, applyFinalNorm);

    private ushort[] EncodeCore(ReadOnlySpan<int> ids, int numLayers, bool applyFinalNorm)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int seq = ids.Length;
        if (seq <= 0) throw new ArgumentOutOfRangeException(nameof(ids));
        var owned = new List<IntPtr>();
        IntPtr Alloc(ulong bytes)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr b), "BufAlloc");
            owned.Add(b);
            return b;
        }
        try
        {
            ulong s = (ulong)seq;
            const ulong bf16 = 2UL;
            IntPtr dTokens = Alloc(s * sizeof(int));
            IntPtr dX = Alloc(s * Hidden * bf16);
            IntPtr dNorm = Alloc(s * Hidden * bf16);
            IntPtr dProj = Alloc(s * ConvDim * bf16);
            IntPtr dZ = Alloc(s * ValueDim * bf16);
            IntPtr dA = Alloc(s * 16 * bf16);
            IntPtr dB = Alloc(s * 16 * bf16);
            IntPtr dConv = Alloc(s * ConvDim * bf16);
            IntPtr dAttn = Alloc(s * ValueDim * bf16);
            IntPtr dOutProj = Alloc(s * Hidden * bf16);
            IntPtr dGate = Alloc(s * MlpDim * bf16);
            IntPtr dUp = Alloc(s * MlpDim * bf16);
            IntPtr dSw = Alloc(s * MlpDim * bf16);
            IntPtr dMlp = Alloc(s * Hidden * bf16);
            IntPtr dOut = Alloc(s * Hidden * bf16);
            IntPtr dQGate = Alloc(s * (QHeads * 2 * HeadDim) * bf16);
            IntPtr dKIn = Alloc(s * (KvHeads * HeadDim) * bf16);
            IntPtr dVIn = Alloc(s * (KvHeads * HeadDim) * bf16);
            IntPtr dGqa = Alloc(s * ValueDim * bf16);
            IntPtr dKCache = Alloc(s * KvHeads * HeadDim * bf16);
            IntPtr dVCache = Alloc(s * KvHeads * HeadDim * bf16);
            var dConvStates = new IntPtr[NumLayers];
            var dRecStates = new IntPtr[NumLayers];
            for (int i = 0; i < NumLayers; i++)
            {
                dConvStates[i] = Alloc((ulong)ConvDim * 3 * bf16);
                dRecStates[i] = Alloc(16UL * 128 * 128 * sizeof(float));
            }
            IntPtr dActI8 = Alloc(s * ConvDim);
            IntPtr dActScale = Alloc(s * sizeof(float));
            IntPtr dGemm = Alloc(s * ConvDim * sizeof(int));

            ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate(encoder)");
            using (plan)
            {
                void Rms(IntPtr x, string key, IntPtr y, int seg)
                {
                    var d = new MxRmsNormDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        DType = MxDType.BF16,
                        Rows = seq,
                        HiddenDim = Hidden,
                        SegmentId = seg,
                        Eps = AceMusicConstants.RmsNormEps,
                        X = x,
                        Weight = _weights.GetRequiredWeight(key),
                        Y = y,
                    };
                    ConvRotPlanOps.Check(MxNativeMethods.PlanAddRmsNormUnitOffset(plan, in d), $"rmsnorm_unit({key})");
                }
                void Lin(IntPtr x, string keyPrefix, IntPtr y, int inDim, int outDim, int seg)
                    => ConvRotPlanOps.AddConvRotLinear(plan, _weights, keyPrefix, x, y, dActI8, dActScale, dGemm, seq, inDim, outDim, seg);
                void Bf16Lin(IntPtr x, string weightKey, IntPtr y, int outDim, int seg)
                    => ConvRotPlanOps.AddBf16Gemm(plan, x, _weights.GetRequiredWeight(weightKey), y, seq, outDim, Hidden, seg, weightKey);

                int seg = 0;
                var emb = new MxEmbedBf16Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = seq,
                    Dim = Hidden,
                    VocabSize = Vocab,
                    Base = 0,
                    SegmentId = seg,
                    Ids = dTokens,
                    Table = _weights.GetRequiredWeight(_prefix + "embed_tokens.weight"),
                    Out = dX,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddEmbedBf16(plan, in emb), "embed");

                for (int li = 0; li < numLayers; li++)
                {
                    seg++;
                    string lp = $"{_prefix}layers.{li}";
                    Rms(dX, $"{lp}.input_layernorm.weight", dNorm, seg);
                    if (!AceMusicConstants.IsSelfAttentionLayer(li))
                    {
                        string ap = $"{lp}.linear_attn";
                        Lin(dNorm, $"{ap}.in_proj_qkv", dProj, Hidden, ConvDim, seg);
                        Lin(dNorm, $"{ap}.in_proj_z", dZ, Hidden, ValueDim, seg);
                        Bf16Lin(dNorm, $"{ap}.in_proj_a.weight", dA, 16, seg);
                        Bf16Lin(dNorm, $"{ap}.in_proj_b.weight", dB, 16, seg);
                        var conv = new MxConv1dK4StateDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxConv1dK4StateDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            SeqLen = seq,
                            Channels = ConvDim,
                            SegmentId = seg,
                            X = dProj,
                            Weight = _weights.GetRequiredWeight($"{ap}.conv1d.weight"),
                            State = dConvStates[li],
                            Out = dConv,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv1dK4State(plan, in conv), "conv1d_k4_state");
                        var dn = new MxDeltaNetStateDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxDeltaNetStateDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            SeqLen = seq,
                            SegmentId = seg,
                            QkvConv = dConv,
                            ZGate = dZ,
                            AIn = dA,
                            BIn = dB,
                            ALog = _weights.GetRequiredWeight($"{ap}.A_log"),
                            DtBias = _weights.GetRequiredWeight($"{ap}.dt_bias"),
                            NormW = _weights.GetRequiredWeight($"{ap}.norm.weight"),
                            State = dRecStates[li],
                            Out = dAttn,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddDeltaNetState(plan, in dn), "deltanet_state");
                        Lin(dAttn, $"{ap}.out_proj", dOutProj, ValueDim, Hidden, seg);
                    }
                    else
                    {
                        string ap = $"{lp}.self_attn";
                        Lin(dNorm, $"{ap}.q_proj", dQGate, Hidden, QHeads * 2 * HeadDim, seg);
                        Lin(dNorm, $"{ap}.k_proj", dKIn, Hidden, KvHeads * HeadDim, seg);
                        Lin(dNorm, $"{ap}.v_proj", dVIn, Hidden, KvHeads * HeadDim, seg);
                        var gqa = new MxGqaAttnCacheDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxGqaAttnCacheDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            SeqLen = seq,
                            StartPos = 0,
                            Capacity = seq,
                            Causal = 1,
                            SegmentId = seg,
                            QAndGate = dQGate,
                            KIn = dKIn,
                            VIn = dVIn,
                            QNormW = _weights.GetRequiredWeight($"{ap}.q_norm.weight"),
                            KNormW = _weights.GetRequiredWeight($"{ap}.k_norm.weight"),
                            KCache = dKCache,
                            VCache = dVCache,
                            Out = dGqa,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddGqaAttnCache(plan, in gqa), "gqa_attn_cache");
                        Lin(dGqa, $"{ap}.o_proj", dOutProj, ValueDim, Hidden, seg);
                    }
                    ConvRotPlanOps.AddResidual(plan, dX, dOutProj, dX, (long)seq * Hidden, seg);

                    Rms(dX, $"{lp}.post_attention_layernorm.weight", dNorm, seg);
                    Lin(dNorm, $"{lp}.mlp.gate_proj", dGate, Hidden, MlpDim, seg);
                    Lin(dNorm, $"{lp}.mlp.up_proj", dUp, Hidden, MlpDim, seg);
                    var sw = new MxElemBinaryDesc
                    {
                        StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        DType = MxDType.BF16,
                        SegmentId = seg,
                        Count = (long)seq * MlpDim,
                        A = dGate,
                        B = dUp,
                        Out = dSw,
                    };
                    ConvRotPlanOps.Check(MxNativeMethods.PlanAddSwigluPair(plan, in sw), "swiglu_pair");
                    Lin(dSw, $"{lp}.mlp.down_proj", dMlp, MlpDim, Hidden, seg);
                    ConvRotPlanOps.AddResidual(plan, dX, dMlp, dX, (long)seq * Hidden, seg);
                }
                seg++;
                if (applyFinalNorm) Rms(dX, _prefix + "norm.weight", dOut, seg);

                // Zero token ids and streaming states before PlanCompile: with CUDA Graph enabled
                // PlanCompile executes the plan eagerly once and must not read uninitialised memory.
                var zeroTokens = new int[seq];
                var zeroConv = new byte[ConvDim * 3 * 2];
                var zeroRec = new byte[16 * 128 * 128 * 4];
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dTokens, (ReadOnlySpan<int>)zeroTokens), "zero ids");
                for (int i = 0; i < NumLayers; i++)
                {
                    ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dConvStates[i], (ReadOnlySpan<byte>)zeroConv), "zero conv state");
                    ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dRecStates[i], (ReadOnlySpan<byte>)zeroRec), "zero rec state");
                }
                ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(encoder init)");
                ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, _enableCudaGraph), "PlanCompile(encoder)");

                // PlanCompile runs the plan eagerly once; reset streaming states before the real run.
                int[] idArr = ids.ToArray();
                ReadOnlySpan<int> idSpan = idArr;
                ReadOnlySpan<byte> zc = zeroConv, zr = zeroRec;
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dTokens, idSpan), "H2D(ids)");
                for (int i = 0; i < NumLayers; i++)
                {
                    ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dConvStates[i], zc), "zero conv state");
                    ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, dRecStates[i], zr), "zero rec state");
                }
                ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(encoder)");
                ConvRotPlanOps.Check(MxNativeMethods.PlanRun(plan), "PlanRun(encoder)");

                var result = new ushort[seq * Hidden];
                ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(_ctx, result.AsSpan(), applyFinalNorm ? dOut : dX), "D2H(encoder)");
                ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "sync(encoder out)");
                return result;
            }
        }
        finally
        {
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(_ctx, b);
        }
    }

    /// <summary>Disposes the encoder (weights remain owned by the caller).</summary>
    public void Dispose()
    {
        _disposed = true;
    }
}
