using System.Runtime.InteropServices;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>Configuration for a shared Qwen3 / Qwen3-VL causal transformer text encoder.</summary>
public sealed record Qwen3EncoderConfig(
    int VocabSize,
    int HiddenDim,
    int NumLayers,
    int OutputLayerCount,
    int NumQHeads,
    int NumKvHeads,
    int HeadDim,
    int FfnDim,
    float RmsNormEps = 1e-6f,
    double RopeTheta = 1_000_000.0,
    bool ApplyFinalNorm = false,
    string Prefix = "model.")
{
    /// <summary>Standard Qwen3-4B config for Z-Image / Lumina2 (<c>hidden_states[-2]</c> = 35 layers, no final norm).</summary>
    public static Qwen3EncoderConfig ZImageQwen34B { get; } = new(
        VocabSize: 151936,
        HiddenDim: 2560,
        NumLayers: 36,
        OutputLayerCount: 35,
        NumQHeads: 32,
        NumKvHeads: 8,
        HeadDim: 128,
        FfnDim: 9728,
        RmsNormEps: 1e-6f,
        RopeTheta: 1_000_000.0,
        ApplyFinalNorm: false,
        Prefix: "model.");

    /// <summary>Qwen3-VL-8B text trunk config for Qwen-Image 2.1 (Int8-ConvRot or BF16, 36 layers, hidden 4096).</summary>
    public static Qwen3EncoderConfig Qwen3Vl8B { get; } = new(
        VocabSize: 151936,
        HiddenDim: 4096,
        NumLayers: 36,
        OutputLayerCount: 36,
        NumQHeads: 32,
        NumKvHeads: 8,
        HeadDim: 128,
        FfnDim: 12288,
        RmsNormEps: 1e-6f,
        RopeTheta: 1_000_000.0,
        ApplyFinalNorm: true,
        Prefix: "model.");
}

/// <summary>
/// Shared, high-performance L0 CUDA Graph text encoder for standard Qwen3 architectures
/// (reused by Z-Image V6 / ControlNet / Nunchaku and Qwen-Image 2.1).
/// Automatically dispatches BF16 cuBLASLt or W8A8 Int8-ConvRot Tensor Core linear layers per weight header.
/// </summary>
public sealed class Qwen3TextEncoderPlan : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly Qwen3EncoderConfig _cfg;
    private readonly bool _ownsWeights;
    private readonly BoundedLruCache<int, CompiledSeqPlan> _planCache;
    private bool _disposed;

    /// <summary>Gets the model fingerprint.</summary>
    public string Fingerprint => _weights.ModelFingerprint;

    /// <summary>Gets the active encoder configuration.</summary>
    public Qwen3EncoderConfig Config => _cfg;

    private Qwen3TextEncoderPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        Qwen3EncoderConfig cfg,
        bool ownsWeights,
        int maxCachedSeqPlans)
    {
        _ctx = ctx;
        _weights = weights;
        _cfg = cfg;
        _ownsWeights = ownsWeights;
        _planCache = new BoundedLruCache<int, CompiledSeqPlan>(maxCachedSeqPlans);
    }

    /// <summary>Loads a Qwen3 safetensors checkpoint (skipping unused tail layers beyond <see cref="Qwen3EncoderConfig.OutputLayerCount"/>).</summary>
    public static Qwen3TextEncoderPlan LoadFromSafeTensors(
        MxContextHandle ctx,
        string weightsPath,
        Qwen3EncoderConfig cfg,
        int maxCachedSeqPlans = 2)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        ArgumentNullException.ThrowIfNull(cfg);

        string pfx = cfg.Prefix.EndsWith('.') ? cfg.Prefix : cfg.Prefix + ".";
        string layersPrefix = pfx + "layers.";

        bool Filter(string name)
        {
            if (name == pfx + "embed_tokens.weight" || name == pfx + "embed_tokens.weight_scale") return true;
            if (cfg.ApplyFinalNorm && name == pfx + "norm.weight") return true;
            if (!name.StartsWith(layersPrefix, StringComparison.Ordinal)) return false;
            int dot = name.IndexOf('.', layersPrefix.Length);
            if (dot > layersPrefix.Length && int.TryParse(name.AsSpan(layersPrefix.Length, dot - layersPrefix.Length), out int li))
            {
                return li < cfg.OutputLayerCount;
            }
            return false;
        }

        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath, tensorFilter: Filter);
        return new Qwen3TextEncoderPlan(ctx, weights, cfg, ownsWeights: true, maxCachedSeqPlans);
    }

    /// <summary>Encodes exact token IDs (no padding) and returns BF16 hidden states <c>[ids.Length, HiddenDim]</c>.</summary>
    public ushort[] Encode(ReadOnlySpan<int> tokenIds, bool enableCudaGraph = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenIds.Length <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(tokenIds), "tokenIds must be non-empty.");
        }

        int seq = tokenIds.Length;
        CompiledSeqPlan compiled = _planCache.GetOrAdd(seq, s => CompileForSeq(s, enableCudaGraph));
        return compiled.Run(tokenIds);
    }

    private CompiledSeqPlan CompileForSeq(int seq, bool enableCudaGraph)
    {
        var owned = new List<IntPtr>();
        const ulong bf16 = 2UL;
        int hidden = _cfg.HiddenDim;
        int qDim = _cfg.NumQHeads * _cfg.HeadDim;
        int kvDim = _cfg.NumKvHeads * _cfg.HeadDim;
        int ffn = _cfg.FfnDim;
        int maxLinearCols = Math.Max(Math.Max(qDim, ffn), hidden);

        IntPtr dTokens = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * sizeof(int), owned);
        IntPtr dRope = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)_cfg.HeadDim * sizeof(float), owned);
        IntPtr dX = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)hidden * bf16, owned);
        IntPtr dNorm = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)hidden * bf16, owned);
        IntPtr dQ = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)qDim * bf16, owned);
        IntPtr dK = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)kvDim * bf16, owned);
        IntPtr dV = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)kvDim * bf16, owned);
        IntPtr dAttnOut = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)qDim * bf16, owned);
        IntPtr dProjOut = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)hidden * bf16, owned);
        IntPtr dGate = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)ffn * bf16, owned);
        IntPtr dUp = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)ffn * bf16, owned);
        IntPtr dSwiglu = ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)ffn * bf16, owned);

        bool anyConvRot = _weights.HasWeight($"{_cfg.Prefix}layers.0.self_attn.q_proj.weight_scale");
        IntPtr dActI8 = anyConvRot ? ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)maxLinearCols, owned) : IntPtr.Zero;
        IntPtr dActScale = anyConvRot ? ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * sizeof(float), owned) : IntPtr.Zero;
        IntPtr dGemmI32 = anyConvRot ? ConvRotPlanOps.AllocAct(_ctx, (ulong)seq * (ulong)maxLinearCols * sizeof(int), owned) : IntPtr.Zero;

        float[] ropeTable = ConvRotPlanOps.BuildNeoXRopeSinCosTable(seq, _cfg.HeadDim, _cfg.RopeTheta);
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dRope, ropeTable), "H2D(Qwen3Rope)");

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate(Qwen3TE)");
        try
        {
            string pfx = _cfg.Prefix.EndsWith('.') ? _cfg.Prefix : _cfg.Prefix + ".";
            if (_weights.HasWeight($"{pfx}embed_tokens.weight_scale"))
            {
                var embI8 = new MxEmbedI8Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedI8Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = seq,
                    HiddenDim = hidden,
                    VocabSize = _cfg.VocabSize,
                    SegmentId = 0,
                    TokenIds = dTokens,
                    WeightI8 = _weights.GetRequiredWeight($"{pfx}embed_tokens.weight"),
                    WeightScale = _weights.GetRequiredWeight($"{pfx}embed_tokens.weight_scale"),
                    Out = dX,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddEmbedI8(plan, in embI8), "qwen3.embed_i8");
            }
            else
            {
                var emb = new MxEmbedBf16Desc
                {
                    StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    SeqLen = seq,
                    Dim = hidden,
                    VocabSize = _cfg.VocabSize,
                    Base = 0,
                    SegmentId = 0,
                    Ids = dTokens,
                    Table = _weights.GetRequiredWeight($"{pfx}embed_tokens.weight"),
                    Out = dX,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddEmbedBf16(plan, in emb), "qwen3.embed");
            }

            void Linear(IntPtr x, string keyPrefix, IntPtr y, int inDim, int outDim, int seg)
            {
                if (_weights.HasWeight($"{keyPrefix}.weight_scale"))
                {
                    ConvRotPlanOps.AddConvRotLinear(plan, _weights, keyPrefix, x, y, dActI8, dActScale, dGemmI32, seq, inDim, outDim, seg);
                }
                else
                {
                    ConvRotPlanOps.AddBf16Gemm(plan, x, _weights.GetRequiredWeight($"{keyPrefix}.weight"), y, seq, outDim, inDim, seg, keyPrefix);
                }
            }

            for (int li = 0; li < _cfg.OutputLayerCount; li++)
            {
                int seg = li + 1;
                string lp = $"{pfx}layers.{li}";

                ConvRotPlanOps.AddRmsNorm(plan, dX, _weights.GetRequiredWeight($"{lp}.input_layernorm.weight"), dNorm, seq, hidden, seg, _cfg.RmsNormEps);
                Linear(dNorm, $"{lp}.self_attn.q_proj", dQ, hidden, qDim, seg);
                Linear(dNorm, $"{lp}.self_attn.k_proj", dK, hidden, kvDim, seg);
                Linear(dNorm, $"{lp}.self_attn.v_proj", dV, hidden, kvDim, seg);

                if (_weights.HasWeight($"{lp}.self_attn.q_norm.weight"))
                {
                    ConvRotPlanOps.AddRmsNorm(plan, dQ, _weights.GetRequiredWeight($"{lp}.self_attn.q_norm.weight"), dQ, seq * _cfg.NumQHeads, _cfg.HeadDim, seg, _cfg.RmsNormEps);
                }
                if (_weights.HasWeight($"{lp}.self_attn.k_norm.weight"))
                {
                    ConvRotPlanOps.AddRmsNorm(plan, dK, _weights.GetRequiredWeight($"{lp}.self_attn.k_norm.weight"), dK, seq * _cfg.NumKvHeads, _cfg.HeadDim, seg, _cfg.RmsNormEps);
                }

                ConvRotPlanOps.AddRope(plan, dQ, dRope, dQ, seq, _cfg.NumQHeads, _cfg.HeadDim, seg);
                ConvRotPlanOps.AddRope(plan, dK, dRope, dK, seq, _cfg.NumKvHeads, _cfg.HeadDim, seg);
                ConvRotPlanOps.AddGqaSdpa(plan, dQ, dK, dV, dAttnOut, seq, _cfg.NumQHeads, _cfg.NumKvHeads, _cfg.HeadDim, isCausal: true, seg);
                Linear(dAttnOut, $"{lp}.self_attn.o_proj", dProjOut, qDim, hidden, seg);
                ConvRotPlanOps.AddResidual(plan, dX, dProjOut, dX, (long)seq * hidden, seg);

                ConvRotPlanOps.AddRmsNorm(plan, dX, _weights.GetRequiredWeight($"{lp}.post_attention_layernorm.weight"), dNorm, seq, hidden, seg, _cfg.RmsNormEps);
                Linear(dNorm, $"{lp}.mlp.gate_proj", dGate, hidden, ffn, seg);
                Linear(dNorm, $"{lp}.mlp.up_proj", dUp, hidden, ffn, seg);
                ConvRotPlanOps.AddSwigluPair(plan, dGate, dUp, dSwiglu, (long)seq * ffn, seg);
                Linear(dSwiglu, $"{lp}.mlp.down_proj", dProjOut, ffn, hidden, seg);
                ConvRotPlanOps.AddResidual(plan, dX, dProjOut, dX, (long)seq * hidden, seg);
            }

            if (_cfg.ApplyFinalNorm)
            {
                ConvRotPlanOps.AddRmsNorm(plan, dX, _weights.GetRequiredWeight($"{pfx}norm.weight"), dX, seq, hidden, _cfg.OutputLayerCount + 1, _cfg.RmsNormEps);
            }

            // Initialize dTokens with valid zero IDs before CUDA Graph capture warmup
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<int>(_ctx, dTokens, new int[seq]), "H2D(InitTokens)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Qwen3TE)");
            return new CompiledSeqPlan(_ctx, plan, owned, dTokens, dX, seq, hidden);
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
        _planCache.Dispose();
        if (_ownsWeights) _weights.Dispose();
    }

    private sealed class CompiledSeqPlan : IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly MxPlanHandle _plan;
        private readonly List<IntPtr> _owned;
        private readonly IntPtr _dTokens;
        private readonly IntPtr _dOut;
        private readonly int _seq;
        private readonly int _hidden;
        private bool _disposed;

        public CompiledSeqPlan(MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> owned, IntPtr dTokens, IntPtr dOut, int seq, int hidden)
        {
            _ctx = ctx;
            _plan = plan;
            _owned = owned;
            _dTokens = dTokens;
            _dOut = dOut;
            _seq = seq;
            _hidden = hidden;
        }

        public ushort[] Run(ReadOnlySpan<int> ids)
        {
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _dTokens, ids), "H2D(Qwen3Tokens)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Qwen3TE)");
            ushort[] output = new ushort[_seq * _hidden];
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, output, _dOut), "D2H(Qwen3Out)");
            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(Qwen3TE)");
            return output;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _plan.Dispose();
            foreach (IntPtr b in _owned) MxNativeMethods.BufFree(_ctx, b);
            _owned.Clear();
        }
    }
}
