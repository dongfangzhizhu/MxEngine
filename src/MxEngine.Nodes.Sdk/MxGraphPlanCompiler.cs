using System.Globalization;
using System.Text.Json;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Compiles a declarative <see cref="MxGraphDocument"/> (<c>.mxgraph.json</c> v1) into a CUDA-Graph-backed
/// <see cref="IGpuCompiledMxGraph"/> using exclusively <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/>
/// (Audit I02). Works identically in-process and across out-of-process sandboxes (<c>RemoteHostGpuComputeService</c>).
/// </summary>
public static class MxGraphPlanCompiler
{
    /// <summary>
    /// Compiles <paramref name="document"/> against <paramref name="gpu"/> and <paramref name="weights"/>
    /// (with optional converted <paramref name="weightOverrides"/> and compile-time symbolic dimension overrides).
    /// </summary>
    public static IGpuCompiledMxGraph Compile(
        IGpuComputeService gpu,
        MxGraphDocument document,
        IGpuWeightStore? weights = null,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides = null,
        IReadOnlyDictionary<string, int>? symbolicDimOverrides = null,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        ArgumentNullException.ThrowIfNull(document);
        if (document.SchemaVersion != MxGraphDocument.CurrentSchemaVersion)
        {
            throw new InvalidDataException($"Unsupported MxGraph schema_version={document.SchemaVersion}.");
        }

        var dims = new Dictionary<string, int>(document.SymbolicDims, StringComparer.Ordinal);
        if (symbolicDimOverrides is not null)
        {
            foreach (KeyValuePair<string, int> kv in symbolicDimOverrides) dims[kv.Key] = kv.Value;
        }

        var buffers = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal);
        var ownedBuffers = new List<IGpuBuffer>();
        try
        {
            foreach (MxGraphBufferDef bdef in document.Buffers)
            {
                if (string.IsNullOrWhiteSpace(bdef.Name))
                    throw new InvalidDataException("MxGraph buffer definition missing 'name'.");
                long elems = 1;
                foreach (string dimExpr in bdef.Shape)
                {
                    long v = EvalIntExpr(dimExpr, dims);
                    if (v <= 0) throw new InvalidDataException($"Buffer '{bdef.Name}' dimension '{dimExpr}' evaluated to {v}.");
                    elems = checked(elems * v);
                }
                GpuDType dt = ParseDType(bdef.DType);
                ulong bytes = checked((ulong)elems * DTypeBytes(dt));
                IGpuBuffer buf = gpu.Alloc(GpuMemoryPool.Activation, bytes);
                ownedBuffers.Add(buf);
                buffers[bdef.Name] = buf;
            }

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            EmitOps(pb, document.Ops, dims, buffers, weights, weightOverrides);
            IGpuPlan plan = pb.Compile(enableCudaGraph);
            return new CompiledMxGraph(document.Name, plan, dims, buffers, ownedBuffers);
        }
        catch
        {
            foreach (IGpuBuffer b in ownedBuffers) b.Dispose();
            throw;
        }
    }

    private static void EmitOps(
        IGpuPlanBuilder pb,
        IReadOnlyList<MxGraphOpDef> ops,
        Dictionary<string, int> dims,
        Dictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides)
    {
        foreach (MxGraphOpDef op in ops)
        {
            if (string.Equals(op.Op, "repeat", StringComparison.OrdinalIgnoreCase))
            {
                string varName = string.IsNullOrWhiteSpace(op.Var) ? "i" : op.Var!;
                int count = (int)EvalIntExpr(op.Count ?? "0", dims);
                if (op.Body is null || op.Body.Count == 0) continue;
                bool hadPrev = dims.TryGetValue(varName, out int prevVal);
                try
                {
                    for (int idx = 0; idx < count; idx++)
                    {
                        dims[varName] = idx;
                        EmitOps(pb, op.Body, dims, buffers, weights, weightOverrides);
                    }
                }
                finally
                {
                    if (hadPrev) dims[varName] = prevVal;
                    else dims.Remove(varName);
                }
                continue;
            }

            int seg = string.IsNullOrWhiteSpace(op.Segment) ? 0 : (int)EvalIntExpr(op.Segment!, dims);
            IGpuBuffer Arg(string key) => ResolveBuffer(op, key, required: true, dims, buffers, weights, weightOverrides)!;
            IGpuBuffer? OptArg(string key) => ResolveBuffer(op, key, required: false, dims, buffers, weights, weightOverrides);
            int AttrInt(string key, int def = 0) => ReadAttrInt(op, key, dims, def);
            long AttrLong(string key, long def = 0) => ReadAttrLong(op, key, dims, def);
            float AttrFloat(string key, float def = 0f) => ReadAttrFloat(op, key, def);
            bool AttrBool(string key, bool def = false) => ReadAttrBool(op, key, def);
            GpuDType AttrDType(string key, GpuDType def) => ReadAttrDType(op, key, def);

            switch (op.Op.ToLowerInvariant())
            {
                case "embed_bf16":
                    pb.AddEmbedBf16(OptArg("ids"), Arg("table"), Arg("y"), AttrInt("seq"), AttrInt("dim"), AttrInt("vocab"), AttrInt("base_offset", 0), seg);
                    break;
                case "layernorm":
                    pb.AddLayerNorm(Arg("x"), Arg("y"), AttrInt("rows"), AttrInt("dim"), AttrFloat("eps", 1e-5f), OptArg("weight"), OptArg("bias"), OptArg("shift"), OptArg("scale"), seg);
                    break;
                case "rmsnorm":
                    pb.AddRmsNorm(Arg("x"), Arg("weight"), Arg("y"), AttrInt("rows"), AttrInt("dim"), AttrFloat("eps", 1e-6f), OptArg("shift"), OptArg("scale"), seg);
                    break;
                case "gemm":
                    pb.AddGemm(Arg("a"), Arg("b"), Arg("c"), AttrInt("m"), AttrInt("n"), AttrInt("k"),
                        AttrDType("dt_a", GpuDType.Bf16), AttrDType("dt_b", GpuDType.Bf16), AttrDType("dt_c", GpuDType.Bf16),
                        AttrBool("trans_a", false), AttrBool("trans_b", true), AttrFloat("alpha", 1f), AttrFloat("beta", 0f), seg);
                    break;
                case "add_bias":
                    pb.AddAddBias(Arg("x"), Arg("bias"), Arg("y"), AttrInt("rows"), AttrInt("cols"), seg);
                    break;
                case "residual":
                    pb.AddResidual(Arg("a"), Arg("b"), Arg("y"), AttrLong("count"), seg, AttrDType("dtype", GpuDType.Bf16));
                    break;
                case "residual_gate":
                    pb.AddResidualGate(Arg("x"), Arg("residual"), Arg("gate"), Arg("y"), AttrInt("rows"), AttrInt("dim"), seg);
                    break;
                case "gelu":
                    pb.AddGelu(Arg("x"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "silu":
                    pb.AddSilu(Arg("x"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "tanh":
                    pb.AddTanh(Arg("x"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "swiglu":
                    pb.AddSwigluPair(Arg("gate"), Arg("up"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "geglu":
                    pb.AddGegluPair(Arg("a"), Arg("b"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "sdpa":
                    pb.AddSdpa(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "gqa_sdpa":
                    pb.AddGqaSdpa(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq"), AttrInt("num_q_heads"), AttrInt("num_kv_heads"), AttrInt("head_dim"), AttrBool("is_causal", false), seg);
                    break;
                case "cross_attn":
                    pb.AddCrossAttn(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq_q"), AttrInt("seq_kv"), AttrInt("num_heads"), AttrInt("head_dim"), AttrFloat("scale", 1f), OptArg("attn_bias"), seg);
                    break;
                case "rope":
                    pb.AddRope(Arg("x"), Arg("cos_sin"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "rope_interleaved":
                    pb.AddRopeInterleaved(Arg("x"), Arg("cos_sin"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "groupnorm":
                    pb.AddGroupNorm(Arg("x"), Arg("weight"), Arg("bias"), Arg("y"), AttrInt("c"), AttrInt("h"), AttrInt("w"), AttrInt("num_groups", 32), AttrBool("apply_silu", false), AttrFloat("eps", 1e-6f), seg);
                    break;
                case "conv2d":
                    pb.AddConv2d(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("h"), AttrInt("w"), AttrInt("k_size", 3), AttrInt("pad", 1), seg);
                    break;
                case "upsample2x":
                    pb.AddUpsample2x(Arg("x"), Arg("y"), AttrInt("c"), AttrInt("h"), AttrInt("w"), seg);
                    break;
                case "vae_attn":
                    pb.AddVaeAttn(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("c"), AttrInt("spatial_len"), seg);
                    break;
                case "split_qkv":
                    pb.AddSplitQkv(Arg("qkv"), Arg("q"), Arg("k"), Arg("v"), AttrInt("rows"), AttrInt("dim"), seg);
                    break;
                default:
                    throw new NotSupportedException($"Unsupported MxGraph operator '{op.Op}'.");
            }
        }
    }

    private static IGpuBuffer? ResolveBuffer(
        MxGraphOpDef op,
        string key,
        bool required,
        Dictionary<string, int> dims,
        Dictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides)
    {
        if (op.Args is null || !op.Args.TryGetValue(key, out string? rawRef) || string.IsNullOrWhiteSpace(rawRef))
        {
            if (required) throw new InvalidDataException($"MxGraph op '{op.Op}' missing required arg '{key}'.");
            return null;
        }
        string expanded = ExpandTemplate(rawRef, dims);
        if (expanded.StartsWith("w:", StringComparison.Ordinal))
        {
            string wName = expanded[2..];
            if (weightOverrides is not null && weightOverrides.TryGetValue(wName, out IGpuBuffer? ov)) return ov;
            if (weights is not null && weights.HasWeight(wName)) return weights.GetWeight(wName);
            throw new KeyNotFoundException($"MxGraph weight tensor '{wName}' not found for op '{op.Op}'.");
        }
        if (buffers.TryGetValue(expanded, out IGpuBuffer? buf)) return buf;
        throw new KeyNotFoundException($"MxGraph activation buffer '{expanded}' not found for op '{op.Op}'.");
    }

    private static string ExpandTemplate(string template, Dictionary<string, int> dims)
    {
        if (!template.Contains('{', StringComparison.Ordinal)) return template;
        string result = template;
        foreach (KeyValuePair<string, int> kv in dims)
        {
            string token = "{" + kv.Key + "}";
            if (result.Contains(token, StringComparison.Ordinal))
            {
                result = result.Replace(token, kv.Value.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
            }
        }
        return result;
    }

    private static int ReadAttrInt(MxGraphOpDef op, string key, Dictionary<string, int> dims, int def) =>
        checked((int)ReadAttrLong(op, key, dims, def));

    private static long ReadAttrLong(MxGraphOpDef op, string key, Dictionary<string, int> dims, long def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind switch
        {
            JsonValueKind.Number => el.GetInt64(),
            JsonValueKind.String => EvalIntExpr(el.GetString() ?? "0", dims),
            _ => def,
        };
    }

    private static float ReadAttrFloat(MxGraphOpDef op, string key, float def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind == JsonValueKind.Number ? el.GetSingle() : def;
    }

    private static bool ReadAttrBool(MxGraphOpDef op, string key, bool def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind is JsonValueKind.True or JsonValueKind.False ? el.GetBoolean() : def;
    }

    private static GpuDType ReadAttrDType(MxGraphOpDef op, string key, GpuDType def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind == JsonValueKind.String ? ParseDType(el.GetString()!) : def;
    }

    /// <summary>Evaluates simple integer symbolic expressions supporting <c>+</c>, <c>-</c>, <c>*</c>, <c>/</c>.</summary>
    internal static long EvalIntExpr(string expr, Dictionary<string, int> dims)
    {
        string trimmed = expr.Trim();
        if (long.TryParse(trimmed, NumberStyles.Integer, CultureInfo.InvariantCulture, out long lit)) return lit;
        if (dims.TryGetValue(trimmed, out int sym)) return sym;

        // Parse + / - (lowest precedence, right-to-left)
        for (int i = trimmed.Length - 1; i >= 1; i--)
        {
            char c = trimmed[i];
            if (c == '+') return EvalIntExpr(trimmed[..i], dims) + EvalIntExpr(trimmed[(i + 1)..], dims);
            if (c == '-') return EvalIntExpr(trimmed[..i], dims) - EvalIntExpr(trimmed[(i + 1)..], dims);
        }
        // Parse * / (higher precedence, right-to-left)
        for (int i = trimmed.Length - 1; i >= 1; i--)
        {
            char c = trimmed[i];
            if (c == '*') return checked(EvalIntExpr(trimmed[..i], dims) * EvalIntExpr(trimmed[(i + 1)..], dims));
            if (c == '/') return EvalIntExpr(trimmed[..i], dims) / EvalIntExpr(trimmed[(i + 1)..], dims);
        }
        throw new InvalidDataException($"Cannot resolve MxGraph symbolic expression '{expr}'.");
    }

    private static GpuDType ParseDType(string dt) => dt.Trim().ToLowerInvariant() switch
    {
        "f32" or "fp32" or "float32" => GpuDType.F32,
        "f16" or "fp16" or "float16" => GpuDType.F16,
        "bf16" or "bfloat16" => GpuDType.Bf16,
        "i32" or "int32" => GpuDType.I32,
        "i8" or "int8" => GpuDType.I8,
        "u8" or "uint8" => GpuDType.U8,
        _ => throw new NotSupportedException($"Unsupported MxGraph dtype '{dt}'."),
    };

    private static ulong DTypeBytes(GpuDType dt) => dt switch
    {
        GpuDType.F32 or GpuDType.I32 => 4UL,
        GpuDType.F16 or GpuDType.Bf16 => 2UL,
        GpuDType.I8 or GpuDType.U8 => 1UL,
        _ => throw new NotSupportedException($"Unsupported MxGraph buffer dtype '{dt}'."),
    };

    private sealed class CompiledMxGraph(
        string name,
        IGpuPlan plan,
        Dictionary<string, int> resolvedDims,
        Dictionary<string, IGpuBuffer> buffers,
        List<IGpuBuffer> ownedBuffers) : IGpuCompiledMxGraph
    {
        private bool _disposed;
        public string Name => name;
        public IGpuPlan Plan => plan;
        public bool UsingCudaGraph => plan.UsingCudaGraph;
        public IReadOnlyDictionary<string, int> ResolvedDims => resolvedDims;
        public IGpuBuffer GetBuffer(string bufName) => buffers[bufName];
        public void Run() { ObjectDisposedException.ThrowIf(_disposed, this); plan.Run(); }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            plan.Dispose();
            foreach (IGpuBuffer b in ownedBuffers) b.Dispose();
        }
    }
}
