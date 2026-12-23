using System.Globalization;
using System.Text.Json;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Compiles a declarative <see cref="MxGraphDocument"/> (<c>.mxgraph.json</c> v1) into a CUDA-Graph-backed
/// <see cref="IGpuCompiledMxGraph"/> or emits reusable declarative subgraphs into an existing <see cref="IGpuPlanBuilder"/>
/// with <b>1:1 full operator parity</b> across every <see cref="IGpuPlanBuilder"/> primitive (Audit I02, J01).
/// Works identically in-process and across out-of-process sandboxes (<c>RemoteHostGpuComputeService</c>).
/// </summary>
public static class MxGraphPlanCompiler
{
    /// <summary>
    /// Compiles <paramref name="document"/> against <paramref name="gpu"/> and <paramref name="weights"/>
    /// (with optional converted <paramref name="weightOverrides"/>, compile-time symbolic dimension overrides,
    /// string templates, and optional <paramref name="loraPatch"/> bypass injection).
    /// </summary>
    public static IGpuCompiledMxGraph Compile(
        IGpuComputeService gpu,
        MxGraphDocument document,
        IGpuWeightStore? weights = null,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides = null,
        IReadOnlyDictionary<string, int>? symbolicDimOverrides = null,
        bool enableCudaGraph = true,
        IReadOnlyDictionary<string, string>? stringTemplates = null,
        IGpuWeightPatch? loraPatch = null,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver = null)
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
            EmitOps(pb, document.Ops, dims, stringTemplates, buffers, weights, weightOverrides, loraPatch, loraKeyResolver);
            IGpuPlan plan = pb.Compile(enableCudaGraph);
            return new CompiledMxGraph(document.Name, plan, dims, buffers, ownedBuffers);
        }
        catch
        {
            foreach (IGpuBuffer b in ownedBuffers) b.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Emits a declarative <see cref="MxGraphDocument"/> subgraph directly into an existing <see cref="IGpuPlanBuilder"/>
    /// using caller-provided activation <paramref name="buffers"/>, symbolic dimensions, string templates (e.g. layer prefixes),
    /// and optional <paramref name="loraPatch"/> injection (Audit J01).
    /// </summary>
    public static void EmitIntoBuilder(
        IGpuPlanBuilder pb,
        MxGraphDocument document,
        IReadOnlyDictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights = null,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides = null,
        IReadOnlyDictionary<string, int>? symbolicDimOverrides = null,
        IReadOnlyDictionary<string, string>? stringTemplates = null,
        IGpuWeightPatch? loraPatch = null,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver = null)
    {
        ArgumentNullException.ThrowIfNull(pb);
        ArgumentNullException.ThrowIfNull(document);
        ArgumentNullException.ThrowIfNull(buffers);
        if (document.SchemaVersion != MxGraphDocument.CurrentSchemaVersion)
        {
            throw new InvalidDataException($"Unsupported MxGraph schema_version={document.SchemaVersion}.");
        }

        var dims = new Dictionary<string, int>(document.SymbolicDims, StringComparer.Ordinal);
        if (symbolicDimOverrides is not null)
        {
            foreach (KeyValuePair<string, int> kv in symbolicDimOverrides) dims[kv.Key] = kv.Value;
        }
        EmitOps(pb, document.Ops, dims, stringTemplates, buffers, weights, weightOverrides, loraPatch, loraKeyResolver);
    }

    private static bool EvalGuard(string? whenExpr, Dictionary<string, int> dims, IGpuWeightPatch? loraPatch)
    {
        if (string.IsNullOrWhiteSpace(whenExpr)) return true;
        string expr = whenExpr.Trim();
        bool negate = false;
        if (expr.StartsWith('!'))
        {
            negate = true;
            expr = expr[1..].Trim();
        }
        bool val = string.Equals(expr, "has_lora", StringComparison.OrdinalIgnoreCase)
            ? loraPatch is not null
            : EvalIntExpr(expr, dims) != 0;
        return negate ? !val : val;
    }

    private static void EmitOps(
        IGpuPlanBuilder pb,
        IReadOnlyList<MxGraphOpDef> ops,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        IReadOnlyDictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides,
        IGpuWeightPatch? loraPatch,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver)
    {
        foreach (MxGraphOpDef op in ops)
        {
            if (!EvalGuard(op.When, dims, loraPatch)) continue;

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
                        EmitOps(pb, op.Body, dims, stringTemplates, buffers, weights, weightOverrides, loraPatch, loraKeyResolver);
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
            IGpuBuffer Arg(string key) => ResolveBuffer(op, key, required: true, dims, stringTemplates, buffers, weights, weightOverrides)!;
            IGpuBuffer? OptArg(string key) => ResolveBuffer(op, key, required: false, dims, stringTemplates, buffers, weights, weightOverrides);
            int AttrInt(string key, int def = 0) => ReadAttrInt(op, key, dims, def);
            long AttrLong(string key, long def = 0) => ReadAttrLong(op, key, dims, def);
            float AttrFloat(string key, float def = 0f) => ReadAttrFloat(op, key, def);
            bool AttrBool(string key, bool def = false) => ReadAttrBool(op, key, def);
            string AttrStr(string key, string def = "") => ExpandTemplate(ReadAttrStr(op, key, def), dims, stringTemplates);
            GpuDType AttrDType(string key, GpuDType def) => ReadAttrDType(op, key, def);

            switch (op.Op.ToLowerInvariant())
            {
                // --- Dense Linear & Normalization ---
                case "gemm":
                    pb.AddGemm(Arg("a"), Arg("b"), Arg("c"), AttrInt("m"), AttrInt("n"), AttrInt("k"),
                        AttrDType("dt_a", GpuDType.Bf16), AttrDType("dt_b", GpuDType.Bf16), AttrDType("dt_c", GpuDType.Bf16),
                        AttrBool("trans_a", false), AttrBool("trans_b", true), AttrFloat("alpha", 1f), AttrFloat("beta", 0f), seg);
                    break;
                case "rmsnorm":
                    pb.AddRmsNorm(Arg("x"), Arg("weight"), Arg("y"), AttrInt("rows"), AttrInt("dim"), AttrFloat("eps", 1e-6f), OptArg("shift"), OptArg("scale"), seg);
                    break;
                case "layernorm":
                    pb.AddLayerNorm(Arg("x"), Arg("y"), AttrInt("rows"), AttrInt("dim"), AttrFloat("eps", 1e-5f), OptArg("weight"), OptArg("bias"), OptArg("shift"), OptArg("scale"), seg);
                    break;

                // --- Activations, Elementwise & Tensor Transforms ---
                case "silu":
                    pb.AddSilu(Arg("x"), Arg("y"), AttrLong("count"), seg);
                    break;
                case "gelu":
                    pb.AddGelu(Arg("x"), Arg("y"), AttrLong("count"), seg);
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
                case "add_bias":
                    pb.AddAddBias(Arg("x"), Arg("bias"), Arg("y"), AttrInt("rows"), AttrInt("cols"), seg);
                    break;
                case "residual":
                    pb.AddResidual(Arg("a"), Arg("b"), Arg("y"), AttrLong("count"), seg, AttrDType("dtype", GpuDType.Bf16));
                    break;
                case "residual_gate":
                    pb.AddResidualGate(Arg("x"), Arg("residual"), Arg("gate"), Arg("y"), AttrInt("rows"), AttrInt("dim"), seg);
                    break;
                case "concat_seq":
                    pb.AddConcatSeq(Arg("a"), Arg("b"), Arg("y"), AttrLong("count_a"), AttrLong("count_b"), seg);
                    break;
                case "copy_submatrix":
                    pb.AddCopySubmatrix(Arg("src"), Arg("y"), AttrInt("rows"), AttrInt("cols"), AttrInt("src_stride_cols"), AttrInt("src_row_offset", 0), AttrInt("src_col_offset", 0), seg);
                    break;
                case "split_qkv":
                    pb.AddSplitQkv(Arg("qkv"), Arg("q"), Arg("k"), Arg("v"), AttrInt("rows"), AttrInt("dim"), seg);
                    break;

                // --- Embeddings, RoPE, Attention & KV-Cache ---
                case "embed_bf16":
                    pb.AddEmbedBf16(OptArg("ids"), Arg("table"), Arg("y"), AttrInt("seq"), AttrInt("dim"), AttrInt("vocab"), AttrInt("base_offset", 0), seg);
                    break;
                case "embed_i8":
                    pb.AddEmbedI8(Arg("ids"), Arg("table"), Arg("row_scales"), Arg("y"), AttrInt("seq"), AttrInt("dim"), AttrInt("vocab"), seg);
                    break;
                case "rope":
                    pb.AddRope(Arg("x"), Arg("cos_sin"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "rope_interleaved":
                    pb.AddRopeInterleaved(Arg("x"), Arg("cos_sin"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "sdpa":
                    pb.AddSdpa(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "sdpa_masked":
                    pb.AddSdpaMasked(Arg("q"), Arg("k"), Arg("v"), OptArg("valid_seq_len"), Arg("y"), AttrInt("seq"), AttrInt("num_heads"), AttrInt("head_dim"), seg);
                    break;
                case "gqa_sdpa":
                    pb.AddGqaSdpa(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq"), AttrInt("num_q_heads"), AttrInt("num_kv_heads"), AttrInt("head_dim"), AttrBool("is_causal", false), seg);
                    break;
                case "gqa_cache":
                    pb.AddGqaAttnCache(Arg("q_and_gate"), Arg("k"), Arg("v"), Arg("q_norm_w"), Arg("k_norm_w"), Arg("k_cache"), Arg("v_cache"), Arg("y"),
                        AttrInt("seq"), AttrInt("start_pos", 0), AttrInt("capacity"), AttrBool("is_causal", true), OptArg("pos_buf"), seg);
                    break;
                case "logits_gemv":
                    pb.AddLogitsGemvBf16(Arg("x"), Arg("table"), Arg("y"), AttrInt("rows"), AttrInt("k"), seg);
                    break;
                case "cross_attn":
                {
                    int hd = AttrInt("head_dim");
                    float sc = AttrFloat("scale", 0f);
                    if (sc <= 0f) sc = 1.0f / MathF.Sqrt(Math.Max(1, hd));
                    pb.AddCrossAttn(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("seq_q"), AttrInt("seq_kv"), AttrInt("num_heads"), hd, sc, OptArg("attn_bias"), seg);
                    break;
                }

                // --- 2D / 3D / 1D Convolutions, VAE & Audio Ops ---
                case "groupnorm":
                    pb.AddGroupNorm(Arg("x"), Arg("weight"), Arg("bias"), Arg("y"), AttrInt("c"), AttrInt("h"), AttrInt("w"), AttrInt("num_groups", 32), AttrBool("apply_silu", false), AttrFloat("eps", 1e-6f), seg);
                    break;
                case "conv2d":
                    pb.AddConv2d(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("h"), AttrInt("w"), AttrInt("k_size", 3), AttrInt("pad", 1), seg);
                    break;
                case "conv2d_s2":
                    pb.AddConv2dStride2(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("h"), AttrInt("w"), seg);
                    break;
                case "upsample2x":
                    pb.AddUpsample2x(Arg("x"), Arg("y"), AttrInt("c"), AttrInt("h"), AttrInt("w"), seg);
                    break;
                case "vae_attn":
                    pb.AddVaeAttn(Arg("q"), Arg("k"), Arg("v"), Arg("y"), AttrInt("c"), AttrInt("spatial_len"), seg);
                    break;
                case "vae_res_shortcut":
                    pb.AddVaeResShortcut(Arg("x"), Arg("y"), AttrInt("mode"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("h"), AttrInt("w"), AttrInt("factor_s", 2), AttrInt("factor_t", 1), seg);
                    break;
                case "nchw_to_nhwc":
                    pb.AddNchwToNhwc(Arg("x"), Arg("y"), AttrInt("h"), AttrInt("w"), seg);
                    break;
                case "nhwc_to_nchw":
                    pb.AddNhwcToNchw(Arg("x"), Arg("y"), AttrInt("h"), AttrInt("w"), seg);
                    break;
                case "conv1d":
                    pb.AddConv1d(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("length"), AttrInt("k_size", 3), AttrInt("stride", 1), AttrInt("pad", 0), AttrInt("dilation", 1), AttrBool("apply_gelu", false), AttrDType("dtype", GpuDType.Bf16), seg);
                    break;
                case "conv3d_causal":
                    pb.AddConv3dCausal(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("t"), AttrInt("h"), AttrInt("w"), AttrInt("kt", 3), AttrInt("kh", 3), AttrInt("kw", 3), AttrInt("pad_h", 1), AttrInt("pad_w", 1), seg);
                    break;
                case "snake":
                    pb.AddSnake(Arg("x"), Arg("alpha"), Arg("y"), AttrInt("channels"), AttrInt("length"), seg);
                    break;

                // --- Quantization & LoRA (Audit J01: full 1:1 parity!) ---
                case "convrot_linear":
                {
                    if (weights is null) throw new InvalidOperationException("MxGraph op 'convrot_linear' requires an IGpuWeightStore.");
                    string pfx = AttrStr("prefix");
                    pb.AddConvRotLinear(weights, pfx, Arg("x"), Arg("y"), Arg("act_i8"), Arg("act_scale"), Arg("gemm_i32"),
                        AttrInt("rows"), AttrInt("in_dim"), AttrInt("out_dim"), seg, AttrBool("has_bias", true));
                    break;
                }
                case "dequant_q4km":
                    pb.AddDequantQ4KM(Arg("src"), Arg("y"), AttrLong("num_blocks"), seg);
                    break;
                case "dequant_gguf":
                    pb.AddDequantGguf(Arg("src"), Arg("y"), AttrLong("num_blocks"), (GgufQuantType)AttrInt("quant_type"), seg);
                    break;
                case "dequant_fp8":
                    pb.AddDequantFp8(Arg("src"), OptArg("scale"), Arg("y"), AttrInt("rows"), AttrInt("cols"), AttrDType("fp8_dtype", GpuDType.Fp8E4M3), AttrInt("scale_mode", 0), seg);
                    break;
                case "fp8_gemm":
                    pb.AddFp8Gemm(Arg("a"), Arg("b"), Arg("c"), AttrInt("m"), AttrInt("n"), AttrInt("k"),
                        AttrDType("dt_a", GpuDType.Fp8E4M3), AttrDType("dt_b", GpuDType.Fp8E4M3), AttrDType("dt_c", GpuDType.Bf16),
                        OptArg("a_scale"), OptArg("b_scale"), AttrFloat("alpha", 1f), AttrFloat("beta", 0f), AttrBool("fast_accum", true), seg);
                    break;
                case "quant_fp8":
                    pb.AddQuantFp8(Arg("src"), Arg("y"), Arg("scale"), AttrInt("rows"), AttrInt("cols"), seg);
                    break;
                case "fused_w8a16_fp8":
                    pb.AddFusedW8A16Fp8Gemm(Arg("a"), Arg("b"), OptArg("b_scale"), Arg("c"), AttrInt("m"), AttrInt("n"), AttrInt("k"),
                        AttrDType("fp8_dtype", GpuDType.Fp8E4M3), AttrInt("scale_mode", 0), AttrFloat("alpha", 1f), AttrFloat("beta", 0f), seg);
                    break;
                case "w4a16_gemm":
                    pb.AddW4A16Gemm(Arg("a"), Arg("qweight"), Arg("scales"), OptArg("qzeros"), Arg("c"), AttrInt("m"), AttrInt("n"), AttrInt("k"),
                        AttrInt("group_size", 128), AttrInt("format", 0), seg);
                    break;
                case "svdq_int4":
                    pb.AddSvdqInt4DequantBf16(Arg("qweight"), Arg("scales"), OptArg("smooth"), Arg("y"), AttrInt("rows"), AttrInt("cols"), AttrInt("group_size", 64), seg);
                    break;
                case "dequant_i8":
                    pb.AddDequantI8(Arg("weight"), Arg("row_scales"), Arg("y"), AttrInt("rows"), AttrInt("cols"), AttrDType("out_dtype", GpuDType.Bf16), seg);
                    break;
                case "dequant_w4a8":
                    pb.AddDequantW4A8(Arg("weight"), Arg("codebook"), Arg("s_channel"), Arg("s_rel"), Arg("y"), AttrInt("rows"), AttrInt("cols"), AttrDType("out_dtype", GpuDType.Bf16), seg);
                    break;
                case "lora_bypass":
                {
                    if (loraPatch is null) break;
                    IGpuBuffer? mid = OptArg("mid");
                    if (mid is null) break;
                    string rawKey = AttrStr("key");
                    string? resolvedKey = loraKeyResolver is not null
                        ? loraKeyResolver(loraPatch, rawKey)
                        : (loraPatch.HasLayer(rawKey) ? rawKey : null);
                    if (resolvedKey is not null)
                    {
                        pb.AddLoraLinearBypass(loraPatch, resolvedKey, Arg("x"), Arg("y"), mid, AttrInt("rows"), seg);
                    }
                    break;
                }

                // --- Native / PTX Extensions ---
                case "custom_op":
                {
                    var bufList = new List<IGpuBuffer>();
                    for (int bi = 0; ; bi++)
                    {
                        IGpuBuffer? b = OptArg($"buf{bi}");
                        if (b is null) break;
                        bufList.Add(b);
                    }
                    string udB64 = AttrStr("user_data_b64");
                    byte[] ud = udB64.Length == 0 ? [] : Convert.FromBase64String(udB64);
                    pb.AddCustomOp(AttrStr("op_name"), bufList, ud, seg);
                    break;
                }
                case "ptx_kernel":
                {
                    var bufList = new List<IGpuBuffer>();
                    for (int bi = 0; ; bi++)
                    {
                        IGpuBuffer? b = OptArg($"buf{bi}");
                        if (b is null) break;
                        bufList.Add(b);
                    }
                    pb.AddPtxKernel(AttrStr("module_id"), AttrStr("kernel_name"),
                        (uint)AttrInt("grid_x", 1), (uint)AttrInt("grid_y", 1), (uint)AttrInt("grid_z", 1),
                        (uint)AttrInt("block_x", 1), (uint)AttrInt("block_y", 1), (uint)AttrInt("block_z", 1),
                        (uint)AttrInt("shared_mem", 0), bufList, segmentId: seg);
                    break;
                }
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
        IReadOnlyDictionary<string, string>? stringTemplates,
        IReadOnlyDictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides)
    {
        if (op.Args is null || !op.Args.TryGetValue(key, out string? rawRef) || string.IsNullOrWhiteSpace(rawRef))
        {
            if (required) throw new InvalidDataException($"MxGraph op '{op.Op}' missing required arg '{key}'.");
            return null;
        }
        string expanded = ExpandTemplate(rawRef, dims, stringTemplates);
        if (expanded.StartsWith("w:", StringComparison.Ordinal))
        {
            string wName = expanded[2..];
            if (weightOverrides is not null && weightOverrides.TryGetValue(wName, out IGpuBuffer? ov)) return ov;
            if (weights is not null && weights.HasWeight(wName)) return weights.GetWeight(wName);
            if (!required) return null;
            throw new KeyNotFoundException($"MxGraph weight tensor '{wName}' not found for op '{op.Op}'.");
        }
        if (buffers.TryGetValue(expanded, out IGpuBuffer? buf)) return buf;
        if (!required) return null;
        throw new KeyNotFoundException($"MxGraph activation buffer '{expanded}' not found for op '{op.Op}'.");
    }

    private static string ExpandTemplate(string template, Dictionary<string, int> dims, IReadOnlyDictionary<string, string>? stringTemplates)
    {
        if (!template.Contains('{', StringComparison.Ordinal)) return template;
        string result = template;
        if (stringTemplates is not null)
        {
            foreach (KeyValuePair<string, string> kv in stringTemplates)
            {
                string token = "{" + kv.Key + "}";
                if (result.Contains(token, StringComparison.Ordinal))
                {
                    result = result.Replace(token, kv.Value, StringComparison.Ordinal);
                }
            }
        }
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

    private static string ReadAttrStr(MxGraphOpDef op, string key, string def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind == JsonValueKind.String ? el.GetString() ?? def : def;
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

        for (int i = trimmed.Length - 1; i >= 1; i--)
        {
            char c = trimmed[i];
            if (c == '+') return EvalIntExpr(trimmed[..i], dims) + EvalIntExpr(trimmed[(i + 1)..], dims);
            if (c == '-') return EvalIntExpr(trimmed[..i], dims) - EvalIntExpr(trimmed[(i + 1)..], dims);
        }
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
        "fp8_e4m3" or "e4m3" => GpuDType.Fp8E4M3,
        "fp8_e5m2" or "e5m2" => GpuDType.Fp8E5M2,
        _ => throw new NotSupportedException($"Unsupported MxGraph dtype '{dt}'."),
    };

    private static ulong DTypeBytes(GpuDType dt) => dt switch
    {
        GpuDType.F32 or GpuDType.I32 => 4UL,
        GpuDType.F16 or GpuDType.Bf16 => 2UL,
        GpuDType.I8 or GpuDType.U8 or GpuDType.Fp8E4M3 or GpuDType.Fp8E5M2 => 1UL,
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
