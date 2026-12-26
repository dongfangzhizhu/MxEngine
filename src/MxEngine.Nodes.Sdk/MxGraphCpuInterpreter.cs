using System.Globalization;
using System.Text.Json;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Naive, easy-to-audit CPU FP32 reference interpreter for declarative <see cref="MxGraphDocument"/> graphs
/// (Guide P1-2, AGENTS.md N-01). Enables GPU-less CI to verify graph semantics and GPU tests to cross-check
/// <see cref="MxGraphPlanCompiler"/> CUDA kernels directly against exact CPU math.
/// </summary>
public static class MxGraphCpuInterpreter
{
    /// <summary>
    /// Executes <paramref name="document"/> on CPU using FP32 accumulation (honoring BF16 rounding on BF16 outputs),
    /// returning a map of all buffer names to their FP32 values.
    /// </summary>
    public static Dictionary<string, float[]> Execute(
        MxGraphDocument document,
        IReadOnlyDictionary<string, float[]> inputs,
        IReadOnlyDictionary<string, float[]>? weights = null,
        IReadOnlyDictionary<string, int>? symbolicDimOverrides = null,
        IReadOnlyDictionary<string, string>? stringTemplates = null)
    {
        ArgumentNullException.ThrowIfNull(document);
        ArgumentNullException.ThrowIfNull(inputs);
        if (document.SchemaVersion != MxGraphDocument.CurrentSchemaVersion)
        {
            throw new InvalidDataException($"Unsupported MxGraph schema_version={document.SchemaVersion}.");
        }

        var dims = new Dictionary<string, int>(document.SymbolicDims, StringComparer.Ordinal);
        if (symbolicDimOverrides is not null)
        {
            foreach (KeyValuePair<string, int> kv in symbolicDimOverrides) dims[kv.Key] = kv.Value;
        }

        var buffers = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var dtypes = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (MxGraphBufferDef bdef in document.Buffers)
        {
            long elems = 1;
            long firstDim = 1;
            for (int i = 0; i < bdef.Shape.Count; i++)
            {
                long v = EvalInt(bdef.Shape[i], dims);
                if (v <= 0) throw new InvalidDataException($"Buffer '{bdef.Name}' dimension '{bdef.Shape[i]}' evaluated to {v}.");
                if (i == 0) firstDim = v;
                elems = checked(elems * v);
            }
            dtypes[bdef.Name] = bdef.DType.ToLowerInvariant();
            if (!string.IsNullOrWhiteSpace(bdef.AliasOf))
            {
                string aliasParent = bdef.AliasOf!;
                if (aliasParent.StartsWith("w:", StringComparison.Ordinal))
                {
                    // Weight alias slice (`alias_of: "w:<tensor>"`, offset_elems): read-only sub-view copy
                    // of the host weight array for CPU reference execution (Audit P1-4 residual).
                    string weightName = aliasParent[2..];
                    if (weights is null || !weights.TryGetValue(weightName, out float[]? wParent))
                        throw new KeyNotFoundException($"Weight '{weightName}' not found for alias buffer '{bdef.Name}'.");
                    long offElems = string.IsNullOrWhiteSpace(bdef.OffsetElems) ? 0L : EvalInt(bdef.OffsetElems!, dims);
                    if (offElems < 0 || offElems > wParent.Length || elems > wParent.Length - offElems)
                        throw new InvalidDataException(
                            $"Alias buffer '{bdef.Name}' slice [{offElems},{offElems + elems}) exceeds weight '{weightName}' length {wParent.Length}.");
                    float[] view = new float[checked((int)elems)];
                    Array.Copy(wParent, offElems, view, 0, elems);
                    buffers[bdef.Name] = view;
                }
                else if (!buffers.TryGetValue(aliasParent, out float[]? aliasParentBuf))
                {
                    throw new KeyNotFoundException($"Alias buffer '{bdef.Name}' parent '{aliasParent}' not declared.");
                }
                else
                {
                    buffers[bdef.Name] = aliasParentBuf;
                }
            }
            else
            {
                float[] arr = new float[checked((int)elems)];
                if (string.Equals(bdef.Init, "ones", StringComparison.OrdinalIgnoreCase))
                {
                    Array.Fill(arr, 1.0f);
                }
                else if (string.Equals(bdef.Init, "eye", StringComparison.OrdinalIgnoreCase))
                {
                    int n = (int)firstDim;
                    for (int i = 0; i < n && i * n + i < arr.Length; i++) arr[i * n + i] = 1.0f;
                }
                else if (bdef.Init is not null && bdef.Init.Trim().StartsWith("fill:", StringComparison.OrdinalIgnoreCase))
                {
                    string rawValue = bdef.Init.Trim()["fill:".Length..].Trim();
                    if (!float.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out float fillValue))
                    {
                        throw new InvalidDataException($"Invalid MxGraph buffer init '{bdef.Init}' (expected fill:<float>).");
                    }
                    Array.Fill(arr, fillValue);
                }
                buffers[bdef.Name] = arr;
            }
        }

        foreach (KeyValuePair<string, float[]> kv in inputs)
        {
            if (buffers.TryGetValue(kv.Key, out float[]? dst))
            {
                Array.Copy(kv.Value, 0, dst, 0, Math.Min(kv.Value.Length, dst.Length));
            }
            else
            {
                buffers[kv.Key] = (float[])kv.Value.Clone();
            }
        }

        ExecuteOps(document.Ops, document.Subgraphs, dims, stringTemplates, buffers, dtypes, weights);
        return buffers;
    }

    private static void ExecuteOps(
        IReadOnlyList<MxGraphOpDef> ops,
        Dictionary<string, MxGraphDocument>? subgraphs,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? templates,
        Dictionary<string, float[]> buffers,
        Dictionary<string, string> dtypes,
        IReadOnlyDictionary<string, float[]>? weights)
    {
        foreach (MxGraphOpDef op in ops)
        {
            if (!EvalWhen(op.When, dims, templates, weights)) continue;

            if (string.Equals(op.Op, "repeat", StringComparison.OrdinalIgnoreCase))
            {
                string varName = string.IsNullOrWhiteSpace(op.Var) ? "i" : op.Var!;
                int count = (int)EvalInt(op.Count ?? "0", dims);
                bool hadPrev = dims.TryGetValue(varName, out int prev);
                try
                {
                    for (int i = 0; i < count; i++)
                    {
                        dims[varName] = i;
                        if (op.Body is not null) ExecuteOps(op.Body, subgraphs, dims, templates, buffers, dtypes, weights);
                    }
                }
                finally
                {
                    if (hadPrev) dims[varName] = prev; else dims.Remove(varName);
                }
                continue;
            }

            if (string.Equals(op.Op, "call", StringComparison.OrdinalIgnoreCase))
            {
                string target = Expand(op.Target ?? string.Empty, dims, templates);
                if (subgraphs is null || !subgraphs.TryGetValue(target, out MxGraphDocument? sub))
                    throw new KeyNotFoundException($"Subgraph '{target}' not found.");
                var subDims = new Dictionary<string, int>(sub.SymbolicDims, StringComparer.Ordinal);
                foreach (KeyValuePair<string, int> kv in dims) subDims[kv.Key] = kv.Value;
                if (op.Attrs is not null)
                {
                    foreach (KeyValuePair<string, JsonElement> kv in op.Attrs)
                    {
                        subDims[kv.Key] = kv.Value.ValueKind == JsonValueKind.Number
                            ? kv.Value.GetInt32()
                            : checked((int)EvalInt(kv.Value.GetString()!, dims));
                    }
                }
                var subTpl = templates is not null
                    ? new Dictionary<string, string>(templates, StringComparer.Ordinal)
                    : new Dictionary<string, string>(StringComparer.Ordinal);
                if (op.Templates is not null)
                {
                    foreach (KeyValuePair<string, string> kv in op.Templates) subTpl[kv.Key] = Expand(kv.Value, dims, templates);
                }
                var subBufs = new Dictionary<string, float[]>(buffers, StringComparer.Ordinal);
                if (op.Args is not null)
                {
                    foreach (KeyValuePair<string, string> kv in op.Args) subBufs[kv.Key] = Resolve(op, kv.Key, true, dims, templates, buffers, weights)!;
                }
                ExecuteOps(sub.Ops, subgraphs, subDims, subTpl, subBufs, dtypes, weights);
                continue;
            }

            float[] Arg(string k) => Resolve(op, k, true, dims, templates, buffers, weights)!;
            float[]? OptArg(string k) => Resolve(op, k, false, dims, templates, buffers, weights);
            int AttrInt(string k, int def = 0) => ReadInt(op, k, dims, def);
            float AttrFloat(string k, float def = 0f) => ReadFloat(op, k, def);
            bool AttrBool(string k, bool def = false) => ReadBool(op, k, def);
            string AttrStr(string k, string def = "") => Expand(ReadStr(op, k, def), dims, templates);

            string opLower = op.Op.ToLowerInvariant();
            switch (opLower)
            {
                case "gemm":
                {
                    float[] a = Arg("a"), b = Arg("b"), c = Arg("c");
                    int m = AttrInt("m"), n = AttrInt("n"), k = AttrInt("k");
                    bool tA = AttrBool("trans_a", false), tB = AttrBool("trans_b", true);
                    float alpha = AttrFloat("alpha", 1f), beta = AttrFloat("beta", 0f);
                    float[] tmp = new float[m * n];
                    for (int i = 0; i < m; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            double acc = 0.0;
                            for (int p = 0; p < k; p++)
                            {
                                float va = tA ? a[p * m + i] : a[i * k + p];
                                float vb = tB ? b[j * k + p] : b[p * n + j];
                                acc += (double)va * vb;
                            }
                            tmp[i * n + j] = (float)(alpha * acc + (beta != 0f ? beta * c[i * n + j] : 0.0));
                        }
                    }
                    Array.Copy(tmp, 0, c, 0, m * n);
                    break;
                }
                case "transpose_2d":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int rows = AttrInt("rows"), cols = AttrInt("cols");
                    bool outBf16 = string.Equals(AttrStr("out_dtype", AttrStr("dtype", "bf16")), "bf16", StringComparison.OrdinalIgnoreCase);
                    float[] tmp = new float[rows * cols];
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                        {
                            float v = x[r * cols + c];
                            tmp[c * rows + r] = outBf16 ? RoundBf16(v) : v;
                        }
                    Array.Copy(tmp, 0, y, 0, tmp.Length);
                    break;
                }
                case "broadcast_add_ch":
                {
                    float[] x = Arg("x"), bias = Arg("bias"), y = Arg("y");
                    int ch = AttrInt("channels"), hw = AttrInt("hw");
                    for (int c = 0; c < ch; c++)
                    {
                        float bv = bias[c];
                        int row = c * hw;
                        for (int p = 0; p < hw; p++) y[row + p] = x[row + p] + bv;
                    }
                    break;
                }
                case "elem_binary_bc":
                {
                    float[] a = Arg("a"), b = Arg("b"), y = Arg("y");
                    int rows = AttrInt("rows"), cols = AttrInt("cols");
                    string kind = AttrStr("op_kind", "add").ToLowerInvariant();
                    string bc = AttrStr("broadcast", "same").ToLowerInvariant();
                    for (int r = 0; r < rows; r++)
                    {
                        for (int c = 0; c < cols; c++)
                        {
                            int idx = r * cols + c;
                            int bIdx = bc switch { "row" => c, "col" => r, "scalar" => 0, _ => idx };
                            y[idx] = kind switch
                            {
                                "add" => a[idx] + b[bIdx],
                                "sub" => a[idx] - b[bIdx],
                                "mul" => a[idx] * b[bIdx],
                                "div" => a[idx] / b[bIdx],
                                _ => throw new NotSupportedException($"Unsupported op_kind '{kind}'."),
                            };
                        }
                    }
                    break;
                }
                case "elem_binary_nd":
                {
                    float[] a = Arg("a"), b = Arg("b"), y = Arg("y");
                    int rank = AttrInt("rank", 3);
                    if (rank < 1 || rank > 8)
                        throw new InvalidDataException($"elem_binary_nd rank {rank} outside [1, 8].");
                    int[] aSh = ReadIntArray(op, "a_shape", dims, rank);
                    int[] bSh = ReadIntArray(op, "b_shape", dims, rank);
                    int[] oSh = ReadIntArray(op, "out_shape", dims, rank);
                    int total = 1;
                    int[] aStride = new int[rank];
                    int[] bStride = new int[rank];
                    int aMul = 1, bMul = 1;
                    for (int d = rank - 1; d >= 0; --d)
                    {
                        if (oSh[d] <= 0) throw new InvalidDataException($"elem_binary_nd non-positive out_shape[{d}]={oSh[d]}.");
                        if (aSh[d] != 1 && aSh[d] != oSh[d])
                            throw new InvalidDataException($"elem_binary_nd a_shape[{d}]={aSh[d]} incompatible with out_shape[{d}]={oSh[d]}.");
                        if (bSh[d] != 1 && bSh[d] != oSh[d])
                            throw new InvalidDataException($"elem_binary_nd b_shape[{d}]={bSh[d]} incompatible with out_shape[{d}]={oSh[d]}.");
                        aStride[d] = aMul;
                        bStride[d] = bMul;
                        aMul *= aSh[d];
                        bMul *= bSh[d];
                        total = checked(total * oSh[d]);
                    }
                    if (total > y.Length) throw new InvalidDataException($"elem_binary_nd output shape exceeds destination buffer ({total} > {y.Length}).");
                    string ndKind = AttrStr("op_kind", "add").ToLowerInvariant();
                    for (int idx = 0; idx < total; ++idx)
                    {
                        int rem = idx, aOff = 0, bOff = 0;
                        for (int d = rank - 1; d >= 0; --d)
                        {
                            int coord = rem % oSh[d];
                            rem /= oSh[d];
                            if (aSh[d] != 1) aOff += coord * aStride[d];
                            if (bSh[d] != 1) bOff += coord * bStride[d];
                        }
                        if (aOff >= a.Length || bOff >= b.Length)
                            throw new InvalidDataException("elem_binary_nd broadcast index exceeds source buffer length.");
                        y[idx] = ndKind switch
                        {
                            "add" => a[aOff] + b[bOff],
                            "sub" => a[aOff] - b[bOff],
                            "mul" => a[aOff] * b[bOff],
                            "div" => a[aOff] / b[bOff],
                            _ => throw new NotSupportedException($"Unsupported op_kind '{ndKind}'."),
                        };
                    }
                    break;
                }
                case "cast_f32_to_bf16":
                case "cast":
                {
                    float[] src = Arg("src"), dst = Arg("dst");
                    int cnt = AttrInt("count");
                    bool toBf16 = opLower == "cast_f32_to_bf16" || string.Equals(AttrStr("out_dtype", "bf16"), "bf16", StringComparison.OrdinalIgnoreCase);
                    for (int i = 0; i < cnt; i++) dst[i] = toBf16 ? RoundBf16(src[i]) : src[i];
                    break;
                }
                case "copy":
                case "copy_d2d":
                {
                    float[] src = OptArg("src") ?? Arg("x");
                    float[] dst = OptArg("dst") ?? Arg("y");
                    int cnt = op.Attrs is not null && op.Attrs.ContainsKey("count")
                        ? AttrInt("count")
                        : Math.Min(src.Length, dst.Length);
                    Array.Copy(src, 0, dst, 0, cnt);
                    break;
                }
                case "residual":
                {
                    float[] a = Arg("a"), b = Arg("b"), y = Arg("y");
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) y[i] = a[i] + b[i];
                    break;
                }
                case "add_bias":
                {
                    float[] x = Arg("x"), bias = Arg("bias"), y = Arg("y");
                    int rows = AttrInt("rows"), cols = AttrInt("cols");
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            y[r * cols + c] = x[r * cols + c] + bias[c];
                    break;
                }
                case "silu":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) y[i] = x[i] / (1.0f + MathF.Exp(-x[i]));
                    break;
                }
                case "gelu":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int cnt = AttrInt("count");
                    const float c0 = 0.7978845608f; // sqrt(2/pi)
                    for (int i = 0; i < cnt; i++)
                    {
                        float v = x[i];
                        y[i] = 0.5f * v * (1.0f + MathF.Tanh(c0 * (v + 0.044715f * v * v * v)));
                    }
                    break;
                }
                case "tanh":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) y[i] = MathF.Tanh(x[i]);
                    break;
                }
                case "quick_gelu":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) y[i] = x[i] / (1.0f + MathF.Exp(-1.702f * x[i]));
                    break;
                }
                case "sincos_embedding":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int count = AttrInt("count");
                    int dim = AttrInt("dim");
                    bool flipCosFirst = AttrBool("flip_sin_to_cos", true);
                    int half = dim / 2;
                    double logMax = Math.Log(10000.0);
                    for (int c = 0; c < count; c++)
                    {
                        double v = x[c];
                        for (int i = 0; i < half; i++)
                        {
                            double ang = v * Math.Exp(-logMax * i / half);
                            float co = (float)Math.Cos(ang);
                            float si = (float)Math.Sin(ang);
                            y[c * dim + i] = flipCosFirst ? co : si;
                            y[c * dim + half + i] = flipCosFirst ? si : co;
                        }
                    }
                    break;
                }
                case "swiglu":
                {
                    float[] gate = Arg("gate"), up = Arg("up"), y = Arg("y");
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) y[i] = (gate[i] / (1.0f + MathF.Exp(-gate[i]))) * up[i];
                    break;
                }
                case "geglu":
                {
                    float[] a = Arg("a"), b = Arg("b"), y = Arg("y");
                    int cnt = AttrInt("count");
                    const float c0 = 0.7978845608f;
                    for (int i = 0; i < cnt; i++)
                    {
                        float g = a[i];
                        float geluG = 0.5f * g * (1.0f + MathF.Tanh(c0 * (g + 0.044715f * g * g * g)));
                        y[i] = geluG * b[i];
                    }
                    break;
                }
                case "rmsnorm":
                {
                    float[] x = Arg("x"), w = Arg("weight"), y = Arg("y");
                    float[]? shift = OptArg("shift"), scale = OptArg("scale");
                    int rows = AttrInt("rows"), dim = AttrInt("dim");
                    float eps = AttrFloat("eps", 1e-6f);
                    for (int r = 0; r < rows; r++)
                    {
                        double ss = 0.0;
                        int off = r * dim;
                        for (int d = 0; d < dim; d++) ss += (double)x[off + d] * x[off + d];
                        float invRms = (float)(1.0 / Math.Sqrt(ss / dim + eps));
                        for (int d = 0; d < dim; d++)
                        {
                            float v = x[off + d] * invRms * w[d];
                            if (scale is not null) v *= (1.0f + scale[d]);
                            if (shift is not null) v += shift[d];
                            y[off + d] = v;
                        }
                    }
                    break;
                }
                case "layernorm":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    float[]? w = OptArg("weight"), b = OptArg("bias"), shift = OptArg("shift"), scale = OptArg("scale");
                    int rows = AttrInt("rows"), dim = AttrInt("dim");
                    float eps = AttrFloat("eps", 1e-5f);
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * dim;
                        double mean = 0.0;
                        for (int d = 0; d < dim; d++) mean += x[off + d];
                        mean /= dim;
                        double var = 0.0;
                        for (int d = 0; d < dim; d++) { double diff = x[off + d] - mean; var += diff * diff; }
                        float invStd = (float)(1.0 / Math.Sqrt(var / dim + eps));
                        for (int d = 0; d < dim; d++)
                        {
                            float v = (float)((x[off + d] - mean) * invStd);
                            if (w is not null) v *= w[d];
                            if (b is not null) v += b[d];
                            if (scale is not null) v *= (1.0f + scale[d]);
                            if (shift is not null) v += shift[d];
                            y[off + d] = v;
                        }
                    }
                    break;
                }
                case "groupnorm":
                {
                    float[] x = Arg("x"), w = Arg("weight"), b = Arg("bias"), y = Arg("y");
                    int c = AttrInt("c"), h = AttrInt("h"), wDim = AttrInt("w"), groups = AttrInt("num_groups", 32);
                    bool applySilu = AttrBool("apply_silu", false);
                    float eps = AttrFloat("eps", 1e-5f);
                    int hw = h * wDim, cpg = c / groups, gSize = cpg * hw;
                    for (int g = 0; g < groups; g++)
                    {
                        double mean = 0.0;
                        for (int ci = 0; ci < cpg; ci++)
                        {
                            int row = (g * cpg + ci) * hw;
                            for (int p = 0; p < hw; p++) mean += x[row + p];
                        }
                        mean /= gSize;
                        double var = 0.0;
                        for (int ci = 0; ci < cpg; ci++)
                        {
                            int row = (g * cpg + ci) * hw;
                            for (int p = 0; p < hw; p++) { double d = x[row + p] - mean; var += d * d; }
                        }
                        float invStd = (float)(1.0 / Math.Sqrt(var / gSize + eps));
                        for (int ci = 0; ci < cpg; ci++)
                        {
                            int ch = g * cpg + ci;
                            int row = ch * hw;
                            for (int p = 0; p < hw; p++)
                            {
                                float v = (float)((x[row + p] - mean) * invStd) * w[ch] + b[ch];
                                if (applySilu) v = v / (1.0f + MathF.Exp(-v));
                                y[row + p] = v;
                            }
                        }
                    }
                    break;
                }
                case "copy_submatrix":
                {
                    float[] src = Arg("src"), y = Arg("y");
                    int rows = AttrInt("rows"), cols = AttrInt("cols"), stride = AttrInt("src_stride_cols");
                    int rOff = AttrInt("src_row_offset"), cOff = AttrInt("src_col_offset");
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            y[r * cols + c] = src[(rOff + r) * stride + cOff + c];
                    break;
                }
                case "scale_bf16":
                {
                    float[] src = Arg("src"), dst = Arg("dst");
                    float sc = AttrFloat("scale", 1f);
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++) dst[i] = src[i] * sc;
                    break;
                }
                case "linear_combine_f32":
                {
                    float[] dst = Arg("dst"), a = Arg("a");
                    float[]? b = OptArg("b"), c = OptArg("c");
                    float wa = AttrFloat("wa", 1f), wb = AttrFloat("wb", 0f), wc = AttrFloat("wc", 0f);
                    int cnt = AttrInt("count");
                    for (int i = 0; i < cnt; i++)
                    {
                        float v = wa * a[i];
                        if (b is not null) v += wb * b[i];
                        if (c is not null) v += wc * c[i];
                        dst[i] = v;
                    }
                    break;
                }
                case "sdpa":
                case "cross_attn":
                {
                    float[] q = Arg("q"), k = Arg("k"), v = Arg("v"), y = Arg("y");
                    float[]? attnBias = OptArg("attn_bias");
                    int seqQ = opLower == "sdpa" ? AttrInt("seq") : AttrInt("seq_q");
                    int seqKv = opLower == "sdpa" ? AttrInt("seq") : AttrInt("seq_kv");
                    int heads = AttrInt("num_heads"), hd = AttrInt("head_dim");
                    int rawKv = opLower == "sdpa" ? heads : AttrInt("num_kv_heads", 0);
                    int kvHeads = rawKv > 0 ? rawKv : heads;
                    if (heads <= 0 || hd <= 0 || kvHeads <= 0 || kvHeads > heads || (heads % kvHeads) != 0)
                        throw new InvalidDataException(
                            $"cross_attn num_kv_heads={kvHeads} must divide num_heads={heads} (GQA).");
                    int group = heads / kvHeads;
                    float sc = AttrFloat("scale", 0f);
                    if (sc <= 0f) sc = 1.0f / MathF.Sqrt(hd);
                    double[] scores = new double[seqKv];
                    int hidden = heads * hd;
                    int kvHidden = kvHeads * hd;
                    for (int h = 0; h < heads; h++)
                    {
                        int hOff = h * hd;
                        int kvOff = (h / group) * hd;
                        for (int iq = 0; iq < seqQ; iq++)
                        {
                            double maxS = double.NegativeInfinity;
                            for (int ik = 0; ik < seqKv; ik++)
                            {
                                double dot = 0.0;
                                for (int d = 0; d < hd; d++) dot += (double)q[iq * hidden + hOff + d] * k[ik * kvHidden + kvOff + d];
                                double score = dot * sc;
                                if (attnBias is not null) score += attnBias[h * seqQ * seqKv + iq * seqKv + ik];
                                scores[ik] = score;
                                if (scores[ik] > maxS) maxS = scores[ik];
                            }
                            double sumE = 0.0;
                            for (int ik = 0; ik < seqKv; ik++) { scores[ik] = Math.Exp(scores[ik] - maxS); sumE += scores[ik]; }
                            for (int d = 0; d < hd; d++)
                            {
                                double acc = 0.0;
                                for (int ik = 0; ik < seqKv; ik++) acc += (scores[ik] / sumE) * v[ik * kvHidden + kvOff + d];
                                y[iq * hidden + hOff + d] = (float)acc;
                            }
                        }
                    }
                    break;
                }
                case "conv2d":
                {
                    float[] x = Arg("x"), w = Arg("weight"), y = Arg("y");
                    float[]? bias = OptArg("bias");
                    int ci = AttrInt("c_in"), co = AttrInt("c_out"), h = AttrInt("h"), wd = AttrInt("w");
                    int ks = AttrInt("k_size", 3), pad = AttrInt("pad", 1);
                    int hw = h * wd;
                    for (int oc = 0; oc < co; oc++)
                    {
                        float bv = bias is not null ? bias[oc] : 0f;
                        for (int oy = 0; oy < h; oy++)
                        {
                            for (int ox = 0; ox < wd; ox++)
                            {
                                double acc = bv;
                                for (int ic = 0; ic < ci; ic++)
                                    for (int ky = 0; ky < ks; ky++)
                                        for (int kx = 0; kx < ks; kx++)
                                        {
                                            int iy = oy + ky - pad, ix = ox + kx - pad;
                                            if ((uint)iy < (uint)h && (uint)ix < (uint)wd)
                                                acc += (double)x[ic * hw + iy * wd + ix] * w[((oc * ci + ic) * ks + ky) * ks + kx];
                                        }
                                y[oc * hw + oy * wd + ox] = (float)acc;
                            }
                        }
                    }
                    break;
                }
                case "upsample2x":
                {
                    float[] x = Arg("x"), y = Arg("y");
                    int c = AttrInt("c"), h = AttrInt("h"), wd = AttrInt("w");
                    for (int ch = 0; ch < c; ch++)
                        for (int oy = 0; oy < h * 2; oy++)
                            for (int ox = 0; ox < wd * 2; ox++)
                                y[ch * (h * 2 * wd * 2) + oy * (wd * 2) + ox] = x[ch * (h * wd) + (oy / 2) * wd + (ox / 2)];
                    break;
                }
                default:
                    throw new NotSupportedException($"MxGraphCpuInterpreter does not yet support op '{op.Op}'.");
            }
        }
    }

    private static float RoundBf16(float v) => DiffusionMath.Bf16ToFloat(DiffusionMath.FloatToBf16(v));

    private static float[]? Resolve(
        MxGraphOpDef op, string key, bool required, Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? templates, Dictionary<string, float[]> buffers, IReadOnlyDictionary<string, float[]>? weights)
    {
        if (op.Args is null || !op.Args.TryGetValue(key, out string? raw) || string.IsNullOrWhiteSpace(raw))
        {
            if (required) throw new InvalidDataException($"MxGraph op '{op.Op}' missing required arg '{key}'.");
            return null;
        }
        string expanded = Expand(raw, dims, templates);
        if (expanded.StartsWith("w:", StringComparison.Ordinal))
        {
            string wName = expanded[2..];
            if (weights is not null && weights.TryGetValue(wName, out float[]? wArr)) return wArr;
            if (!required) return null;
            throw new KeyNotFoundException($"Weight '{wName}' not found for CPU interpreter op '{op.Op}'.");
        }
        if (buffers.TryGetValue(expanded, out float[]? buf)) return buf;
        if (!required) return null;
        throw new KeyNotFoundException($"Buffer '{expanded}' not found for CPU interpreter op '{op.Op}'.");
    }

    private static bool EvalWhen(string? when, Dictionary<string, int> dims, IReadOnlyDictionary<string, string>? templates, IReadOnlyDictionary<string, float[]>? weights)
    {
        if (string.IsNullOrWhiteSpace(when)) return true;
        string expr = when.Trim();
        bool negate = expr.StartsWith('!');
        if (negate) expr = expr[1..].Trim();
        bool val;
        if (string.Equals(expr, "has_lora", StringComparison.OrdinalIgnoreCase)) val = false;
        else if (expr.StartsWith("has_weight:", StringComparison.OrdinalIgnoreCase))
        {
            string wKey = Expand(expr["has_weight:".Length..].Trim(), dims, templates);
            val = weights is not null && weights.ContainsKey(wKey);
        }
        else val = EvalInt(expr, dims) != 0;
        return negate ? !val : val;
    }

    private static string Expand(string tpl, Dictionary<string, int> dims, IReadOnlyDictionary<string, string>? templates)
    {
        if (!tpl.Contains('{', StringComparison.Ordinal)) return tpl;
        string r = tpl;
        if (templates is not null)
            foreach (KeyValuePair<string, string> kv in templates) r = r.Replace("{" + kv.Key + "}", kv.Value, StringComparison.Ordinal);
        foreach (KeyValuePair<string, int> kv in dims) r = r.Replace("{" + kv.Key + "}", kv.Value.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        return r;
    }

    private static int ReadInt(MxGraphOpDef op, string key, Dictionary<string, int> dims, int def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind == JsonValueKind.Number ? el.GetInt32() : checked((int)EvalInt(el.GetString()!, dims));
    }

    private static float ReadFloat(MxGraphOpDef op, string key, float def) =>
        op.Attrs is not null && op.Attrs.TryGetValue(key, out JsonElement el) && el.ValueKind == JsonValueKind.Number
            ? el.GetSingle() : def;

    private static bool ReadBool(MxGraphOpDef op, string key, bool def)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return def;
        return el.ValueKind == JsonValueKind.True || (el.ValueKind == JsonValueKind.Number && el.GetInt32() != 0);
    }

    private static string ReadStr(MxGraphOpDef op, string key, string def) =>
        op.Attrs is not null && op.Attrs.TryGetValue(key, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString() ?? def : def;

    private static int[] ReadIntArray(MxGraphOpDef op, string key, Dictionary<string, int> dims, int rank)
    {
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el) || el.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"MxGraph op '{op.Op}' missing integer array attr '{key}'.");
        if (el.GetArrayLength() < rank)
            throw new InvalidDataException($"MxGraph op '{op.Op}' attr '{key}' has {el.GetArrayLength()} entries, expected {rank}.");
        int[] result = new int[rank];
        int i = 0;
        foreach (JsonElement item in el.EnumerateArray())
        {
            if (i >= rank) break;
            result[i++] = item.ValueKind == JsonValueKind.Number ? item.GetInt32() : checked((int)EvalInt(item.GetString()!, dims));
        }
        return result;
    }

    private static long EvalInt(string expr, Dictionary<string, int> dims)
    {
        string s = expr.Trim();
        if (long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long lit)) return lit;
        if (dims.TryGetValue(s, out int sym)) return sym;
        int p = 0;
        return ParseAddSub(s, ref p, dims);
    }

    private static long ParseAddSub(string s, ref int p, Dictionary<string, int> dims)
    {
        long left = ParseMulDiv(s, ref p, dims);
        while (true)
        {
            SkipWs(s, ref p);
            if (p >= s.Length) break;
            char ch = s[p];
            if (ch == '+') { p++; left = checked(left + ParseMulDiv(s, ref p, dims)); }
            else if (ch == '-') { p++; left = checked(left - ParseMulDiv(s, ref p, dims)); }
            else break;
        }
        return left;
    }

    private static long ParseMulDiv(string s, ref int p, Dictionary<string, int> dims)
    {
        long left = ParseAtom(s, ref p, dims);
        while (true)
        {
            SkipWs(s, ref p);
            if (p >= s.Length) break;
            char ch = s[p];
            if (ch == '*') { p++; left = checked(left * ParseAtom(s, ref p, dims)); }
            else if (ch == '/') { p++; left /= ParseAtom(s, ref p, dims); }
            else break;
        }
        return left;
    }

    private static long ParseAtom(string s, ref int p, Dictionary<string, int> dims)
    {
        SkipWs(s, ref p);
        if (p < s.Length && s[p] == '(')
        {
            p++;
            long v = ParseAddSub(s, ref p, dims);
            SkipWs(s, ref p);
            if (p < s.Length && s[p] == ')') p++;
            return v;
        }
        int start = p;
        while (p < s.Length && (char.IsLetterOrDigit(s[p]) || s[p] == '_')) p++;
        string tok = s[start..p];
        if (long.TryParse(tok, NumberStyles.Integer, CultureInfo.InvariantCulture, out long n)) return n;
        if (dims.TryGetValue(tok, out int v2)) return v2;
        throw new InvalidDataException($"Unknown symbolic dimension '{tok}' in MxGraph expression '{s}'.");
    }

    private static void SkipWs(string s, ref int p) { while (p < s.Length && char.IsWhiteSpace(s[p])) p++; }
}
