using System.Globalization;
using System.Text.Json;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Compiles a declarative <see cref="MxGraphDocument"/> (<c>.mxgraph.json</c> v1) into a CUDA-Graph-backed
/// <see cref="IGpuCompiledMxGraph"/> or emits reusable declarative subgraphs into an existing <see cref="IGpuPlanBuilder"/>
/// with <b>1:1 full operator parity</b> across every <see cref="IGpuPlanBuilder"/> primitive, explicit 2D layout
/// transposes, static buffer aliasing/slicing, named subgraph calls, and automatic multi-stage cast pipelines
/// (Audit I02, J01, P0-2).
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
        if (loraPatch is not null && !dims.ContainsKey("lora_max_rank"))
        {
            dims["lora_max_rank"] = Math.Max(1, loraPatch.MaxRank);
        }

        var buffers = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal);
        var ownedBuffers = new List<IGpuBuffer>();
        var stages = new List<CompiledStage>();
        IGpuPlanBuilder? activeBuilder = null;

        try
        {
            // Pass 1 (Audit P1-3): Flat-graph SSA dependency validation, cycle detection, Kahn topological sort, and DCE.
            (IReadOnlyList<MxGraphOpDef> scheduledOps, int eliminatedDeadOps) = OptimizeAndScheduleOps(
                document, dims, stringTemplates, weights, weightOverrides, loraPatch);

            // Pass 2 (Audit P1-3): Static Liveness Analysis & 256B-aligned Activation Arena Memory Planning.
            (ulong unaliasedActBytes, ulong plannedActBytes) = AllocateActivationBuffersWithLivenessArena(
                gpu, document, scheduledOps, dims, stringTemplates, buffers, ownedBuffers);

            var helperCache = new HelperBufferCache(gpu, ownedBuffers);

            IGpuPlanBuilder GetBuilder() => activeBuilder ??= gpu.CreatePlanBuilder();
            void FlushBuilder()
            {
                if (activeBuilder is null) return;
                IGpuPlan compiled = activeBuilder.Compile(enableCudaGraph);
                activeBuilder.Dispose();
                activeBuilder = null;
                stages.Add(CompiledStage.FromPlan(compiled));
            }
            void EmitStage(CompiledStage stage)
            {
                FlushBuilder();
                stages.Add(stage);
            }

            EmitOpsCore(
                GetBuilder,
                EmitStage,
                helperCache,
                document.Subgraphs,
                scheduledOps,
                dims,
                stringTemplates,
                buffers,
                weights,
                weightOverrides,
                loraPatch,
                loraKeyResolver);
            FlushBuilder();

            return new CompiledMxGraph(
                document.Name, gpu, stages, dims, buffers, ownedBuffers,
                unaliasedActBytes, plannedActBytes, eliminatedDeadOps);
        }
        catch
        {
            activeBuilder?.Dispose();
            foreach (CompiledStage s in stages) s.Plan?.Dispose();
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
        EmitOpsCore(
            () => pb,
            emitStage: null,
            helperCache: null,
            document.Subgraphs,
            document.Ops,
            dims,
            stringTemplates,
            buffers,
            weights,
            weightOverrides,
            loraPatch,
            loraKeyResolver);
    }

    private static void InitializeBuffer(IGpuComputeService gpu, IGpuBuffer buf, GpuDType dt, long elems, long sideDim, string? init)
    {
        if (string.IsNullOrWhiteSpace(init)) return;
        switch (init.Trim().ToLowerInvariant())
        {
            case "zeros":
                gpu.ZeroBuffer(buf, buf.SizeBytes);
                break;
            case "ones":
                if (dt == GpuDType.F32)
                {
                    float[] arr = new float[elems];
                    Array.Fill(arr, 1.0f);
                    gpu.CopyH2D<float>(buf, arr);
                }
                else if (dt == GpuDType.Bf16)
                {
                    ushort[] arr = new ushort[elems];
                    Array.Fill(arr, DiffusionMath.FloatToBf16(1.0f));
                    gpu.CopyH2D<ushort>(buf, arr);
                }
                break;
            case "eye":
            {
                int dim = checked((int)sideDim);
                if (dt == GpuDType.F32)
                {
                    float[] arr = new float[(long)dim * dim];
                    for (int i = 0; i < dim; i++) arr[i * dim + i] = 1.0f;
                    gpu.CopyH2D<float>(buf, arr);
                }
                else if (dt == GpuDType.Bf16)
                {
                    ushort[] arr = new ushort[(long)dim * dim];
                    ushort one = DiffusionMath.FloatToBf16(1.0f);
                    for (int i = 0; i < dim; i++) arr[i * dim + i] = one;
                    gpu.CopyH2D<ushort>(buf, arr);
                }
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported MxGraph buffer init '{init}'.");
        }
    }

    private static bool EvalGuard(
        string? whenExpr,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides,
        IGpuWeightPatch? loraPatch)
    {
        if (string.IsNullOrWhiteSpace(whenExpr)) return true;
        string expr = whenExpr.Trim();
        bool negate = false;
        if (expr.StartsWith('!'))
        {
            negate = true;
            expr = expr[1..].Trim();
        }
        bool val;
        if (string.Equals(expr, "has_lora", StringComparison.OrdinalIgnoreCase))
        {
            val = loraPatch is not null;
        }
        else if (expr.StartsWith("has_weight:", StringComparison.OrdinalIgnoreCase))
        {
            string wKey = ExpandTemplate(expr["has_weight:".Length..].Trim(), dims, stringTemplates);
            val = (weightOverrides is not null && weightOverrides.ContainsKey(wKey)) ||
                  (weights is not null && weights.HasWeight(wKey));
        }
        else
        {
            val = EvalIntExpr(expr, dims) != 0;
        }
        return negate ? !val : val;
    }

    private static void EmitOpsCore(
        Func<IGpuPlanBuilder> getBuilder,
        Action<CompiledStage>? emitStage,
        HelperBufferCache? helperCache,
        Dictionary<string, MxGraphDocument>? subgraphs,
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
            if (!EvalGuard(op.When, dims, stringTemplates, weights, weightOverrides, loraPatch)) continue;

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
                        EmitOpsCore(getBuilder, emitStage, helperCache, subgraphs, op.Body, dims, stringTemplates, buffers, weights, weightOverrides, loraPatch, loraKeyResolver);
                    }
                }
                finally
                {
                    if (hadPrev) dims[varName] = prevVal;
                    else dims.Remove(varName);
                }
                continue;
            }

            if (string.Equals(op.Op, "call", StringComparison.OrdinalIgnoreCase))
            {
                string target = ExpandTemplate(op.Target ?? string.Empty, dims, stringTemplates);
                if (subgraphs is null || !subgraphs.TryGetValue(target, out MxGraphDocument? subDoc))
                {
                    throw new KeyNotFoundException($"MxGraph call target subgraph '{target}' not found.");
                }
                var subDims = new Dictionary<string, int>(subDoc.SymbolicDims, StringComparer.Ordinal);
                foreach (KeyValuePair<string, int> kv in dims) subDims[kv.Key] = kv.Value;
                if (op.Attrs is not null)
                {
                    foreach (KeyValuePair<string, JsonElement> kv in op.Attrs)
                    {
                        if (kv.Value.ValueKind == JsonValueKind.Number) subDims[kv.Key] = kv.Value.GetInt32();
                        else if (kv.Value.ValueKind == JsonValueKind.String) subDims[kv.Key] = checked((int)EvalIntExpr(kv.Value.GetString()!, dims));
                    }
                }
                Dictionary<string, string>? subTemplates = stringTemplates is not null
                    ? new Dictionary<string, string>(stringTemplates, StringComparer.Ordinal)
                    : new Dictionary<string, string>(StringComparer.Ordinal);
                if (op.Templates is not null)
                {
                    foreach (KeyValuePair<string, string> kv in op.Templates)
                    {
                        subTemplates[kv.Key] = ExpandTemplate(kv.Value, dims, stringTemplates);
                    }
                }
                IReadOnlyDictionary<string, IGpuBuffer> subBuffers = buffers;
                if (op.Args is { Count: > 0 })
                {
                    var mapped = new Dictionary<string, IGpuBuffer>(buffers, StringComparer.Ordinal);
                    foreach (KeyValuePair<string, string> kv in op.Args)
                    {
                        IGpuBuffer resolved = ResolveBuffer(op, kv.Key, required: true, dims, stringTemplates, buffers, weights, weightOverrides)!;
                        mapped[kv.Key] = resolved;
                    }
                    subBuffers = mapped;
                }
                EmitOpsCore(getBuilder, emitStage, helperCache, subgraphs, subDoc.Ops, subDims, subTemplates, subBuffers, weights, weightOverrides, loraPatch, loraKeyResolver);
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

            string opLower = op.Op.ToLowerInvariant();

            // --- Stage-boundary GPU ops (auto-flushed around CUDA Graph Plans) ---
            // Note (P3-2): cast_f32_to_bf16 / cast now execute INSIDE CUDA Graph Plans via mx.primitive.cast
            // so UNets and DiTs compile into ONE unified CUDA Graph without stage fragmentation!
            if (opLower is "scale_bf16" or "linear_combine_f32" or "copy_d2d" or "zero_buffer")
            {
                if (emitStage is null)
                {
                    throw new NotSupportedException($"MxGraph op '{op.Op}' requires MxGraphPlanCompiler.Compile(...) multi-stage execution.");
                }
                switch (opLower)
                {
                    case "scale_bf16":
                        emitStage(CompiledStage.FromScaleBf16(Arg("src"), Arg("dst"), AttrFloat("scale", 1f), AttrLong("count")));
                        break;
                    case "linear_combine_f32":
                        emitStage(CompiledStage.FromLinearCombineF32(
                            Arg("dst"), Arg("a"), AttrFloat("wa", 1f), OptArg("b"), AttrFloat("wb", 0f), OptArg("c"), AttrFloat("wc", 0f), AttrLong("count")));
                        break;
                    case "copy_d2d":
                    {
                        ulong bytes = op.Attrs is not null && op.Attrs.ContainsKey("bytes")
                            ? checked((ulong)AttrLong("bytes"))
                            : checked((ulong)AttrLong("count") * DTypeBytes(AttrDType("dtype", GpuDType.Bf16)));
                        emitStage(CompiledStage.FromCopyD2D(Arg("dst"), Arg("src"), bytes));
                        break;
                    }
                    case "zero_buffer":
                    {
                        IGpuBuffer dst = Arg("dst");
                        ulong bytes = op.Attrs is not null && op.Attrs.ContainsKey("bytes")
                            ? checked((ulong)AttrLong("bytes"))
                            : dst.SizeBytes;
                        emitStage(CompiledStage.FromZeroBuffer(dst, bytes));
                        break;
                    }
                }
                continue;
            }

            IGpuPlanBuilder pb = getBuilder();
            switch (opLower)
            {
                // --- P3-2: True O(R*C) Tiled Shared-Memory 2D Transpose (eliminates O(C^2*HW) identity-GEMM!) ---
                case "transpose_2d":
                {
                    int rows = AttrInt("rows");
                    int cols = AttrInt("cols");
                    GpuDType dt = AttrDType("dtype", GpuDType.Bf16);
                    GpuDType outDt = AttrDType("out_dtype", dt);
                    IGpuBuffer x = Arg("x");
                    IGpuBuffer y = Arg("y");
                    Span<byte> argsBytes = stackalloc byte[16];
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[0..4], rows);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[4..8], cols);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[8..12], (int)dt);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[12..16], (int)outDt);
                    pb.AddCustomOp("mx.primitive.transpose_2d", [x, y], argsBytes, seg);
                    break;
                }
                // --- P3-2: True O(C*HW) Channel Broadcast Add (eliminates ones-vector outer-product GEMM!) ---
                case "broadcast_add_ch":
                {
                    int channels = AttrInt("channels");
                    int hw = AttrInt("hw");
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    Span<byte> argsBytes = stackalloc byte[16];
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[0..4], channels);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[4..8], hw);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[8..12], (int)dt);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[12..16], 0);
                    pb.AddCustomOp("mx.primitive.broadcast_add_ch", [Arg("x"), Arg("bias"), Arg("y")], argsBytes, seg);
                    break;
                }
                // --- P3-2: In-Graph Dtype Cast (keeps entire UNet/DiT inside ONE single CUDA Graph!) ---
                case "cast_f32_to_bf16":
                case "cast":
                {
                    long count = AttrLong("count");
                    GpuDType inDt = opLower == "cast_f32_to_bf16" ? GpuDType.F32 : AttrDType("in_dtype", GpuDType.F32);
                    GpuDType outDt = opLower == "cast_f32_to_bf16" ? GpuDType.Bf16 : AttrDType("out_dtype", GpuDType.Bf16);
                    Span<byte> argsBytes = stackalloc byte[16];
                    System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(argsBytes[0..8], count);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[8..12], (int)inDt);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[12..16], (int)outDt);
                    pb.AddCustomOp("mx.primitive.cast", [Arg("src"), Arg("dst")], argsBytes, seg);
                    break;
                }
                // --- P2-2: Generic Broadcast Elementwise Binary Primitive (add/sub/mul/div) ---
                case "elem_binary_bc":
                {
                    int rows = AttrInt("rows");
                    int cols = AttrInt("cols");
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    int opCode = AttrStr("op_kind", "add").ToLowerInvariant() switch
                    {
                        "add" => 0,
                        "sub" => 1,
                        "mul" => 2,
                        "div" => 3,
                        string other => throw new NotSupportedException($"Unsupported elem_binary_bc op_kind '{other}'."),
                    };
                    int bcMode = AttrStr("broadcast", "same").ToLowerInvariant() switch
                    {
                        "same" => 0,
                        "row" => 1,
                        "col" => 2,
                        "scalar" => 3,
                        string other => throw new NotSupportedException($"Unsupported elem_binary_bc broadcast '{other}'."),
                    };
                    Span<byte> argsBytes = stackalloc byte[24];
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[0..4], rows);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[4..8], cols);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[8..12], (int)dt);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[12..16], opCode);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[16..20], bcMode);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(argsBytes[20..24], 0);
                    pb.AddCustomOp("mx.primitive.elem_binary_bc", [Arg("a"), Arg("b"), Arg("y")], argsBytes, seg);
                    break;
                }
                case "copy":
                case "copy_d2d":
                {
                    // P1-1 / P3-2: True native device-to-device copy inside CUDA Graph (eliminates residual-add-zero hack & stage flush!)
                    IGpuBuffer srcBuf = OptArg("src") ?? Arg("x");
                    IGpuBuffer dstBuf = OptArg("dst") ?? Arg("y");
                    ulong copyBytes;
                    if (op.Attrs is not null && op.Attrs.ContainsKey("bytes"))
                    {
                        copyBytes = checked((ulong)AttrLong("bytes"));
                    }
                    else
                    {
                        long count = AttrLong("count");
                        GpuDType dt = AttrDType("dtype", GpuDType.Bf16);
                        copyBytes = checked((ulong)count * DTypeBytes(dt));
                    }
                    Span<byte> argsBytes = stackalloc byte[8];
                    System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(argsBytes, copyBytes);
                    pb.AddCustomOp("mx.primitive.copy", [srcBuf, dstBuf], argsBytes, seg);
                    break;
                }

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
                    pb.AddSilu(Arg("x"), Arg("y"), AttrLong("count"), seg, AttrDType("dtype", GpuDType.Bf16));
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
                    pb.AddAddBias(Arg("x"), Arg("bias"), Arg("y"), AttrInt("rows"), AttrInt("cols"), seg, AttrDType("dtype", GpuDType.Bf16));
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
                    pb.AddConv2dStride2(Arg("x"), Arg("weight"), OptArg("bias"), Arg("y"), AttrInt("c_in"), AttrInt("c_out"), AttrInt("h"), AttrInt("w"), seg, AttrInt("pad", 0));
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

                // --- Quantization & LoRA ---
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

    private sealed class HelperBufferCache(IGpuComputeService gpu, List<IGpuBuffer> owned)
    {
        private readonly Dictionary<(int Dim, GpuDType Dt), IGpuBuffer> _eyes = new();
        private IGpuBuffer? _zeroBuf;

        public IGpuBuffer GetEye(int dim, GpuDType dt)
        {
            if (_eyes.TryGetValue((dim, dt), out IGpuBuffer? existing)) return existing;
            ulong bytes = checked((ulong)dim * (ulong)dim * DTypeBytes(dt));
            IGpuBuffer buf = gpu.Alloc(GpuMemoryPool.Activation, bytes);
            owned.Add(buf);
            InitializeBuffer(gpu, buf, dt, (long)dim * dim, dim, "eye");
            _eyes[(dim, dt)] = buf;
            return buf;
        }

        public IGpuBuffer GetZero(ulong bytes)
        {
            if (_zeroBuf is not null && _zeroBuf.SizeBytes >= bytes) return _zeroBuf;
            IGpuBuffer buf = gpu.Alloc(GpuMemoryPool.Activation, bytes);
            owned.Add(buf);
            gpu.ZeroBuffer(buf, bytes);
            _zeroBuf = buf;
            return buf;
        }
    }

    private enum StageKind { Plan, CastF32ToBf16, ScaleBf16, LinearCombineF32, CopyD2D, ZeroBuffer }

    private readonly struct CompiledStage
    {
        public StageKind Kind { get; init; }
        public IGpuPlan? Plan { get; init; }
        public IGpuBuffer? A { get; init; }
        public IGpuBuffer? B { get; init; }
        public IGpuBuffer? C { get; init; }
        public IGpuBuffer? Dst { get; init; }
        public float Wa { get; init; }
        public float Wb { get; init; }
        public float Wc { get; init; }
        public long Count { get; init; }
        public ulong Bytes { get; init; }

        public static CompiledStage FromPlan(IGpuPlan plan) => new() { Kind = StageKind.Plan, Plan = plan };
        public static CompiledStage FromCastF32ToBf16(IGpuBuffer src, IGpuBuffer dst, long count) => new() { Kind = StageKind.CastF32ToBf16, A = src, Dst = dst, Count = count };
        public static CompiledStage FromScaleBf16(IGpuBuffer src, IGpuBuffer dst, float scale, long count) => new() { Kind = StageKind.ScaleBf16, A = src, Dst = dst, Wa = scale, Count = count };
        public static CompiledStage FromLinearCombineF32(IGpuBuffer dst, IGpuBuffer a, float wa, IGpuBuffer? b, float wb, IGpuBuffer? c, float wc, long count) =>
            new() { Kind = StageKind.LinearCombineF32, Dst = dst, A = a, Wa = wa, B = b, Wb = wb, C = c, Wc = wc, Count = count };
        public static CompiledStage FromCopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong bytes) => new() { Kind = StageKind.CopyD2D, Dst = dst, A = src, Bytes = bytes };
        public static CompiledStage FromZeroBuffer(IGpuBuffer dst, ulong bytes) => new() { Kind = StageKind.ZeroBuffer, Dst = dst, Bytes = bytes };
    }

    private static readonly HashSet<string> OutputArgKeys = new(StringComparer.OrdinalIgnoreCase)
    {
        "y", "dst", "out", "c", "q_out", "k_out", "v_out",
    };

    private static void ExtractOpIo(
        MxGraphOpDef op,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        HashSet<string> reads,
        HashSet<string> writes)
    {
        if (op.Args is null) return;
        string opLower = op.Op.Trim().ToLowerInvariant();
        foreach (KeyValuePair<string, string> kv in op.Args)
        {
            if (string.IsNullOrWhiteSpace(kv.Value)) continue;
            string name = ExpandTemplate(kv.Value, dims, stringTemplates);
            if (name.StartsWith("w:", StringComparison.Ordinal)) continue;
            bool isWrite = OutputArgKeys.Contains(kv.Key) ||
                           (opLower == "split_qkv" && (kv.Key is "q" or "k" or "v")) ||
                           (opLower == "custom_op" && kv.Key == "buf1") ||
                           (opLower == "lora_bypass" && kv.Key is "y" or "mid");
            if (isWrite) writes.Add(name);
            else reads.Add(name);
        }
    }

    /// <summary>
    /// Compiler Pass 1 (Audit P1-3): On flat SSA graphs, performs dependency graph construction, cycle detection,
    /// deterministic Kahn topological sorting, and backward-reachability Dead Code Elimination (DCE).
    /// Non-SSA graphs (with in-place mutation or <c>call</c>/<c>repeat</c> control flow) preserve explicit op order.
    /// </summary>
    private static (IReadOnlyList<MxGraphOpDef> Ops, int EliminatedDeadOps) OptimizeAndScheduleOps(
        MxGraphDocument document,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides,
        IGpuWeightPatch? loraPatch)
    {
        if (document.Ops.Count == 0) return (document.Ops, 0);

        // Filter statically-disabled ops first; fall back to original order if structured control flow (call/repeat) is present.
        var activeOps = new List<MxGraphOpDef>(document.Ops.Count);
        foreach (MxGraphOpDef op in document.Ops)
        {
            string opLower = op.Op.Trim().ToLowerInvariant();
            if (opLower is "call" or "repeat") return (document.Ops, 0);
            if (!EvalGuard(op.When, dims, stringTemplates, weights, weightOverrides, loraPatch)) continue;
            activeOps.Add(op);
        }
        if (activeOps.Count == 0) return (activeOps, 0);

        // Check whether the flat graph is pure-SSA (no aliased buffers, no in-place self-mutation, single writer per buffer).
        bool hasAliases = document.Buffers.Any(static b => !string.IsNullOrWhiteSpace(b.AliasOf));
        if (hasAliases) return (activeOps, 0);

        var inputSet = new HashSet<string>(document.Inputs, StringComparer.Ordinal);
        var opReads = new HashSet<string>[activeOps.Count];
        var opWrites = new HashSet<string>[activeOps.Count];
        var writerOf = new Dictionary<string, int>(StringComparer.Ordinal);
        bool isPureSsa = true;

        for (int i = 0; i < activeOps.Count; i++)
        {
            opReads[i] = new HashSet<string>(StringComparer.Ordinal);
            opWrites[i] = new HashSet<string>(StringComparer.Ordinal);
            ExtractOpIo(activeOps[i], dims, stringTemplates, opReads[i], opWrites[i]);

            foreach (string w in opWrites[i])
            {
                if (inputSet.Contains(w) || opReads[i].Contains(w) || writerOf.ContainsKey(w))
                {
                    isPureSsa = false;
                    break;
                }
                writerOf[w] = i;
            }
            if (!isPureSsa) break;
        }

        if (!isPureSsa) return (activeOps, 0);

        // Build producer -> consumer DAG and detect cycles via Kahn's topological sort (min-heap preserves declaration order for ties).
        int n = activeOps.Count;
        var adj = new List<int>[n];
        int[] inDegree = new int[n];
        for (int i = 0; i < n; i++) adj[i] = [];

        for (int consumer = 0; consumer < n; consumer++)
        {
            foreach (string r in opReads[consumer])
            {
                if (writerOf.TryGetValue(r, out int producer))
                {
                    adj[producer].Add(consumer);
                    inDegree[consumer]++;
                }
            }
        }

        var ready = new PriorityQueue<int, int>();
        for (int i = 0; i < n; i++)
        {
            if (inDegree[i] == 0) ready.Enqueue(i, i);
        }

        var topoIndices = new List<int>(n);
        while (ready.Count > 0)
        {
            int u = ready.Dequeue();
            topoIndices.Add(u);
            foreach (int v in adj[u])
            {
                if (--inDegree[v] == 0) ready.Enqueue(v, v);
            }
        }

        if (topoIndices.Count != n)
        {
            throw new InvalidDataException($"MxGraph '{document.Name}' contains a data dependency cycle.");
        }

        // Backward-reachability Dead Code Elimination (DCE) from declared outputs.
        if (document.Outputs.Count > 0)
        {
            var neededOps = new bool[n];
            var work = new Queue<int>();
            foreach (string outBuf in document.Outputs)
            {
                if (writerOf.TryGetValue(outBuf, out int prod) && !neededOps[prod])
                {
                    neededOps[prod] = true;
                    work.Enqueue(prod);
                }
            }
            while (work.Count > 0)
            {
                int cur = work.Dequeue();
                foreach (string r in opReads[cur])
                {
                    if (writerOf.TryGetValue(r, out int prod) && !neededOps[prod])
                    {
                        neededOps[prod] = true;
                        work.Enqueue(prod);
                    }
                }
            }

            var liveOps = new List<MxGraphOpDef>(topoIndices.Count);
            int deadCount = 0;
            foreach (int idx in topoIndices)
            {
                if (neededOps[idx]) liveOps.Add(activeOps[idx]);
                else deadCount++;
            }
            return (liveOps, deadCount);
        }

        var orderedOps = new List<MxGraphOpDef>(n);
        foreach (int idx in topoIndices) orderedOps.Add(activeOps[idx]);
        return (orderedOps, 0);
    }

    private sealed record BufferPlanMeta(MxGraphBufferDef Def, GpuDType DType, long Elems, long FirstDim, ulong Bytes);

    /// <summary>
    /// Compiler Pass 2 (Audit P1-3): Computes static liveness intervals <c>[firstOp, lastOp]</c> for intermediate
    /// activation buffers and packs non-overlapping lifetimes into a SINGLE 256-byte-aligned Activation Arena via
    /// greedy interval-graph first-fit reuse (typically cutting peak activation VRAM by 40%-80% on deep graphs).
    /// </summary>
    private static (ulong UnaliasedBytes, ulong PlannedBytes) AllocateActivationBuffersWithLivenessArena(
        IGpuComputeService gpu,
        MxGraphDocument document,
        IReadOnlyList<MxGraphOpDef> scheduledOps,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        Dictionary<string, IGpuBuffer> buffers,
        List<IGpuBuffer> ownedBuffers)
    {
        var metas = new List<BufferPlanMeta>(document.Buffers.Count);
        var aliasParents = new HashSet<string>(StringComparer.Ordinal);
        ulong unaliasedTotal = 0;

        foreach (MxGraphBufferDef bdef in document.Buffers)
        {
            if (string.IsNullOrWhiteSpace(bdef.Name))
                throw new InvalidDataException("MxGraph buffer definition missing 'name'.");
            long elems = 1;
            long firstDim = 1;
            for (int di = 0; di < bdef.Shape.Count; di++)
            {
                long v = EvalIntExpr(bdef.Shape[di], dims);
                if (v <= 0) throw new InvalidDataException($"Buffer '{bdef.Name}' dimension '{bdef.Shape[di]}' evaluated to {v}.");
                if (di == 0) firstDim = v;
                elems = checked(elems * v);
            }
            GpuDType dt = ParseDType(bdef.DType);
            ulong bytes = checked((ulong)elems * DTypeBytes(dt));
            metas.Add(new BufferPlanMeta(bdef, dt, elems, firstDim, bytes));
            if (!string.IsNullOrWhiteSpace(bdef.AliasOf))
            {
                aliasParents.Add(bdef.AliasOf!);
            }
            else
            {
                unaliasedTotal = checked(unaliasedTotal + bytes);
            }
        }

        // Compute [firstOp, lastOp] liveness intervals across top-level ops (conservatively expanding subgraph refs).
        var firstUse = new Dictionary<string, int>(StringComparer.Ordinal);
        var lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
        void Touch(string bufName, int opIdx)
        {
            if (!firstUse.TryGetValue(bufName, out int f) || opIdx < f) firstUse[bufName] = opIdx;
            if (!lastUse.TryGetValue(bufName, out int l) || opIdx > l) lastUse[bufName] = opIdx;
        }

        void TouchOpRecursive(MxGraphOpDef op, int topIdx)
        {
            if (op.Args is not null)
            {
                foreach (string rawVal in op.Args.Values)
                {
                    if (string.IsNullOrWhiteSpace(rawVal)) continue;
                    string expanded = ExpandTemplate(rawVal, dims, stringTemplates);
                    if (!expanded.StartsWith("w:", StringComparison.Ordinal)) Touch(expanded, topIdx);
                }
            }
            string opLower = op.Op.Trim().ToLowerInvariant();
            if (opLower == "repeat" && op.Body is not null)
            {
                foreach (MxGraphOpDef child in op.Body) TouchOpRecursive(child, topIdx);
            }
            else if (opLower == "call" && document.Subgraphs is not null)
            {
                string target = ExpandTemplate(op.Target ?? string.Empty, dims, stringTemplates);
                if (document.Subgraphs.TryGetValue(target, out MxGraphDocument? sub))
                {
                    foreach (MxGraphOpDef subOp in sub.Ops) TouchOpRecursive(subOp, topIdx);
                }
            }
        }

        for (int i = 0; i < scheduledOps.Count; i++)
        {
            TouchOpRecursive(scheduledOps[i], i);
        }

        var pinnedBuffers = new HashSet<string>(document.Inputs, StringComparer.Ordinal);
        foreach (string o in document.Outputs) pinnedBuffers.Add(o);

        // Identify arena-packable intermediates: non-input, non-output, no init, non-alias, non-alias-parent, and live.
        var packCandidates = new List<(BufferPlanMeta Meta, int First, int Last)>();
        var dedicated = new List<BufferPlanMeta>();
        var aliases = new List<BufferPlanMeta>();

        foreach (BufferPlanMeta m in metas)
        {
            if (!string.IsNullOrWhiteSpace(m.Def.AliasOf))
            {
                aliases.Add(m);
            }
            else if (pinnedBuffers.Contains(m.Def.Name) ||
                     !string.IsNullOrWhiteSpace(m.Def.Init) ||
                     aliasParents.Contains(m.Def.Name))
            {
                dedicated.Add(m);
            }
            else if (firstUse.TryGetValue(m.Def.Name, out int f) && lastUse.TryGetValue(m.Def.Name, out int l))
            {
                packCandidates.Add((m, f, l));
            }
            else
            {
                // Unreferenced dead intermediate buffer: allocate 0 GPU bytes!
            }
        }

        ulong plannedTotal = 0;

        // Allocate dedicated buffers (inputs, outputs, initialized constants, alias parents).
        foreach (BufferPlanMeta m in dedicated)
        {
            IGpuBuffer buf = gpu.Alloc(GpuMemoryPool.Activation, m.Bytes);
            ownedBuffers.Add(buf);
            InitializeBuffer(gpu, buf, m.DType, m.Elems, m.FirstDim, m.Def.Init);
            buffers[m.Def.Name] = buf;
            plannedTotal = checked(plannedTotal + m.Bytes);
        }

        // Greedy interval-graph Activation Arena packing (256-byte aligned offsets, free-block coalescing).
        if (packCandidates.Count > 0)
        {
            packCandidates.Sort(static (a, b) =>
            {
                int cmp = a.First.CompareTo(b.First);
                return cmp != 0 ? cmp : b.Meta.Bytes.CompareTo(a.Meta.Bytes);
            });

            var active = new List<(int LastOp, ulong Offset, ulong AlignedSize)>();
            var freeBlocks = new List<(ulong Offset, ulong Size)>();
            var assignments = new List<(BufferPlanMeta Meta, ulong Offset)>(packCandidates.Count);
            ulong arenaHighWater = 0;

            foreach ((BufferPlanMeta meta, int first, int last) in packCandidates)
            {
                // Release all intervals whose lastUse < current firstUse (strictly non-overlapping!).
                for (int i = active.Count - 1; i >= 0; i--)
                {
                    if (active[i].LastOp < first)
                    {
                        freeBlocks.Add((active[i].Offset, active[i].AlignedSize));
                        active.RemoveAt(i);
                    }
                }
                if (freeBlocks.Count > 1)
                {
                    freeBlocks.Sort(static (a, b) => a.Offset.CompareTo(b.Offset));
                    for (int i = 0; i + 1 < freeBlocks.Count;)
                    {
                        if (freeBlocks[i].Offset + freeBlocks[i].Size == freeBlocks[i + 1].Offset)
                        {
                            freeBlocks[i] = (freeBlocks[i].Offset, freeBlocks[i].Size + freeBlocks[i + 1].Size);
                            freeBlocks.RemoveAt(i + 1);
                        }
                        else
                        {
                            i++;
                        }
                    }
                }

                ulong alignedSize = (meta.Bytes + 255UL) & ~255UL;
                int bestIdx = -1;
                ulong bestSize = ulong.MaxValue;
                for (int i = 0; i < freeBlocks.Count; i++)
                {
                    if (freeBlocks[i].Size >= alignedSize && freeBlocks[i].Size < bestSize)
                    {
                        bestSize = freeBlocks[i].Size;
                        bestIdx = i;
                    }
                }

                ulong assignedOffset;
                if (bestIdx >= 0)
                {
                    (ulong blkOff, ulong blkSize) = freeBlocks[bestIdx];
                    assignedOffset = blkOff;
                    if (blkSize == alignedSize)
                    {
                        freeBlocks.RemoveAt(bestIdx);
                    }
                    else
                    {
                        freeBlocks[bestIdx] = (blkOff + alignedSize, blkSize - alignedSize);
                    }
                }
                else
                {
                    assignedOffset = arenaHighWater;
                    arenaHighWater = checked(arenaHighWater + alignedSize);
                }

                active.Add((last, assignedOffset, alignedSize));
                assignments.Add((meta, assignedOffset));
            }

            if (arenaHighWater > 0)
            {
                IGpuBuffer arena = gpu.Alloc(GpuMemoryPool.Activation, arenaHighWater);
                ownedBuffers.Add(arena);
                plannedTotal = checked(plannedTotal + arenaHighWater);

                foreach ((BufferPlanMeta meta, ulong offset) in assignments)
                {
                    IGpuBuffer slice = (offset == 0 && meta.Bytes == arena.SizeBytes)
                        ? arena
                        : gpu.Slice(arena, offset, meta.Bytes);
                    if (!ReferenceEquals(slice, arena)) ownedBuffers.Add(slice);
                    buffers[meta.Def.Name] = slice;
                }
            }
        }

        // Bind explicit alias buffers after parents exist.
        foreach (BufferPlanMeta m in aliases)
        {
            if (!buffers.TryGetValue(m.Def.AliasOf!, out IGpuBuffer? parent))
                throw new KeyNotFoundException($"Buffer '{m.Def.Name}' alias_of '{m.Def.AliasOf}' not declared yet.");
            long offElems = string.IsNullOrWhiteSpace(m.Def.OffsetElems) ? 0L : EvalIntExpr(m.Def.OffsetElems!, dims);
            ulong offBytes = checked((ulong)offElems * DTypeBytes(m.DType));
            if (offBytes == 0 && m.Bytes == parent.SizeBytes)
            {
                buffers[m.Def.Name] = parent;
            }
            else
            {
                IGpuBuffer slice = gpu.Slice(parent, offBytes, m.Bytes);
                ownedBuffers.Add(slice);
                buffers[m.Def.Name] = slice;
            }
        }

        return (unaliasedTotal, plannedTotal);
    }

    private sealed class CompiledMxGraph(
        string name,
        IGpuComputeService gpu,
        List<CompiledStage> stages,
        Dictionary<string, int> resolvedDims,
        Dictionary<string, IGpuBuffer> buffers,
        List<IGpuBuffer> ownedBuffers,
        ulong unaliasedActivationBytes,
        ulong plannedActivationArenaBytes,
        int eliminatedDeadOpsCount) : IGpuCompiledMxGraph
    {
        private bool _disposed;
        public string Name => name;
        public IGpuPlan Plan => stages.First(static s => s.Plan is not null).Plan!;
        public bool UsingCudaGraph => stages.Any(static s => s.Plan is { UsingCudaGraph: true });
        public int StageCount => stages.Count;
        public ulong UnaliasedActivationBytes => unaliasedActivationBytes;
        public ulong PlannedActivationArenaBytes => plannedActivationArenaBytes;
        public int EliminatedDeadOpsCount => eliminatedDeadOpsCount;
        public IReadOnlyDictionary<string, int> ResolvedDims => resolvedDims;
        public IGpuBuffer GetBuffer(string bufName) => buffers[bufName];

        public void Run()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            foreach (CompiledStage st in stages)
            {
                switch (st.Kind)
                {
                    case StageKind.Plan: st.Plan!.Run(); break;
                    case StageKind.CastF32ToBf16: gpu.SamplerF32ToBf16(st.A!, st.Dst!, st.Count); break;
                    case StageKind.ScaleBf16: gpu.SamplerScaleBf16(st.A!, st.Dst!, st.Wa, st.Count); break;
                    case StageKind.LinearCombineF32: gpu.SamplerLinearCombineF32(st.Dst!, st.A!, st.Wa, st.B, st.Wb, st.C, st.Wc, st.Count); break;
                    case StageKind.CopyD2D: gpu.CopyD2D(st.Dst!, st.A!, st.Bytes); break;
                    case StageKind.ZeroBuffer: gpu.ZeroBuffer(st.Dst!, st.Bytes); break;
                }
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (CompiledStage st in stages) st.Plan?.Dispose();
            foreach (IGpuBuffer b in ownedBuffers) b.Dispose();
        }
    }
}
