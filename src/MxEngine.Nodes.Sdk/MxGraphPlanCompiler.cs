using System.Collections.Concurrent;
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
            // Pass 0 (Audit P0-2): Inline every `call` and unroll every `repeat` into a canonical
            // flat basic-block sequence with per-op resolved dims, templates and buffer remapping.
            // Guards are evaluated here so Pass 1/2 and emission all operate on the exact same real ops.
            List<FlatOp> flatOps = FlattenOps(
                document, document.Ops, dims, stringTemplates, weights, weightOverrides, loraPatch);

            // Pass 1 (Audit P0-2): RAW/WAR/WAW dependency DAG, cycle detection, deterministic Kahn
            // topological sort, and backward-reachability DCE over ALL real model graphs (incl. non-SSA).
            (IReadOnlyList<FlatOp> scheduledOps, int eliminatedDeadOps) = OptimizeAndScheduleOps(
                document, flatOps);

            // Pass 2 (Audit P0-2): Exact per-instruction static liveness & 256B-aligned Activation Arena
            // packing, with explicit external-visibility boundary pins.
            (ulong unaliasedActBytes, ulong plannedActBytes, HashSet<string> externalBuffers) =
                AllocateActivationBuffersWithLivenessArena(
                    gpu, document, scheduledOps, dims, stringTemplates, buffers, ownedBuffers,
                    weights, weightOverrides);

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
                scheduledOps,
                buffers,
                weights,
                weightOverrides,
                loraPatch,
                loraKeyResolver);
            FlushBuilder();

            return new CompiledMxGraph(
                document.Name, gpu, stages, dims, buffers, ownedBuffers, externalBuffers,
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
        List<FlatOp> flatOps = FlattenOps(
            document, document.Ops, dims, stringTemplates, weights, weightOverrides, loraPatch);
        EmitOpsCore(
            () => pb,
            emitStage: null,
            helperCache: null,
            flatOps,
            buffers,
            weights,
            weightOverrides,
            loraPatch,
            loraKeyResolver);
    }

    /// <summary>
    /// A control-flow-free instruction with its own resolved symbolic dims, string templates and
    /// call-scoped buffer remapping. Produced by <see cref="FlattenOps"/> (Audit P0-2).
    /// </summary>
    private sealed record FlatOp(
        MxGraphOpDef Op,
        Dictionary<string, int> Dims,
        Dictionary<string, string> Templates);

    /// <summary>
    /// Pass 0: fully inlines <c>call</c> subgraphs and unrolls <c>repeat</c> macros, evaluates compile-time
    /// guards, and pre-expands all buffer argument names (including string templates and call arg bindings).
    /// </summary>
    private static List<FlatOp> FlattenOps(
        MxGraphDocument document,
        List<MxGraphOpDef> ops,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides,
        IGpuWeightPatch? loraPatch,
        Dictionary<string, string>? bufferMap = null)
    {
        var result = new List<FlatOp>(ops.Count);
        foreach (MxGraphOpDef op in ops)
        {
            if (!EvalGuard(op.When, dims, stringTemplates, weights, weightOverrides, loraPatch)) continue;
            string opLower = op.Op.Trim().ToLowerInvariant();

            if (opLower == "repeat")
            {
                string varName = string.IsNullOrWhiteSpace(op.Var) ? "i" : op.Var!;
                int count = checked((int)EvalIntExpr(op.Count ?? "0", dims));
                if (op.Body is null || op.Body.Count == 0) continue;
                bool hadPrev = dims.TryGetValue(varName, out int prevVal);
                try
                {
                    for (int idx = 0; idx < count; idx++)
                    {
                        dims[varName] = idx;
                        result.AddRange(FlattenOps(
                            document, op.Body, dims, stringTemplates, weights, weightOverrides, loraPatch, bufferMap));
                    }
                }
                finally
                {
                    if (hadPrev) dims[varName] = prevVal;
                    else dims.Remove(varName);
                }
                continue;
            }

            if (opLower == "call")
            {
                string target = ExpandTemplate(op.Target ?? string.Empty, dims, stringTemplates);
                if (document.Subgraphs is null || !document.Subgraphs.TryGetValue(target, out MxGraphDocument? subDoc))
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
                var subTemplates = stringTemplates is not null
                    ? new Dictionary<string, string>(stringTemplates, StringComparer.Ordinal)
                    : new Dictionary<string, string>(StringComparer.Ordinal);
                if (op.Templates is not null)
                {
                    foreach (KeyValuePair<string, string> kv in op.Templates)
                    {
                        subTemplates[kv.Key] = ExpandTemplate(kv.Value, dims, stringTemplates);
                    }
                }
                Dictionary<string, string>? subBufferMap = bufferMap is not null
                    ? new Dictionary<string, string>(bufferMap, StringComparer.Ordinal)
                    : null;
                if (op.Args is { Count: > 0 })
                {
                    subBufferMap ??= new Dictionary<string, string>(StringComparer.Ordinal);
                    foreach (KeyValuePair<string, string> kv in op.Args)
                    {
                        string mapped = ExpandTemplate(kv.Value, dims, stringTemplates);
                        if (bufferMap is not null && !mapped.StartsWith("w:", StringComparison.Ordinal) &&
                            bufferMap.TryGetValue(mapped, out string? parentMapped))
                        {
                            mapped = parentMapped;
                        }
                        subBufferMap[kv.Key] = mapped;
                    }
                }
                result.AddRange(FlattenOps(
                    document, subDoc.Ops, subDims, subTemplates, weights, weightOverrides, loraPatch, subBufferMap));
                continue;
            }

            Dictionary<string, string>? expandedArgs = op.Args is null
                ? null
                : new Dictionary<string, string>(op.Args.Count, StringComparer.Ordinal);
            if (op.Args is not null && expandedArgs is not null)
            {
                foreach (KeyValuePair<string, string> kv in op.Args)
                {
                    string expanded = ExpandTemplate(kv.Value, dims, stringTemplates);
                    if (bufferMap is not null && !expanded.StartsWith("w:", StringComparison.Ordinal) &&
                        bufferMap.TryGetValue(expanded, out string? parentMapped))
                    {
                        expanded = parentMapped;
                    }
                    expandedArgs[kv.Key] = expanded;
                }
            }

            var flatDef = new MxGraphOpDef
            {
                Op = op.Op,
                Segment = op.Segment,
                Args = expandedArgs,
                Attrs = op.Attrs,
            };
            result.Add(new FlatOp(
                flatDef,
                new Dictionary<string, int>(dims, StringComparer.Ordinal),
                stringTemplates is not null
                    ? new Dictionary<string, string>(stringTemplates, StringComparer.Ordinal)
                    : new Dictionary<string, string>(StringComparer.Ordinal)));
        }
        return result;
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
                // Audit P1-4: `fill:<float>` scalar/constant buffer initialization (invariant culture).
                if (init.Trim().StartsWith("fill:", StringComparison.OrdinalIgnoreCase))
                {
                    string rawValue = init.Trim()["fill:".Length..].Trim();
                    if (!float.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out float fillValue))
                    {
                        throw new InvalidDataException($"Invalid MxGraph buffer init '{init}' (expected fill:<float>).");
                    }
                    if (dt == GpuDType.F32)
                    {
                        float[] arr = new float[elems];
                        Array.Fill(arr, fillValue);
                        gpu.CopyH2D<float>(buf, arr);
                    }
                    else if (dt == GpuDType.Bf16)
                    {
                        ushort[] arr = new ushort[elems];
                        Array.Fill(arr, DiffusionMath.FloatToBf16(fillValue));
                        gpu.CopyH2D<ushort>(buf, arr);
                    }
                    else
                    {
                        throw new NotSupportedException($"MxGraph buffer init 'fill:' is unsupported for dtype {dt}.");
                    }
                    break;
                }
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
        IReadOnlyList<FlatOp> flatOps,
        IReadOnlyDictionary<string, IGpuBuffer> buffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides,
        IGpuWeightPatch? loraPatch,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver)
    {
        foreach (FlatOp flat in flatOps)
        {
            MxGraphOpDef op = flat.Op;
            Dictionary<string, int> dims = flat.Dims;
            IReadOnlyDictionary<string, string> stringTemplates = flat.Templates;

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
            // Note (P3-2): cast_f32_to_bf16 / cast now execute INSIDE CUDA Graph Plans via the typed ABI v2 AddCast primitive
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
                    pb.AddTranspose2d(Arg("x"), Arg("y"), rows, cols, dt, outDt, seg);
                    break;
                }
                // --- P3-2: True O(C*HW) Channel Broadcast Add (eliminates ones-vector outer-product GEMM!) ---
                                case "broadcast_add_ch":
                {
                    int channels = AttrInt("channels");
                    int hw = AttrInt("hw");
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    pb.AddBroadcastAddCh(Arg("x"), Arg("bias"), Arg("y"), channels, hw, dt, seg);
                    break;
                }
                // --- P3-2: In-Graph Dtype Cast (keeps entire UNet/DiT inside ONE single CUDA Graph!) ---
                                case "cast_f32_to_bf16":
                case "cast":
                {
                    long count = AttrLong("count");
                    GpuDType inDt = opLower == "cast_f32_to_bf16" ? GpuDType.F32 : AttrDType("in_dtype", GpuDType.F32);
                    GpuDType outDt = opLower == "cast_f32_to_bf16" ? GpuDType.Bf16 : AttrDType("out_dtype", GpuDType.Bf16);
                    pb.AddCast(Arg("src"), Arg("dst"), count, inDt, outDt, seg);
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
                    pb.AddElemBinaryBc(Arg("a"), Arg("b"), Arg("y"), rows, cols, opCode, bcMode, dt, seg);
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
                    pb.AddCopy(srcBuf, dstBuf, copyBytes, seg);
                    break;
                }
                // --- Audit P1-4: General N-D primitives for exported DiT / MoE / multimodal graphs ---
                                case "softmax":
                {
                    int rows = AttrInt("rows");
                    int cols = AttrInt("cols");
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    pb.AddSoftmax(Arg("x"), Arg("y"), rows, cols, dt, seg);
                    break;
                }
                                case "permute":
                {
                    int rank = AttrInt("rank", 4);
                    if (rank < 1 || rank > 8) throw new NotSupportedException($"permute rank {rank} outside [1, 8].");
                    int[] inShape = ReadAttrIntArray(op, "in_shape", rank, dims);
                    int[] perm = ReadAttrIntArray(op, "perm", rank, dims);
                    GpuDType inDt = AttrDType("dtype", AttrDType("in_dtype", GpuDType.F32));
                    GpuDType outDt = AttrDType("out_dtype", inDt);
                    pb.AddPermute(Arg("x"), Arg("y"), rank, inShape, perm, inDt, outDt, seg);
                    break;
                }
                                case "slice":
                {
                    int rank = AttrInt("rank", 4);
                    if (rank < 1 || rank > 8) throw new NotSupportedException($"slice rank {rank} outside [1, 8].");
                    int[] inShape = ReadAttrIntArray(op, "in_shape", rank, dims);
                    int[] outShape = ReadAttrIntArray(op, "out_shape", rank, dims);
                    int[] starts = ReadAttrIntArray(op, "starts", rank, dims);
                    int[] steps = ReadAttrIntArray(op, "steps", rank, dims);
                    int[] ends = op.Attrs is not null && op.Attrs.ContainsKey("ends")
                        ? ReadAttrIntArray(op, "ends", rank, dims)
                        : inShape;
                    for (int i = 0; i < rank; i++)
                    {
                        if (steps[i] == 0) steps[i] = 1;
                        if (starts[i] < 0) starts[i] += inShape[i];
                        if (ends[i] < 0) ends[i] += inShape[i];
                        if (outShape[i] < 0)
                        {
                            int step = Math.Abs(steps[i]);
                            int span = steps[i] > 0 ? Math.Max(0, ends[i] - starts[i]) : Math.Max(0, starts[i] - ends[i]);
                            outShape[i] = (span + step - 1) / step;
                        }
                    }
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    pb.AddSlice(Arg("x"), Arg("y"), rank, inShape, outShape, starts, steps, dt, seg);
                    break;
                }
                                case "elem_binary_nd":
                {
                    int rank = AttrInt("rank", 4);
                    if (rank < 1 || rank > 8) throw new NotSupportedException($"elem_binary_nd rank {rank} outside [1, 8].");
                    int[] aShape = ReadAttrIntArray(op, "a_shape", rank, dims);
                    int[] bShape = ReadAttrIntArray(op, "b_shape", rank, dims);
                    int[] outShape = ReadAttrIntArray(op, "out_shape", rank, dims);
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    int opCode = AttrStr("op_kind", "add").ToLowerInvariant() switch
                    {
                        "add" => 0,
                        "sub" => 1,
                        "mul" => 2,
                        "div" => 3,
                        string other => throw new NotSupportedException($"Unsupported elem_binary_nd op_kind '{other}'."),
                    };
                    pb.AddElemBinaryNd(Arg("a"), Arg("b"), Arg("y"), rank, aShape, bShape, outShape, opCode, dt, seg);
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
                                case "sincos_embedding":
                {
                    // Audit P0-1: Diffusers Timesteps sinusoidal embedding computed inside the GPU graph
                    // (eliminates host CPU SinusoidalTimestepEmbedding / ADM time_ids tensor math).
                    int count = AttrInt("count");
                    int dim = AttrInt("dim");
                    GpuDType dt = AttrDType("dtype", GpuDType.F32);
                    if (dt != GpuDType.F32) throw new NotSupportedException("sincos_embedding supports f32 only.");
                    bool flip = AttrBool("flip_sin_to_cos", true);
                    pb.AddSincosEmbedding(Arg("x"), Arg("y"), count, dim, flip, seg);
                    break;
                }
                                case "quick_gelu":
                {
                    // Audit P0-1: CLIP QuickGELU (x * sigmoid(1.702 * x)) executed inside the GPU graph.
                    int qCount = AttrInt("count");
                    GpuDType qdt = AttrDType("dtype", GpuDType.Bf16);
                    if (qdt != GpuDType.Bf16 && qdt != GpuDType.F32)
                        throw new NotSupportedException("quick_gelu supports bf16 and f32 only.");
                    pb.AddQuickGelu(Arg("x"), Arg("y"), qCount, qdt, seg);
                    break;
                }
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
                    pb.AddConcatSeq(Arg("a"), Arg("b"), Arg("y"), AttrLong("count_a"), AttrLong("count_b"), seg, AttrDType("dtype", GpuDType.Bf16));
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
                    int seqQ = AttrInt("seq_q");
                    int seqKv = AttrInt("seq_kv");
                    int numHeads = AttrInt("num_heads");
                    int numKvHeadsAttr = AttrInt("num_kv_heads", 0);
                    if (seqQ <= 0 || seqKv <= 0 || numHeads <= 0 || hd <= 0)
                        throw new InvalidDataException(
                            $"cross_attn requires positive seq_q/seq_kv/num_heads/head_dim; got [{seqQ},{seqKv},{numHeads},{hd}].");
                    int numKvHeads = numKvHeadsAttr > 0 ? numKvHeadsAttr : numHeads;
                    if (numKvHeads > numHeads || (numHeads % numKvHeads) != 0)
                        throw new InvalidDataException(
                            $"cross_attn num_kv_heads={numKvHeads} must divide num_heads={numHeads} (GQA).");
                    float sc = AttrFloat("scale", 0f);
                    if (sc <= 0f) sc = 1.0f / MathF.Sqrt(Math.Max(1, hd));
                    IGpuBuffer kBuf = Arg("k"), vBuf = Arg("v");
                    ulong kvNeed = checked((ulong)seqKv * (ulong)numKvHeads * (ulong)hd * sizeof(ushort));
                    if (kBuf.SizeBytes < kvNeed || vBuf.SizeBytes < kvNeed)
                        throw new InvalidDataException(
                            $"cross_attn k/v buffers have {kBuf.SizeBytes}/{vBuf.SizeBytes} bytes but [{seqKv},{numKvHeads},{hd}] bf16 requires {kvNeed}.");
                    IGpuBuffer? attnBias = OptArg("attn_bias");
                    if (attnBias is not null)
                    {
                        // attn_bias is F32 [num_heads, seq_q, seq_kv] (per query head); reject undersized buffers at compile time
                        // instead of letting the tiled kernel read out of bounds.
                        ulong need = checked((ulong)numHeads * (ulong)seqQ * (ulong)seqKv * sizeof(float));
                        if (attnBias.SizeBytes < need)
                            throw new InvalidDataException(
                                $"cross_attn attn_bias buffer has {attnBias.SizeBytes} bytes but [{numHeads},{seqQ},{seqKv}] f32 requires {need}.");
                    }
                    pb.AddCrossAttn(Arg("q"), kBuf, vBuf, Arg("y"), seqQ, seqKv, numHeads, numKvHeads, hd, sc, attnBias, seg);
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

    /// <summary>Reads a fixed-length integer attribute array (JSON array or comma-separated string).</summary>
    private static int[] ReadAttrIntArray(MxGraphOpDef op, string key, int length, Dictionary<string, int> dims)
    {
        var result = new int[length];
        if (op.Attrs is null || !op.Attrs.TryGetValue(key, out JsonElement el)) return result;
        if (el.ValueKind == JsonValueKind.Array)
        {
            int idx = 0;
            foreach (JsonElement item in el.EnumerateArray())
            {
                if (idx >= length) break;
                result[idx++] = item.ValueKind == JsonValueKind.Number
                    ? item.GetInt32()
                    : checked((int)EvalIntExpr(item.GetString() ?? "0", dims));
            }
            return result;
        }
        if (el.ValueKind == JsonValueKind.String)
        {
            string[] parts = (el.GetString() ?? string.Empty).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            for (int i = 0; i < parts.Length && i < length; i++)
            {
                result[i] = checked((int)EvalIntExpr(parts[i], dims));
            }
        }
        return result;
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

    /// <summary>
    /// Resolves every <c>alias_of</c> buffer to its canonical storage root so dependency edges and
    /// liveness intervals never split a buffer from its zero-copy slices (Audit P0-2).
    /// </summary>
    private static Dictionary<string, string> BuildAliasRoots(MxGraphDocument document)
    {
        var parents = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (MxGraphBufferDef b in document.Buffers)
        {
            if (!string.IsNullOrWhiteSpace(b.AliasOf)) parents[b.Name] = b.AliasOf!;
        }
        var roots = new Dictionary<string, string>(parents.Count, StringComparer.Ordinal);
        foreach (string name in parents.Keys)
        {
            var seen = new HashSet<string>(StringComparer.Ordinal);
            string cur = name;
            while (parents.TryGetValue(cur, out string? p))
            {
                if (!seen.Add(cur))
                {
                    throw new InvalidDataException($"MxGraph '{document.Name}' contains an alias_of cycle involving '{name}'.");
                }
                cur = p;
            }
            roots[name] = cur;
        }
        return roots;
    }

    private static string Canonical(string name, IReadOnlyDictionary<string, string> aliasRoots) =>
        aliasRoots.TryGetValue(name, out string? root) ? root : name;

    private static string ArgName(FlatOp flat, string key, IReadOnlyDictionary<string, string> aliasRoots)
    {
        if (flat.Op.Args is null || !flat.Op.Args.TryGetValue(key, out string? raw) || string.IsNullOrWhiteSpace(raw))
            return string.Empty;
        string expanded = ExpandTemplate(raw, flat.Dims, flat.Templates);
        return expanded.StartsWith("w:", StringComparison.Ordinal) ? string.Empty : Canonical(expanded, aliasRoots);
    }

    /// <summary>Purity classification of an MxGraph op, declared once in <see cref="OpIoModels"/> (Audit P0-2).</summary>
    private enum MxOpPurity
    {
        /// <summary>Complete read/write set is modelled by the op's <see cref="MxOpIoModel"/>; dead instances are removable.</summary>
        Pure,
        /// <summary>Implicit or unmodelled side effects; every argument buffer is conservatively read-modify-write.</summary>
        Opaque,
    }

    /// <summary>Declared buffer role for one argument key of a pure op.</summary>
    private enum MxBufferRole
    {
        Read,
        Write,
    }

    /// <summary>
    /// Declarative single source of truth for an op's purity and buffer role classification (Audit P0-2).
    /// Both <see cref="IsPureOp"/> and <see cref="ExtractOpIo"/> derive from these models: only an op
    /// explicitly registered as <see cref="MxOpPurity.Pure"/> with a complete argument role map can be
    /// eliminated by DCE; any unlisted/opaque op stays a conservative side-effect root.
    /// </summary>
    private sealed record MxOpIoModel(
        string Name,
        MxOpPurity Purity,
        IReadOnlySet<string> WriteArgs,
        IReadOnlySet<string> AccumulateArgs)
    {
        public bool IsPure => Purity == MxOpPurity.Pure;

        public MxBufferRole Classify(string argKey) =>
            WriteArgs.Contains(argKey) ? MxBufferRole.Write : MxBufferRole.Read;
    }

    // Common write destination keys; per-op special roles are declared explicitly in BuildOpIoModels().
    private static readonly string[] CommonWriteArgs = ["y", "dst", "out", "q_out", "k_out", "v_out"];
    private static readonly IReadOnlySet<string> AccumulateCArgs = new HashSet<string>(["c"], StringComparer.Ordinal);
    private static readonly IReadOnlySet<string> EmptyArgs = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>
    /// Declarative purity + buffer-role registry for every built-in <see cref="EmitOpsCore"/> op
    /// (Audit P0-2). Any operator not registered here (including future implicit-side-effect ops)
    /// defaults to opaque read-modify-write and is preserved as a DCE root.
    /// </summary>
    private static readonly ConcurrentDictionary<string, MxOpIoModel> OpIoModels = BuildOpIoModels();

    private static ConcurrentDictionary<string, MxOpIoModel> BuildOpIoModels()
    {
        var models = new ConcurrentDictionary<string, MxOpIoModel>(StringComparer.Ordinal);

        // Every pure op except linear_combine_f32 treats "c" as a write destination.
        MxOpIoModel Pure(string name, bool accumulateIntoC = false, params string[] extraWriteArgs)
        {
            var writes = new HashSet<string>(CommonWriteArgs, StringComparer.Ordinal) { "c" };
            foreach (string extra in extraWriteArgs) writes.Add(extra);
            return new MxOpIoModel(name, MxOpPurity.Pure, writes,
                accumulateIntoC ? AccumulateCArgs : EmptyArgs);
        }
        void AddPure(string name, bool accumulateIntoC = false, params string[] extraWriteArgs) =>
            models[name] = Pure(name, accumulateIntoC, extraWriteArgs);
        void AddPureWithReadC(string name) => models[name] = new MxOpIoModel(
            name, MxOpPurity.Pure, new HashSet<string>(CommonWriteArgs, StringComparer.Ordinal), EmptyArgs);
        void AddOpaque(string name) => models[name] = new MxOpIoModel(name, MxOpPurity.Opaque, EmptyArgs, EmptyArgs);

        // Stage-boundary GPU ops.
        AddPure("scale_bf16");
        AddPureWithReadC("linear_combine_f32");
        AddPure("copy_d2d");
        AddPure("zero_buffer");

        // General N-D primitives, copies and casts.
        AddPure("transpose_2d");
        AddPure("broadcast_add_ch");
        AddPure("cast_f32_to_bf16");
        AddPure("cast");
        AddPure("elem_binary_bc");
        AddPure("copy");
        AddPure("softmax");
        AddPure("permute");
        AddPure("slice");
        AddPure("elem_binary_nd");

        // Dense linear and normalization.
        AddPure("gemm", accumulateIntoC: true);
        AddPure("rmsnorm");
        AddPure("layernorm");

        // Activations, elementwise and tensor transforms.
        AddPure("silu");
        AddPure("gelu");
        AddPure("tanh");
        AddPure("sincos_embedding");
        AddPure("quick_gelu");
        AddPure("swiglu");
        AddPure("geglu");
        AddPure("add_bias");
        AddPure("residual");
        AddPure("residual_gate");
        AddPure("concat_seq");
        AddPure("copy_submatrix");
        AddPure("split_qkv", extraWriteArgs: ["q", "k", "v"]);

        // Embeddings, RoPE, attention and KV-cache.
        AddPure("embed_bf16");
        AddPure("embed_i8");
        AddPure("rope");
        AddPure("rope_interleaved");
        AddPure("sdpa");
        AddPure("sdpa_masked");
        AddPure("gqa_sdpa");
        AddPure("gqa_cache", extraWriteArgs: ["k_cache", "v_cache"]);
        AddPure("logits_gemv");
        AddPure("cross_attn");

        // Convolutions, VAE and audio ops.
        AddPure("groupnorm");
        AddPure("conv2d");
        AddPure("conv2d_s2");
        AddPure("upsample2x");
        AddPure("vae_attn");
        AddPure("vae_res_shortcut");
        AddPure("nchw_to_nhwc");
        AddPure("nhwc_to_nchw");
        AddPure("conv1d");
        AddPure("conv3d_causal");
        AddPure("snake");

        // Quantization and LoRA.
        AddPure("convrot_linear", extraWriteArgs: ["act_i8", "act_scale", "gemm_i32"]);
        AddPure("dequant_q4km");
        AddPure("dequant_gguf");
        AddPure("dequant_fp8");
        AddPure("fp8_gemm", accumulateIntoC: true);
        AddPure("quant_fp8", extraWriteArgs: ["scale"]);
        AddPure("fused_w8a16_fp8", accumulateIntoC: true);
        AddPure("w4a16_gemm", accumulateIntoC: true);
        AddPure("svdq_int4");
        AddPure("dequant_i8");
        AddPure("dequant_w4a8");
        AddPure("lora_bypass", extraWriteArgs: ["mid"]);

        // Native/PTX extensions: explicitly declared opaque; unlisted names default to the same treatment.
        AddOpaque("custom_op");
        AddOpaque("ptx_kernel");
        return models;
    }

    /// <summary>
    /// Marks <paramref name="opName"/> as opaque so DCE always keeps it as a side-effecting root.
    /// Extensibility point for future implicit-side-effect operators; undeclared ops already default to opaque.
    /// </summary>
    internal static void RegisterOpaqueOp(string opName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(opName);
        string key = opName.Trim().ToLowerInvariant();
        OpIoModels[key] = new MxOpIoModel(key, MxOpPurity.Opaque, EmptyArgs, EmptyArgs);
    }

    /// <summary>
    /// Returns <see langword="true"/> only for built-in ops explicitly declared
    /// <see cref="MxOpPurity.Pure"/> in <see cref="OpIoModels"/> (complete buffer read/write set).
    /// Opaque extensions (<c>custom_op</c>, <c>ptx_kernel</c>) and any future/unknown op name return
    /// <see langword="false"/> and are conservatively treated as DCE roots (Audit P0-2).
    /// </summary>
    private static bool IsPureOp(string opLower) =>
        OpIoModels.TryGetValue(opLower.Trim().ToLowerInvariant(), out MxOpIoModel? model) && model.IsPure;

    /// <summary>
    /// Exact instruction-level read/write set for a flattened op, derived from the <see cref="OpIoModels"/>
    /// role declarations, including in-place mutations, scratch outputs (<c>convrot_linear</c>),
    /// KV-cache updates, and opaque custom/PTX buffer lists.
    /// </summary>
    private static void ExtractOpIo(
        FlatOp flat,
        IReadOnlyDictionary<string, string> aliasRoots,
        HashSet<string> reads,
        HashSet<string> writes)
    {
        MxGraphOpDef op = flat.Op;
        if (op.Args is null) return;
        string opLower = op.Op.Trim().ToLowerInvariant();
        bool hasModel = OpIoModels.TryGetValue(opLower, out MxOpIoModel? model);
        bool isPure = hasModel && model!.IsPure;

        foreach (KeyValuePair<string, string> kv in op.Args)
        {
            if (string.IsNullOrWhiteSpace(kv.Value)) continue;
            string name = ArgName(flat, kv.Key, aliasRoots);
            if (name.Length == 0) continue;
            if (!isPure)
            {
                // Opaque extensions and unknown ops have unmodelled buffer roles: conservatively
                // treat every buffer as read-modify-write.
                reads.Add(name);
                writes.Add(name);
                continue;
            }
            if (model!.Classify(kv.Key) == MxBufferRole.Write) writes.Add(name);
            else reads.Add(name);
        }

        // Accumulating GEMMs (beta != 0) read their destination before overwriting it.
        if (isPure && model!.AccumulateArgs.Count > 0 &&
            op.Attrs is not null && op.Attrs.TryGetValue("beta", out JsonElement betaEl) &&
            betaEl.ValueKind == JsonValueKind.Number && betaEl.GetSingle() != 0f)
        {
            foreach (string argKey in model.AccumulateArgs)
            {
                string accumulateName = ArgName(flat, argKey, aliasRoots);
                if (accumulateName.Length > 0) reads.Add(accumulateName);
            }
        }
    }

    /// <summary>
    /// Compiler Pass 1 (Audit P0-2): Builds a complete RAW/WAR/WAW dependency DAG over the flattened,
    /// non-SSA real model graph, detects cycles via Kahn's topological sort, and performs backward-reachability
    /// DCE from external boundary ports and side-effecting ops. Zero short-circuits on real graphs.
    /// </summary>
    private static (IReadOnlyList<FlatOp> Ops, int EliminatedDeadOps) OptimizeAndScheduleOps(
        MxGraphDocument document,
        IReadOnlyList<FlatOp> flatOps)
    {
        // Non-SSA WAR/WAW anti-dependencies can keep a dead reader alive until that reader itself
        // is removed. Iterate to a fixed point so pure dead code is fully eliminated on real graphs.
        List<FlatOp> current = [.. flatOps];
        int totalEliminated = 0;
        while (true)
        {
            (IReadOnlyList<FlatOp> next, int eliminated) = ScheduleAndDceOnce(document, current);
            totalEliminated += eliminated;
            if (eliminated == 0) return (next, totalEliminated);
            current = [.. next];
        }
    }

    private static (IReadOnlyList<FlatOp> Ops, int EliminatedDeadOps) ScheduleAndDceOnce(
        MxGraphDocument document,
        IReadOnlyList<FlatOp> flatOps)
    {
        int n = flatOps.Count;
        if (n == 0) return (flatOps, 0);

        Dictionary<string, string> aliasRoots = BuildAliasRoots(document);
        var opReads = new HashSet<string>[n];
        var opWrites = new HashSet<string>[n];
        for (int i = 0; i < n; i++)
        {
            opReads[i] = new HashSet<string>(StringComparer.Ordinal);
            opWrites[i] = new HashSet<string>(StringComparer.Ordinal);
            ExtractOpIo(flatOps[i], aliasRoots, opReads[i], opWrites[i]);
        }

        // Producer -> consumer edges honouring RAW (flow), WAR (anti) and WAW (output) dependencies.
        // `dceAdj` excludes WAR anti-dependencies: a dead reader must never be kept alive merely
        // because it observed a buffer before a live overwrite (Audit P0-2).
        var adj = new List<int>[n];
        var dceAdj = new List<int>[n];
        var edgeSets = new HashSet<(int, int)>[n];
        var dceEdgeSets = new HashSet<(int, int)>[n];
        for (int i = 0; i < n; i++)
        {
            adj[i] = [];
            dceAdj[i] = [];
            edgeSets[i] = [];
            dceEdgeSets[i] = [];
        }
        int[] inDegree = new int[n];
        void AddEdge(int from, int to, bool isAntiDependency = false)
        {
            if (from == to) return;
            if (edgeSets[from].Add((from, to)))
            {
                adj[from].Add(to);
                inDegree[to]++;
            }
            if (!isAntiDependency && dceEdgeSets[from].Add((from, to)))
            {
                dceAdj[from].Add(to);
            }
        }

        var external = new HashSet<string>(document.Inputs, StringComparer.Ordinal);
        foreach (string o in document.Outputs) external.Add(o);
        foreach (MxGraphBufferDef b in document.Buffers)
        {
            if (IsExternalVisibility(b.Visibility)) external.Add(b.Name);
        }
        // A buffer is externally defined when it is an input/external/state port, initialized statically,
        // or is an alias of such a buffer. Pure outputs are sinks defined by the graph's ops, not sources.
        var externallyDefined = new HashSet<string>(StringComparer.Ordinal);
        foreach (string e in document.Inputs) externallyDefined.Add(Canonical(e, aliasRoots));
        foreach (MxGraphBufferDef b in document.Buffers)
        {
            if (IsExternalVisibility(b.Visibility) &&
                !string.Equals(b.Visibility!.Trim(), "output", StringComparison.OrdinalIgnoreCase))
                externallyDefined.Add(Canonical(b.Name, aliasRoots));
            if (!string.IsNullOrWhiteSpace(b.Init)) externallyDefined.Add(Canonical(b.Name, aliasRoots));
        }

        var firstWriter = new Dictionary<string, int>(StringComparer.Ordinal);
        var writerCount = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < n; i++)
        {
            foreach (string w in opWrites[i])
            {
                if (!firstWriter.ContainsKey(w)) firstWriter[w] = i;
                writerCount[w] = writerCount.GetValueOrDefault(w) + 1;
            }
        }
        // Pure SSA buffers have exactly one writer and no external initial value: their single
        // definition dominates all uses (no WAR/WAW anti-dependencies, only def-before-use edges).
        bool IsSsaBuffer(string buf) => !externallyDefined.Contains(buf) && writerCount.GetValueOrDefault(buf) == 1;

        var lastWriter = new Dictionary<string, int>(StringComparer.Ordinal);
        var readersSinceWrite = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < n; i++)
        {
            foreach (string r in opReads[i])
            {
                if (IsSsaBuffer(r))
                {
                    // Def-before-use edge works even for out-of-order SSA and detects value cycles.
                    if (firstWriter.TryGetValue(r, out int def)) AddEdge(def, i);
                }
                else if (lastWriter.TryGetValue(r, out int producer))
                {
                    AddEdge(producer, i);
                }
            }
            foreach (string w in opWrites[i])
            {
                if (IsSsaBuffer(w)) continue;
                if (lastWriter.TryGetValue(w, out int producer)) AddEdge(producer, i);
                if (readersSinceWrite.TryGetValue(w, out List<int>? readers))
                {
                    foreach (int reader in readers) AddEdge(reader, i, isAntiDependency: true);
                }
            }
            foreach (string r in opReads[i])
            {
                if (!readersSinceWrite.TryGetValue(r, out List<int>? list))
                {
                    list = [];
                    readersSinceWrite[r] = list;
                }
                list.Add(i);
            }
            foreach (string w in opWrites[i])
            {
                lastWriter[w] = i;
                readersSinceWrite[w] = [];
            }
        }

        // Deterministic Kahn topological sort (tie-break by declaration index preserves program order).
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

        // DCE roots: any op writing an external boundary buffer, OR any op not declared Pure in
        // OpIoModels. Only ops whose complete read/write set is derived from their metadata entry
        // may be eliminated; opaque extensions and any future/unknown op stay live by default.
        var predecessors = new List<int>[n];
        for (int i = 0; i < n; i++) predecessors[i] = [];
        for (int u = 0; u < n; u++)
        {
            foreach (int v in dceAdj[u]) predecessors[v].Add(u);
        }

        var neededOps = new bool[n];
        var work = new Queue<int>();
        for (int i = 0; i < n; i++)
        {
            string opLower = flatOps[i].Op.Op.Trim().ToLowerInvariant();
            bool writesExternal = opWrites[i].Any(w => external.Contains(w) || external.Contains(Canonical(w, aliasRoots)));
            if (!IsPureOp(opLower) || writesExternal)
            {
                neededOps[i] = true;
                work.Enqueue(i);
            }
        }
        while (work.Count > 0)
        {
            int cur = work.Dequeue();
            foreach (int pred in predecessors[cur])
            {
                if (!neededOps[pred])
                {
                    neededOps[pred] = true;
                    work.Enqueue(pred);
                }
            }
        }

        var liveOps = new List<FlatOp>(topoIndices.Count);
        int deadCount = 0;
        foreach (int idx in topoIndices)
        {
            if (neededOps[idx]) liveOps.Add(flatOps[idx]);
            else deadCount++;
        }
        return (liveOps, deadCount);
    }

    private static bool IsExternalVisibility(string? visibility) =>
        visibility is not null &&
        visibility.Trim().ToLowerInvariant() is "external" or "input" or "output" or "state";

    private sealed record BufferPlanMeta(MxGraphBufferDef Def, GpuDType DType, long Elems, long FirstDim, ulong Bytes);

    /// <summary>
    /// Compiler Pass 2 (Audit P0-2): Computes exact per-instruction static liveness intervals
    /// <c>[firstOp, lastOp]</c> over the flattened real model graph and packs non-overlapping lifetimes into a
    /// SINGLE 256-byte-aligned Activation Arena via greedy interval-graph first-fit reuse. Externally visible
    /// boundary ports are explicitly pinned and never reused.
    /// </summary>
    private static (ulong UnaliasedBytes, ulong PlannedBytes, HashSet<string> ExternalBuffers) AllocateActivationBuffersWithLivenessArena(
        IGpuComputeService gpu,
        MxGraphDocument document,
        IReadOnlyList<FlatOp> scheduledOps,
        Dictionary<string, int> dims,
        IReadOnlyDictionary<string, string>? stringTemplates,
        Dictionary<string, IGpuBuffer> buffers,
        List<IGpuBuffer> ownedBuffers,
        IGpuWeightStore? weights,
        IReadOnlyDictionary<string, IGpuBuffer>? weightOverrides)
    {
        var metas = new List<BufferPlanMeta>(document.Buffers.Count);
        var aliasParents = new HashSet<string>(StringComparer.Ordinal);
        var externalBuffers = new HashSet<string>(document.Inputs, StringComparer.Ordinal);
        foreach (string o in document.Outputs) externalBuffers.Add(o);
        foreach (MxGraphBufferDef b in document.Buffers)
        {
            if (IsExternalVisibility(b.Visibility)) externalBuffers.Add(b.Name);
        }
        Dictionary<string, string> aliasRoots = BuildAliasRoots(document);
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

        // Exact per-instruction [firstOp, lastOp] liveness intervals over the flattened graph.
        var firstUse = new Dictionary<string, int>(StringComparer.Ordinal);
        var lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
        void Touch(string bufName, int opIdx)
        {
            if (!firstUse.TryGetValue(bufName, out int f) || opIdx < f) firstUse[bufName] = opIdx;
            if (!lastUse.TryGetValue(bufName, out int l) || opIdx > l) lastUse[bufName] = opIdx;
        }

        for (int i = 0; i < scheduledOps.Count; i++)
        {
            FlatOp flat = scheduledOps[i];
            if (flat.Op.Args is null) continue;
            foreach (string rawVal in flat.Op.Args.Values)
            {
                if (string.IsNullOrWhiteSpace(rawVal)) continue;
                string expanded = ExpandTemplate(rawVal, flat.Dims, flat.Templates);
                if (!expanded.StartsWith("w:", StringComparison.Ordinal)) Touch(Canonical(expanded, aliasRoots), i);
            }
        }

        // Identify arena-packable intermediates: non-external, no init, non-alias, non-alias-parent, and live.
        var packCandidates = new List<(BufferPlanMeta Meta, int First, int Last)>();
        var dedicated = new List<BufferPlanMeta>();
        var aliases = new List<BufferPlanMeta>();

        foreach (BufferPlanMeta m in metas)
        {
            if (!string.IsNullOrWhiteSpace(m.Def.AliasOf))
            {
                aliases.Add(m);
            }
            else if (externalBuffers.Contains(m.Def.Name) ||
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
            // Audit P1-4 residual: `alias_of: "w:<tensor>"` creates a zero-copy slice view over a weight
            // store tensor (batched constant weight operands / weight sub-views) without copying to VRAM.
            IGpuBuffer parent;
            string aliasParent = m.Def.AliasOf!;
            if (aliasParent.StartsWith("w:", StringComparison.Ordinal))
            {
                string weightName = aliasParent[2..];
                IGpuBuffer? wbuf = null;
                if (weightOverrides is not null && weightOverrides.TryGetValue(weightName, out IGpuBuffer? ov)) wbuf = ov;
                else if (weights is not null && weights.HasWeight(weightName)) wbuf = weights.GetWeight(weightName);
                if (wbuf is null)
                    throw new KeyNotFoundException($"Buffer '{m.Def.Name}' alias_of weight '{weightName}' not found.");
                parent = wbuf;
            }
            else if (!buffers.TryGetValue(aliasParent, out IGpuBuffer? parentBuf))
            {
                throw new KeyNotFoundException($"Buffer '{m.Def.Name}' alias_of '{aliasParent}' not declared yet.");
            }
            else
            {
                parent = parentBuf;
            }
            long offElems = string.IsNullOrWhiteSpace(m.Def.OffsetElems) ? 0L : EvalIntExpr(m.Def.OffsetElems!, dims);
            if (offElems < 0) throw new InvalidDataException($"Buffer '{m.Def.Name}' alias_of '{aliasParent}' has negative offset_elems={offElems}.");
            ulong offBytes = checked((ulong)offElems * DTypeBytes(m.DType));
            if (offBytes > parent.SizeBytes || m.Bytes > parent.SizeBytes - offBytes)
            {
                throw new InvalidDataException(
                    $"Buffer '{m.Def.Name}' alias slice [offset_bytes={offBytes}, size_bytes={m.Bytes}] exceeds parent '{aliasParent}' size_bytes={parent.SizeBytes}.");
            }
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

        return (unaliasedTotal, plannedTotal, externalBuffers);
    }

    private sealed class CompiledMxGraph(
        string name,
        IGpuComputeService gpu,
        List<CompiledStage> stages,
        Dictionary<string, int> resolvedDims,
        Dictionary<string, IGpuBuffer> buffers,
        List<IGpuBuffer> ownedBuffers,
        HashSet<string> externalBuffers,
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
        public IGpuBuffer GetBuffer(string bufName)
        {
            if (!externalBuffers.Contains(bufName))
            {
                throw new InvalidOperationException(
                    $"MxGraph '{name}' buffer '{bufName}' is a private arena-packed intermediate; " +
                    "declare it in inputs/outputs or set visibility='external' to access it externally (Audit P0-2).");
            }
            return buffers[bufName];
        }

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
