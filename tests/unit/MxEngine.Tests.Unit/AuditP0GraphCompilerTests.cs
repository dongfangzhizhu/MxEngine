using System.Collections;
using System.Reflection;
using System.Text.Json;
using MxEngine.Nodes.Sdk;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P0-2 gates: the compiler's Pass 1 (dependency DAG / cycle detection / DCE) and
/// Pass 2 (exact liveness Activation Arena) must execute on REAL model graphs that use
/// <c>call</c>, <c>repeat</c>, <c>alias_of</c> and in-place buffer mutation, and external
/// boundary ports must be explicitly enforced.
/// </summary>
public sealed class AuditP0GraphCompilerTests
{
    [Fact]
    public void RealGraph_CallRepeatAliasAndInPlaceWrites_StillRunPass1AndPass2()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "real_control_flow_graph",
          "symbolic_dims": { "layers": 3, "dim": 1024 },
          "buffers": [
            { "name": "x",       "dtype": "f32", "shape": ["dim"] },
            { "name": "out",     "dtype": "f32", "shape": ["dim"] },
            { "name": "cur",     "dtype": "f32", "shape": ["dim"] },
            { "name": "tmp",     "dtype": "f32", "shape": ["dim"] },
            { "name": "scratch", "dtype": "f32", "shape": ["dim"] },
            { "name": "alias",   "dtype": "f32", "shape": ["dim"], "alias_of": "scratch", "offset_elems": "0" },
            { "name": "dead",    "dtype": "f32", "shape": ["dim"] },
            { "name": "state",   "dtype": "f32", "shape": ["dim"], "visibility": "external" }
          ],
          "inputs": ["x", "state"],
          "outputs": ["out"],
          "subgraphs": {
            "layer": {
              "schema_version": 1,
              "name": "layer",
              "ops": [
                { "op": "copy", "args": { "src": "x", "dst": "cur" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "copy", "args": { "src": "cur", "dst": "tmp" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "residual", "args": { "a": "tmp", "b": "state", "y": "cur" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "copy", "args": { "src": "cur", "dst": "scratch" }, "attrs": { "count": "dim", "dtype": "f32" } },
                { "op": "residual", "args": { "a": "alias", "b": "scratch", "y": "out" }, "attrs": { "count": "dim", "dtype": "f32" } }
              ]
            }
          },
          "ops": [
            {
              "op": "repeat", "var": "i", "count": "layers",
              "body": [
                { "op": "call", "target": "layer" },
                { "op": "copy", "args": { "src": "out", "dst": "dead" }, "attrs": { "count": "dim", "dtype": "f32" } }
              ]
            }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);

        // Pass 1 DCE eliminated the 3 unrolled copies into the unused 'dead' buffer.
        Assert.Equal(3, compiled.EliminatedDeadOpsCount);
        // Pass 2 exact liveness packed cur/tmp/scratch into a shared arena instead of 3 dedicated buffers.
        Assert.True(compiled.PlannedActivationArenaBytes < compiled.UnaliasedActivationBytes,
            $"Expected Activation Arena savings: planned={compiled.PlannedActivationArenaBytes}, unaliased={compiled.UnaliasedActivationBytes}");
        // External boundary ports are pinned and accessible; private intermediates are protected.
        Assert.NotNull(compiled.GetBuffer("x"));
        Assert.NotNull(compiled.GetBuffer("out"));
        Assert.NotNull(compiled.GetBuffer("state"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("cur"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("dead"));
        compiled.Run();
    }

    [Fact]
    public void Pass1Dce_KeepsOpaqueCustomOpRoot_EliminatesOnlyDeadPureOp()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "dce_conservative_opaque_roots",
          "buffers": [
            { "name": "x",          "dtype": "f32", "shape": ["128"] },
            { "name": "y",          "dtype": "f32", "shape": ["128"] },
            { "name": "dead",       "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_in",  "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_out", "dtype": "f32", "shape": ["128"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "x", "dst": "y" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "silu", "args": { "x": "x", "y": "dead" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "custom_op", "args": { "buf0": "opaque_in", "buf1": "opaque_out" }, "attrs": { "op_name": "opaque_kernel" } }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);

        // The dead pure 'silu' into the private 'dead' buffer is eliminated; the opaque 'custom_op'
        // touches only private buffers and has no reader, yet must be conservatively kept as a DCE root.
        Assert.Equal(1, compiled.EliminatedDeadOpsCount);
        // Plan dispatches exactly the live 'copy' and the 'custom_op' (2 ops).
        Assert.Equal(2, compiled.Plan.OpCount);
        Assert.NotNull(compiled.GetBuffer("y"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("dead"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("opaque_out"));
    }

    [Fact]
    public void RealGraph_ExplicitExternalVisibility_PinsBufferAndPreventsArenaReuse()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "external_visibility_graph",
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["1024"] },
            { "name": "mid", "dtype": "f32", "shape": ["1024"], "visibility": "external" },
            { "name": "y", "dtype": "f32", "shape": ["1024"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "x", "dst": "mid" }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "mid", "dst": "y" }, "attrs": { "count": 1024, "dtype": "f32" } }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);
        Assert.NotNull(compiled.GetBuffer("mid"));
        // x, mid, y are all dedicated external buffers: 3 * 4096 = 12288 bytes.
        Assert.Equal(12288UL, compiled.PlannedActivationArenaBytes);
    }

    // Exact built-in pure op set modelled by MxGraphPlanCompiler's declarative OpIoModels registry
    // (63 EmitOpsCore ops minus the 2 explicitly opaque native/PTX extensions).
    private static readonly string[] ExpectedPureOps =
    [
        "scale_bf16", "linear_combine_f32", "copy_d2d", "zero_buffer",
        "transpose_2d", "broadcast_add_ch", "cast_f32_to_bf16", "cast", "elem_binary_bc",
        "copy", "softmax", "permute", "slice", "elem_binary_nd",
        "gemm", "rmsnorm", "layernorm",
        "silu", "gelu", "tanh", "sincos_embedding", "quick_gelu", "swiglu", "geglu",
        "add_bias", "residual", "residual_gate", "concat_seq", "copy_submatrix", "split_qkv",
        "embed_bf16", "embed_i8", "rope", "rope_interleaved", "sdpa", "sdpa_masked",
        "gqa_sdpa", "gqa_cache", "logits_gemv", "cross_attn",
        "groupnorm", "conv2d", "conv2d_s2", "upsample2x", "vae_attn", "vae_res_shortcut",
        "nchw_to_nhwc", "nhwc_to_nchw", "conv1d", "conv3d_causal", "snake",
        "convrot_linear", "dequant_q4km", "dequant_gguf", "dequant_fp8", "fp8_gemm",
        "quant_fp8", "fused_w8a16_fp8", "w4a16_gemm", "svdq_int4", "dequant_i8",
        "dequant_w4a8", "lora_bypass",
    ];

    private const BindingFlags NonPublicStatic = BindingFlags.NonPublic | BindingFlags.Static;

    private static IDictionary OpIoModelTable =>
        (IDictionary)typeof(MxGraphPlanCompiler)
            .GetField("OpIoModels", NonPublicStatic)!
            .GetValue(null)!;

    private static bool IsPureOpByName(string opName) =>
        (bool)typeof(MxGraphPlanCompiler)
            .GetMethod("IsPureOp", NonPublicStatic)!
            .Invoke(null, [opName])!;

    private static object GetModel(string opName) => OpIoModelTable[opName]!;

    private static string GetPurity(object model) =>
        model.GetType().GetProperty("Purity")!.GetValue(model)!.ToString()!;

    private static IReadOnlySet<string> GetStringSet(object model, string propertyName) =>
        (IReadOnlySet<string>)model.GetType().GetProperty(propertyName)!.GetValue(model)!;

    private static (HashSet<string> Reads, HashSet<string> Writes) ExtractOpIo(
        string opName,
        Dictionary<string, string> args,
        Dictionary<string, JsonElement>? attrs = null)
    {
        var opDef = new MxGraphOpDef { Op = opName, Args = args, Attrs = attrs };
        Type flatType = typeof(MxGraphPlanCompiler).GetNestedType("FlatOp", BindingFlags.NonPublic)!;
        object flat = Activator.CreateInstance(
            flatType,
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
            binder: null,
            args:
            [
                opDef,
                new Dictionary<string, int>(StringComparer.Ordinal),
                new Dictionary<string, string>(StringComparer.Ordinal),
            ],
            culture: null)!;
        var reads = new HashSet<string>(StringComparer.Ordinal);
        var writes = new HashSet<string>(StringComparer.Ordinal);
        typeof(MxGraphPlanCompiler)
            .GetMethod("ExtractOpIo", NonPublicStatic)!
            .Invoke(null, [flat, new Dictionary<string, string>(StringComparer.Ordinal), reads, writes]);
        return (reads, writes);
    }

    [Fact]
    public void OpIoMetadata_IsSingleSourceOfTruthForPureOpsAndCoversAllExtractOpIoPureOps()
    {
        IDictionary table = OpIoModelTable;
        var declaredPure = new List<string>();
        foreach (DictionaryEntry entry in table)
        {
            object model = entry.Value!;
            bool isPure = (bool)model.GetType().GetProperty("IsPure")!.GetValue(model)!;
            Assert.Equal(isPure ? "Pure" : "Opaque", GetPurity(model));
            if (isPure)
            {
                declaredPure.Add((string)entry.Key);
                Assert.NotEmpty(GetStringSet(model, "WriteArgs"));
            }
        }

        Assert.Equal(ExpectedPureOps.Length, declaredPure.Count);
        Assert.Equal(ExpectedPureOps.OrderBy(x => x, StringComparer.Ordinal),
            declaredPure.OrderBy(x => x, StringComparer.Ordinal));
        Assert.Equal(ExpectedPureOps.Length + 2, table.Count);
        Assert.Equal("Opaque", GetPurity(GetModel("custom_op")));
        Assert.Equal("Opaque", GetPurity(GetModel("ptx_kernel")));
        Assert.False(table.Contains("future_side_effect_op"));

        foreach (string op in ExpectedPureOps)
        {
            Assert.True(IsPureOpByName(op), $"Declared pure op '{op}' must be reported pure.");
        }
        Assert.True(IsPureOpByName("SILU"));
        foreach (string opaque in new[] { "custom_op", "ptx_kernel", "future_side_effect_op", "unknown_op", "" })
        {
            Assert.False(IsPureOpByName(opaque), $"Undeclared/opaque op '{opaque}' must stay a DCE root.");
        }

        // Purity and buffer role declarations live in the same metadata entries.
        Assert.Contains("c", GetStringSet(GetModel("gemm"), "WriteArgs"));
        Assert.Contains("c", GetStringSet(GetModel("gemm"), "AccumulateArgs"));
        Assert.DoesNotContain("c", GetStringSet(GetModel("linear_combine_f32"), "WriteArgs"));
        Assert.Contains("scale", GetStringSet(GetModel("quant_fp8"), "WriteArgs"));
        Assert.DoesNotContain("scale", GetStringSet(GetModel("dequant_fp8"), "WriteArgs"));
        Assert.Contains("q", GetStringSet(GetModel("split_qkv"), "WriteArgs"));
        Assert.DoesNotContain("q", GetStringSet(GetModel("sdpa"), "WriteArgs"));
        Assert.Contains("k_cache", GetStringSet(GetModel("gqa_cache"), "WriteArgs"));
        Assert.Contains("mid", GetStringSet(GetModel("lora_bypass"), "WriteArgs"));
        Assert.Contains("act_i8", GetStringSet(GetModel("convrot_linear"), "WriteArgs"));
        Assert.DoesNotContain("act_i8", GetStringSet(GetModel("dequant_i8"), "WriteArgs"));
    }

    [Fact]
    public void ExtractOpIo_DerivesBufferRolesFromMetadata_AndTreatsUndeclaredOpsAsRmw()
    {
        JsonElement beta = JsonDocument.Parse("0.5").RootElement.Clone();
        var cases = new (string Op, Dictionary<string, string> Args, Dictionary<string, JsonElement>? Attrs, string[] Reads, string[] Writes)[]
        {
            ("linear_combine_f32",
                new() { ["a"] = "a", ["b"] = "b", ["c"] = "c", ["dst"] = "y" }, null,
                ["a", "b", "c"], ["y"]),
            ("gemm",
                new() { ["a"] = "a", ["b"] = "b", ["c"] = "c" }, null,
                ["a", "b"], ["c"]),
            ("gemm",
                new() { ["a"] = "a", ["b"] = "b", ["c"] = "c" },
                new() { ["beta"] = beta },
                ["a", "b", "c"], ["c"]),
            ("quant_fp8",
                new() { ["src"] = "s", ["y"] = "y", ["scale"] = "sc" }, null,
                ["s"], ["y", "sc"]),
            ("dequant_fp8",
                new() { ["src"] = "s", ["scale"] = "sc", ["y"] = "y" }, null,
                ["s", "sc"], ["y"]),
            ("split_qkv",
                new() { ["qkv"] = "qkv", ["q"] = "q", ["k"] = "k", ["v"] = "v" }, null,
                ["qkv"], ["q", "k", "v"]),
            ("sdpa",
                new() { ["q"] = "q", ["k"] = "k", ["v"] = "v", ["y"] = "y" }, null,
                ["q", "k", "v"], ["y"]),
            ("gqa_cache",
                new() { ["q_and_gate"] = "qg", ["k_cache"] = "kc", ["v_cache"] = "vc", ["y"] = "y" }, null,
                ["qg"], ["kc", "vc", "y"]),
            ("lora_bypass",
                new() { ["x"] = "x", ["mid"] = "m", ["y"] = "y" }, null,
                ["x"], ["m", "y"]),
            ("convrot_linear",
                new() { ["x"] = "x", ["y"] = "y", ["act_i8"] = "ai", ["act_scale"] = "as", ["gemm_i32"] = "gi" }, null,
                ["x"], ["y", "ai", "as", "gi"]),
            ("silu",
                new() { ["x"] = "w:layer.weight", ["y"] = "y" }, null,
                [], ["y"]),
            ("custom_op",
                new() { ["buf0"] = "b0", ["buf1"] = "b1" }, null,
                ["b0", "b1"], ["b0", "b1"]),
            ("ptx_kernel",
                new() { ["buf0"] = "b0", ["buf1"] = "b1" }, null,
                ["b0", "b1"], ["b0", "b1"]),
            ("future_side_effect_op",
                new() { ["buf0"] = "b0", ["buf1"] = "b1" }, null,
                ["b0", "b1"], ["b0", "b1"]),
        };

        foreach ((string op, Dictionary<string, string> args, Dictionary<string, JsonElement>? attrs,
                  string[] expectedReads, string[] expectedWrites) in cases)
        {
            (HashSet<string> reads, HashSet<string> writes) = ExtractOpIo(op, args, attrs);
            Assert.Equal(expectedReads.OrderBy(x => x, StringComparer.Ordinal),
                reads.OrderBy(x => x, StringComparer.Ordinal));
            Assert.Equal(expectedWrites.OrderBy(x => x, StringComparer.Ordinal),
                writes.OrderBy(x => x, StringComparer.Ordinal));
        }
    }

    [Fact]
    public void Pass1Dce_KeepsOpaquePtxAndCustomOpRoots_WhileEliminatingDeadPureOps()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);

        const string json = """
        {
          "schema_version": 1,
          "name": "dce_undeclared_opaque_roots",
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["128"] },
            { "name": "y", "dtype": "f32", "shape": ["128"] },
            { "name": "dead", "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_in", "dtype": "f32", "shape": ["128"] },
            { "name": "opaque_out", "dtype": "f32", "shape": ["128"] },
            { "name": "ptx_in", "dtype": "f32", "shape": ["128"] },
            { "name": "ptx_out", "dtype": "f32", "shape": ["128"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "x", "dst": "y" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "silu", "args": { "x": "x", "y": "dead" }, "attrs": { "count": 128, "dtype": "f32" } },
            { "op": "custom_op", "args": { "buf0": "opaque_in", "buf1": "opaque_out" }, "attrs": { "op_name": "opaque_kernel" } },
            { "op": "ptx_kernel", "args": { "buf0": "ptx_in", "buf1": "ptx_out" }, "attrs": { "module_id": "test:mod", "kernel_name": "k" } }
          ]
        }
        """;

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            gpu, MxGraphDocument.Parse(json), enableCudaGraph: false);

        Assert.Equal(1, compiled.EliminatedDeadOpsCount);
        Assert.Equal(3, compiled.Plan.OpCount);
        Assert.NotNull(compiled.GetBuffer("y"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("dead"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("opaque_out"));
        Assert.Throws<InvalidOperationException>(() => compiled.GetBuffer("ptx_out"));
    }

    [Fact]
    public void RegisterOpaqueOp_RevokesPureDeclarationWithoutAffectingOtherOps()
    {
        IDictionary table = OpIoModelTable;
        const string probe = "test_future_opaque_probe";
        Assert.False(table.Contains(probe));
        table[probe] = GetModel("silu");
        try
        {
            Assert.True(IsPureOpByName(probe));
            typeof(MxGraphPlanCompiler)
                .GetMethod("RegisterOpaqueOp", NonPublicStatic)!
                .Invoke(null, [probe]);
            Assert.False(IsPureOpByName(probe));
            Assert.Equal("Opaque", GetPurity(GetModel(probe)));
            Assert.True(IsPureOpByName("silu"));
        }
        finally
        {
            table.Remove(probe);
        }
    }
}
