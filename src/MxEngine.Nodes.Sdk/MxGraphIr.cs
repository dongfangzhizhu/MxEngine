using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Declarative, versioned model computation graph IR (<c>MxGraph</c> v1, AGENTS.md A-26, C-21, Audit I02).
/// Allows plugins to define multi-layer neural network topologies (Transformers, VAEs, UNets, DiTs) declaratively
/// in JSON (exported offline from PyTorch <c>torch.export</c> or authored compactly with <c>repeat</c> layer blocks)
/// and compile them directly into CUDA-Graph-backed <see cref="IGpuPlan"/>s without writing hundreds of lines of
/// imperative C# per-layer boilerplate.
/// </summary>
public sealed class MxGraphDocument
{
    /// <summary>Current supported <c>MxGraph</c> schema version.</summary>
    public const int CurrentSchemaVersion = 1;

    /// <summary>Schema version (mandatory per AGENTS.md C-21; must equal <see cref="CurrentSchemaVersion"/>).</summary>
    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; } = CurrentSchemaVersion;

    /// <summary>Human-readable graph name (e.g. <c>sd15_clip_vit_l14</c>).</summary>
    [JsonPropertyName("name")]
    public string Name { get; init; } = string.Empty;

    /// <summary>Default symbolic dimension values (overridable at compile time, AGENTS.md A-26).</summary>
    [JsonPropertyName("symbolic_dims")]
    public Dictionary<string, int> SymbolicDims { get; init; } = new(StringComparer.Ordinal);

    /// <summary>Named activation buffers with symbolic shape/element expressions and dtype.</summary>
    [JsonPropertyName("buffers")]
    public List<MxGraphBufferDef> Buffers { get; init; } = [];

    /// <summary>Named input buffer identifiers exposed on the compiled graph.</summary>
    [JsonPropertyName("inputs")]
    public List<string> Inputs { get; init; } = [];

    /// <summary>Named output buffer identifiers exposed on the compiled graph.</summary>
    [JsonPropertyName("outputs")]
    public List<string> Outputs { get; init; } = [];

    /// <summary>Optional named reusable subgraphs invocable via <c>op == "call"</c> (Audit P0-2).</summary>
    [JsonPropertyName("subgraphs")]
    public Dictionary<string, MxGraphDocument>? Subgraphs { get; init; }

    /// <summary>Ordered operator list (supports nested <c>repeat</c> blocks and subgraph <c>call</c> nodes).</summary>
    [JsonPropertyName("ops")]
    public List<MxGraphOpDef> Ops { get; init; } = [];

    /// <summary>Parses and validates a versioned <c>.mxgraph.json</c> document.</summary>
    public static MxGraphDocument Parse(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        MxGraphDocument doc = JsonSerializer.Deserialize<MxGraphDocument>(json)
            ?? throw new InvalidDataException("Invalid MxGraph JSON document.");
        if (doc.SchemaVersion != CurrentSchemaVersion)
        {
            throw new InvalidDataException(
                $"Unsupported MxGraph schema_version={doc.SchemaVersion} (expected {CurrentSchemaVersion}).");
        }
        if (doc.Ops.Count == 0)
        {
            throw new InvalidDataException($"MxGraph '{doc.Name}' contains zero operators.");
        }
        return doc;
    }

    /// <summary>Loads and validates a versioned <c>.mxgraph.json</c> file from disk.</summary>
    public static MxGraphDocument LoadFromFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        return Parse(File.ReadAllText(path));
    }
}

/// <summary>Activation buffer declaration in an <see cref="MxGraphDocument"/>.</summary>
public sealed class MxGraphBufferDef
{
    /// <summary>Buffer identifier referenced by operators.</summary>
    [JsonPropertyName("name")]
    public string Name { get; init; } = string.Empty;

    /// <summary>Element dtype (<c>bf16</c>, <c>f32</c>, <c>f16</c>, <c>i32</c>, <c>i8</c>, <c>u8</c>).</summary>
    [JsonPropertyName("dtype")]
    public string DType { get; init; } = "bf16";

    /// <summary>Symbolic shape expressions (e.g. <c>["seq", "hidden"]</c>).</summary>
    [JsonPropertyName("shape")]
    public List<string> Shape { get; init; } = [];

    /// <summary>Optional static buffer initialization (<c>"zeros"</c>, <c>"ones"</c>, <c>"eye"</c>, or <c>"fill:&lt;float&gt;"</c>; Audit P0-2/P1-4).</summary>
    [JsonPropertyName("init")]
    public string? Init { get; init; }

    /// <summary>Optional parent buffer name for zero-copy static lifetime aliasing or sub-buffer slicing (Audit P0-2).</summary>
    [JsonPropertyName("alias_of")]
    public string? AliasOf { get; init; }

    /// <summary>Optional element offset expression within <see cref="AliasOf"/> (defaults to <c>"0"</c>).</summary>
    [JsonPropertyName("offset_elems")]
    public string? OffsetElems { get; init; }

    /// <summary>
    /// External boundary visibility (<c>"external"</c>, <c>"input"</c>, <c>"output"</c>, <c>"state"</c>).
    /// Buffers declared here are excluded from liveness arena reuse and may be accessed via
    /// <see cref="IGpuCompiledMxGraph.GetBuffer"/> (Audit P0-2).
    /// </summary>
    [JsonPropertyName("visibility")]
    public string? Visibility { get; init; }
}

/// <summary>Declarative operator node (or <c>repeat</c> layer-loop macro) inside an <see cref="MxGraphDocument"/>.</summary>
public sealed class MxGraphOpDef
{
    /// <summary>Operator kind (e.g. <c>gemm</c>, <c>layernorm</c>, <c>rmsnorm</c>, <c>gqa_sdpa</c>, <c>sdpa</c>, <c>gelu</c>, <c>silu</c>, <c>add_bias</c>, <c>residual</c>, <c>embed_bf16</c>, <c>groupnorm</c>, <c>conv2d</c>, <c>repeat</c>).</summary>
    [JsonPropertyName("op")]
    public string Op { get; init; } = string.Empty;

    /// <summary>Optional explicit segment id (or expression like <c>"i + 1"</c>) for VRAM offload partitioning (A-27).</summary>
    [JsonPropertyName("segment")]
    public string? Segment { get; init; }

    /// <summary>Named buffer or weight inputs (weights use the <c>w:tensor.name</c> prefix; templates like <c>{i}</c> are expanded inside <c>repeat</c>).</summary>
    [JsonPropertyName("args")]
    public Dictionary<string, string>? Args { get; init; }

    /// <summary>Scalar operator attributes (dimensions, eps, flags; integer expressions may reference symbolic dims).</summary>
    [JsonPropertyName("attrs")]
    public Dictionary<string, JsonElement>? Attrs { get; init; }

    /// <summary>For <c>op == "repeat"</c>: loop variable name (default <c>"i"</c>).</summary>
    [JsonPropertyName("var")]
    public string? Var { get; init; }

    /// <summary>For <c>op == "repeat"</c>: iteration count expression (e.g. <c>"num_layers"</c> or <c>"12"</c>).</summary>
    [JsonPropertyName("count")]
    public string? Count { get; init; }

    /// <summary>For <c>op == "repeat"</c>: nested operator body executed for <c>0..count-1</c>.</summary>
    [JsonPropertyName("body")]
    public List<MxGraphOpDef>? Body { get; init; }

    /// <summary>Optional compile-time guard expression (e.g. <c>"has_shortcut"</c> or <c>"!has_shortcut"</c>); op is skipped when false (Audit J01).</summary>
    [JsonPropertyName("when")]
    public string? When { get; init; }

    /// <summary>For <c>op == "call"</c>: name of the subgraph declared in <see cref="MxGraphDocument.Subgraphs"/> (Audit P0-2).</summary>
    [JsonPropertyName("target")]
    public string? Target { get; init; }

    /// <summary>For <c>op == "call"</c>: string template bindings (e.g. layer prefix <c>{"p": "down_blocks.0.resnets.0"}</c>).</summary>
    [JsonPropertyName("templates")]
    public Dictionary<string, string>? Templates { get; init; }
}

/// <summary>Compiled CUDA-Graph-backed instance of an <see cref="MxGraphDocument"/> (Audit I02).</summary>
public interface IGpuCompiledMxGraph : IDisposable
{
    /// <summary>Gets the graph name.</summary>
    string Name { get; }

    /// <summary>Gets the underlying compiled GPU Plan.</summary>
    IGpuPlan Plan { get; }

    /// <summary>Gets whether CUDA Graph capture is active.</summary>
    bool UsingCudaGraph { get; }

    /// <summary>Gets the number of compiled execution stages (1 indicates a single unified CUDA Graph with zero stage flushes).</summary>
    int StageCount => 1;

    /// <summary>Gets the sum of unaliased activation buffer sizes in bytes before Static Liveness Activation Arena packing (Audit P1-3).</summary>
    ulong UnaliasedActivationBytes => 0UL;

    /// <summary>Gets the actual device activation bytes allocated after Static Liveness Activation Arena packing (Audit P1-3).</summary>
    ulong PlannedActivationArenaBytes => 0UL;

    /// <summary>Gets the number of dead pure ops eliminated by the compiler DCE pass (Audit P1-3).</summary>
    int EliminatedDeadOpsCount => 0;

    /// <summary>Gets the resolved concrete symbolic dimensions used to compile this graph.</summary>
    IReadOnlyDictionary<string, int> ResolvedDims { get; }

    /// <summary>
    /// Returns a named externally-visible activation buffer (<c>inputs</c>, <c>outputs</c>, or
    /// <c>visibility: "external"</c>). Accessing a private arena-packed intermediate is rejected (Audit P0-2).
    /// </summary>
    IGpuBuffer GetBuffer(string name);

    /// <summary>Executes the compiled CUDA Graph Plan on GPU (zero allocations on hot path).</summary>
    void Run();
}
