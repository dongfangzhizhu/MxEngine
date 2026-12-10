namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Widget metadata describing how a literal node input should be rendered in the WebUI.
/// </summary>
public sealed record NodeWidgetSpec(
    string Name,
    string ControlType,
    object? DefaultValue = null,
    double? Min = null,
    double? Max = null,
    double? Step = null);

/// <summary>
/// Mandatory abstract base class for ALL backend graph nodes in MxEngine (AGENTS.md A-03, A-20, A-49..A-52).
/// Enforces consistent input validation, output contract checking, determinism metadata, and WebUI widget schema.
/// </summary>
public abstract class NodeBase : INode
{
    /// <summary>Gets the unique stable type identifier (e.g. <c>core.ksampler</c>).</summary>
    public abstract string TypeId { get; }

    /// <summary>Gets the human-readable title shown in the WebUI node header.</summary>
    public abstract string DisplayName { get; }

    /// <summary>Gets the node category for WebUI palette grouping (e.g. <c>Loaders</c>, <c>Sampling</c>).</summary>
    public abstract string Category { get; }

    /// <summary>Gets the node implementation version (included in deterministic cache keys, A-51).</summary>
    public virtual int Version => 1;

    /// <summary>Gets whether identical inputs always produce identical outputs (A-52).</summary>
    public virtual bool IsDeterministic => true;

    /// <summary>Gets whether this node performs external side effects (e.g. disk I/O) and must not be cached.</summary>
    public virtual bool HasSideEffects => false;

    /// <summary>Gets the declared input ports.</summary>
    public abstract IReadOnlyList<PortDescriptor> Inputs { get; }

    /// <summary>Gets the declared output ports.</summary>
    public abstract IReadOnlyList<PortDescriptor> Outputs { get; }

    /// <summary>Gets optional WebUI widget specifications for literal input parameters.</summary>
    public virtual IReadOnlyList<NodeWidgetSpec> Widgets => Array.Empty<NodeWidgetSpec>();

    private NodeDescriptor? _cachedDescriptor;

    /// <inheritdoc />
    public NodeDescriptor Descriptor =>
        _cachedDescriptor ??= new NodeDescriptor(TypeId, Version, IsDeterministic, HasSideEffects, Inputs, Outputs);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.CancellationToken.ThrowIfCancellationRequested();

        IReadOnlyDictionary<string, object?> outputs = ExecuteCore(context)
            ?? throw new InvalidOperationException($"Node '{TypeId}' returned null outputs.");

        foreach (PortDescriptor outPort in Outputs)
        {
            if (!outPort.Optional && !outputs.ContainsKey(outPort.Name))
            {
                throw new InvalidOperationException($"Node '{TypeId}' did not produce required output port '{outPort.Name}'.");
            }
        }

        return outputs;
    }

    /// <summary>
    /// Implements the core node execution logic. Must not mutate input payloads or store references in instance fields (A-20).
    /// </summary>
    protected abstract IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context);
}
