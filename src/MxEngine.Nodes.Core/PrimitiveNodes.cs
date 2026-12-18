using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>Generic primitive nodes (string/int/float/bool/seed) reused by workflows of any model family.</summary>
public sealed class PrimitiveStringNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.primitive_string";
    /// <inheritdoc />
    public override string DisplayName => "String (Multiline)";
    /// <inheritdoc />
    public override string Category => "Primitives";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Text, DefaultValue: "")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.Text)];
    /// <inheritdoc />
    public override IReadOnlyList<NodeWidgetSpec> Widgets { get; } = [new("value", "textarea", "")];
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<string>("value") };
}

/// <summary>Generic 32-bit integer primitive node.</summary>
public sealed class PrimitiveIntNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.primitive_int";
    /// <inheritdoc />
    public override string DisplayName => "Int";
    /// <inheritdoc />
    public override string Category => "Primitives";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.WholeNumber, DefaultValue: 0)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.WholeNumber)];
    /// <inheritdoc />
    public override IReadOnlyList<NodeWidgetSpec> Widgets { get; } = [new("value", "int", 0)];
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<int>("value") };
}

/// <summary>Generic floating-point primitive node.</summary>
public sealed class PrimitiveFloatNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.primitive_float";
    /// <inheritdoc />
    public override string DisplayName => "Float";
    /// <inheritdoc />
    public override string Category => "Primitives";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Number, DefaultValue: 0.0f)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.Number)];
    /// <inheritdoc />
    public override IReadOnlyList<NodeWidgetSpec> Widgets { get; } = [new("value", "number", 0.0f)];
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<float>("value") };
}

/// <summary>Generic boolean primitive node.</summary>
public sealed class PrimitiveBooleanNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.primitive_bool";
    /// <inheritdoc />
    public override string DisplayName => "Boolean";
    /// <inheritdoc />
    public override string Category => "Primitives";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Boolean, DefaultValue: false)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.Boolean)];
    /// <inheritdoc />
    public override IReadOnlyList<NodeWidgetSpec> Widgets { get; } = [new("value", "bool", false)];
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<bool>("value") };
}

/// <summary>Generic 64-bit seed primitive node (ComfyUI <c>SeedNode</c>).</summary>
public sealed class SeedNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.seed";
    /// <inheritdoc />
    public override string DisplayName => "Seed";
    /// <inheritdoc />
    public override string Category => "Primitives";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("seed", PortTypes.WholeNumber, DefaultValue: 42L)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("seed", PortTypes.WholeNumber)];
    /// <inheritdoc />
    public override IReadOnlyList<NodeWidgetSpec> Widgets { get; } = [new("seed", "int", 42L)];
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["seed"] = context.GetInput<long>("seed") };
}

/// <summary>Generic conditioning zero-out node for CFG negative branches (formerly <c>zimage.conditioning_zero_out</c>).</summary>
public sealed class ConditioningZeroOutNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.conditioning_zero_out";
    /// <inheritdoc />
    public override string DisplayName => "Conditioning Zero Out";
    /// <inheritdoc />
    public override string Category => "Conditioning";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("conditioning", PortTypes.Conditioning)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("conditioning", PortTypes.Conditioning)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload c = context.GetInput<ConditioningPayload>("conditioning");
        var zero = new ConditioningPayload(
            c.SequenceLength,
            c.HiddenDim,
            new ushort[c.HiddenStatesBf16.Length],
            new byte[c.AttentionMask.Length]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = zero };
    }
}
