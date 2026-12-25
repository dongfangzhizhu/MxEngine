using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>Generic primitive nodes (string/int/float/bool/seed) reused by workflows of any model family.</summary>
[MxNode("core.primitive_string", "String (Multiline)", "Primitives")]
[MxInput("value", PortTypes.Text, Default = "")]
[MxOutput("value", PortTypes.Text)]
[MxWidget("value", "textarea", Default = "")]
public sealed partial class PrimitiveStringNode : NodeBase
{
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<string>("value") };
}

/// <summary>Generic 32-bit integer primitive node.</summary>
[MxNode("core.primitive_int", "Int", "Primitives")]
[MxInput("value", PortTypes.WholeNumber, Default = 0)]
[MxOutput("value", PortTypes.WholeNumber)]
[MxWidget("value", "int", Default = 0)]
public sealed partial class PrimitiveIntNode : NodeBase
{
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<int>("value") };
}

/// <summary>Generic floating-point primitive node.</summary>
[MxNode("core.primitive_float", "Float", "Primitives")]
[MxInput("value", PortTypes.Number, Default = 0.0f)]
[MxOutput("value", PortTypes.Number)]
[MxWidget("value", "number", Default = 0.0f)]
public sealed partial class PrimitiveFloatNode : NodeBase
{
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<float>("value") };
}

/// <summary>Generic boolean primitive node.</summary>
[MxNode("core.primitive_bool", "Boolean", "Primitives")]
[MxInput("value", PortTypes.Boolean, Default = false)]
[MxOutput("value", PortTypes.Boolean)]
[MxWidget("value", "bool", Default = false)]
public sealed partial class PrimitiveBooleanNode : NodeBase
{
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<bool>("value") };
}

/// <summary>Generic 64-bit seed primitive node (ComfyUI <c>SeedNode</c>).</summary>
[MxNode("core.seed", "Seed", "Primitives")]
[MxInput("seed", PortTypes.WholeNumber, Default = 42L)]
[MxOutput("seed", PortTypes.WholeNumber)]
[MxWidget("seed", "int", Default = 42L)]
public sealed partial class SeedNode : NodeBase
{
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["seed"] = context.GetInput<long>("seed") };
}

/// <summary>Generic conditioning zero-out node for CFG negative branches (formerly <c>zimage.conditioning_zero_out</c>).</summary>
[MxNode("core.conditioning_zero_out", "Conditioning Zero Out", "Conditioning")]
[MxInput("conditioning", PortTypes.Conditioning)]
[MxOutput("conditioning", PortTypes.Conditioning)]
public sealed partial class ConditioningZeroOutNode : NodeBase
{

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
