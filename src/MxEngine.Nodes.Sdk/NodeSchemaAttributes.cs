namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Declares source-generated node metadata (AGENTS.md A-47). Apply to a <c>partial</c> <see cref="NodeBase"/>
/// subclass together with <see cref="MxInputAttribute"/>, <see cref="MxOutputAttribute"/> and optional
/// <see cref="MxWidgetAttribute"/> declarations. The incremental source generator emits the strongly typed
/// <see cref="NodeBase"/> schema overrides and an <c>{Node}Inputs</c> binding stub at compile time, so runtime
/// schema discovery never relies on reflection.
/// </summary>
[AttributeUsage(AttributeTargets.Class, AllowMultiple = false, Inherited = false)]
public sealed class MxNodeAttribute : Attribute
{
    /// <summary>Initializes node metadata from the stable type id, display name and palette category.</summary>
    public MxNodeAttribute(string typeId, string displayName, string category)
    {
        NodeTypeId = typeId;
        DisplayName = displayName;
        Category = category;
    }

    /// <summary>Gets the unique stable node type identifier.</summary>
    public string NodeTypeId { get; }

    /// <summary>Gets the human-readable display name.</summary>
    public string DisplayName { get; }

    /// <summary>Gets the palette grouping category.</summary>
    public string Category { get; }

    /// <summary>Gets or sets the node implementation version included in cache keys (A-51).</summary>
    public int Version { get; set; } = 1;

    /// <summary>Gets or sets whether identical inputs always produce identical outputs (A-52).</summary>
    public bool Deterministic { get; set; } = true;

    /// <summary>Gets or sets whether the node performs external side effects and must not be cached.</summary>
    public bool SideEffects { get; set; }
}

/// <summary>
/// Declares a strongly typed node input port (AGENTS.md A-47). The order of attributes on a node class is the
/// declared port order. All values must be compile-time constants so the schema is generated without reflection.
/// </summary>
[AttributeUsage(AttributeTargets.Class, AllowMultiple = true, Inherited = false)]
public sealed class MxInputAttribute : Attribute
{
    /// <summary>Initializes an input port declaration from its name and port type.</summary>
    public MxInputAttribute(string name, string portType)
    {
        Name = name;
        PortType = portType;
    }

    /// <summary>Gets the input port name.</summary>
    public string Name { get; }

    /// <summary>Gets the port type identifier (see <see cref="PortTypes"/>).</summary>
    public string PortType { get; }

    /// <summary>Gets or sets whether the input may be omitted.</summary>
    public bool Optional { get; set; }

    /// <summary>Gets or sets the literal default value carried by the generated descriptor.</summary>
    public object? Default { get; set; }

    /// <summary>Gets or sets the literal value kind used by Worker coercion.</summary>
    public string? ValueKind { get; set; }

    /// <summary>Gets or sets the asset root for path-typed literals.</summary>
    public string? AssetRoot { get; set; }
}

/// <summary>Declares a strongly typed node output port (AGENTS.md A-47).</summary>
[AttributeUsage(AttributeTargets.Class, AllowMultiple = true, Inherited = false)]
public sealed class MxOutputAttribute : Attribute
{
    /// <summary>Initializes an output port declaration from its name and port type.</summary>
    public MxOutputAttribute(string name, string portType)
    {
        Name = name;
        PortType = portType;
    }

    /// <summary>Gets the output port name.</summary>
    public string Name { get; }

    /// <summary>Gets the port type identifier (see <see cref="PortTypes"/>).</summary>
    public string PortType { get; }

    /// <summary>Gets or sets whether the output may be omitted.</summary>
    public bool Optional { get; set; }
}

/// <summary>Declares a WebUI widget specification for a literal node input (AGENTS.md A-47).</summary>
[AttributeUsage(AttributeTargets.Class, AllowMultiple = true, Inherited = false)]
public sealed class MxWidgetAttribute : Attribute
{
    /// <summary>Initializes a widget declaration from the target input name and control type.</summary>
    public MxWidgetAttribute(string name, string controlType)
    {
        Name = name;
        ControlType = controlType;
    }

    /// <summary>Gets the input name bound to this widget.</summary>
    public string Name { get; }

    /// <summary>Gets the WebUI control type (e.g. <c>int</c>, <c>number</c>, <c>textarea</c>).</summary>
    public string ControlType { get; }

    /// <summary>Gets or sets the widget default value.</summary>
    public object? Default { get; set; }

    /// <summary>Gets or sets the inclusive minimum, or NaN when unbounded.</summary>
    public double Min { get; set; } = double.NaN;

    /// <summary>Gets or sets the inclusive maximum, or NaN when unbounded.</summary>
    public double Max { get; set; } = double.NaN;

    /// <summary>Gets or sets the numeric step, or NaN when unspecified.</summary>
    public double Step { get; set; } = double.NaN;
}
