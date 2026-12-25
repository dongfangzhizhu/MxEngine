// Generated source text only interpolates pre-formatted literals and integers; culture does not affect correctness.
#pragma warning disable CA1305

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;

namespace MxEngine.Nodes.Sdk.Generators;

/// <summary>
/// Incremental source generator implementing AGENTS.md A-47: node ports are declared with C# attributes and the
/// generator emits the schema overrides (TypeId/Inputs/Outputs/Widgets) plus strongly typed input binding stubs.
/// No runtime reflection is involved in schema discovery.
/// </summary>
[Generator(LanguageNames.CSharp)]
public sealed class NodeSchemaGenerator : IIncrementalGenerator
{
    private const string MxNodeAttributeName = "MxEngine.Nodes.Sdk.MxNodeAttribute";
    private const string MxInputAttributeName = "MxEngine.Nodes.Sdk.MxInputAttribute";
    private const string MxOutputAttributeName = "MxEngine.Nodes.Sdk.MxOutputAttribute";
    private const string MxWidgetAttributeName = "MxEngine.Nodes.Sdk.MxWidgetAttribute";

    private static readonly DiagnosticDescriptor MissingPartialDescriptor = new(
        id: "MXGEN001",
        title: "Node class must be partial",
        messageFormat: "Node class '{0}' annotated with [MxNode] must be declared 'partial' and non-generic",
        category: "MxEngine.Generators",
        defaultSeverity: DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    /// <inheritdoc />
    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        IncrementalValuesProvider<NodeModel> nodes = context.SyntaxProvider
            .ForAttributeWithMetadataName(
                MxNodeAttributeName,
                static (node, _) => node is ClassDeclarationSyntax,
                static (ctx, ct) => Extract(ctx, ct))
            .Where(static m => m is not null)
            .Select(static (m, _) => m!);

        context.RegisterSourceOutput(nodes, static (spc, model) => Emit(spc, model));
    }

    private static NodeModel? Extract(GeneratorAttributeSyntaxContext ctx, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (ctx.TargetSymbol is not INamedTypeSymbol symbol || symbol.TypeParameters.Length > 0)
        {
            return null;
        }

        ClassDeclarationSyntax? syntax = ctx.TargetNode as ClassDeclarationSyntax;
        bool isPartial = syntax is not null && syntax.Modifiers.Any(SyntaxKind.PartialKeyword);
        List<AttributeData> ordered = symbol.GetAttributes()
            .OrderBy(static a => a.ApplicationSyntaxReference?.Span.Start ?? int.MaxValue)
            .ToList();

        AttributeData? nodeAttr = ordered.FirstOrDefault(a => IsAttribute(a, MxNodeAttributeName));
        if (nodeAttr is null || nodeAttr.ConstructorArguments.Length != 3)
        {
            return null;
        }

        string? ns = symbol.ContainingNamespace is { IsGlobalNamespace: false }
            ? symbol.ContainingNamespace.ToDisplayString()
            : null;
        string className = symbol.Name;
        string accessibility = AccessibilityText(symbol.DeclaredAccessibility);
        string modifiers = $"{accessibility} {(symbol.IsSealed ? "sealed " : symbol.IsAbstract ? "abstract " : string.Empty)}partial";
        string? invalidReason = isPartial ? null : className;

        var inputs = new List<PortModel>();
        var outputs = new List<PortModel>();
        var widgets = new List<WidgetModel>();

        foreach (AttributeData attr in ordered)
        {
            string? attrName = attr.AttributeClass?.ToDisplayString();
            if (attrName == MxInputAttributeName && attr.ConstructorArguments.Length == 2)
            {
                inputs.Add(new PortModel(
                    Name: ConstantText(attr.ConstructorArguments[0]),
                    PortType: ConstantText(attr.ConstructorArguments[1]),
                    Optional: BoolArg(attr, "Optional"),
                    DefaultExpr: EmitConstant(NamedArg(attr, "Default")),
                    ValueKind: StringArgOrNull(attr, "ValueKind"),
                    AssetRoot: StringArgOrNull(attr, "AssetRoot")));
            }
            else if (attrName == MxOutputAttributeName && attr.ConstructorArguments.Length == 2)
            {
                outputs.Add(new PortModel(
                    Name: ConstantText(attr.ConstructorArguments[0]),
                    PortType: ConstantText(attr.ConstructorArguments[1]),
                    Optional: BoolArg(attr, "Optional"),
                    DefaultExpr: "null",
                    ValueKind: null,
                    AssetRoot: null));
            }
            else if (attrName == MxWidgetAttributeName && attr.ConstructorArguments.Length == 2)
            {
                widgets.Add(new WidgetModel(
                    Name: ConstantText(attr.ConstructorArguments[0]),
                    ControlType: ConstantText(attr.ConstructorArguments[1]),
                    DefaultExpr: EmitConstant(NamedArg(attr, "Default")),
                    MinExpr: EmitOptionalDouble(NamedArg(attr, "Min")),
                    MaxExpr: EmitOptionalDouble(NamedArg(attr, "Max")),
                    StepExpr: EmitOptionalDouble(NamedArg(attr, "Step"))));
            }
        }

        return new NodeModel(
            Namespace: ns,
            ClassName: className,
            Modifiers: modifiers,
            InvalidReason: invalidReason,
            TypeId: ConstantText(nodeAttr.ConstructorArguments[0]),
            DisplayName: ConstantText(nodeAttr.ConstructorArguments[1]),
            Category: ConstantText(nodeAttr.ConstructorArguments[2]),
            Version: IntArg(nodeAttr, "Version", 1),
            Deterministic: BoolArg(nodeAttr, "Deterministic", true),
            SideEffects: BoolArg(nodeAttr, "SideEffects", false),
            Inputs: inputs,
            Outputs: outputs,
            Widgets: widgets);
    }

    private static void Emit(SourceProductionContext spc, NodeModel model)
    {
        if (model.InvalidReason is not null)
        {
            spc.ReportDiagnostic(Diagnostic.Create(MissingPartialDescriptor, Location.None, model.InvalidReason));
            return;
        }

        var sb = new StringBuilder();
        sb.AppendLine("// <auto-generated />");
        sb.AppendLine("#nullable enable");
        sb.AppendLine("#pragma warning disable CS1591");
        int indent = 0;
        if (model.Namespace is not null)
        {
            sb.AppendLine($"namespace {model.Namespace}");
            sb.AppendLine("{");
            indent = 1;
        }

        string pad = new(' ', indent * 4);
        string pad2 = new(' ', (indent + 1) * 4);
        string pad3 = new(' ', (indent + 2) * 4);
        string pad4 = new(' ', (indent + 3) * 4);

        sb.AppendLine($"{pad}{model.Modifiers} class {model.ClassName}");
        sb.AppendLine($"{pad}{{");
        sb.AppendLine($"{pad2}private static readonly global::MxEngine.Nodes.Sdk.PortDescriptor[] s_mxInputs = new global::MxEngine.Nodes.Sdk.PortDescriptor[]");
        sb.AppendLine($"{pad2}{{");
        foreach (PortModel p in model.Inputs)
        {
            sb.AppendLine($"{pad3}{EmitInputDescriptor(p)},");
        }
        sb.AppendLine($"{pad2}}};");
        sb.AppendLine($"{pad2}private static readonly global::MxEngine.Nodes.Sdk.PortDescriptor[] s_mxOutputs = new global::MxEngine.Nodes.Sdk.PortDescriptor[]");
        sb.AppendLine($"{pad2}{{");
        foreach (PortModel p in model.Outputs)
        {
            sb.AppendLine($"{pad3}{EmitOutputDescriptor(p)},");
        }
        sb.AppendLine($"{pad2}}};");
        if (model.Widgets.Count > 0)
        {
            sb.AppendLine($"{pad2}private static readonly global::MxEngine.Nodes.Sdk.NodeWidgetSpec[] s_mxWidgets = new global::MxEngine.Nodes.Sdk.NodeWidgetSpec[]");
            sb.AppendLine($"{pad2}{{");
            foreach (WidgetModel w in model.Widgets)
            {
                sb.AppendLine($"{pad3}{EmitWidget(w)},");
            }
            sb.AppendLine($"{pad2}}};");
        }
        sb.AppendLine();
        sb.AppendLine($"{pad2}/// <inheritdoc />");
        sb.AppendLine($"{pad2}public override string TypeId => {Literal(model.TypeId)};");
        sb.AppendLine($"{pad2}/// <inheritdoc />");
        sb.AppendLine($"{pad2}public override string DisplayName => {Literal(model.DisplayName)};");
        sb.AppendLine($"{pad2}/// <inheritdoc />");
        sb.AppendLine($"{pad2}public override string Category => {Literal(model.Category)};");
        if (model.Version != 1)
        {
            sb.AppendLine($"{pad2}/// <inheritdoc />");
            sb.AppendLine($"{pad2}public override int Version => {model.Version.ToString(CultureInfo.InvariantCulture)};");
        }
        if (!model.Deterministic)
        {
            sb.AppendLine($"{pad2}/// <inheritdoc />");
            sb.AppendLine($"{pad2}public override bool IsDeterministic => false;");
        }
        if (model.SideEffects)
        {
            sb.AppendLine($"{pad2}/// <inheritdoc />");
            sb.AppendLine($"{pad2}public override bool HasSideEffects => true;");
        }
        sb.AppendLine($"{pad2}/// <inheritdoc />");
        sb.AppendLine($"{pad2}public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.PortDescriptor> Inputs => s_mxInputs;");
        sb.AppendLine($"{pad2}/// <inheritdoc />");
        sb.AppendLine($"{pad2}public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.PortDescriptor> Outputs => s_mxOutputs;");
        if (model.Widgets.Count > 0)
        {
            sb.AppendLine($"{pad2}/// <inheritdoc />");
            sb.AppendLine($"{pad2}public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.NodeWidgetSpec> Widgets => s_mxWidgets;");
        }
        sb.AppendLine($"{pad}}}");
        sb.AppendLine();

        // A-47 typed input binding stub.
        string stubName = $"{model.ClassName}Inputs";
        sb.AppendLine($"{pad}/// <summary>Strongly typed input binding stub generated for <see cref=\"{model.ClassName}\"/> (AGENTS.md A-47).</summary>");
        sb.AppendLine($"{pad}public readonly struct {stubName}");
        sb.AppendLine($"{pad}{{");
        sb.AppendLine($"{pad2}private readonly global::MxEngine.Nodes.Sdk.NodeExecutionContext _context;");
        sb.AppendLine($"{pad2}private {stubName}(global::MxEngine.Nodes.Sdk.NodeExecutionContext context) => _context = context;");
        sb.AppendLine($"{pad2}/// <summary>Binds a node execution context to the generated typed accessors.</summary>");
        sb.AppendLine($"{pad2}public static {stubName} Bind(global::MxEngine.Nodes.Sdk.NodeExecutionContext context) => new(context);");
        foreach (PortModel p in model.Inputs)
        {
            string clrType = MapClrType(p.PortType);
            string propName = PropertyName(p.Name);
            string getter = p.Optional
                ? $"_context.TryGetInput<{clrType}>({Literal(p.Name)}, out {clrType} value) ? value : default!"
                : $"_context.GetInput<{clrType}>({Literal(p.Name)})";
            sb.AppendLine($"{pad2}/// <summary>Reads input port <c>{p.Name}</c>.</summary>");
            sb.AppendLine($"{pad2}public {clrType} {propName} => {getter};");
        }
        sb.AppendLine($"{pad}}}");
        if (model.Namespace is not null)
        {
            sb.AppendLine("}");
        }

        spc.AddSource($"{SanitizeHint(model.Namespace, model.ClassName)}.g.cs", SourceText.From(sb.ToString(), Encoding.UTF8));
    }

    private static string EmitInputDescriptor(PortModel p) =>
        $"new global::MxEngine.Nodes.Sdk.PortDescriptor({Literal(p.Name)}, {Literal(p.PortType)}, {(p.Optional ? "true" : "false")}, {p.DefaultExpr}, " +
        $"{(p.ValueKind is null ? "null" : Literal(p.ValueKind))}, {(p.AssetRoot is null ? "null" : Literal(p.AssetRoot))})";

    private static string EmitOutputDescriptor(PortModel p) =>
        $"new global::MxEngine.Nodes.Sdk.PortDescriptor({Literal(p.Name)}, {Literal(p.PortType)}, {(p.Optional ? "true" : "false")}, " +
        "null, null, null)";

    private static string EmitWidget(WidgetModel w) =>
        $"new global::MxEngine.Nodes.Sdk.NodeWidgetSpec({Literal(w.Name)}, {Literal(w.ControlType)}, {w.DefaultExpr}, {w.MinExpr}, {w.MaxExpr}, {w.StepExpr})";

    private static string EmitOptionalDouble(TypedConstant? value)
    {
        if (value is null || value.Value.Value is null)
        {
            return "null";
        }
        double d = Convert.ToDouble(value.Value.Value, CultureInfo.InvariantCulture);
        return double.IsNaN(d) ? "null" : d.ToString("R", CultureInfo.InvariantCulture);
    }

    private static string MapClrType(string portType) => portType switch
    {
        "IMAGE" => "global::MxEngine.Nodes.Sdk.ImagePayload",
        "LATENT" => "global::MxEngine.Nodes.Sdk.LatentPayload",
        "MASK" => "float[]",
        "CONDITIONING" => "global::MxEngine.Nodes.Sdk.ConditioningPayload",
        "MODEL" => "global::MxEngine.Nodes.Sdk.IModelHandle",
        "TEXT_ENCODER" => "global::MxEngine.Nodes.Sdk.ITextEncoderHandle",
        "VAE" => "global::MxEngine.Nodes.Sdk.IVaeHandle",
        "STRING" => "string",
        "INT" => "long",
        "FLOAT" => "float",
        "BOOL" => "bool",
        "AUDIO" => "global::MxEngine.Nodes.Sdk.AudioPayload",
        "AUDIO_COND" => "global::MxEngine.Nodes.Sdk.AudioConditioningPayload",
        "VIDEO" => "global::MxEngine.Nodes.Sdk.VideoPayload",
        "SIGMAS" => "global::MxEngine.Nodes.Sdk.SigmasPayload",
        _ => "object",
    };

    private static string PropertyName(string portName)
    {
        var sb = new StringBuilder();
        bool upper = true;
        foreach (char c in portName)
        {
            if (c is '_' or '-')
            {
                upper = true;
                continue;
            }
            if (!char.IsLetterOrDigit(c))
            {
                continue;
            }
            sb.Append(upper ? char.ToUpperInvariant(c) : c);
            upper = false;
        }
        if (sb.Length == 0 || char.IsDigit(sb[0]))
        {
            sb.Insert(0, "Port");
        }
        return sb.ToString();
    }

    private static string SanitizeHint(string? ns, string className) =>
        ns is null ? className : $"{ns}.{className}";

    private static string AccessibilityText(Accessibility accessibility) => accessibility switch
    {
        Accessibility.Public => "public",
        Accessibility.Internal => "internal",
        Accessibility.Protected => "protected",
        Accessibility.Private => "private",
        Accessibility.ProtectedOrInternal => "protected internal",
        Accessibility.ProtectedAndInternal => "private protected",
        _ => "internal",
    };

    private static bool IsAttribute(AttributeData attr, string fullName) =>
        attr.AttributeClass?.ToDisplayString() == fullName;

    private static TypedConstant? NamedArg(AttributeData attr, string name)
    {
        foreach (KeyValuePair<string, TypedConstant> kv in attr.NamedArguments)
        {
            if (kv.Key == name)
            {
                return kv.Value;
            }
        }
        return null;
    }

    private static bool BoolArg(AttributeData attr, string name, bool fallback = false)
    {
        TypedConstant? v = NamedArg(attr, name);
        return v is TypedConstant { Value: bool b } ? b : fallback;
    }

    private static int IntArg(AttributeData attr, string name, int fallback)
    {
        TypedConstant? v = NamedArg(attr, name);
        return v is TypedConstant { Value: int i } ? i : fallback;
    }

    private static string? StringArgOrNull(AttributeData attr, string name)
    {
        TypedConstant? v = NamedArg(attr, name);
        return v is TypedConstant { Value: string s } ? s : null;
    }

    private static string ConstantText(TypedConstant value) =>
        value.Value?.ToString() ?? string.Empty;

    private static string Literal(string value) => SymbolDisplay.FormatLiteral(value, quote: true);

    private static string EmitConstant(TypedConstant? constant)
    {
        if (constant is null)
        {
            return "null";
        }
        TypedConstant c = constant.Value;
        if (c.Kind == TypedConstantKind.Error || c.IsNull)
        {
            return "null";
        }
        if (c.Kind == TypedConstantKind.Enum)
        {
            string typeName = c.Type?.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat) ?? "int";
            return $"{typeName}.{c.Value}";
        }
        if (c.Kind == TypedConstantKind.Type)
        {
            return c.Value is ITypeSymbol ts
                ? $"typeof({ts.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)})"
                : "null";
        }
        return c.Value switch
        {
            null => "null",
            string s => Literal(s),
            bool b => b ? "true" : "false",
            int i => i.ToString(CultureInfo.InvariantCulture),
            long l => l.ToString(CultureInfo.InvariantCulture) + "L",
            float f => f.ToString("R", CultureInfo.InvariantCulture) + "f",
            double d => d.ToString("R", CultureInfo.InvariantCulture) + "d",
            char ch => SymbolDisplay.FormatLiteral(ch, quote: true),
            byte by => by.ToString(CultureInfo.InvariantCulture),
            short sh => sh.ToString(CultureInfo.InvariantCulture),
            uint ui => ui.ToString(CultureInfo.InvariantCulture) + "u",
            ulong ul => ul.ToString(CultureInfo.InvariantCulture) + "UL",
            ushort us => us.ToString(CultureInfo.InvariantCulture),
            _ => Literal(c.Value.ToString() ?? string.Empty),
        };
    }

    private sealed record PortModel(
        string Name,
        string PortType,
        bool Optional,
        string DefaultExpr,
        string? ValueKind,
        string? AssetRoot);

    private sealed record WidgetModel(
        string Name,
        string ControlType,
        string DefaultExpr,
        string MinExpr,
        string MaxExpr,
        string StepExpr);

    private sealed record NodeModel(
        string? Namespace,
        string ClassName,
        string Modifiers,
        string? InvalidReason,
        string TypeId,
        string DisplayName,
        string Category,
        int Version,
        bool Deterministic,
        bool SideEffects,
        List<PortModel> Inputs,
        List<PortModel> Outputs,
        List<WidgetModel> Widgets);
}
