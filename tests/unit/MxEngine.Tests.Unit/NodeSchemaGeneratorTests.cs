using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.Sdk.Generators;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Unit tests for the A-47 Roslyn incremental source generator <see cref="NodeSchemaGenerator"/>.
/// The generator is driven in-process through <see cref="CSharpGeneratorDriver"/> against an in-memory compilation
/// that references the real <c>MxEngine.Nodes.Sdk</c> assembly, so the emitted schema overrides and the strongly
/// typed input binding struct are validated (and compiled) without touching disk or GPU resources.
/// </summary>
public sealed class NodeSchemaGeneratorTests
{
    private const string SampleNodeSource = """
        using System;
        using System.Collections.Generic;
        using MxEngine.Nodes.Sdk;

        namespace GeneratorProbe.Nodes;

        [MxNode("test.sample", "Sample Node", "Tests", Version = 2, Deterministic = false, SideEffects = true)]
        [MxInput("checkpoint_path", PortTypes.Text, Default = "", AssetRoot = "checkpoints")]
        [MxInput("steps", PortTypes.WholeNumber, Default = 5)]
        [MxInput("cfg", PortTypes.Text, Optional = true, Default = "", ValueKind = "multiline")]
        [MxInput("image", PortTypes.Image)]
        [MxInput("latent", PortTypes.Latent, Optional = true)]
        [MxOutput("latent_out", PortTypes.Latent, Optional = true)]
        [MxOutput("image_out", PortTypes.Image)]
        [MxWidget("steps", "int", Default = 5, Min = 1.0, Max = 50.0, Step = 2.0)]
        [MxWidget("cfg", "textarea", Default = "")]
        public sealed partial class SampleNode : NodeBase
        {
            protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
                new Dictionary<string, object?>(StringComparer.Ordinal);
        }
        """;

    private const string MinimalNodeSource = """
        using System;
        using System.Collections.Generic;
        using MxEngine.Nodes.Sdk;

        namespace GeneratorProbe.Nodes;

        [MxNode("test.minimal", "Minimal Node", "Tests")]
        [MxInput("value", PortTypes.WholeNumber)]
        [MxInput("flag", PortTypes.Boolean)]
        [MxInput("mask", PortTypes.Mask)]
        [MxInput("mystery", "BBOXES")]
        [MxOutput("value", PortTypes.WholeNumber)]
        public sealed partial class MinimalNode : NodeBase
        {
            protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
                new Dictionary<string, object?>(StringComparer.Ordinal);
        }
        """;

    private const string NonPartialNodeSource = """
        using System;
        using System.Collections.Generic;
        using MxEngine.Nodes.Sdk;

        namespace GeneratorProbe.Nodes;

        [MxNode("test.not_partial", "Not Partial", "Tests")]
        [MxInput("value", PortTypes.WholeNumber)]
        public sealed class NotPartialNode : NodeBase
        {
            public override string TypeId => "test.not_partial";
            public override string DisplayName => "Not Partial";
            public override string Category => "Tests";
            public override IReadOnlyList<PortDescriptor> Inputs => Array.Empty<PortDescriptor>();
            public override IReadOnlyList<PortDescriptor> Outputs => Array.Empty<PortDescriptor>();
            protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
                new Dictionary<string, object?>(StringComparer.Ordinal);
        }
        """;

    private const string GenericNodeSource = """
        using MxEngine.Nodes.Sdk;

        namespace GeneratorProbe.Nodes;

        [MxNode("test.generic", "Generic Node", "Tests")]
        public abstract partial class GenericNode<T> : NodeBase
        {
        }
        """;

    private static readonly CSharpParseOptions s_parseOptions = new(LanguageVersion.CSharp12);

    private static readonly MetadataReference[] s_references = CreateReferences();

    [Fact]
    public void Generator_ValidNode_EmitsSchemaOverridesWidgetsAndTypedInputBinding()
    {
        CSharpCompilation compilation = CreateCompilation(SampleNodeSource);

        GeneratorDriverRunResult runResult = RunGenerator(compilation);
        Assert.Empty(runResult.Diagnostics);

        GeneratorRunResult generatorResult = Assert.Single(runResult.Results);
        Assert.Empty(generatorResult.Diagnostics);

        GeneratedSourceResult generated = Assert.Single(generatorResult.GeneratedSources);
        Assert.Equal("GeneratorProbe.Nodes.SampleNode.g.cs", generated.HintName);

        string text = generated.SourceText.ToString();
        Assert.Contains("namespace GeneratorProbe.Nodes", text, StringComparison.Ordinal);
        Assert.Contains("public sealed partial class SampleNode", text, StringComparison.Ordinal);
        Assert.Contains("public override string TypeId => \"test.sample\";", text, StringComparison.Ordinal);
        Assert.Contains("public override string DisplayName => \"Sample Node\";", text, StringComparison.Ordinal);
        Assert.Contains("public override string Category => \"Tests\";", text, StringComparison.Ordinal);
        Assert.Contains("public override int Version => 2;", text, StringComparison.Ordinal);
        Assert.Contains("public override bool IsDeterministic => false;", text, StringComparison.Ordinal);
        Assert.Contains("public override bool HasSideEffects => true;", text, StringComparison.Ordinal);
        Assert.Contains(
            "public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.PortDescriptor> Inputs => s_mxInputs;",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.PortDescriptor> Outputs => s_mxOutputs;",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public override global::System.Collections.Generic.IReadOnlyList<global::MxEngine.Nodes.Sdk.NodeWidgetSpec> Widgets => s_mxWidgets;",
            text,
            StringComparison.Ordinal);

        // Input descriptors preserve declaration order and carry default, optionality, ValueKind and AssetRoot.
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"checkpoint_path\", \"STRING\", false, \"\", null, \"checkpoints\")",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"steps\", \"INT\", false, 5, null, null)",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"cfg\", \"STRING\", true, \"\", \"multiline\", null)",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"image\", \"IMAGE\", false, null, null, null)",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"latent\", \"LATENT\", true, null, null, null)",
            text,
            StringComparison.Ordinal);

        // Output descriptors never carry a default, ValueKind or AssetRoot.
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"latent_out\", \"LATENT\", true, null, null, null)",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.PortDescriptor(\"image_out\", \"IMAGE\", false, null, null, null)",
            text,
            StringComparison.Ordinal);

        // Widget descriptors emit defaults plus invariant numeric bounds, and null for unbounded values.
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.NodeWidgetSpec(\"steps\", \"int\", 5, 1, 50, 2)",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "new global::MxEngine.Nodes.Sdk.NodeWidgetSpec(\"cfg\", \"textarea\", \"\", null, null, null)",
            text,
            StringComparison.Ordinal);

        // Strongly typed input binding stub: pascal-cased accessors, required GetInput<T> and optional TryGetInput<T>.
        Assert.Contains("public readonly struct SampleNodeInputs", text, StringComparison.Ordinal);
        Assert.Contains(
            "public static SampleNodeInputs Bind(global::MxEngine.Nodes.Sdk.NodeExecutionContext context) => new(context);",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public string CheckpointPath => _context.GetInput<string>(\"checkpoint_path\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public long Steps => _context.GetInput<long>(\"steps\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public string Cfg => _context.TryGetInput<string>(\"cfg\", out string value) ? value : default!;",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public global::MxEngine.Nodes.Sdk.ImagePayload Image => _context.GetInput<global::MxEngine.Nodes.Sdk.ImagePayload>(\"image\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public global::MxEngine.Nodes.Sdk.LatentPayload Latent => _context.TryGetInput<global::MxEngine.Nodes.Sdk.LatentPayload>(\"latent\", out global::MxEngine.Nodes.Sdk.LatentPayload value) ? value : default!;",
            text,
            StringComparison.Ordinal);

        AssertGeneratedCodeCompiles(compilation, runResult);
    }

    [Fact]
    public void Generator_NodeWithDefaultMetadata_OmitsVersionDeterminismSideEffectsAndWidgets()
    {
        CSharpCompilation compilation = CreateCompilation(MinimalNodeSource);

        GeneratorDriverRunResult runResult = RunGenerator(compilation);
        Assert.Empty(runResult.Diagnostics);

        GeneratedSourceResult generated = Assert.Single(Assert.Single(runResult.Results).GeneratedSources);
        Assert.Equal("GeneratorProbe.Nodes.MinimalNode.g.cs", generated.HintName);

        string text = generated.SourceText.ToString();
        Assert.Contains("public override string TypeId => \"test.minimal\";", text, StringComparison.Ordinal);
        Assert.Contains("public override string DisplayName => \"Minimal Node\";", text, StringComparison.Ordinal);
        Assert.Contains("public override string Category => \"Tests\";", text, StringComparison.Ordinal);

        // Default metadata (Version=1, Deterministic=true, SideEffects=false) and absent widgets emit no override.
        Assert.DoesNotContain("override int Version", text, StringComparison.Ordinal);
        Assert.DoesNotContain("IsDeterministic", text, StringComparison.Ordinal);
        Assert.DoesNotContain("HasSideEffects", text, StringComparison.Ordinal);
        Assert.DoesNotContain("s_mxWidgets", text, StringComparison.Ordinal);
        Assert.DoesNotContain("NodeWidgetSpec", text, StringComparison.Ordinal);

        // Remaining CLR type mappings plus the unknown-port-type fallback to object.
        Assert.Contains(
            "public long Value => _context.GetInput<long>(\"value\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public bool Flag => _context.GetInput<bool>(\"flag\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public float[] Mask => _context.GetInput<float[]>(\"mask\");",
            text,
            StringComparison.Ordinal);
        Assert.Contains(
            "public object Mystery => _context.GetInput<object>(\"mystery\");",
            text,
            StringComparison.Ordinal);

        AssertGeneratedCodeCompiles(compilation, runResult);
    }

    [Fact]
    public void Generator_NonPartialNode_ReportsMXGEN001AndEmitsNoSource()
    {
        CSharpCompilation compilation = CreateCompilation(NonPartialNodeSource);

        GeneratorDriverRunResult runResult = RunGenerator(compilation);
        GeneratorRunResult generatorResult = Assert.Single(runResult.Results);

        Diagnostic diagnostic = Assert.Single(generatorResult.Diagnostics, d => d.Id == "MXGEN001");
        Assert.Equal(DiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Contains("NotPartialNode", diagnostic.GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);

        Assert.Empty(generatorResult.GeneratedSources);
        Assert.Empty(runResult.GeneratedTrees);
    }

    [Fact]
    public void Generator_GenericNode_IsIgnoredWithoutDiagnostics()
    {
        CSharpCompilation compilation = CreateCompilation(GenericNodeSource);
        Assert.Empty(compilation.GetDiagnostics().Where(static d => d.Severity == DiagnosticSeverity.Error));

        GeneratorDriverRunResult runResult = RunGenerator(compilation);
        Assert.Empty(runResult.Diagnostics);

        GeneratorRunResult generatorResult = Assert.Single(runResult.Results);
        Assert.Empty(generatorResult.Diagnostics);
        Assert.Empty(generatorResult.GeneratedSources);
        Assert.Empty(runResult.GeneratedTrees);
    }

    [Fact]
    public void Generator_RepeatedRunsOnSameCompilation_ProduceIdenticalOutput()
    {
        CSharpCompilation compilation = CreateCompilation(SampleNodeSource);

        GeneratedSourceResult first = Assert.Single(Assert.Single(RunGenerator(compilation).Results).GeneratedSources);
        GeneratedSourceResult second = Assert.Single(Assert.Single(RunGenerator(compilation).Results).GeneratedSources);

        Assert.Equal(first.HintName, second.HintName);
        Assert.Equal(first.SourceText.ToString(), second.SourceText.ToString());
        Assert.Equal(first.SourceText.Length, second.SourceText.Length);
    }

    private static CSharpCompilation CreateCompilation(string source)
    {
        SyntaxTree tree = CSharpSyntaxTree.ParseText(source, s_parseOptions);
        return CSharpCompilation.Create(
            "MxEngine.GeneratorProbe",
            new[] { tree },
            s_references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
    }

    private static GeneratorDriverRunResult RunGenerator(CSharpCompilation compilation)
    {
        ISourceGenerator generator = new NodeSchemaGenerator().AsSourceGenerator();
        return CSharpGeneratorDriver.Create(
                new ISourceGenerator[] { generator },
                parseOptions: s_parseOptions)
            .RunGenerators(compilation)
            .GetRunResult();
    }

    private static void AssertGeneratedCodeCompiles(CSharpCompilation compilation, GeneratorDriverRunResult runResult)
    {
        // The attribute-only declaration is intentionally incomplete until the generated partial adds the
        // NodeBase overrides, so the combined compilation is the one that must be error-free.
        Diagnostic[] generatedErrors = compilation
            .AddSyntaxTrees(runResult.GeneratedTrees)
            .GetDiagnostics()
            .Where(static d => d.Severity == DiagnosticSeverity.Error)
            .ToArray();
        Assert.Empty(generatedErrors);
    }

    private static MetadataReference[] CreateReferences()
    {
        var references = new List<MetadataReference>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string runtimeDirectory = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
        string tpa = AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") as string
            ?? throw new InvalidOperationException("TRUSTED_PLATFORM_ASSEMBLIES is unavailable in the test host.");

        foreach (string path in tpa.Split(Path.PathSeparator))
        {
            if (path.Length == 0 ||
                !string.Equals(Path.GetDirectoryName(path), runtimeDirectory, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (seen.Add(path))
            {
                references.Add(MetadataReference.CreateFromFile(path));
            }
        }

        string sdkAssemblyPath = typeof(NodeBase).Assembly.Location;
        if (seen.Add(sdkAssemblyPath))
        {
            references.Add(MetadataReference.CreateFromFile(sdkAssemblyPath));
        }

        return references.ToArray();
    }
}
