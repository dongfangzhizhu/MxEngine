using System.Reflection;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P2-1: port-type validation of the 3-argument
/// <c>ComfyCompatProtocolTranslator.TranslateComfyPromptDag(JsonObject, IReadOnlyDictionary&lt;string, string&gt;?, IReadOnlyDictionary&lt;string, NodeDescriptor&gt;?)</c>
/// overload against a <see cref="NodeDescriptor"/> catalog. CPU-only deterministic tests.
/// The standalone ComfyCompat assembly is loaded by reflection because the unit test project does not
/// reference it as a project dependency (same pattern as <c>AuditP0P1GatesTests</c>).
/// </summary>
public sealed class ComfyCompatCatalogPortTests
{
    private static readonly MethodInfo TranslateDagMethod = LoadTranslateDagMethod();

    [Fact]
    public void ValidCatalog_MatchingAndCompatiblePorts_ReturnsValidatedTopoOrderAndAllEdges()
    {
        var aliases = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["ComfyImageSource"] = "ImageSource",
        };

        // Declaration order is intentionally not node-id sorted; Kahn tie-breaking must follow declaration order.
        JsonObject prompt = Prompt("""
        {
          "3": { "class_type": "UpperImageSink", "inputs": { "images": ["1", 0] } },
          "2": { "class_type": "LowerImageSink", "inputs": { "images": ["1", 0] } },
          "1": { "class_type": "ComfyImageSource", "inputs": { "width": 512 } },
          "7": { "class_type": "WildcardOutputSource", "inputs": {} },
          "4": { "class_type": "WildcardInputSink", "inputs": { "anything": ["1", 1] } },
          "5": { "class_type": "MultiInputSink", "inputs": { "a": ["1", 0], "b": ["1", 1] } },
          "6": { "class_type": "LowerImageSink", "inputs": { "images": ["7", 0] } }
        }
        """);

        JsonObject result = Translate(prompt, aliases, BuildCatalog());

        Assert.True(result["topological_order_validated"]?.GetValue<bool>());
        JsonArray nodes = result["nodes"]!.AsArray();
        Assert.Equal(7, nodes.Count);
        Assert.Equal(["1", "3", "2", "7", "4", "5", "6"], nodes.Select(n => n!["id"]!.GetValue<string>()).ToArray());
        Assert.Equal("ImageSource", nodes[0]!["type_id"]!.GetValue<string>());
        Assert.Equal(512, nodes[0]!["inputs"]!["width"]!.GetValue<int>());

        // Every declared link is preserved, including two output ports from the same source node.
        JsonArray edges = result["edges"]!.AsArray();
        Assert.Equal(6, edges.Count);
        JsonObject[] fromOneToFive = edges
            .Where(e => e!["from_node"]!.GetValue<string>() == "1" && e["to_node"]!.GetValue<string>() == "5")
            .Select(e => (JsonObject)e!)
            .ToArray();
        Assert.Equal(2, fromOneToFive.Length);
        Assert.Equal([0, 1], fromOneToFive.Select(e => e["from_port_index"]!.GetValue<int>()).OrderBy(p => p).ToArray());
        Assert.Equal(["a", "b"], fromOneToFive.Select(e => e["to_port"]!.GetValue<string>()).OrderBy(p => p).ToArray());
        Assert.Contains(edges, e => e!["from_node"]!.GetValue<string>() == "1" &&
                                    e["to_node"]!.GetValue<string>() == "2" &&
                                    e["to_port"]!.GetValue<string>() == "images");
        Assert.Contains(edges, e => e!["from_node"]!.GetValue<string>() == "7" &&
                                    e["to_node"]!.GetValue<string>() == "6");
    }

    [Theory]
    [InlineData(3)]
    [InlineData(9)]
    public void FromPortIndexBeyondSourceOutputs_ThrowsInvalidDataException(int fromPort)
    {
        JsonObject prompt = Prompt($$"""
        {
          "1": { "class_type": "ImageSource", "inputs": {} },
          "2": { "class_type": "UpperImageSink", "inputs": { "images": ["1", {{fromPort}}] } }
        }
        """);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(prompt, null, BuildCatalog()));
        Assert.Contains("exceeds output count", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'1'", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"port {fromPort}", ex.Message, StringComparison.Ordinal);
        Assert.Contains("count 3", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void IncompatiblePortTypes_ThrowsInvalidDataException_WithPortTypeMismatch()
    {
        // IMAGE -> MASK
        JsonObject imageToMask = Prompt("""
        {
          "1": { "class_type": "ImageSource", "inputs": {} },
          "2": { "class_type": "MaskSink", "inputs": { "mask": ["1", 0] } }
        }
        """);
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(imageToMask, null, BuildCatalog()));
        Assert.Contains("port type mismatch", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'1'[0] (IMAGE)", ex.Message, StringComparison.Ordinal);
        Assert.Contains("'2'.mask (MASK)", ex.Message, StringComparison.Ordinal);

        // MASK (output port 1) -> image (lowercase declaration)
        JsonObject maskToImage = Prompt("""
        {
          "1": { "class_type": "ImageSource", "inputs": {} },
          "2": { "class_type": "LowerImageSink", "inputs": { "images": ["1", 1] } }
        }
        """);
        InvalidDataException ex2 = Assert.Throws<InvalidDataException>(() => Translate(maskToImage, null, BuildCatalog()));
        Assert.Contains("port type mismatch", ex2.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'1'[1] (MASK)", ex2.Message, StringComparison.Ordinal);
        Assert.Contains("'2'.images (image)", ex2.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void SelfLoopWithCompatibleCatalog_ThrowsDependencyCycle()
    {
        JsonObject prompt = Prompt("""
        { "1": { "class_type": "ImagePassthrough", "inputs": { "images": ["1", 0] } } }
        """);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(prompt, null, BuildCatalog()));
        Assert.Contains("cycle", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void MissingCatalogEntries_SilentlySkipPortTypeValidation()
    {
        IReadOnlyDictionary<string, NodeDescriptor> catalog = BuildCatalog();
        JsonObject imageToMask = Prompt("""
        {
          "1": { "class_type": "ImageSource", "inputs": {} },
          "2": { "class_type": "MaskSink", "inputs": { "mask": ["1", 0] } }
        }
        """);

        // (a) Empty catalog: no descriptors -> no validation, no failure.
        JsonObject emptyCatalogResult = Translate(imageToMask, null, new Dictionary<string, NodeDescriptor>());
        Assert.True(emptyCatalogResult["topological_order_validated"]?.GetValue<bool>());
        Assert.Single(emptyCatalogResult["edges"]!.AsArray());

        // (b) Source type absent from catalog -> validation silently skipped.
        var sinkOnly = new Dictionary<string, NodeDescriptor>(StringComparer.Ordinal) { ["MaskSink"] = catalog["MaskSink"] };
        JsonObject sinkOnlyResult = Translate(imageToMask, null, sinkOnly);
        Assert.True(sinkOnlyResult["topological_order_validated"]?.GetValue<bool>());

        // (c) Target type absent from catalog -> validation silently skipped.
        var sourceOnly = new Dictionary<string, NodeDescriptor>(StringComparer.Ordinal) { ["ImageSource"] = catalog["ImageSource"] };
        JsonObject sourceOnlyResult = Translate(imageToMask, null, sourceOnly);
        Assert.True(sourceOnlyResult["topological_order_validated"]?.GetValue<bool>());

        // (d) Target descriptor exists but does not declare the linked input port -> skipped.
        JsonObject undeclaredInput = Prompt("""
        {
          "1": { "class_type": "ImageSource", "inputs": {} },
          "2": { "class_type": "UpperImageSink", "inputs": { "undeclared": ["1", 0] } }
        }
        """);
        JsonObject undeclaredResult = Translate(undeclaredInput, null, catalog);
        Assert.True(undeclaredResult["topological_order_validated"]?.GetValue<bool>());

        // (e) Catalog lookup uses the mapped type: identical prompt succeeds without alias, fails with alias.
        JsonObject aliasedPrompt = Prompt("""
        {
          "1": { "class_type": "ComfyImageSource", "inputs": {} },
          "2": { "class_type": "UpperImageSink", "inputs": { "images": ["1", 9] } }
        }
        """);
        Assert.True(Translate(aliasedPrompt, null, catalog)["topological_order_validated"]?.GetValue<bool>());
        var aliases = new Dictionary<string, string>(StringComparer.Ordinal) { ["ComfyImageSource"] = "ImageSource" };
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(aliasedPrompt, aliases, catalog));
        Assert.Contains("exceeds output count", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1"] } } }""", "malformed link array")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1", 0, 0] } } }""", "malformed link array")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": [] } } }""", "malformed link array")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": [1, 0] } } }""", "source node id")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": [null, 0] } } }""", "source node id")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["  ", 0] } } }""", "source node id")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1", "zero"] } } }""", "port index")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1", 1.5] } } }""", "port index")]
    [InlineData("""{ "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1", null] } } }""", "port index")]
    public void MalformedLinkArray_ThrowsInvalidDataException(string json, string expectedMessageFragment)
    {
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(Prompt(json), null, BuildCatalog()));
        Assert.Contains(expectedMessageFragment, ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'2'", ex.Message, StringComparison.Ordinal);
        Assert.Contains("'x'", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void NegativeFromPortIndex_ThrowsInvalidDataException()
    {
        JsonObject prompt = Prompt("""
        { "1": { "class_type": "A", "inputs": {} }, "2": { "class_type": "B", "inputs": { "x": ["1", -1] } } }
        """);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Translate(prompt, null, BuildCatalog()));
        Assert.Contains("negative port index", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'1'", ex.Message, StringComparison.Ordinal);
        Assert.Contains("'2'", ex.Message, StringComparison.Ordinal);
    }

    private static Dictionary<string, NodeDescriptor> BuildCatalog() =>
        new Dictionary<string, NodeDescriptor>(StringComparer.Ordinal)
        {
            ["ImageSource"] = new NodeDescriptor("ImageSource", 1, true, false, [],
            [
                new PortDescriptor("image", "IMAGE"),
                new PortDescriptor("mask", "MASK"),
                new PortDescriptor("any", "*"),
            ]),
            ["UpperImageSink"] = new NodeDescriptor("UpperImageSink", 1, true, false,
                [new PortDescriptor("images", "IMAGE")], []),
            ["LowerImageSink"] = new NodeDescriptor("LowerImageSink", 1, true, false,
                [new PortDescriptor("images", "image")], []),
            ["MaskSink"] = new NodeDescriptor("MaskSink", 1, true, false,
                [new PortDescriptor("mask", "MASK")], []),
            ["MultiInputSink"] = new NodeDescriptor("MultiInputSink", 1, true, false,
                [new PortDescriptor("a", "IMAGE"), new PortDescriptor("b", "MASK")], []),
            ["WildcardInputSink"] = new NodeDescriptor("WildcardInputSink", 1, true, false,
                [new PortDescriptor("anything", "*")], []),
            ["WildcardOutputSource"] = new NodeDescriptor("WildcardOutputSource", 1, true, false, [],
                [new PortDescriptor("out", "*")]),
            ["ImagePassthrough"] = new NodeDescriptor("ImagePassthrough", 1, true, false,
                [new PortDescriptor("images", "IMAGE")], [new PortDescriptor("image", "IMAGE")]),
        };

    private static JsonObject Prompt(string json) => JsonNode.Parse(json)!.AsObject();

    private static JsonObject Translate(
        JsonObject prompt,
        IReadOnlyDictionary<string, string>? aliases,
        IReadOnlyDictionary<string, NodeDescriptor>? catalog)
    {
        try
        {
            return (JsonObject)TranslateDagMethod.Invoke(null, [prompt, aliases, catalog])!;
        }
        catch (TargetInvocationException ex)
        {
            throw ex.InnerException ?? ex;
        }
    }

    private static MethodInfo LoadTranslateDagMethod()
    {
        string repoRoot = FindRepoRoot();
        string cfg = AppContext.BaseDirectory.Contains("Release", StringComparison.OrdinalIgnoreCase) ? "Release" : "Debug";
        string dll = Path.Combine(repoRoot, "src", "MxEngine.Server.ComfyCompat", "bin", cfg, "net8.0", "MxEngine.Server.ComfyCompat.dll");
        Assembly asm = Assembly.LoadFrom(dll);
        Type translator = asm.GetType("MxEngine.Server.ComfyCompat.ComfyCompatProtocolTranslator", throwOnError: true)!;
        return translator.GetMethod(
            "TranslateComfyPromptDag",
            [typeof(JsonObject), typeof(IReadOnlyDictionary<string, string>), typeof(IReadOnlyDictionary<string, NodeDescriptor>)])!;
    }

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Repository root not found.");
    }
}
