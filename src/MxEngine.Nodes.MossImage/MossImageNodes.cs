using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.MossImage;

/// <summary>
/// Reusable node for loading a MOSS-Image DiT checkpoint (BF16 or Int8-ConvRot) via SDK <see cref="IModelAssetLoader"/> (A-03).
/// </summary>
public sealed class MossImageDitLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.dit_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("checkpoint_path", PortTypes.Text)],
        Outputs: [new("model", PortTypes.Model)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string path = context.GetInput<string>("checkpoint_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IModelHandle model = loader.LoadDiffusionModel(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = model };
    }
}

/// <summary>
/// Reusable node for loading a FLUX.2 VAE checkpoint via SDK <see cref="IModelAssetLoader"/> (A-03, A-40).
/// </summary>
public sealed class MossImageVaeLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.vae_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("vae_path", PortTypes.Text)],
        Outputs: [new("vae", PortTypes.Vae)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string path = context.GetInput<string>("vae_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IVaeHandle vae = loader.LoadVae(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = vae };
    }
}

/// <summary>
/// Reusable node for loading a Qwen3.5-9B text encoder checkpoint via SDK <see cref="IModelAssetLoader"/> (A-03, A-40).
/// </summary>
public sealed class MossImageTextEncoderLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.text_encoder_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("text_encoder_path", PortTypes.Text)],
        Outputs: [new("text_encoder", PortTypes.TextEncoder)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string path = context.GetInput<string>("text_encoder_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        ITextEncoderHandle te = loader.LoadTextEncoder(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["text_encoder"] = te };
    }
}

/// <summary>
/// Compiles a MOSS-Image pixel layout draft JSON (<c>abs xyxy</c>) into the model-facing compact
/// center-origin <c>yxyx</c> prompt JSON (AGENTS.md V-11, A-03).
/// Reference: OpenMOSS/MOSS-Image <c>skills/moss-image-prompt-enhancer/references/layout.md</c>.
/// </summary>
public sealed class MossImageLayoutPromptNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.layout_prompt",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("layout_json", PortTypes.Text)],
        Outputs: [new("prompt", PortTypes.Text)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string draftJson = context.GetInput<string>("layout_json");
        string compiled = CompileLayoutDraft(draftJson);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["prompt"] = compiled };
    }

    /// <summary>Compiles an <c>abs xyxy</c> layout JSON into center-origin <c>yxyx</c> compact JSON.</summary>
    public static string CompileLayoutDraft(string draftJson)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(draftJson);
        JsonObject root = JsonNode.Parse(draftJson)?.AsObject()
            ?? throw new InvalidDataException("Layout draft must be a JSON object.");

        int width = root["width"]?.GetValue<int>() ?? throw new InvalidDataException("Missing 'width'.");
        int height = root["height"]?.GetValue<int>() ?? throw new InvalidDataException("Missing 'height'.");
        if (width <= 0 || height <= 0 || width % 16 != 0 || height % 16 != 0)
        {
            throw new InvalidDataException($"Layout canvas {width}x{height} must be positive multiples of 16.");
        }

        string coordSpace = root["bbox_coord_space"]?.GetValue<string>() ?? string.Empty;
        string bboxFormat = root["bbox_format"]?.GetValue<string>() ?? string.Empty;
        if (coordSpace != "abs" || bboxFormat != "xyxy")
        {
            throw new InvalidDataException($"Expected bbox_coord_space='abs' and bbox_format='xyxy', got '{coordSpace}'/'{bboxFormat}'.");
        }

        JsonNode summary = root["summary"]?.DeepClone()
            ?? throw new InvalidDataException("Missing required 'summary'.");
        JsonArray itemsIn = root["items"]?.AsArray()
            ?? throw new InvalidDataException("Missing required 'items' array.");
        if (itemsIn.Count == 0)
        {
            throw new InvalidDataException("'items' array must be non-empty.");
        }

        int halfW = width / 2;
        int halfH = height / 2;
        var itemsOut = new JsonArray();
        foreach (JsonNode? itemNode in itemsIn)
        {
            JsonObject item = itemNode?.AsObject() ?? throw new InvalidDataException("Each layout item must be an object.");
            JsonArray bbox = item["bbox"]?.AsArray() ?? throw new InvalidDataException("Each layout item requires 'bbox'.");
            if (bbox.Count != 4) throw new InvalidDataException("Each bbox must have 4 numbers [x1, y1, x2, y2].");

            int x1 = (int)Math.Floor(bbox[0]!.GetValue<double>()) - halfW;
            int y1 = (int)Math.Floor(bbox[1]!.GetValue<double>()) - halfH;
            int x2 = (int)Math.Ceiling(bbox[2]!.GetValue<double>()) - halfW;
            int y2 = (int)Math.Ceiling(bbox[3]!.GetValue<double>()) - halfH;

            JsonObject compiledItem = item.DeepClone().AsObject();
            compiledItem["bbox"] = new JsonArray(y1, x1, y2, x2); // yxyx center-origin (V-11)
            itemsOut.Add(compiledItem);
        }

        var compiledRoot = new JsonObject
        {
            ["summary"] = summary,
            ["items"] = itemsOut,
        };
        return compiledRoot.ToJsonString(new JsonSerializerOptions
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            WriteIndented = false,
        });
    }
}
