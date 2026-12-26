using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.MossImage;

/// <summary>
/// Reusable node for loading a MOSS-Image DiT checkpoint (BF16 or Int8-ConvRot) via SDK <see cref="IModelAssetLoader"/> (A-03).
/// </summary>
[MxNode("moss_image.dit_loader", "MOSS-Image DiT Loader", "Loaders")]
[MxInput("checkpoint_path", PortTypes.Text, Default = "1111_hina_MOSSImage_R4_int8-convrot.safetensors", AssetRoot = "diffusion_models")]
[MxOutput("model", PortTypes.Model)]
public sealed partial class MossImageDitLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("checkpoint_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IModelHandle model = loader.LoadDiffusionModel(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = model };
    }
}

/// <summary>
/// Reusable node for loading a FLUX.2 VAE checkpoint via SDK <see cref="IModelAssetLoader"/> (A-03, A-40).
/// </summary>
[MxNode("moss_image.vae_loader", "FLUX.2 VAE Loader", "Loaders")]
[MxInput("vae_path", PortTypes.Text, Default = "flux2-vae_small.safetensors", AssetRoot = "vae")]
[MxOutput("vae", PortTypes.Vae)]
public sealed partial class MossImageVaeLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("vae_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IVaeHandle vae = loader.LoadVae(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = vae };
    }
}

/// <summary>
/// Reusable node for loading a Qwen3.5-9B text encoder checkpoint via SDK <see cref="IModelAssetLoader"/> (A-03, A-40).
/// </summary>
[MxNode("moss_image.text_encoder_loader", "Qwen3.5 Text Encoder Loader", "Loaders")]
[MxInput("text_encoder_path", PortTypes.Text, Default = "qwen3.5_9b_w4a8_gptq.safetensors", AssetRoot = "text_encoders")]
[MxOutput("text_encoder", PortTypes.TextEncoder)]
public sealed partial class MossImageTextEncoderLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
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
[MxNode("moss_image.layout_prompt", "MOSS-Image Layout Prompt", "Conditioning")]
[MxInput("layout_json", PortTypes.Text, Default = "{\"width\":1024,\"height\":1024,\"bbox_coord_space\":\"abs\",\"bbox_format\":\"xyxy\",\"summary\":\"A red apple\",\"items\":[{\"bbox\":[256,256,768,768],\"desc\":\"red apple\"}]}")]
[MxOutput("prompt", PortTypes.Text)]
public sealed partial class MossImageLayoutPromptNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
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

/// <summary>Exported node factory table of the official MOSS-Image plugin (single source of truth, ADR-0006).</summary>
public static class MossImagePluginNodes
{
    /// <summary>Gets the <c>moss_image.*</c> node type factories provided by this plugin.</summary>
    public static IReadOnlyDictionary<string, Func<NodeBase>> NodeFactories { get; } =
        new Dictionary<string, Func<NodeBase>>(StringComparer.Ordinal)
        {
            ["moss_image.dit_loader"] = static () => new MossImageDitLoaderNode(),
            ["moss_image.vae_loader"] = static () => new MossImageVaeLoaderNode(),
            ["moss_image.text_encoder_loader"] = static () => new MossImageTextEncoderLoaderNode(),
            ["moss_image.layout_prompt"] = static () => new MossImageLayoutPromptNode(),
        };
}
