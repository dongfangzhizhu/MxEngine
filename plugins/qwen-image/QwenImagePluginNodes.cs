using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.QwenImage;

/// <summary>Loads a Qwen-Image 2.1 diffusion model via <see cref="IModelAssetLoader"/>.</summary>
[MxNode("qwen_image.unet_loader", "Qwen-Image 2.1 UNET Loader", "Qwen-Image")]
[MxInput("unet_name", PortTypes.Text, Default = "qwen_image_2.1_int8_convrot.safetensors", AssetRoot = "diffusion_models")]
[MxInput("weight_dtype", PortTypes.Text, Default = "default")]
[MxOutput("model", PortTypes.Model)]
public sealed partial class QwenImageUnetLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(context.GetInput<string>("unet_name")) };
    }
}

/// <summary>Loads Qwen3-VL-8B text encoder via <see cref="IModelAssetLoader"/>.</summary>
[MxNode("qwen_image.clip_loader", "Qwen-Image 2.1 CLIP Loader (Qwen3-VL-8B)", "Qwen-Image")]
[MxInput("clip_name", PortTypes.Text, Default = "qwen3vl_8b_int8_convrot.safetensors", AssetRoot = "text_encoders")]
[MxInput("type", PortTypes.Text, Default = "qwen_image")]
[MxOutput("text_encoder", PortTypes.TextEncoder)]
public sealed partial class QwenImageClipLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["text_encoder"] = loader.LoadTextEncoder(context.GetInput<string>("clip_name")) };
    }
}

/// <summary>Loads Qwen-Image 2.1 64-channel 16x VAE via <see cref="IModelAssetLoader"/>.</summary>
[MxNode("qwen_image.vae_loader", "Qwen-Image 2.1 VAE Loader", "Qwen-Image")]
[MxInput("vae_name", PortTypes.Text, Default = "qwen_image_2.1_vae_bf16.safetensors", AssetRoot = "vae")]
[MxOutput("vae", PortTypes.Vae)]
public sealed partial class QwenImageVaeLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = loader.LoadVae(context.GetInput<string>("vae_name")) };
    }
}

/// <summary>Encodes positive and negative prompts for Qwen-Image 2.1 (<c>TextEncodeQwenImage21</c>).</summary>
[MxNode("qwen_image.text_encode", "TextEncodeQwenImage21", "Qwen-Image")]
[MxInput("text_encoder", PortTypes.TextEncoder)]
[MxInput("prompt", PortTypes.Text, Default = "")]
[MxInput("negative_prompt", PortTypes.Text, Default = "")]
[MxInput("resolution", PortTypes.WholeNumber, Default = 1024)]
[MxOutput("positive", PortTypes.Conditioning)]
[MxOutput("negative", PortTypes.Conditioning)]
public sealed partial class QwenImageTextEncodeNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle te = context.GetInput<ITextEncoderHandle>("text_encoder");
        string prompt = context.TryGetInput<string>("prompt", out string? p) && p is not null ? p : string.Empty;
        string neg = context.TryGetInput<string>("negative_prompt", out string? n) && n is not null ? n : string.Empty;
        ConditioningPayload posCond = te.Encode(prompt);
        ConditioningPayload negCond = te.Encode(neg);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = posCond,
            ["negative"] = negCond,
        };
    }
}

/// <summary>Creates a 64-channel, 16x-downsampled empty latent for Qwen-Image 2.1.</summary>
[MxNode("qwen_image.empty_latent", "Qwen-Image 2.1 Empty Latent (64ch)", "Qwen-Image")]
[MxInput("width", PortTypes.WholeNumber, Default = 1024)]
[MxInput("height", PortTypes.WholeNumber, Default = 1024)]
[MxInput("batch_size", PortTypes.WholeNumber, Default = 1)]
[MxOutput("latent", PortTypes.Latent)]
public sealed partial class QwenImageEmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("qwen_image_2_1_vae", 64, 16, false, 1.0f, 0.0f);

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        int width = context.TryGetInput<int>("width", out int w) ? w : 1024;
        int height = context.TryGetInput<int>("height", out int h) ? h : 1024;
        int batch = context.TryGetInput<int>("batch_size", out int b) ? b : 1;
        if (width <= 0 || height <= 0 || (width % 16) != 0 || (height % 16) != 0)
        {
            throw new InvalidOperationException("Qwen-Image 2.1 width and height must be positive multiples of 16.");
        }
        int latH = height / 16;
        int latW = width / 16;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["latent"] = new LatentPayload(s_format, batch, latH, latW, new float[batch * 64 * latH * latW]),
        };
    }
}
