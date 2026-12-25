using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImage;

/// <summary>Loads a Z-Image / NitroFusion2 diffusion model through the host <see cref="IModelAssetLoader"/>.</summary>
[MxNode("z_image.unet_loader", "Z-Image UNET Loader", "Z-Image")]
[MxInput("unet_name", PortTypes.Text, Default = "nitrofusion2_int8_convrot_gptq.safetensors", AssetRoot = "diffusion_models")]
[MxInput("weight_dtype", PortTypes.Text, Default = "default")]
[MxOutput("model", PortTypes.Model)]
public sealed partial class ZImageUnetLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("unet_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Loads a Qwen3-4B (<c>lumina2</c>) text encoder through the host <see cref="IModelAssetLoader"/>.</summary>
[MxNode("z_image.clip_loader", "Z-Image CLIP Loader (Qwen3-4B)", "Z-Image")]
[MxInput("clip_name", PortTypes.Text, Default = "qwen_3_4b.safetensors", AssetRoot = "text_encoders")]
[MxInput("type", PortTypes.Text, Default = "lumina2")]
[MxOutput("text_encoder", PortTypes.TextEncoder)]
public sealed partial class ZImageClipLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("clip_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["text_encoder"] = loader.LoadTextEncoder(path) };
    }
}

/// <summary>Loads the shared FLUX.1 AE (<c>ae.safetensors</c>) VAE through the host <see cref="IModelAssetLoader"/>.</summary>
[MxNode("z_image.vae_loader", "Z-Image VAE Loader (FLUX.1 AE)", "Z-Image")]
[MxInput("vae_name", PortTypes.Text, Default = "ae.safetensors", AssetRoot = "vae")]
[MxOutput("vae", PortTypes.Vae)]
public sealed partial class ZImageVaeLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("vae_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = loader.LoadVae(path) };
    }
}

/// <summary>Attaches AuraFlow shift (<c>shift=3</c> for 1-step, <c>shift=6</c> for 2-step) via <see cref="ConfiguredModelHandle"/>.</summary>
[MxNode("z_image.aura_flow_shift", "Z-Image ModelSamplingAuraFlow", "Z-Image")]
[MxInput("model", PortTypes.Model)]
[MxInput("shift", PortTypes.Number, Default = 3.0f)]
[MxOutput("model", PortTypes.Model)]
public sealed partial class ZImageAuraFlowShiftNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        float shift = context.TryGetInput<float>("shift", out float s) ? s : 3.0f;
        var wrapped = new ConfiguredModelHandle(
            model,
            "aura_flow",
            new Dictionary<string, object?> { ["sampling_shift"] = shift });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = wrapped };
    }
}

/// <summary>Creates a 16-channel, 8x-downsampled FLUX.1 AE empty latent for Z-Image workflows.</summary>
[MxNode("z_image.empty_latent", "Z-Image Empty Latent (16ch)", "Z-Image")]
[MxInput("width", PortTypes.WholeNumber, Default = 1024)]
[MxInput("height", PortTypes.WholeNumber, Default = 1024)]
[MxInput("batch_size", PortTypes.WholeNumber, Default = 1)]
[MxOutput("latent", PortTypes.Latent)]
public sealed partial class ZImageEmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_flux1Format = new("z_image_flux1_ae", 16, 8, false, 0.3611f, 0.1159f);

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        int width = context.TryGetInput<int>("width", out int w) ? w : 1024;
        int height = context.TryGetInput<int>("height", out int h) ? h : 1024;
        int batch = context.TryGetInput<int>("batch_size", out int b) ? b : 1;
        if (width <= 0 || height <= 0 || (width % 16) != 0 || (height % 16) != 0)
        {
            throw new InvalidOperationException("Z-Image width and height must be positive multiples of 16.");
        }
        int latH = height / 8;
        int latW = width / 8;
        var latent = new LatentPayload(s_flux1Format, batch, latH, latW, new float[batch * 16 * latH * latW]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = latent };
    }
}
