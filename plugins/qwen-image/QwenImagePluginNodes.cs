using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.QwenImage;

/// <summary>Loads a Qwen-Image 2.1 diffusion model via <see cref="IModelAssetLoader"/>.</summary>
public sealed class QwenImageUnetLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.unet_loader";
    /// <inheritdoc />
    public override string DisplayName => "Qwen-Image 2.1 UNET Loader";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("unet_name", PortTypes.Text, DefaultValue: "qwen_image_2.1_int8_convrot.safetensors", AssetRoot: "diffusion_models"),
        new("weight_dtype", PortTypes.Text, DefaultValue: "default"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(context.GetInput<string>("unet_name")) };
    }
}

/// <summary>Loads Qwen3-VL-8B text encoder via <see cref="IModelAssetLoader"/>.</summary>
public sealed class QwenImageClipLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.clip_loader";
    /// <inheritdoc />
    public override string DisplayName => "Qwen-Image 2.1 CLIP Loader (Qwen3-VL-8B)";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip_name", PortTypes.Text, DefaultValue: "qwen3vl_8b_int8_convrot.safetensors", AssetRoot: "text_encoders"),
        new("type", PortTypes.Text, DefaultValue: "qwen_image"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("text_encoder", PortTypes.TextEncoder)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["text_encoder"] = loader.LoadTextEncoder(context.GetInput<string>("clip_name")) };
    }
}

/// <summary>Loads Qwen-Image 2.1 64-channel 16x VAE via <see cref="IModelAssetLoader"/>.</summary>
public sealed class QwenImageVaeLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.vae_loader";
    /// <inheritdoc />
    public override string DisplayName => "Qwen-Image 2.1 VAE Loader";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("vae_name", PortTypes.Text, DefaultValue: "qwen_image_2.1_vae_bf16.safetensors", AssetRoot: "vae"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("vae", PortTypes.Vae)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = loader.LoadVae(context.GetInput<string>("vae_name")) };
    }
}

/// <summary>Encodes positive and negative prompts for Qwen-Image 2.1 (<c>TextEncodeQwenImage21</c>).</summary>
public sealed class QwenImageTextEncodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.text_encode";
    /// <inheritdoc />
    public override string DisplayName => "TextEncodeQwenImage21";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("text_encoder", PortTypes.TextEncoder),
        new("prompt", PortTypes.Text, DefaultValue: ""),
        new("negative_prompt", PortTypes.Text, DefaultValue: ""),
        new("resolution", PortTypes.WholeNumber, DefaultValue: 1024),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
    ];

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
public sealed class QwenImageEmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("qwen_image_2_1_vae", 64, 16, false, 1.0f, 0.0f);

    /// <inheritdoc />
    public override string TypeId => "qwen_image.empty_latent";
    /// <inheritdoc />
    public override string DisplayName => "Qwen-Image 2.1 Empty Latent (64ch)";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("width", PortTypes.WholeNumber, DefaultValue: 1024),
        new("height", PortTypes.WholeNumber, DefaultValue: 1024),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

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
