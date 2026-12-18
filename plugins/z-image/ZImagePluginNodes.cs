using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImage;

/// <summary>Loads a Z-Image / NitroFusion2 diffusion model through the host <see cref="IModelAssetLoader"/>.</summary>
public sealed class ZImageUnetLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image.unet_loader";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image UNET Loader";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("unet_name", PortTypes.Text, DefaultValue: "nitrofusion2_int8_convrot_gptq.safetensors", AssetRoot: "diffusion_models"),
        new("weight_dtype", PortTypes.Text, DefaultValue: "default"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("unet_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Loads a Qwen3-4B (<c>lumina2</c>) text encoder through the host <see cref="IModelAssetLoader"/>.</summary>
public sealed class ZImageClipLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image.clip_loader";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image CLIP Loader (Qwen3-4B)";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip_name", PortTypes.Text, DefaultValue: "qwen_3_4b.safetensors", AssetRoot: "text_encoders"),
        new("type", PortTypes.Text, DefaultValue: "lumina2"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("text_encoder", PortTypes.TextEncoder),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("clip_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["text_encoder"] = loader.LoadTextEncoder(path) };
    }
}

/// <summary>Loads the shared FLUX.1 AE (<c>ae.safetensors</c>) VAE through the host <see cref="IModelAssetLoader"/>.</summary>
public sealed class ZImageVaeLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image.vae_loader";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image VAE Loader (FLUX.1 AE)";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("vae_name", PortTypes.Text, DefaultValue: "ae.safetensors", AssetRoot: "vae"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("vae", PortTypes.Vae),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("vae_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = loader.LoadVae(path) };
    }
}

/// <summary>Attaches AuraFlow shift (<c>shift=3</c> for 1-step, <c>shift=6</c> for 2-step) via <see cref="ConfiguredModelHandle"/>.</summary>
public sealed class ZImageAuraFlowShiftNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image.aura_flow_shift";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image ModelSamplingAuraFlow";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("shift", PortTypes.Number, DefaultValue: 3.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
    ];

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
public sealed class ZImageEmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_flux1Format = new("z_image_flux1_ae", 16, 8, false, 0.3611f, 0.1159f);

    /// <inheritdoc />
    public override string TypeId => "z_image.empty_latent";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image Empty Latent (16ch)";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("width", PortTypes.WholeNumber, DefaultValue: 1024),
        new("height", PortTypes.WholeNumber, DefaultValue: 1024),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("latent", PortTypes.Latent),
    ];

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
