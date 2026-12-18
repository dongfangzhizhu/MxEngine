using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImageNunchaku;

/// <summary>Loads an SVDQuant INT4/FP4 Z-Image-Turbo checkpoint (<c>NunchakuZImageDiTLoader</c>).</summary>
public sealed class NunchakuZImageDiTLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image_nunchaku.dit_loader";
    /// <inheritdoc />
    public override string DisplayName => "Nunchaku Z-Image DiT Loader (SVDQuant INT4)";
    /// <inheritdoc />
    public override string Category => "Z-Image Nunchaku";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model_name", PortTypes.Text, DefaultValue: "svdq-int4_r32-z-image-turbo.safetensors", AssetRoot: "diffusion_models"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("model_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Attaches a LoRA overlay to a Nunchaku Z-Image model handle (<c>NunchakuZImageLoraLoader</c>).</summary>
public sealed class NunchakuZImageLoraLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image_nunchaku.lora_loader";
    /// <inheritdoc />
    public override string DisplayName => "Nunchaku Z-Image LoRA Loader";
    /// <inheritdoc />
    public override string Category => "Z-Image Nunchaku";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("lora_name", PortTypes.Text, DefaultValue: ""),
        new("lora_strength", PortTypes.Number, DefaultValue: 0.7f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string loraPath = context.GetInput<string>("lora_name");
        float strength = context.TryGetInput<float>("lora_strength", out float s) ? s : 0.7f;
        var wrapped = new ConfiguredModelHandle(
            model,
            "nunchaku_lora",
            new Dictionary<string, object?>
            {
                ["lora_path"] = loraPath,
                ["lora_strength"] = strength,
            });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = wrapped };
    }
}
