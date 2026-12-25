using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImageNunchaku;

/// <summary>Loads an SVDQuant INT4/FP4 Z-Image-Turbo checkpoint (<c>NunchakuZImageDiTLoader</c>).</summary>
[MxNode("z_image_nunchaku.dit_loader", "Nunchaku Z-Image DiT Loader (SVDQuant INT4)", "Z-Image Nunchaku")]
[MxInput("model_name", PortTypes.Text, Default = "svdq-int4_r32-z-image-turbo.safetensors", AssetRoot = "diffusion_models")]
[MxOutput("model", PortTypes.Model)]
public sealed partial class NunchakuZImageDiTLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("model_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Attaches a LoRA overlay to a Nunchaku Z-Image model handle (<c>NunchakuZImageLoraLoader</c>).</summary>
[MxNode("z_image_nunchaku.lora_loader", "Nunchaku Z-Image LoRA Loader", "Z-Image Nunchaku")]
[MxInput("model", PortTypes.Model)]
[MxInput("lora_name", PortTypes.Text, Default = "")]
[MxInput("lora_strength", PortTypes.Number, Default = 0.7f)]
[MxOutput("model", PortTypes.Model)]
public sealed partial class NunchakuZImageLoraLoaderNode : NodeBase
{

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
