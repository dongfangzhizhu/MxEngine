using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.ZImage;

/// <summary>Configures AuraFlow shifted flow-matching sampling schedule (<c>ModelSamplingAuraFlow</c>).</summary>
[MxNode("zimage.sampling_auraflow", "Model Sampling AuraFlow", "Z-Image")]
[MxInput("model", PortTypes.Model)]
[MxInput("shift", PortTypes.Number, Optional = true, Default = 3.0f)]
[MxOutput("model", PortTypes.Model)]
public sealed partial class ModelSamplingAuraFlowNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        float shift = context.TryGetInput("shift", out float s) && s > 0f ? s : 3.0f;
        var configured = new ConfiguredModelHandle(model, $"auraflow:{shift:F2}", new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["sampling_shift"] = shift,
        });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = configured };
    }
}

/// <summary>Zeroes out negative conditioning tensor for 1-step/turbo guidance-free Z-Image (<c>ConditioningZeroOut</c>).</summary>
[MxNode("zimage.conditioning_zero_out", "Conditioning Zero Out", "Z-Image")]
[MxInput("conditioning", PortTypes.Conditioning)]
[MxOutput("conditioning", PortTypes.Conditioning)]
public sealed partial class ConditioningZeroOutNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload c = context.GetInput<ConditioningPayload>("conditioning");
        var zero = new ConditioningPayload(c.SequenceLength, c.HiddenDim, new ushort[c.HiddenStatesBf16.Length], new byte[c.AttentionMask.Length]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = zero };
    }
}

/// <summary>Applies ControlNet union conditioning (Depth / Pose / Canny) to Z-Image DiT (<c>QwenImageDiffsynthControlnet</c>).</summary>
[MxNode("zimage.controlnet_apply", "Z-Image ControlNet Apply", "Z-Image")]
[MxInput("model", PortTypes.Model)]
[MxInput("vae", PortTypes.Vae)]
[MxInput("control_image", PortTypes.Image)]
[MxInput("strength", PortTypes.Number, Optional = true, Default = 0.85f)]
[MxInput("control_type", PortTypes.Text, Optional = true, Default = "depth")]
[MxOutput("model", PortTypes.Model)]
public sealed partial class ZImageControlNetApplyNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload controlImage = context.GetInput<ImagePayload>("control_image");
        float strength = context.TryGetInput("strength", out float s) ? s : 0.85f;
        string controlType = context.TryGetInput("control_type", out string t) && !string.IsNullOrWhiteSpace(t) ? t : "depth";
        var configured = new ConfiguredModelHandle(model, $"controlnet:{controlType}:{strength:F2}", new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["control_image"] = controlImage,
            ["control_vae"] = vae,
            ["control_strength"] = strength,
            ["control_type"] = controlType,
        });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = configured };
    }
}

/// <summary>Loads a Nunchaku SVDQ quantized Z-Image DiT (<c>NunchakuZImageDiTLoader</c>).</summary>
[MxNode("zimage.nunchaku_dit_loader", "Nunchaku Z-Image DiT Loader", "Z-Image")]
[MxInput("model_path", PortTypes.Text, Default = "", AssetRoot = "diffusion_models")]
[MxInput("cache_threshold", PortTypes.Number, Optional = true, Default = 0.0f)]
[MxOutput("model", PortTypes.Model)]
public sealed partial class NunchakuZImageDiTLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("model_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Overlays an immutable LoRA onto a Nunchaku/Z-Image DiT (<c>NunchakuZImageLoraLoader</c>).</summary>
[MxNode("zimage.nunchaku_lora_loader", "Nunchaku Z-Image LoRA Loader", "Z-Image")]
[MxInput("model", PortTypes.Model)]
[MxInput("lora_path", PortTypes.Text, Default = "", AssetRoot = "loras")]
[MxInput("strength", PortTypes.Number, Optional = true, Default = 1.0f)]
[MxOutput("model", PortTypes.Model)]
public sealed partial class NunchakuZImageLoraLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string loraPath = context.GetInput<string>("lora_path");
        float strength = context.TryGetInput("strength", out float s) ? s : 1.0f;
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.ApplyLora(model, loraPath, strength) };
    }
}
