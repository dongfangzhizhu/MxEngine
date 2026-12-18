using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.ZImage;

/// <summary>Configures AuraFlow shifted flow-matching sampling schedule (<c>ModelSamplingAuraFlow</c>).</summary>
public sealed class ModelSamplingAuraFlowNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "zimage.sampling_auraflow";
    /// <inheritdoc />
    public override string DisplayName => "Model Sampling AuraFlow";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("shift", PortTypes.Number, Optional: true, DefaultValue: 3.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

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
public sealed class ConditioningZeroOutNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "zimage.conditioning_zero_out";
    /// <inheritdoc />
    public override string DisplayName => "Conditioning Zero Out";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("conditioning", PortTypes.Conditioning)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("conditioning", PortTypes.Conditioning)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload c = context.GetInput<ConditioningPayload>("conditioning");
        var zero = new ConditioningPayload(c.SequenceLength, c.HiddenDim, new ushort[c.HiddenStatesBf16.Length], new byte[c.AttentionMask.Length]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = zero };
    }
}

/// <summary>Applies ControlNet union conditioning (Depth / Pose / Canny) to Z-Image DiT (<c>QwenImageDiffsynthControlnet</c>).</summary>
public sealed class ZImageControlNetApplyNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "zimage.controlnet_apply";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image ControlNet Apply";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("vae", PortTypes.Vae),
        new("control_image", PortTypes.Image),
        new("strength", PortTypes.Number, Optional: true, DefaultValue: 0.85f),
        new("control_type", PortTypes.Text, Optional: true, DefaultValue: "depth"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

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
public sealed class NunchakuZImageDiTLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "zimage.nunchaku_dit_loader";
    /// <inheritdoc />
    public override string DisplayName => "Nunchaku Z-Image DiT Loader";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model_path", PortTypes.Text, DefaultValue: "", AssetRoot: "diffusion_models"),
        new("cache_threshold", PortTypes.Number, Optional: true, DefaultValue: 0.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("model_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = loader.LoadDiffusionModel(path) };
    }
}

/// <summary>Overlays an immutable LoRA onto a Nunchaku/Z-Image DiT (<c>NunchakuZImageLoraLoader</c>).</summary>
public sealed class NunchakuZImageLoraLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "zimage.nunchaku_lora_loader";
    /// <inheritdoc />
    public override string DisplayName => "Nunchaku Z-Image LoRA Loader";
    /// <inheritdoc />
    public override string Category => "Z-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("lora_path", PortTypes.Text, DefaultValue: "", AssetRoot: "loras"),
        new("strength", PortTypes.Number, Optional: true, DefaultValue: 1.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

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
