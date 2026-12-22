using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImageControlNet;

/// <summary>Loads a Z-Image-Turbo Fun ControlNet Union patch file path (<c>ModelPatchLoader</c>).</summary>
public sealed class ZImageControlNetPatchLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image_controlnet.patch_loader";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image ControlNet Patch Loader";
    /// <inheritdoc />
    public override string Category => "Z-Image ControlNet";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("name", PortTypes.Text, DefaultValue: "Z-Image-Turbo-Fun-Controlnet-Union.safetensors", AssetRoot: "model_patches"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model_patch", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("name");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model_patch"] = path };
    }
}

/// <summary>Attaches a ControlNet Union patch + control image + strength to a Z-Image model handle (<c>QwenImageDiffsynthControlnet</c>).</summary>
public sealed class ZImageApplyDiffsynthControlNetNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image_controlnet.apply_diffsynth";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image Apply DiffSynth ControlNet";
    /// <inheritdoc />
    public override string Category => "Z-Image ControlNet";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("model_patch", PortTypes.Text),
        new("vae", PortTypes.Vae),
        new("image", PortTypes.Image),
        new("strength", PortTypes.Number, DefaultValue: 0.8f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string patchPath = context.GetInput<string>("model_patch");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload image = context.GetInput<ImagePayload>("image");
        float strength = context.TryGetInput<float>("strength", out float s) ? s : 0.8f;

        IGpuComputeService? gpu = context.TryGetService<IGpuComputeService>(out IGpuComputeService? g) ? g : null;
        var parameters = new Dictionary<string, object?>
        {
            ["controlnet_patch_path"] = patchPath,
            ["controlnet_strength"] = strength,
            ["control_image"] = image,
            ["control_vae"] = vae,
            ["control_image_width"] = image.Width,
            ["control_image_height"] = image.Height,
            ["control_vae_fingerprint"] = vae.Fingerprint,
        };
        if (gpu is not null && !string.IsNullOrWhiteSpace(patchPath))
        {
            // Audit F01: wire ZImageControlNetPluginModel into live production graph execution via IGpuComputeService!
            parameters["controlnet_hint_provider"] = new ZImageControlNetPluginHintProvider(gpu, patchPath);
        }

        var wrapped = new ConfiguredModelHandle(model, "z_image_controlnet_union", parameters);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = wrapped };
    }
}

/// <summary>Zero-Python pure-.NET Sobel/Canny edge preprocessor for ControlNet Union conditioning.</summary>
public sealed class ZImageCannyPreprocessorNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "z_image_controlnet.canny_preprocessor";
    /// <inheritdoc />
    public override string DisplayName => "Z-Image Canny Edge Preprocessor";
    /// <inheritdoc />
    public override string Category => "Z-Image ControlNet";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("image", PortTypes.Image),
        new("low_threshold", PortTypes.Number, DefaultValue: 0.1f),
        new("high_threshold", PortTypes.Number, DefaultValue: 0.3f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("image", PortTypes.Image)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ImagePayload src = context.GetInput<ImagePayload>("image");
        float low = context.TryGetInput<float>("low_threshold", out float l) ? l : 0.1f;
        float high = context.TryGetInput<float>("high_threshold", out float h) ? h : 0.3f;

        int w = src.Width;
        int ht = src.Height;
        float[] gray = new float[w * ht];
        for (int i = 0; i < w * ht; i++)
        {
            gray[i] = 0.299f * src.DataNhwc[3 * i] + 0.587f * src.DataNhwc[3 * i + 1] + 0.114f * src.DataNhwc[3 * i + 2];
        }

        float[] edges = new float[w * ht * 3];
        for (int y = 1; y < ht - 1; y++)
        {
            for (int x = 1; x < w - 1; x++)
            {
                float gx = -gray[(y - 1) * w + (x - 1)] + gray[(y - 1) * w + (x + 1)]
                           - 2f * gray[y * w + (x - 1)] + 2f * gray[y * w + (x + 1)]
                           - gray[(y + 1) * w + (x - 1)] + gray[(y + 1) * w + (x + 1)];
                float gy = -gray[(y - 1) * w + (x - 1)] - 2f * gray[(y - 1) * w + x] - gray[(y - 1) * w + (x + 1)]
                           + gray[(y + 1) * w + (x - 1)] + 2f * gray[(y + 1) * w + x] + gray[(y + 1) * w + (x + 1)];
                float mag = MathF.Sqrt(gx * gx + gy * gy) * 0.25f;
                float val = mag >= high ? 1.0f : (mag >= low ? 0.5f : 0.0f);
                int dst = (y * w + x) * 3;
                edges[dst] = val;
                edges[dst + 1] = val;
                edges[dst + 2] = val;
            }
        }

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["image"] = new ImagePayload(src.BatchSize, ht, w, edges),
        };
    }
}
