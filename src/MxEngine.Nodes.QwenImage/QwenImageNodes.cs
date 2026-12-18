using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.QwenImage;

/// <summary>
/// Multimodal text + optional reference-image encoder node for Qwen-Image 2.1 / 2.1-V4
/// (<c>TextEncodeQwenImage21</c>, supports both T2I and Outfit-Swap / Image Edit, A-03, A-20).
/// </summary>
public sealed class TextEncodeQwenImage21Node : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.text_encode_21";
    /// <inheritdoc />
    public override string DisplayName => "Text Encode Qwen-Image 2.1";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("text_encoder", PortTypes.TextEncoder),
        new("prompt", PortTypes.Text, DefaultValue: ""),
        new("ref_image", PortTypes.Image, Optional: true),
        new("vae", PortTypes.Vae, Optional: true),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("conditioning", PortTypes.Conditioning)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle encoder = context.GetInput<ITextEncoderHandle>("text_encoder");
        string prompt = context.GetInput<string>("prompt");
        ConditioningPayload cond = encoder.Encode(prompt);

        // Align with ComfyUI TextEncodeQwenImage21 image-edit mode: never silently drop ref_image/vae inputs.
        ImagePayload? refImage = context.TryGetInput("ref_image", out ImagePayload ri) ? ri : null;
        IVaeHandle? vae = context.TryGetInput("vae", out IVaeHandle v) ? v : null;
        if (refImage is not null || vae is not null)
        {
            LatentPayload? refLatent = null;
            if (refImage is not null && vae is not null)
            {
                try { refLatent = vae.Encode(refImage); }
                catch (NotSupportedException) { /* decode-only VAE: keep raw reference image in metadata */ }
            }
            var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["ref_image"] = refImage,
                ["ref_latent"] = refLatent,
                ["vae_fingerprint"] = vae?.Fingerprint,
                ["mode"] = refImage is not null ? "image_edit" : "text_to_image",
            };
            cond = cond with { Metadata = meta };
        }

        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = cond };
    }
}

/// <summary>
/// Activation / KV cache configuration node for Qwen-Image 2.1 (<c>QwenImage21Cache</c>, A-03).
/// </summary>
public sealed class QwenImage21CacheNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "qwen_image.cache_21";
    /// <inheritdoc />
    public override string DisplayName => "Qwen-Image 2.1 Cache";
    /// <inheritdoc />
    public override string Category => "Qwen-Image";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("threshold", PortTypes.Number, Optional: true, DefaultValue: 0.1f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        float threshold = context.TryGetInput("threshold", out float t) ? t : 0.1f;
        var configured = new ConfiguredModelHandle(model, $"qwen21_cache:{threshold:F3}", new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["cache_threshold"] = threshold,
        });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = configured };
    }
}
