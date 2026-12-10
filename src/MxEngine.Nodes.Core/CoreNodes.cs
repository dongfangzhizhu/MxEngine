using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>
/// Generic reusable node that allocates an empty zero-initialized latent for any model family (AGENTS.md A-03, A-16).
/// </summary>
public sealed class EmptyLatentNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.empty_latent",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("width", PortTypes.WholeNumber),
            new("height", PortTypes.WholeNumber),
            new("batch_size", PortTypes.WholeNumber),
            new("channels", PortTypes.WholeNumber),
            new("downsample", PortTypes.WholeNumber),
            new("model_family", PortTypes.Text),
        ],
        Outputs: [new("latent", PortTypes.Latent)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        int width = context.GetInput<int>("width");
        int height = context.GetInput<int>("height");
        int batch = context.GetInput<int>("batch_size");
        int channels = context.GetInput<int>("channels");
        int downsample = context.GetInput<int>("downsample");
        string family = context.GetInput<string>("model_family");

        if (width <= 0 || height <= 0 || width % downsample != 0 || height % downsample != 0)
        {
            throw new ArgumentException($"Canvas {width}x{height} must be positive multiples of {downsample}.");
        }

        int lh = height / downsample;
        int lw = width / downsample;
        var format = new LatentFormatInfo(family, channels, downsample, HasTemporalDimension: false);
        var payload = new LatentPayload(format, batch, lh, lw, new float[batch * lh * lw * channels]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = payload };
    }
}

/// <summary>
/// Generic reusable VAE Decode node that decodes any compatible <c>LATENT</c> via an <see cref="IVaeHandle"/> (A-03, A-40).
/// </summary>
public sealed class VaeDecodeNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.vae_decode",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("latent", PortTypes.Latent),
            new("vae", PortTypes.Vae),
        ],
        Outputs: [new("image", PortTypes.Image)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload image = vae.Decode(latent);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["image"] = image };
    }
}

/// <summary>
/// Generic reusable Text Encode node supporting any <see cref="ITextEncoderHandle"/> (A-03, A-40).
/// </summary>
public sealed class TextEncodeNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.text_encode",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("text", PortTypes.Text),
            new("text_encoder", PortTypes.TextEncoder),
        ],
        Outputs: [new("conditioning", PortTypes.Conditioning)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string text = context.GetInput<string>("text");
        ITextEncoderHandle encoder = context.GetInput<ITextEncoderHandle>("text_encoder");
        ConditioningPayload cond = encoder.Encode(text);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = cond };
    }
}

/// <summary>
/// Generic reusable KSampler node delegating to host <see cref="IDiffusionSamplerService"/> (A-03, A-44).
/// </summary>
public sealed class KSamplerNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.ksampler",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("model", PortTypes.Model),
            new("positive", PortTypes.Conditioning),
            new("negative", PortTypes.Conditioning),
            new("latent", PortTypes.Latent),
            new("seed", PortTypes.WholeNumber),
            new("steps", PortTypes.WholeNumber),
            new("cfg", PortTypes.Number),
            new("shift", PortTypes.Number),
        ],
        Outputs: [new("latent", PortTypes.Latent)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IModelHandle model = context.GetInput<IModelHandle>("model");
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        ConditioningPayload neg = context.GetInput<ConditioningPayload>("negative");
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        long seed = context.GetInput<long>("seed");
        int steps = context.GetInput<int>("steps");
        float cfg = context.GetInput<float>("cfg");
        float shift = context.GetInput<float>("shift");

        IDiffusionSamplerService sampler = context.GetRequiredService<IDiffusionSamplerService>();
        LatentPayload denoised = sampler.Sample(model, pos, neg, latent, seed, steps, cfg, shift, context.CancellationToken);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = denoised };
    }
}
