using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.MossImage;

/// <summary>
/// Reusable node for loading a MOSS-Image DiT checkpoint (BF16 or Int8-ConvRot) via SDK <see cref="IModelAssetLoader"/> (A-03).
/// </summary>
public sealed class MossImageDitLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.dit_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("checkpoint_path", PortTypes.Text)],
        Outputs: [new("model", PortTypes.Model)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string path = context.GetInput<string>("checkpoint_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IModelHandle model = loader.LoadDiffusionModel(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = model };
    }
}

/// <summary>
/// Reusable node for loading a FLUX.2 VAE checkpoint via SDK <see cref="IModelAssetLoader"/> (A-03, A-40).
/// </summary>
public sealed class MossImageVaeLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "moss_image.vae_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs: [new("vae_path", PortTypes.Text)],
        Outputs: [new("vae", PortTypes.Vae)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string path = context.GetInput<string>("vae_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IVaeHandle vae = loader.LoadVae(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = vae };
    }
}
