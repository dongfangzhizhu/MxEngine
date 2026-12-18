using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.YuE2;

/// <summary>Loads a combined YuE2 checkpoint (<c>yue2_3b_int8_convrot.safetensors</c>) via <see cref="IModelAssetLoader"/>.</summary>
public sealed class YuE2CheckpointLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.checkpoint_loader";
    /// <inheritdoc />
    public override string DisplayName => "YuE2 Checkpoint Loader (combined)";
    /// <inheritdoc />
    public override string Category => "YuE2";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("ckpt_name", PortTypes.Text, DefaultValue: "yue2_3b_int8_convrot.safetensors", AssetRoot: "checkpoints"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
        new("text_encoder", PortTypes.TextEncoder),
        new("vae", PortTypes.Vae),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        string path = context.GetInput<string>("ckpt_name");
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model"] = loader.LoadDiffusionModel(path),
            ["text_encoder"] = loader.LoadTextEncoder(path),
            ["vae"] = loader.LoadVae(path),
        };
    }
}

/// <summary>Creates a 64-channel 25 Hz empty audio latent for YuE2 (<c>EmptyYuE2LatentAudio</c>).</summary>
public sealed class YuE2EmptyLatentAudioNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("yue2_oobleck_audio", 64, 1920, true, 1.0f, 0.0f);

    /// <inheritdoc />
    public override string TypeId => "yue2.empty_latent_audio";
    /// <inheritdoc />
    public override string DisplayName => "Empty YuE2 Latent Audio";
    /// <inheritdoc />
    public override string Category => "YuE2";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("seconds", PortTypes.Number, DefaultValue: 10.0f),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        float seconds = context.TryGetInput<float>("seconds", out float s) ? s : 10.0f;
        int batch = context.TryGetInput<int>("batch_size", out int b) ? b : 1;
        int frames = Math.Max(1, (int)MathF.Round(seconds * 25.0f));
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["latent"] = new LatentPayload(s_format, batch, 1, frames, new float[batch * 64 * frames]),
        };
    }
}

/// <summary>Decodes a YuE2 audio latent into 48 kHz stereo PCM via <see cref="IAudioVaeHandle"/> (<c>VAEDecodeAudioTiled</c>).</summary>
public sealed class YuE2VaeDecodeAudioTiledNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.vae_decode_audio_tiled";
    /// <inheritdoc />
    public override string DisplayName => "YuE2 VAE Decode Audio (Tiled)";
    /// <inheritdoc />
    public override string Category => "YuE2";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("samples", PortTypes.Latent),
        new("vae", PortTypes.Vae),
        new("tile_size", PortTypes.WholeNumber, DefaultValue: 1920),
        new("overlap", PortTypes.WholeNumber, DefaultValue: 128),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("audio", PortTypes.Audio)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        LatentPayload latent = context.GetInput<LatentPayload>("samples");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        if (vae is not IAudioVaeHandle audioVae)
        {
            throw new NotSupportedException($"VAE handle '{vae.GetType().Name}' does not support audio decoding (IAudioVaeHandle).");
        }
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio"] = audioVae.DecodeAudio(latent) };
    }
}
