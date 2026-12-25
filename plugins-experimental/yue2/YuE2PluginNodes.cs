using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.YuE2;

/// <summary>Loads a combined YuE2 checkpoint (<c>yue2_3b_int8_convrot.safetensors</c>) via <see cref="IModelAssetLoader"/>.</summary>
[MxNode("yue2.checkpoint_loader", "YuE2 Checkpoint Loader (combined)", "YuE2")]
[MxInput("ckpt_name", PortTypes.Text, Default = "yue2_3b_int8_convrot.safetensors", AssetRoot = "checkpoints")]
[MxOutput("model", PortTypes.Model)]
[MxOutput("text_encoder", PortTypes.TextEncoder)]
[MxOutput("vae", PortTypes.Vae)]
public sealed partial class YuE2CheckpointLoaderNode : NodeBase
{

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
[MxNode("yue2.audio_latent", "Empty YuE2 Latent Audio", "YuE2")]
[MxInput("seconds", PortTypes.Number, Default = 10.0f)]
[MxInput("batch_size", PortTypes.WholeNumber, Default = 1)]
[MxOutput("latent", PortTypes.Latent)]
public sealed partial class YuE2EmptyLatentAudioNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("yue2_oobleck_audio", 64, 1920, true, 1.0f, 0.0f);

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
[MxNode("yue2.vae_decode_audio_tiled", "YuE2 VAE Decode Audio (Tiled)", "YuE2")]
[MxInput("samples", PortTypes.Latent)]
[MxInput("vae", PortTypes.Vae)]
[MxInput("tile_size", PortTypes.WholeNumber, Default = 1920)]
[MxInput("overlap", PortTypes.WholeNumber, Default = 128)]
[MxOutput("audio", PortTypes.Audio)]
public sealed partial class YuE2VaeDecodeAudioTiledNode : NodeBase
{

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
