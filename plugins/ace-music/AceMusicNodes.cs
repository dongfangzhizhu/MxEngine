using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.AceMusic;

/// <summary>Combined checkpoint loader (ComfyUI <c>CheckpointLoaderSimple</c>) for ACE-Music-V1-Flash.</summary>
[MxNode("ace_music.checkpoint_loader", "ACE-Music Checkpoint Loader (combined)", "ACE Music")]
[MxInput("ckpt_name", PortTypes.Text, Default = "ace_music_v1_flash_int8_convrot.safetensors", AssetRoot = "checkpoints")]
[MxOutput("model", PortTypes.Model)]
[MxOutput("clip", MusicPortTypes.Clip)]
[MxOutput("vae", PortTypes.Vae)]
public sealed partial class AceMusicCheckpointLoaderNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("ckpt_name");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IModelBundle bundle = loader.LoadBundle(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model"] = bundle.Components[ModelBundleRoles.DiffusionModel],
            ["clip"] = bundle.Components[ModelBundleRoles.TextEncoder],
            ["vae"] = bundle.Components[ModelBundleRoles.Vae],
        };
    }
}

/// <summary>Multiline string primitive (ComfyUI <c>PrimitiveStringMultiline</c>).</summary>
[MxNode("ace_music.string", "String (Multiline)", "ACE Music")]
[MxInput("value", PortTypes.Text, Default = "")]
[MxOutput("value", PortTypes.Text)]
public sealed partial class AceMusicStringNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<string>("value") };
}

/// <summary>Float primitive (ComfyUI <c>PrimitiveFloat</c>).</summary>
[MxNode("ace_music.float", "Float", "ACE Music")]
[MxInput("value", PortTypes.Number, Default = 31.0f)]
[MxOutput("value", PortTypes.Number)]
public sealed partial class AceMusicFloatNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<float>("value") };
}

/// <summary>Seed primitive (ComfyUI <c>SeedNode</c>).</summary>
[MxNode("ace_music.seed", "Seed", "ACE Music")]
[MxInput("seed", PortTypes.WholeNumber, Default = 42L)]
[MxOutput("seed", PortTypes.WholeNumber)]
public sealed partial class AceMusicSeedNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["seed"] = context.GetInput<long>("seed") };
}

/// <summary>ACE-Music "Generate ABC" node: caption + lyrics -> ABC score + YAML plan.</summary>
[MxNode("ace_music.generate_abc", "ACE Music Flash Generate ABC", "ACE Music")]
[MxInput("clip", MusicPortTypes.Clip)]
[MxInput("caption", PortTypes.Text, Default = "")]
[MxInput("lyrics", PortTypes.Text, Default = "")]
[MxInput("duration", PortTypes.Number, Default = 31.0f)]
[MxInput("seed", PortTypes.WholeNumber, Default = 7L)]
[MxInput("max_abc_tokens", PortTypes.WholeNumber, Default = 8192)]
[MxInput("plan_mode", PortTypes.Text, Default = "generate")]
[MxInput("plan_temperature", PortTypes.Number, Default = 1.0f)]
[MxInput("plan_top_k", PortTypes.WholeNumber, Default = 30)]
[MxInput("plan_top_p", PortTypes.Number, Default = 0.9f)]
[MxInput("plan_repetition_penalty", PortTypes.Number, Default = 1.0f)]
[MxInput("plan_penalty_window", PortTypes.WholeNumber, Default = 0)]
[MxInput("abc_temperature", PortTypes.Number, Default = 0.7f)]
[MxInput("abc_top_k", PortTypes.WholeNumber, Default = 30)]
[MxInput("abc_top_p", PortTypes.Number, Default = 0.9f)]
[MxInput("abc_repetition_penalty", PortTypes.Number, Default = 1.005f)]
[MxInput("abc_penalty_window", PortTypes.WholeNumber, Default = 100)]
[MxInput("loop_depth", PortTypes.WholeNumber, Default = 2)]
[MxOutput("abc", PortTypes.Text)]
[MxOutput("plan", PortTypes.Text)]
public sealed partial class AceMusicGenerateAbcNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle clip = context.GetInput<ITextEncoderHandle>("clip");
        var request = new MusicScoreRequest(
            Caption: context.GetInput<string>("caption"),
            Lyrics: context.GetInput<string>("lyrics"),
            MaxDurationSeconds: context.GetInput<float>("duration"),
            Seed: context.GetInput<long>("seed"),
            MaxAbcTokens: context.GetInput<int>("max_abc_tokens"),
            PlanMode: context.GetInput<string>("plan_mode"),
            PlanTemperature: context.GetInput<float>("plan_temperature"),
            PlanTopK: context.GetInput<int>("plan_top_k"),
            PlanTopP: context.GetInput<float>("plan_top_p"),
            PlanRepetitionPenalty: context.GetInput<float>("plan_repetition_penalty"),
            PlanPenaltyWindow: context.GetInput<int>("plan_penalty_window"),
            AbcTemperature: context.GetInput<float>("abc_temperature"),
            AbcTopK: context.GetInput<int>("abc_top_k"),
            AbcTopP: context.GetInput<float>("abc_top_p"),
            AbcRepetitionPenalty: context.GetInput<float>("abc_repetition_penalty"),
            AbcPenaltyWindow: context.GetInput<int>("abc_penalty_window"),
            LoopDepth: context.GetInput<int>("loop_depth"));

        IMusicPlanLlmService llm = context.GetRequiredService<IMusicPlanLlmService>();
        (string abc, string plan) = llm.GenerateScore(clip, request);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["abc"] = abc,
            ["plan"] = plan,
        };
    }
}

/// <summary>ACE-Music "Text Encode" node: caption + lyrics + ABC + plan -> conditioning + real seconds.</summary>
[MxNode("ace_music.text_encode", "Text Encode ACE Music Flash", "ACE Music")]
[MxInput("clip", MusicPortTypes.Clip)]
[MxInput("caption", PortTypes.Text, Default = "")]
[MxInput("lyrics", PortTypes.Text, Default = "")]
[MxInput("duration", PortTypes.Number, Default = 31.0f)]
[MxInput("seed", PortTypes.WholeNumber, Default = 7L)]
[MxInput("use_abc", PortTypes.Boolean, Default = false)]
[MxInput("plan_mode", PortTypes.Text, Default = "use supplied plan")]
[MxInput("plan", PortTypes.Text, Optional = true, Default = "")]
[MxInput("abc", PortTypes.Text, Optional = true, Default = "")]
[MxInput("music_temperature", PortTypes.Number, Default = 1.0f)]
[MxInput("music_top_k", PortTypes.WholeNumber, Default = 100)]
[MxInput("music_top_p", PortTypes.Number, Default = 0.95f)]
[MxInput("music_repetition_penalty", PortTypes.Number, Default = 1.2f)]
[MxInput("music_penalty_window", PortTypes.WholeNumber, Default = 50)]
[MxInput("abc_temperature", PortTypes.Number, Default = 0.7f)]
[MxInput("abc_top_k", PortTypes.WholeNumber, Default = 30)]
[MxInput("abc_top_p", PortTypes.Number, Default = 0.9f)]
[MxInput("abc_repetition_penalty", PortTypes.Number, Default = 1.005f)]
[MxInput("abc_penalty_window", PortTypes.WholeNumber, Default = 100)]
[MxInput("loop_depth", PortTypes.WholeNumber, Default = 2)]
[MxOutput("conditioning", PortTypes.Conditioning)]
[MxOutput("seconds", PortTypes.Number)]
public sealed partial class AceMusicTextEncodeNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle clip = context.GetInput<ITextEncoderHandle>("clip");
        var request = new MusicConditioningRequest(
            Caption: context.GetInput<string>("caption"),
            Lyrics: context.GetInput<string>("lyrics"),
            MaxDurationSeconds: context.GetInput<float>("duration"),
            Seed: context.GetInput<long>("seed"),
            UseAbc: context.GetInput<bool>("use_abc"),
            PlanMode: context.GetInput<string>("plan_mode"),
            Plan: context.TryGetInput("plan", out string p) ? p : null,
            Abc: context.TryGetInput("abc", out string a) ? a : null,
            MusicTemperature: context.GetInput<float>("music_temperature"),
            MusicTopK: context.GetInput<int>("music_top_k"),
            MusicTopP: context.GetInput<float>("music_top_p"),
            MusicRepetitionPenalty: context.GetInput<float>("music_repetition_penalty"),
            MusicPenaltyWindow: context.GetInput<int>("music_penalty_window"),
            AbcTemperature: context.GetInput<float>("abc_temperature"),
            AbcTopK: context.GetInput<int>("abc_top_k"),
            AbcTopP: context.GetInput<float>("abc_top_p"),
            AbcRepetitionPenalty: context.GetInput<float>("abc_repetition_penalty"),
            AbcPenaltyWindow: context.GetInput<int>("abc_penalty_window"),
            LoopDepth: context.GetInput<int>("loop_depth"));

        IMusicConditioningService svc = context.GetRequiredService<IMusicConditioningService>();
        (ConditioningPayload conditioning, float seconds) = svc.Encode(clip, request);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["conditioning"] = conditioning,
            ["seconds"] = seconds,
        };
    }
}

/// <summary>
/// Empty ACE-Music audio latent following the SDK audio-latent convention
/// (<c>Height = 1</c>, <c>Width = frames</c>, <c>BatchSize = batch</c>, channel-major <c>[128, frames]</c> data).
/// </summary>
[MxNode("ace_music.empty_latent_audio", "Empty ACE Music Flash Latent Audio", "ACE Music")]
[MxInput("seconds", PortTypes.Number, Default = 31.0f)]
[MxInput("batch_size", PortTypes.WholeNumber, Default = 1)]
[MxOutput("latent", PortTypes.Latent)]
public sealed partial class AceMusicEmptyLatentAudioNode : NodeBase
{
    private const int Channels = 128;
    private const int FramesPerSecond = 25;

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        float seconds = context.GetInput<float>("seconds");
        int batch = context.GetInput<int>("batch_size");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        // Official EmptyAceMusicFlashLatentAudio: frames = max(1, round(seconds * 25)).
        int frames = Math.Max(1, (int)MathF.Round(seconds * FramesPerSecond));
        var format = new LatentFormatInfo("ace_music_v1_flash", Channels, SpatialDownsampleFactor: 1, HasTemporalDimension: true);
        var payload = new LatentPayload(format, batch, Height: 1, Width: frames, Data: new float[batch * Channels * frames]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = payload };
    }
}

/// <summary>Zeroes out negative conditioning for ACE-Music CFG=1 workflows.</summary>
[MxNode("ace_music.conditioning_zero_out", "Conditioning Zero Out", "ACE Music")]
[MxInput("conditioning", PortTypes.Conditioning)]
[MxOutput("conditioning", PortTypes.Conditioning)]
public sealed partial class AceMusicConditioningZeroOutNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload c = context.GetInput<ConditioningPayload>("conditioning");
        var zeroHidden = new ushort[c.HiddenStatesBf16.Length];
        Dictionary<string, TensorPayload>? extras = null;
        if (c.ExtraTensors is not null && c.ExtraTensors.Count > 0)
        {
            extras = new Dictionary<string, TensorPayload>(StringComparer.Ordinal);
            foreach ((string key, TensorPayload tensor) in c.ExtraTensors)
            {
                // Zero hidden-state tensors (e.g. lyrics_hidden) but keep structural tensors intact.
                bool isHidden = string.Equals(key, MusicContractKeys.LyricsHidden, StringComparison.Ordinal);
                TensorPayload copy = isHidden && tensor.Bf16Data is not null
                    ? tensor with { Bf16Data = new ushort[tensor.Bf16Data.Length] }
                    : tensor;
                extras[key] = copy;
            }
        }
        // Preserve Metadata (audio_codes / seconds) so CFG's unconditional branch can still build the DiT input.
        var zero = new ConditioningPayload(
            c.SequenceLength,
            c.HiddenDim,
            zeroHidden,
            new byte[c.AttentionMask.Length],
            c.Metadata,
            extras);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = zero };
    }
}

/// <summary>ACE-Music KSampler wrapper (sampler <c>ab3</c>, scheduler <c>simple</c>, cfg 1).</summary>
[MxNode("ace_music.ksampler", "KSampler (ACE Music)", "ACE Music")]
[MxInput("model", PortTypes.Model)]
[MxInput("seed", PortTypes.WholeNumber, Default = 7L)]
[MxInput("steps", PortTypes.WholeNumber, Default = 15)]
[MxInput("cfg", PortTypes.Number, Default = 1.0f)]
[MxInput("sampler_name", PortTypes.Text, Default = "ab3")]
[MxInput("scheduler", PortTypes.Text, Default = "simple")]
[MxInput("positive", PortTypes.Conditioning)]
[MxInput("negative", PortTypes.Conditioning)]
[MxInput("latent", PortTypes.Latent)]
[MxInput("denoise", PortTypes.Number, Default = 1.0f)]
[MxOutput("latent", PortTypes.Latent)]
public sealed partial class AceMusicKSamplerNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IMusicAudioSamplerService sampler = context.GetRequiredService<IMusicAudioSamplerService>();
        LatentPayload result = sampler.Sample(
            context.GetInput<IModelHandle>("model"),
            context.GetInput<ConditioningPayload>("positive"),
            context.GetInput<ConditioningPayload>("negative"),
            context.GetInput<LatentPayload>("latent"),
            context.GetInput<long>("seed"),
            context.GetInput<int>("steps"),
            context.GetInput<float>("cfg"),
            context.GetInput<string>("sampler_name"),
            context.GetInput<string>("scheduler"),
            context.GetInput<float>("denoise"),
            context.CancellationToken);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = result };
    }
}

/// <summary>Decodes an ACE-Music audio latent into an <see cref="AudioPayload"/>.</summary>
[MxNode("ace_music.vae_decode_audio", "VAE Decode Audio (ACE Music)", "ACE Music")]
[MxInput("latent", PortTypes.Latent)]
[MxInput("vae", PortTypes.Vae)]
[MxOutput("audio", PortTypes.Audio)]
public sealed partial class AceMusicVaeDecodeAudioNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        if (vae is not IAudioVaeHandle audioVae)
        {
            throw new NotSupportedException(
                $"VAE handle '{vae.Fingerprint}' does not implement {nameof(IAudioVaeHandle)}.");
        }
        AudioPayload audio = audioVae.DecodeAudio(latent);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio"] = audio };
    }
}

/// <summary>ACE-Music <c>SaveAudioAdvanced</c>: writes WAV/FLAC/MP3/Opus via host media codec.</summary>
[MxNode("ace_music.save_audio", "Save Audio (Advanced)", "ACE Music", SideEffects = true)]
[MxInput("audio", PortTypes.Audio)]
[MxInput("filename_prefix", PortTypes.Text, Default = "audio/ace_music_flash")]
[MxInput("format", PortTypes.Text, Default = "mp3")]
[MxInput("quality", PortTypes.Text, Optional = true, Default = "V0")]
[MxOutput("saved_path", PortTypes.Text)]
[MxOutput("audio", PortTypes.Audio)]
public sealed partial class AceMusicSaveAudioAdvancedNode : NodeBase
{

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        AudioPayload audio = context.GetInput<AudioPayload>("audio");
        string prefix = context.GetInput<string>("filename_prefix");
        string format = context.GetInput<string>("format").ToLowerInvariant();
        string quality = context.TryGetInput("quality", out string q) ? q : "V0";

        if (format is not (AudioFormats.Wav or AudioFormats.Mp3 or AudioFormats.Flac or AudioFormats.Opus))
        {
            throw new NotSupportedException($"SaveAudioAdvanced does not support format '{format}' (expected mp3, flac, opus or wav).");
        }

        string path = ResolveOutputPath(prefix, format);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        IMediaCodecService codec = context.GetRequiredService<IMediaCodecService>();
        string saved = codec.WriteAudio(audio, path, new AudioWriteOptions(format, quality));
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["saved_path"] = saved,
            ["audio"] = audio,
        };
    }

    private static string ResolveOutputPath(string prefix, string format)
    {
        string path = string.IsNullOrWhiteSpace(prefix) ? "audio/ace_music_flash" : prefix.Trim();
        if (!Path.IsPathRooted(path))
        {
            string outputsDir = Environment.GetEnvironmentVariable("MXENGINE_OUTPUTS_DIR")
                ?? Path.Combine(Directory.GetCurrentDirectory(), "outputs");
            path = Path.Combine(outputsDir, path);
        }

        string ext = Path.GetExtension(path).TrimStart('.').ToLowerInvariant();
        if (string.Equals(ext, format, StringComparison.Ordinal))
        {
            return path;
        }
        if (ext is AudioFormats.Wav or AudioFormats.Mp3 or AudioFormats.Flac or AudioFormats.Opus or "ogg")
        {
            return Path.ChangeExtension(path, format);
        }
        return path + "." + format;
    }
}
