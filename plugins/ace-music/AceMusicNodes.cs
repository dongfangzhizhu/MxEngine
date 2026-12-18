using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.AceMusic;

/// <summary>Combined checkpoint loader (ComfyUI <c>CheckpointLoaderSimple</c>) for ACE-Music-V1-Flash.</summary>
public sealed class AceMusicCheckpointLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.checkpoint_loader";
    /// <inheritdoc />
    public override string DisplayName => "ACE-Music Checkpoint Loader (combined)";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("ckpt_name", PortTypes.Text, DefaultValue: "ace_music_v1_flash_int8_convrot.safetensors", AssetRoot: "checkpoints"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
        new("clip", AceMusicPortTypes.Clip),
        new("vae", PortTypes.Vae),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("ckpt_name");
        // No SDK contract can load a single checkpoint into (DiT, text-encoder bundle, audio VAE).
        IAceMusicCheckpointLoader loader = context.GetRequiredService<IAceMusicCheckpointLoader>();
        IAceMusicCheckpointHandle ckpt = loader.LoadCheckpoint(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model"] = ckpt.Model,
            ["clip"] = ckpt.Clip,
            ["vae"] = ckpt.Vae,
        };
    }
}

/// <summary>Multiline string primitive (ComfyUI <c>PrimitiveStringMultiline</c>).</summary>
public sealed class AceMusicStringNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.string";
    /// <inheritdoc />
    public override string DisplayName => "String (Multiline)";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Text, DefaultValue: "")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<string>("value") };
}

/// <summary>Float primitive (ComfyUI <c>PrimitiveFloat</c>).</summary>
public sealed class AceMusicFloatNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.float";
    /// <inheritdoc />
    public override string DisplayName => "Float";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Number, DefaultValue: 31.0f)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("value", PortTypes.Number)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["value"] = context.GetInput<float>("value") };
}

/// <summary>Seed primitive (ComfyUI <c>SeedNode</c>).</summary>
public sealed class AceMusicSeedNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.seed";
    /// <inheritdoc />
    public override string DisplayName => "Seed";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("seed", PortTypes.WholeNumber, DefaultValue: 42L)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("seed", PortTypes.WholeNumber)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["seed"] = context.GetInput<long>("seed") };
}

/// <summary>ACE-Music "Generate ABC" node: caption + lyrics -> ABC score + YAML plan.</summary>
public sealed class AceMusicGenerateAbcNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.generate_abc";
    /// <inheritdoc />
    public override string DisplayName => "ACE Music Flash Generate ABC";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip", AceMusicPortTypes.Clip),
        new("caption", PortTypes.Text, DefaultValue: ""),
        new("lyrics", PortTypes.Text, DefaultValue: ""),
        new("duration", PortTypes.Number, DefaultValue: 31.0f),
        new("seed", PortTypes.WholeNumber, DefaultValue: 7L),
        new("max_abc_tokens", PortTypes.WholeNumber, DefaultValue: 8192),
        new("plan_mode", PortTypes.Text, DefaultValue: "generate"),
        new("plan_temperature", PortTypes.Number, DefaultValue: 1.0f),
        new("plan_top_k", PortTypes.WholeNumber, DefaultValue: 30),
        new("plan_top_p", PortTypes.Number, DefaultValue: 0.9f),
        new("plan_repetition_penalty", PortTypes.Number, DefaultValue: 1.0f),
        new("plan_penalty_window", PortTypes.WholeNumber, DefaultValue: 0),
        new("abc_temperature", PortTypes.Number, DefaultValue: 0.7f),
        new("abc_top_k", PortTypes.WholeNumber, DefaultValue: 30),
        new("abc_top_p", PortTypes.Number, DefaultValue: 0.9f),
        new("abc_repetition_penalty", PortTypes.Number, DefaultValue: 1.005f),
        new("abc_penalty_window", PortTypes.WholeNumber, DefaultValue: 100),
        new("loop_depth", PortTypes.WholeNumber, DefaultValue: 2),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("abc", PortTypes.Text),
        new("plan", PortTypes.Text),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle clip = context.GetInput<ITextEncoderHandle>("clip");
        var request = new AceMusicScoreRequest(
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

        // Requires an autoregressive LLM decode service: absent from SDK and from the Worker service dictionary.
        IAceMusicLlmService llm = context.GetRequiredService<IAceMusicLlmService>();
        (string abc, string plan) = llm.GenerateScore(clip, request);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["abc"] = abc,
            ["plan"] = plan,
        };
    }
}

/// <summary>ACE-Music "Text Encode" node: caption + lyrics + ABC + plan -> conditioning + real seconds.</summary>
public sealed class AceMusicTextEncodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.text_encode";
    /// <inheritdoc />
    public override string DisplayName => "Text Encode ACE Music Flash";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip", AceMusicPortTypes.Clip),
        new("caption", PortTypes.Text, DefaultValue: ""),
        new("lyrics", PortTypes.Text, DefaultValue: ""),
        new("duration", PortTypes.Number, DefaultValue: 31.0f),
        new("seed", PortTypes.WholeNumber, DefaultValue: 7L),
        new("use_abc", PortTypes.Boolean, DefaultValue: false),
        new("plan_mode", PortTypes.Text, DefaultValue: "use supplied plan"),
        new("plan", PortTypes.Text, Optional: true, DefaultValue: ""),
        new("abc", PortTypes.Text, Optional: true, DefaultValue: ""),
        new("music_temperature", PortTypes.Number, DefaultValue: 1.0f),
        new("music_top_k", PortTypes.WholeNumber, DefaultValue: 100),
        new("music_top_p", PortTypes.Number, DefaultValue: 0.95f),
        new("music_repetition_penalty", PortTypes.Number, DefaultValue: 1.2f),
        new("music_penalty_window", PortTypes.WholeNumber, DefaultValue: 50),
        new("abc_temperature", PortTypes.Number, DefaultValue: 0.7f),
        new("abc_top_k", PortTypes.WholeNumber, DefaultValue: 30),
        new("abc_top_p", PortTypes.Number, DefaultValue: 0.9f),
        new("abc_repetition_penalty", PortTypes.Number, DefaultValue: 1.005f),
        new("abc_penalty_window", PortTypes.WholeNumber, DefaultValue: 100),
        new("loop_depth", PortTypes.WholeNumber, DefaultValue: 2),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("conditioning", PortTypes.Conditioning),
        new("seconds", PortTypes.Number),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ITextEncoderHandle clip = context.GetInput<ITextEncoderHandle>("clip");
        var request = new AceMusicConditioningRequest(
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

        IAceMusicConditioningService svc = context.GetRequiredService<IAceMusicConditioningService>();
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
public sealed class AceMusicEmptyLatentAudioNode : NodeBase
{
    private const int Channels = 128;
    private const int FramesPerSecond = 25;

    /// <inheritdoc />
    public override string TypeId => "ace_music.empty_latent_audio";
    /// <inheritdoc />
    public override string DisplayName => "Empty ACE Music Flash Latent Audio";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("seconds", PortTypes.Number, DefaultValue: 31.0f),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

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
public sealed class AceMusicConditioningZeroOutNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.conditioning_zero_out";
    /// <inheritdoc />
    public override string DisplayName => "Conditioning Zero Out";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("conditioning", PortTypes.Conditioning)];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("conditioning", PortTypes.Conditioning)];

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
                bool isHidden = string.Equals(key, AceMusicContractKeys.LyricsHidden, StringComparison.Ordinal);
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
public sealed class AceMusicKSamplerNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.ksampler";
    /// <inheritdoc />
    public override string DisplayName => "KSampler (ACE Music)";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("seed", PortTypes.WholeNumber, DefaultValue: 7L),
        new("steps", PortTypes.WholeNumber, DefaultValue: 15),
        new("cfg", PortTypes.Number, DefaultValue: 1.0f),
        new("sampler_name", PortTypes.Text, DefaultValue: "ab3"),
        new("scheduler", PortTypes.Text, DefaultValue: "simple"),
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
        new("latent", PortTypes.Latent),
        new("denoise", PortTypes.Number, DefaultValue: 1.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IAceMusicSamplerService sampler = context.GetRequiredService<IAceMusicSamplerService>();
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
public sealed class AceMusicVaeDecodeAudioNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.vae_decode_audio";
    /// <inheritdoc />
    public override string DisplayName => "VAE Decode Audio (ACE Music)";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("latent", PortTypes.Latent),
        new("vae", PortTypes.Vae),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("audio", PortTypes.Audio)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        if (vae is not IAceMusicAudioVaeHandle audioVae)
        {
            throw new NotSupportedException(
                $"VAE handle '{vae.Fingerprint}' does not implement {nameof(IAceMusicAudioVaeHandle)}. " +
                "SDK IVaeHandle.Decode only returns ImagePayload and has no audio decode contract.");
        }
        AudioPayload audio = audioVae.DecodeAudio(latent);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio"] = audio };
    }
}

/// <summary>ACE-Music <c>SaveAudioAdvanced</c>: writes WAV/FLAC/MP3/Opus via host media codec.</summary>
public sealed class AceMusicSaveAudioAdvancedNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "ace_music.save_audio";
    /// <inheritdoc />
    public override string DisplayName => "Save Audio (Advanced)";
    /// <inheritdoc />
    public override string Category => "ACE Music";
    /// <inheritdoc />
    public override bool HasSideEffects => true;
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("audio", PortTypes.Audio),
        new("filename_prefix", PortTypes.Text, DefaultValue: "audio/ace_music_flash"),
        new("format", PortTypes.Text, DefaultValue: "mp3"),
        new("quality", PortTypes.Text, Optional: true, DefaultValue: "V0"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("saved_path", PortTypes.Text),
        new("audio", PortTypes.Audio),
    ];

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
