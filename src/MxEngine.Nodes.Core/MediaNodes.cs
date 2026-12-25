using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>Loads a WAV audio file into an <see cref="AudioPayload"/> via <see cref="IMediaCodecService"/> (A-03, A-20).</summary>
public sealed class LoadAudioNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.load_audio";
    /// <inheritdoc />
    public override string DisplayName => "Load Audio";
    /// <inheritdoc />
    public override string Category => "Audio";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("audio_path", PortTypes.Text, DefaultValue: "")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("audio", PortTypes.Audio)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("audio_path");
        IMediaCodecService codec = context.GetRequiredService<IMediaCodecService>();
        AudioPayload audio = codec.ReadAudio(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio"] = audio };
    }
}

/// <summary>Saves an <see cref="AudioPayload"/> to a PCM16 WAV file via <see cref="IMediaCodecService"/>.</summary>
public sealed class SaveAudioNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.save_audio";
    /// <inheritdoc />
    public override string DisplayName => "Save Audio";
    /// <inheritdoc />
    public override string Category => "Audio";
    /// <inheritdoc />
    public override bool HasSideEffects => true;
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("audio", PortTypes.Audio),
        new("output_path", PortTypes.Text, DefaultValue: "output.wav"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("saved_path", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        AudioPayload audio = context.GetInput<AudioPayload>("audio");
        string outputPath = context.GetInput<string>("output_path");
        if (context.TryGetService<IOutputPathGuard>(out IOutputPathGuard? guard) && guard is not null)
        {
            outputPath = guard.ResolveSafeOutputPath(outputPath);
        }
        IMediaCodecService codec = context.GetRequiredService<IMediaCodecService>();
        string saved = codec.WriteWav(audio, outputPath);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["saved_path"] = saved };
    }
}

/// <summary>Computes duration in seconds and aligned frame count for an <see cref="AudioPayload"/>.</summary>
public sealed class GetAudioDurationNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.get_audio_duration";
    /// <inheritdoc />
    public override string DisplayName => "Get Audio Duration";
    /// <inheritdoc />
    public override string Category => "Audio";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("audio", PortTypes.Audio),
        new("fps", PortTypes.Number, Optional: true, DefaultValue: 25.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("duration_sec", PortTypes.Number),
        new("frame_count", PortTypes.WholeNumber),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        AudioPayload audio = context.GetInput<AudioPayload>("audio");
        float fps = context.TryGetInput("fps", out float f) && f > 0f ? f : 25.0f;
        float duration = (float)audio.DurationSeconds;
        long frames = Math.Max(1L, (long)Math.Round(duration * fps));
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["duration_sec"] = duration,
            ["frame_count"] = frames,
        };
    }
}

/// <summary>Loads an audio encoder (e.g. Whisper-Large-V3) via <see cref="IModelAssetLoader"/> (A-03).</summary>
public sealed class AudioEncoderLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.audio_encoder_loader";
    /// <inheritdoc />
    public override string DisplayName => "Audio Encoder Loader";
    /// <inheritdoc />
    public override string Category => "Loaders";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("model_path", PortTypes.Text, DefaultValue: "", AssetRoot: "audio_encoders")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("audio_encoder", PortTypes.AudioEncoder)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("model_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IAudioEncoderHandle handle = loader.LoadAudioEncoder(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio_encoder"] = handle };
    }
}

/// <summary>Encodes an <see cref="AudioPayload"/> using an <see cref="IAudioEncoderHandle"/> into <see cref="AudioConditioningPayload"/>.</summary>
public sealed class AudioEncodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.audio_encode";
    /// <inheritdoc />
    public override string DisplayName => "Audio Encode";
    /// <inheritdoc />
    public override string Category => "Audio";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("audio_encoder", PortTypes.AudioEncoder),
        new("audio", PortTypes.Audio),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("audio_cond", PortTypes.AudioCond)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IAudioEncoderHandle encoder = context.GetInput<IAudioEncoderHandle>("audio_encoder");
        AudioPayload audio = context.GetInput<AudioPayload>("audio");
        AudioConditioningPayload cond = encoder.Encode(audio);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["audio_cond"] = cond };
    }
}

/// <summary>Packs a batched <see cref="ImagePayload"/> (N frames) + optional <see cref="AudioPayload"/> into a <see cref="VideoPayload"/>.</summary>
public sealed class CreateVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.create_video";
    /// <inheritdoc />
    public override string DisplayName => "Create Video";
    /// <inheritdoc />
    public override string Category => "Video";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("images", PortTypes.Image),
        new("fps", PortTypes.Number, Optional: true, DefaultValue: 25.0f),
        new("audio", PortTypes.Audio, Optional: true),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("video", PortTypes.Video)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ImagePayload images = context.GetInput<ImagePayload>("images");
        float fps = context.TryGetInput("fps", out float f) && f > 0f ? f : 25.0f;
        AudioPayload? audio = context.TryGetInput("audio", out AudioPayload a) ? a : null;
        var video = new VideoPayload(
            FrameCount: images.BatchSize,
            Height: images.Height,
            Width: images.Width,
            Fps: fps,
            FramesNhwc: images.DataNhwc,
            Audio: audio);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["video"] = video };
    }
}

/// <summary>Concatenates two <see cref="VideoPayload"/> clips along the temporal axis (and concatenates audio if present).</summary>
public sealed class ConcatenateVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.concatenate_video";
    /// <inheritdoc />
    public override string DisplayName => "Concatenate Video";
    /// <inheritdoc />
    public override string Category => "Video";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("video_a", PortTypes.Video),
        new("video_b", PortTypes.Video),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("video", PortTypes.Video)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        VideoPayload a = context.GetInput<VideoPayload>("video_a");
        VideoPayload b = context.GetInput<VideoPayload>("video_b");
        if (a.Width != b.Width || a.Height != b.Height)
        {
            throw new InvalidOperationException(
                $"Cannot concatenate videos with mismatched dimensions ({a.Width}x{a.Height} vs {b.Width}x{b.Height}).");
        }

        float[] frames = new float[a.FramesNhwc.Length + b.FramesNhwc.Length];
        a.FramesNhwc.CopyTo(frames, 0);
        b.FramesNhwc.CopyTo(frames, a.FramesNhwc.Length);

        AudioPayload? mergedAudio = (a.Audio, b.Audio) switch
        {
            (AudioPayload aa, AudioPayload ba) when aa.SampleRate == ba.SampleRate && aa.Channels == ba.Channels =>
                ConcatAudio(aa, ba),
            (AudioPayload aa, null) => aa,
            (null, AudioPayload ba) => ba,
            _ => a.Audio,
        };

        var combined = new VideoPayload(
            FrameCount: a.FrameCount + b.FrameCount,
            Height: a.Height,
            Width: a.Width,
            Fps: a.Fps,
            FramesNhwc: frames,
            Audio: mergedAudio);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["video"] = combined };
    }

    private static AudioPayload ConcatAudio(AudioPayload a, AudioPayload b)
    {
        float[] samples = new float[a.SamplesInterleaved.Length + b.SamplesInterleaved.Length];
        a.SamplesInterleaved.CopyTo(samples, 0);
        b.SamplesInterleaved.CopyTo(samples, a.SamplesInterleaved.Length);
        return new AudioPayload(a.SampleRate, a.Channels, samples);
    }
}

/// <summary>Saves a <see cref="VideoPayload"/> to disk via <see cref="IMediaCodecService"/> (pure-.NET AVI or optional ffmpeg MP4).</summary>
public sealed class SaveVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.save_video";
    /// <inheritdoc />
    public override string DisplayName => "Save Video";
    /// <inheritdoc />
    public override string Category => "Video";
    /// <inheritdoc />
    public override bool HasSideEffects => true;
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("video", PortTypes.Video),
        new("output_path", PortTypes.Text, DefaultValue: "output.mp4"),
        new("prefer_mp4", PortTypes.Boolean, Optional: true, DefaultValue: true),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("saved_path", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        VideoPayload video = context.GetInput<VideoPayload>("video");
        string outputPath = context.GetInput<string>("output_path");
        if (context.TryGetService<IOutputPathGuard>(out IOutputPathGuard? guard) && guard is not null)
        {
            outputPath = guard.ResolveSafeOutputPath(outputPath);
        }
        bool preferMp4 = !context.TryGetInput("prefer_mp4", out bool p) || p;
        IMediaCodecService codec = context.GetRequiredService<IMediaCodecService>();
        string saved = codec.WriteVideo(video, outputPath, preferMp4);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["saved_path"] = saved };
    }
}

/// <summary>Splits a <see cref="SigmasPayload"/> at <c>step</c> into high-noise and low-noise sub-schedules (for 2-stage video sampling).</summary>
public sealed class SplitSigmasNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.split_sigmas";
    /// <inheritdoc />
    public override string DisplayName => "Split Sigmas";
    /// <inheritdoc />
    public override string Category => "Sampling";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("sigmas", PortTypes.Sigmas),
        new("step", PortTypes.WholeNumber, DefaultValue: 4L),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("high_sigmas", PortTypes.Sigmas),
        new("low_sigmas", PortTypes.Sigmas),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        SigmasPayload sigmas = context.GetInput<SigmasPayload>("sigmas");
        long stepLong = context.GetInput<long>("step");
        float[] src = sigmas.Values;
        if (src.Length < 2)
        {
            throw new ArgumentException("Sigmas schedule must contain at least 2 entries.", nameof(context));
        }

        int split = (int)Math.Clamp(stepLong, 1, src.Length - 1);
        float[] high = new float[split + 1];
        Array.Copy(src, 0, high, 0, split + 1);
        float[] low = new float[src.Length - split];
        Array.Copy(src, split, low, 0, src.Length - split);

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["high_sigmas"] = new SigmasPayload(high),
            ["low_sigmas"] = new SigmasPayload(low),
        };
    }
}
