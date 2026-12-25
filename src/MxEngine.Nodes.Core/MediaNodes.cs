using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>Loads a WAV audio file into an <see cref="AudioPayload"/> via <see cref="IMediaCodecService"/> (A-03, A-20).</summary>
[MxNode("core.load_audio", "Load Audio", "Audio")]
[MxInput("audio_path", PortTypes.Text, Default = "")]
[MxOutput("audio", PortTypes.Audio)]
public sealed partial class LoadAudioNode : NodeBase
{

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
[MxNode("core.save_audio", "Save Audio", "Audio", SideEffects = true)]
[MxInput("audio", PortTypes.Audio)]
[MxInput("output_path", PortTypes.Text, Default = "output.wav")]
[MxOutput("saved_path", PortTypes.Text)]
public sealed partial class SaveAudioNode : NodeBase
{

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
[MxNode("core.get_audio_duration", "Get Audio Duration", "Audio")]
[MxInput("audio", PortTypes.Audio)]
[MxInput("fps", PortTypes.Number, Optional = true, Default = 25.0f)]
[MxOutput("duration_sec", PortTypes.Number)]
[MxOutput("frame_count", PortTypes.WholeNumber)]
public sealed partial class GetAudioDurationNode : NodeBase
{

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
[MxNode("core.audio_encoder_loader", "Audio Encoder Loader", "Loaders")]
[MxInput("model_path", PortTypes.Text, Default = "", AssetRoot = "audio_encoders")]
[MxOutput("audio_encoder", PortTypes.AudioEncoder)]
public sealed partial class AudioEncoderLoaderNode : NodeBase
{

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
[MxNode("core.audio_encode", "Audio Encode", "Audio")]
[MxInput("audio_encoder", PortTypes.AudioEncoder)]
[MxInput("audio", PortTypes.Audio)]
[MxOutput("audio_cond", PortTypes.AudioCond)]
public sealed partial class AudioEncodeNode : NodeBase
{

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
[MxNode("core.create_video", "Create Video", "Video")]
[MxInput("images", PortTypes.Image)]
[MxInput("fps", PortTypes.Number, Optional = true, Default = 25.0f)]
[MxInput("audio", PortTypes.Audio, Optional = true)]
[MxOutput("video", PortTypes.Video)]
public sealed partial class CreateVideoNode : NodeBase
{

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
[MxNode("core.concatenate_video", "Concatenate Video", "Video")]
[MxInput("video_a", PortTypes.Video)]
[MxInput("video_b", PortTypes.Video)]
[MxOutput("video", PortTypes.Video)]
public sealed partial class ConcatenateVideoNode : NodeBase
{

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
[MxNode("core.save_video", "Save Video", "Video", SideEffects = true)]
[MxInput("video", PortTypes.Video)]
[MxInput("output_path", PortTypes.Text, Default = "output.mp4")]
[MxInput("prefer_mp4", PortTypes.Boolean, Optional = true, Default = true)]
[MxOutput("saved_path", PortTypes.Text)]
public sealed partial class SaveVideoNode : NodeBase
{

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
[MxNode("core.split_sigmas", "Split Sigmas", "Sampling")]
[MxInput("sigmas", PortTypes.Sigmas)]
[MxInput("step", PortTypes.WholeNumber, Default = 4L)]
[MxOutput("high_sigmas", PortTypes.Sigmas)]
[MxOutput("low_sigmas", PortTypes.Sigmas)]
public sealed partial class SplitSigmasNode : NodeBase
{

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
