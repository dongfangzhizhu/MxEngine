using MxEngine.Formats;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

/// <summary>
/// Host implementation of <see cref="IMediaCodecService"/> backed by pure-managed
/// <see cref="WavCodec"/> and <see cref="AviVideoWriter"/> (zero third-party deps, C-04),
/// with optional system <c>ffmpeg</c> CLI fallback for MP4 transcoding.
/// </summary>
public sealed class DefaultMediaCodecService : IMediaCodecService
{
    /// <inheritdoc />
    public AudioPayload ReadAudio(string filePath)
    {
        (int sampleRate, int channels, float[] samples) = WavCodec.Read(filePath);
        return new AudioPayload(sampleRate, channels, samples);
    }

    /// <inheritdoc />
    public string WriteWav(AudioPayload audio, string outputPath)
    {
        ArgumentNullException.ThrowIfNull(audio);
        WavCodec.WritePcm16(outputPath, audio.SampleRate, audio.Channels, audio.SamplesInterleaved);
        return outputPath;
    }

    /// <inheritdoc />
    public string WriteVideo(VideoPayload video, string outputPath, bool preferMp4 = true)
    {
        ArgumentNullException.ThrowIfNull(video);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

        bool wantsMp4 = preferMp4 && outputPath.EndsWith(".mp4", StringComparison.OrdinalIgnoreCase);
        string aviPath = wantsMp4 ? Path.ChangeExtension(outputPath, ".avi") : outputPath;

        AviVideoWriter.WriteAvi(
            aviPath,
            video.FrameCount,
            video.Height,
            video.Width,
            video.Fps,
            video.FramesNhwc,
            video.Audio?.SampleRate ?? 0,
            video.Audio?.Channels ?? 0,
            video.Audio is not null ? video.Audio.SamplesInterleaved : ReadOnlySpan<float>.Empty);

        if (wantsMp4 && AviVideoWriter.TryTranscodeToMp4WithFfmpeg(aviPath, outputPath))
        {
            try { File.Delete(aviPath); } catch { /* keep if locked */ }
            return outputPath;
        }

        return aviPath;
    }
}
