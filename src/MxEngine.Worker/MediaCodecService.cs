using System.Diagnostics;
using System.Text.Json;
using MxEngine.Formats;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

/// <summary>
/// Host implementation of <see cref="IMediaCodecService"/> backed by pure-managed
/// <see cref="WavCodec"/> and <see cref="AviVideoWriter"/> (zero third-party deps, C-04),
/// with optional system <c>ffmpeg</c> CLI fallback for MP4 transcoding and lossy audio encoding (E-11).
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
    public string WriteAudio(AudioPayload audio, string outputPath, AudioWriteOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

        string format = options?.Format ?? string.Empty;
        if (string.IsNullOrWhiteSpace(format))
        {
            format = Path.GetExtension(outputPath).TrimStart('.').ToLowerInvariant();
        }
        if (string.IsNullOrEmpty(format) || string.Equals(format, AudioFormats.Wav, StringComparison.OrdinalIgnoreCase))
        {
            return WriteWav(audio, outputPath);
        }

        bool knownLossy = string.Equals(format, AudioFormats.Mp3, StringComparison.OrdinalIgnoreCase) ||
                          string.Equals(format, AudioFormats.Flac, StringComparison.OrdinalIgnoreCase) ||
                          string.Equals(format, AudioFormats.Opus, StringComparison.OrdinalIgnoreCase);
        if (knownLossy)
        {
            string tempWav = Path.Combine(Path.GetTempPath(), $"mxengine_audio_{Guid.NewGuid():N}.wav");
            try
            {
                WriteWav(audio, tempWav);
                if (TryEncodeWithFfmpeg(format, options, tempWav, outputPath) && File.Exists(outputPath))
                {
                    return outputPath;
                }
            }
            finally
            {
                try { File.Delete(tempWav); } catch (IOException) { /* temp cleanup best effort */ }
            }
        }

        // AGENTS.md C-18: never silently fall back to another container; log structured degradation and throw.
        Console.Error.WriteLine(JsonSerializer.Serialize(new
        {
            @event = "media_codec_unsupported",
            format,
            output_path = outputPath,
            reason = knownLossy ? "ffmpeg_unavailable_or_failed" : "unknown_format",
        }));
        throw new NotSupportedException(
            $"Audio format '{format}' could not be encoded: system 'ffmpeg' is unavailable or failed. " +
            "Refusing to silently fall back to WAV (AGENTS.md C-18).");
    }

    private static bool TryEncodeWithFfmpeg(string format, AudioWriteOptions? options, string wavPath, string outputPath)
    {
        string codecArgs;
        if (string.Equals(format, AudioFormats.Mp3, StringComparison.OrdinalIgnoreCase))
        {
            if (options?.BitrateKbps is > 0)
            {
                codecArgs = $"-c:a libmp3lame -b:a {options.BitrateKbps.Value}k";
            }
            else
            {
                int vbrLevel = ParseMp3VbrLevel(options?.Quality);
                codecArgs = $"-c:a libmp3lame -q:a {vbrLevel}";
            }
        }
        else if (string.Equals(format, AudioFormats.Flac, StringComparison.OrdinalIgnoreCase))
        {
            codecArgs = "-c:a flac";
        }
        else
        {
            int bitrate = options?.BitrateKbps is > 0 ? options.BitrateKbps.Value : 128;
            codecArgs = $"-c:a libopus -b:a {bitrate}k";
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "ffmpeg",
                Arguments = $"-y -i \"{wavPath}\" {codecArgs} \"{outputPath}\"",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using Process? proc = Process.Start(psi);
            if (proc is null) return false;
            proc.WaitForExit(120_000);
            return proc.ExitCode == 0;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
        {
            return false;
        }
    }

    private static int ParseMp3VbrLevel(string? quality)
    {
        if (string.IsNullOrWhiteSpace(quality)) return 2;
        string q = quality.Trim();
        if (q.StartsWith('V') || q.StartsWith('v'))
        {
            q = q[1..];
        }
        return int.TryParse(q, out int level) ? Math.Clamp(level, 0, 9) : 2;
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
