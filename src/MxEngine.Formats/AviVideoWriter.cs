using System.Buffers.Binary;
using System.Diagnostics;

namespace MxEngine.Formats;

/// <summary>
/// Pure-managed, zero-dependency RIFF/AVI video + optional PCM16 audio writer (BGR24 uncompressed),
/// with optional system <c>ffmpeg</c> H.264+AAC MP4 transcode when requested (AGENTS.md C-04, C-06, C-18).
/// </summary>
public static class AviVideoWriter
{
    /// <summary>
    /// Writes NHWC FP32 [0,1] RGB frames (and optional interleaved FP32 audio) to a standard RIFF AVI file.
    /// </summary>
    public static void WriteAvi(
        string outputPath,
        int frameCount,
        int height,
        int width,
        float fps,
        ReadOnlySpan<float> framesNhwc,
        int audioSampleRate = 0,
        int audioChannels = 0,
        ReadOnlySpan<float> audioSamples = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        if (frameCount <= 0 || height <= 0 || width <= 0 || fps <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(frameCount), "Video dimensions and fps must be > 0.");
        }

        string? dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        bool hasAudio = audioSampleRate > 0 && audioChannels > 0 && !audioSamples.IsEmpty;
        int stride = ((width * 3) + 3) & ~3; // 4-byte aligned DIB rows
        int frameBytes = stride * height;
        int microSecPerFrame = (int)Math.Round(1_000_000.0 / fps);

        // Build movi payload in memory-streamed file
        using FileStream fs = new(outputPath, FileMode.Create, FileAccess.Write, FileShare.None);

        // Prepare audio PCM16 bytes if present
        byte[]? audioPcm = null;
        if (hasAudio)
        {
            audioPcm = new byte[audioSamples.Length * 2];
            for (int i = 0; i < audioSamples.Length; i++)
            {
                short q = (short)MathF.Round(Math.Clamp(audioSamples[i], -1.0f, 1.0f) * 32767.0f);
                BinaryPrimitives.WriteInt16LittleEndian(audioPcm.AsSpan(i * 2, 2), q);
            }
        }

        // Write headers + movi using two-pass size patching
        WriteFourCc(fs, "RIFF"u8);
        long riffSizePos = fs.Position;
        WriteInt32(fs, 0);
        WriteFourCc(fs, "AVI "u8);

        // LIST hdrl
        WriteFourCc(fs, "LIST"u8);
        long hdrlSizePos = fs.Position;
        WriteInt32(fs, 0);
        long hdrlStart = fs.Position;
        WriteFourCc(fs, "hdrl"u8);

        // avih (56 bytes)
        WriteFourCc(fs, "avih"u8);
        WriteInt32(fs, 56);
        WriteInt32(fs, microSecPerFrame);
        WriteInt32(fs, (int)(frameBytes * fps));
        WriteInt32(fs, 0);
        WriteInt32(fs, 0x10); // AVIF_HASINDEX
        WriteInt32(fs, frameCount);
        WriteInt32(fs, 0);
        WriteInt32(fs, hasAudio ? 2 : 1);
        WriteInt32(fs, frameBytes);
        WriteInt32(fs, width);
        WriteInt32(fs, height);
        WriteInt32(fs, 0); WriteInt32(fs, 0); WriteInt32(fs, 0); WriteInt32(fs, 0);

        // Video strl
        WriteFourCc(fs, "LIST"u8);
        long vStrlSizePos = fs.Position;
        WriteInt32(fs, 0);
        long vStrlStart = fs.Position;
        WriteFourCc(fs, "strl"u8);

        // strh (56 bytes)
        WriteFourCc(fs, "strh"u8);
        WriteInt32(fs, 56);
        WriteFourCc(fs, "vids"u8);
        WriteFourCc(fs, "DIB "u8);
        WriteInt32(fs, 0); // flags
        WriteInt32(fs, 0); // priority/lang
        WriteInt32(fs, 0); // initial frames
        WriteInt32(fs, 1000); // scale
        WriteInt32(fs, (int)Math.Round(fps * 1000)); // rate
        WriteInt32(fs, 0); // start
        WriteInt32(fs, frameCount);
        WriteInt32(fs, frameBytes);
        WriteInt32(fs, -1); // quality
        WriteInt32(fs, 0); // sample size
        WriteInt16(fs, 0); WriteInt16(fs, 0); WriteInt16(fs, (short)width); WriteInt16(fs, (short)height);

        // strf (BITMAPINFOHEADER, 40 bytes)
        WriteFourCc(fs, "strf"u8);
        WriteInt32(fs, 40);
        WriteInt32(fs, 40);
        WriteInt32(fs, width);
        WriteInt32(fs, height); // bottom-up DIB
        WriteInt16(fs, 1);  // planes
        WriteInt16(fs, 24); // BGR24
        WriteInt32(fs, 0);  // BI_RGB
        WriteInt32(fs, frameBytes);
        WriteInt32(fs, 0); WriteInt32(fs, 0); WriteInt32(fs, 0); WriteInt32(fs, 0);
        PatchSize(fs, vStrlSizePos, fs.Position - vStrlStart);

        // Optional Audio strl
        if (hasAudio && audioPcm is not null)
        {
            WriteFourCc(fs, "LIST"u8);
            long aStrlSizePos = fs.Position;
            WriteInt32(fs, 0);
            long aStrlStart = fs.Position;
            WriteFourCc(fs, "strl"u8);

            int blockAlign = audioChannels * 2;
            int totalAudioFrames = audioPcm.Length / blockAlign;

            WriteFourCc(fs, "strh"u8);
            WriteInt32(fs, 56);
            WriteFourCc(fs, "auds"u8);
            WriteInt32(fs, 0);
            WriteInt32(fs, 0);
            WriteInt32(fs, 0);
            WriteInt32(fs, 0);
            WriteInt32(fs, blockAlign);
            WriteInt32(fs, audioSampleRate * blockAlign);
            WriteInt32(fs, 0);
            WriteInt32(fs, totalAudioFrames);
            WriteInt32(fs, audioPcm.Length);
            WriteInt32(fs, -1);
            WriteInt32(fs, blockAlign);
            WriteInt16(fs, 0); WriteInt16(fs, 0); WriteInt16(fs, 0); WriteInt16(fs, 0);

            WriteFourCc(fs, "strf"u8);
            WriteInt32(fs, 18);
            WriteInt16(fs, 1); // PCM
            WriteInt16(fs, (short)audioChannels);
            WriteInt32(fs, audioSampleRate);
            WriteInt32(fs, audioSampleRate * blockAlign);
            WriteInt16(fs, (short)blockAlign);
            WriteInt16(fs, 16);
            WriteInt16(fs, 0);
            PatchSize(fs, aStrlSizePos, fs.Position - aStrlStart);
        }

        PatchSize(fs, hdrlSizePos, fs.Position - hdrlStart);

        // LIST movi
        WriteFourCc(fs, "LIST"u8);
        long moviSizePos = fs.Position;
        WriteInt32(fs, 0);
        long moviStart = fs.Position;
        WriteFourCc(fs, "movi"u8);

        var idxEntries = new List<(string FourCc, int Offset, int Size)>(frameCount + 1);
        byte[] dibFrame = new byte[frameBytes];
        for (int f = 0; f < frameCount; f++)
        {
            int relOff = (int)(fs.Position - moviStart);
            WriteFourCc(fs, "00db"u8);
            WriteInt32(fs, frameBytes);

            int framePixelBase = f * height * width * 3;
            for (int y = 0; y < height; y++)
            {
                int dstRow = (height - 1 - y) * stride; // bottom-up BGR24
                int srcRow = framePixelBase + y * width * 3;
                for (int x = 0; x < width; x++)
                {
                    dibFrame[dstRow + x * 3 + 0] = (byte)MathF.Round(Math.Clamp(framesNhwc[srcRow + x * 3 + 2], 0f, 1f) * 255f); // B
                    dibFrame[dstRow + x * 3 + 1] = (byte)MathF.Round(Math.Clamp(framesNhwc[srcRow + x * 3 + 1], 0f, 1f) * 255f); // G
                    dibFrame[dstRow + x * 3 + 2] = (byte)MathF.Round(Math.Clamp(framesNhwc[srcRow + x * 3 + 0], 0f, 1f) * 255f); // R
                }
            }
            fs.Write(dibFrame);
            idxEntries.Add(("00db", relOff, frameBytes));
        }

        if (hasAudio && audioPcm is not null)
        {
            int relOff = (int)(fs.Position - moviStart);
            WriteFourCc(fs, "01wb"u8);
            WriteInt32(fs, audioPcm.Length);
            fs.Write(audioPcm);
            if ((audioPcm.Length & 1) != 0) fs.WriteByte(0);
            idxEntries.Add(("01wb", relOff, audioPcm.Length));
        }

        PatchSize(fs, moviSizePos, fs.Position - moviStart);

        // idx1 index chunk
        WriteFourCc(fs, "idx1"u8);
        WriteInt32(fs, idxEntries.Count * 16);
        foreach ((string cc, int off, int sz) in idxEntries)
        {
            WriteFourCc(fs, System.Text.Encoding.ASCII.GetBytes(cc));
            WriteInt32(fs, 0x10); // AVIIF_KEYFRAME
            WriteInt32(fs, off);
            WriteInt32(fs, sz);
        }

        PatchSize(fs, riffSizePos, fs.Position - (riffSizePos + 4));
    }

    /// <summary>
    /// Attempts to transcode a pure-.NET AVI file to H.264/AAC MP4 using system <c>ffmpeg</c> CLI if available.
    /// Returns true if MP4 was written; false if ffmpeg is unavailable (caller keeps pure-.NET AVI explicitly per C-18).
    /// </summary>
    public static bool TryTranscodeToMp4WithFfmpeg(string aviPath, string mp4Path)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "ffmpeg",
                Arguments = $"-y -i \"{aviPath}\" -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac -shortest \"{mp4Path}\"",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using Process? proc = Process.Start(psi);
            if (proc is null) return false;
            proc.WaitForExit(120_000);
            return proc.ExitCode == 0 && File.Exists(mp4Path);
        }
        catch
        {
            return false;
        }
    }

    private static void WriteFourCc(Stream s, ReadOnlySpan<byte> cc) => s.Write(cc);

    private static void WriteInt32(Stream s, int v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(b, v);
        s.Write(b);
    }

    private static void WriteInt16(Stream s, short v)
    {
        Span<byte> b = stackalloc byte[2];
        BinaryPrimitives.WriteInt16LittleEndian(b, v);
        s.Write(b);
    }

    private static void PatchSize(Stream s, long pos, long size)
    {
        long cur = s.Position;
        s.Seek(pos, SeekOrigin.Begin);
        WriteInt32(s, checked((int)size));
        s.Seek(cur, SeekOrigin.Begin);
    }
}
