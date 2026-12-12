using System.Buffers.Binary;
using System.Text;

namespace MxEngine.Formats;

/// <summary>
/// Pure-managed, zero-dependency RIFF WAV audio reader/writer and linear resampler (AGENTS.md C-04, C-06).
/// Supports 16-bit PCM, 24-bit PCM, and 32-bit IEEE float WAV files.
/// </summary>
public static class WavCodec
{
    /// <summary>Reads a WAV file into normalized interleaved FP32 samples in [-1, 1].</summary>
    public static (int SampleRate, int Channels, float[] Samples) Read(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        byte[] bytes = File.ReadAllBytes(filePath);
        if (bytes.Length < 44 ||
            !Encoding.ASCII.GetString(bytes, 0, 4).Equals("RIFF", StringComparison.Ordinal) ||
            !Encoding.ASCII.GetString(bytes, 8, 4).Equals("WAVE", StringComparison.Ordinal))
        {
            throw new InvalidDataException($"File '{filePath}' is not a valid RIFF/WAVE file.");
        }

        int audioFormat = 0, channels = 0, sampleRate = 0, bitsPerSample = 0;
        ReadOnlySpan<byte> dataChunk = default;
        bool foundFmt = false, foundData = false;

        int pos = 12;
        while (pos + 8 <= bytes.Length)
        {
            string chunkId = Encoding.ASCII.GetString(bytes, pos, 4);
            int chunkSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos + 4, 4));
            pos += 8;
            if (chunkSize < 0 || pos + chunkSize > bytes.Length) break;

            if (chunkId == "fmt ")
            {
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos + 2, 2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos + 4, 4));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos + 14, 2));
                foundFmt = true;
            }
            else if (chunkId == "data")
            {
                dataChunk = bytes.AsSpan(pos, chunkSize);
                foundData = true;
            }

            pos += chunkSize + (chunkSize & 1); // RIFF word alignment
        }

        if (!foundFmt || !foundData || channels <= 0 || sampleRate <= 0)
        {
            throw new InvalidDataException($"WAV file '{filePath}' missing required fmt/data chunks.");
        }

        float[] samples;
        if (audioFormat == 1 && bitsPerSample == 16)
        {
            int count = dataChunk.Length / 2;
            samples = new float[count];
            for (int i = 0; i < count; i++)
            {
                samples[i] = BinaryPrimitives.ReadInt16LittleEndian(dataChunk.Slice(i * 2, 2)) / 32768.0f;
            }
        }
        else if (audioFormat == 1 && bitsPerSample == 24)
        {
            int count = dataChunk.Length / 3;
            samples = new float[count];
            for (int i = 0; i < count; i++)
            {
                int b0 = dataChunk[i * 3];
                int b1 = dataChunk[i * 3 + 1];
                int b2 = dataChunk[i * 3 + 2];
                int v = b0 | (b1 << 8) | (b2 << 16);
                if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
                samples[i] = v / 8388608.0f;
            }
        }
        else if (audioFormat == 3 && bitsPerSample == 32)
        {
            int count = dataChunk.Length / 4;
            samples = new float[count];
            for (int i = 0; i < count; i++)
            {
                samples[i] = BinaryPrimitives.ReadSingleLittleEndian(dataChunk.Slice(i * 4, 4));
            }
        }
        else
        {
            throw new NotSupportedException($"Unsupported WAV format={audioFormat}, bitsPerSample={bitsPerSample}.");
        }

        return (sampleRate, channels, samples);
    }

    /// <summary>Writes normalized interleaved FP32 samples to a standard 16-bit PCM WAV file.</summary>
    public static void WritePcm16(string filePath, int sampleRate, int channels, ReadOnlySpan<float> samples)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string? dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        int dataBytes = samples.Length * 2;
        int byteRate = sampleRate * channels * 2;
        short blockAlign = (short)(channels * 2);

        using FileStream fs = new(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> hdr = stackalloc byte[44];
        "RIFF"u8.CopyTo(hdr[0..4]);
        BinaryPrimitives.WriteInt32LittleEndian(hdr[4..8], 36 + dataBytes);
        "WAVE"u8.CopyTo(hdr[8..12]);
        "fmt "u8.CopyTo(hdr[12..16]);
        BinaryPrimitives.WriteInt32LittleEndian(hdr[16..20], 16);
        BinaryPrimitives.WriteInt16LittleEndian(hdr[20..22], 1); // PCM
        BinaryPrimitives.WriteInt16LittleEndian(hdr[22..24], (short)channels);
        BinaryPrimitives.WriteInt32LittleEndian(hdr[24..28], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(hdr[28..32], byteRate);
        BinaryPrimitives.WriteInt16LittleEndian(hdr[32..34], blockAlign);
        BinaryPrimitives.WriteInt16LittleEndian(hdr[34..36], 16);
        "data"u8.CopyTo(hdr[36..40]);
        BinaryPrimitives.WriteInt32LittleEndian(hdr[40..44], dataBytes);
        fs.Write(hdr);

        byte[] pcm = new byte[dataBytes];
        for (int i = 0; i < samples.Length; i++)
        {
            float clamped = Math.Clamp(samples[i], -1.0f, 1.0f);
            short q = (short)MathF.Round(clamped * 32767.0f);
            BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i * 2, 2), q);
        }
        fs.Write(pcm);
    }

    /// <summary>Converts interleaved audio to mono and resamples linearly to <paramref name="targetSampleRate"/> (e.g. 16000 Hz for Whisper).</summary>
    public static float[] ToMonoResampled(ReadOnlySpan<float> interleaved, int channels, int srcSampleRate, int targetSampleRate)
    {
        if (channels <= 0 || srcSampleRate <= 0 || targetSampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(srcSampleRate));
        }

        int srcFrames = interleaved.Length / channels;
        float[] mono = new float[srcFrames];
        float invCh = 1.0f / channels;
        for (int i = 0; i < srcFrames; i++)
        {
            float sum = 0.0f;
            int baseIdx = i * channels;
            for (int c = 0; c < channels; c++) sum += interleaved[baseIdx + c];
            mono[i] = sum * invCh;
        }

        if (srcSampleRate == targetSampleRate || srcFrames <= 1)
        {
            return mono;
        }

        int dstFrames = Math.Max(1, (int)Math.Round((double)srcFrames * targetSampleRate / srcSampleRate));
        float[] resampled = new float[dstFrames];
        double ratio = (double)(srcFrames - 1) / Math.Max(1, dstFrames - 1);
        for (int i = 0; i < dstFrames; i++)
        {
            double pos = i * ratio;
            int idx0 = (int)pos;
            int idx1 = Math.Min(idx0 + 1, srcFrames - 1);
            float frac = (float)(pos - idx0);
            resampled[i] = mono[idx0] * (1.0f - frac) + mono[idx1] * frac;
        }
        return resampled;
    }
}
