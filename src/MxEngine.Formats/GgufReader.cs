using System.Text;

namespace MxEngine.Formats;

/// <summary>GGML tensor quantization type IDs in GGUF v2/v3 files.</summary>
public enum GgmlType : uint
{
    /// <summary>32-bit IEEE floating point.</summary>
    F32 = 0,
    /// <summary>16-bit IEEE floating point.</summary>
    F16 = 1,
    /// <summary>4-bit legacy quantization (type 0).</summary>
    Q40 = 2,
    /// <summary>4-bit legacy quantization with min (type 1).</summary>
    Q41 = 3,
    /// <summary>5-bit legacy quantization (type 0).</summary>
    Q50 = 6,
    /// <summary>5-bit legacy quantization with min (type 1).</summary>
    Q51 = 7,
    /// <summary>8-bit legacy quantization (type 0).</summary>
    Q80 = 8,
    /// <summary>8-bit legacy quantization with sum (type 1).</summary>
    Q81 = 9,
    /// <summary>2-bit K-quant super-block.</summary>
    Q2K = 10,
    /// <summary>3-bit K-quant super-block.</summary>
    Q3K = 11,
    /// <summary>4-bit K-quant super-block (256 elements, 144 bytes).</summary>
    Q4K = 12,
    /// <summary>5-bit K-quant super-block (256 elements, 176 bytes).</summary>
    Q5K = 13,
    /// <summary>6-bit K-quant super-block (256 elements, 210 bytes).</summary>
    Q6K = 14,
    /// <summary>8-bit K-quant super-block.</summary>
    Q8K = 15,
    /// <summary>16-bit brain floating point.</summary>
    BF16 = 30,
}

/// <summary>Descriptor for a single tensor entry inside a GGUF file.</summary>
public sealed record GgufTensorEntry(
    string Name,
    ulong[] Dimensions,
    GgmlType Type,
    ulong OffsetBytes)
{
    /// <summary>Total element count across all dimensions.</summary>
    public long ElementCount
    {
        get
        {
            long n = 1;
            foreach (ulong d in Dimensions) n *= (long)d;
            return n;
        }
    }

    /// <summary>Computes exact encoded byte length for supported GGML types.</summary>
    public long ByteLength => Type switch
    {
        GgmlType.F32 => ElementCount * 4,
        GgmlType.F16 or GgmlType.BF16 => ElementCount * 2,
        GgmlType.Q40 => (ElementCount / 32) * 18,
        GgmlType.Q2K => (ElementCount / 256) * 84,
        GgmlType.Q3K => (ElementCount / 256) * 110,
        GgmlType.Q4K => (ElementCount / 256) * 144,
        GgmlType.Q6K => (ElementCount / 256) * 210,
        GgmlType.Q5K => (ElementCount / 256) * 176,
        GgmlType.Q80 => (ElementCount / 32) * 34,
        _ => ElementCount,
    };
}

/// <summary>Parsed GGUF v2/v3 header with tensor table and aligned data base offset.</summary>
public sealed record GgufHeader(
    uint Version,
    ulong Alignment,
    long DataBaseOffset,
    IReadOnlyDictionary<string, object?> Metadata,
    IReadOnlyDictionary<string, GgufTensorEntry> Tensors);

/// <summary>
/// Pure-managed, zero-dependency GGUF v2/v3 binary header reader (AGENTS.md C-01, C-04, C-21).
/// Streams metadata and tensor descriptors without buffering multi-gigabyte weight files.
/// </summary>
public static class GgufReader
{
    private const uint GgufMagic = 0x46554747u; // "GGUF" little-endian

    /// <summary>Reads the GGUF header, metadata KV pairs, and tensor table from <paramref name="filePath"/>.</summary>
    public static GgufHeader ReadHeader(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 65536);
        using BinaryReader br = new(fs, Encoding.UTF8, leaveOpen: true);

        uint magic = br.ReadUInt32();
        if (magic != GgufMagic)
        {
            throw new InvalidDataException($"File '{filePath}' is not a valid GGUF file (magic=0x{magic:X8}).");
        }

        uint version = br.ReadUInt32();
        if (version is < 2 or > 3)
        {
            throw new NotSupportedException($"Unsupported GGUF version {version} (expected 2 or 3).");
        }

        ulong tensorCount = br.ReadUInt64();
        ulong metadataKvCount = br.ReadUInt64();

        var metadata = new Dictionary<string, object?>(StringComparer.Ordinal);
        ulong alignment = 32;

        for (ulong i = 0; i < metadataKvCount; i++)
        {
            string key = ReadString(br);
            uint valType = br.ReadUInt32();
            object? val = ReadValue(br, valType, skipLargeArrays: true);
            if (key == "general.alignment" && val is uint a && a > 0) alignment = a;
            if (val is not null) metadata[key] = val;
        }

        var tensors = new Dictionary<string, GgufTensorEntry>((int)Math.Min(tensorCount, int.MaxValue), StringComparer.Ordinal);
        for (ulong i = 0; i < tensorCount; i++)
        {
            string name = ReadString(br);
            uint nDims = br.ReadUInt32();
            ulong[] dims = new ulong[nDims];
            for (uint d = 0; d < nDims; d++) dims[d] = br.ReadUInt64();
            GgmlType type = (GgmlType)br.ReadUInt32();
            ulong offset = br.ReadUInt64();
            tensors[name] = new GgufTensorEntry(name, dims, type, offset);
        }

        long pos = fs.Position;
        long align = (long)alignment;
        long dataBaseOffset = (pos + align - 1) / align * align;

        return new GgufHeader(version, alignment, dataBaseOffset, metadata, tensors);
    }

    private static string ReadString(BinaryReader br)
    {
        ulong len = br.ReadUInt64();
        if (len > 64UL * 1024UL * 1024UL)
        {
            throw new InvalidDataException($"GGUF string length {len} exceeds sanity limit.");
        }
        byte[] bytes = br.ReadBytes((int)len);
        return Encoding.UTF8.GetString(bytes);
    }

    private static object? ReadValue(BinaryReader br, uint valType, bool skipLargeArrays)
    {
        return valType switch
        {
            0 => br.ReadByte(),
            1 => br.ReadSByte(),
            2 => br.ReadUInt16(),
            3 => br.ReadInt16(),
            4 => br.ReadUInt32(),
            5 => br.ReadInt32(),
            6 => br.ReadSingle(),
            7 => br.ReadByte() != 0,
            8 => ReadString(br),
            9 => ReadArray(br, skipLargeArrays),
            10 => br.ReadUInt64(),
            11 => br.ReadInt64(),
            12 => br.ReadDouble(),
            _ => throw new InvalidDataException($"Unknown GGUF metadata value type {valType}."),
        };
    }

    private static object? ReadArray(BinaryReader br, bool skipLargeArrays)
    {
        uint elemType = br.ReadUInt32();
        ulong count = br.ReadUInt64();
        if (skipLargeArrays && count > 64)
        {
            // Fast-skip large tokenizer arrays (vocab/merges) without allocating 150K strings during header probe
            int fixedSize = elemType switch
            {
                0 or 1 or 7 => 1,
                2 or 3 => 2,
                4 or 5 or 6 => 4,
                10 or 11 or 12 => 8,
                _ => -1,
            };
            if (fixedSize > 0)
            {
                br.BaseStream.Seek((long)count * fixedSize, SeekOrigin.Current);
                return $"[array<{elemType}> len={count}]";
            }
            for (ulong i = 0; i < count; i++) _ = ReadValue(br, elemType, skipLargeArrays: true);
            return $"[array<{elemType}> len={count}]";
        }

        object?[] arr = new object?[count];
        for (ulong i = 0; i < count; i++) arr[i] = ReadValue(br, elemType, skipLargeArrays);
        return arr;
    }
}
