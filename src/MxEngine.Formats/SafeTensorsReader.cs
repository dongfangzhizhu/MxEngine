using System.Buffers.Binary;
using System.Text.Json;

namespace MxEngine.Formats;

/// <summary>
/// Metadata for a single tensor entry inside a <c>.safetensors</c> archive.
/// </summary>
public sealed record SafeTensorEntry(
    string Name,
    string DType,
    IReadOnlyList<long> Shape,
    long DataOffsetStart,
    long DataOffsetEnd)
{
    /// <summary>Gets the tensor byte length.</summary>
    public long ByteLength => DataOffsetEnd - DataOffsetStart;
}

/// <summary>
/// Parsed <c>.safetensors</c> header with validated offsets (AGENTS.md A-35).
/// </summary>
public sealed record SafeTensorsHeader(
    long DataBaseOffset,
    IReadOnlyDictionary<string, string> Metadata,
    IReadOnlyDictionary<string, SafeTensorEntry> Tensors);

/// <summary>
/// Streaming header reader for <c>.safetensors</c> files (does not load tensor payloads into managed memory, AGENTS.md A-35).
/// </summary>
public static class SafeTensorsReader
{
    private const ulong MaxHeaderBytes = 256UL * 1024UL * 1024UL;

    /// <summary>Reads and validates the JSON header of a <c>.safetensors</c> file.</summary>
    public static SafeTensorsHeader ReadHeader(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using FileStream fs = File.OpenRead(filePath);
        if (fs.Length < 8)
        {
            throw new InvalidDataException($"Safetensors file too small: {filePath}");
        }

        Span<byte> lenBuf = stackalloc byte[8];
        fs.ReadExactly(lenBuf);
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLen == 0 || headerLen > MaxHeaderBytes || (long)(8UL + headerLen) > fs.Length)
        {
            throw new InvalidDataException($"Invalid safetensors header length {headerLen} in {filePath}");
        }

        byte[] headerBytes = new byte[headerLen];
        fs.ReadExactly(headerBytes);
        long dataBase = 8L + (long)headerLen;
        long payloadSize = fs.Length - dataBase;

        using JsonDocument doc = JsonDocument.Parse(headerBytes);
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        var tensors = new Dictionary<string, SafeTensorEntry>(StringComparer.Ordinal);

        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__")
            {
                if (prop.Value.ValueKind == JsonValueKind.Object)
                {
                    foreach (JsonProperty mp in prop.Value.EnumerateObject())
                    {
                        metadata[mp.Name] = mp.Value.GetString() ?? mp.Value.GetRawText();
                    }
                }
                continue;
            }

            JsonElement elem = prop.Value;
            string dtype = elem.GetProperty("dtype").GetString()
                ?? throw new InvalidDataException($"Missing dtype for tensor '{prop.Name}'.");

            JsonElement shapeElem = elem.GetProperty("shape");
            long[] shape = new long[shapeElem.GetArrayLength()];
            int idx = 0;
            foreach (JsonElement dim in shapeElem.EnumerateArray())
            {
                shape[idx++] = dim.GetInt64();
            }

            JsonElement offsElem = elem.GetProperty("data_offsets");
            if (offsElem.GetArrayLength() != 2)
            {
                throw new InvalidDataException($"Invalid data_offsets for tensor '{prop.Name}'.");
            }

            long start = offsElem[0].GetInt64();
            long end = offsElem[1].GetInt64();
            if (start < 0 || end < start || end > payloadSize)
            {
                throw new InvalidDataException(
                    $"Tensor '{prop.Name}' offsets [{start}, {end}) exceed payload size {payloadSize}.");
            }

            tensors[prop.Name] = new SafeTensorEntry(prop.Name, dtype, shape, start, end);
        }

        return new SafeTensorsHeader(dataBase, metadata, tensors);
    }

    /// <summary>
    /// Reads the raw bytes of a single tensor (used for embedded tokenizer JSON blobs stored as U8 tensors).
    /// </summary>
    public static byte[] ReadTensorBytes(string filePath, string tensorName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        ArgumentException.ThrowIfNullOrWhiteSpace(tensorName);

        SafeTensorsHeader header = ReadHeader(filePath);
        if (!header.Tensors.TryGetValue(tensorName, out SafeTensorEntry? entry))
        {
            throw new KeyNotFoundException($"Tensor '{tensorName}' not found in {filePath}.");
        }

        if (entry.ByteLength > int.MaxValue)
        {
            throw new InvalidDataException($"Tensor '{tensorName}' is too large to read into memory ({entry.ByteLength} bytes).");
        }

        byte[] buffer = new byte[entry.ByteLength];
        using FileStream fs = File.OpenRead(filePath);
        fs.Seek(header.DataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);
        fs.ReadExactly(buffer);
        return buffer;
    }
}
