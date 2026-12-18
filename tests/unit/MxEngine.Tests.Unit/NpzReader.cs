using System.IO.Compression;
using System.Text;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Minimal NumPy <c>.npz</c> reader for golden fixtures (little-endian C-order float32/int64/int32 arrays).
/// </summary>
internal sealed class NpzReader : IDisposable
{
    private readonly ZipArchive _zip;

    public NpzReader(string path)
    {
        _zip = ZipFile.OpenRead(path);
    }

    public bool Contains(string name) => Find(name) is not null;

    private ZipArchiveEntry? Find(string name)
    {
        string entryName = name.EndsWith(".npy", StringComparison.Ordinal) ? name : name + ".npy";
        return _zip.GetEntry(entryName);
    }

    public float[] GetFloat32(string name)
    {
        (int[] shape, byte[] data, string descr) = ReadNpy(name);
        if (descr != "<f4" && descr != "=f4" && descr != "f4")
        {
            throw new InvalidDataException($"'{name}' is not float32 (descr={descr}).");
        }
        int count = 1;
        foreach (int d in shape) count *= d;
        var result = new float[count];
        Buffer.BlockCopy(ReorderIfFortran(data, shape, descr), 0, result, 0, count * sizeof(float));
        return result;
    }

    public long[] GetInt64(string name)
    {
        (int[] shape, byte[] data, string descr) = ReadNpy(name);
        if (descr != "<i8" && descr != "=i8" && descr != "i8")
        {
            throw new InvalidDataException($"'{name}' is not int64 (descr={descr}).");
        }
        int count = 1;
        foreach (int d in shape) count *= d;
        var result = new long[count];
        Buffer.BlockCopy(ReorderIfFortran(data, shape, descr), 0, result, 0, count * sizeof(long));
        return result;
    }

    public int[] GetInt32(string name)
    {
        (int[] shape, byte[] data, string descr) = ReadNpy(name);
        if (descr != "<i4" && descr != "=i4" && descr != "i4")
        {
            throw new InvalidDataException($"'{name}' is not int32 (descr={descr}).");
        }
        int count = 1;
        foreach (int d in shape) count *= d;
        var result = new int[count];
        Buffer.BlockCopy(ReorderIfFortran(data, shape, descr), 0, result, 0, count * sizeof(int));
        return result;
    }

    public int[] GetShape(string name) => ReadNpy(name).Shape;

    private (int[] Shape, byte[] Data, string Descr) ReadNpy(string name)
    {
        ZipArchiveEntry entry = Find(name) ?? throw new KeyNotFoundException($"npz entry '{name}' not found.");
        using Stream s = entry.Open();
        using var ms = new MemoryStream();
        s.CopyTo(ms);
        byte[] raw = ms.ToArray();
        if (raw.Length < 10 || raw[0] != 0x93 || raw[1] != (byte)'N' || raw[2] != (byte)'U' || raw[3] != (byte)'M'
            || raw[4] != (byte)'P' || raw[5] != (byte)'Y')
        {
            throw new InvalidDataException($"'{name}' is not a .npy payload.");
        }
        int major = raw[6];
        int headerLen;
        int headerStart;
        if (major == 1)
        {
            headerLen = raw[8] | (raw[9] << 8);
            headerStart = 10;
        }
        else
        {
            headerLen = raw[8] | (raw[9] << 8) | (raw[10] << 16) | (raw[11] << 24);
            headerStart = 12;
        }
        string header = Encoding.ASCII.GetString(raw, headerStart, headerLen);
        string descr = ExtractField(header, "'descr'", 0);
        string shapeText = ExtractShape(header);
        int[] shape = ParseShape(shapeText);
        bool fortranOrder = header.Contains("'fortran_order': True", StringComparison.Ordinal);
        byte[] data = new byte[raw.Length - headerStart - headerLen];
        Buffer.BlockCopy(raw, headerStart + headerLen, data, 0, data.Length);
        if (fortranOrder) data = FortranToC(data, shape, descr);
        return (shape, data, descr);
    }

    /// <summary>Converts Fortran-order (column-major) element bytes into C-order.</summary>
    private static byte[] FortranToC(byte[] data, int[] shape, string descr)
    {
        int elemSize = descr switch
        {
            "<f4" or "=f4" or "f4" or "<i4" or "=i4" or "i4" => 4,
            "<i8" or "=i8" or "i8" or "<f8" or "=f8" or "f8" => 8,
            _ => throw new InvalidDataException($"Unsupported dtype '{descr}' for Fortran-order array."),
        };
        int rank = shape.Length;
        int count = 1;
        foreach (int d in shape) count *= d;
        var fStrides = new int[rank];
        int acc = 1;
        for (int d = 0; d < rank; d++)
        {
            fStrides[d] = acc;
            acc *= shape[d];
        }
        var result = new byte[count * elemSize];
        var idx = new int[rank];
        for (int ci = 0; ci < count; ci++)
        {
            int rem = ci;
            for (int d = rank - 1; d >= 0; d--)
            {
                idx[d] = rem % shape[d];
                rem /= shape[d];
            }
            int fi = 0;
            for (int d = 0; d < rank; d++) fi += idx[d] * fStrides[d];
            Buffer.BlockCopy(data, fi * elemSize, result, ci * elemSize, elemSize);
        }
        return result;
    }

    private static byte[] ReorderIfFortran(byte[] data, int[] shape, string descr) => data;

    private static string ExtractField(string header, string key, int skip)
    {
        int idx = header.IndexOf(key, StringComparison.Ordinal);
        if (idx < 0) throw new InvalidDataException($"npy header missing {key}: {header}");
        int colon = header.IndexOf(':', idx + key.Length);
        int start = colon + 1;
        while (start < header.Length && header[start] == ' ') start++;
        if (start < header.Length && header[start] == '\'')
        {
            int end = header.IndexOf('\'', start + 1);
            return header.Substring(start + 1, end - start - 1);
        }
        int stop = start;
        while (stop < header.Length && header[stop] != ',') stop++;
        return header.Substring(start, stop - start).Trim();
    }

    private static string ExtractShape(string header)
    {
        int idx = header.IndexOf("'shape'", StringComparison.Ordinal);
        if (idx < 0) throw new InvalidDataException($"npy header missing 'shape': {header}");
        int open = header.IndexOf('(', idx);
        int close = header.IndexOf(')', open);
        return header.Substring(open + 1, close - open - 1);
    }

    private static int[] ParseShape(string text)
    {
        string trimmed = text.Trim();
        if (trimmed.Length == 0) return Array.Empty<int>();
        string[] parts = trimmed.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++) shape[i] = int.Parse(parts[i], System.Globalization.CultureInfo.InvariantCulture);
        return shape;
    }

    public void Dispose() => _zip.Dispose();
}
