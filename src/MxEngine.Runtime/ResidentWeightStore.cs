using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Immutable resident GPU weight store backed by <see cref="MxMemPool.Weight"/> (AGENTS.md A-32, A-33, A-35).
/// Loads tensors via streaming pinned staging without buffering the full checkpoint in managed memory.
/// </summary>
public sealed class ResidentWeightStore : IWeightProvider, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly Dictionary<string, IntPtr> _deviceBuffers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, byte[]> _smallMetadataTensors = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <inheritdoc />
    public string ModelFingerprint { get; }

    /// <summary>Gets the parsed safetensors header.</summary>
    public SafeTensorsHeader Header { get; }

    /// <summary>Gets the total bytes uploaded to <see cref="MxMemPool.Weight"/>.</summary>
    public ulong TotalUploadedBytes { get; }

    private ResidentWeightStore(
        MxContextHandle ctx,
        SafeTensorsHeader header,
        string fingerprint,
        Dictionary<string, IntPtr> deviceBuffers,
        Dictionary<string, byte[]> smallMetadataTensors,
        ulong totalUploadedBytes)
    {
        _ctx = ctx;
        Header = header;
        ModelFingerprint = fingerprint;
        _deviceBuffers = deviceBuffers;
        _smallMetadataTensors = smallMetadataTensors;
        TotalUploadedBytes = totalUploadedBytes;
    }

    /// <summary>
    /// Streams a <c>.safetensors</c> checkpoint into GPU <see cref="MxMemPool.Weight"/> via a reusable pinned staging buffer (A-35).
    /// Tensors ending in <c>.comfy_quant</c> are kept on host for metadata parsing (A-36).
    /// </summary>
    public static ResidentWeightStore LoadFromSafeTensors(
        MxContextHandle ctx,
        string filePath,
        ulong stagingBytes = 32UL * 1024UL * 1024UL,
        Func<string, bool>? tensorFilter = null)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
        var deviceBuffers = new Dictionary<string, IntPtr>(header.Tensors.Count, StringComparer.Ordinal);
        var metadataTensors = new Dictionary<string, byte[]>(StringComparer.Ordinal);

        // Compute deterministic header fingerprint
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string k in header.Tensors.Keys.OrderBy(static s => s, StringComparer.Ordinal))
        {
            SafeTensorEntry e = header.Tensors[k];
            sha.AppendData(Encoding.UTF8.GetBytes($"{k}:{e.DType}:{string.Join(',', e.Shape)}:{e.ByteLength};"));
        }
        string fingerprint = Convert.ToHexString(sha.GetHashAndReset());

        MxStatus st = MxNativeMethods.BufAlloc(ctx, MxMemPool.PinnedStaging, stagingBytes, out IntPtr stagingBuf);
        if (st != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Failed to allocate pinned staging buffer: {st} ({MxNativeMethods.GetLastError()})");
        }

        ulong totalUploaded = 0;
        try
        {
            st = MxNativeMethods.BufHostPtr(stagingBuf, out IntPtr stagingHostPtr);
            if (st != MxStatus.Ok)
            {
                throw new InvalidOperationException($"Failed to get pinned host pointer: {st}");
            }

            using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1024 * 1024, FileOptions.SequentialScan);
            // Sort by file offset for optimal sequential disk I/O
            foreach (SafeTensorEntry entry in header.Tensors.Values.OrderBy(static e => e.DataOffsetStart))
            {
                if (tensorFilter is not null && !tensorFilter(entry.Name))
                {
                    continue;
                }

                fs.Seek(header.DataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);

                if (entry.Name.EndsWith(".comfy_quant", StringComparison.Ordinal))
                {
                    byte[] raw = new byte[entry.ByteLength];
                    fs.ReadExactly(raw);
                    metadataTensors[entry.Name] = raw;
                    continue;
                }

                if (entry.ByteLength == 0)
                {
                    continue;
                }

                st = MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)entry.ByteLength, out IntPtr dBuf);
                if (st != MxStatus.Ok)
                {
                    throw new InvalidOperationException(
                        $"Failed to allocate {entry.ByteLength} B in Weight pool for '{entry.Name}': {st} ({MxNativeMethods.GetLastError()})");
                }
                deviceBuffers[entry.Name] = dBuf;

                long remaining = entry.ByteLength;
                ulong dstOffset = 0;
                while (remaining > 0)
                {
                    long chunk = Math.Min(remaining, (long)stagingBytes);
                    MxNativeMethods.CopyStreamToPinned(fs, stagingHostPtr, chunk);
                    st = MxNativeMethods.BufCopyH2DAsync(ctx, dBuf, stagingHostPtr, (ulong)chunk, dstOffset);
                    if (st != MxStatus.Ok)
                    {
                        throw new InvalidOperationException($"H2D copy failed for '{entry.Name}': {st} ({MxNativeMethods.GetLastError()})");
                    }
                    // Sync chunk before reusing staging buffer
                    st = MxNativeMethods.ContextSync(ctx);
                    if (st != MxStatus.Ok)
                    {
                        throw new InvalidOperationException($"Stream sync failed during upload of '{entry.Name}': {st}");
                    }
                    remaining -= chunk;
                    dstOffset += (ulong)chunk;
                }

                totalUploaded += (ulong)entry.ByteLength;
            }
        }
        catch
        {
            foreach (IntPtr b in deviceBuffers.Values)
            {
                _ = MxNativeMethods.BufFree(ctx, b);
            }
            throw;
        }
        finally
        {
            _ = MxNativeMethods.BufFree(ctx, stagingBuf);
        }

        return new ResidentWeightStore(ctx, header, fingerprint, deviceBuffers, metadataTensors, totalUploaded);
    }

    /// <summary>Checks whether a weight tensor was loaded into GPU memory.</summary>
    public bool HasWeight(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _deviceBuffers.ContainsKey(name);
    }

    /// <summary>Gets the GPU buffer handle for a required weight tensor.</summary>
    public IntPtr GetRequiredWeight(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_deviceBuffers.TryGetValue(name, out IntPtr buf))
        {
            throw new KeyNotFoundException($"Required weight tensor '{name}' not found in ResidentWeightStore.");
        }
        return buf;
    }

    /// <summary>Attempts to get raw bytes of a <c>.comfy_quant</c> metadata tensor.</summary>
    public bool TryGetMetadataBytes(string name, out byte[] bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _smallMetadataTensors.TryGetValue(name, out bytes!);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IntPtr buf in _deviceBuffers.Values)
        {
            _ = MxNativeMethods.BufFree(_ctx, buf);
        }
        _deviceBuffers.Clear();
    }
}
