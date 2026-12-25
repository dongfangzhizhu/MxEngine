using System.IO.MemoryMappedFiles;
using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Immutable resident GPU weight store backed by a single contiguous <see cref="MxMemPool.Weight"/> arena
/// sliced via <c>mx_buf_slice</c> and uploaded via memory-mapped double-buffered async H2D ring transfers
/// (AGENTS.md A-18, A-32, A-33, A-35; Guide P3-6).
/// </summary>
public sealed class ResidentWeightStore : IWeightProvider, IDisposable
{
    private const ulong AlignmentBytes = 256UL;
    private readonly MxContextHandle _ctx;
    private readonly IntPtr _arenaBuf;
    private readonly Dictionary<string, IntPtr> _deviceBuffers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, byte[]> _smallMetadataTensors = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <inheritdoc />
    public string ModelFingerprint { get; }

    /// <summary>Gets the parsed safetensors header.</summary>
    public SafeTensorsHeader Header { get; }

    /// <summary>Gets the total bytes uploaded to <see cref="MxMemPool.Weight"/>.</summary>
    public ulong TotalUploadedBytes { get; }

    /// <summary>Gets the number of physical GPU Weight-pool allocations used by this store (1 contiguous arena when non-empty).</summary>
    public int PhysicalAllocationCount => _arenaBuf != IntPtr.Zero ? 1 : 0;

    private ResidentWeightStore(
        MxContextHandle ctx,
        IntPtr arenaBuf,
        SafeTensorsHeader header,
        string fingerprint,
        Dictionary<string, IntPtr> deviceBuffers,
        Dictionary<string, byte[]> smallMetadataTensors,
        ulong totalUploadedBytes)
    {
        _ctx = ctx;
        _arenaBuf = arenaBuf;
        Header = header;
        ModelFingerprint = fingerprint;
        _deviceBuffers = deviceBuffers;
        _smallMetadataTensors = smallMetadataTensors;
        TotalUploadedBytes = totalUploadedBytes;
    }

    /// <summary>
    /// Streams a <c>.safetensors</c> checkpoint into a single contiguous GPU <see cref="MxMemPool.Weight"/> arena
    /// via OS <c>mmap</c> + dual-stream double-buffered pinned ring async H2D transfers (zero per-tensor cudaMalloc
    /// and zero per-chunk full-stream sync stalls; AGENTS.md A-35, Guide P3-6).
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
        _ = stagingBytes;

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

        // Pass 1: Partition selected tensors into host metadata vs GPU weights and compute 256-byte-aligned arena layout
        var orderedEntries = header.Tensors.Values
            .Where(e => tensorFilter is null || tensorFilter(e.Name))
            .OrderBy(static e => e.DataOffsetStart)
            .ToList();

        var gpuPlan = new List<(SafeTensorEntry Entry, ulong ArenaOffset)>(orderedEntries.Count);
        ulong arenaCursor = 0;
        ulong totalUploaded = 0;
        foreach (SafeTensorEntry entry in orderedEntries)
        {
            if (entry.Name.EndsWith(".comfy_quant", StringComparison.Ordinal)) continue;
            if (entry.ByteLength <= 0) continue;
            ulong len = checked((ulong)entry.ByteLength);
            gpuPlan.Add((entry, arenaCursor));
            arenaCursor = checked(arenaCursor + AlignUp(len, AlignmentBytes));
            totalUploaded = checked(totalUploaded + len);
        }

        IntPtr arenaBuf = IntPtr.Zero;
        if (arenaCursor > 0)
        {
            MxStatus allocSt = MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, arenaCursor, out arenaBuf);
            if (allocSt != MxStatus.Ok)
            {
                throw new InvalidOperationException(
                    $"Failed to allocate contiguous {arenaCursor} B Weight arena for '{Path.GetFileName(filePath)}': {allocSt} ({MxNativeMethods.GetLastError()})");
            }
        }

        try
        {
            long fileLength = new FileInfo(filePath).Length;
            using var mmf = MemoryMappedFile.CreateFromFile(
                filePath, FileMode.Open, mapName: null, capacity: fileLength, MemoryMappedFileAccess.Read);
            using MemoryMappedViewAccessor view = mmf.CreateViewAccessor(0, fileLength, MemoryMappedFileAccess.Read);

            // Read small .comfy_quant metadata tensors directly from the mapped view
            foreach (SafeTensorEntry entry in orderedEntries)
            {
                if (!entry.Name.EndsWith(".comfy_quant", StringComparison.Ordinal)) continue;
                byte[] raw = new byte[entry.ByteLength];
                if (raw.Length > 0)
                {
                    view.ReadArray(checked(header.DataBaseOffset + entry.DataOffsetStart), raw, 0, raw.Length);
                }
                metadataTensors[entry.Name] = raw;
            }

            // Slice each weight tensor from the single Weight arena and enqueue double-buffered async H2D transfers
            // on the dedicated h2d_copy_stream (overlapping mmap page faults / memcpy with PCIe DMA!).
            foreach ((SafeTensorEntry entry, ulong arenaOffset) in gpuPlan)
            {
                ulong len = checked((ulong)entry.ByteLength);
                MxStatus sliceSt = MxNativeMethods.BufSlice(ctx, arenaBuf, arenaOffset, len, out IntPtr sliceBuf);
                if (sliceSt != MxStatus.Ok)
                {
                    throw new InvalidOperationException(
                        $"Failed to slice {len} B at offset {arenaOffset} for '{entry.Name}': {sliceSt} ({MxNativeMethods.GetLastError()})");
                }
                deviceBuffers[entry.Name] = sliceBuf;

                long fileOffset = checked(header.DataBaseOffset + entry.DataOffsetStart);
                MxStatus h2dSt = MxNativeMethods.CtxPrefetchFromMappedViewAsync(
                    ctx, sliceBuf, view.SafeMemoryMappedViewHandle, fileOffset, len);
                if (h2dSt != MxStatus.Ok)
                {
                    throw new InvalidOperationException(
                        $"Async ring H2D upload failed for '{entry.Name}': {h2dSt} ({MxNativeMethods.GetLastError()})");
                }
            }

            // Issue ONE single event join + compute stream sync after all tensors have been enqueued!
            if (gpuPlan.Count > 0)
            {
                MxStatus waitSt = MxNativeMethods.CtxComputeWaitH2D(ctx);
                if (waitSt != MxStatus.Ok)
                {
                    throw new InvalidOperationException($"CtxComputeWaitH2D failed: {waitSt} ({MxNativeMethods.GetLastError()})");
                }
                MxStatus syncSt = MxNativeMethods.ContextSync(ctx);
                if (syncSt != MxStatus.Ok)
                {
                    throw new InvalidOperationException($"Final weight upload sync failed: {syncSt} ({MxNativeMethods.GetLastError()})");
                }
            }
        }
        catch
        {
            foreach (IntPtr viewBuf in deviceBuffers.Values)
            {
                _ = MxNativeMethods.BufFree(ctx, viewBuf);
            }
            if (arenaBuf != IntPtr.Zero)
            {
                _ = MxNativeMethods.BufFree(ctx, arenaBuf);
            }
            throw;
        }

        return new ResidentWeightStore(ctx, arenaBuf, header, fingerprint, deviceBuffers, metadataTensors, totalUploaded);
    }

    private static ulong AlignUp(ulong value, ulong alignment) =>
        (value + (alignment - 1UL)) & ~(alignment - 1UL);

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
        if (_arenaBuf != IntPtr.Zero)
        {
            _ = MxNativeMethods.BufFree(_ctx, _arenaBuf);
        }
    }
}
