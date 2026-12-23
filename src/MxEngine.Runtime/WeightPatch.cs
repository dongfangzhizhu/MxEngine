using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// A single low-rank LoRA adapter entry targeting one linear layer (<c>W + scale * (up @ down)</c>, AGENTS.md A-33).
/// </summary>
public sealed record LoraLayerEntry(
    string TargetKey,
    IntPtr DownBufferBf16,
    IntPtr UpBufferBf16,
    int Rank,
    int InDim,
    int OutDim,
    float Scale);

/// <summary>
/// Immutable GPU LoRA overlay (<c>WeightPatch</c>, AGENTS.md A-33).
/// Never mutates base <see cref="ResidentWeightStore"/> weights; applied as a Plan compile-time low-rank bypass branch.
/// </summary>
public sealed class WeightPatch : IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly Dictionary<string, LoraLayerEntry> _entries;
    private readonly List<IntPtr> _ownedBuffers;
    private bool _disposed;

    /// <summary>Gets the deterministic fingerprint of this patch + strength (included in PlanCacheKey, A-28).</summary>
    public string PatchFingerprint { get; }

    /// <summary>Gets the configured LoRA strength multiplier.</summary>
    public float Strength { get; }

    /// <summary>Gets the maximum rank across all entries in this patch.</summary>
    public int MaxRank { get; }

    /// <summary>Gets total bytes uploaded to <see cref="MxMemPool.Weight"/> for this patch.</summary>
    public ulong TotalUploadedBytes { get; }

    /// <summary>Gets the number of adapted linear layers.</summary>
    public int LayerCount => _entries.Count;

    /// <summary>Gets all adapted base linear layer keys contained in this LoRA patch (Audit J02).</summary>
    public IReadOnlyCollection<string> LayerKeys => _entries.Keys;

    private WeightPatch(
        MxContextHandle ctx,
        string fingerprint,
        float strength,
        int maxRank,
        ulong totalUploadedBytes,
        Dictionary<string, LoraLayerEntry> entries,
        List<IntPtr> ownedBuffers)
    {
        _ctx = ctx;
        PatchFingerprint = fingerprint;
        Strength = strength;
        MaxRank = maxRank;
        TotalUploadedBytes = totalUploadedBytes;
        _entries = entries;
        _ownedBuffers = ownedBuffers;
    }

    /// <summary>Attempts to retrieve the LoRA adapter entry for a base linear key (e.g. <c>layers.0.proj.o</c>).</summary>
    public bool TryGetLayer(string baseLinearKey, out LoraLayerEntry entry)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _entries.TryGetValue(baseLinearKey, out entry!);
    }

    /// <summary>
    /// Loads a diffusers/ComfyUI-style LoRA <c>.safetensors</c> file into <see cref="MxMemPool.Weight"/> as BF16
    /// without modifying any base weights (AGENTS.md A-33).
    /// </summary>
    public static WeightPatch LoadFromSafeTensors(
        MxContextHandle ctx,
        string filePath,
        float strength = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);

        // Group keys by prefix: strip optional "diffusion_model." prefix and ".lora_down.weight" / ".lora_up.weight" / ".alpha"
        var downKeys = new Dictionary<string, SafeTensorEntry>(StringComparer.Ordinal);
        var upKeys = new Dictionary<string, SafeTensorEntry>(StringComparer.Ordinal);
        var alphaKeys = new Dictionary<string, SafeTensorEntry>(StringComparer.Ordinal);

        foreach (SafeTensorEntry e in header.Tensors.Values)
        {
            string norm = e.Name.StartsWith("diffusion_model.", StringComparison.Ordinal)
                ? e.Name["diffusion_model.".Length..]
                : e.Name;

            if (norm.EndsWith(".lora_down.weight", StringComparison.Ordinal))
            {
                downKeys[norm[..^".lora_down.weight".Length]] = e;
            }
            else if (norm.EndsWith(".lora_up.weight", StringComparison.Ordinal))
            {
                upKeys[norm[..^".lora_up.weight".Length]] = e;
            }
            else if (norm.EndsWith(".alpha", StringComparison.Ordinal))
            {
                alphaKeys[norm[..^".alpha".Length]] = e;
            }
        }

        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.UTF8.GetBytes($"lora:{Path.GetFileName(filePath)}:strength={strength:R};"));
        foreach (string k in downKeys.Keys.OrderBy(static s => s, StringComparer.Ordinal))
        {
            SafeTensorEntry d = downKeys[k];
            sha.AppendData(Encoding.UTF8.GetBytes($"{k}:{string.Join(',', d.Shape)};"));
        }
        string fingerprint = Convert.ToHexString(sha.GetHashAndReset());

        var entries = new Dictionary<string, LoraLayerEntry>(downKeys.Count, StringComparer.Ordinal);
        var owned = new List<IntPtr>(downKeys.Count * 2);
        ulong totalUploaded = 0;
        int maxRank = 0;

        try
        {
            using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1024 * 1024, FileOptions.SequentialScan);

            foreach (string targetKey in downKeys.Keys.OrderBy(static s => s, StringComparer.Ordinal))
            {
                if (!upKeys.TryGetValue(targetKey, out SafeTensorEntry? upEntry))
                {
                    continue;
                }
                SafeTensorEntry downEntry = downKeys[targetKey];
                int rank = checked((int)downEntry.Shape[0]);
                int inDim = checked((int)downEntry.Shape[1]);
                int outDim = checked((int)upEntry.Shape[0]);
                if (rank > maxRank) maxRank = rank;

                float alpha = rank;
                if (alphaKeys.TryGetValue(targetKey, out SafeTensorEntry? alphaEntry))
                {
                    alpha = ReadScalarFloat(fs, header.DataBaseOffset, alphaEntry);
                }
                float scale = strength * (alpha / rank);

                IntPtr dDown = UploadAsBf16(ctx, fs, header.DataBaseOffset, downEntry, out ulong downBytes);
                owned.Add(dDown);
                IntPtr dUp = UploadAsBf16(ctx, fs, header.DataBaseOffset, upEntry, out ulong upBytes);
                owned.Add(dUp);
                totalUploaded += downBytes + upBytes;

                entries[targetKey] = new LoraLayerEntry(targetKey, dDown, dUp, rank, inDim, outDim, scale);
            }

            MxStatus syncSt = MxNativeMethods.ContextSync(ctx);
            if (syncSt != MxStatus.Ok)
            {
                throw new InvalidOperationException($"ContextSync failed after LoRA upload: {syncSt}");
            }
        }
        catch
        {
            foreach (IntPtr b in owned) _ = MxNativeMethods.BufFree(ctx, b);
            throw;
        }

        return new WeightPatch(ctx, fingerprint, strength, maxRank, totalUploaded, entries, owned);
    }

    private static float ReadScalarFloat(FileStream fs, long dataBaseOffset, SafeTensorEntry entry)
    {
        fs.Seek(dataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);
        Span<byte> buf = stackalloc byte[4];
        if (entry.DType == "F32")
        {
            fs.ReadExactly(buf);
            return BinaryPrimitives.ReadSingleLittleEndian(buf);
        }
        if (entry.DType == "BF16")
        {
            fs.ReadExactly(buf[..2]);
            ushort bf = BinaryPrimitives.ReadUInt16LittleEndian(buf[..2]);
            return BitConverter.Int32BitsToSingle(bf << 16);
        }
        return 1.0f;
    }

    private static IntPtr UploadAsBf16(
        MxContextHandle ctx,
        FileStream fs,
        long dataBaseOffset,
        SafeTensorEntry entry,
        out ulong uploadedBytes)
    {
        fs.Seek(dataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);
        long elemCount = 1;
        foreach (long d in entry.Shape) elemCount *= d;

        ushort[] bf16 = new ushort[elemCount];
        if (entry.DType == "BF16")
        {
            byte[] raw = new byte[elemCount * 2];
            fs.ReadExactly(raw);
            Buffer.BlockCopy(raw, 0, bf16, 0, raw.Length);
        }
        else if (entry.DType == "F32")
        {
            byte[] raw = new byte[elemCount * 4];
            fs.ReadExactly(raw);
            for (long i = 0; i < elemCount; i++)
            {
                uint bits = BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan((int)(i * 4), 4));
                // Round-to-nearest-even FP32 -> BF16
                uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
                bf16[i] = (ushort)((bits + rounding) >> 16);
            }
        }
        else
        {
            throw new NotSupportedException($"Unsupported LoRA tensor dtype '{entry.DType}' for '{entry.Name}'.");
        }

        uploadedBytes = (ulong)elemCount * 2UL;
        MxStatus st = MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, uploadedBytes, out IntPtr dBuf);
        if (st != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Failed to allocate LoRA Weight buffer ({uploadedBytes} B): {st}");
        }
        st = MxNativeMethods.CopySpanH2DAsync<ushort>(ctx, dBuf, bf16);
        if (st != MxStatus.Ok)
        {
            _ = MxNativeMethods.BufFree(ctx, dBuf);
            throw new InvalidOperationException($"Failed to upload LoRA tensor '{entry.Name}': {st}");
        }
        return dBuf;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IntPtr b in _ownedBuffers)
        {
            _ = MxNativeMethods.BufFree(_ctx, b);
        }
        _ownedBuffers.Clear();
    }
}
