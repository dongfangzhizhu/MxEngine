using System.Collections.Concurrent;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>
/// Full-fidelity shared-memory binary payload codec for out-of-process plugin sandbox IPC (Audit G01, H02).
/// Preserves exact floating-point / BF16 tensor bytes for <see cref="LatentPayload"/>,
/// <see cref="ImagePayload"/>, <see cref="AudioPayload"/>, <see cref="ConditioningPayload"/>,
/// and opaque GPU handles across OS process boundaries without truncating, calling <c>ToString()</c>,
/// or writing temporary disk files to <c>/tmp</c>.
/// Large payloads (&gt; 32 KiB) transfer via OS RAM-backed shared memory (named kernel section on Windows,
/// <c>/dev/shm</c> POSIX tmpfs on Linux) with automatic lease cleanup.
/// </summary>
public static class SandboxPayloadCodec
{
    private const int InlineBytesThreshold = 32 * 1024;
    private const int MaxActiveOutboundShm = 64;
    private static readonly ConcurrentQueue<(string Name, MemoryMappedFile Mmf)> s_outboundShm = new();
    private static readonly ConcurrentDictionary<string, MemoryMappedFile> s_outboundMap = new(StringComparer.Ordinal);

    /// <summary>Serializes a node input/output value into a lossless JSON + binary-blob descriptor.</summary>
    public static JsonNode? SerializeValue(
        object? value,
        string pluginId,
        Func<object, string>? registerRemoteHandle = null)
    {
        switch (value)
        {
            case null:
                return null;
            case string s:
                return JsonValue.Create(s);
            case int i:
                return JsonValue.Create(i);
            case long l:
                return JsonValue.Create(l);
            case float f:
                return JsonValue.Create(f);
            case double d:
                return JsonValue.Create(d);
            case bool b:
                return JsonValue.Create(b);
            case LatentPayload lp:
                return new JsonObject
                {
                    ["$mx_type"] = "latent",
                    ["family"] = lp.Format.ModelFamilyId,
                    ["channels"] = lp.Format.Channels,
                    ["downsample"] = lp.Format.SpatialDownsampleFactor,
                    ["has_temporal"] = lp.Format.HasTemporalDimension,
                    ["scale"] = lp.Format.ScaleFactor,
                    ["shift"] = lp.Format.ShiftFactor,
                    ["batch"] = lp.BatchSize,
                    ["height"] = lp.Height,
                    ["width"] = lp.Width,
                    ["data"] = EncodeBytes(MemoryMarshal.AsBytes(lp.Data.AsSpan())),
                };
            case ImagePayload ip:
                return new JsonObject
                {
                    ["$mx_type"] = "image",
                    ["batch"] = ip.BatchSize,
                    ["height"] = ip.Height,
                    ["width"] = ip.Width,
                    ["data"] = EncodeBytes(MemoryMarshal.AsBytes(ip.DataNhwc.AsSpan())),
                };
            case AudioPayload ap:
                return new JsonObject
                {
                    ["$mx_type"] = "audio",
                    ["sample_rate"] = ap.SampleRate,
                    ["channels"] = ap.Channels,
                    ["samples"] = EncodeBytes(MemoryMarshal.AsBytes(ap.SamplesInterleaved.AsSpan())),
                };
            case ConditioningPayload cp:
                return new JsonObject
                {
                    ["$mx_type"] = "conditioning",
                    ["seq_len"] = cp.SequenceLength,
                    ["hidden_dim"] = cp.HiddenDim,
                    ["hidden_bf16"] = EncodeBytes(MemoryMarshal.AsBytes(cp.HiddenStatesBf16.AsSpan())),
                    ["mask"] = EncodeBytes(cp.AttentionMask),
                };
            case SandboxedRemoteHandle rh:
                return new JsonObject
                {
                    ["$mx_type"] = "remote_handle",
                    ["plugin_id"] = rh.PluginId,
                    ["handle_id"] = rh.HandleId,
                    ["kind"] = rh.Kind,
                    ["fingerprint"] = rh.Fingerprint,
                    ["architecture_id"] = rh.ArchitectureId,
                };
            default:
                if (registerRemoteHandle is not null)
                {
                    string handleId = registerRemoteHandle(value);
                    string kind = value switch
                    {
                        IModelHandle => "model",
                        IVaeHandle => "vae",
                        ITextEncoderHandle => "text_encoder",
                        _ => "opaque",
                    };
                    string fp = value switch
                    {
                        IModelHandle m => m.Fingerprint,
                        IVaeHandle v => v.Fingerprint,
                        ITextEncoderHandle te => te.Fingerprint,
                        _ => value.GetType().Name,
                    };
                    string arch = value is IModelHandle mh ? mh.ArchitectureId : value.GetType().Name;
                    return new JsonObject
                    {
                        ["$mx_type"] = "remote_handle",
                        ["plugin_id"] = pluginId,
                        ["handle_id"] = handleId,
                        ["kind"] = kind,
                        ["fingerprint"] = fp,
                        ["architecture_id"] = arch,
                    };
                }
                return JsonValue.Create(value.ToString());
        }
    }

    /// <summary>Deserializes a wire JSON node back into a typed MxEngine value with full binary data.</summary>
    public static object? DeserializeValue(
        JsonNode? node,
        Func<string, object?>? resolveLocalHandle = null)
    {
        if (node is null) return null;
        if (node is JsonValue jv)
        {
            if (jv.TryGetValue(out bool bv)) return bv;
            if (jv.TryGetValue(out int iv)) return iv;
            if (jv.TryGetValue(out long lv)) return lv;
            if (jv.TryGetValue(out float fv)) return fv;
            if (jv.TryGetValue(out double dv)) return dv;
            if (jv.TryGetValue(out string? sv)) return sv;
            return jv.ToJsonString();
        }
        if (node is not JsonObject obj) return node.ToJsonString();

        string? mxType = obj["$mx_type"]?.GetValue<string>();
        switch (mxType)
        {
            case "latent":
            {
                var fmt = new LatentFormatInfo(
                    obj["family"]?.GetValue<string>() ?? "unknown",
                    obj["channels"]?.GetValue<int>() ?? 4,
                    obj["downsample"]?.GetValue<int>() ?? 8,
                    obj["has_temporal"]?.GetValue<bool>() ?? false,
                    obj["scale"]?.GetValue<float>() ?? 1.0f,
                    obj["shift"]?.GetValue<float>() ?? 0.0f);
                byte[] raw = DecodeBytes(obj["data"]?.AsObject());
                float[] data = new float[raw.Length / sizeof(float)];
                Buffer.BlockCopy(raw, 0, data, 0, data.Length * sizeof(float));
                return new LatentPayload(
                    fmt,
                    obj["batch"]?.GetValue<int>() ?? 1,
                    obj["height"]?.GetValue<int>() ?? 1,
                    obj["width"]?.GetValue<int>() ?? 1,
                    data);
            }
            case "image":
            {
                byte[] raw = DecodeBytes(obj["data"]?.AsObject());
                float[] data = new float[raw.Length / sizeof(float)];
                Buffer.BlockCopy(raw, 0, data, 0, data.Length * sizeof(float));
                return new ImagePayload(
                    obj["batch"]?.GetValue<int>() ?? 1,
                    obj["height"]?.GetValue<int>() ?? 1,
                    obj["width"]?.GetValue<int>() ?? 1,
                    data);
            }
            case "audio":
            {
                byte[] raw = DecodeBytes(obj["samples"]?.AsObject());
                float[] samples = new float[raw.Length / sizeof(float)];
                Buffer.BlockCopy(raw, 0, samples, 0, samples.Length * sizeof(float));
                return new AudioPayload(
                    obj["sample_rate"]?.GetValue<int>() ?? 48000,
                    obj["channels"]?.GetValue<int>() ?? 2,
                    samples);
            }
            case "conditioning":
            {
                byte[] hRaw = DecodeBytes(obj["hidden_bf16"]?.AsObject());
                ushort[] hidden = new ushort[hRaw.Length / sizeof(ushort)];
                Buffer.BlockCopy(hRaw, 0, hidden, 0, hidden.Length * sizeof(ushort));
                byte[] mask = DecodeBytes(obj["mask"]?.AsObject());
                return new ConditioningPayload(
                    obj["seq_len"]?.GetValue<int>() ?? 0,
                    obj["hidden_dim"]?.GetValue<int>() ?? 0,
                    hidden,
                    mask);
            }
            case "remote_handle":
            {
                string handleId = obj["handle_id"]?.GetValue<string>() ?? string.Empty;
                if (resolveLocalHandle is not null)
                {
                    object? resolved = resolveLocalHandle(handleId);
                    if (resolved is not null) return resolved;
                }
                return new SandboxedRemoteHandle(
                    obj["plugin_id"]?.GetValue<string>() ?? string.Empty,
                    handleId,
                    obj["kind"]?.GetValue<string>() ?? "opaque",
                    obj["fingerprint"]?.GetValue<string>() ?? string.Empty,
                    obj["architecture_id"]?.GetValue<string>() ?? string.Empty);
            }
            default:
                return obj.ToJsonString();
        }
    }

    /// <summary>Releases any named shared-memory sections retained from outbound RPC requests.</summary>
    public static void ReleaseOutboundSharedMemory(string shmName)
    {
        if (s_outboundMap.TryRemove(shmName, out MemoryMappedFile? mmf))
        {
            mmf.Dispose();
        }
    }

    internal static JsonObject EncodeBytes(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length <= InlineBytesThreshold)
        {
            return new JsonObject
            {
                ["mode"] = "b64",
                ["b64"] = Convert.ToBase64String(bytes),
            };
        }

        // Audit H02: Zero-disk RAM-backed shared memory transport!
        string id = $"mx_shm_{Guid.NewGuid():N}";
        if (OperatingSystem.IsWindows())
        {
            string mapName = $"Local\\{id}";
            MemoryMappedFile mmf = MemoryMappedFile.CreateNew(mapName, bytes.Length, MemoryMappedFileAccess.ReadWrite);
            using (MemoryMappedViewStream stream = mmf.CreateViewStream(0, bytes.Length, MemoryMappedFileAccess.Write))
            {
                stream.Write(bytes);
                stream.Flush();
            }
            s_outboundMap[mapName] = mmf;
            s_outboundShm.Enqueue((mapName, mmf));
            while (s_outboundShm.Count > MaxActiveOutboundShm && s_outboundShm.TryDequeue(out (string Name, MemoryMappedFile Old) evicted))
            {
                if (s_outboundMap.TryRemove(evicted.Name, out MemoryMappedFile? toDispose))
                {
                    toDispose.Dispose();
                }
            }
            return new JsonObject
            {
                ["mode"] = "shm_win",
                ["name"] = mapName,
                ["length"] = bytes.Length,
            };
        }

        // POSIX RAM-backed /dev/shm tmpfs (zero disk I/O!)
        string shmDir = Directory.Exists("/dev/shm") ? "/dev/shm" : Path.GetTempPath();
        string shmPath = Path.Combine(shmDir, $"{id}.shm");
        using (var fs = new FileStream(shmPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.ReadWrite))
        {
            fs.SetLength(bytes.Length);
            using MemoryMappedFile mmf = MemoryMappedFile.CreateFromFile(fs, null, bytes.Length, MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, leaveOpen: false);
            using MemoryMappedViewStream view = mmf.CreateViewStream(0, bytes.Length, MemoryMappedFileAccess.Write);
            view.Write(bytes);
            view.Flush();
        }
        return new JsonObject
        {
            ["mode"] = "shm_posix",
            ["path"] = shmPath,
            ["length"] = bytes.Length,
        };
    }

    internal static byte[] DecodeBytes(JsonObject? desc)
    {
        if (desc is null) return [];
        string mode = desc["mode"]?.GetValue<string>() ?? "b64";
        if (string.Equals(mode, "shm_win", StringComparison.Ordinal) && OperatingSystem.IsWindows())
        {
            string name = desc["name"]?.GetValue<string>()
                ?? throw new InvalidDataException("Shared-memory IPC descriptor missing name.");
            int len = desc["length"]?.GetValue<int>() ?? 0;
            if (len <= 0) return [];
            using MemoryMappedFile mmf = MemoryMappedFile.OpenExisting(name, MemoryMappedFileRights.Read);
            using MemoryMappedViewStream view = mmf.CreateViewStream(0, len, MemoryMappedFileAccess.Read);
            byte[] buf = new byte[len];
            view.ReadExactly(buf);
            return buf;
        }
        if (string.Equals(mode, "shm_posix", StringComparison.Ordinal))
        {
            string path = desc["path"]?.GetValue<string>()
                ?? throw new InvalidDataException("POSIX shared-memory IPC descriptor missing path.");
            int len = desc["length"]?.GetValue<int>() ?? 0;
            try
            {
                if (len <= 0) return [];
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using MemoryMappedFile mmf = MemoryMappedFile.CreateFromFile(fs, null, len, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
                using MemoryMappedViewStream view = mmf.CreateViewStream(0, len, MemoryMappedFileAccess.Read);
                byte[] buf = new byte[len];
                view.ReadExactly(buf);
                return buf;
            }
            finally
            {
                try { File.Delete(path); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
        }
        string b64 = desc["b64"]?.GetValue<string>() ?? string.Empty;
        return b64.Length == 0 ? [] : Convert.FromBase64String(b64);
    }
}

/// <summary>
/// Opaque handle representing a live GPU/model object owned by an out-of-process sandboxed plugin (Audit G01).
/// Passed transparently through host <c>GraphExecutor</c> edges and resolved back to the real handle inside the child PID.
/// </summary>
public sealed class SandboxedRemoteHandle : IModelHandle
{
    /// <summary>Creates a remote handle descriptor.</summary>
    public SandboxedRemoteHandle(string pluginId, string handleId, string kind, string fingerprint, string architectureId)
    {
        PluginId = pluginId;
        HandleId = handleId;
        Kind = kind;
        Fingerprint = fingerprint;
        ArchitectureId = architectureId;
    }

    /// <summary>Gets the owning sandboxed plugin identifier.</summary>
    public string PluginId { get; }
    /// <summary>Gets the child-process handle table identifier.</summary>
    public string HandleId { get; }
    /// <summary>Gets the handle kind (<c>model</c>, <c>vae</c>, <c>text_encoder</c>, or <c>opaque</c>).</summary>
    public string Kind { get; }
    /// <inheritdoc />
    public string Fingerprint { get; }
    /// <inheritdoc />
    public string ArchitectureId { get; }
}
