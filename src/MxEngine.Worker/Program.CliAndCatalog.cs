using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Plugins;

namespace MxEngine.Worker;

public static partial class Program
{
    /// <summary>
    /// Offline CLI packaging tool converting a <c>.safetensors</c> checkpoint into a versioned <c>.mxenc</c>
    /// (MXENC001, AES-256-GCM per-tensor AEAD) encrypted weight container (Audit C-5, C-21).
    /// Usage: <c>MxEngine.Worker --encrypt-weights &lt;in.safetensors&gt; &lt;out.mxenc&gt; (--key-hex &lt;64-hex&gt; | --key-file &lt;path&gt;)</c>
    /// </summary>
    public static int RunEncryptWeightsCli(string[] args)
    {
        int flagIdx = Array.FindIndex(args, static a => a.Equals("--encrypt-weights", StringComparison.OrdinalIgnoreCase));
        if (flagIdx < 0 || flagIdx + 2 >= args.Length)
        {
            Console.Error.WriteLine("Usage: MxEngine.Worker --encrypt-weights <input.safetensors> <output.mxenc> (--key-hex <64-hex> | --key-file <path>)");
            return 2;
        }
        string inputPath = args[flagIdx + 1];
        string outputPath = args[flagIdx + 2];
        string? keyHex = FindArgValue(args, "--key-hex");
        string? keyFile = FindArgValue(args, "--key-file");
        if (string.IsNullOrWhiteSpace(keyHex) && !string.IsNullOrWhiteSpace(keyFile))
        {
            keyHex = File.ReadAllText(keyFile).Trim();
        }
        if (string.IsNullOrWhiteSpace(keyHex))
        {
            Console.Error.WriteLine("Error: specify --key-hex <64-hex-chars> or --key-file <path>.");
            return 2;
        }

        byte[] key32;
        try
        {
            key32 = Convert.FromHexString(keyHex.Trim());
        }
        catch (FormatException ex)
        {
            Console.Error.WriteLine($"Error: invalid --key-hex format: {ex.Message}");
            return 2;
        }
        if (key32.Length != 32)
        {
            CryptographicOperations.ZeroMemory(key32);
            Console.Error.WriteLine($"Error: AES-256-GCM key must be exactly 32 bytes (64 hex chars), got {key32.Length} bytes.");
            return 2;
        }

        try
        {
            EncryptedWeightContainer.EncryptSafeTensors(inputPath, outputPath, key32);
            EncryptedWeightHeader hdr = EncryptedWeightContainer.ReadHeader(outputPath);
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                status = "ok",
                input = Path.GetFullPath(inputPath),
                output = Path.GetFullPath(outputPath),
                container_version = hdr.ContainerVersion,
                algorithm = hdr.Algorithm,
                fingerprint = hdr.Fingerprint,
                tensors = hdr.Tensors.Count,
            }));
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error encrypting weights: {ex.Message}");
            return 1;
        }
        finally
        {
            CryptographicOperations.ZeroMemory(key32);
        }
    }

    /// <summary>
    /// Fills omitted literal inputs from <see cref="PortDescriptor.DefaultValue"/> declarations.
    /// </summary>
    public static void ApplyNodeDefaults(NodeBase node, IDictionary<string, object?> literals)
    {
        ArgumentNullException.ThrowIfNull(node);
        ArgumentNullException.ThrowIfNull(literals);
        foreach (PortDescriptor input in node.Inputs)
        {
            if (input.DefaultValue is not null && !literals.ContainsKey(input.Name))
            {
                literals[input.Name] = input.DefaultValue;
            }
        }
    }

    /// <summary>
    /// Descriptor-driven widget coercion using each input's <see cref="PortDescriptor.ResolveValueKind"/>
    /// and <see cref="PortDescriptor.AssetRoot"/>.
    /// </summary>
    public static object? ConvertWidgetValue(NodeBase node, string key, JsonNode? val, string? modelsDir = null)
    {
        ArgumentNullException.ThrowIfNull(node);
        if (val is null) return null;
        PortDescriptor? port = node.Inputs.FirstOrDefault(p => string.Equals(p.Name, key, StringComparison.Ordinal));
        if (val is not JsonValue jv)
        {
            return val.ToJsonString();
        }

        if (port is null)
        {
            if (jv.TryGetValue(out string? extraString)) return extraString;
            if (jv.TryGetValue(out bool extraBool)) return extraBool;
            if (jv.TryGetValue(out long extraLong)) return extraLong;
            if (jv.TryGetValue(out double extraDouble)) return (float)extraDouble;
            return val.ToJsonString();
        }

        string kind = port.ResolveValueKind();
        switch (kind)
        {
            case PortValueKinds.Path:
            {
                if (!jv.TryGetValue(out string? s))
                {
                    throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a string path.");
                }
                if (!string.IsNullOrWhiteSpace(modelsDir) && !string.IsNullOrWhiteSpace(port.AssetRoot) && !Path.IsPathRooted(s))
                {
                    string candidate = Path.Combine(modelsDir, port.AssetRoot, s);
                    if (File.Exists(candidate)) return candidate;
                    string flat = Path.Combine(modelsDir, s);
                    if (File.Exists(flat)) return flat;
                }
                return s;
            }
            case PortValueKinds.Whole:
            {
                if (jv.TryGetValue(out int i)) return i;
                if (jv.TryGetValue(out long l) && l is >= int.MinValue and <= int.MaxValue) return (int)l;
                if (jv.TryGetValue(out double d) && d == Math.Truncate(d) && d is >= int.MinValue and <= int.MaxValue) return (int)d;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects an int value.");
            }
            case PortValueKinds.WideInteger:
            {
                if (jv.TryGetValue(out long l)) return l;
                if (jv.TryGetValue(out int i)) return (long)i;
                if (jv.TryGetValue(out double d) && d == Math.Truncate(d)) return (long)d;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects an int64 value.");
            }
            case PortValueKinds.RealNumber:
            {
                if (jv.TryGetValue(out double d)) return (float)d;
                if (jv.TryGetValue(out long l)) return (float)l;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a float value.");
            }
            case PortValueKinds.Bool:
            {
                if (jv.TryGetValue(out bool b)) return b;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a bool value.");
            }
            default:
            {
                if (jv.TryGetValue(out string? s)) return s;
                return val.ToJsonString();
            }
        }
    }

    private static List<NodeCatalogEntry> BuildNodeCatalog(PluginHost? pluginHost)
    {
        var entries = new List<NodeCatalogEntry>(s_nodeFactory.Count);
        foreach ((string typeId, Func<NodeBase> factory) in s_nodeFactory.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            NodeBase node = factory();
            var inputs = node.Inputs.Select(ToCatalogPort).ToList();
            var outputs = node.Outputs.Select(ToCatalogPort).ToList();
            List<NodeCatalogWidget> widgets = BuildWidgets(node);
            string source = pluginHost?.GetPluginIdForNodeType(typeId) ?? "builtin";
            entries.Add(new NodeCatalogEntry(
                node.TypeId,
                node.DisplayName,
                node.Category,
                node.Version,
                node.IsDeterministic,
                node.HasSideEffects,
                inputs,
                outputs,
                widgets,
                source));
        }
        return entries;
    }

    private static NodeCatalogPort ToCatalogPort(PortDescriptor port) =>
        new(port.Name, port.PortType, port.Optional, port.DefaultValue, port.ResolveValueKind(), port.AssetRoot);

    private static List<NodeCatalogWidget> BuildWidgets(NodeBase node)
    {
        if (node.Widgets.Count > 0)
        {
            return node.Widgets
                .Select(static w => new NodeCatalogWidget(w.Name, w.ControlType, w.DefaultValue, w.Min, w.Max, w.Step))
                .ToList();
        }

        var widgets = new List<NodeCatalogWidget>();
        foreach (PortDescriptor input in node.Inputs)
        {
            string control = input.PortType switch
            {
                PortTypes.Text => "text",
                PortTypes.WholeNumber => "int",
                PortTypes.Number => "number",
                PortTypes.Boolean => "bool",
                _ => string.Empty,
            };
            if (control.Length == 0) continue;
            widgets.Add(new NodeCatalogWidget(input.Name, control, input.DefaultValue));
        }
        return widgets;
    }

    private static Dictionary<string, ComfyNodeMappingDto>? BuildComfyMappings(PluginHost? pluginHost)
    {
        if (pluginHost is null || pluginHost.ComfyMappings.Count == 0) return null;
        var result = new Dictionary<string, ComfyNodeMappingDto>(StringComparer.Ordinal);
        foreach ((string classType, ComfyNodeMapping mapping) in pluginHost.ComfyMappings)
        {
            result[classType] = new ComfyNodeMappingDto(
                mapping.TypeId,
                mapping.WidgetMap,
                mapping.PortMap,
                mapping.Outputs,
                mapping.When,
                mapping.ClassType ?? classType);
        }
        return result;
    }

    private static string InferArtifactKind(string path)
    {
        string ext = Path.GetExtension(path).ToLowerInvariant();
        return ext switch
        {
            ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp" => "image",
            ".wav" or ".mp3" or ".flac" or ".opus" or ".ogg" => "audio",
            ".mp4" or ".webm" or ".avi" or ".mov" or ".mkv" => "video",
            _ => "file",
        };
    }

    private static ulong ComputeVramBudgetBytes(string[] args, int deviceIndex)
    {
        string? overrideGb = FindArgValue(args, "--vram-budget-gb");
        if (!string.IsNullOrWhiteSpace(overrideGb) &&
            double.TryParse(overrideGb, System.Globalization.CultureInfo.InvariantCulture, out double gb) && gb > 0.5)
        {
            return (ulong)(gb * 1024.0 * 1024.0 * 1024.0);
        }

        var info = new MxDeviceInfo
        {
            StructSize = (uint)Marshal.SizeOf<MxDeviceInfo>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        if (MxNativeMethods.DeviceQuery(deviceIndex, ref info) == MxStatus.Ok && info.TotalVramBytes > 0)
        {
            return (ulong)(info.TotalVramBytes * 0.88);
        }

        return 20UL * 1024UL * 1024UL * 1024UL;
    }
}
