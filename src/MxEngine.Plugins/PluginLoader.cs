using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>
/// Isolated <see cref="AssemblyLoadContext"/> plugin loader that validates <c>plugin.json</c> manifests,
/// enforces shared-assembly isolation, and registers plugin nodes/ports/services (AGENTS.md A-03, A-56..A-59, C-21).
/// </summary>
public static partial class PluginLoader
{
    /// <summary>Host API semantic version validated against manifest <c>hostVersionRange</c>.</summary>
    public const string HostApiVersion = "0.1.0";

    /// <summary>SDK API semantic version validated against manifest <c>sdkVersionRange</c>.</summary>
    public const string SdkApiVersion = "0.1.0";

    private static readonly StringComparison PathComparison =
        OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

    /// <summary>Loads a plugin from <paramref name="pluginDirectory"/> containing a versioned <c>plugin.json</c>.</summary>
    public static LoadedPlugin LoadFromDirectory(string pluginDirectory, PluginLoadOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pluginDirectory);
        string manifestPath = Path.Combine(pluginDirectory, "plugin.json");
        if (!File.Exists(manifestPath))
        {
            throw new FileNotFoundException($"Plugin manifest not found at '{manifestPath}'.", manifestPath);
        }

        PluginManifest manifest = ParseManifest(File.ReadAllText(manifestPath));

        if (string.IsNullOrWhiteSpace(manifest.PluginId) || string.IsNullOrWhiteSpace(manifest.EntryAssembly))
        {
            throw new InvalidDataException("Plugin manifest must specify non-empty pluginId and entryAssembly.");
        }
        if (!string.IsNullOrWhiteSpace(manifest.HostVersionRange) &&
            !SatisfiesRange(HostApiVersion, manifest.HostVersionRange))
        {
            throw new InvalidDataException(
                $"Plugin '{manifest.PluginId}' requires hostVersionRange '{manifest.HostVersionRange}' but host API is {HostApiVersion}.");
        }
        if (!string.IsNullOrWhiteSpace(manifest.SdkVersionRange) &&
            !SatisfiesRange(SdkApiVersion, manifest.SdkVersionRange))
        {
            throw new InvalidDataException(
                $"Plugin '{manifest.PluginId}' requires sdkVersionRange '{manifest.SdkVersionRange}' but SDK API is {SdkApiVersion}.");
        }
        if (manifest.RequiredCapabilities is { Count: > 0 } requiredCaps && options?.AvailableCapabilities is not null)
        {
            foreach (string cap in requiredCaps)
            {
                if (!options.AvailableCapabilities.Contains(cap))
                {
                    throw new InvalidDataException(
                        $"Plugin '{manifest.PluginId}' requires capability '{cap}' which is not available on this host.");
                }
            }
        }

        string dllPath = Path.GetFullPath(Path.Combine(pluginDirectory, manifest.EntryAssembly));
        string rootDir = Path.GetFullPath(pluginDirectory);
        if (!rootDir.EndsWith(Path.DirectorySeparatorChar)) rootDir += Path.DirectorySeparatorChar;
        if (!dllPath.StartsWith(rootDir, PathComparison))
        {
            throw new UnauthorizedAccessException($"Plugin entryAssembly '{manifest.EntryAssembly}' escapes plugin directory.");
        }
        if (!File.Exists(dllPath))
        {
            throw new FileNotFoundException($"Plugin entry assembly not found at '{dllPath}'.", dllPath);
        }

        // Audit P0-06, D03, D04, D06, E09: resolve native/PTX paths, enforce permissions, verify whole-directory
        // SHA-256 + cryptographic signature + offline commercial license & CRL BEFORE loading any assembly or native binary!
        List<PluginPtxModule> resolvedPtx = ResolvePtxModules(manifest, pluginDirectory, rootDir);
        List<string> resolvedNativeOps = ResolveNativeOpLibraries(manifest, pluginDirectory, rootDir);
        ValidatePermissions(manifest, options);
        VerifyIntegrityAndSignature(manifest, pluginDirectory, rootDir, dllPath, options);
        PluginLicenseToken? verifiedLicense = VerifyLicenseAndRevocation(manifest, pluginDirectory, rootDir, options);

        string dllDir = Path.GetDirectoryName(dllPath)!;
        string entryFileName = Path.GetFileName(dllPath);
        if (options?.AllowSharedAssemblyCopies != true)
        {
            foreach (string file in Directory.EnumerateFiles(dllDir, "*.dll"))
            {
                string name = Path.GetFileName(file);
                if (name.StartsWith("MxEngine.", StringComparison.OrdinalIgnoreCase) &&
                    !string.Equals(name, entryFileName, PathComparison))
                {
                    throw new InvalidDataException(
                        $"Plugin '{manifest.PluginId}' ships a copy of shared host assembly '{name}' (AGENTS.md A-57 forbids duplicate shared assemblies).");
                }
            }
        }

        var alc = new PluginLoadContext($"MxPlugin:{manifest.PluginId}", dllPath);
        try
        {
            Assembly asm = alc.LoadFromAssemblyPath(dllPath);
            List<Type> nodeTypes = asm.GetExportedTypes()
                .Where(static t => t.IsClass && !t.IsAbstract && typeof(NodeBase).IsAssignableFrom(t))
                .OrderBy(static t => t.FullName, StringComparer.Ordinal)
                .ToList();

            var context = new PluginContext(manifest.PluginId);
            foreach (Type type in nodeTypes)
            {
                Type captured = type;
                NodeBase probe = (NodeBase)Activator.CreateInstance(captured)!;
                context.RegisterNodeFactory(probe.TypeId, () => (NodeBase)Activator.CreateInstance(captured)!);
                foreach (PortDescriptor input in probe.Inputs) context.RegisterPortType(input.PortType);
                foreach (PortDescriptor output in probe.Outputs) context.RegisterPortType(output.PortType);
            }

            foreach (Type entryType in asm.GetExportedTypes()
                .Where(static t => t.IsClass && !t.IsAbstract && typeof(IPluginEntry).IsAssignableFrom(t)))
            {
                var entry = (IPluginEntry)Activator.CreateInstance(entryType)!;
                entry.Configure(context);
            }

            // Audit D01: auto-discover exported IModelFamilyProvider types so third-party model plugins
            // only need to reference MxEngine.Nodes.Sdk (A-03) without even referencing MxEngine.Plugins!
            foreach (Type providerType in asm.GetExportedTypes()
                .Where(static t => t.IsClass && !t.IsAbstract &&
                                   typeof(IModelFamilyProvider).IsAssignableFrom(t) &&
                                   t.GetConstructor(Type.EmptyTypes) is not null)
                .OrderBy(static t => t.FullName, StringComparer.Ordinal))
            {
                if (context.ModelFamilyProviders.Any(p => p.GetType() == providerType)) continue;
                var provider = (IModelFamilyProvider)Activator.CreateInstance(providerType)!;
                context.RegisterModelFamily(provider);
            }

            if (manifest.Nodes is { Count: > 0 })
            {
                var declared = new HashSet<string>(manifest.Nodes, StringComparer.Ordinal);
                var actual = new HashSet<string>(context.NodeFactories.Keys, StringComparer.Ordinal);
                string[] missing = declared.Where(id => !actual.Contains(id)).OrderBy(static s => s, StringComparer.Ordinal).ToArray();
                string[] extra = actual.Where(id => !declared.Contains(id)).OrderBy(static s => s, StringComparer.Ordinal).ToArray();
                if (missing.Length > 0 || extra.Length > 0)
                {
                    throw new InvalidDataException(
                        $"Plugin '{manifest.PluginId}' node manifest mismatch: missing=[{string.Join(", ", missing)}] undeclared=[{string.Join(", ", extra)}].");
                }
            }

            return new LoadedPlugin(
                manifest,
                asm,
                nodeTypes,
                context.NodeFactories,
                context.PortTypes,
                context.ServiceFactories,
                manifest.ComfyMappings ?? new Dictionary<string, ComfyNodeMapping>(StringComparer.Ordinal),
                context.ModelFamilyProviders,
                resolvedPtx,
                resolvedNativeOps,
                alc,
                verifiedLicense);
        }
        catch
        {
            alc.Unload();
            throw;
        }
    }

    private static PluginManifest ParseManifest(string json)
    {
        JsonObject obj;
        try
        {
            obj = JsonNode.Parse(json)?.AsObject() ?? throw new InvalidDataException("Failed to parse plugin.json.");
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Failed to parse plugin.json: {ex.Message}", ex);
        }

        int? manifestVersion = TryGetInt(obj, "manifestVersion", "manifest_version");
        int? formatVersion = TryGetInt(obj, "format_version", "formatVersion");
        if (manifestVersion.HasValue && manifestVersion.Value != 1)
        {
            throw new InvalidDataException($"Unsupported plugin manifest_version {manifestVersion.Value} (expected 1).");
        }
        if (formatVersion.HasValue && formatVersion.Value != 1)
        {
            throw new InvalidDataException($"Unsupported plugin format_version {formatVersion.Value} (expected 1).");
        }
        if (!manifestVersion.HasValue && !formatVersion.HasValue)
        {
            throw new InvalidDataException("Plugin manifest must specify manifestVersion or format_version (expected 1).");
        }

        string? pluginId = GetString(obj, "pluginId", "plugin_id");
        string? id = GetString(obj, "id");
        string entryAssembly = GetString(obj, "entryAssembly", "entry_assembly") ?? string.Empty;
        string version = GetString(obj, "version") ?? "0.0.0";
        string? description = GetString(obj, "description");

        return new PluginManifest(
            ManifestVersion: manifestVersion ?? formatVersion ?? 1,
            PluginId: pluginId ?? id ?? string.Empty,
            Version: version,
            EntryAssembly: entryAssembly,
            Description: description,
            FormatVersion: formatVersion ?? manifestVersion ?? 1,
            Id: id ?? pluginId,
            SdkVersionRange: GetString(obj, "sdkVersionRange", "sdk_version_range"),
            HostVersionRange: GetString(obj, "hostVersionRange", "host_version_range"),
            Nodes: GetStringArray(obj, "nodes"),
            RequiredCapabilities: GetStringArray(obj, "requiredCapabilities", "required_capabilities"),
            PtxModules: GetStringArray(obj, "ptxModules", "ptx_modules"),
            License: GetString(obj, "license"),
            WebAssets: GetStringArray(obj, "webAssets", "web_assets"),
            ComfyMappings: ParseComfyMappings(obj),
            Sha256: GetString(obj, "sha256", "entry_sha256", "entrySha256"),
            Signature: GetString(obj, "signature"),
            SignerKeyId: GetString(obj, "signerKeyId", "signer_key_id"),
            Permissions: GetStringArray(obj, "permissions"),
            NativeOpLibraries: GetStringArray(obj, "nativeOpLibraries", "native_op_libraries"),
            FileHashes: ParseStringDictionary(obj, "fileHashes", "file_hashes"),
            LicenseFile: GetString(obj, "licenseFile", "license_file"));
    }

    private static readonly HashSet<string> ExecutableOrAssetExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".dll", ".so", ".dylib", ".ptx", ".js", ".mjs", ".css", ".html",
    };

    private static List<PluginPtxModule> ResolvePtxModules(PluginManifest manifest, string pluginDirectory, string rootDirWithSep)
    {
        var result = new List<PluginPtxModule>();
        if (manifest.PtxModules is not { Count: > 0 }) return result;
        foreach (string rel in manifest.PtxModules)
        {
            if (string.IsNullOrWhiteSpace(rel)) continue;
            string full = Path.GetFullPath(Path.Combine(pluginDirectory, rel));
            if (!full.StartsWith(rootDirWithSep, PathComparison))
            {
                throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' ptxModule '{rel}' escapes plugin directory.");
            }
            if (!File.Exists(full))
            {
                throw new FileNotFoundException($"Plugin '{manifest.PluginId}' PTX module not found at '{full}'.", full);
            }
            string moduleId = $"{manifest.PluginId}:{Path.GetFileNameWithoutExtension(full)}";
            result.Add(new PluginPtxModule(manifest.PluginId, moduleId, full));
        }
        return result;
    }

    private static List<string> ResolveNativeOpLibraries(PluginManifest manifest, string pluginDirectory, string rootDirWithSep)
    {
        var result = new List<string>();
        if (manifest.NativeOpLibraries is not { Count: > 0 }) return result;
        foreach (string rel in manifest.NativeOpLibraries)
        {
            if (string.IsNullOrWhiteSpace(rel)) continue;
            string full = Path.GetFullPath(Path.Combine(pluginDirectory, rel));
            if (!full.StartsWith(rootDirWithSep, PathComparison))
            {
                throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' nativeOpLibrary '{rel}' escapes plugin directory.");
            }
            if (!File.Exists(full))
            {
                throw new FileNotFoundException($"Plugin '{manifest.PluginId}' native op library not found at '{full}'.", full);
            }
            result.Add(full);
        }
        return result;
    }


    private static Dictionary<string, ComfyNodeMapping>? ParseComfyMappings(JsonObject obj)
    {
        if (!TryGetProperty(obj, out JsonNode? node, "comfyMappings", "comfy_mappings") || node is not JsonObject mappings)
        {
            return null;
        }
        var result = new Dictionary<string, ComfyNodeMapping>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, JsonNode?> kv in mappings)
        {
            if (kv.Value is not JsonObject m) continue;
            string? typeId = GetString(m, "type_id", "typeId");
            if (string.IsNullOrWhiteSpace(typeId)) continue;
            result[kv.Key] = new ComfyNodeMapping(
                typeId,
                ParseStringDictionary(m, "widget_map", "widgetMap"),
                ParseStringDictionary(m, "port_map", "portMap"),
                GetStringArray(m, "outputs"),
                ParseWhenDictionary(m),
                GetString(m, "class_type", "classType") ?? kv.Key);
        }
        return result;
    }

    private static Dictionary<string, IReadOnlyList<string>>? ParseWhenDictionary(JsonObject obj)
    {
        if (!TryGetProperty(obj, out JsonNode? node, "when") || node is not JsonObject whenObj) return null;
        var result = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, JsonNode?> kv in whenObj)
        {
            if (kv.Value is JsonValue jv && jv.TryGetValue(out string? s))
            {
                result[kv.Key] = [s];
            }
            else if (kv.Value is JsonArray arr)
            {
                result[kv.Key] = arr
                    .Select(static n => n is JsonValue v && v.TryGetValue(out string? s) ? s : null)
                    .Where(static s => s is not null)
                    .Select(static s => s!)
                    .ToList();
            }
        }
        return result;
    }

    private static Dictionary<string, string>? ParseStringDictionary(JsonObject obj, params string[] names)
    {
        if (!TryGetProperty(obj, out JsonNode? node, names) || node is not JsonObject map) return null;
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, JsonNode?> kv in map)
        {
            if (kv.Value is JsonValue jv && jv.TryGetValue(out string? s) && s is not null) result[kv.Key] = s;
        }
        return result;
    }

    private static bool TryGetProperty(JsonObject obj, out JsonNode? value, params string[] names)
    {
        foreach (string name in names)
        {
            foreach (KeyValuePair<string, JsonNode?> kv in obj)
            {
                if (string.Equals(kv.Key, name, StringComparison.OrdinalIgnoreCase))
                {
                    value = kv.Value;
                    return true;
                }
            }
        }
        value = null;
        return false;
    }

    private static string? GetString(JsonObject obj, params string[] names)
    {
        if (!TryGetProperty(obj, out JsonNode? node, names) || node is null) return null;
        if (node is JsonValue jv && jv.TryGetValue(out string? s)) return s;
        return null;
    }

    private static int? TryGetInt(JsonObject obj, params string[] names)
    {
        if (!TryGetProperty(obj, out JsonNode? node, names) || node is not JsonValue jv) return null;
        if (jv.TryGetValue(out int i)) return i;
        if (jv.TryGetValue(out long l) && l is >= int.MinValue and <= int.MaxValue) return (int)l;
        return null;
    }

    private static List<string>? GetStringArray(JsonObject obj, params string[] names)
    {
        if (!TryGetProperty(obj, out JsonNode? node, names) || node is not JsonArray arr) return null;
        return arr
            .Select(static n => n is JsonValue v && v.TryGetValue(out string? s) ? s : null)
            .Where(static s => s is not null)
            .Select(static s => s!)
            .ToList();
    }

    private static bool SatisfiesRange(string version, string range)
    {
        if (!TryParseVersion(version, out (int Major, int Minor, int Patch) ver)) return false;
        string[] tokens = range.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (tokens.Length == 0) return true;
        foreach (string token in tokens)
        {
            string op = "=";
            string rest = token;
            foreach (string candidate in new[] { ">=", "<=", ">", "<", "=", "==" })
            {
                if (token.StartsWith(candidate, StringComparison.Ordinal))
                {
                    op = candidate;
                    rest = token[candidate.Length..];
                    break;
                }
            }
            if (!TryParseVersion(rest, out (int Major, int Minor, int Patch) target)) return false;
            int cmp = Compare(ver, target);
            bool ok = op switch
            {
                ">=" => cmp >= 0,
                "<=" => cmp <= 0,
                ">" => cmp > 0,
                "<" => cmp < 0,
                _ => cmp == 0,
            };
            if (!ok) return false;
        }
        return true;
    }

    private static bool TryParseVersion(string text, out (int Major, int Minor, int Patch) version)
    {
        version = default;
        if (string.IsNullOrWhiteSpace(text)) return false;
        string cleaned = text.Trim();
        if (cleaned.StartsWith('v') || cleaned.StartsWith('V')) cleaned = cleaned[1..];
        int dash = cleaned.IndexOfAny(['-', '+']);
        if (dash >= 0) cleaned = cleaned[..dash];
        string[] parts = cleaned.Split('.');
        if (parts.Length is < 1 or > 3) return false;
        if (!int.TryParse(parts[0], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int major)) return false;
        int minor = 0, patch = 0;
        if (parts.Length > 1 && !int.TryParse(parts[1], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out minor)) return false;
        if (parts.Length > 2 && !int.TryParse(parts[2], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out patch)) return false;
        version = (major, minor, patch);
        return true;
    }

    private static int Compare((int Major, int Minor, int Patch) a, (int Major, int Minor, int Patch) b)
    {
        int c = a.Major.CompareTo(b.Major);
        if (c != 0) return c;
        c = a.Minor.CompareTo(b.Minor);
        if (c != 0) return c;
        return a.Patch.CompareTo(b.Patch);
    }

    private sealed class PluginContext : IPluginContext
    {
        public PluginContext(string pluginId) => PluginId = pluginId;

        public string PluginId { get; }
        public Dictionary<string, Func<NodeBase>> NodeFactories { get; } = new(StringComparer.Ordinal);
        public List<string> PortTypes { get; } = [];
        private readonly HashSet<string> _portTypeSet = new(StringComparer.Ordinal);
        public Dictionary<Type, Func<IPluginServiceProvider, object>> ServiceFactories { get; } = new();
        public Dictionary<string, ComfyNodeMapping> ComfyMappings { get; } = new(StringComparer.Ordinal);
        public List<IModelFamilyProvider> ModelFamilyProviders { get; } = [];

        public void RegisterNodeFactory(string typeId, Func<NodeBase> factory)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(typeId);
            ArgumentNullException.ThrowIfNull(factory);
            if (!NodeFactories.TryAdd(typeId, factory))
            {
                throw new InvalidDataException($"Plugin '{PluginId}' registered duplicate node type_id '{typeId}'.");
            }
        }

        public void RegisterPortType(string portType)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(portType);
            if (_portTypeSet.Add(portType)) PortTypes.Add(portType);
        }

        public void RegisterService(Type serviceType, object instance)
        {
            ArgumentNullException.ThrowIfNull(serviceType);
            ArgumentNullException.ThrowIfNull(instance);
            if (!ServiceFactories.TryAdd(serviceType, _ => instance))
            {
                throw new InvalidDataException($"Plugin '{PluginId}' registered duplicate service '{serviceType.FullName}'.");
            }
        }

        public void RegisterService(Type serviceType, Func<IPluginServiceProvider, object> factory)
        {
            ArgumentNullException.ThrowIfNull(serviceType);
            ArgumentNullException.ThrowIfNull(factory);
            if (!ServiceFactories.TryAdd(serviceType, factory))
            {
                throw new InvalidDataException($"Plugin '{PluginId}' registered duplicate service '{serviceType.FullName}'.");
            }
        }

        public void RegisterModelFamily(IModelFamilyProvider provider)
        {
            ArgumentNullException.ThrowIfNull(provider);
            if (provider is not IDiffusionModelFamilyProvider &&
                provider is not IVaeFamilyProvider &&
                provider is not ITextEncoderFamilyProvider &&
                provider is not IAudioEncoderFamilyProvider)
            {
                throw new InvalidDataException(
                    $"Plugin '{PluginId}' model family provider '{provider.GetType().FullName}' must implement a typed provider interface.");
            }
            if (ModelFamilyProviders.Any(p => p.GetType() == provider.GetType() &&
                string.Equals(p.FamilyId, provider.FamilyId, StringComparison.Ordinal)))
            {
                throw new InvalidDataException(
                    $"Plugin '{PluginId}' registered duplicate model family provider '{provider.FamilyId}'.");
            }
            ModelFamilyProviders.Add(provider);
        }
    }

    private sealed class PluginLoadContext : AssemblyLoadContext
    {
        private readonly AssemblyDependencyResolver _resolver;

        public PluginLoadContext(string name, string mainAssemblyPath)
            : base(name, isCollectible: true)
        {
            _resolver = new AssemblyDependencyResolver(mainAssemblyPath);
        }

        protected override Assembly? Load(AssemblyName assemblyName)
        {
            // Shared host assemblies always resolve from the Default ALC so plugin code shares the host's types.
            if (IsSharedAssembly(assemblyName.Name)) return null;
            string? path = _resolver.ResolveAssemblyToPath(assemblyName);
            return path is null ? null : LoadFromAssemblyPath(path);
        }

        protected override IntPtr LoadUnmanagedDll(string unmanagedDllName)
        {
            string? path = _resolver.ResolveUnmanagedDllToPath(unmanagedDllName);
            return path is null ? IntPtr.Zero : LoadUnmanagedDllFromPath(path);
        }

        private static bool IsSharedAssembly(string? name)
        {
            if (string.IsNullOrEmpty(name)) return false;
            return name.StartsWith("MxEngine", StringComparison.Ordinal) ||
                   name.StartsWith("System.", StringComparison.Ordinal) ||
                   name is "System" or "netstandard" or "mscorlib";
        }
    }
}
