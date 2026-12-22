using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>Mapping from a ComfyUI <c>class_type</c> to an MxEngine node type declared by a plugin manifest.</summary>
public sealed record ComfyNodeMapping(
    string TypeId,
    IReadOnlyDictionary<string, string>? WidgetMap = null,
    IReadOnlyDictionary<string, string>? PortMap = null,
    IReadOnlyList<string>? Outputs = null,
    IReadOnlyDictionary<string, IReadOnlyList<string>>? When = null,
    string? ClassType = null);

/// <summary>Resolved PTX module file declared in <c>plugin.json</c> <c>ptxModules</c> (Audit D04).</summary>
public sealed record PluginPtxModule(string PluginId, string ModuleId, string FullPath);

/// <summary>
/// Offline commercial plugin license &amp; entitlement token (<c>license.json</c>, AGENTS.md C-06, C-21, Audit E09).
/// Supports cryptographic issuer verification, expiration, version ranges, machine-fingerprint binding,
/// and offline CRL revocation without any runtime network access.
/// </summary>
public sealed record PluginLicenseToken(
    int LicenseVersion,
    string LicenseId,
    string PluginId,
    string IssuerKeyId,
    DateTimeOffset IssuedUtc,
    DateTimeOffset ExpiresUtc,
    string Signature,
    string? VersionRange = null,
    string? MachineFingerprint = null,
    IReadOnlyList<string>? Entitlements = null);

/// <summary>Versioned plugin manifest schema (<c>plugin.json</c>, AGENTS.md C-21, A-56, Audit P0-06, D03, D04, D06, E09).</summary>
public sealed record PluginManifest(
    int ManifestVersion,
    string PluginId,
    string Version,
    string EntryAssembly,
    string? Description = null,
    int FormatVersion = 1,
    string? Id = null,
    string? SdkVersionRange = null,
    string? HostVersionRange = null,
    IReadOnlyList<string>? Nodes = null,
    IReadOnlyList<string>? RequiredCapabilities = null,
    IReadOnlyList<string>? PtxModules = null,
    string? License = null,
    IReadOnlyList<string>? WebAssets = null,
    IReadOnlyDictionary<string, ComfyNodeMapping>? ComfyMappings = null,
    string? Sha256 = null,
    string? Signature = null,
    string? SignerKeyId = null,
    IReadOnlyList<string>? Permissions = null,
    IReadOnlyList<string>? NativeOpLibraries = null,
    IReadOnlyDictionary<string, string>? FileHashes = null,
    string? LicenseFile = null);

/// <summary>Host capabilities and security policy supplied to <see cref="PluginLoader"/> (Audit P0-06).</summary>
public sealed class PluginLoadOptions
{
    /// <summary>
    /// Gets or sets the set of host capabilities available in the current process (e.g. <c>cuda.sm_89</c>,
    /// <c>quant.int8_convrot</c>). When non-null, every manifest <c>requiredCapabilities</c> entry must be present.
    /// </summary>
    public IReadOnlySet<string>? AvailableCapabilities { get; init; }

    /// <summary>
    /// Gets or sets whether shared host assembly copies shipped inside the plugin directory are tolerated.
    /// Defaults to <c>false</c>: duplicate shared assemblies are rejected (AGENTS.md A-57).
    /// </summary>
    public bool AllowSharedAssemblyCopies { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin manifest MUST declare a valid <c>sha256</c> digest matching its entry DLL.
    /// Even when <c>false</c>, any manifest that declares <c>sha256</c> is unconditionally verified before assembly load.
    /// </summary>
    public bool RequireIntegrityHash { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin MUST carry a valid cryptographic signature (<c>signature</c> + <c>signerKeyId</c>)
    /// verified against <see cref="TrustedPublicKeysPem"/> before its assembly is loaded (Audit P0-06).
    /// </summary>
    public bool RequireSignedPlugins { get; init; }

    /// <summary>
    /// Trusted public keys (ECDSA P-256/P-384 or RSA-PSS SHA-256 SubjectPublicKeyInfo PEM) keyed by <c>signerKeyId</c>.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TrustedPublicKeysPem { get; init; }

    /// <summary>
    /// Optional permission allow-list (e.g. <c>nodes.register</c>, <c>model_family.register</c>, <c>native.ptx</c>).
    /// When non-null, every permission declared in <c>manifest.Permissions</c> (plus <c>native.ptx</c> if PTX modules
    /// are declared) must be present in this allow-list or loading is rejected before assembly execution.
    /// </summary>
    public IReadOnlySet<string>? AllowedPermissions { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin MUST carry a valid, unexpired, non-revoked offline commercial license token
    /// (<c>license.json</c> or <c>manifest.LicenseFile</c>, Audit E09).
    /// </summary>
    public bool RequireValidLicense { get; init; }

    /// <summary>
    /// Trusted license-issuer public keys (ECDSA/RSA-PSS SPKI PEM) keyed by <c>issuerKeyId</c> (Audit E09).
    /// When null, falls back to <see cref="TrustedPublicKeysPem"/>.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TrustedLicenseIssuerKeysPem { get; init; }

    /// <summary>Offline CRL of revoked plugin <c>signerKeyId</c> and license <c>issuerKeyId</c> values (Audit E09).</summary>
    public IReadOnlySet<string>? RevokedKeyIds { get; init; }

    /// <summary>Offline CRL of revoked commercial <c>licenseId</c> values (Audit E09).</summary>
    public IReadOnlySet<string>? RevokedLicenseIds { get; init; }

    /// <summary>Optional host machine fingerprint used to validate machine-bound offline licenses (Audit E09).</summary>
    public string? HostMachineFingerprint { get; init; }

    /// <summary>Optional deterministic UTC timestamp for license validity checks (defaults to <see cref="DateTimeOffset.UtcNow"/>).</summary>
    public DateTimeOffset? EvaluationTimeUtc { get; init; }
}

/// <summary>Service lookup exposed to plugin service factories so plugins can compose over host services.</summary>
public interface IPluginServiceProvider
{
    /// <summary>Resolves a required host or plugin service.</summary>
    T GetRequiredService<T>() where T : class;

    /// <summary>Resolves an optional host or plugin service.</summary>
    object? GetService(Type serviceType);
}

/// <summary>Registration context passed to plugin entry points (<see cref="IPluginEntry"/>, AGENTS.md A-56/A-57).</summary>
public interface IPluginContext
{
    /// <summary>Gets the owning plugin identifier.</summary>
    string PluginId { get; }

    /// <summary>Registers an explicit node factory for <paramref name="typeId"/> (overrides auto-discovery only if not yet registered).</summary>
    void RegisterNodeFactory(string typeId, Func<NodeBase> factory);

    /// <summary>Registers a custom port type so graph validation accepts edges carrying it (A-48).</summary>
    void RegisterPortType(string portType);

    /// <summary>Registers a singleton plugin service instance.</summary>
    void RegisterService(Type serviceType, object instance);

    /// <summary>Registers a plugin service factory resolved lazily against host and plugin services.</summary>
    void RegisterService(Type serviceType, Func<IPluginServiceProvider, object> factory);

    /// <summary>
    /// Registers a model family provider so the host registry can detect and load a new architecture (E-06, A-38/A-39).
    /// The provider must implement one of the typed provider interfaces in <c>MxEngine.Nodes.Sdk</c>.
    /// </summary>
    void RegisterModelFamily(IModelFamilyProvider provider);
}

/// <summary>Optional plugin entry point invoked by the loader after node type discovery.</summary>
public interface IPluginEntry
{
    /// <summary>Configures ports, services and explicit node factories for the plugin.</summary>
    void Configure(IPluginContext context);
}

/// <summary>Represents a loaded plugin assembly and its discovered <see cref="NodeBase"/> types.</summary>
public sealed class LoadedPlugin : IDisposable
{
    private readonly AssemblyLoadContext _alc;

    internal LoadedPlugin(
        PluginManifest manifest,
        Assembly assembly,
        IReadOnlyList<Type> nodeTypes,
        IReadOnlyDictionary<string, Func<NodeBase>> nodeFactories,
        IReadOnlyList<string> portTypes,
        IReadOnlyDictionary<Type, Func<IPluginServiceProvider, object>> serviceFactories,
        IReadOnlyDictionary<string, ComfyNodeMapping> comfyMappings,
        IReadOnlyList<IModelFamilyProvider> modelFamilyProviders,
        IReadOnlyList<PluginPtxModule> resolvedPtxModules,
        IReadOnlyList<string> resolvedNativeOpLibraries,
        AssemblyLoadContext alc,
        PluginLicenseToken? verifiedLicense = null)
    {
        Manifest = manifest;
        Assembly = assembly;
        NodeTypes = nodeTypes;
        NodeFactories = nodeFactories;
        PortTypes = portTypes;
        ServiceFactories = serviceFactories;
        ComfyMappings = comfyMappings;
        ModelFamilyProviders = modelFamilyProviders;
        ResolvedPtxModules = resolvedPtxModules;
        ResolvedNativeOpLibraries = resolvedNativeOpLibraries;
        VerifiedLicense = verifiedLicense;
        _alc = alc;
    }

    /// <summary>Gets the verified offline commercial license token, if present and validated (Audit E09).</summary>
    public PluginLicenseToken? VerifiedLicense { get; }

    /// <summary>Gets the validated plugin manifest.</summary>
    public PluginManifest Manifest { get; }

    /// <summary>Gets the loaded plugin assembly.</summary>
    public Assembly Assembly { get; }

    /// <summary>Gets all discovered concrete <see cref="NodeBase"/> node types exported by this plugin.</summary>
    public IReadOnlyList<Type> NodeTypes { get; }

    /// <summary>Gets the node factories registered by this plugin keyed by node type id.</summary>
    public IReadOnlyDictionary<string, Func<NodeBase>> NodeFactories { get; }

    /// <summary>Gets the custom port types declared by this plugin's nodes or entry point.</summary>
    public IReadOnlyList<string> PortTypes { get; }

    /// <summary>Gets the plugin service factories keyed by service type.</summary>
    public IReadOnlyDictionary<Type, Func<IPluginServiceProvider, object>> ServiceFactories { get; }

    /// <summary>Gets the ComfyUI class_type mappings declared in the plugin manifest.</summary>
    public IReadOnlyDictionary<string, ComfyNodeMapping> ComfyMappings { get; }

    /// <summary>Gets the model family providers registered by this plugin (E-06).</summary>
    public IReadOnlyList<IModelFamilyProvider> ModelFamilyProviders { get; }

    /// <summary>Gets validated PTX module files declared in <c>plugin.json</c> <c>ptxModules</c> (Audit D04).</summary>
    public IReadOnlyList<PluginPtxModule> ResolvedPtxModules { get; }

    /// <summary>Gets validated native C++/CUDA op shared libraries declared in <c>plugin.json</c> <c>nativeOpLibraries</c> (Audit D03).</summary>
    public IReadOnlyList<string> ResolvedNativeOpLibraries { get; }

    /// <inheritdoc />
    public void Dispose() => _alc.Unload();
}

/// <summary>
/// Host that aggregates all loaded plugins and exposes merged node factories, port types, services and mappings.
/// </summary>
public sealed class PluginHost : IDisposable
{
    private readonly List<LoadedPlugin> _plugins;
    private readonly Dictionary<string, Func<NodeBase>> _nodeFactories;
    private readonly List<string> _portTypes;
    private readonly Dictionary<Type, Func<IPluginServiceProvider, object>> _serviceFactories;
    private readonly Dictionary<string, ComfyNodeMapping> _comfyMappings;
    private readonly Dictionary<string, string> _nodeOwners;
    private readonly List<IModelFamilyProvider> _modelFamilyProviders;
    private readonly List<PluginPtxModule> _ptxModules;
    private readonly List<string> _nativeOpLibraries;

    private PluginHost(
        List<LoadedPlugin> plugins,
        Dictionary<string, Func<NodeBase>> nodeFactories,
        List<string> portTypes,
        Dictionary<Type, Func<IPluginServiceProvider, object>> serviceFactories,
        Dictionary<string, ComfyNodeMapping> comfyMappings,
        Dictionary<string, string> nodeOwners,
        List<IModelFamilyProvider> modelFamilyProviders,
        List<PluginPtxModule> ptxModules,
        List<string> nativeOpLibraries)
    {
        _plugins = plugins;
        _nodeFactories = nodeFactories;
        _portTypes = portTypes;
        _serviceFactories = serviceFactories;
        _comfyMappings = comfyMappings;
        _nodeOwners = nodeOwners;
        _modelFamilyProviders = modelFamilyProviders;
        _ptxModules = ptxModules;
        _nativeOpLibraries = nativeOpLibraries;
    }

    /// <summary>Gets the loaded plugins in load order.</summary>
    public IReadOnlyList<LoadedPlugin> Plugins => _plugins;

    /// <summary>Gets merged node factories from all plugins.</summary>
    public IReadOnlyDictionary<string, Func<NodeBase>> NodeFactories => _nodeFactories;

    /// <summary>Gets merged custom port types from all plugins.</summary>
    public IReadOnlyList<string> PortTypes => _portTypes;

    /// <summary>Gets merged ComfyUI mappings from all plugin manifests.</summary>
    public IReadOnlyDictionary<string, ComfyNodeMapping> ComfyMappings => _comfyMappings;

    /// <summary>Gets merged model family providers registered by all plugins (E-06).</summary>
    public IReadOnlyList<IModelFamilyProvider> ModelFamilyProviders => _modelFamilyProviders;

    /// <summary>Gets all validated PTX modules declared across loaded plugins (Audit D04).</summary>
    public IReadOnlyList<PluginPtxModule> ResolvedPtxModules => _ptxModules;

    /// <summary>Gets all validated native op libraries declared across loaded plugins (Audit D03).</summary>
    public IReadOnlyList<string> ResolvedNativeOpLibraries => _nativeOpLibraries;

    /// <summary>
    /// Per-plugin verified permission and PTX-module scope used to sandbox <see cref="IGpuComputeService"/> (Audit E01).
    /// </summary>
    public sealed record PluginExecutionScope(
        string PluginId,
        IReadOnlySet<string> GrantedPermissions,
        IReadOnlySet<string> AllowedPtxModules);

    /// <summary>
    /// Loads all verified plugin native op libraries (<c>.dll</c>/<c>.so</c>) and PTX kernel modules into the
    /// active GPU runtime through the trusted host-only <see cref="IHostNativeExtensionLoader"/> (Audit D03, D04, E01).
    /// </summary>
    public void LoadNativeExtensions(IHostNativeExtensionLoader extensionLoader)
    {
        ArgumentNullException.ThrowIfNull(extensionLoader);
        foreach (string libPath in _nativeOpLibraries)
        {
            extensionLoader.LoadNativeOpLibrary(libPath);
        }
        foreach (PluginPtxModule ptx in _ptxModules)
        {
            extensionLoader.LoadPtxModule(ptx.ModuleId, ptx.FullPath);
        }
    }

    /// <summary>Returns the verified execution scope for the plugin that owns <paramref name="provider"/>, or <c>null</c> for built-in providers (Audit E01).</summary>
    public PluginExecutionScope? GetScopeForProvider(IModelFamilyProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        foreach (LoadedPlugin plugin in _plugins)
        {
            if (plugin.ModelFamilyProviders.Contains(provider))
            {
                var perms = new HashSet<string>(plugin.Manifest.Permissions ?? [], StringComparer.Ordinal);
                var ptxIds = new HashSet<string>(plugin.ResolvedPtxModules.Select(static p => p.ModuleId), StringComparer.Ordinal);
                return new PluginExecutionScope(plugin.Manifest.PluginId, perms, ptxIds);
            }
        }
        return null;
    }

    /// <summary>Returns the verified execution scope for the plugin that owns <paramref name="nodeTypeId"/>, or <c>null</c> for built-in nodes (Audit F04).</summary>
    public PluginExecutionScope? GetScopeForNodeType(string nodeTypeId)
    {
        if (string.IsNullOrWhiteSpace(nodeTypeId)) return null;
        foreach (LoadedPlugin plugin in _plugins)
        {
            if (plugin.NodeFactories.ContainsKey(nodeTypeId))
            {
                var perms = new HashSet<string>(plugin.Manifest.Permissions ?? [], StringComparer.Ordinal);
                var ptxIds = new HashSet<string>(plugin.ResolvedPtxModules.Select(static p => p.ModuleId), StringComparer.Ordinal);
                return new PluginExecutionScope(plugin.Manifest.PluginId, perms, ptxIds);
            }
        }
        return null;
    }

    /// <summary>Returns the aggregate verified scope across all loaded plugins (Audit E01).</summary>
    public PluginExecutionScope GetAggregateVerifiedScope()
    {
        var perms = new HashSet<string>(StringComparer.Ordinal);
        var ptxIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (LoadedPlugin plugin in _plugins)
        {
            if (plugin.Manifest.Permissions is not null)
            {
                foreach (string p in plugin.Manifest.Permissions) perms.Add(p);
            }
            foreach (PluginPtxModule ptx in plugin.ResolvedPtxModules) ptxIds.Add(ptx.ModuleId);
        }
        return new PluginExecutionScope("plugins", perms, ptxIds);
    }

    /// <summary>
    /// Scans <paramref name="directories"/> for plugins. Each entry may either be a plugin directory containing
    /// <c>plugin.json</c> or a parent directory whose immediate subdirectories contain <c>plugin.json</c>.
    /// </summary>
    public static PluginHost LoadFromDirectories(IEnumerable<string> directories, PluginLoadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(directories);
        var loaded = new List<LoadedPlugin>();
        try
        {
            foreach (string rawDir in directories)
            {
                if (string.IsNullOrWhiteSpace(rawDir)) continue;
                string fullDir = Path.GetFullPath(rawDir);
                if (!Directory.Exists(fullDir))
                {
                    throw new DirectoryNotFoundException($"Plugins directory not found: '{fullDir}'.");
                }
                foreach (string pluginDir in EnumeratePluginDirectories(fullDir))
                {
                    LoadedPlugin plugin = PluginLoader.LoadFromDirectory(pluginDir, options);
                    loaded.Add(plugin);
                }
            }

            var nodeFactories = new Dictionary<string, Func<NodeBase>>(StringComparer.Ordinal);
            var portTypes = new List<string>();
            var portTypeSet = new HashSet<string>(StringComparer.Ordinal);
            var serviceFactories = new Dictionary<Type, Func<IPluginServiceProvider, object>>();
            var comfyMappings = new Dictionary<string, ComfyNodeMapping>(StringComparer.Ordinal);
            var nodeOwners = new Dictionary<string, string>(StringComparer.Ordinal);
            var modelFamilyProviders = new List<IModelFamilyProvider>();
            var ptxModules = new List<PluginPtxModule>();
            var ptxModuleIds = new HashSet<string>(StringComparer.Ordinal);
            var nativeOpLibraries = new List<string>();

            foreach (LoadedPlugin plugin in loaded)
            {
                foreach ((string typeId, Func<NodeBase> factory) in plugin.NodeFactories)
                {
                    if (nodeFactories.ContainsKey(typeId))
                    {
                        throw new InvalidDataException(
                            $"Duplicate plugin node type_id '{typeId}' (plugin '{plugin.Manifest.PluginId}' conflicts with '{nodeOwners[typeId]}').");
                    }
                    nodeFactories[typeId] = factory;
                    nodeOwners[typeId] = plugin.Manifest.PluginId;
                }
                foreach (string portType in plugin.PortTypes)
                {
                    if (portTypeSet.Add(portType)) portTypes.Add(portType);
                }
                foreach ((Type serviceType, Func<IPluginServiceProvider, object> factory) in plugin.ServiceFactories)
                {
                    if (!serviceFactories.TryAdd(serviceType, factory))
                    {
                        throw new InvalidDataException(
                            $"Duplicate plugin service registration for '{serviceType.FullName}' in plugin '{plugin.Manifest.PluginId}'.");
                    }
                }
                foreach ((string classType, ComfyNodeMapping mapping) in plugin.ComfyMappings)
                {
                    string effectiveClassType = string.IsNullOrWhiteSpace(mapping.ClassType) ? classType : mapping.ClassType;
                    ComfyNodeMapping normalized = mapping with { ClassType = effectiveClassType };
                    if (!comfyMappings.TryGetValue(classType, out ComfyNodeMapping? existing))
                    {
                        comfyMappings[classType] = normalized;
                    }
                    else if (existing.When is { Count: > 0 } && normalized.When is { Count: > 0 })
                    {
                        // Conditional 'when' mappings for the same ComfyUI class_type across different model families
                        // coexist cleanly under a plugin-qualified key while preserving ClassType for importer dispatch.
                        string disambiguatedKey = $"{effectiveClassType}@{plugin.Manifest.PluginId}";
                        if (!comfyMappings.TryAdd(disambiguatedKey, normalized))
                        {
                            throw new InvalidDataException(
                                $"Duplicate ComfyUI mapping for '{disambiguatedKey}' in plugin '{plugin.Manifest.PluginId}'.");
                        }
                    }
                    else
                    {
                        throw new InvalidDataException(
                            $"Duplicate ComfyUI mapping for '{classType}' in plugin '{plugin.Manifest.PluginId}'.");
                    }
                }
                foreach (IModelFamilyProvider provider in plugin.ModelFamilyProviders)
                {
                    if (modelFamilyProviders.Any(p => p.GetType() == provider.GetType() &&
                        string.Equals(p.FamilyId, provider.FamilyId, StringComparison.Ordinal)))
                    {
                        throw new InvalidDataException(
                            $"Duplicate model family provider '{provider.FamilyId}' in plugin '{plugin.Manifest.PluginId}'.");
                    }
                    modelFamilyProviders.Add(provider);
                }
                foreach (PluginPtxModule ptx in plugin.ResolvedPtxModules)
                {
                    if (!ptxModuleIds.Add(ptx.ModuleId))
                    {
                        throw new InvalidDataException($"Duplicate PTX module id '{ptx.ModuleId}' in plugin '{plugin.Manifest.PluginId}'.");
                    }
                    ptxModules.Add(ptx);
                }
                foreach (string libPath in plugin.ResolvedNativeOpLibraries)
                {
                    nativeOpLibraries.Add(libPath);
                }
            }

            return new PluginHost(loaded, nodeFactories, portTypes, serviceFactories, comfyMappings, nodeOwners, modelFamilyProviders, ptxModules, nativeOpLibraries);
        }
        catch
        {
            foreach (LoadedPlugin plugin in loaded) plugin.Dispose();
            throw;
        }
    }

    private static IEnumerable<string> EnumeratePluginDirectories(string fullDir)
    {
        if (File.Exists(Path.Combine(fullDir, "plugin.json")))
        {
            yield return fullDir;
            yield break;
        }
        foreach (string sub in Directory.EnumerateDirectories(fullDir).OrderBy(static d => d, StringComparer.Ordinal))
        {
            if (File.Exists(Path.Combine(sub, "plugin.json")))
            {
                yield return sub;
            }
        }
    }

    /// <summary>Returns the plugin id that owns <paramref name="typeId"/>, or <c>null</c> for built-in nodes.</summary>
    public string? GetPluginIdForNodeType(string typeId) =>
        _nodeOwners.TryGetValue(typeId, out string? id) ? id : null;

    /// <summary>Materializes all plugin services on top of <paramref name="builtInServices"/> and returns the merged map.</summary>
    public IReadOnlyDictionary<Type, object> ResolveServices(IReadOnlyDictionary<Type, object> builtInServices)
    {
        ArgumentNullException.ThrowIfNull(builtInServices);
        var merged = new Dictionary<Type, object>(builtInServices);
        if (_serviceFactories.Count == 0) return merged;

        var resolver = new ServiceResolver(builtInServices, _serviceFactories);
        foreach (Type serviceType in _serviceFactories.Keys)
        {
            object? instance = resolver.GetService(serviceType);
            if (instance is null)
            {
                throw new InvalidOperationException($"Plugin service factory for '{serviceType.FullName}' returned null.");
            }
            merged[serviceType] = instance;
        }
        return merged;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (LoadedPlugin plugin in _plugins) plugin.Dispose();
        _plugins.Clear();
    }

    private sealed class ServiceResolver : IPluginServiceProvider
    {
        private readonly Dictionary<Type, object> _resolved = new();
        private readonly IReadOnlyDictionary<Type, object> _builtIn;
        private readonly Dictionary<Type, Func<IPluginServiceProvider, object>> _factories;
        private readonly HashSet<Type> _resolving = new();

        public ServiceResolver(
            IReadOnlyDictionary<Type, object> builtIn,
            Dictionary<Type, Func<IPluginServiceProvider, object>> factories)
        {
            _builtIn = builtIn;
            _factories = factories;
        }

        public T GetRequiredService<T>() where T : class
        {
            object? svc = GetService(typeof(T));
            if (svc is not T typed)
            {
                throw new InvalidOperationException($"Required host or plugin service '{typeof(T).Name}' is not registered.");
            }
            return typed;
        }

        public object? GetService(Type serviceType)
        {
            ArgumentNullException.ThrowIfNull(serviceType);
            if (_resolved.TryGetValue(serviceType, out object? existing)) return existing;
            if (_builtIn.TryGetValue(serviceType, out object? builtIn)) return builtIn;
            if (!_factories.TryGetValue(serviceType, out Func<IPluginServiceProvider, object>? factory)) return null;
            if (!_resolving.Add(serviceType))
            {
                throw new InvalidOperationException($"Cyclic plugin service dependency detected at '{serviceType.FullName}'.");
            }
            try
            {
                object instance = factory(this);
                _resolved[serviceType] = instance;
                return instance;
            }
            finally
            {
                _resolving.Remove(serviceType);
            }
        }
    }
}

/// <summary>
/// Isolated <see cref="AssemblyLoadContext"/> plugin loader that validates <c>plugin.json</c> manifests,
/// enforces shared-assembly isolation, and registers plugin nodes/ports/services (AGENTS.md A-03, A-56..A-59, C-21).
/// </summary>
public static class PluginLoader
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

    /// <summary>Computes the lowercase hex SHA-256 digest of <paramref name="filePath"/> (Audit P0-06).</summary>
    public static string ComputeFileSha256Hex(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using FileStream fs = File.OpenRead(filePath);
        byte[] hash = SHA256.HashData(fs);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    /// <summary>
    /// Computes SHA-256 digests for every executable/loadable/web asset file inside <paramref name="pluginDirectory"/>
    /// (Audit D06 whole-directory manifest signing).
    /// </summary>
    public static Dictionary<string, string> ComputeDirectoryFileHashes(string pluginDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pluginDirectory);
        string root = Path.GetFullPath(pluginDirectory);
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            if (!ExecutableOrAssetExtensions.Contains(Path.GetExtension(file))) continue;
            string rel = NormalizeRelPath(Path.GetRelativePath(root, file));
            map[rel] = ComputeFileSha256Hex(file);
        }
        return map;
    }

    private static string NormalizeRelPath(string rel) =>
        rel.Replace('\\', '/').TrimStart('.', '/');

    /// <summary>Builds the canonical UTF-8 payload signed by plugin publishers (Audit P0-06, D06).</summary>
    public static string BuildSignaturePayload(
        string pluginId,
        string version,
        string sha256Hex,
        IReadOnlyDictionary<string, string>? fileHashes = null)
    {
        var sb = new StringBuilder();
        sb.Append("mxengine-plugin-v1\n")
          .Append(pluginId).Append('\n')
          .Append(version).Append('\n')
          .Append(sha256Hex.Trim().ToLowerInvariant());
        if (fileHashes is { Count: > 0 })
        {
            foreach (KeyValuePair<string, string> kv in fileHashes
                .Select(static kv => new KeyValuePair<string, string>(NormalizeRelPath(kv.Key), kv.Value.Trim().ToLowerInvariant()))
                .OrderBy(static kv => kv.Key, StringComparer.Ordinal))
            {
                sb.Append('\n').Append(kv.Key).Append('=').Append(kv.Value);
            }
        }
        return sb.ToString();
    }

    /// <summary>
    /// Verifies a Base64 plugin signature against an ECDSA (P-256/P-384) or RSA-PSS (SHA-256) SubjectPublicKeyInfo PEM.
    /// </summary>
    public static bool VerifyPluginSignature(string payload, string base64Signature, string publicKeyPem)
    {
        if (string.IsNullOrWhiteSpace(payload) ||
            string.IsNullOrWhiteSpace(base64Signature) ||
            string.IsNullOrWhiteSpace(publicKeyPem))
        {
            return false;
        }

        byte[] sigBytes;
        try
        {
            sigBytes = Convert.FromBase64String(base64Signature.Trim());
        }
        catch (FormatException)
        {
            return false;
        }

        byte[] data = Encoding.UTF8.GetBytes(payload);
        try
        {
            using var ecdsa = ECDsa.Create();
            ecdsa.ImportFromPem(publicKeyPem);
            return ecdsa.VerifyData(data, sigBytes, HashAlgorithmName.SHA256);
        }
        catch (CryptographicException)
        {
            // Fall through to RSA-PSS PEM verification.
        }

        try
        {
            using var rsa = RSA.Create();
            rsa.ImportFromPem(publicKeyPem);
            return rsa.VerifyData(data, sigBytes, HashAlgorithmName.SHA256, RSASignaturePadding.Pss);
        }
        catch (CryptographicException)
        {
            return false;
        }
    }

    private static void ValidatePermissions(PluginManifest manifest, PluginLoadOptions? options)
    {
        if (options?.AllowedPermissions is null) return;

        if (manifest.Permissions is { Count: > 0 })
        {
            foreach (string perm in manifest.Permissions)
            {
                if (!options.AllowedPermissions.Contains(perm))
                {
                    throw new UnauthorizedAccessException(
                        $"Plugin '{manifest.PluginId}' requests disallowed permission '{perm}'.");
                }
            }
        }

        if (manifest.PtxModules is { Count: > 0 } && !options.AllowedPermissions.Contains("native.ptx"))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' declares PTX modules but 'native.ptx' permission is not allowed.");
        }

        if (manifest.NativeOpLibraries is { Count: > 0 } && !options.AllowedPermissions.Contains("native.ops"))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' declares native op libraries but 'native.ops' permission is not allowed.");
        }
    }

    private static void VerifyIntegrityAndSignature(
        PluginManifest manifest,
        string pluginDirectory,
        string rootDirWithSep,
        string dllPath,
        PluginLoadOptions? options)
    {
        bool requireHash = options?.RequireIntegrityHash == true || options?.RequireSignedPlugins == true;
        bool hasDeclaredHash = !string.IsNullOrWhiteSpace(manifest.Sha256);
        if (requireHash && !hasDeclaredHash)
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' is missing required 'sha256' integrity digest in plugin.json.");
        }

        string? actualSha256 = null;
        if (hasDeclaredHash)
        {
            actualSha256 = ComputeFileSha256Hex(dllPath);
            string expected = manifest.Sha256!.Trim().ToLowerInvariant();
            if (!CryptographicOperations.FixedTimeEquals(
                Encoding.ASCII.GetBytes(actualSha256),
                Encoding.ASCII.GetBytes(expected)))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' SHA-256 integrity mismatch for '{Path.GetFileName(dllPath)}' (expected {expected}, actual {actualSha256}).");
            }
        }

        // Audit D06: whole-directory integrity check — every sidecar DLL, native op lib, PTX module, and
        // web asset (.js/.mjs/.css/.html) in the plugin directory MUST be hash-verified; unlisted files are rejected!
        bool enforceDirHashes = requireHash || manifest.FileHashes is { Count: > 0 };
        if (enforceDirHashes)
        {
            var normalizedDeclared = new Dictionary<string, string>(StringComparer.Ordinal);
            if (manifest.FileHashes is { Count: > 0 })
            {
                foreach ((string rawRel, string rawHash) in manifest.FileHashes)
                {
                    string rel = NormalizeRelPath(rawRel);
                    string full = Path.GetFullPath(Path.Combine(pluginDirectory, rel));
                    if (!full.StartsWith(rootDirWithSep, PathComparison))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' fileHashes entry '{rawRel}' escapes plugin directory.");
                    }
                    if (!File.Exists(full))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' fileHashes entry '{rawRel}' is missing on disk.");
                    }
                    string actual = ComputeFileSha256Hex(full);
                    string expected = rawHash.Trim().ToLowerInvariant();
                    if (!CryptographicOperations.FixedTimeEquals(
                        Encoding.ASCII.GetBytes(actual),
                        Encoding.ASCII.GetBytes(expected)))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' SHA-256 mismatch for file '{rel}' (expected {expected}, actual {actual}).");
                    }
                    normalizedDeclared[rel] = expected;
                }
            }

            string entryRel = NormalizeRelPath(Path.GetRelativePath(Path.GetFullPath(pluginDirectory), dllPath));
            foreach (string fileOnDisk in Directory.EnumerateFiles(pluginDirectory, "*", SearchOption.AllDirectories))
            {
                if (!ExecutableOrAssetExtensions.Contains(Path.GetExtension(fileOnDisk))) continue;
                string rel = NormalizeRelPath(Path.GetRelativePath(Path.GetFullPath(pluginDirectory), fileOnDisk));
                if (string.Equals(rel, entryRel, PathComparison) && hasDeclaredHash) continue;
                if (!normalizedDeclared.ContainsKey(rel))
                {
                    throw new UnauthorizedAccessException(
                        $"Plugin '{manifest.PluginId}' contains unlisted executable/web asset '{rel}' not covered by manifest fileHashes (Audit D06).");
                }
            }
        }

        bool requireSig = options?.RequireSignedPlugins == true;
        bool hasSig = !string.IsNullOrWhiteSpace(manifest.Signature);
        if (requireSig && !hasSig)
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' is missing required cryptographic 'signature' in plugin.json.");
        }

        if (requireSig || (hasSig && options?.TrustedPublicKeysPem is { Count: > 0 }))
        {
            if (options?.TrustedPublicKeysPem is null || options.TrustedPublicKeysPem.Count == 0)
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' requires signature verification, but no trusted public keys are configured.");
            }
            string keyId = manifest.SignerKeyId ?? string.Empty;
            if (options.RevokedKeyIds is not null && options.RevokedKeyIds.Contains(keyId))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' signerKeyId '{keyId}' has been revoked by the host CRL (Audit E09).");
            }
            if (!options.TrustedPublicKeysPem.TryGetValue(keyId, out string? pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' signerKeyId '{keyId}' is not in the trusted public key store.");
            }

            actualSha256 ??= ComputeFileSha256Hex(dllPath);
            string payload = BuildSignaturePayload(manifest.PluginId, manifest.Version, actualSha256, manifest.FileHashes);
            if (!VerifyPluginSignature(payload, manifest.Signature!, pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' cryptographic signature verification failed for key '{keyId}'.");
            }
        }
    }

    /// <summary>Builds the canonical UTF-8 payload signed by commercial license issuers (Audit E09).</summary>
    public static string BuildLicensePayload(PluginLicenseToken token)
    {
        ArgumentNullException.ThrowIfNull(token);
        string entitlements = token.Entitlements is { Count: > 0 }
            ? string.Join(",", token.Entitlements.OrderBy(static e => e, StringComparer.Ordinal))
            : string.Empty;
        return string.Join('\n',
            "mxengine-license-v1",
            token.LicenseId,
            token.PluginId,
            token.IssuerKeyId,
            token.IssuedUtc.ToUniversalTime().ToString("O"),
            token.ExpiresUtc.ToUniversalTime().ToString("O"),
            token.VersionRange ?? string.Empty,
            token.MachineFingerprint ?? string.Empty,
            entitlements);
    }

    private static PluginLicenseToken? VerifyLicenseAndRevocation(
        PluginManifest manifest,
        string pluginDirectory,
        string rootDirWithSep,
        PluginLoadOptions? options)
    {
        if (!string.IsNullOrWhiteSpace(manifest.SignerKeyId) &&
            options?.RevokedKeyIds is not null &&
            options.RevokedKeyIds.Contains(manifest.SignerKeyId))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' signerKeyId '{manifest.SignerKeyId}' is revoked (Audit E09).");
        }

        string relPath = string.IsNullOrWhiteSpace(manifest.LicenseFile) ? "license.json" : manifest.LicenseFile;
        string fullPath = Path.GetFullPath(Path.Combine(pluginDirectory, relPath));
        if (!fullPath.StartsWith(rootDirWithSep, PathComparison))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' licenseFile '{relPath}' escapes plugin directory.");
        }

        bool fileExists = File.Exists(fullPath);
        if (!fileExists)
        {
            if (options?.RequireValidLicense == true)
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' requires a valid offline license token at '{relPath}' (Audit E09).");
            }
            return null;
        }

        JsonObject obj;
        try
        {
            obj = JsonNode.Parse(File.ReadAllText(fullPath))?.AsObject()
                ?? throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license file is not a valid JSON object.");
        }
        catch (JsonException ex)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' failed to parse license JSON: {ex.Message}", ex);
        }

        int licVer = TryGetInt(obj, "licenseVersion", "license_version") ?? 0;
        if (licVer != 1)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' unsupported licenseVersion {licVer} (expected 1).");
        }

        string licenseId = GetString(obj, "licenseId", "license_id") ?? string.Empty;
        string pluginId = GetString(obj, "pluginId", "plugin_id") ?? string.Empty;
        string issuerKeyId = GetString(obj, "issuerKeyId", "issuer_key_id") ?? string.Empty;
        string? issuedRaw = GetString(obj, "issuedUtc", "issued_utc");
        string? expiresRaw = GetString(obj, "expiresUtc", "expires_utc");
        string signature = GetString(obj, "signature") ?? string.Empty;
        string? versionRange = GetString(obj, "versionRange", "version_range");
        string? machineFp = GetString(obj, "machineFingerprint", "machine_fingerprint");
        IReadOnlyList<string>? entitlements = GetStringArray(obj, "entitlements");

        if (string.IsNullOrWhiteSpace(licenseId) ||
            string.IsNullOrWhiteSpace(pluginId) ||
            string.IsNullOrWhiteSpace(issuerKeyId) ||
            string.IsNullOrWhiteSpace(signature) ||
            !DateTimeOffset.TryParse(issuedRaw, out DateTimeOffset issuedUtc) ||
            !DateTimeOffset.TryParse(expiresRaw, out DateTimeOffset expiresUtc))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license token is missing required fields.");
        }

        if (!string.Equals(pluginId, manifest.PluginId, StringComparison.Ordinal))
        {
            throw new UnauthorizedAccessException(
                $"License '{licenseId}' is scoped to plugin '{pluginId}', not '{manifest.PluginId}'.");
        }

        if (options?.RevokedLicenseIds is not null && options.RevokedLicenseIds.Contains(licenseId))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' has been revoked by CRL (Audit E09).");
        }

        if (options?.RevokedKeyIds is not null && options.RevokedKeyIds.Contains(issuerKeyId))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license issuerKeyId '{issuerKeyId}' has been revoked by CRL (Audit E09).");
        }

        DateTimeOffset now = options?.EvaluationTimeUtc ?? DateTimeOffset.UtcNow;
        if (now < issuedUtc)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' is not valid before {issuedUtc:O}.");
        }
        if (now > expiresUtc)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' expired at {expiresUtc:O}.");
        }

        if (!string.IsNullOrWhiteSpace(versionRange) &&
            !SatisfiesRange(manifest.Version, versionRange))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' version '{manifest.Version}' does not satisfy licensed versionRange '{versionRange}'.");
        }

        if (!string.IsNullOrWhiteSpace(machineFp))
        {
            if (string.IsNullOrWhiteSpace(options?.HostMachineFingerprint) ||
                !CryptographicOperations.FixedTimeEquals(
                    Encoding.UTF8.GetBytes(machineFp.Trim().ToLowerInvariant()),
                    Encoding.UTF8.GetBytes(options.HostMachineFingerprint.Trim().ToLowerInvariant())))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license '{licenseId}' is bound to a different machine fingerprint (Audit E09).");
            }
        }

        IReadOnlyDictionary<string, string>? issuerKeys = options?.TrustedLicenseIssuerKeysPem ?? options?.TrustedPublicKeysPem;
        bool mustVerifySig = options?.RequireValidLicense == true || issuerKeys is { Count: > 0 };
        var token = new PluginLicenseToken(
            licVer, licenseId, pluginId, issuerKeyId, issuedUtc, expiresUtc, signature, versionRange, machineFp, entitlements);

        if (mustVerifySig)
        {
            if (issuerKeys is null || !issuerKeys.TryGetValue(issuerKeyId, out string? pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license issuerKeyId '{issuerKeyId}' is not in the trusted license issuer key store.");
            }
            string payload = BuildLicensePayload(token);
            if (!VerifyPluginSignature(payload, token.Signature, pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license '{licenseId}' signature verification failed for issuer '{issuerKeyId}'.");
            }
        }

        return token;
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
