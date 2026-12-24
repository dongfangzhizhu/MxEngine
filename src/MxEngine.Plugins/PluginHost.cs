using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>
/// Host that aggregates all loaded plugins and exposes merged node factories, port types, services and mappings.
/// </summary>
public sealed class PluginHost : IDisposable
{
    private readonly List<LoadedPlugin> _plugins;
    private readonly List<IsolatedPluginProcess> _isolatedProcesses;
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
        List<IsolatedPluginProcess> isolatedProcesses,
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
        _isolatedProcesses = isolatedProcesses;
        _nodeFactories = nodeFactories;
        _portTypes = portTypes;
        _serviceFactories = serviceFactories;
        _comfyMappings = comfyMappings;
        _nodeOwners = nodeOwners;
        _modelFamilyProviders = modelFamilyProviders;
        _ptxModules = ptxModules;
        _nativeOpLibraries = nativeOpLibraries;
    }

    /// <summary>Gets the loaded in-process plugins in load order.</summary>
    public IReadOnlyList<LoadedPlugin> Plugins => _plugins;

    /// <summary>Binds all isolated out-of-process plugin sandboxes to the Host's SINGLE <see cref="IGpuComputeService"/> (Audit I04).</summary>
    public void AttachHostGpu(IGpuComputeService hostGpu)
    {
        ArgumentNullException.ThrowIfNull(hostGpu);
        foreach (IsolatedPluginProcess proc in _isolatedProcesses)
        {
            proc.AttachHostGpu(hostGpu);
        }
    }

    /// <summary>Gets the active out-of-process OS sandboxed plugin child processes (Audit G01, G08).</summary>
    public IReadOnlyList<IsolatedPluginProcess> IsolatedProcesses => _isolatedProcesses;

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
        var isolated = new List<IsolatedPluginProcess>();
        bool isolateOutOfProcess = options?.IsolatePluginsOutOfProcess == true;
        try
        {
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
                    if (isolateOutOfProcess)
                    {
                        // Audit G01, G08, H02: Production out-of-process OS sandbox! Never loads untrusted DLLs into host PID,
                        // AND registers ALL nodes, custom portTypes, comfyMappings, and remote IModelFamilyProvider proxies!
                        string workerExe = options?.SandboxWorkerExecutable
                            ?? throw new InvalidOperationException("PluginLoadOptions.SandboxWorkerExecutable is required when IsolatePluginsOutOfProcess is enabled.");
                        var forwardArgs = options.SandboxForwardArgs is not null
                            ? new List<string>(options.SandboxForwardArgs)
                            : new List<string>();
                        if (!options.RequireIntegrityHash &&
                            !forwardArgs.Contains("--require-plugin-hashes", StringComparer.OrdinalIgnoreCase) &&
                            !forwardArgs.Contains("--dev-unsafe-allow-unhashed", StringComparer.OrdinalIgnoreCase) &&
                            !forwardArgs.Contains("--dev-unsafe", StringComparer.OrdinalIgnoreCase))
                        {
                            forwardArgs.Add("--dev-unsafe-allow-unhashed");
                        }
                        IsolatedPluginProcess proc = IsolatedPluginProcess.Start(
                            workerExe,
                            options.SandboxWorkerAssembly ?? string.Empty,
                            pluginDir,
                            forwardArgs,
                            hostGpuCompute: options.HostGpuCompute,
                            quota: options.SandboxQuota);
                        isolated.Add(proc);
                        SandboxedPluginCapabilities caps = proc.ListCapabilities();
                        foreach (SandboxedNodeDescriptor desc in caps.Nodes)
                        {
                            if (nodeFactories.ContainsKey(desc.TypeId))
                            {
                                throw new InvalidDataException(
                                    $"Duplicate isolated plugin node type_id '{desc.TypeId}' (plugin '{proc.PluginId}' conflicts with '{nodeOwners[desc.TypeId]}').");
                            }
                            SandboxedNodeDescriptor captured = desc;
                            nodeFactories[desc.TypeId] = () => proc.CreateProxyNode(captured);
                            nodeOwners[desc.TypeId] = proc.PluginId;
                        }
                        foreach (string portType in caps.PortTypes)
                        {
                            if (portTypeSet.Add(portType)) portTypes.Add(portType);
                        }
                        foreach ((string mapKey, ComfyNodeMapping mapping) in caps.ComfyMappings)
                        {
                            string effectiveClassType = string.IsNullOrWhiteSpace(mapping.ClassType) ? mapKey : mapping.ClassType;
                            ComfyNodeMapping normalized = mapping with { ClassType = effectiveClassType };
                            if (!comfyMappings.TryGetValue(mapKey, out ComfyNodeMapping? existing))
                            {
                                comfyMappings[mapKey] = normalized;
                            }
                            else if (existing.When is { Count: > 0 } && normalized.When is { Count: > 0 })
                            {
                                string disambiguatedKey = $"{effectiveClassType}@{proc.PluginId}";
                                comfyMappings.TryAdd(disambiguatedKey, normalized);
                            }
                            else
                            {
                                comfyMappings.TryAdd($"{mapKey}@{proc.PluginId}", normalized);
                            }
                        }
                        foreach (SandboxedModelProviderDescriptor mp in caps.ModelProviders)
                        {
                            modelFamilyProviders.Add(proc.CreateModelFamilyProxy(mp));
                        }
                        continue;
                    }

                    LoadedPlugin plugin = PluginLoader.LoadFromDirectory(pluginDir, options);
                    loaded.Add(plugin);
                }
            }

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

            return new PluginHost(loaded, isolated, nodeFactories, portTypes, serviceFactories, comfyMappings, nodeOwners, modelFamilyProviders, ptxModules, nativeOpLibraries);
        }
        catch
        {
            foreach (IsolatedPluginProcess proc in isolated) proc.Dispose();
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
        foreach (IsolatedPluginProcess proc in _isolatedProcesses) proc.Dispose();
        _isolatedProcesses.Clear();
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
