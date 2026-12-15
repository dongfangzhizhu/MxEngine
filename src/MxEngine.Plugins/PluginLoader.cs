using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>Versioned plugin manifest schema (<c>plugin.json</c>, AGENTS.md C-21, A-56).</summary>
public sealed record PluginManifest(
    int ManifestVersion,
    string PluginId,
    string Version,
    string EntryAssembly,
    string? Description = null);

/// <summary>Represents a loaded plugin assembly and its discovered <see cref="NodeBase"/> types.</summary>
public sealed class LoadedPlugin : IDisposable
{
    private readonly AssemblyLoadContext _alc;

    internal LoadedPlugin(PluginManifest manifest, Assembly assembly, IReadOnlyList<Type> nodeTypes, AssemblyLoadContext alc)
    {
        Manifest = manifest;
        Assembly = assembly;
        NodeTypes = nodeTypes;
        _alc = alc;
    }

    /// <summary>Gets the validated plugin manifest.</summary>
    public PluginManifest Manifest { get; }

    /// <summary>Gets the loaded plugin assembly.</summary>
    public Assembly Assembly { get; }

    /// <summary>Gets all discovered concrete <see cref="NodeBase"/> node types exported by this plugin.</summary>
    public IReadOnlyList<Type> NodeTypes { get; }

    /// <inheritdoc />
    public void Dispose() => _alc.Unload();
}

/// <summary>
/// Isolated <see cref="AssemblyLoadContext"/> plugin loader that validates <c>plugin.json</c> manifests
/// and enforces <see cref="NodeBase"/> inheritance for all plugin-supplied nodes (Audit P1-06, AGENTS.md A-03, C-21).
/// </summary>
public static class PluginLoader
{
    private static readonly JsonSerializerOptions JsonOpts = new() { PropertyNameCaseInsensitive = true };

    /// <summary>Loads a plugin from <paramref name="pluginDirectory"/> containing a versioned <c>plugin.json</c>.</summary>
    public static LoadedPlugin LoadFromDirectory(string pluginDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pluginDirectory);
        string manifestPath = Path.Combine(pluginDirectory, "plugin.json");
        if (!File.Exists(manifestPath))
        {
            throw new FileNotFoundException($"Plugin manifest not found at '{manifestPath}'.", manifestPath);
        }

        PluginManifest manifest = JsonSerializer.Deserialize<PluginManifest>(File.ReadAllText(manifestPath), JsonOpts)
            ?? throw new InvalidDataException("Failed to parse plugin.json.");

        if (manifest.ManifestVersion != 1)
        {
            throw new InvalidDataException($"Unsupported plugin manifest_version {manifest.ManifestVersion} (expected 1).");
        }
        if (string.IsNullOrWhiteSpace(manifest.PluginId) || string.IsNullOrWhiteSpace(manifest.EntryAssembly))
        {
            throw new InvalidDataException("Plugin manifest must specify non-empty pluginId and entryAssembly.");
        }

        string dllPath = Path.GetFullPath(Path.Combine(pluginDirectory, manifest.EntryAssembly));
        string rootDir = Path.GetFullPath(pluginDirectory);
        if (!rootDir.EndsWith(Path.DirectorySeparatorChar)) rootDir += Path.DirectorySeparatorChar;
        if (!dllPath.StartsWith(rootDir, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            throw new UnauthorizedAccessException($"Plugin entryAssembly '{manifest.EntryAssembly}' escapes plugin directory.");
        }
        if (!File.Exists(dllPath))
        {
            throw new FileNotFoundException($"Plugin entry assembly not found at '{dllPath}'.", dllPath);
        }

        var alc = new AssemblyLoadContext($"MxPlugin:{manifest.PluginId}", isCollectible: true);
        Assembly asm = alc.LoadFromAssemblyPath(dllPath);
        List<Type> nodeTypes = asm.GetExportedTypes()
            .Where(t => t.IsClass && !t.IsAbstract && typeof(NodeBase).IsAssignableFrom(t))
            .ToList();

        return new LoadedPlugin(manifest, asm, nodeTypes, alc);
    }
}
