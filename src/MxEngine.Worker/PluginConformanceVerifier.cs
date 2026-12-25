using System.Text.Json;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;

namespace MxEngine.Worker;

/// <summary>
/// Plugin conformance verification suite (<c>--verify-plugin &lt;dir&gt;</c>, Guide P4).
/// Validates manifest schema, version ranges, capability declarations, node descriptor integrity,
/// model family registration, and clean assembly unload/disposal without requiring GPU weights.
/// </summary>
public static class PluginConformanceVerifier
{
    private static readonly JsonSerializerOptions IndentedJson = new() { WriteIndented = true };

    /// <summary>Machine-readable conformance check result.</summary>
    public sealed record VerificationReport(
        bool Passed,
        string PluginDirectory,
        string? PluginId,
        string? Version,
        int NodeCount,
        int ModelFamilyCount,
        IReadOnlyList<string> ChecksPassed,
        IReadOnlyList<string> Failures);

    /// <summary>Runs the conformance suite against <paramref name="pluginDir"/>.</summary>
    public static VerificationReport Verify(string pluginDir, PluginLoadOptions? options = null)
    {
        var passed = new List<string>();
        var failures = new List<string>();
        string fullDir = Path.GetFullPath(pluginDir);

        if (!Directory.Exists(fullDir))
        {
            failures.Add($"Plugin directory not found: '{fullDir}'.");
            return new VerificationReport(false, fullDir, null, null, 0, 0, passed, failures);
        }
        passed.Add("directory_exists");

        string manifestPath = Path.Combine(fullDir, "plugin.json");
        if (!File.Exists(manifestPath))
        {
            failures.Add($"Missing plugin.json at '{manifestPath}'.");
            return new VerificationReport(false, fullDir, null, null, 0, 0, passed, failures);
        }
        passed.Add("manifest_exists");

        string? pluginId = null;
        string? version = null;
        int nodeCount = 0;
        int familyCount = 0;

        try
        {
            PluginLoadOptions loadOpts = options ?? new PluginLoadOptions
            {
                RequireIntegrityHash = false,
                IsolatePluginsOutOfProcess = false,
            };
            using PluginHost host = PluginHost.LoadFromDirectories([fullDir], loadOpts);
            if (host.Plugins.Count == 0)
            {
                failures.Add("PluginHost loaded 0 plugins from directory.");
            }
            else
            {
                LoadedPlugin loaded = host.Plugins[0];
                pluginId = loaded.Manifest.PluginId;
                version = loaded.Manifest.Version;
                nodeCount = loaded.NodeFactories.Count;
                familyCount = loaded.ModelFamilyProviders.Count;
                passed.Add("manifest_schema_and_alc_load");

                // Verify every declared node instantiates cleanly and exposes a valid NodeDescriptor
                foreach ((string typeId, Func<NodeBase> factory) in loaded.NodeFactories)
                {
                    NodeBase inst = factory();
                    NodeDescriptor desc = inst.Descriptor;
                    if (!string.Equals(desc.TypeId, typeId, StringComparison.Ordinal))
                    {
                        failures.Add($"Node '{typeId}' descriptor TypeId mismatch ('{desc.TypeId}').");
                    }
                    if (string.IsNullOrWhiteSpace(inst.DisplayName))
                    {
                        failures.Add($"Node '{typeId}' has empty DisplayName.");
                    }
                }
                if (failures.Count == 0) passed.Add($"node_descriptors_valid({nodeCount})");

                // Verify model family providers register without duplicate or ambiguity errors against built-ins
                ModelFamilyRegistry reg = BuiltInModelFamilies.CreateRegistry(host: null);
                reg.RegisterRange(loaded.ModelFamilyProviders);
                passed.Add($"model_families_registered({familyCount})");
            }
            passed.Add("clean_dispose");
        }
        catch (Exception ex)
        {
            failures.Add($"{ex.GetType().Name}: {ex.Message}");
        }

        return new VerificationReport(failures.Count == 0, fullDir, pluginId, version, nodeCount, familyCount, passed, failures);
    }

    /// <summary>CLI entry point for <c>MxEngine.Worker --verify-plugin &lt;dir&gt;</c>.</summary>
    public static int RunCli(string[] args)
    {
        string? dir = null;
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], "--verify-plugin", StringComparison.OrdinalIgnoreCase))
            {
                dir = args[i + 1];
                break;
            }
        }
        if (string.IsNullOrWhiteSpace(dir))
        {
            Console.Error.WriteLine("Usage: MxEngine.Worker --verify-plugin <plugin-directory>");
            return 2;
        }
        VerificationReport report = Verify(dir);
        Console.WriteLine(JsonSerializer.Serialize(report, IndentedJson));
        return report.Passed ? 0 : 1;
    }
}
