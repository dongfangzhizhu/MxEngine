using System.Xml.Linq;
using Xunit;

namespace MxEngine.Tests.Arch;

/// <summary>
/// Architecture guard tests enforcing AGENTS.md A-01..A-05, A-60, C-10, C-23.
/// </summary>
public sealed class ArchitectureRulesTests
{
    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md")) &&
                Directory.Exists(Path.Combine(dir.FullName, "src")))
            {
                return dir.FullName;
            }
            dir = dir.Parent;
        }

        throw new InvalidOperationException("Could not locate repository root containing AGENTS.md and src/.");
    }

    private static Dictionary<string, IReadOnlyList<string>> LoadProjectReferences(string repoRoot)
    {
        var result = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        foreach (string csproj in Directory.EnumerateFiles(Path.Combine(repoRoot, "src"), "*.csproj", SearchOption.AllDirectories))
        {
            string name = Path.GetFileNameWithoutExtension(csproj);
            XDocument doc = XDocument.Load(csproj);
            List<string> refs = doc.Descendants("ProjectReference")
                .Select(e => e.Attribute("Include")?.Value)
                .Where(v => !string.IsNullOrWhiteSpace(v))
                .Select(v => Path.GetFileNameWithoutExtension(v!.Replace('\\', '/')))
                .ToList();
            result[name] = refs;
        }

        return result;
    }

    [Fact]
    public void Rule_C10_OnlyInteropProjectAllowsUnsafeBlocks()
    {
        string repoRoot = FindRepoRoot();
        foreach (string csproj in Directory.EnumerateFiles(Path.Combine(repoRoot, "src"), "*.csproj", SearchOption.AllDirectories))
        {
            string name = Path.GetFileNameWithoutExtension(csproj);
            XDocument doc = XDocument.Load(csproj);
            bool allowsUnsafe = doc.Descendants("AllowUnsafeBlocks")
                .Any(e => string.Equals(e.Value.Trim(), "true", StringComparison.OrdinalIgnoreCase));

            if (name == "MxEngine.Interop")
            {
                Assert.True(allowsUnsafe, "MxEngine.Interop must enable AllowUnsafeBlocks.");
            }
            else
            {
                Assert.False(allowsUnsafe, $"Rule C-10 violation: {name} must NOT enable AllowUnsafeBlocks.");
            }
        }
    }

    [Fact]
    public void Rule_A01_A02_StrictDownwardLayering()
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, IReadOnlyList<string>> refs = LoadProjectReferences(repoRoot);

        // Nodes.* must not reference Interop
        foreach ((string proj, IReadOnlyList<string> deps) in refs)
        {
            if (proj.StartsWith("MxEngine.Nodes.", StringComparison.Ordinal))
            {
                Assert.DoesNotContain("MxEngine.Interop", deps);
            }

            if (proj.StartsWith("MxEngine.Models.", StringComparison.Ordinal))
            {
                Assert.DoesNotContain(deps, d => d.StartsWith("MxEngine.Nodes.", StringComparison.Ordinal));
            }
        }

        // Core layers must not depend on MxEngine.Models.MossImage (A-02)
        string[] coreProjects =
        [
            "MxEngine.Interop",
            "MxEngine.Platform",
            "MxEngine.Runtime",
            "MxEngine.Formats",
            "MxEngine.Models.Abstractions",
            "MxEngine.Sampling",
            "MxEngine.Engine",
        ];

        foreach (string core in coreProjects)
        {
            if (refs.TryGetValue(core, out IReadOnlyList<string>? deps))
            {
                Assert.DoesNotContain("MxEngine.Models.MossImage", deps);
            }
        }
    }

    [Fact]
    public void Rule_A03_BuiltInNodesOnlyReferenceNodesSdk()
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, IReadOnlyList<string>> refs = LoadProjectReferences(repoRoot);

        // Audit P2-01: dynamically discover ALL MxEngine.Nodes.* projects (never hardcode allowlist)
        List<string> builtInNodeProjects = refs.Keys
            .Where(k => k.StartsWith("MxEngine.Nodes.", StringComparison.Ordinal) &&
                        !string.Equals(k, "MxEngine.Nodes.Sdk", StringComparison.Ordinal) &&
                        !k.EndsWith(".Generators", StringComparison.Ordinal))
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToList();

        Assert.True(builtInNodeProjects.Count >= 7, $"Expected at least 7 built-in node projects, found {builtInNodeProjects.Count}.");
        foreach (string proj in builtInNodeProjects)
        {
            Assert.True(refs.TryGetValue(proj, out IReadOnlyList<string>? deps), $"Missing project {proj}");
            Assert.Equal(["MxEngine.Nodes.Sdk"], deps);
        }
    }

    [Fact]
    public void Rule_A38_EveryModelProjectImplementsIModelFamily()
    {
        string repoRoot = FindRepoRoot();
        string srcDir = Path.Combine(repoRoot, "src");
        List<string> modelDirs = Directory.EnumerateDirectories(srcDir, "MxEngine.Models.*")
            .Where(d => !Path.GetFileName(d).Equals("MxEngine.Models.Abstractions", StringComparison.Ordinal))
            .ToList();

        Assert.True(modelDirs.Count >= 6, $"Expected at least 6 model family projects, found {modelDirs.Count}.");
        foreach (string dir in modelDirs)
        {
            bool implementsFamily = Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories)
                .Where(f => !f.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) &&
                            !f.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
                .Any(f => File.ReadAllText(f).Contains(": IModelFamily", StringComparison.Ordinal));
            Assert.True(implementsFamily, $"Model project '{Path.GetFileName(dir)}' must implement IModelFamily (AGENTS.md A-38, Audit P2-01).");
        }
    }

    [Fact]
    public void Rule_A04_ComfyCompatHasNoInboundReferences()
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, IReadOnlyList<string>> refs = LoadProjectReferences(repoRoot);

        foreach ((string proj, IReadOnlyList<string> deps) in refs)
        {
            Assert.DoesNotContain("MxEngine.Server.ComfyCompat", deps);
        }
    }

    [Fact]
    public void Rule_A60_ServerDoesNotReferenceCudaOrModels()
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, IReadOnlyList<string>> refs = LoadProjectReferences(repoRoot);

        Assert.True(refs.TryGetValue("MxEngine.Server", out IReadOnlyList<string>? deps));
        Assert.DoesNotContain("MxEngine.Interop", deps);
        Assert.DoesNotContain("MxEngine.Runtime", deps);
        Assert.DoesNotContain(deps, d => d.StartsWith("MxEngine.Models.", StringComparison.Ordinal));
    }

    [Fact]
    public void Rule_C23_OsPlatformChecksIsolatedToPlatformProject()
    {
        string repoRoot = FindRepoRoot();
        foreach (string csFile in Directory.EnumerateFiles(Path.Combine(repoRoot, "src"), "*.cs", SearchOption.AllDirectories))
        {
            if (csFile.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
                csFile.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            {
                continue;
            }

            if (csFile.Contains($"{Path.DirectorySeparatorChar}MxEngine.Platform{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            {
                continue;
            }

            string content = File.ReadAllText(csFile);
            Assert.DoesNotContain("RuntimeInformation.IsOSPlatform", content, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void Rule_AllBuiltInNodesInheritFromNodeBase()
    {
        string repoRoot = FindRepoRoot();
        // Audit P2-01: dynamically discover ALL MxEngine.Nodes.* directories so no new node project is ever skipped
        List<string> nodeDirs = Directory.EnumerateDirectories(Path.Combine(repoRoot, "src"), "MxEngine.Nodes.*")
            .Where(d => !Path.GetFileName(d).Equals("MxEngine.Nodes.Sdk", StringComparison.Ordinal) &&
                        !Path.GetFileName(d).EndsWith(".Generators", StringComparison.Ordinal))
            .ToList();

        Assert.True(nodeDirs.Count >= 7, $"Expected at least 7 built-in node directories, found {nodeDirs.Count}.");

        int checkedClasses = 0;
        foreach (string dir in nodeDirs)
        {
            foreach (string csFile in Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories))
            {
                if (csFile.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
                    csFile.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
                {
                    continue;
                }

                string content = File.ReadAllText(csFile);
                Assert.DoesNotContain(": INode", content, StringComparison.Ordinal);
                if (content.Contains(": NodeBase", StringComparison.Ordinal))
                {
                    checkedClasses++;
                }
            }
        }

        Assert.True(checkedClasses >= 2, "Expected built-in node classes inheriting from NodeBase.");
    }

    [Fact]
    public void Rule_AllWebUiNodesInheritFromMxNodeBase()
    {
        string repoRoot = FindRepoRoot();
        string wwwroot = Path.Combine(repoRoot, "src", "MxEngine.Server", "wwwroot");
        string baseJs = Path.Combine(wwwroot, "js", "node-base.js");
        string nodesJs = Path.Combine(wwwroot, "js", "nodes.js");

        Assert.True(File.Exists(Path.Combine(wwwroot, "index.html")), "WebUI index.html missing.");
        Assert.True(File.Exists(baseJs), "WebUI node-base.js missing.");
        Assert.True(File.Exists(nodesJs), "WebUI nodes.js missing.");

        string baseContent = File.ReadAllText(baseJs);
        Assert.Contains("export class MxNodeBase", baseContent, StringComparison.Ordinal);
        Assert.Contains("instanceof MxNodeBase", baseContent, StringComparison.Ordinal);

        string nodesContent = File.ReadAllText(nodesJs);
        string[] lines = nodesContent.Split('\n');
        int nodeClasses = 0;
        foreach (string line in lines)
        {
            string trimmed = line.Trim();
            if (trimmed.StartsWith("export class ", StringComparison.Ordinal))
            {
                Assert.Contains(" extends MxNodeBase", trimmed, StringComparison.Ordinal);
                nodeClasses++;
            }
        }
        Assert.True(nodeClasses >= 12, $"Expected >= 12 WebUI nodes extending MxNodeBase, found {nodeClasses}.");
    }

    [Fact]
    public void Rule_A03_AllPluginsOnlyReferenceNodesSdk()
    {
        string repoRoot = FindRepoRoot();
        string[] roots = [Path.Combine(repoRoot, "plugins"), Path.Combine(repoRoot, "tests", "plugins")];
        int checkedPlugins = 0;

        foreach (string root in roots)
        {
            if (!Directory.Exists(root)) continue;
            foreach (string csproj in Directory.EnumerateFiles(root, "*.csproj", SearchOption.AllDirectories))
            {
                if (csproj.Contains($"{Path.DirectorySeparatorChar}probe{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                XDocument doc = XDocument.Load(csproj);
                List<string> refs = doc.Descendants("ProjectReference")
                    .Select(e => e.Attribute("Include")?.Value)
                    .Where(v => !string.IsNullOrWhiteSpace(v))
                    .Select(v => Path.GetFileNameWithoutExtension(v!.Replace('\\', '/')))
                    .ToList();
                // Plugins may only reference MxEngine.Nodes.Sdk (and optionally MxEngine.Plugins for IPluginEntry).
                // They must NEVER reference Interop, Runtime, Engine, Worker, Server, or Models.* (AGENTS.md A-03).
                Assert.Contains("MxEngine.Nodes.Sdk", refs);
                foreach (string dep in refs)
                {
                    Assert.True(
                        dep is "MxEngine.Nodes.Sdk" or "MxEngine.Plugins",
                        $"Plugin '{Path.GetFileName(csproj)}' has forbidden dependency '{dep}'.");
                }
                if (Path.GetFileNameWithoutExtension(csproj) == "MxEngine.GpuModelTestPlugin" ||
                    root.EndsWith($"{Path.DirectorySeparatorChar}plugins", StringComparison.OrdinalIgnoreCase) &&
                    !root.Contains($"{Path.DirectorySeparatorChar}tests{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase))
                {
                    Assert.Equal(["MxEngine.Nodes.Sdk"], refs);
                }
                checkedPlugins++;
            }
        }

                Assert.True(checkedPlugins >= 5, $"Expected at least 5 production plugin projects, found {checkedPlugins}.");
    }

    [Fact]
    public void Rule_H01_H05_NoZeroCallBaitClassesOrDuplicateCorePlans()
    {
        string repoRoot = FindRepoRoot();

        // Audit H01: forbid 0-call bait GPU runner files under plugins/
        string pluginsDir = Path.Combine(repoRoot, "plugins");
        foreach (string csFile in Directory.EnumerateFiles(pluginsDir, "*.cs", SearchOption.AllDirectories))
        {
            if (csFile.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
                csFile.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            {
                continue;
            }
            string content = File.ReadAllText(csFile);
            Assert.DoesNotContain("AceMusicPluginAudioVaeGpuRunner", content, StringComparison.Ordinal);
            Assert.DoesNotContain("YuE2PluginAudioVaeGpuRunner", content, StringComparison.Ordinal);
        }

        // Audit H05 (Single Source of Truth): forbid re-introducing duplicate core Plans owned by official plugins
        string[] forbiddenCoreDuplicates =
        [
            Path.Combine(repoRoot, "src", "MxEngine.Models.ZImage", "ZImageFullDitPlan.cs"),
            Path.Combine(repoRoot, "src", "MxEngine.Models.ZImage", "ZImageNunchakuSvdqPlan.cs"),
            Path.Combine(repoRoot, "src", "MxEngine.Models.ZImage", "ZImageControlNetPlan.cs"),
            Path.Combine(repoRoot, "src", "MxEngine.Models.QwenImage", "QwenImage21VaeDecoderPlan.cs"),
            Path.Combine(repoRoot, "src", "MxEngine.Models.QwenImage", "QwenImage21VaeEncoderPlan.cs"),
        ];
        foreach (string forbidden in forbiddenCoreDuplicates)
        {
            Assert.False(File.Exists(forbidden), $"Audit H05 violation: duplicate core plan '{Path.GetFileName(forbidden)}' must live only in its official plugin.");
        }

        // Audit H06: experimental YuE2 plugin must be quarantined outside production plugins/
        Assert.False(Directory.Exists(Path.Combine(pluginsDir, "yue2")), "Audit H06 violation: experimental yue2 plugin must live in plugins-experimental/.");
    }

    [Fact]
    public void Rule_A02_NodesSdkContainsNoModelFamilySpecificContracts()
    {
        string repoRoot = FindRepoRoot();
        string sdkDir = Path.Combine(repoRoot, "src", "MxEngine.Nodes.Sdk");
        string[] forbiddenTokens = ["AceMusic", "MossImage", "ZImage", "QwenImage", "LongCat", "MiniMax", "YuE2"];

        foreach (string csFile in Directory.EnumerateFiles(sdkDir, "*.cs", SearchOption.AllDirectories))
        {
            if (csFile.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
                csFile.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            {
                continue;
            }
            string fileName = Path.GetFileName(csFile);
            foreach (string token in forbiddenTokens)
            {
                Assert.DoesNotContain(token, fileName, StringComparison.OrdinalIgnoreCase);
            }
            // Check public type declarations (ignore XML doc comments mentioning examples)
            foreach (string line in File.ReadLines(csFile))
            {
                string trimmed = line.Trim();
                if (trimmed.StartsWith("public ", StringComparison.Ordinal))
                {
                    foreach (string token in forbiddenTokens)
                    {
                        Assert.DoesNotContain(token, trimmed, StringComparison.OrdinalIgnoreCase);
                    }
                }
            }
        }
    }
}
