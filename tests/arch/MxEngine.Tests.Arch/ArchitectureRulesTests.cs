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

        string[] builtInNodeProjects = ["MxEngine.Nodes.Core", "MxEngine.Nodes.MossImage"];
        foreach (string proj in builtInNodeProjects)
        {
            Assert.True(refs.TryGetValue(proj, out IReadOnlyList<string>? deps), $"Missing project {proj}");
            Assert.Equal(["MxEngine.Nodes.Sdk"], deps);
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
        string[] nodeDirs =
        [
            Path.Combine(repoRoot, "src", "MxEngine.Nodes.Core"),
            Path.Combine(repoRoot, "src", "MxEngine.Nodes.MossImage"),
        ];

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
}
