using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text.RegularExpressions;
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
                // A-47: analyzer-only generator references do not add runtime assembly dependencies.
                .Where(e => !string.Equals(e.Attribute("OutputItemType")?.Value, "Analyzer", StringComparison.OrdinalIgnoreCase))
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

        // Core layers must not depend on external model packages (A-02, Audit P1-2)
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

        string[] externalModelPackages =
        [
            "MxEngine.Models.AceMusic",
            "MxEngine.Models.MossImage",
        ];

        foreach (string core in coreProjects)
        {
            if (refs.TryGetValue(core, out IReadOnlyList<string>? deps))
            {
                foreach (string model in externalModelPackages)
                {
                    Assert.DoesNotContain(model, deps);
                }
            }
        }

        // Only the Worker composition root (and tests) may link external model packages.
        foreach ((string proj, IReadOnlyList<string> deps) in refs)
        {
            if (proj == "MxEngine.Worker")
            {
                continue;
            }

            foreach (string model in externalModelPackages)
            {
                Assert.DoesNotContain(deps, d => string.Equals(d, model, StringComparison.OrdinalIgnoreCase));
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

        // ADR-0006: moss_image.* nodes moved to plugins/moss-image; core still hosts Core/ZImage/QwenImage node projects.
        Assert.True(builtInNodeProjects.Count >= 3, $"Expected at least 3 built-in node projects, found {builtInNodeProjects.Count}.");
        foreach (string proj in builtInNodeProjects)
        {
            Assert.True(refs.TryGetValue(proj, out IReadOnlyList<string>? deps), $"Missing project {proj}");
            Assert.Equal(["MxEngine.Nodes.Sdk"], deps);
        }
    }

    [Fact]
    public void Rule_A47_NodeSchemasAreGeneratedFromAttributesInsteadOfHandWrittenOverrides()
    {
        string repoRoot = FindRepoRoot();
        string srcDir = Path.Combine(repoRoot, "src");
        var files = new List<string>();

        foreach (string dir in Directory.EnumerateDirectories(srcDir, "MxEngine.Nodes.*"))
        {
            string name = Path.GetFileName(dir);
            if (name.Equals("MxEngine.Nodes.Sdk", StringComparison.Ordinal) ||
                name.EndsWith(".Generators", StringComparison.Ordinal))
            {
                continue;
            }

            files.AddRange(Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories)
                .Where(f => !IsBuildArtifact(f)));
        }

        string pluginsDir = Path.Combine(repoRoot, "plugins");
        files.AddRange(Directory.EnumerateFiles(pluginsDir, "*.cs", SearchOption.AllDirectories)
            .Where(f => !IsBuildArtifact(f) &&
                        !f.Contains($"{Path.DirectorySeparatorChar}probe{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase)));

        int nodeClassCount = 0;
        foreach (string file in files)
        {
            string content = File.ReadAllText(file);
            if (!content.Contains(": NodeBase", StringComparison.Ordinal))
            {
                continue;
            }

            // A-47: runtime schema must come from the source generator, never hand-written overrides.
            Assert.DoesNotContain("override string TypeId", content, StringComparison.Ordinal);
            Assert.DoesNotContain("override string DisplayName", content, StringComparison.Ordinal);
            Assert.DoesNotContain("override string Category", content, StringComparison.Ordinal);
            Assert.DoesNotContain("override IReadOnlyList<PortDescriptor> Inputs", content, StringComparison.Ordinal);
            Assert.DoesNotContain("override IReadOnlyList<PortDescriptor> Outputs", content, StringComparison.Ordinal);
            Assert.DoesNotContain("override IReadOnlyList<NodeWidgetSpec> Widgets", content, StringComparison.Ordinal);

            int declared = Regex.Count(content, @"public sealed partial class \w+ : NodeBase");
            int attributed = Regex.Count(content, @"\[MxNode\(");
            Assert.True(declared > 0, $"Node file '{file}' must declare 'public sealed partial class ... : NodeBase' for the A-47 generator.");
            Assert.Equal(declared, attributed);
            nodeClassCount += declared;
        }

        Assert.True(nodeClassCount >= 60, $"Expected >= 60 attribute-declared node classes, found {nodeClassCount}.");

        // Every built-in node project and production plugin must wire the generator as an analyzer.
        foreach (string csproj in EnumerateGeneratorConsumerProjects(repoRoot))
        {
            XDocument doc = XDocument.Load(csproj);
            bool wired = doc.Descendants("ProjectReference").Any(e =>
                (e.Attribute("Include")?.Value ?? string.Empty).EndsWith("MxEngine.Nodes.Sdk.Generators.csproj", StringComparison.OrdinalIgnoreCase) &&
                string.Equals(e.Attribute("OutputItemType")?.Value, "Analyzer", StringComparison.OrdinalIgnoreCase) &&
                string.Equals(e.Attribute("ReferenceOutputAssembly")?.Value, "false", StringComparison.OrdinalIgnoreCase));
            Assert.True(wired, $"Project '{Path.GetFileName(csproj)}' must reference MxEngine.Nodes.Sdk.Generators as an analyzer (AGENTS.md A-47).");
        }
    }

    private static bool IsBuildArtifact(string path) =>
        path.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
        path.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal);

    private static IEnumerable<string> EnumerateGeneratorConsumerProjects(string repoRoot)
    {
        string srcDir = Path.Combine(repoRoot, "src");
        foreach (string csproj in Directory.EnumerateFiles(srcDir, "*.csproj", SearchOption.AllDirectories))
        {
            string name = Path.GetFileNameWithoutExtension(csproj);
            if (name.StartsWith("MxEngine.Nodes.", StringComparison.Ordinal) &&
                !name.Equals("MxEngine.Nodes.Sdk", StringComparison.Ordinal) &&
                !name.EndsWith(".Generators", StringComparison.Ordinal))
            {
                yield return csproj;
            }
        }

        foreach (string csproj in Directory.EnumerateFiles(Path.Combine(repoRoot, "plugins"), "*.csproj", SearchOption.AllDirectories))
        {
            if (csproj.Contains($"{Path.DirectorySeparatorChar}probe{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            // External host-linked model packages (Audit P1-2) declare no NodeBase types, so they never consume the node generator.
            if (IsModelPackageProject(csproj))
            {
                continue;
            }

            yield return csproj;
        }
    }

    private static bool IsModelPackageProject(string csproj)
    {
        XDocument doc = XDocument.Load(csproj);
        return doc.Descendants("MxModelPackage").Any(e =>
            string.Equals(e.Value.Trim(), "true", StringComparison.OrdinalIgnoreCase));
    }

    private static List<string> LoadPluginProjectReferences(string csproj)
    {
        XDocument doc = XDocument.Load(csproj);
        return doc.Descendants("ProjectReference")
            // A-47: analyzer-only generator references do not add runtime assembly dependencies.
            .Where(e => !string.Equals(e.Attribute("OutputItemType")?.Value, "Analyzer", StringComparison.OrdinalIgnoreCase))
            .Select(e => e.Attribute("Include")?.Value)
            .Where(v => !string.IsNullOrWhiteSpace(v))
            .Select(v => Path.GetFileNameWithoutExtension(v!.Replace('\\', '/')))
            .ToList();
    }

    [Fact]
    public void Rule_A38_EveryModelProjectImplementsIModelFamily()
    {
        string repoRoot = FindRepoRoot();
        string srcDir = Path.Combine(repoRoot, "src");
        string pluginsDir = Path.Combine(repoRoot, "plugins");

        // Audit P1-2 / Phase 3: core src/ must not host any family-specific model implementation.
        List<string> coreModelDirs = Directory.EnumerateDirectories(srcDir, "MxEngine.Models.*")
            .Where(d => !Path.GetFileName(d).Equals("MxEngine.Models.Abstractions", StringComparison.Ordinal))
            .ToList();
        Assert.Empty(coreModelDirs);

        // Every model family project is an external host-linked package under plugins/<family>/model/.
        List<string> modelDirs = Directory.EnumerateDirectories(pluginsDir, "MxEngine.Models.*", SearchOption.AllDirectories)
            .Where(d => !IsBuildArtifact(d))
            .ToList();

        Assert.True(modelDirs.Count >= 2, $"Expected at least 2 external model family projects under plugins/, found {modelDirs.Count}.");
        foreach (string dir in modelDirs)
        {
            bool implementsFamily = Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories)
                .Where(f => !IsBuildArtifact(f))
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

        Assert.True(nodeDirs.Count >= 3, $"Expected at least 3 built-in node directories, found {nodeDirs.Count}.");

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

                // Audit P1-2: host-linked external model packages co-located with a plugin are NOT SDK-only
                // plugin entry assemblies; their dependency envelope is enforced by Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers.
                if (IsModelPackageProject(csproj))
                {
                    continue;
                }

                List<string> refs = LoadPluginProjectReferences(csproj);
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
    public void Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers()
    {
        string repoRoot = FindRepoRoot();
        string pluginsDir = Path.Combine(repoRoot, "plugins");
        var allowed = new HashSet<string>(StringComparer.Ordinal)
        {
            "MxEngine.Interop",
            "MxEngine.Runtime",
            "MxEngine.Models.Abstractions",
            "MxEngine.Formats",
            "MxEngine.Tokenizers",
            "MxEngine.Sampling",
            // ADR-0006 (human-approved Q-001 Option A): model packages own their family GPU handles
            // (IModelHandle / IVaeHandle / ITextEncoderHandle / IAudioVaeHandle and payload contracts live
            // in the public Nodes.Sdk contract assembly). Internal host/executor layers remain forbidden below.
            "MxEngine.Nodes.Sdk",
        };
        int checkedPackages = 0;

        foreach (string csproj in Directory.EnumerateFiles(pluginsDir, "*.csproj", SearchOption.AllDirectories))
        {
            if (IsBuildArtifact(csproj) || !IsModelPackageProject(csproj))
            {
                continue;
            }

            List<string> refs = LoadPluginProjectReferences(csproj);
            Assert.NotEmpty(refs);
            foreach (string dep in refs)
            {
                Assert.True(
                    allowed.Contains(dep),
                    $"External model package '{Path.GetFileName(csproj)}' has forbidden dependency '{dep}' (Audit P1-2, ADR-0006).");
                Assert.False(
                    dep is "MxEngine.Worker" or "MxEngine.Engine" or "MxEngine.Plugins" or "MxEngine.Server"
                        or "MxEngine.Server.ComfyCompat" or "MxEngine.Platform" or "MxEngine.Nodes.Core",
                    $"ADR-0006 violation: model package must not reference internal host/executor assembly '{dep}'.");
            }

            checkedPackages++;
        }

        Assert.True(checkedPackages >= 2, $"Expected at least 2 external model packages under plugins/, found {checkedPackages}.");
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
    public void Rule_I01_To_I05_Audit936ff9fRedlines()
    {
        string repoRoot = FindRepoRoot();

        // I01 & J05: fused_quant_gemm.cu MUST use CUTLASS 3.x CuTe Tensor Core MMA atoms and ZERO scalar ldexpf()
        string fusedCu = File.ReadAllText(Path.Combine(repoRoot, "native", "src", "kernels", "quant", "fused_quant_gemm.cu"));
        Assert.Contains("cute::SM80_16x8x16_F32BF16BF16F32_TN", fusedCu, StringComparison.Ordinal);
        Assert.Contains("cute::SM80_CP_ASYNC_CACHEGLOBAL", fusedCu, StringComparison.Ordinal);
        Assert.Contains("fused_w8a16_fp8_small_m_splitk_kernel", fusedCu, StringComparison.Ordinal);
        Assert.DoesNotContain("ldexpf(", fusedCu, StringComparison.Ordinal);
        Assert.DoesNotContain("asm volatile(\"mma.sync", fusedCu, StringComparison.Ordinal);

        // I03 & J04: ZERO hand-rolled crypto, ZERO LoadLibraryA("libcrypto-3-x64.dll"), static libsodium linked cleanly
        Assert.False(File.Exists(Path.Combine(repoRoot, "src", "MxEngine.Plugins", "Ed25519Crypto.cs")),
            "Audit I03 violation: hand-rolled Ed25519Crypto.cs must never exist.");
        string secureCpp = File.ReadAllText(Path.Combine(repoRoot, "native", "src", "core", "mx_secure_weights.cpp"));
        Assert.Contains("#include <sodium.h>", secureCpp, StringComparison.Ordinal);
        Assert.Contains("crypto_sign_ed25519_verify_detached", secureCpp, StringComparison.Ordinal);
        Assert.Contains("crypto_aead_chacha20poly1305_ietf_decrypt_detached", secureCpp, StringComparison.Ordinal);
        Assert.Contains("sodium_memzero", secureCpp, StringComparison.Ordinal);
        Assert.DoesNotContain("LoadLibraryA", secureCpp, StringComparison.Ordinal);
        Assert.DoesNotContain("libcrypto-3-x64.dll", secureCpp, StringComparison.Ordinal);
        Assert.DoesNotContain("chacha20_block", secureCpp, StringComparison.Ordinal);
        Assert.DoesNotContain("poly1305_mac", secureCpp, StringComparison.Ordinal);
        string storesCs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Worker", "CudaGpuComputeService.Stores.cs"));
        Assert.Contains("EncryptedWeightContainer", storesCs, StringComparison.Ordinal);
        Assert.Contains("BufUploadEncryptedAead", storesCs, StringComparison.Ordinal);

        // I04 & J02: RunPluginSandboxMode has 0 local CUDA Contexts; HostGpuRpcDispatcher enforces path whitelist, VRAM quota & real LoRA layers
        string workerProg = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Worker", "Program.cs"));
        int sbxStart = workerProg.IndexOf("private static int RunPluginSandboxMode(", StringComparison.Ordinal);
        Assert.True(sbxStart > 0);
        string sbxBody = workerProg[sbxStart..];
        Assert.DoesNotContain("ContextCreate", sbxBody, StringComparison.Ordinal);
        Assert.Contains("RemoteHostGpuComputeService", sbxBody, StringComparison.Ordinal);
        Assert.Contains("\"has_local_cuda_context\"] = false", sbxBody, StringComparison.Ordinal);
        string dispatcherCs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Plugins", "HostGpuRpcDispatcher.cs"));
        Assert.Contains("ValidateAssetPath", dispatcherCs, StringComparison.Ordinal);
        Assert.Contains("ReserveVramQuota", dispatcherCs, StringComparison.Ordinal);
        Assert.Contains("patch.LayerKeys", dispatcherCs, StringComparison.Ordinal);

        // I02 & J01: Declarative MxGraph 1:1 op parity, real torch.export in export_mxgraph.py, flagship SD1.5 + Z-Image graphs
        string compilerCs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Nodes.Sdk", "MxGraphPlanCompiler.cs"));
        foreach (string reqOp in new[] { "\"lora_bypass\"", "\"fp8_gemm\"", "\"fused_w8a16_fp8\"", "\"w4a16_gemm\"", "\"conv1d\"", "\"conv3d_causal\"", "\"gqa_cache\"", "\"convrot_linear\"" })
        {
            Assert.Contains(reqOp, compilerCs, StringComparison.Ordinal);
        }
        string exportPy = File.ReadAllText(Path.Combine(repoRoot, "tools", "export_mxgraph.py"));
        Assert.Contains("import torch", exportPy, StringComparison.Ordinal);
        Assert.Contains("torch.export.export(", exportPy, StringComparison.Ordinal);
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "sd15-vae", "graphs", "sd15_clip_vit_l14.mxgraph.json")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "sd15-vae", "graphs", "sd15_unet2d.mxgraph.json")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "sd15-vae", "graphs", "sd15_resblock.mxgraph.json")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "sd15-vae", "graphs", "sd15_spatial_transformer.mxgraph.json")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "z-image", "graphs", "z_image_dit.mxgraph.json")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "z-image", "graphs", "z_image_dit_block.mxgraph.json")));
        string sd15Clip = File.ReadAllText(Path.Combine(repoRoot, "plugins", "sd15-vae", "Sd15ClipTextEncoderPlugin.cs"));
        Assert.Contains("MxGraphPlanCompiler.Compile", sd15Clip, StringComparison.Ordinal);
        Assert.Contains("throw new FileNotFoundException", sd15Clip, StringComparison.Ordinal);

        // I05, J03 & f6f11c9 P0-2 / P0-3:
        // Real production Multi-GPU CFG Parallel with explicit pooled CUDA Event cross-stream sync & LoRA symmetry
        // executed through the declarative MxDeclarativeDiffusionHandle, while plugin orchestration stays <= 200 LOC!
        string pipelineCs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Nodes.Sdk", "MxGraphDiffusionPipeline.cs"));
        Assert.Contains("CreateCommGroup", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("CopyPeerAsync", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("CreateEvent", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("RecordEvent", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("WaitEvent", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("peerBase.ApplyLora(_loraPath, _loraStrength)", pipelineCs, StringComparison.Ordinal);
        Assert.Contains("MxGraphPlanCompiler.Compile", pipelineCs, StringComparison.Ordinal);

        string zImgDitPath = Path.Combine(repoRoot, "plugins", "z-image", "ZImagePluginDit.cs");
        string sd15UnetPath = Path.Combine(repoRoot, "plugins", "sd15-vae", "Sd15UNet2DPlugin.cs");
        string qwenDitPath = Path.Combine(repoRoot, "plugins", "qwen-image", "QwenImage21PluginDit.cs");
        string zImgDit = File.ReadAllText(zImgDitPath);
        string sd15Unet = File.ReadAllText(sd15UnetPath);
        string qwenDit = File.ReadAllText(qwenDitPath);
        Assert.Contains("MxDeclarativeDiffusionHandle", zImgDit, StringComparison.Ordinal);
        Assert.Contains("MxDeclarativeDiffusionHandle", sd15Unet, StringComparison.Ordinal);
        Assert.Contains("MxDeclarativeDiffusionHandle", qwenDit, StringComparison.Ordinal);

        // Hard Gate P0-2: Plugin C# forward orchestration must stay <= 200 LOC (zero imperative layer loops)
        int zImgLines = File.ReadAllLines(zImgDitPath).Length;
        int sd15Lines = File.ReadAllLines(sd15UnetPath).Length;
        int qwenLines = File.ReadAllLines(qwenDitPath).Length;
        Assert.True(zImgLines <= 200, $"P0-2 Gate violation: ZImagePluginDit.cs has {zImgLines} LOC (must be <= 200).");
        Assert.True(sd15Lines <= 200, $"P0-2 Gate violation: Sd15UNet2DPlugin.cs has {sd15Lines} LOC (must be <= 200).");
        Assert.True(qwenLines <= 200, $"P0-2 Gate violation: QwenImage21PluginDit.cs has {qwenLines} LOC (must be <= 200).");
    }

    [Fact]
    public void Rule_C1_C2_CoreModelsFrozen_NoLegacyZImageQwenImageOrExperimentalFamiliesInSrc()
    {
        string repoRoot = FindRepoRoot();
        string srcDir = Path.Combine(repoRoot, "src");

        // C-1 Hard Gate: ZImage and QwenImage MUST be completely deleted from src/MxEngine.Models.*
        Assert.False(Directory.Exists(Path.Combine(srcDir, "MxEngine.Models.ZImage")),
            "Audit C-1 violation: src/MxEngine.Models.ZImage must be deleted (100% migrated to plugins/z-image).");
        Assert.False(Directory.Exists(Path.Combine(srcDir, "MxEngine.Models.QwenImage")),
            "Audit C-1 violation: src/MxEngine.Models.QwenImage must be deleted (100% migrated to plugins/qwen-image).");

        // P1-2 / Phase 3 Hard Gate: AceMusic and MossImage (6,904 LOC) MUST be completely stripped from core src/
        // and delivered as external model packages co-located with their plugin packages.
        Assert.False(Directory.Exists(Path.Combine(srcDir, "MxEngine.Models.AceMusic")),
            "Audit P1-2 violation: src/MxEngine.Models.AceMusic must be stripped from core (moved to plugins/ace-music/model/).");
        Assert.False(Directory.Exists(Path.Combine(srcDir, "MxEngine.Models.MossImage")),
            "Audit P1-2 violation: src/MxEngine.Models.MossImage must be stripped from core (moved to plugins/moss-image/model/).");
        Assert.True(Directory.Exists(Path.Combine(repoRoot, "plugins", "ace-music", "model", "MxEngine.Models.AceMusic")),
            "Audit P1-2 violation: external model package plugins/ace-music/model/MxEngine.Models.AceMusic is missing.");
        Assert.True(Directory.Exists(Path.Combine(repoRoot, "plugins", "moss-image", "model", "MxEngine.Models.MossImage")),
            "Audit P1-2 violation: external model package plugins/moss-image/model/MxEngine.Models.MossImage is missing.");

        // C-2 Hard Gate: KernelVerifiedOnly unfinished families MUST be quarantined outside src/ in experimental/
        foreach (string exp in new[] { "LongCatAvatar", "MiniMaxH3", "YuE2" })
        {
            Assert.False(Directory.Exists(Path.Combine(srcDir, $"MxEngine.Models.{exp}")),
                $"Audit C-2 violation: src/MxEngine.Models.{exp} must be quarantined in experimental/.");
            Assert.False(Directory.Exists(Path.Combine(srcDir, $"MxEngine.Nodes.{exp}")),
                $"Audit C-2 violation: src/MxEngine.Nodes.{exp} must be quarantined in experimental/.");
        }

        // C-1 Hard Gate: MxEngine.Worker MUST NOT reference any migrated/quarantined model projects
        Dictionary<string, IReadOnlyList<string>> refs = LoadProjectReferences(repoRoot);
        IReadOnlyList<string> workerDeps = refs["MxEngine.Worker"];
        foreach (string forbidden in new[]
        {
            "MxEngine.Models.ZImage",
            "MxEngine.Models.QwenImage",
            "MxEngine.Models.LongCatAvatar",
            "MxEngine.Models.MiniMaxH3",
            "MxEngine.Models.YuE2",
        })
        {
            Assert.DoesNotContain(forbidden, workerDeps);
        }

        // C-1 Hard Gate: STRICT FREEZE on src/MxEngine.Models.* directories and source files!
        // Adding ANY new model family or file under src/MxEngine.Models.* is FORBIDDEN (must be an external plugin).
        string[] actualModelDirs = Directory.EnumerateDirectories(srcDir, "MxEngine.Models.*")
            .Select(Path.GetFileName)
            .OrderBy(static n => n, StringComparer.Ordinal)
            .ToArray()!;
        Assert.Equal(
            ["MxEngine.Models.Abstractions"],
            actualModelDirs);

        var frozenFiles = new HashSet<string>(StringComparer.Ordinal)
        {
            "MxEngine.Models.Abstractions/ModelContracts.cs",
        };
        foreach (string dir in Directory.EnumerateDirectories(srcDir, "MxEngine.Models.*"))
        {
            string projName = Path.GetFileName(dir);
            foreach (string cs in Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories))
            {
                if (cs.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal) ||
                    cs.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
                {
                    continue;
                }
                string rel = $"{projName}/{Path.GetRelativePath(dir, cs).Replace('\\', '/')}";
                Assert.True(frozenFiles.Contains(rel),
                    $"Audit C-1 freeze violation: unauthorized file '{rel}' added under src/MxEngine.Models.*. New models MUST be external plugins!");
            }
        }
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

    [Fact]
    public void Rule_A05_CompiledAssemblyMetadata_EnforcesDownwardReferencesAndNoSdkModelLeaks()
    {
        // Audit P2-1: Inspect actual compiled IL PE/MetadataReader tables (not fragile string contains!)
        string repoRoot = FindRepoRoot();
        string config = AppContext.BaseDirectory.Contains("Release", StringComparison.OrdinalIgnoreCase) ? "Release" : "Debug";
        string sdkDll = Path.Combine(repoRoot, "src", "MxEngine.Nodes.Sdk", "bin", config, "net8.0", "MxEngine.Nodes.Sdk.dll");
        if (!File.Exists(sdkDll))
        {
            sdkDll = Path.Combine(repoRoot, "src", "MxEngine.Nodes.Sdk", "bin", "Release", "net8.0", "MxEngine.Nodes.Sdk.dll");
        }
        Assert.True(File.Exists(sdkDll), $"Expected compiled SDK assembly at '{sdkDll}'.");

        using FileStream fs = File.OpenRead(sdkDll);
        using var pe = new PEReader(fs);
        MetadataReader mr = pe.GetMetadataReader();

        // 1. AssemblyRef table: MxEngine.Nodes.Sdk MUST NOT reference Interop, Runtime, Engine, Worker, Server, or Models.*
        foreach (AssemblyReferenceHandle handle in mr.AssemblyReferences)
        {
            string refName = mr.GetString(mr.GetAssemblyReference(handle).Name);
            Assert.False(refName.StartsWith("MxEngine.Models.", StringComparison.Ordinal),
                $"IL metadata violation: MxEngine.Nodes.Sdk references '{refName}'.");
            Assert.NotEqual("MxEngine.Interop", refName);
            Assert.NotEqual("MxEngine.Runtime", refName);
            Assert.NotEqual("MxEngine.Engine", refName);
            Assert.NotEqual("MxEngine.Worker", refName);
            Assert.NotEqual("MxEngine.Server", refName);
        }

        // 2. TypeDef + Property/Field check: MxPipelineSpec MUST NOT contain hardcoded SDXL ADM fields (Audit P0-1)
        foreach (TypeDefinitionHandle tHandle in mr.TypeDefinitions)
        {
            TypeDefinition td = mr.GetTypeDefinition(tHandle);
            string typeName = mr.GetString(td.Name);
            Assert.DoesNotContain("Sdxl", typeName, StringComparison.OrdinalIgnoreCase);
            if (typeName == "MxPipelineSpec")
            {
                foreach (PropertyDefinitionHandle pHandle in td.GetProperties())
                {
                    string propName = mr.GetString(mr.GetPropertyDefinition(pHandle).Name);
                    Assert.NotEqual("AddEmbDim", propName);
                }
            }
        }
    }

    [Fact]
    public void Rule_P12a_ModelHandlesAndMossNodesLiveInExternalPlugins_NotInCoreSrc()
    {
        string repoRoot = FindRepoRoot();

        Assert.False(Directory.Exists(Path.Combine(repoRoot, "src", "MxEngine.Nodes.MossImage")),
            "ADR-0006 violation: moss_image.* built-in node project must live only in plugins/moss-image.");
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "moss-image", "MxEngine.Plugins.MossImage.csproj")));
        Assert.True(File.Exists(Path.Combine(repoRoot, "plugins", "moss-image", "plugin.json")));

        string workerDir = Path.Combine(repoRoot, "src", "MxEngine.Worker");
        string mossHost = File.ReadAllText(Path.Combine(workerDir, "MossImageHostServices.cs"));
        foreach (string handle in new[] { "MossImageDitModelHandle", "Flux2VaeModelHandle", "Qwen35TextEncoderHandle" })
        {
            Assert.DoesNotContain($"class {handle}", mossHost, StringComparison.Ordinal);
        }
        string aceHost = File.ReadAllText(Path.Combine(workerDir, "AceMusicHostServices.cs"));
        foreach (string handle in new[] { "AceMusicDiTHandle", "AceMusicAudioVaeHandle", "AceMusicClipHandle" })
        {
            Assert.DoesNotContain($"class {handle}", aceHost, StringComparison.Ordinal);
        }

        string mossHandles = File.ReadAllText(Path.Combine(
            repoRoot, "plugins", "moss-image", "model", "MxEngine.Models.MossImage", "HostHandles.cs"));
        foreach (string handle in new[] { "MossImageDitModelHandle", "Flux2VaeModelHandle", "Qwen35TextEncoderHandle" })
        {
            Assert.Contains($"public sealed class {handle}", mossHandles, StringComparison.Ordinal);
        }
        string aceHandles = File.ReadAllText(Path.Combine(
            repoRoot, "plugins", "ace-music", "model", "MxEngine.Models.AceMusic", "HostHandles.cs"));
        foreach (string handle in new[] { "AceMusicDiTHandle", "AceMusicAudioVaeHandle", "AceMusicClipHandle" })
        {
            Assert.Contains($"public sealed class {handle}", aceHandles, StringComparison.Ordinal);
        }

        string builtinPackages = File.ReadAllText(Path.Combine(workerDir, "BuiltInNodePackages.cs"));
        Assert.DoesNotContain("new MossImageDitLoaderNode", builtinPackages, StringComparison.Ordinal);
        Assert.DoesNotContain("MossImageNodePackage", builtinPackages, StringComparison.Ordinal);
    }
}
