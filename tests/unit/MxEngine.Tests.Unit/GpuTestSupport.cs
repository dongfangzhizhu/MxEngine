using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Shared GPU test infrastructure: explicit skip semantics when real weights are absent and
/// <c>MXENGINE_REQUIRE_GPU_WEIGHTS=1</c> hard-fail gating for CI regression jobs (Audit P1-01, P1-04).
/// </summary>
internal static class GpuTestSupport
{
    /// <summary>When true, missing weights must fail the test instead of skipping (CI GPU regression jobs).</summary>
    public static bool RequireWeights =>
        string.Equals(Environment.GetEnvironmentVariable("MXENGINE_REQUIRE_GPU_WEIGHTS"), "1", StringComparison.Ordinal);

    /// <summary>Finds the MxEngine repository root containing AGENTS.md and src/.</summary>
    public static string? FindRepoRoot()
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
        return null;
    }

    /// <summary>
    /// Candidate model roots resolved solely from environment variables (<c>MXENGINE_MODELS_ROOT</c>,
    /// <c>MXENGINE_EXTRA_MODEL_ROOTS</c>) and repository parent directories — zero hardcoded machine paths (Audit P2-05).
    /// </summary>
    public static IReadOnlyList<string> CandidateModelsRoots()
    {
        var roots = new List<string>();
        string? env = Environment.GetEnvironmentVariable("MXENGINE_MODELS_ROOT");
        if (!string.IsNullOrWhiteSpace(env)) roots.Add(env.Trim());

        string? extra = Environment.GetEnvironmentVariable("MXENGINE_EXTRA_MODEL_ROOTS");
        if (!string.IsNullOrWhiteSpace(extra))
        {
            foreach (string part in extra.Split([Path.PathSeparator, ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                roots.Add(part);
            }
        }

        string? repo = FindRepoRoot();
        if (repo is not null)
        {
            roots.Add(Path.GetFullPath(Path.Combine(repo, "..")));
            roots.Add(Path.GetFullPath(Path.Combine(repo, "..", "..")));
        }

        return roots.Where(Directory.Exists).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>
    /// Resolves a models directory by trying <c>&lt;root&gt;/&lt;relativeModelsDir&gt;</c> and <c>&lt;root&gt;</c> itself,
    /// requiring all <paramref name="requiredRelativeFiles"/> to exist.
    /// </summary>
    public static string? ResolveModelsDir(string relativeModelsDir, params string[] requiredRelativeFiles)
    {
        foreach (string root in CandidateModelsRoots())
        {
            foreach (string dir in new[] { Path.Combine(root, relativeModelsDir), root })
            {
                if (!Directory.Exists(dir)) continue;
                bool allPresent = true;
                foreach (string rel in requiredRelativeFiles)
                {
                    if (!File.Exists(Path.Combine(dir, rel)))
                    {
                        allPresent = false;
                        break;
                    }
                }
                if (allPresent) return Path.GetFullPath(dir);
            }
        }
        return null;
    }

    /// <summary>Resolves a single model file path across candidate roots and legacy layouts.</summary>
    public static string? ResolveModelFile(string relativeModelsDir, string relativeFile)
    {
        foreach (string root in CandidateModelsRoots())
        {
            string candidate = Path.Combine(root, relativeModelsDir, relativeFile);
            if (File.Exists(candidate)) return Path.GetFullPath(candidate);
            string flat = Path.Combine(root, relativeFile);
            if (File.Exists(flat)) return Path.GetFullPath(flat);
        }
        return null;
    }

    /// <summary>Evaluates a <see cref="GpuWeightsFactAttribute.Required"/> specification.</summary>
    public static bool HasRequiredWeights(string spec)
    {
        if (string.IsNullOrWhiteSpace(spec)) return true;
        foreach (string part in spec.Split("&&", StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int bar = part.IndexOf('|');
            if (bar < 0) return false;
            string dir = part[..bar];
            string[] files = part[(bar + 1)..].Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (ResolveModelsDir(dir, files) is null) return false;
        }
        return true;
    }

    /// <summary>
    /// Resolves the ACE-Music combined checkpoint: <c>MXENGINE_ACE_CHECKPOINT</c> first, then the
    /// repository sibling <c>ComfyUI_ACE-Music-V1-Flash</c> layout, then the generic models roots.
    /// </summary>
    public static string? ResolveAceCheckpoint()
    {
        string? env = Environment.GetEnvironmentVariable("MXENGINE_ACE_CHECKPOINT");
        if (!string.IsNullOrWhiteSpace(env) && File.Exists(env)) return Path.GetFullPath(env);

        string? repo = FindRepoRoot();
        if (repo is not null)
        {
            string sibling = Path.GetFullPath(Path.Combine(
                repo, "..", "ComfyUI_ACE-Music-V1-Flash", "ComfyUI", "models", "checkpoints", "ace_music_v1_flash_int8_convrot.safetensors"));
            if (File.Exists(sibling)) return sibling;
        }

        return ResolveModelFile("checkpoints", "ace_music_v1_flash_int8_convrot.safetensors");
    }

    /// <summary>Locates the native L0 shared library built by CMake.</summary>
    public static string ResolveNativeLib()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            string candidate = OperatingSystem.IsWindows()
                ? Path.Combine(dir, "native", "build", "win-release", "mxengine_native.dll")
                : Path.Combine(dir, "native", "build", "linux-release", "libmxengine_native.so");
            if (File.Exists(candidate)) return candidate;
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        throw new FileNotFoundException("mxengine_native library not found.");
    }
}

/// <summary>
/// xUnit Fact that skips at discovery time when required real weights are absent, unless
/// <c>MXENGINE_REQUIRE_GPU_WEIGHTS=1</c> is set (then the test runs and fails loudly) (Audit P1-01).
/// <para>
/// <see cref="Required"/> format: <c>"modelsDirRelative|file1;file2 && modelsDir2|file3"</c>.
/// </para>
/// </summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class GpuWeightsFactAttribute : FactAttribute
{
    private string _required = string.Empty;

    /// <summary>Gets or sets the required weight specification; setting it evaluates skip state immediately.</summary>
    public string Required
    {
        get => _required;
        set
        {
            _required = value;
            if (!GpuTestSupport.RequireWeights && !GpuTestSupport.HasRequiredWeights(value))
            {
                Skip = $"Real GPU weights not found ({value}). Set MXENGINE_MODELS_ROOT, or MXENGINE_REQUIRE_GPU_WEIGHTS=1 to fail instead of skip.";
            }
        }
    }
}
