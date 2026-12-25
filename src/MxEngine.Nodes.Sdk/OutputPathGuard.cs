namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Host-provided output path containment guard restricting file-writing nodes
/// (<c>core.save_image</c>, <c>core.save_audio</c>, <c>core.save_video</c>) to an approved output root
/// while defending against <c>..</c> traversal, sibling-prefix tricks, and symbolic link escapes (P0-6).
/// </summary>
public interface IOutputPathGuard
{
    /// <summary>Gets the canonicalized allowed output root directory.</summary>
    string AllowedOutputRoot { get; }

    /// <summary>
    /// Validates and canonicalizes <paramref name="requestedPath"/> so it resides strictly inside
    /// <see cref="AllowedOutputRoot"/>, resolving any symbolic links along existing ancestor directories.
    /// </summary>
    /// <exception cref="UnauthorizedAccessException">Thrown when the path escapes <see cref="AllowedOutputRoot"/>.</exception>
    string ResolveSafeOutputPath(string requestedPath);
}

/// <summary>
/// Canonical + symlink-aware output directory containment guard (P0-6).
/// </summary>
public sealed class DirectoryOutputPathGuard : IOutputPathGuard
{
    private static readonly StringComparison PathComparison =
        OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

    private readonly string _canonicalRootWithSep;

    /// <summary>Initializes an output path guard confined to <paramref name="allowedOutputRoot"/>.</summary>
    public DirectoryOutputPathGuard(string allowedOutputRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(allowedOutputRoot);
        string resolvedRoot = ResolveExistingPathTarget(Path.GetFullPath(allowedOutputRoot));
        AllowedOutputRoot = resolvedRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        _canonicalRootWithSep = AllowedOutputRoot + Path.DirectorySeparatorChar;
    }

    /// <inheritdoc />
    public string AllowedOutputRoot { get; }

    /// <inheritdoc />
    public string ResolveSafeOutputPath(string requestedPath)
    {
        if (string.IsNullOrWhiteSpace(requestedPath) || requestedPath.Contains('\0'))
        {
            throw new UnauthorizedAccessException("Output path must be a non-empty valid file path.");
        }

        string candidate;
        try
        {
            candidate = Path.IsPathRooted(requestedPath)
                ? Path.GetFullPath(requestedPath)
                : Path.GetFullPath(Path.Combine(_canonicalRootWithSep, requestedPath));
        }
        catch (Exception ex)
        {
            throw new UnauthorizedAccessException($"Invalid output path '{requestedPath}'.", ex);
        }

        string resolved = ResolveExistingPathTarget(candidate);
        if (!resolved.StartsWith(_canonicalRootWithSep, PathComparison))
        {
            throw new UnauthorizedAccessException(
                $"Output path '{requestedPath}' resolves to '{resolved}' which is outside the allowed outputs directory '{AllowedOutputRoot}'.");
        }

        return resolved;
    }

    /// <summary>
    /// Resolves symbolic links on <paramref name="fullPath"/> itself (if it exists) or on the deepest
    /// existing ancestor directory, re-attaching the remaining non-existent relative suffix.
    /// </summary>
    public static string ResolveExistingPathTarget(string fullPath)
    {
        string normalized = Path.GetFullPath(fullPath);
        if (File.Exists(normalized))
        {
            try
            {
                FileSystemInfo? target = File.ResolveLinkTarget(normalized, returnFinalTarget: true);
                if (target is not null) return Path.GetFullPath(target.FullName);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return normalized;
        }
        if (Directory.Exists(normalized))
        {
            try
            {
                FileSystemInfo? target = Directory.ResolveLinkTarget(normalized, returnFinalTarget: true);
                if (target is not null) return Path.GetFullPath(target.FullName);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return normalized;
        }

        // Walk up to the deepest existing ancestor directory and resolve its symlink target
        var suffixSegments = new Stack<string>();
        string? cur = normalized;
        while (!string.IsNullOrEmpty(cur) && !Directory.Exists(cur))
        {
            string? parent = Path.GetDirectoryName(cur);
            if (string.IsNullOrEmpty(parent) || string.Equals(parent, cur, PathComparison))
            {
                break;
            }
            suffixSegments.Push(Path.GetFileName(cur));
            cur = parent;
        }

        string baseDir = cur ?? normalized;
        if (Directory.Exists(baseDir))
        {
            try
            {
                FileSystemInfo? target = Directory.ResolveLinkTarget(baseDir, returnFinalTarget: true);
                if (target is not null) baseDir = Path.GetFullPath(target.FullName);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        string rebuilt = baseDir;
        while (suffixSegments.Count > 0)
        {
            rebuilt = Path.Combine(rebuilt, suffixSegments.Pop());
        }
        return Path.GetFullPath(rebuilt);
    }
}
