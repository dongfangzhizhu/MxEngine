namespace MxEngine.Server;

/// <summary>
/// Canonical path-containment guard protecting HTTP static file serving and media download routes
/// against directory traversal, sibling-prefix bypasses, and arbitrary host file disclosure (Audit P0-04, P0-05).
/// </summary>
public static class ServerPathGuard
{
    private static readonly StringComparison PathComparison =
        OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

    private static readonly string[] AllowedImageExtensions = [".png", ".jpg", ".jpeg", ".webp"];

    private static readonly string[] AllowedMediaExtensions =
    [
        ".png", ".jpg", ".jpeg", ".webp", ".bmp",
        ".wav", ".mp3", ".flac", ".opus", ".ogg",
        ".mp4", ".webm", ".avi", ".mov", ".mkv",
    ];

    /// <summary>
    /// Ensures <paramref name="directoryPath"/> is canonicalized and terminates with <see cref="Path.DirectorySeparatorChar"/>
    /// so prefix checks cannot match sibling directories (e.g. <c>wwwroot_backup</c>).
    /// </summary>
    public static string NormalizeRootDirectory(string directoryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directoryPath);
        string full = Path.GetFullPath(directoryPath);
        return full.EndsWith(Path.DirectorySeparatorChar) ? full : full + Path.DirectorySeparatorChar;
    }

    /// <summary>
    /// Resolves a relative request path under <paramref name="allowedRootDir"/> and verifies strict containment.
    /// </summary>
    public static bool TryResolveSafeStaticFile(string allowedRootDir, string? relativeRequestPath, out string canonicalPath)
    {
        canonicalPath = string.Empty;
        if (string.IsNullOrWhiteSpace(allowedRootDir) || relativeRequestPath is null || relativeRequestPath.Contains('\0'))
        {
            return false;
        }

        string rootWithSep = NormalizeRootDirectory(allowedRootDir);
        string trimmed = relativeRequestPath.TrimStart('/', '\\');
        if (string.IsNullOrEmpty(trimmed))
        {
            trimmed = "index.html";
        }

        string candidate;
        try
        {
            candidate = Path.GetFullPath(Path.Combine(rootWithSep, trimmed));
        }
        catch
        {
            return false;
        }

        if (!candidate.StartsWith(rootWithSep, PathComparison))
        {
            return false;
        }

        canonicalPath = candidate;
        return true;
    }

    /// <summary>
    /// Validates that <paramref name="requestedPath"/> refers to an allowed image file strictly inside
    /// <paramref name="allowedOutputsDir"/> (blocks arbitrary host PNG reads per Audit P0-04).
    /// </summary>
    public static bool TryResolveAllowedImagePath(string allowedOutputsDir, string? requestedPath, out string canonicalPath) =>
        TryResolveAllowedPath(allowedOutputsDir, requestedPath, AllowedImageExtensions, out canonicalPath);

    /// <summary>
    /// Validates that <paramref name="requestedPath"/> refers to an allowed image/audio/video file strictly inside
    /// <paramref name="allowedOutputsDir"/> (E-15 generic media endpoint).
    /// </summary>
    public static bool TryResolveAllowedMediaPath(string allowedOutputsDir, string? requestedPath, out string canonicalPath) =>
        TryResolveAllowedPath(allowedOutputsDir, requestedPath, AllowedMediaExtensions, out canonicalPath);

    private static bool TryResolveAllowedPath(
        string allowedOutputsDir, string? requestedPath, string[] allowedExtensions, out string canonicalPath)
    {
        canonicalPath = string.Empty;
        if (string.IsNullOrWhiteSpace(allowedOutputsDir) || string.IsNullOrWhiteSpace(requestedPath) || requestedPath.Contains('\0'))
        {
            return false;
        }

        string rootWithSep = NormalizeRootDirectory(ResolveExistingPathTarget(allowedOutputsDir));
        string candidate;
        try
        {
            candidate = Path.IsPathRooted(requestedPath)
                ? Path.GetFullPath(requestedPath)
                : Path.GetFullPath(Path.Combine(rootWithSep, requestedPath));
            candidate = ResolveExistingPathTarget(candidate);
        }
        catch
        {
            return false;
        }

        if (!candidate.StartsWith(rootWithSep, PathComparison))
        {
            return false;
        }

        string ext = Path.GetExtension(candidate);
        if (!allowedExtensions.Contains(ext, StringComparer.OrdinalIgnoreCase))
        {
            return false;
        }

        canonicalPath = candidate;
        return true;
    }

    /// <summary>
    /// Validates and canonicalizes a requested write output path (e.g. <c>/api/v1/t2i</c> or <c>SaveImage</c>)
    /// strictly inside <paramref name="allowedOutputsDir"/>, resolving symlinks on existing ancestors (P0-6).
    /// </summary>
    public static bool TryResolveAllowedWriteOutputPath(string allowedOutputsDir, string? requestedPath, out string canonicalPath) =>
        TryResolveAllowedPath(allowedOutputsDir, requestedPath, AllowedMediaExtensions, out canonicalPath);

    private static string ResolveExistingPathTarget(string fullPath)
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

        var suffix = new Stack<string>();
        string? cur = normalized;
        while (!string.IsNullOrEmpty(cur) && !Directory.Exists(cur))
        {
            string? parent = Path.GetDirectoryName(cur);
            if (string.IsNullOrEmpty(parent) || string.Equals(parent, cur, PathComparison)) break;
            suffix.Push(Path.GetFileName(cur));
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
        while (suffix.Count > 0) rebuilt = Path.Combine(rebuilt, suffix.Pop());
        return Path.GetFullPath(rebuilt);
    }

    /// <summary>Maps a media file extension to its HTTP content type.</summary>
    public static string GetMediaContentType(string filePath)
    {
        string ext = Path.GetExtension(filePath).ToLowerInvariant();
        return ext switch
        {
            ".jpg" or ".jpeg" => "image/jpeg",
            ".webp" => "image/webp",
            ".bmp" => "image/bmp",
            ".wav" => "audio/wav",
            ".mp3" => "audio/mpeg",
            ".flac" => "audio/flac",
            ".opus" or ".ogg" => "audio/ogg",
            ".mp4" => "video/mp4",
            ".webm" => "video/webm",
            ".avi" => "video/x-msvideo",
            ".mov" => "video/quicktime",
            ".mkv" => "video/x-matroska",
            _ => "image/png",
        };
    }
}
