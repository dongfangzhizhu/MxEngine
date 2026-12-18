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

        string rootWithSep = NormalizeRootDirectory(allowedOutputsDir);
        string candidate;
        try
        {
            candidate = Path.IsPathRooted(requestedPath)
                ? Path.GetFullPath(requestedPath)
                : Path.GetFullPath(Path.Combine(rootWithSep, requestedPath));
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
