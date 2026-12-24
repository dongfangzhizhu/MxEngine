using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace MxEngine.Platform;

/// <summary>
/// Centralized OS-specific helpers (AGENTS.md C-23).
/// No other project may inspect <see cref="RuntimeInformation.IsOSPlatform(OSPlatform)"/>.
/// </summary>
public static class PlatformServices
{
    private const uint FileReadAttributes = 0x00000080;
    private const uint FileShareAll = 0x00000001 | 0x00000002 | 0x00000004;
    private const uint OpenExisting = 3;
    private const uint FileFlagBackupSemantics = 0x02000000;
    private const uint FileNameNormalized = 0x0;
    private const int MaxSymlinkHops = 40;

    /// <summary>Gets whether the current host OS is Windows.</summary>
    public static bool IsWindows => RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

    /// <summary>Gets whether the current host OS is Linux.</summary>
    public static bool IsLinux => RuntimeInformation.IsOSPlatform(OSPlatform.Linux);

    /// <summary>Gets the OS-appropriate path string comparison.</summary>
    public static StringComparison PathComparison =>
        IsWindows ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

    /// <summary>Returns the platform-appropriate shared library filename for a base name.</summary>
    public static string GetNativeLibraryFileName(string baseName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseName);
        return IsWindows ? $"{baseName}.dll" : $"lib{baseName}.so";
    }

    /// <summary>
    /// Resolves <paramref name="path"/> to its canonical real filesystem path, chasing ALL intermediate
    /// parent-directory symlinks, NTFS Junction Points, mount points, and relative links (Audit P0-1).
    /// On Windows uses Win32 <c>GetFinalPathNameByHandleW</c>; on Unix uses <c>realpath(3)</c>;
    /// falls back to iterative component-by-component link resolution for non-existent leaves and dangling links.
    /// </summary>
    public static string ResolveRealPath(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string full = Path.GetFullPath(path);

        // 1. Try direct OS resolution on the full path first (fast path when target exists).
        if (TryResolveExistingOsPath(full, out string? directResolved))
        {
            return directResolved!;
        }

        // 2. Walk every path component from root to leaf, resolving symlinks/junctions at EVERY directory level.
        //    Handles non-existent leaf files under symlinked/junctioned parent directories AND dangling links!
        string resolved = ResolveByComponents(full, 0);

        // 3. If an ancestor of the resolved path exists, canonicalize that ancestor via OS API and re-attach suffix.
        return CanonicalizeDeepestExistingAncestor(resolved);
    }

    private static string ResolveByComponents(string fullPath, int depth)
    {
        if (depth >= MaxSymlinkHops)
        {
            throw new IOException($"Too many symbolic link hops while resolving '{fullPath}'.");
        }

        string? root = Path.GetPathRoot(fullPath);
        if (string.IsNullOrEmpty(root))
        {
            return fullPath;
        }

        string remainder = fullPath[root.Length..];
        string[] segments = remainder.Split(
            [Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
            StringSplitOptions.RemoveEmptyEntries);

        string current = root;
        for (int i = 0; i < segments.Length; i++)
        {
            string next = Path.Combine(current, segments[i]);
            bool isLast = i == segments.Length - 1;

            // Check if this component itself is a symlink / NTFS junction point (works even if target is dangling!).
            string? linkTarget = TryGetDirectLinkTarget(next);
            if (linkTarget is not null)
            {
                string resolvedTarget = Path.IsPathRooted(linkTarget)
                    ? Path.GetFullPath(linkTarget)
                    : Path.GetFullPath(Path.Combine(current, linkTarget));

                if (!isLast)
                {
                    string tail = Path.Combine(segments[(i + 1)..]);
                    resolvedTarget = Path.GetFullPath(Path.Combine(resolvedTarget, tail));
                }

                return ResolveByComponents(resolvedTarget, depth + 1);
            }

            current = next;
        }

        return Path.GetFullPath(current);
    }

    private static string CanonicalizeDeepestExistingAncestor(string fullPath)
    {
        if (TryResolveExistingOsPath(fullPath, out string? resolved))
        {
            return resolved!;
        }

        var tailSegments = new Stack<string>();
        string? probe = fullPath;
        while (!string.IsNullOrEmpty(probe))
        {
            string? parent = Path.GetDirectoryName(probe);
            if (string.IsNullOrEmpty(parent) || string.Equals(parent, probe, PathComparison))
            {
                break;
            }
            string leaf = Path.GetFileName(probe);
            if (!string.IsNullOrEmpty(leaf))
            {
                tailSegments.Push(leaf);
            }
            probe = parent;
            if (TryResolveExistingOsPath(probe, out string? resolvedParent))
            {
                string combined = resolvedParent!;
                while (tailSegments.Count > 0)
                {
                    combined = Path.Combine(combined, tailSegments.Pop());
                }
                return Path.GetFullPath(combined);
            }
        }

        return Path.GetFullPath(fullPath);
    }

    private static string? TryGetDirectLinkTarget(string path)
    {
        try
        {
            var dirInfo = new DirectoryInfo(path);
            if (dirInfo.LinkTarget is not null)
            {
                FileSystemInfo? finalDir = dirInfo.ResolveLinkTarget(returnFinalTarget: true);
                return finalDir?.FullName ?? dirInfo.LinkTarget;
            }
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }

        try
        {
            var fileInfo = new FileInfo(path);
            if (fileInfo.LinkTarget is not null)
            {
                FileSystemInfo? finalFile = fileInfo.ResolveLinkTarget(returnFinalTarget: true);
                return finalFile?.FullName ?? fileInfo.LinkTarget;
            }
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }

        return null;
    }

    private static bool TryResolveExistingOsPath(string fullPath, out string? resolved)
    {
        resolved = null;
        if (IsWindows)
        {
            return TryResolveWindowsFinalPath(fullPath, out resolved);
        }
        return TryResolveUnixRealPath(fullPath, out resolved);
    }

    private static bool TryResolveWindowsFinalPath(string fullPath, out string? resolved)
    {
        resolved = null;
        using SafeFileHandle handle = CreateFileW(
            fullPath,
            FileReadAttributes,
            FileShareAll,
            IntPtr.Zero,
            OpenExisting,
            FileFlagBackupSemantics,
            IntPtr.Zero);

        if (handle.IsInvalid)
        {
            return false;
        }

        uint required = GetFinalPathNameByHandleW(handle, null, 0, FileNameNormalized);
        if (required == 0)
        {
            return false;
        }

        char[] buf = new char[required + 1];
        uint written = GetFinalPathNameByHandleW(handle, buf, (uint)buf.Length, FileNameNormalized);
        if (written == 0 || written >= buf.Length)
        {
            return false;
        }

        string raw = new(buf, 0, (int)written);
        resolved = StripWindowsExtendedPrefix(raw);
        return true;
    }

    private static string StripWindowsExtendedPrefix(string raw)
    {
        if (raw.StartsWith(@"\\?\UNC\", StringComparison.OrdinalIgnoreCase))
        {
            return @"\\" + raw[8..];
        }
        if (raw.StartsWith(@"\\?\", StringComparison.Ordinal))
        {
            return raw[4..];
        }
        return raw;
    }

    private static bool TryResolveUnixRealPath(string fullPath, out string? resolved)
    {
        resolved = null;
        IntPtr ptr = IntPtr.Zero;
        try
        {
            byte[] utf8NullTerm = Encoding.UTF8.GetBytes(fullPath + "\0");
            ptr = UnixRealPath(utf8NullTerm, IntPtr.Zero);
            if (ptr == IntPtr.Zero)
            {
                return false;
            }
            resolved = Marshal.PtrToStringUTF8(ptr);
            return !string.IsNullOrEmpty(resolved);
        }
        catch (DllNotFoundException)
        {
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        finally
        {
            if (ptr != IntPtr.Zero)
            {
                UnixFree(ptr);
            }
        }
    }

    [DllImport("kernel32.dll", EntryPoint = "CreateFileW", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern SafeFileHandle CreateFileW(
        string lpFileName,
        uint dwDesiredAccess,
        uint dwShareMode,
        IntPtr lpSecurityAttributes,
        uint dwCreationDisposition,
        uint dwFlagsAndAttributes,
        IntPtr hTemplateFile);

    [DllImport("kernel32.dll", EntryPoint = "GetFinalPathNameByHandleW", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern uint GetFinalPathNameByHandleW(
        SafeFileHandle hFile,
        [Out] char[]? lpszFilePath,
        uint cchFilePath,
        uint dwFlags);

    [DllImport("libc", EntryPoint = "realpath", SetLastError = true)]
    private static extern IntPtr UnixRealPath(byte[] pathUtf8NullTerminated, IntPtr resolvedPath);

    [DllImport("libc", EntryPoint = "free")]
    private static extern void UnixFree(IntPtr ptr);
}
