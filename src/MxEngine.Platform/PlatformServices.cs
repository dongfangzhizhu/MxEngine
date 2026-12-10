using System.Runtime.InteropServices;

namespace MxEngine.Platform;

/// <summary>
/// Centralized OS-specific helpers (AGENTS.md C-23).
/// No other project may inspect <see cref="RuntimeInformation.IsOSPlatform(OSPlatform)"/>.
/// </summary>
public static class PlatformServices
{
    /// <summary>Gets whether the current host OS is Windows.</summary>
    public static bool IsWindows => RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

    /// <summary>Gets whether the current host OS is Linux.</summary>
    public static bool IsLinux => RuntimeInformation.IsOSPlatform(OSPlatform.Linux);

    /// <summary>Returns the platform-appropriate shared library filename for a base name.</summary>
    public static string GetNativeLibraryFileName(string baseName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseName);
        return IsWindows ? $"{baseName}.dll" : $"lib{baseName}.so";
    }
}
