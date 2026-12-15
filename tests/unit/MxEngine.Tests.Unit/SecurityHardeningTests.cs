using MxEngine.Server;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class SecurityHardeningTests
{
    [Fact]
    public void StaticFileGuard_BlocksSiblingPrefixBypassAndParentTraversal()
    {
        string baseDir = Path.Combine(Path.GetTempPath(), $"mx_sec_{Guid.NewGuid():N}");
        string wwwroot = Path.Combine(baseDir, "wwwroot");
        string sibling = Path.Combine(baseDir, "wwwroot_backup");
        Directory.CreateDirectory(wwwroot);
        Directory.CreateDirectory(sibling);
        try
        {
            string okFile = Path.Combine(wwwroot, "index.html");
            string secretFile = Path.Combine(sibling, "secret.json");
            File.WriteAllText(okFile, "<html></html>");
            File.WriteAllText(secretFile, "{\"secret\":true}");

            Assert.True(ServerPathGuard.TryResolveSafeStaticFile(wwwroot, "/index.html", out string resolved));
            Assert.Equal(Path.GetFullPath(okFile), resolved);

            // Audit P0-05: sibling-directory prefix bypass must be blocked
            Assert.False(ServerPathGuard.TryResolveSafeStaticFile(wwwroot, "/../wwwroot_backup/secret.json", out _));
            Assert.False(ServerPathGuard.TryResolveSafeStaticFile(wwwroot, "../../etc/passwd", out _));
            Assert.False(ServerPathGuard.TryResolveSafeStaticFile(wwwroot, "/index.html\0.png", out _));
        }
        finally
        {
            if (Directory.Exists(baseDir)) Directory.Delete(baseDir, recursive: true);
        }
    }

    [Fact]
    public void ImageRouteGuard_BlocksArbitraryHostPngRead_AllowsOutputsWhitelist()
    {
        string baseDir = Path.Combine(Path.GetTempPath(), $"mx_imgsec_{Guid.NewGuid():N}");
        string outputsDir = Path.Combine(baseDir, "outputs");
        string outsideDir = Path.Combine(baseDir, "outputs_private");
        Directory.CreateDirectory(outputsDir);
        Directory.CreateDirectory(outsideDir);
        try
        {
            string allowedPng = Path.Combine(outputsDir, "gen_001.png");
            string outsidePng = Path.Combine(outsideDir, "screenshot.png");
            string disallowedExt = Path.Combine(outputsDir, "notes.txt");
            File.WriteAllBytes(allowedPng, [0x89, 0x50, 0x4E, 0x47]);
            File.WriteAllBytes(outsidePng, [0x89, 0x50, 0x4E, 0x47]);
            File.WriteAllText(disallowedExt, "not an image");

            Assert.True(ServerPathGuard.TryResolveAllowedImagePath(outputsDir, allowedPng, out string safePath));
            Assert.Equal(Path.GetFullPath(allowedPng), safePath);
            Assert.True(ServerPathGuard.TryResolveAllowedImagePath(outputsDir, "gen_001.png", out _));

            // Audit P0-04: arbitrary host PNG read and sibling prefix must be rejected
            Assert.False(ServerPathGuard.TryResolveAllowedImagePath(outputsDir, outsidePng, out _));
            Assert.False(ServerPathGuard.TryResolveAllowedImagePath(outputsDir, "../outputs_private/screenshot.png", out _));
            Assert.False(ServerPathGuard.TryResolveAllowedImagePath(outputsDir, disallowedExt, out _));
        }
        finally
        {
            if (Directory.Exists(baseDir)) Directory.Delete(baseDir, recursive: true);
        }
    }

    [Fact]
    public void WebUiAppJs_ContainsNoUnsafeInnerHtmlInterpolationForHistoryOrPalette()
    {
        string dir = AppContext.BaseDirectory;
        string? appJs = null;
        for (int i = 0; i < 8; i++)
        {
            string candidate = Path.Combine(dir, "src", "MxEngine.Server", "wwwroot", "js", "app.js");
            if (File.Exists(candidate)) { appJs = candidate; break; }
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        Assert.NotNull(appJs);
        string src = File.ReadAllText(appJs!);
        Assert.DoesNotContain("card.innerHTML =", src, StringComparison.Ordinal);
        Assert.DoesNotContain("item.innerHTML =", src, StringComparison.Ordinal);
        Assert.DoesNotContain("row.innerHTML =", src, StringComparison.Ordinal);
    }
}
