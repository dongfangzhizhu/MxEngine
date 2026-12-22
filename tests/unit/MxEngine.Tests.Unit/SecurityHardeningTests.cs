using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Server;
using MxEngine.Worker;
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

    private sealed class DisposableTrackingModelHandle(string fp) : IModelHandle, IDisposable
    {
        public string Fingerprint { get; } = fp;
        public string ArchitectureId => "test_arch";
        public bool IsDisposed { get; private set; }
        public void Dispose() => IsDisposed = true;
    }

    private sealed class TrackingDiffusionProvider(Func<ModelFamilyLoadContext, IModelHandle> factory) : IDiffusionModelFamilyProvider
    {
        public string FamilyId => "test_lru_family";
        public string ArchitectureId => "test_arch";
        public bool EndToEndExecutable => false;
        public string StatusNote => "unit test";
        public bool TryDetect(CheckpointProbe probe) => probe.FileName.StartsWith("lru_test_", StringComparison.Ordinal);
        public IModelHandle CreateHandle(ModelFamilyLoadContext context) => factory(context);
    }

    [Fact]
    public void HostServices_BoundedLruCache_DeduplicatesAndDisposesEvictedHandles()
    {
        // Audit P0-05: switching checkpoints must evict and dispose prior handles instead of leaking forever.
        string dir = Path.Combine(Path.GetTempPath(), $"mx_lru_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string ckptA = Path.Combine(dir, "lru_test_a.safetensors");
            string ckptB = Path.Combine(dir, "lru_test_b.safetensors");
            File.WriteAllBytes(ckptA, [0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, (byte)'{', (byte)'}']);
            File.WriteAllBytes(ckptB, [0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, (byte)'{', (byte)'}', 0x20]);

            var created = new List<DisposableTrackingModelHandle>();
            var provider = new TrackingDiffusionProvider(ctx =>
            {
                var h = new DisposableTrackingModelHandle(ctx.FilePath);
                created.Add(h);
                return h;
            });

            using var host = new MossImageHostServices(new MxContextHandle(), pluginProviders: [provider], diffusionCacheCapacity: 1);

            IModelHandle hA1 = host.LoadDiffusionModel(ckptA);
            IModelHandle hA2 = host.LoadDiffusionModel(ckptA);
            Assert.Same(hA1, hA2);
            Assert.Single(created);
            Assert.False(created[0].IsDisposed);
            Assert.Equal(0, host.CacheStats.DiffusionEvictions);

            // Switch to checkpoint B -> checkpoint A MUST be evicted and disposed.
            IModelHandle hB = host.LoadDiffusionModel(ckptB);
            Assert.NotSame(hA1, hB);
            Assert.Equal(2, created.Count);
            Assert.True(created[0].IsDisposed, "Evicted diffusion handle must be deterministically disposed (P0-05).");
            Assert.False(created[1].IsDisposed);
            Assert.Equal(1, host.CacheStats.DiffusionEvictions);
            Assert.Equal(1, host.CacheStats.ActiveDiffusionCount);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void PluginLoader_EnforcesSha256Integrity_EcdsaSignatures_AndPermissionAllowList()
    {
        // Audit P0-06: verify SHA-256 tamper detection, ECDSA P-256 signature validation, and permission allow-list.
        string sourceDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.YuE2.dll");
        Assert.True(File.Exists(sourceDll), $"Expected test plugin DLL at {sourceDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_plugsec_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string dllCopy = Path.Combine(dir, "MxEngine.Plugins.YuE2.dll");
            File.Copy(sourceDll, dllCopy);
            string sha256 = PluginLoader.ComputeFileSha256Hex(dllCopy);

            using ECDsa ecdsa = ECDsa.Create(ECCurve.NamedCurves.nistP256);
            string pubPem = ecdsa.ExportSubjectPublicKeyInfoPem();
            string payload = PluginLoader.BuildSignaturePayload("com.mxengine.sec-test", "1.0.0", sha256);
            string sigB64 = Convert.ToBase64String(ecdsa.SignData(Encoding.UTF8.GetBytes(payload), HashAlgorithmName.SHA256));

            void WriteManifest(string? hash, string? sig, string? keyId, string[]? perms)
            {
                var doc = new Dictionary<string, object?>
                {
                    ["manifestVersion"] = 1,
                    ["pluginId"] = "com.mxengine.sec-test",
                    ["version"] = "1.0.0",
                    ["entryAssembly"] = "MxEngine.Plugins.YuE2.dll",
                    ["sha256"] = hash,
                    ["signature"] = sig,
                    ["signerKeyId"] = keyId,
                    ["permissions"] = perms,
                };
                File.WriteAllText(Path.Combine(dir, "plugin.json"), JsonSerializer.Serialize(doc));
            }

            var strictOpts = new PluginLoadOptions
            {
                RequireIntegrityHash = true,
                RequireSignedPlugins = true,
                TrustedPublicKeysPem = new Dictionary<string, string>(StringComparer.Ordinal) { ["release-key-1"] = pubPem },
                AllowedPermissions = new HashSet<string>(StringComparer.Ordinal) { "nodes.register" },
            };

            // 1. Valid hash + valid ECDSA signature + allowed permission -> loads cleanly
            WriteManifest(sha256, sigB64, "release-key-1", ["nodes.register"]);
            using (LoadedPlugin loaded = PluginLoader.LoadFromDirectory(dir, strictOpts))
            {
                Assert.Equal("com.mxengine.sec-test", loaded.Manifest.PluginId);
                Assert.Equal(sha256, loaded.Manifest.Sha256);
            }

            // 2. Missing hash when RequireIntegrityHash=true -> rejected
            WriteManifest(null, sigB64, "release-key-1", ["nodes.register"]);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, strictOpts));

            // 3. Disallowed permission -> rejected before assembly load
            WriteManifest(sha256, sigB64, "release-key-1", ["nodes.register", "process.exec"]);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, strictOpts));

            // 4. Unknown signer key -> rejected
            WriteManifest(sha256, sigB64, "untrusted-key", ["nodes.register"]);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, strictOpts));

            // 5. Invalid signature -> rejected
            WriteManifest(sha256, Convert.ToBase64String(new byte[64]), "release-key-1", ["nodes.register"]);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, strictOpts));

            // 6. Tampered DLL (even with non-strict options, declared sha256 mismatch is ALWAYS rejected!)
            WriteManifest("0000000000000000000000000000000000000000000000000000000000000000", null, null, null);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }
}
