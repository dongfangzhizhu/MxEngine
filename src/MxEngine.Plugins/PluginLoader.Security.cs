using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

public static partial class PluginLoader
{
    /// <summary>Computes the lowercase hex SHA-256 digest of <paramref name="filePath"/> (Audit P0-06).</summary>
    public static string ComputeFileSha256Hex(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using FileStream fs = File.OpenRead(filePath);
        byte[] hash = SHA256.HashData(fs);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    /// <summary>
    /// Computes SHA-256 digests for every executable/loadable/web asset file inside <paramref name="pluginDirectory"/>
    /// (Audit D06 whole-directory manifest signing).
    /// </summary>
    public static Dictionary<string, string> ComputeDirectoryFileHashes(string pluginDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pluginDirectory);
        string root = Path.GetFullPath(pluginDirectory);
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            if (!ExecutableOrAssetExtensions.Contains(Path.GetExtension(file))) continue;
            string rel = NormalizeRelPath(Path.GetRelativePath(root, file));
            map[rel] = ComputeFileSha256Hex(file);
        }
        return map;
    }

    private static string NormalizeRelPath(string rel) =>
        rel.Replace('\\', '/').TrimStart('.', '/');

    /// <summary>Builds the canonical UTF-8 payload signed by plugin publishers (Audit P0-06, D06).</summary>
    public static string BuildSignaturePayload(
        string pluginId,
        string version,
        string sha256Hex,
        IReadOnlyDictionary<string, string>? fileHashes = null)
    {
        var sb = new StringBuilder();
        sb.Append("mxengine-plugin-v1\n")
          .Append(pluginId).Append('\n')
          .Append(version).Append('\n')
          .Append(sha256Hex.Trim().ToLowerInvariant());
        if (fileHashes is { Count: > 0 })
        {
            foreach (KeyValuePair<string, string> kv in fileHashes
                .Select(static kv => new KeyValuePair<string, string>(NormalizeRelPath(kv.Key), kv.Value.Trim().ToLowerInvariant()))
                .OrderBy(static kv => kv.Key, StringComparer.Ordinal))
            {
                sb.Append('\n').Append(kv.Key).Append('=').Append(kv.Value);
            }
        }
        return sb.ToString();
    }

    // Standard DER prefix for SubjectPublicKeyInfo Ed25519 (OID 1.3.101.112)
    private static readonly byte[] s_ed25519SpkiPrefix = [0x30, 0x2A, 0x30, 0x05, 0x06, 0x03, 0x2B, 0x65, 0x70, 0x03, 0x21, 0x00];

    /// <summary>
    /// Optional audited native OS Ed25519 verifier delegate (bound by the host to OpenSSL 3 <c>EVP_PKEY_ED25519</c>
    /// via <c>mx_crypto_ed25519_verify</c>; Audit I03 — ZERO hand-rolled elliptic-curve math!).
    /// </summary>
    public static Func<byte[], byte[], byte[], bool>? NativeEd25519Verifier { get; set; }

    private static bool TryParseEd25519PublicKey(string keyText, out byte[] pub32)
    {
        pub32 = Array.Empty<byte>();
        string trimmed = keyText.Trim();
        if (trimmed.StartsWith("ed25519:", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                byte[] raw = Convert.FromBase64String(trimmed["ed25519:".Length..].Trim());
                if (raw.Length == 32) { pub32 = raw; return true; }
            }
            catch (FormatException) { }
            return false;
        }
        if (trimmed.Contains("BEGIN PUBLIC KEY", StringComparison.Ordinal))
        {
            string b64 = string.Concat(trimmed
                .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
                .Where(static l => !l.StartsWith("-----", StringComparison.Ordinal)));
            try
            {
                byte[] der = Convert.FromBase64String(b64);
                if (der.Length == s_ed25519SpkiPrefix.Length + 32 &&
                    der.AsSpan(0, s_ed25519SpkiPrefix.Length).SequenceEqual(s_ed25519SpkiPrefix))
                {
                    pub32 = der.AsSpan(s_ed25519SpkiPrefix.Length, 32).ToArray();
                    return true;
                }
            }
            catch (FormatException) { }
        }
        return false;
    }

    /// <summary>
    /// Verifies a Base64 plugin or license signature using ONLY audited OS cryptography (Audit I03):
    /// native OS OpenSSL 3 <c>EVP_PKEY_ED25519</c> (when configured), or .NET 8 BCL OS-backed
    /// ECDSA (P-256/P-384, Windows CNG / OpenSSL 3) and RSA-PSS (SHA-256, Windows CNG / OpenSSL 3).
    /// </summary>
    public static bool VerifyPluginSignature(string payload, string base64Signature, string publicKeyPem)
    {
        if (string.IsNullOrWhiteSpace(payload) ||
            string.IsNullOrWhiteSpace(base64Signature) ||
            string.IsNullOrWhiteSpace(publicKeyPem))
        {
            return false;
        }

        byte[] sigBytes;
        try
        {
            sigBytes = Convert.FromBase64String(base64Signature.Trim());
        }
        catch (FormatException)
        {
            return false;
        }

        byte[] data = Encoding.UTF8.GetBytes(payload);
        if (TryParseEd25519PublicKey(publicKeyPem, out byte[] ed25519Pub))
        {
            return NativeEd25519Verifier is not null &&
                   sigBytes.Length == 64 &&
                   NativeEd25519Verifier(ed25519Pub, data, sigBytes);
        }

        try
        {
            using var ecdsa = ECDsa.Create();
            ecdsa.ImportFromPem(publicKeyPem);
            return ecdsa.VerifyData(data, sigBytes, HashAlgorithmName.SHA256);
        }
        catch (CryptographicException)
        {
            // Fall through to RSA-PSS PEM verification.
        }

        try
        {
            using var rsa = RSA.Create();
            rsa.ImportFromPem(publicKeyPem);
            return rsa.VerifyData(data, sigBytes, HashAlgorithmName.SHA256, RSASignaturePadding.Pss);
        }
        catch (CryptographicException)
        {
            return false;
        }
    }

    private static void ValidatePermissions(PluginManifest manifest, PluginLoadOptions? options)
    {
        if (options?.AllowedPermissions is null) return;

        if (manifest.Permissions is { Count: > 0 })
        {
            foreach (string perm in manifest.Permissions)
            {
                if (!options.AllowedPermissions.Contains(perm))
                {
                    throw new UnauthorizedAccessException(
                        $"Plugin '{manifest.PluginId}' requests disallowed permission '{perm}'.");
                }
            }
        }

        if (manifest.PtxModules is { Count: > 0 } && !options.AllowedPermissions.Contains("native.ptx"))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' declares PTX modules but 'native.ptx' permission is not allowed.");
        }

        if (manifest.NativeOpLibraries is { Count: > 0 } && !options.AllowedPermissions.Contains("native.ops"))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' declares native op libraries but 'native.ops' permission is not allowed.");
        }
    }

    private static void VerifyIntegrityAndSignature(
        PluginManifest manifest,
        string pluginDirectory,
        string rootDirWithSep,
        string dllPath,
        PluginLoadOptions? options)
    {
        bool requireHash = options?.RequireIntegrityHash == true || options?.RequireSignedPlugins == true;
        bool hasDeclaredHash = !string.IsNullOrWhiteSpace(manifest.Sha256);
        if (requireHash && !hasDeclaredHash)
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' is missing required 'sha256' integrity digest in plugin.json.");
        }

        string? actualSha256 = null;
        if (hasDeclaredHash)
        {
            actualSha256 = ComputeFileSha256Hex(dllPath);
            string expected = manifest.Sha256!.Trim().ToLowerInvariant();
            if (!CryptographicOperations.FixedTimeEquals(
                Encoding.ASCII.GetBytes(actualSha256),
                Encoding.ASCII.GetBytes(expected)))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' SHA-256 integrity mismatch for '{Path.GetFileName(dllPath)}' (expected {expected}, actual {actualSha256}).");
            }
        }

        // Audit D06: whole-directory integrity check — every sidecar DLL, native op lib, PTX module, and
        // web asset (.js/.mjs/.css/.html) in the plugin directory MUST be hash-verified; unlisted files are rejected!
        bool enforceDirHashes = requireHash || manifest.FileHashes is { Count: > 0 };
        if (enforceDirHashes)
        {
            var normalizedDeclared = new Dictionary<string, string>(StringComparer.Ordinal);
            if (manifest.FileHashes is { Count: > 0 })
            {
                foreach ((string rawRel, string rawHash) in manifest.FileHashes)
                {
                    string rel = NormalizeRelPath(rawRel);
                    string full = Path.GetFullPath(Path.Combine(pluginDirectory, rel));
                    if (!full.StartsWith(rootDirWithSep, PathComparison))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' fileHashes entry '{rawRel}' escapes plugin directory.");
                    }
                    if (!File.Exists(full))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' fileHashes entry '{rawRel}' is missing on disk.");
                    }
                    string actual = ComputeFileSha256Hex(full);
                    string expected = rawHash.Trim().ToLowerInvariant();
                    if (!CryptographicOperations.FixedTimeEquals(
                        Encoding.ASCII.GetBytes(actual),
                        Encoding.ASCII.GetBytes(expected)))
                    {
                        throw new UnauthorizedAccessException(
                            $"Plugin '{manifest.PluginId}' SHA-256 mismatch for file '{rel}' (expected {expected}, actual {actual}).");
                    }
                    normalizedDeclared[rel] = expected;
                }
            }

            string entryRel = NormalizeRelPath(Path.GetRelativePath(Path.GetFullPath(pluginDirectory), dllPath));
            foreach (string fileOnDisk in Directory.EnumerateFiles(pluginDirectory, "*", SearchOption.AllDirectories))
            {
                if (!ExecutableOrAssetExtensions.Contains(Path.GetExtension(fileOnDisk))) continue;
                string rel = NormalizeRelPath(Path.GetRelativePath(Path.GetFullPath(pluginDirectory), fileOnDisk));
                if (string.Equals(rel, entryRel, PathComparison) && hasDeclaredHash) continue;
                if (!normalizedDeclared.ContainsKey(rel))
                {
                    throw new UnauthorizedAccessException(
                        $"Plugin '{manifest.PluginId}' contains unlisted executable/web asset '{rel}' not covered by manifest fileHashes (Audit D06).");
                }
            }
        }

        bool requireSig = options?.RequireSignedPlugins == true;
        bool hasSig = !string.IsNullOrWhiteSpace(manifest.Signature);
        if (requireSig && !hasSig)
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' is missing required cryptographic 'signature' in plugin.json.");
        }

        if (requireSig || (hasSig && options?.TrustedPublicKeysPem is { Count: > 0 }))
        {
            if (options?.TrustedPublicKeysPem is null || options.TrustedPublicKeysPem.Count == 0)
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' requires signature verification, but no trusted public keys are configured.");
            }
            string keyId = manifest.SignerKeyId ?? string.Empty;
            if (options.RevokedKeyIds is not null && options.RevokedKeyIds.Contains(keyId))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' signerKeyId '{keyId}' has been revoked by the host CRL (Audit E09).");
            }
            if (!options.TrustedPublicKeysPem.TryGetValue(keyId, out string? pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' signerKeyId '{keyId}' is not in the trusted public key store.");
            }

            actualSha256 ??= ComputeFileSha256Hex(dllPath);
            string payload = BuildSignaturePayload(manifest.PluginId, manifest.Version, actualSha256, manifest.FileHashes);
            if (!VerifyPluginSignature(payload, manifest.Signature!, pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' cryptographic signature verification failed for key '{keyId}'.");
            }
        }
    }

    /// <summary>Builds the canonical UTF-8 payload signed by commercial license issuers (Audit E09).</summary>
    public static string BuildLicensePayload(PluginLicenseToken token)
    {
        ArgumentNullException.ThrowIfNull(token);
        string entitlements = token.Entitlements is { Count: > 0 }
            ? string.Join(",", token.Entitlements.OrderBy(static e => e, StringComparer.Ordinal))
            : string.Empty;
        return string.Join('\n',
            "mxengine-license-v1",
            token.LicenseId,
            token.PluginId,
            token.IssuerKeyId,
            token.IssuedUtc.ToUniversalTime().ToString("O"),
            token.ExpiresUtc.ToUniversalTime().ToString("O"),
            token.VersionRange ?? string.Empty,
            token.MachineFingerprint ?? string.Empty,
            entitlements);
    }

    private static PluginLicenseToken? VerifyLicenseAndRevocation(
        PluginManifest manifest,
        string pluginDirectory,
        string rootDirWithSep,
        PluginLoadOptions? options)
    {
        if (!string.IsNullOrWhiteSpace(manifest.SignerKeyId) &&
            options?.RevokedKeyIds is not null &&
            options.RevokedKeyIds.Contains(manifest.SignerKeyId))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' signerKeyId '{manifest.SignerKeyId}' is revoked (Audit E09).");
        }

        string relPath = string.IsNullOrWhiteSpace(manifest.LicenseFile) ? "license.json" : manifest.LicenseFile;
        string fullPath = Path.GetFullPath(Path.Combine(pluginDirectory, relPath));
        if (!fullPath.StartsWith(rootDirWithSep, PathComparison))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' licenseFile '{relPath}' escapes plugin directory.");
        }

        bool fileExists = File.Exists(fullPath);
        if (!fileExists)
        {
            if (options?.RequireValidLicense == true)
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' requires a valid offline license token at '{relPath}' (Audit E09).");
            }
            return null;
        }

        JsonObject obj;
        try
        {
            obj = JsonNode.Parse(File.ReadAllText(fullPath))?.AsObject()
                ?? throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license file is not a valid JSON object.");
        }
        catch (JsonException ex)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' failed to parse license JSON: {ex.Message}", ex);
        }

        int licVer = TryGetInt(obj, "licenseVersion", "license_version") ?? 0;
        if (licVer != 1)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' unsupported licenseVersion {licVer} (expected 1).");
        }

        string licenseId = GetString(obj, "licenseId", "license_id") ?? string.Empty;
        string pluginId = GetString(obj, "pluginId", "plugin_id") ?? string.Empty;
        string issuerKeyId = GetString(obj, "issuerKeyId", "issuer_key_id") ?? string.Empty;
        string? issuedRaw = GetString(obj, "issuedUtc", "issued_utc");
        string? expiresRaw = GetString(obj, "expiresUtc", "expires_utc");
        string signature = GetString(obj, "signature") ?? string.Empty;
        string? versionRange = GetString(obj, "versionRange", "version_range");
        string? machineFp = GetString(obj, "machineFingerprint", "machine_fingerprint");
        IReadOnlyList<string>? entitlements = GetStringArray(obj, "entitlements");

        if (string.IsNullOrWhiteSpace(licenseId) ||
            string.IsNullOrWhiteSpace(pluginId) ||
            string.IsNullOrWhiteSpace(issuerKeyId) ||
            string.IsNullOrWhiteSpace(signature) ||
            !DateTimeOffset.TryParse(issuedRaw, out DateTimeOffset issuedUtc) ||
            !DateTimeOffset.TryParse(expiresRaw, out DateTimeOffset expiresUtc))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license token is missing required fields.");
        }

        if (!string.Equals(pluginId, manifest.PluginId, StringComparison.Ordinal))
        {
            throw new UnauthorizedAccessException(
                $"License '{licenseId}' is scoped to plugin '{pluginId}', not '{manifest.PluginId}'.");
        }

        if (options?.RevokedLicenseIds is not null && options.RevokedLicenseIds.Contains(licenseId))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' has been revoked by CRL (Audit E09).");
        }

        if (options?.RevokedKeyIds is not null && options.RevokedKeyIds.Contains(issuerKeyId))
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license issuerKeyId '{issuerKeyId}' has been revoked by CRL (Audit E09).");
        }

        DateTimeOffset now = options?.EvaluationTimeUtc ?? DateTimeOffset.UtcNow;
        if (now < issuedUtc)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' is not valid before {issuedUtc:O}.");
        }
        if (now > expiresUtc)
        {
            throw new UnauthorizedAccessException($"Plugin '{manifest.PluginId}' license '{licenseId}' expired at {expiresUtc:O}.");
        }

        if (!string.IsNullOrWhiteSpace(versionRange) &&
            !SatisfiesRange(manifest.Version, versionRange))
        {
            throw new UnauthorizedAccessException(
                $"Plugin '{manifest.PluginId}' version '{manifest.Version}' does not satisfy licensed versionRange '{versionRange}'.");
        }

        if (!string.IsNullOrWhiteSpace(machineFp))
        {
            if (string.IsNullOrWhiteSpace(options?.HostMachineFingerprint) ||
                !CryptographicOperations.FixedTimeEquals(
                    Encoding.UTF8.GetBytes(machineFp.Trim().ToLowerInvariant()),
                    Encoding.UTF8.GetBytes(options.HostMachineFingerprint.Trim().ToLowerInvariant())))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license '{licenseId}' is bound to a different machine fingerprint (Audit E09).");
            }
        }

        IReadOnlyDictionary<string, string>? issuerKeys = options?.TrustedLicenseIssuerKeysPem ?? options?.TrustedPublicKeysPem;
        bool mustVerifySig = options?.RequireValidLicense == true || issuerKeys is { Count: > 0 };
        var token = new PluginLicenseToken(
            licVer, licenseId, pluginId, issuerKeyId, issuedUtc, expiresUtc, signature, versionRange, machineFp, entitlements);

        if (mustVerifySig)
        {
            if (issuerKeys is null || !issuerKeys.TryGetValue(issuerKeyId, out string? pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license issuerKeyId '{issuerKeyId}' is not in the trusted license issuer key store.");
            }
            string payload = BuildLicensePayload(token);
            if (!VerifyPluginSignature(payload, token.Signature, pem))
            {
                throw new UnauthorizedAccessException(
                    $"Plugin '{manifest.PluginId}' license '{licenseId}' signature verification failed for issuer '{issuerKeyId}'.");
            }
        }

        return token;
    }

}
