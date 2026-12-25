using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>Mapping from a ComfyUI <c>class_type</c> to an MxEngine node type declared by a plugin manifest.</summary>
public sealed record ComfyNodeMapping(
    string TypeId,
    IReadOnlyDictionary<string, string>? WidgetMap = null,
    IReadOnlyDictionary<string, string>? PortMap = null,
    IReadOnlyList<string>? Outputs = null,
    IReadOnlyDictionary<string, IReadOnlyList<string>>? When = null,
    string? ClassType = null);

/// <summary>Resolved PTX module file declared in <c>plugin.json</c> <c>ptxModules</c> (Audit D04).</summary>
public sealed record PluginPtxModule(string PluginId, string ModuleId, string FullPath);

/// <summary>
/// Offline commercial plugin license &amp; entitlement token (<c>license.json</c>, AGENTS.md C-06, C-21, Audit E09).
/// Supports cryptographic issuer verification, expiration, version ranges, machine-fingerprint binding,
/// and offline CRL revocation without any runtime network access.
/// </summary>
public sealed record PluginLicenseToken(
    int LicenseVersion,
    string LicenseId,
    string PluginId,
    string IssuerKeyId,
    DateTimeOffset IssuedUtc,
    DateTimeOffset ExpiresUtc,
    string Signature,
    string? VersionRange = null,
    string? MachineFingerprint = null,
    IReadOnlyList<string>? Entitlements = null);

/// <summary>Versioned plugin manifest schema (<c>plugin.json</c>, AGENTS.md C-21, A-56, Audit P0-06, D03, D04, D06, E09).</summary>
public sealed record PluginManifest(
    int ManifestVersion,
    string PluginId,
    string Version,
    string EntryAssembly,
    string? Description = null,
    int FormatVersion = 1,
    string? Id = null,
    string? SdkVersionRange = null,
    string? HostVersionRange = null,
    IReadOnlyList<string>? Nodes = null,
    IReadOnlyList<string>? RequiredCapabilities = null,
    IReadOnlyList<string>? PtxModules = null,
    string? License = null,
    IReadOnlyList<string>? WebAssets = null,
    IReadOnlyDictionary<string, ComfyNodeMapping>? ComfyMappings = null,
    string? Sha256 = null,
    string? Signature = null,
    string? SignerKeyId = null,
    IReadOnlyList<string>? Permissions = null,
    IReadOnlyList<string>? NativeOpLibraries = null,
    IReadOnlyDictionary<string, string>? FileHashes = null,
    string? LicenseFile = null);

/// <summary>Host capabilities and security policy supplied to <see cref="PluginLoader"/> (Audit P0-06).</summary>
public sealed class PluginLoadOptions
{
    /// <summary>
    /// Gets or sets the set of host capabilities available in the current process (e.g. <c>cuda.sm_89</c>,
    /// <c>quant.int8_convrot</c>). When non-null, every manifest <c>requiredCapabilities</c> entry must be present.
    /// </summary>
    public IReadOnlySet<string>? AvailableCapabilities { get; init; }

    /// <summary>
    /// Gets or sets whether shared host assembly copies shipped inside the plugin directory are tolerated.
    /// Defaults to <c>false</c>: duplicate shared assemblies are rejected (AGENTS.md A-57).
    /// </summary>
    public bool AllowSharedAssemblyCopies { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin manifest MUST declare a valid <c>sha256</c> digest matching its entry DLL.
    /// Even when <c>false</c>, any manifest that declares <c>sha256</c> is unconditionally verified before assembly load.
    /// </summary>
    public bool RequireIntegrityHash { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin MUST carry a valid cryptographic signature (<c>signature</c> + <c>signerKeyId</c>)
    /// verified against <see cref="TrustedPublicKeysPem"/> before its assembly is loaded (Audit P0-06).
    /// </summary>
    public bool RequireSignedPlugins { get; init; }

    /// <summary>
    /// Trusted public keys (ECDSA P-256/P-384 or RSA-PSS SHA-256 SubjectPublicKeyInfo PEM) keyed by <c>signerKeyId</c>.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TrustedPublicKeysPem { get; init; }

    /// <summary>
    /// Optional permission allow-list (e.g. <c>nodes.register</c>, <c>model_family.register</c>, <c>native.ptx</c>).
    /// When non-null, every permission declared in <c>manifest.Permissions</c> (plus <c>native.ptx</c> if PTX modules
    /// are declared) must be present in this allow-list or loading is rejected before assembly execution.
    /// </summary>
    public IReadOnlySet<string>? AllowedPermissions { get; init; }

    /// <summary>
    /// Gets or sets whether every plugin MUST carry a valid, unexpired, non-revoked offline commercial license token
    /// (<c>license.json</c> or <c>manifest.LicenseFile</c>, Audit E09).
    /// </summary>
    public bool RequireValidLicense { get; init; }

    /// <summary>
    /// Trusted license-issuer public keys (ECDSA/RSA-PSS SPKI PEM) keyed by <c>issuerKeyId</c> (Audit E09).
    /// When null, falls back to <see cref="TrustedPublicKeysPem"/>.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TrustedLicenseIssuerKeysPem { get; init; }

    /// <summary>Offline CRL of revoked plugin <c>signerKeyId</c> and license <c>issuerKeyId</c> values (Audit E09).</summary>
    public IReadOnlySet<string>? RevokedKeyIds { get; init; }

    /// <summary>Offline CRL of revoked commercial <c>licenseId</c> values (Audit E09).</summary>
    public IReadOnlySet<string>? RevokedLicenseIds { get; init; }

    /// <summary>
    /// When <c>true</c>, <see cref="PluginHost.LoadFromDirectories"/> spawns each plugin in its own OS child
    /// process via <see cref="IsolatedPluginProcess"/> instead of loading untrusted DLLs into the host process (Audit G01, G08).
    /// </summary>
    public bool IsolatePluginsOutOfProcess { get; init; }

    /// <summary>Executable used to spawn isolated plugin sandbox child processes (e.g. <c>dotnet</c> or <c>MxEngine.Worker</c>; Audit G01).</summary>
    public string? SandboxWorkerExecutable { get; init; }

    /// <summary>Optional assembly path passed as first argument when <see cref="SandboxWorkerExecutable"/> is <c>dotnet</c> (Audit G01).</summary>
    public string? SandboxWorkerAssembly { get; init; }

    /// <summary>Extra CLI arguments forwarded to each isolated sandbox child (e.g. security flags; Audit G01, I04).</summary>
    public IReadOnlyList<string>? SandboxForwardArgs { get; init; }

    /// <summary>
    /// Host's SINGLE <see cref="IGpuComputeService"/> shared across all out-of-process isolated plugin sandboxes
    /// via control-plane / data-plane reverse-RPC (Audit I04: ZERO child CUDA Contexts!).
    /// </summary>
    public IGpuComputeService? HostGpuCompute { get; init; }

    /// <summary>
    /// Zero-trust resource quota and asset-root whitelist enforced by <c>HostGpuRpcDispatcher</c> per isolated
    /// sandboxed plugin (Audit J02: prevents path traversal and single-plugin VRAM/handle exhaustion DoS).
    /// </summary>
    public SandboxResourceQuota? SandboxQuota { get; init; }

    /// <summary>Optional host machine fingerprint used to validate machine-bound offline licenses (Audit E09).</summary>
    public string? HostMachineFingerprint { get; init; }

    /// <summary>Optional deterministic UTC timestamp for license validity checks (defaults to <see cref="DateTimeOffset.UtcNow"/>).</summary>
    public DateTimeOffset? EvaluationTimeUtc { get; init; }

    /// <summary>
    /// Creates a hardened commercial production preset enforcing out-of-process plugin sandboxing, mandatory
    /// whole-directory SHA-256 verification, mandatory Ed25519/ECDSA/RSA-PSS cryptographic signatures, AND
    /// a mandatory non-empty asset-root whitelist (or explicit zero-file-access declaration; Audit P0-1, H02, H08, J02).
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown at construction if <paramref name="sandboxQuota"/> is null, disables <c>EnforceAssetRootWhitelist</c>,
    /// or provides an empty <c>AllowedAssetRoots</c> without explicitly setting <c>AllowZeroFileAccess = true</c>.
    /// </exception>
    public static PluginLoadOptions CreateHardened(
        IReadOnlyDictionary<string, string> trustedPublicKeysPem,
        SandboxResourceQuota sandboxQuota,
        string? sandboxWorkerExecutable = null,
        string? sandboxWorkerAssembly = null,
        bool requireValidLicense = false,
        IReadOnlySet<string>? allowedPermissions = null)
    {
        ArgumentNullException.ThrowIfNull(trustedPublicKeysPem);
        if (sandboxQuota is null)
        {
            throw new ArgumentException(
                "CreateHardened requires an explicit SandboxResourceQuota with non-empty AllowedAssetRoots (or AllowZeroFileAccess = true).",
                nameof(sandboxQuota));
        }
        if (!sandboxQuota.EnforceAssetRootWhitelist)
        {
            throw new ArgumentException(
                "CreateHardened cannot disable EnforceAssetRootWhitelist.",
                nameof(sandboxQuota));
        }
        bool hasRoots = sandboxQuota.AllowedAssetRoots is { Count: > 0 } &&
                        sandboxQuota.AllowedAssetRoots.Any(static r => !string.IsNullOrWhiteSpace(r));
        if (!hasRoots && !sandboxQuota.AllowZeroFileAccess)
        {
            throw new ArgumentException(
                "CreateHardened requires non-empty SandboxResourceQuota.AllowedAssetRoots unless AllowZeroFileAccess is explicitly set to true.",
                nameof(sandboxQuota));
        }
        return new PluginLoadOptions
        {
            IsolatePluginsOutOfProcess = true,
            RequireIntegrityHash = true,
            RequireSignedPlugins = true,
            RequireValidLicense = requireValidLicense,
            TrustedPublicKeysPem = trustedPublicKeysPem,
            AllowedPermissions = allowedPermissions,
            SandboxWorkerExecutable = sandboxWorkerExecutable,
            SandboxWorkerAssembly = sandboxWorkerAssembly,
            SandboxQuota = sandboxQuota,
        };
    }

    /// <summary>
    /// Creates a hardened commercial production preset (alias of <see cref="CreateHardened"/>; Audit P0-1, H02, H08, J02).
    /// Throws <see cref="ArgumentException"/> if <paramref name="sandboxQuota"/> lacks <c>AllowedAssetRoots</c>
    /// without explicitly declaring <c>AllowZeroFileAccess = true</c>.
    /// </summary>
    public static PluginLoadOptions DefaultProduction(
        IReadOnlyDictionary<string, string> trustedPublicKeysPem,
        string? sandboxWorkerExecutable = null,
        string? sandboxWorkerAssembly = null,
        bool requireValidLicense = false,
        IReadOnlySet<string>? allowedPermissions = null,
        SandboxResourceQuota? sandboxQuota = null) =>
        CreateHardened(
            trustedPublicKeysPem,
            sandboxQuota!,
            sandboxWorkerExecutable,
            sandboxWorkerAssembly,
            requireValidLicense,
            allowedPermissions);
}

/// <summary>
/// Zero-trust resource quota and filesystem asset-root whitelist enforced per out-of-process sandboxed plugin
/// by <c>HostGpuRpcDispatcher</c> (Audit P0-1, J02: blocks path traversal, parent-directory symlink/junction escape,
/// and single-plugin VRAM/handle DoS).
/// </summary>
/// <param name="AllowedAssetRoots">Canonical directory roots the sandboxed plugin is permitted to load weights/LoRAs/tokenizers from. When <paramref name="EnforceAssetRootWhitelist"/> is true (default), any path outside these roots is rejected with <see cref="UnauthorizedAccessException"/>.</param>
/// <param name="MaxVramBytes">Maximum aggregate GPU VRAM bytes (buffers + weight stores) this plugin may hold simultaneously on the Host's SINGLE CUDA Context.</param>
/// <param name="MaxLiveBuffers">Maximum live owned GPU buffer handles this plugin may hold simultaneously.</param>
/// <param name="MaxCompiledPlans">Maximum compiled CUDA Graph Plans this plugin may hold simultaneously.</param>
/// <param name="MaxWeightStores">Maximum open weight stores this plugin may hold simultaneously.</param>
/// <param name="EnforceAssetRootWhitelist">Defaults to <c>true</c> (fail-closed): rejects all file-loading RPCs outside <paramref name="AllowedAssetRoots"/>.</param>
/// <param name="AllowZeroFileAccess">Explicitly declares that a sandboxed plugin has zero filesystem asset read permissions (allows empty <paramref name="AllowedAssetRoots"/> in <see cref="PluginLoadOptions.CreateHardened"/>).</param>
/// <param name="AllowedDeviceIndices">Physical GPU device indices this sandboxed plugin is allowed to access (mapped to virtual indices <c>0..K-1</c>). Defaults to single primary host device only (Audit P0-2).</param>
public sealed record SandboxResourceQuota(
    IReadOnlyList<string>? AllowedAssetRoots = null,
    ulong MaxVramBytes = 16UL * 1024 * 1024 * 1024,
    int MaxLiveBuffers = 4096,
    int MaxCompiledPlans = 256,
    int MaxWeightStores = 32,
    bool EnforceAssetRootWhitelist = true,
    bool AllowZeroFileAccess = false,
    IReadOnlyList<int>? AllowedDeviceIndices = null)
{
    /// <summary>Default fail-closed per-plugin resource quota (16 GiB VRAM, 4096 buffers, 256 plans, 32 weight stores, whitelist enforced with empty roots = deny-all).</summary>
    public static SandboxResourceQuota Default { get; } = new();
}

/// <summary>Service lookup exposed to plugin service factories so plugins can compose over host services.</summary>
public interface IPluginServiceProvider
{
    /// <summary>Resolves a required host or plugin service.</summary>
    T GetRequiredService<T>() where T : class;

    /// <summary>Resolves an optional host or plugin service.</summary>
    object? GetService(Type serviceType);
}

/// <summary>Registration context passed to plugin entry points (<see cref="IPluginEntry"/>, AGENTS.md A-56/A-57).</summary>
public interface IPluginContext
{
    /// <summary>Gets the owning plugin identifier.</summary>
    string PluginId { get; }

    /// <summary>Registers an explicit node factory for <paramref name="typeId"/> (overrides auto-discovery only if not yet registered).</summary>
    void RegisterNodeFactory(string typeId, Func<NodeBase> factory);

    /// <summary>Registers a custom port type so graph validation accepts edges carrying it (A-48).</summary>
    void RegisterPortType(string portType);

    /// <summary>Registers a singleton plugin service instance.</summary>
    void RegisterService(Type serviceType, object instance);

    /// <summary>Registers a plugin service factory resolved lazily against host and plugin services.</summary>
    void RegisterService(Type serviceType, Func<IPluginServiceProvider, object> factory);

    /// <summary>
    /// Registers a model family provider so the host registry can detect and load a new architecture (E-06, A-38/A-39).
    /// The provider must implement one of the typed provider interfaces in <c>MxEngine.Nodes.Sdk</c>.
    /// </summary>
    void RegisterModelFamily(IModelFamilyProvider provider);
}

/// <summary>Optional plugin entry point invoked by the loader after node type discovery.</summary>
public interface IPluginEntry
{
    /// <summary>Configures ports, services and explicit node factories for the plugin.</summary>
    void Configure(IPluginContext context);
}

/// <summary>Represents a loaded plugin assembly and its discovered <see cref="NodeBase"/> types.</summary>
public sealed class LoadedPlugin : IDisposable
{
    private readonly AssemblyLoadContext _alc;

    internal LoadedPlugin(
        PluginManifest manifest,
        Assembly assembly,
        IReadOnlyList<Type> nodeTypes,
        IReadOnlyDictionary<string, Func<NodeBase>> nodeFactories,
        IReadOnlyList<string> portTypes,
        IReadOnlyDictionary<Type, Func<IPluginServiceProvider, object>> serviceFactories,
        IReadOnlyDictionary<string, ComfyNodeMapping> comfyMappings,
        IReadOnlyList<IModelFamilyProvider> modelFamilyProviders,
        IReadOnlyList<PluginPtxModule> resolvedPtxModules,
        IReadOnlyList<string> resolvedNativeOpLibraries,
        AssemblyLoadContext alc,
        PluginLicenseToken? verifiedLicense = null)
    {
        Manifest = manifest;
        Assembly = assembly;
        NodeTypes = nodeTypes;
        NodeFactories = nodeFactories;
        PortTypes = portTypes;
        ServiceFactories = serviceFactories;
        ComfyMappings = comfyMappings;
        ModelFamilyProviders = modelFamilyProviders;
        ResolvedPtxModules = resolvedPtxModules;
        ResolvedNativeOpLibraries = resolvedNativeOpLibraries;
        VerifiedLicense = verifiedLicense;
        _alc = alc;
    }

    /// <summary>Gets the verified offline commercial license token, if present and validated (Audit E09).</summary>
    public PluginLicenseToken? VerifiedLicense { get; }

    /// <summary>Gets the validated plugin manifest.</summary>
    public PluginManifest Manifest { get; }

    /// <summary>Gets the loaded plugin assembly.</summary>
    public Assembly Assembly { get; }

    /// <summary>Gets all discovered concrete <see cref="NodeBase"/> node types exported by this plugin.</summary>
    public IReadOnlyList<Type> NodeTypes { get; }

    /// <summary>Gets the node factories registered by this plugin keyed by node type id.</summary>
    public IReadOnlyDictionary<string, Func<NodeBase>> NodeFactories { get; }

    /// <summary>Gets the custom port types declared by this plugin's nodes or entry point.</summary>
    public IReadOnlyList<string> PortTypes { get; }

    /// <summary>Gets the plugin service factories keyed by service type.</summary>
    public IReadOnlyDictionary<Type, Func<IPluginServiceProvider, object>> ServiceFactories { get; }

    /// <summary>Gets the ComfyUI class_type mappings declared in the plugin manifest.</summary>
    public IReadOnlyDictionary<string, ComfyNodeMapping> ComfyMappings { get; }

    /// <summary>Gets the model family providers registered by this plugin (E-06).</summary>
    public IReadOnlyList<IModelFamilyProvider> ModelFamilyProviders { get; }

    /// <summary>Gets validated PTX module files declared in <c>plugin.json</c> <c>ptxModules</c> (Audit D04).</summary>
    public IReadOnlyList<PluginPtxModule> ResolvedPtxModules { get; }

    /// <summary>Gets validated native C++/CUDA op shared libraries declared in <c>plugin.json</c> <c>nativeOpLibraries</c> (Audit D03).</summary>
    public IReadOnlyList<string> ResolvedNativeOpLibraries { get; }

    /// <inheritdoc />
    public void Dispose() => _alc.Unload();
}
