using MxEngine.Interop;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Runtime;
using MxEngine.Sampling;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>Snapshot of bounded GPU handle cache residency and eviction counts (Audit P0-05).</summary>
public readonly record struct HostHandleCacheStats(
    int ActiveDiffusionCount,
    long DiffusionEvictions,
    int ActiveVaeCount,
    long VaeEvictions,
    int ActiveTextEncoderCount,
    long TextEncoderEvictions,
    int ActiveAudioEncoderCount,
    long AudioEncoderEvictions,
    int ActiveBundleCount,
    long BundleEvictions);

/// <summary>
/// Composition-root multi-family host runtime services bridging <c>MxEngine.Nodes.Sdk</c> contracts
/// (<see cref="IModelAssetLoader"/>, <see cref="IDiffusionSamplerService"/>, <see cref="IGpuComputeService"/>)
/// to standalone family services and third-party plugins (AGENTS.md A-01..A-03, A-40, A-44, Audit D01..D05, D08).
/// </summary>
public sealed class MossImageHostServices
    : IModelAssetLoader,
      IDiffusionSamplerService,
      INodeGpuComputeScopeResolver,
      IMusicPlanLlmService,
      IMusicConditioningService,
      IMusicAudioSamplerService,
      IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly BpeTokenizer? _tokenizer;
    private readonly ModelFamilyRegistry _registry;
    private readonly AceMusicHostService _aceMusic;
    private readonly CudaGpuComputeService _gpuCompute;
    private readonly PluginHost? _pluginHost;
    private readonly PluginHost? _ownedAutoPluginHost;
    private readonly IGpuComputeService _defaultScopedGpuCompute;
    // Audit P0-05: bounded fingerprint-keyed LRU caches replace the unbounded _ownedResources list
    // so switching checkpoints deterministically evicts & disposes prior VRAM handles before loading new ones.
    private readonly BoundedLruCache<string, IModelHandle> _diffusionCache;
    private readonly BoundedLruCache<string, IVaeHandle> _vaeCache;
    private readonly BoundedLruCache<string, ITextEncoderHandle> _textEncoderCache;
    private readonly BoundedLruCache<string, IAudioEncoderHandle> _audioEncoderCache;
    private readonly BoundedLruCache<string, CompositeModelBundle> _bundleCache;
    // Bounded LRU cache for LoRA overlays so tweaking strength evicts & disposes prior weights
    private readonly BoundedLruCache<string, LoraOverlayEntry> _loraCache = new(capacity: 1, StringComparer.Ordinal);
    private bool _disposed;

    private sealed class LoraOverlayEntry(WeightPatch patch, MossImageDitModelHandle handle) : IDisposable
    {
        public WeightPatch Patch { get; } = patch;
        public MossImageDitModelHandle Handle { get; } = handle;
        public void Dispose()
        {
            Handle.Dispose();
            Patch.Dispose();
        }
    }

    static MossImageHostServices()
    {
        // Audit I03: bind PluginLoader Ed25519 verification to audited native OS OpenSSL 3 EVP_PKEY_ED25519
        if (PluginLoader.NativeEd25519Verifier is null)
        {
            PluginLoader.NativeEd25519Verifier = static (pub32, msg, sig64) =>
            {
                try
                {
                    return MxNativeMethods.CryptoEd25519Verify(pub32, msg, sig64, out bool valid) == MxStatus.Ok && valid;
                }
                catch (DllNotFoundException)
                {
                    return false;
                }
                catch (EntryPointNotFoundException)
                {
                    return false;
                }
            };
        }
    }

    /// <summary>Initializes host services bound to an active CUDA context, optionally extending the built-in model family registry.</summary>
    public MossImageHostServices(
        MxContextHandle ctx,
        BpeTokenizer? tokenizer = null,
        IEnumerable<IModelFamilyProvider>? pluginProviders = null,
        int diffusionCacheCapacity = 1,
        int vaeCacheCapacity = 2,
        int textEncoderCacheCapacity = 1,
        int audioEncoderCacheCapacity = 1,
        PluginHost? pluginHost = null)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _tokenizer = tokenizer;
        _pluginHost = pluginHost;
        _diffusionCache = new BoundedLruCache<string, IModelHandle>(diffusionCacheCapacity, StringComparer.Ordinal);
        _vaeCache = new BoundedLruCache<string, IVaeHandle>(vaeCacheCapacity, StringComparer.Ordinal);
        _textEncoderCache = new BoundedLruCache<string, ITextEncoderHandle>(textEncoderCacheCapacity, StringComparer.Ordinal);
        _audioEncoderCache = new BoundedLruCache<string, IAudioEncoderHandle>(audioEncoderCacheCapacity, StringComparer.Ordinal);
        _bundleCache = new BoundedLruCache<string, CompositeModelBundle>(capacity: 1, StringComparer.Ordinal);
        _gpuCompute = new CudaGpuComputeService(_ctx, EvictCachesForVramHeadroom);
        // Audit E01, F04: default unscoped IGpuComputeService has ZERO native.ops / native.ptx privileges;
        // per-plugin providers & nodes get their exact verified scope via ResolveGpuComputeForProvider / ResolveForNodeType!
        _defaultScopedGpuCompute = _gpuCompute.CreateScoped("sandbox", grantedPermissions: null, allowedPtxModules: null);
        _aceMusic = new AceMusicHostService(this);
        _registry = BuiltInModelFamilies.CreateRegistry(this);
        if (pluginProviders is not null)
        {
            _registry.RegisterRange(pluginProviders);
        }
        else if (_pluginHost is not null)
        {
            _pluginHost.AttachHostGpu(_defaultScopedGpuCompute);
            _registry.RegisterRange(_pluginHost.ModelFamilyProviders);
        }
        else
        {
            // Audit H05 (Single Source of Truth): auto-discover official plugins/ so SSOT plugin families
            // (Z-Image, Z-Image-Nunchaku, Qwen-Image 2.1 VAE, SD 1.5) work seamlessly without core duplicates!
            string? officialPluginsDir = TryFindOfficialPluginsDir();
            if (officialPluginsDir is not null)
            {
                try
                {
                    _ownedAutoPluginHost = PluginHost.LoadFromDirectories([officialPluginsDir]);
                    _pluginHost = _ownedAutoPluginHost;
                    _registry.RegisterRange(_ownedAutoPluginHost.ModelFamilyProviders);
                }
                catch
                {
                    // Optional auto-discovery must never fail host startup when plugins are not built yet.
                }
            }
        }
    }

    private static string? TryFindOfficialPluginsDir()
    {
        string? cur = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && !string.IsNullOrEmpty(cur); i++)
        {
            string candidate = Path.Combine(cur, "plugins");
            if (Directory.Exists(candidate) && File.Exists(Path.Combine(cur, "MxEngine.sln")))
            {
                return candidate;
            }
            cur = Directory.GetParent(cur)?.FullName;
        }
        return null;
    }

    /// <summary>Gets the model family registry (built-in providers plus any registered plugin providers, E-06).</summary>
    public ModelFamilyRegistry ModelFamilies => _registry;

    /// <summary>
    /// Gets the sandboxed <see cref="IGpuComputeService"/> exposed to plugins via DI (Audit D01, E01).
    /// Guaranteed NOT to implement <see cref="IHostNativeExtensionLoader"/>.
    /// </summary>
    public IGpuComputeService GpuCompute => _defaultScopedGpuCompute;

    /// <summary>
    /// Trusted host-only native extension loader strictly for <see cref="PluginHost.LoadNativeExtensions"/> (Audit E01).
    /// Never exposed to plugins.
    /// </summary>
    public IHostNativeExtensionLoader NativeExtensionLoader => _gpuCompute;

    /// <summary>Creates a per-plugin permission-scoped <see cref="IGpuComputeService"/> for <paramref name="provider"/> (Audit E01).</summary>
    private IGpuComputeService ResolveGpuComputeForProvider(IModelFamilyProvider provider)
    {
        PluginHost.PluginExecutionScope? scope = _pluginHost?.GetScopeForProvider(provider);
        if (scope is not null)
        {
            return _gpuCompute.CreateScoped(scope.PluginId, scope.GrantedPermissions, scope.AllowedPtxModules);
        }
        return _defaultScopedGpuCompute;
    }

    /// <inheritdoc />
    public IGpuComputeService ResolveForNodeType(string nodeTypeId)
    {
        PluginHost.PluginExecutionScope? scope = _pluginHost?.GetScopeForNodeType(nodeTypeId);
        if (scope is not null)
        {
            return _gpuCompute.CreateScoped(scope.PluginId, scope.GrantedPermissions, scope.AllowedPtxModules);
        }
        return _defaultScopedGpuCompute;
    }

    /// <summary>
    /// Actively evicts idle host LRU model caches in priority order to free VRAM headroom when a plugin
    /// calls <see cref="IGpuComputeService.RequestVramHeadroom"/> (Audit E05).
    /// </summary>
    private ulong EvictCachesForVramHeadroom(ulong requiredBytes)
    {
        if (_disposed) return 0UL;
        ulong Avail() => _gpuCompute.GetVramStatus().AvailableBytes;
        if (Avail() >= requiredBytes) return Avail();

        _loraCache.Clear();
        if (Avail() >= requiredBytes) return Avail();

        _diffusionCache.Clear();
        if (Avail() >= requiredBytes) return Avail();

        _textEncoderCache.Clear();
        if (Avail() >= requiredBytes) return Avail();

        _audioEncoderCache.Clear();
        if (Avail() >= requiredBytes) return Avail();

        _bundleCache.Clear();
        if (Avail() >= requiredBytes) return Avail();

        _vaeCache.Clear();
        return Avail();
    }

    /// <summary>Gets current GPU handle cache residency and eviction counters (Audit P0-05).</summary>
    public HostHandleCacheStats CacheStats => new(
        _diffusionCache.Count,
        _diffusionCache.EvictionCount,
        _vaeCache.Count,
        _vaeCache.EvictionCount,
        _textEncoderCache.Count,
        _textEncoderCache.EvictionCount,
        _audioEncoderCache.Count,
        _audioEncoderCache.EvictionCount,
        _bundleCache.Count,
        _bundleCache.EvictionCount);

    private static string BuildCacheKey(string filePath) =>
        $"{Path.GetFullPath(filePath)}|{ModelFamilyDetector.ComputeFileFingerprint(filePath)}";

    /// <inheritdoc />
    public IModelHandle LoadDiffusionModel(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string cacheKey = BuildCacheKey(filePath);
        if (_diffusionCache.TryGet(cacheKey, out IModelHandle cached))
        {
            return cached;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
        IDiffusionModelFamilyProvider? provider = _registry.DetectDiffusionModel(probe);
        if (provider is null)
        {
            throw new InvalidDataException(
                $"Unrecognized diffusion model checkpoint '{Path.GetFileName(filePath)}'. " +
                "Supported families: MOSS-Image, Z-Image, Qwen-Image 2.1, LongCat-Video-Avatar, MiniMax-H3-V8, YuE2, plus any plugin-registered family.");
        }

        // Clear any LoRA overlays referencing a soon-to-be-evicted base model before evicting the diffusion cache.
        if (_diffusionCache.Count >= _diffusionCache.Capacity)
        {
            _loraCache.Clear();
        }
        return _diffusionCache.GetOrAdd(cacheKey, _ => provider.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(provider))));
    }

    /// <summary>Materializes the built-in diffusion family handle selected by the registry (E-06).</summary>
    internal IModelHandle CreateDiffusionHandle(ModelFamilyKind family, ModelFamilyLoadContext context)
    {
        if (family == ModelFamilyKind.ZImage && context.FilePath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            // Audit H05 (Single Source of Truth): Z-Image & Nunchaku SVDQ DiT are owned exclusively by official plugins.
            throw new InvalidOperationException(
                "Z-Image / Z-Image-Nunchaku DiT is provided exclusively by the official plugins (plugins/z-image, plugins/z-image-nunchaku). " +
                "Load plugins via --plugins-dir / PluginHost (Audit H05 Single Source of Truth).");
        }
        if (family == ModelFamilyKind.QwenImage21 && context.FilePath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return new QwenImage21DitModelHandle(_ctx, context.FilePath);
        }
        if (family == ModelFamilyKind.LongCatAvatar)
        {
            return LongCatAvatarHostService.CreateHandle(context);
        }

        if (family != ModelFamilyKind.MossImage)
        {
            // Audit P0-01..P0-03: non-E2E families (MiniMaxH3, YuE2, LongCatAvatar) return honest KernelVerifiedModelHandle.
            return new KernelVerifiedModelHandle(family, context.FilePath);
        }

        ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(_ctx, context.FilePath);
        return new MossImageDitModelHandle(_ctx, weights);
    }

    /// <inheritdoc />
    public IVaeHandle LoadVae(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string cacheKey = BuildCacheKey(filePath);
        if (_vaeCache.TryGet(cacheKey, out IVaeHandle cached))
        {
            return cached;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
        IVaeFamilyProvider? provider = _registry.DetectVae(probe);
        if (provider is null)
        {
            throw new InvalidDataException(
                $"Unrecognized VAE checkpoint '{Path.GetFileName(filePath)}' (expected FLUX.2, Wan 2.1, MiniMax Sol/Audio VAE, or Flux-style image VAE).");
        }

        return _vaeCache.GetOrAdd(cacheKey, _ => provider.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(provider))));
    }

    /// <summary>Materializes the built-in VAE handle selected by the registry (E-06).</summary>
    internal IVaeHandle CreateVaeHandle(VaeKind kind, ModelFamilyLoadContext context)
    {
        switch (kind)
        {
            case VaeKind.Flux2:
            {
                ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(_ctx, context.FilePath);
                return new Flux2VaeModelHandle(_ctx, weights);
            }
            case VaeKind.Wan21:
                return new Wan21VaeHandle(_ctx, context.FilePath);
            case VaeKind.FluxStyleImageVae when context.Probe.HasTensor("decoder.mid.block_1.conv1.weight"):
                return new Flux1AeVaeHandle(_ctx, context.FilePath);
            case VaeKind.FluxStyleImageVae when context.Probe.HasTensor("decoder.conv1.weight") && context.Probe.HasTensor("decoder.head.2.weight"):
                throw new InvalidOperationException(
                    "Qwen-Image 2.1 VAE is provided exclusively by the official plugin (plugins/qwen-image). " +
                    "Load plugins via --plugins-dir / PluginHost (Audit H05 Single Source of Truth).");
            case VaeKind.Unknown:
                throw new InvalidDataException(
                    $"Unrecognized VAE checkpoint '{Path.GetFileName(context.FilePath)}' (expected FLUX.2, Wan 2.1, MiniMax Sol/Audio VAE, or Flux-style image VAE).");
            default:
                return new KernelVerifiedVaeHandle(kind, context.FilePath);
        }
    }

    /// <inheritdoc />
    public ITextEncoderHandle LoadTextEncoder(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string cacheKey = BuildCacheKey(filePath);
        if (_textEncoderCache.TryGet(cacheKey, out ITextEncoderHandle cached))
        {
            return cached;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
        ITextEncoderFamilyProvider? provider = _registry.DetectTextEncoder(probe);
        if (provider is null)
        {
            throw new InvalidDataException(
                $"Unrecognized text encoder checkpoint '{Path.GetFileName(filePath)}' (expected Qwen3.5, UMT5-XXL, or Qwen3-VL).");
        }

        return _textEncoderCache.GetOrAdd(cacheKey, _ => provider.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(provider))));
    }

    /// <summary>Materializes the built-in text encoder handle selected by the registry (E-06).</summary>
    internal ITextEncoderHandle CreateTextEncoderHandle(TextEncoderKind kind, ModelFamilyLoadContext context)
    {
        switch (kind)
        {
            case TextEncoderKind.Qwen35:
            {
                ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                    _ctx,
                    context.FilePath,
                    tensorFilter: Qwen35TextEncoderPlan.LanguageModelOnlyFilter);
                return new Qwen35TextEncoderHandle(_ctx, weights, _tokenizer);
            }
            case TextEncoderKind.Umt5:
                return new Umt5TextEncoderHandle(_ctx, context.FilePath);
            case TextEncoderKind.Qwen3Vl when context.Probe.HasTensor("model.embed_tokens.weight") && !context.Probe.HasPrefix("model.visual.") && !context.Probe.HasPrefix("visual."):
                return new Qwen3TextEncoderHandle(_ctx, context.FilePath, _tokenizer);
            case TextEncoderKind.Qwen3Vl when context.Probe.HasTensor("model.embed_tokens.weight") && (context.Probe.HasPrefix("model.visual.") || context.Probe.HasPrefix("visual.")):
                return new Qwen3VlTextEncoderHandle(_ctx, context.FilePath, _tokenizer);
            case TextEncoderKind.Qwen3Vl:
                return new KernelVerifiedTextEncoderHandle(kind, context.FilePath);
            case TextEncoderKind.Unknown:
            default:
                throw new InvalidDataException(
                    $"Unrecognized text encoder checkpoint '{Path.GetFileName(context.FilePath)}' (expected Qwen3.5, UMT5-XXL, or Qwen3-VL).");
        }
    }

    /// <inheritdoc />
    public IAudioEncoderHandle LoadAudioEncoder(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string cacheKey = BuildCacheKey(filePath);
        if (_audioEncoderCache.TryGet(cacheKey, out IAudioEncoderHandle cached))
        {
            return cached;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
        IAudioEncoderFamilyProvider? provider = _registry.DetectAudioEncoder(probe);
        if (provider is null)
        {
            throw new InvalidDataException(
                $"Unrecognized audio encoder checkpoint '{Path.GetFileName(filePath)}' (expected Whisper-Large-V3 or SheetSage2).");
        }

        return _audioEncoderCache.GetOrAdd(cacheKey, _ => provider.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(provider))));
    }

    /// <summary>Materializes the built-in audio encoder handle selected by the registry (E-06).</summary>
    internal IAudioEncoderHandle CreateAudioEncoderHandle(AudioEncoderKind kind, ModelFamilyLoadContext context)
    {
        switch (kind)
        {
            case AudioEncoderKind.Whisper:
                return new WhisperAudioEncoderHandle(_ctx, context.FilePath);
            case AudioEncoderKind.SheetSage2:
                return YuE2HostService.CreateSheetSage2Handle(_ctx, context);
            case AudioEncoderKind.Unknown:
            default:
                throw new InvalidDataException(
                    $"Unrecognized audio encoder checkpoint '{Path.GetFileName(context.FilePath)}' (expected Whisper-Large-V3 or SheetSage2).");
        }
    }

    /// <summary>Materializes the real Oobleck 1D Snake Audio VAE handle for YuE2 checkpoints (Audit P0-03).</summary>
    internal IVaeHandle CreateYuE2VaeHandle(ModelFamilyLoadContext context) =>
        YuE2HostService.CreateAudioVaeHandle(_ctx, context);

    /// <summary>Materializes standalone ACE-Music handles via <see cref="AceMusicHostService"/> (Audit P2-03).</summary>
    internal IModelHandle CreateAceDiffusionHandle(ModelFamilyLoadContext context) =>
        AceMusicHostService.CreateDiffusionHandle(_ctx, context);

    internal ITextEncoderHandle CreateAceTextEncoderHandle(ModelFamilyLoadContext context) =>
        AceMusicHostService.CreateTextEncoderHandle(_ctx, context);

    internal IVaeHandle CreateAceVaeHandle(ModelFamilyLoadContext context) =>
        AceMusicHostService.CreateVaeHandle(_ctx, context);

    /// <inheritdoc />
    public (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, MusicScoreRequest request) => _aceMusic.GenerateScore(clip, request);

    /// <inheritdoc />
    public (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, MusicConditioningRequest request) => _aceMusic.Encode(clip, request);

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle model,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload latent,
        long seed,
        int steps,
        float cfg,
        string samplerName,
        string scheduler,
        float denoise,
        CancellationToken cancellationToken) =>
        _aceMusic.Sample(model, positive, negative, latent, seed, steps, cfg, samplerName, scheduler, denoise, cancellationToken);

    /// <inheritdoc />
    public IModelBundle LoadBundle(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string cacheKey = BuildCacheKey(filePath);
        if (_bundleCache.TryGet(cacheKey, out CompositeModelBundle? cached) && !cached.IsDisposed)
        {
            return cached;
        }

        CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
        var components = new Dictionary<string, object>(StringComparer.Ordinal);
        var owned = new List<IDisposable>();
        try
        {
            if (_registry.DetectDiffusionModel(probe) is { } diffusion)
            {
                IModelHandle handle = diffusion.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(diffusion)));
                components[ModelBundleRoles.DiffusionModel] = handle;
                if (handle is IDisposable d) owned.Add(d);
            }
            if (_registry.DetectTextEncoder(probe) is { } textEncoder)
            {
                ITextEncoderHandle handle = textEncoder.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(textEncoder)));
                components[ModelBundleRoles.TextEncoder] = handle;
                if (handle is IDisposable d) owned.Add(d);
            }
            if (_registry.DetectVae(probe) is { } vae)
            {
                IVaeHandle handle = vae.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(vae)));
                components[ModelBundleRoles.Vae] = handle;
                if (handle is IDisposable d) owned.Add(d);
            }
            if (_registry.DetectAudioEncoder(probe) is { } audioEncoder)
            {
                IAudioEncoderHandle handle = audioEncoder.CreateHandle(new ModelFamilyLoadContext(filePath, probe, ResolveGpuComputeForProvider(audioEncoder)));
                components[ModelBundleRoles.AudioEncoder] = handle;
                if (handle is IDisposable d) owned.Add(d);
            }

            if (components.Count == 0)
            {
                throw new InvalidDataException(
                    $"Composite checkpoint '{Path.GetFileName(filePath)}' contains no recognizable model unit " +
                    "(no diffusion model, text encoder, VAE or audio encoder provider accepted its header).");
            }

            var metadata = new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["file_name"] = probe.FileName,
                ["component_count"] = components.Count,
            };
            if (probe.Metadata is not null)
            {
                foreach ((string key, string value) in probe.Metadata)
                {
                    metadata[$"header.{key}"] = value;
                }
            }

            var bundle = new CompositeModelBundle(
                ModelFamilyDetector.ComputeFileFingerprint(filePath), components, metadata, owned);
            _bundleCache.Set(cacheKey, bundle);
            return bundle;
        }
        catch
        {
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
            throw;
        }
    }

    /// <summary>Bundle returned by <see cref="LoadBundle"/> owning all component handles for a composite checkpoint.</summary>
    private sealed class CompositeModelBundle(
        string fingerprint,
        Dictionary<string, object> components,
        Dictionary<string, object?> metadata,
        List<IDisposable> owned) : IModelBundle
    {
        private bool _disposed;

        public bool IsDisposed => _disposed;
        public string Fingerprint => fingerprint;
        public IReadOnlyDictionary<string, object> Components => components;
        public IReadOnlyDictionary<string, object?> Metadata => metadata;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
            owned.Clear();
        }
    }

    /// <inheritdoc />
    public IModelHandle ApplyLora(IModelHandle baseModel, string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(baseModel);
        ArgumentException.ThrowIfNullOrWhiteSpace(loraPath);

        // Preserve configured modifier wrappers around the patched base handle.
        if (baseModel is ConfiguredModelHandle configured)
        {
            IModelHandle innerPatched = ApplyLora(configured.Inner, loraPath, strength);
            return new ConfiguredModelHandle(innerPatched, configured.ModifierTag, configured.Parameters);
        }

        if (MathF.Abs(strength) < 1e-6f)
        {
            return baseModel;
        }

        if (baseModel is KernelVerifiedModelHandle kv)
        {
            throw new NotSupportedException(
                $"LoRA overlay is not supported for kernel-verified family '{kv.FamilyId}' ({kv.ArchitectureId}) in this build.");
        }

        // Audit D05 & D08: polymorphic LoRA dispatch via public ILoraCapableModelHandle (supports third-party
        // plugin models cleanly and rejects models without genuine LoRA support instead of silently ignoring it!).
        if (baseModel is ILoraCapableModelHandle loraCapable)
        {
            return loraCapable.ApplyLora(loraPath, strength);
        }

        if (baseModel is not MossImageDitModelHandle ditHandle)
        {
            throw new NotSupportedException(
                $"Model handle '{baseModel.ArchitectureId}' ({baseModel.GetType().Name}) does not implement ILoraCapableModelHandle; " +
                "silent LoRA drop is prohibited (AGENTS.md C-18, Audit D05/D08).");
        }

        string cacheKey = $"{ditHandle.Fingerprint}|{Path.GetFullPath(loraPath)}|{strength:F4}";
        LoraOverlayEntry entry = _loraCache.GetOrAdd(cacheKey, _ =>
        {
            WeightPatch patch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
            MossImageDitModelHandle patched = ditHandle.WithLoraPatch(patch);
            return new LoraOverlayEntry(patch, patched);
        });
        return entry.Handle;
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle model,
        ConditioningPayload positive,
        ConditioningPayload negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        float shift,
        CancellationToken cancellationToken,
        float denoise = 1.0f,
        string? uncondSkipLayers = "22")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(model);

        // Audit D01, D05, P2-03: polymorphic dispatch via public ISampleableModelHandle (works for built-in AND third-party plugin models!).
        IModelHandle effectiveModel = UnwrapModel(model);
        if (effectiveModel is ISampleableModelHandle sampleable)
        {
            var opts = new SamplerOptions(Shift: shift, Denoise: denoise, UncondSkipLayers: uncondSkipLayers);
            return sampleable.Sample(model, positive, negative, initialLatent, seed, steps, cfgScale, opts, cancellationToken);
        }
        if (effectiveModel is KernelVerifiedModelHandle kv)
        {
            throw new NotSupportedException(kv.BuildUnsupportedSamplingMessage());
        }
        if (effectiveModel is not MossImageDitModelHandle ditHandle)
        {
            throw new InvalidOperationException($"Unsupported diffusion model handle type: {model.GetType().Name}");
        }
        if (denoise <= 0.0f || denoise > 1.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(denoise), "Denoise must be in (0, 1].");
        }
        if (TryGetModifierFloat(model, "sampling_shift", out float modifierShift) && modifierShift > 0f)
        {
            shift = modifierShift;
        }

        // Deterministic Box-Muller Gaussian initial noise on CPU (AGENTS.md V-15, N-03)
        float[] noise = GenerateGaussianNoise(initialLatent.Data.Length, seed);
        var schedule = new FlowMatchingSd3Schedule(shift);
        float[] sigmas = schedule.ComputeSigmas(steps);

        int startStep = denoise >= 0.9999f ? 0 : Math.Clamp((int)MathF.Floor((1.0f - denoise) * steps), 0, steps - 1);
        float[] startLatent;
        if (startStep == 0 && denoise >= 0.9999f)
        {
            startLatent = noise;
        }
        else
        {
            // Flow-Matching Img2Img forward noising: x_t = (1 - sigma) * x_0 + sigma * noise (V-09)
            float s0 = sigmas[startStep];
            float oneMinusS0 = 1.0f - s0;
            startLatent = new float[noise.Length];
            for (int j = 0; j < noise.Length; j++)
            {
                startLatent[j] = oneMinusS0 * initialLatent.Data[j] + s0 * noise[j];
            }
        }

        int h = initialLatent.Height;
        int w = initialLatent.Width;
        long elemCount = startLatent.Length;
        bool useCfg = MathF.Abs(cfgScale - 1.0f) >= 1e-6f;

        MossImageDitPlan condPlan = ditHandle.GetOrCompilePlan(h, w, positive.SequenceLength, skipLayers: null);
        float[] ropePos = MossImageEmbeddings.BuildRope4DTable(h, w, positive.SequenceLength, headDim: 128);
        condPlan.SetStaticInputs(positive.HiddenStatesBf16, ropePos);

        MossImageDitPlan? uncondPlan = null;
        if (useCfg)
        {
            HashSet<int>? skipSet = ParseSkipLayers(uncondSkipLayers);
            uncondPlan = ditHandle.GetOrCompilePlan(h, w, negative.SequenceLength, skipLayers: skipSet);
            float[] ropeNeg = positive.SequenceLength == negative.SequenceLength
                ? ropePos
                : MossImageEmbeddings.BuildRope4DTable(h, w, negative.SequenceLength, headDim: 128);
            uncondPlan.SetStaticInputs(negative.HiddenStatesBf16, ropeNeg);
        }

        // Pure-GPU hot-path Euler+CFG sampling loop: zero per-step D2H/H2D latent round-trips, zero per-step sync (C-09)
        MxStatus st = MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, (ulong)elemCount * sizeof(float), out IntPtr dLatentF32);
        if (st != MxStatus.Ok)
        {
            throw new InvalidOperationException($"Failed to allocate GPU sampling latent buffer: {st}");
        }

        try
        {
            st = MxNativeMethods.CopySpanH2DAsync<float>(_ctx, dLatentF32, startLatent);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"H2D initial noise failed: {st}");

            for (int i = startStep; i < sigmas.Length - 1; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float sigma = sigmas[i];
                float dt = sigmas[i + 1] - sigma;
                float t = sigma * 1000.0f;

                st = MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, condPlan.LatentInDeviceBuffer, elemCount);
                if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerF32ToBf16(cond) failed: {st}");
                condPlan.RunStepOnDevice(t);

                if (useCfg && uncondPlan is not null)
                {
                    st = MxNativeMethods.SamplerF32ToBf16(_ctx, dLatentF32, uncondPlan.LatentInDeviceBuffer, elemCount);
                    if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerF32ToBf16(uncond) failed: {st}");
                    uncondPlan.RunStepOnDevice(t);
                    st = MxNativeMethods.SamplerEulerStep(
                        _ctx, dLatentF32, condPlan.LatentOutDeviceBuffer, uncondPlan.LatentOutDeviceBuffer, cfgScale, dt, elemCount);
                }
                else
                {
                    st = MxNativeMethods.SamplerEulerStep(
                        _ctx, dLatentF32, condPlan.LatentOutDeviceBuffer, IntPtr.Zero, 1.0f, dt, elemCount);
                }
                if (st != MxStatus.Ok) throw new InvalidOperationException($"SamplerEulerStep failed: {st}");
            }

            float[] denoised = new float[elemCount];
            st = MxNativeMethods.CopySpanD2HAsync<float>(_ctx, denoised, dLatentF32);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"D2H denoised latent failed: {st}");
            st = MxNativeMethods.ContextSync(_ctx);
            if (st != MxStatus.Ok) throw new InvalidOperationException($"ContextSync after sampling failed: {st}");

            return initialLatent with { Data = denoised };
        }
        finally
        {
            _ = MxNativeMethods.BufFree(_ctx, dLatentF32);
        }
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle model,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        // Preserve full SamplerOptions (including OnStepProgress, SamplerName, Scheduler, Extra) for plugin/sampleable models!
        IModelHandle effectiveModel = UnwrapModel(model);
        if (effectiveModel is ISampleableModelHandle sampleable)
        {
            return sampleable.Sample(model, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);
        }
        if (!options.IsDefaultEulerSimple)
        {
            throw new NotSupportedException(
                $"Sampler '{options.SamplerName}' with scheduler '{options.Scheduler}' is not supported by the built-in diffusion sampler. " +
                "Supported: sampler 'euler' with scheduler 'simple'.");
        }
        if (negative is null)
        {
            throw new ArgumentNullException(nameof(negative), "Negative conditioning is required for CFG sampling.");
        }
        return Sample(
            model,
            positive,
            negative,
            initialLatent,
            seed,
            steps,
            cfgScale,
            options.Shift,
            cancellationToken,
            options.Denoise,
            options.UncondSkipLayers);
    }

    internal static IModelHandle UnwrapModel(IModelHandle model)
    {
        IModelHandle cur = model;
        int guard = 0;
        while (cur is ConfiguredModelHandle cfg && guard++ < 16)
        {
            cur = cfg.Inner;
        }
        return cur;
    }

    internal static bool TryGetModifierFloat(IModelHandle model, string key, out float value)
    {
        IModelHandle cur = model;
        int guard = 0;
        while (cur is ConfiguredModelHandle cfg && guard++ < 16)
        {
            if (cfg.Parameters.TryGetValue(key, out object? raw))
            {
                switch (raw)
                {
                    case float f: value = f; return true;
                    case double d: value = (float)d; return true;
                    case int i: value = i; return true;
                }
            }
            cur = cfg.Inner;
        }
        value = 0f;
        return false;
    }

    internal static bool TryGetModifierString(IModelHandle model, string key, out string? value)
    {
        IModelHandle cur = model;
        int guard = 0;
        while (cur is ConfiguredModelHandle cfg && guard++ < 16)
        {
            if (cfg.Parameters.TryGetValue(key, out object? raw) && raw is string s && !string.IsNullOrWhiteSpace(s))
            {
                value = s;
                return true;
            }
            cur = cfg.Inner;
        }
        value = null;
        return false;
    }

    internal static bool TryGetModifierObject(IModelHandle model, string key, out object? value)
    {
        IModelHandle cur = model;
        int guard = 0;
        while (cur is ConfiguredModelHandle cfg && guard++ < 16)
        {
            if (cfg.Parameters.TryGetValue(key, out object? raw) && raw is not null)
            {
                value = raw;
                return true;
            }
            cur = cfg.Inner;
        }
        value = null;
        return false;
    }

    internal static LatentPayload AdaptEmptyLatentIfNeeded(
        LatentPayload initialLatent,
        int targetChannels,
        int targetDownsample,
        string targetFamily)
    {
        if (initialLatent.Format.Channels == targetChannels) return initialLatent;
        // Auto-adapt generic empty latents produced by ComfyUI EmptyLatentImage (core.empty_latent)
        if (!string.Equals(initialLatent.Format.ModelFamilyId, "moss_image_r4", StringComparison.Ordinal))
            return initialLatent;
        bool allZero = true;
        foreach (float v in initialLatent.Data)
        {
            if (v != 0.0f) { allZero = false; break; }
        }
        if (!allZero) return initialLatent;

        int imgH = initialLatent.Height * Math.Max(1, initialLatent.Format.SpatialDownsampleFactor);
        int imgW = initialLatent.Width * Math.Max(1, initialLatent.Format.SpatialDownsampleFactor);
        int latH = Math.Max(2, imgH / targetDownsample);
        int latW = Math.Max(2, imgW / targetDownsample);
        var fmt = new LatentFormatInfo(targetFamily, targetChannels, targetDownsample, HasTemporalDimension: false);
        return new LatentPayload(fmt, initialLatent.BatchSize, latH, latW, new float[initialLatent.BatchSize * targetChannels * latH * latW]);
    }

    private static float[] GenerateGaussianNoise(int count, long seed)
    {
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] result = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            result[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count)
            {
                result[i + 1] = (float)(r * Math.Sin(theta));
            }
        }
        return result;
    }

    /// <summary>Parses a comma-separated layer index list (e.g. <c>"20,21,22"</c>) into a set (Audit P1-05).</summary>
    public static HashSet<int>? ParseSkipLayers(string? spec)
    {
        if (string.IsNullOrWhiteSpace(spec)) return null;
        HashSet<int>? set = null;
        foreach (string part in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (int.TryParse(part, out int idx) && idx >= 0)
            {
                set ??= new HashSet<int>();
                set.Add(idx);
            }
        }
        return set;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _aceMusic.Dispose();
        _loraCache.Dispose();
        _bundleCache.Dispose();
        _diffusionCache.Dispose();
        _vaeCache.Dispose();
        _textEncoderCache.Dispose();
        _audioEncoderCache.Dispose();
        _ownedAutoPluginHost?.Dispose();
    }

    private sealed class MossImageDitModelHandle : IModelHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly bool _ownsWeights;
        private readonly WeightPatch? _loraPatch;
        // Audit P0-01: bounded LRU PlanCache (capacity=2: cond + uncond) with Dispose() eviction to prevent OOM
        private readonly BoundedLruCache<(int H, int W, int TextLen, string SkipKey), MossImageDitPlan> _planCache = new(capacity: 2);

        public string ArchitectureId => "moss_image_dit_42l";
        public string Fingerprint => _loraPatch is null
            ? _weights.ModelFingerprint
            : $"{_weights.ModelFingerprint}+lora:{_loraPatch.PatchFingerprint}";

        public MossImageDitModelHandle(MxContextHandle ctx, ResidentWeightStore weights, WeightPatch? loraPatch = null, bool ownsWeights = true)
        {
            _ctx = ctx;
            _weights = weights;
            _loraPatch = loraPatch;
            _ownsWeights = ownsWeights;
        }

        public MossImageDitModelHandle WithLoraPatch(WeightPatch patch) =>
            new(_ctx, _weights, patch, ownsWeights: false);

        public MossImageDitPlan GetOrCompilePlan(int h, int w, int textLen, HashSet<int>? skipLayers)
        {
            string skipKey = skipLayers is { Count: > 0 }
                ? string.Join(',', skipLayers.OrderBy(static x => x))
                : string.Empty;
            var key = (h, w, textLen, skipKey);
            return _planCache.GetOrAdd(key, _ => MossImageDitPlan.Compile(
                _ctx,
                _weights,
                latentHeight: h,
                latentWidth: w,
                textLength: textLen,
                skipLayers: skipLayers,
                enableCudaGraph: true,
                loraPatch: _loraPatch));
        }

        public void Dispose()
        {
            _planCache.Dispose();
            if (_ownsWeights)
            {
                _weights.Dispose();
            }
        }
    }

    private sealed class Flux2VaeModelHandle : IVaeHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BoundedLruCache<(int H, int W), Flux2VaeDecoderPlan> _decCache = new(capacity: 2);
        private readonly BoundedLruCache<(int H, int W), Flux2VaeEncoderPlan> _encCache = new(capacity: 2);

        public string Fingerprint => _weights.ModelFingerprint;

        public Flux2VaeModelHandle(MxContextHandle ctx, ResidentWeightStore weights)
        {
            _ctx = ctx;
            _weights = weights;
        }

        public ImagePayload Decode(LatentPayload latent)
        {
            var key = (latent.Height, latent.Width);
            Flux2VaeDecoderPlan plan = _decCache.GetOrAdd(key, k =>
                Flux2VaeDecoderPlan.Compile(_ctx, _weights, k.H, k.W, enableCudaGraph: true));

            float[] imgNhwc = plan.Decode(latent.Data);
            return new ImagePayload(latent.BatchSize, plan.ImageHeight, plan.ImageWidth, imgNhwc);
        }

        public LatentPayload Encode(ImagePayload image)
        {
            var key = (image.Height, image.Width);
            Flux2VaeEncoderPlan plan = _encCache.GetOrAdd(key, k =>
                Flux2VaeEncoderPlan.Compile(_ctx, _weights, k.H, k.W, enableCudaGraph: true));

            float[] latent = plan.Encode(image.DataNhwc);
            var format = new LatentFormatInfo("moss_image_r4", 128, 16, HasTemporalDimension: false);
            return new LatentPayload(format, image.BatchSize, plan.LatentHeight, plan.LatentWidth, latent);
        }

        public void Dispose()
        {
            _decCache.Dispose();
            _encCache.Dispose();
            _weights.Dispose();
        }
    }

    private sealed class Qwen35TextEncoderHandle : ITextEncoderHandle, IDisposable
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _weights;
        private readonly BpeTokenizer? _tokenizer;
        // Audit P0-01: bucketed token length + bounded LRU cache prevents OOM on repeated varied prompts
        private readonly BoundedLruCache<int, Qwen35TextEncoderPlan> _planCache = new(capacity: 2);

        public string Fingerprint => _weights.ModelFingerprint;

        public Qwen35TextEncoderHandle(MxContextHandle ctx, ResidentWeightStore weights, BpeTokenizer? tokenizer)
        {
            _ctx = ctx;
            _weights = weights;
            _tokenizer = tokenizer;
        }

        public ConditioningPayload Encode(string prompt)
        {
            string formatted = MossImagePromptFormatter.FormatPrompt(prompt);
            int[] rawIds;
            if (_tokenizer is not null)
            {
                rawIds = _tokenizer.Encode(formatted, maxLength: MossImagePromptFormatter.MaxTokenLength);
            }
            else
            {
                // Deterministic UTF-8 byte fallback when no external tokenizer.json is supplied
                byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(formatted);
                int len = Math.Clamp(utf8.Length, 1, MossImagePromptFormatter.MaxTokenLength);
                rawIds = new int[len];
                for (int i = 0; i < len; i++) rawIds[i] = utf8[i] + 100;
            }

            int actualLen = rawIds.Length;
            int bucketLen = TokenLengthBucketer.Bucketize(actualLen);
            int[] paddedIds = new int[bucketLen];
            Array.Copy(rawIds, paddedIds, actualLen);

            Qwen35TextEncoderPlan plan = _planCache.GetOrAdd(bucketLen, len =>
                Qwen35TextEncoderPlan.Compile(_ctx, _weights, len, enableCudaGraph: true));

            ushort[] hiddenBf16 = new ushort[bucketLen * Qwen35TextEncoderPlan.HiddenDim];
            plan.Encode(paddedIds, hiddenBf16);
            byte[] mask = new byte[bucketLen];
            for (int i = 0; i < actualLen; i++) mask[i] = 1;

            return new ConditioningPayload(bucketLen, Qwen35TextEncoderPlan.HiddenDim, hiddenBf16, mask);
        }

        public void Dispose()
        {
            _planCache.Dispose();
            _weights.Dispose();
        }
    }
}
