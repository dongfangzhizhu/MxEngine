namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Kind of loadable model unit addressed by a model family provider (AGENTS.md A-38, A-40).
/// Each unit keeps its own handle, Plan and lifecycle; nodes compose them.
/// </summary>
public enum ModelComponentKind
{
    /// <summary>Diffusion / flow transformer (DiT).</summary>
    DiffusionModel = 0,
    /// <summary>Variational autoencoder (image or audio).</summary>
    Vae = 1,
    /// <summary>Text / lyric / prompt encoder.</summary>
    TextEncoder = 2,
    /// <summary>Audio encoder (e.g. Whisper, SheetSage2).</summary>
    AudioEncoder = 3,
}

/// <summary>
/// Read-only, header-derived view of a checkpoint handed to <see cref="IModelFamilyProvider.TryDetect"/> (E-06).
/// Hosts build it from safetensors/GGUF metadata without loading tensor payloads, so plugins can classify new
/// architectures without linking against <c>MxEngine.Formats</c> (AGENTS.md A-35).
/// </summary>
public sealed record CheckpointProbe(
    string FilePath,
    string FileName,
    IReadOnlyCollection<string> TensorNames,
    IReadOnlyDictionary<string, string>? Metadata = null)
{
    /// <summary>Gets whether the checkpoint header could be parsed (false for unreadable/opaque files).</summary>
    public bool HasTensorNames => TensorNames.Count > 0;

    /// <summary>Returns whether the checkpoint contains a tensor with the exact name.</summary>
    public bool HasTensor(string name) => TensorNames.Contains(name);

    /// <summary>Returns whether any tensor name starts with <paramref name="prefix"/>.</summary>
    public bool HasPrefix(string prefix) => TensorNames.Any(k => k.StartsWith(prefix, StringComparison.Ordinal));
}

/// <summary>
/// Inputs available when a provider materializes a handle for a detected checkpoint (E-06, Audit D01).
/// Carries <see cref="GpuCompute"/> so third-party plugins can load checkpoints, allocate GPU buffers,
/// compile CUDA Graph Plans, and launch PTX/custom ops without referencing host internals.
/// </summary>
public sealed record ModelFamilyLoadContext(
    string FilePath,
    CheckpointProbe Probe,
    IGpuComputeService? GpuCompute = null);

/// <summary>
/// Public sampling contract implemented by any diffusion model handle (built-in OR third-party plugin)
/// so <c>KSamplerNode</c> and host samplers dispatch polymorphically without hardcoded built-in type checks (Audit D01, D05).
/// </summary>
public interface ISampleableModelHandle : IModelHandle
{
    /// <summary>Runs diffusion denoising and returns the sampled latent payload.</summary>
    LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken);
}

/// <summary>
/// Public LoRA capability contract implemented by any diffusion model handle (built-in OR third-party plugin)
/// that genuinely supports LoRA weight overlays (Audit D05, D08).
/// Models that do NOT implement this interface explicitly fail with <see cref="NotSupportedException"/> instead of silently ignoring LoRA.
/// </summary>
public interface ILoraCapableModelHandle : IModelHandle
{
    /// <summary>Returns a new immutable model handle with the specified LoRA checkpoint applied at <paramref name="strength"/>.</summary>
    IModelHandle ApplyLora(string loraPath, float strength);
}

/// <summary>
/// Base contract for all model family providers registered in <see cref="ModelFamilyRegistry"/> (AGENTS.md A-38, A-39).
/// Providers replace compile-time <c>if (family == ...)</c> dispatch: the registry selects the highest-priority provider
/// whose <see cref="TryDetect"/> accepts the checkpoint probe.
/// </summary>
public interface IModelFamilyProvider
{
    /// <summary>Gets the stable family identifier (e.g. <c>moss_image</c>).</summary>
    string FamilyId { get; }

    /// <summary>Gets the architecture identifier reported by created handles.</summary>
    string ArchitectureId { get; }

    /// <summary>Gets whether this family runs end-to-end workflows in the current build (honest maturity reporting).</summary>
    bool EndToEndExecutable => false;

    /// <summary>Gets a human-readable maturity note surfaced in diagnostics and API responses.</summary>
    string StatusNote => string.Empty;

    /// <summary>Gets the detection priority; higher values are consulted first. Ties keep registration order.</summary>
    int DetectionPriority => 0;

    /// <summary>Returns whether this provider recognizes the checkpoint described by <paramref name="probe"/>.</summary>
    bool TryDetect(CheckpointProbe probe);
}

/// <summary>Provider for diffusion transformer checkpoints (AGENTS.md A-38, A-40).</summary>
public interface IDiffusionModelFamilyProvider : IModelFamilyProvider
{
    /// <summary>Creates an opaque diffusion model handle for a checkpoint accepted by <see cref="IModelFamilyProvider.TryDetect"/>.</summary>
    IModelHandle CreateHandle(ModelFamilyLoadContext context);
}

/// <summary>Provider for VAE checkpoints (image or audio, AGENTS.md A-40).</summary>
public interface IVaeFamilyProvider : IModelFamilyProvider
{
    /// <summary>Creates an opaque VAE handle for a checkpoint accepted by <see cref="IModelFamilyProvider.TryDetect"/>.</summary>
    IVaeHandle CreateHandle(ModelFamilyLoadContext context);
}

/// <summary>Provider for text encoder checkpoints (AGENTS.md A-40).</summary>
public interface ITextEncoderFamilyProvider : IModelFamilyProvider
{
    /// <summary>Creates an opaque text encoder handle for a checkpoint accepted by <see cref="IModelFamilyProvider.TryDetect"/>.</summary>
    ITextEncoderHandle CreateHandle(ModelFamilyLoadContext context);
}

/// <summary>Provider for audio encoder checkpoints (AGENTS.md A-40).</summary>
public interface IAudioEncoderFamilyProvider : IModelFamilyProvider
{
    /// <summary>Creates an opaque audio encoder handle for a checkpoint accepted by <see cref="IModelFamilyProvider.TryDetect"/>.</summary>
    IAudioEncoderHandle CreateHandle(ModelFamilyLoadContext context);
}

/// <summary>Discovery view over one registered provider, including the component bucket it was registered in.</summary>
public sealed record ModelFamilyProviderInfo(
    string FamilyId,
    string ArchitectureId,
    ModelComponentKind ComponentKind,
    bool EndToEndExecutable,
    string StatusNote,
    IModelFamilyProvider Provider);

/// <summary>
/// Extensible registry of model family providers (E-06). Built-in families are registered as defaults by the host;
/// plugins append new families through <c>IPluginContext.RegisterModelFamily</c> without touching core dispatch code.
/// </summary>
public sealed class ModelFamilyRegistry
{
    private readonly List<IDiffusionModelFamilyProvider> _diffusion = [];
    private readonly List<IVaeFamilyProvider> _vae = [];
    private readonly List<ITextEncoderFamilyProvider> _textEncoder = [];
    private readonly List<IAudioEncoderFamilyProvider> _audioEncoder = [];

    /// <summary>Registers a diffusion model family provider.</summary>
    public void Register(IDiffusionModelFamilyProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        EnsureUnique(_diffusion, provider, ModelComponentKind.DiffusionModel);
        _diffusion.Add(provider);
    }

    /// <summary>Registers a VAE family provider.</summary>
    public void Register(IVaeFamilyProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        EnsureUnique(_vae, provider, ModelComponentKind.Vae);
        _vae.Add(provider);
    }

    /// <summary>Registers a text encoder family provider.</summary>
    public void Register(ITextEncoderFamilyProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        EnsureUnique(_textEncoder, provider, ModelComponentKind.TextEncoder);
        _textEncoder.Add(provider);
    }

    /// <summary>Registers an audio encoder family provider.</summary>
    public void Register(IAudioEncoderFamilyProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        EnsureUnique(_audioEncoder, provider, ModelComponentKind.AudioEncoder);
        _audioEncoder.Add(provider);
    }

    /// <summary>Registers every provider exposed by <paramref name="providers"/> in order.</summary>
    public void RegisterRange(IEnumerable<IModelFamilyProvider> providers)
    {
        ArgumentNullException.ThrowIfNull(providers);
        foreach (IModelFamilyProvider provider in providers)
        {
            switch (provider)
            {
                case IDiffusionModelFamilyProvider diffusion: Register(diffusion); break;
                case IVaeFamilyProvider vae: Register(vae); break;
                case ITextEncoderFamilyProvider textEncoder: Register(textEncoder); break;
                case IAudioEncoderFamilyProvider audioEncoder: Register(audioEncoder); break;
                default:
                    throw new InvalidDataException(
                        $"Model family provider '{provider.GetType().FullName}' does not implement a typed provider interface.");
            }
        }
    }

    /// <summary>Detects the diffusion model provider for <paramref name="probe"/>, optionally disambiguated by <paramref name="preferredFamilyId"/>.</summary>
    public IDiffusionModelFamilyProvider? DetectDiffusionModel(CheckpointProbe probe, string? preferredFamilyId = null) =>
        Select(_diffusion, probe, preferredFamilyId);

    /// <summary>Detects the VAE provider for <paramref name="probe"/>, optionally disambiguated by <paramref name="preferredFamilyId"/>.</summary>
    public IVaeFamilyProvider? DetectVae(CheckpointProbe probe, string? preferredFamilyId = null) =>
        Select(_vae, probe, preferredFamilyId);

    /// <summary>Detects the text encoder provider for <paramref name="probe"/>, optionally disambiguated by <paramref name="preferredFamilyId"/>.</summary>
    public ITextEncoderFamilyProvider? DetectTextEncoder(CheckpointProbe probe, string? preferredFamilyId = null) =>
        Select(_textEncoder, probe, preferredFamilyId);

    /// <summary>Detects the audio encoder provider for <paramref name="probe"/>, optionally disambiguated by <paramref name="preferredFamilyId"/>.</summary>
    public IAudioEncoderFamilyProvider? DetectAudioEncoder(CheckpointProbe probe, string? preferredFamilyId = null) =>
        Select(_audioEncoder, probe, preferredFamilyId);

    /// <summary>Gets all registered providers with their component bucket, in registration order.</summary>
    public IReadOnlyList<ModelFamilyProviderInfo> Providers
    {
        get
        {
            var list = new List<ModelFamilyProviderInfo>(
                _diffusion.Count + _vae.Count + _textEncoder.Count + _audioEncoder.Count);
            foreach (IDiffusionModelFamilyProvider p in _diffusion)
            {
                list.Add(Info(p, ModelComponentKind.DiffusionModel));
            }
            foreach (IVaeFamilyProvider p in _vae)
            {
                list.Add(Info(p, ModelComponentKind.Vae));
            }
            foreach (ITextEncoderFamilyProvider p in _textEncoder)
            {
                list.Add(Info(p, ModelComponentKind.TextEncoder));
            }
            foreach (IAudioEncoderFamilyProvider p in _audioEncoder)
            {
                list.Add(Info(p, ModelComponentKind.AudioEncoder));
            }
            return list;
        }
    }

    /// <summary>Finds the first registered provider matching <paramref name="familyId"/> and component kind.</summary>
    public ModelFamilyProviderInfo? Find(string familyId, ModelComponentKind kind)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(familyId);
        foreach (ModelFamilyProviderInfo info in Providers)
        {
            if (info.ComponentKind == kind && string.Equals(info.FamilyId, familyId, StringComparison.Ordinal))
            {
                return info;
            }
        }
        return null;
    }

    private static ModelFamilyProviderInfo Info(IModelFamilyProvider provider, ModelComponentKind kind) =>
        new(provider.FamilyId, provider.ArchitectureId, kind, provider.EndToEndExecutable, provider.StatusNote, provider);

    private static void EnsureUnique<T>(List<T> existing, T candidate, ModelComponentKind kind)
        where T : class, IModelFamilyProvider
    {
        foreach (T item in existing)
        {
            if (string.Equals(item.FamilyId, candidate.FamilyId, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    $"Duplicate model family provider for kind '{kind}' and familyId '{candidate.FamilyId}'.");
            }
        }
    }

    private static T? Select<T>(List<T> providers, CheckpointProbe probe, string? preferredFamilyId = null)
        where T : class, IModelFamilyProvider
    {
        ArgumentNullException.ThrowIfNull(probe);
        if (!string.IsNullOrWhiteSpace(preferredFamilyId))
        {
            foreach (T provider in providers)
            {
                if (string.Equals(provider.FamilyId, preferredFamilyId, StringComparison.Ordinal))
                {
                    return provider;
                }
            }
            throw new KeyNotFoundException($"Preferred model family provider '{preferredFamilyId}' is not registered.");
        }

        List<T>? bestMatches = null;
        int bestPriority = int.MinValue;
        foreach (T provider in providers)
        {
            int priority = provider.DetectionPriority;
            if (bestMatches is not null && priority < bestPriority) continue;
            if (!provider.TryDetect(probe)) continue;

            if (bestMatches is null || priority > bestPriority)
            {
                bestPriority = priority;
                bestMatches = [provider];
            }
            else
            {
                bestMatches.Add(provider);
            }
        }

        if (bestMatches is null || bestMatches.Count == 0) return null;
        if (bestMatches.Count > 1)
        {
            // P2-5: Never silently pick by registration order when multiple providers match at equal priority!
            string ids = string.Join(", ", bestMatches.Select(static m => m.FamilyId).OrderBy(static s => s, StringComparer.Ordinal));
            throw new InvalidOperationException(
                $"Ambiguous checkpoint '{probe.FileName}': multiple providers matched at priority {bestPriority} ([{ids}]). " +
                "Specify an explicit family/provider ID or use a model-specific loader node.");
        }
        return bestMatches[0];
    }
}

/// <summary>Well-known component role keys used by <see cref="IModelBundle.Components"/> (E-07).</summary>
public static class ModelBundleRoles
{
    /// <summary>Diffusion transformer component (<see cref="IModelHandle"/>).</summary>
    public const string DiffusionModel = "diffusion_model";
    /// <summary>Text encoder component (<see cref="ITextEncoderHandle"/>).</summary>
    public const string TextEncoder = "text_encoder";
    /// <summary>VAE component (<see cref="IVaeHandle"/>).</summary>
    public const string Vae = "vae";
    /// <summary>Audio encoder component (<see cref="IAudioEncoderHandle"/>).</summary>
    public const string AudioEncoder = "audio_encoder";
}

/// <summary>
/// Group of independently usable handles loaded from a single composite checkpoint file (E-07, AGENTS.md A-40).
/// The bundle owns disposal of all components; components remain individually addressable by role key.
/// </summary>
public interface IModelBundle : IDisposable
{
    /// <summary>Gets the content-addressed fingerprint of the underlying checkpoint file.</summary>
    string Fingerprint { get; }

    /// <summary>Gets component handles keyed by role (see <see cref="ModelBundleRoles"/>) or provider-defined names.</summary>
    IReadOnlyDictionary<string, object> Components { get; }

    /// <summary>Gets non-tensor metadata extracted from the checkpoint (e.g. embedded tokenizer descriptors).</summary>
    IReadOnlyDictionary<string, object?> Metadata { get; }
}

/// <summary>
/// Host-provided loader that splits one composite checkpoint (e.g. DiT + text encoders + VAE + embedded tokenizers)
/// into independent handles without violating AGENTS.md A-40 (E-07).
/// </summary>
public interface ICompositeCheckpointLoader
{
    /// <summary>Returns whether this loader can split the checkpoint described by <paramref name="probe"/>.</summary>
    bool CanLoad(CheckpointProbe probe);

    /// <summary>Loads the composite checkpoint and returns a bundle owning all component handles.</summary>
    IModelBundle LoadBundle(string filePath);
}

/// <summary>
/// Generic tensor payload for multi-tensor conditioning, latent extensions and plugin-produced features (E-08).
/// Only one of <see cref="FloatData"/>, <see cref="Bf16Data"/> or <see cref="RawData"/> is populated.
/// </summary>
public sealed record TensorPayload(
    string DType,
    IReadOnlyList<int> Shape,
    IReadOnlyList<int> Strides,
    float[]? FloatData = null,
    ushort[]? Bf16Data = null,
    byte[]? RawData = null,
    IReadOnlyDictionary<string, object?>? Metadata = null)
{
    /// <summary>Gets the total element count implied by <see cref="Shape"/>.</summary>
    public long ElementCount
    {
        get
        {
            long total = 1;
            foreach (int dim in Shape) total *= dim;
            return total;
        }
    }
}
