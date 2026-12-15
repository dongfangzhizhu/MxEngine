namespace MxEngine.Nodes.Sdk;

/// <summary>Built-in node port type identifiers (AGENTS.md A-48).</summary>
public static class PortTypes
{
    /// <summary>NHWC float [0,1] sRGB image tensor (A-15).</summary>
    public const string Image = "IMAGE";
    /// <summary>Latent tensor carrying <see cref="LatentFormatInfo"/> metadata (A-16).</summary>
    public const string Latent = "LATENT";
    /// <summary>2D mask tensor.</summary>
    public const string Mask = "MASK";
    /// <summary>Text/layout conditioning tensor.</summary>
    public const string Conditioning = "CONDITIONING";
    /// <summary>Diffusion/DiT model handle.</summary>
    public const string Model = "MODEL";
    /// <summary>Text encoder handle.</summary>
    public const string TextEncoder = "TEXT_ENCODER";
    /// <summary>VAE encoder/decoder handle.</summary>
    public const string Vae = "VAE";
    /// <summary>UTF-8 string value (<c>STRING</c>).</summary>
    public const string Text = "STRING";
    /// <summary>64-bit integer value (<c>INT</c>).</summary>
    public const string WholeNumber = "INT";
    /// <summary>32-bit floating-point value (<c>FLOAT</c>).</summary>
    public const string Number = "FLOAT";
    /// <summary>Boolean value (<c>BOOL</c>).</summary>
    public const string Boolean = "BOOL";
    /// <summary>Structured bounding boxes for layout guidance.</summary>
    public const string BBoxes = "BBOXES";
    /// <summary>Interleaved FP32 PCM audio waveform payload.</summary>
    public const string Audio = "AUDIO";
    /// <summary>Audio encoder handle (e.g. Whisper-Large-V3).</summary>
    public const string AudioEncoder = "AUDIO_ENCODER";
    /// <summary>Encoded audio conditioning features.</summary>
    public const string AudioCond = "AUDIO_COND";
    /// <summary>Multi-frame video (+ optional audio) payload.</summary>
    public const string Video = "VIDEO";
    /// <summary>Sigma schedule array for multi-stage sampling.</summary>
    public const string Sigmas = "SIGMAS";
}

/// <summary>Centralized extensible port type compatibility registry (AGENTS.md A-48).</summary>
public sealed class PortTypeRegistry
{
    private readonly HashSet<string> _registered = new(StringComparer.Ordinal)
    {
        PortTypes.Image, PortTypes.Latent, PortTypes.Mask, PortTypes.Conditioning,
        PortTypes.Model, PortTypes.TextEncoder, PortTypes.Vae,
        PortTypes.Text, PortTypes.WholeNumber, PortTypes.Number, PortTypes.Boolean, PortTypes.BBoxes,
        PortTypes.Audio, PortTypes.AudioEncoder, PortTypes.AudioCond, PortTypes.Video, PortTypes.Sigmas,
    };

    /// <summary>Registers a custom plugin port type.</summary>
    public void Register(string portType)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(portType);
        _registered.Add(portType);
    }

    /// <summary>Returns whether a port type is registered.</summary>
    public bool IsRegistered(string portType) => _registered.Contains(portType);

    /// <summary>Centralized compatibility check between source and destination port types.</summary>
    public bool AreCompatible(string sourceType, string targetType) =>
        _registered.Contains(sourceType) &&
        _registered.Contains(targetType) &&
        string.Equals(sourceType, targetType, StringComparison.Ordinal);
}

/// <summary>Latent format metadata carried across <c>LATENT</c> ports (AGENTS.md A-16).</summary>
public sealed record LatentFormatInfo(
    string ModelFamilyId,
    int Channels,
    int SpatialDownsampleFactor,
    bool HasTemporalDimension);

/// <summary>Immutable latent payload passed between nodes (AGENTS.md A-16, A-20).</summary>
public sealed record LatentPayload(
    LatentFormatInfo Format,
    int BatchSize,
    int Height,
    int Width,
    float[] Data);

/// <summary>Immutable NHWC [0,1] sRGB image payload passed between nodes (AGENTS.md A-15, A-20).</summary>
public sealed record ImagePayload(
    int BatchSize,
    int Height,
    int Width,
    float[] DataNhwc);

/// <summary>Immutable text/layout conditioning payload passed between nodes (A-20, V-02).</summary>
public sealed record ConditioningPayload(
    int SequenceLength,
    int HiddenDim,
    ushort[] HiddenStatesBf16,
    byte[] AttentionMask,
    IReadOnlyDictionary<string, object?>? Metadata = null);

/// <summary>Immutable interleaved FP32 PCM audio payload in [-1, 1] (A-20).</summary>
public sealed record AudioPayload(
    int SampleRate,
    int Channels,
    float[] SamplesInterleaved)
{
    /// <summary>Gets the audio duration in seconds.</summary>
    public double DurationSeconds =>
        SampleRate > 0 && Channels > 0 ? (double)(SamplesInterleaved.Length / Channels) / SampleRate : 0.0;
}

/// <summary>Immutable encoded audio conditioning features (e.g. Whisper encoder hidden states).</summary>
public sealed record AudioConditioningPayload(
    int FrameCount,
    int HiddenDim,
    float[] Features);

/// <summary>Immutable multi-frame NHWC [0,1] sRGB video (+ optional audio) payload (A-15, A-20).</summary>
public sealed record VideoPayload(
    int FrameCount,
    int Height,
    int Width,
    float Fps,
    float[] FramesNhwc,
    AudioPayload? Audio = null);

/// <summary>Immutable sigma schedule payload for multi-stage / custom diffusion sampling.</summary>
public sealed record SigmasPayload(float[] Values);

/// <summary>Host-provided media codec service for audio/video I/O so <c>Nodes.Core</c> stays decoupled (A-03).</summary>
public interface IMediaCodecService
{
    /// <summary>Reads a WAV (or supported audio) file into an <see cref="AudioPayload"/>.</summary>
    AudioPayload ReadAudio(string filePath);

    /// <summary>Writes an <see cref="AudioPayload"/> to a PCM16 WAV file.</summary>
    string WriteWav(AudioPayload audio, string outputPath);

    /// <summary>Writes a <see cref="VideoPayload"/> to AVI or MP4 (via optional ffmpeg transcode) and returns the saved path.</summary>
    string WriteVideo(VideoPayload video, string outputPath, bool preferMp4 = true);
}

/// <summary>Opaque handle to a loaded audio encoder (e.g. Whisper-Large-V3) exposed via SDK.</summary>
public interface IAudioEncoderHandle
{
    /// <summary>Gets the model fingerprint of this audio encoder.</summary>
    string Fingerprint { get; }

    /// <summary>Encodes an audio waveform into frame-aligned conditioning features.</summary>
    AudioConditioningPayload Encode(AudioPayload audio);
}

/// <summary>Opaque handle to a loaded text encoder unit exposed to nodes via SDK (A-03, A-40).</summary>
public interface ITextEncoderHandle
{
    /// <summary>Gets the model fingerprint of this text encoder.</summary>
    string Fingerprint { get; }

    /// <summary>Tokenizes and encodes a prompt string into conditioning hidden states.</summary>
    ConditioningPayload Encode(string prompt);
}

/// <summary>Host-provided sampling service so <c>KSamplerNode</c> remains decoupled from L0/L1 (A-03, A-44).</summary>
public interface IDiffusionSamplerService
{
    /// <summary>Runs a denoising sampling loop and returns the denoised latent payload.</summary>
    LatentPayload Sample(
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
        string? uncondSkipLayers = "22");
}

/// <summary>Opaque handle to a loaded VAE unit exposed to nodes via SDK (A-03, A-40).</summary>
public interface IVaeHandle
{
    /// <summary>Gets the model fingerprint of this VAE.</summary>
    string Fingerprint { get; }

    /// <summary>Decodes a latent payload into an NHWC [0,1] sRGB image payload.</summary>
    ImagePayload Decode(LatentPayload latent);

    /// <summary>Encodes an NHWC [0,1] sRGB image payload into a latent payload (V-08, V-12).</summary>
    LatentPayload Encode(ImagePayload image) =>
        throw new NotSupportedException("VAE encoding is not supported by this VAE handle.");
}

/// <summary>Opaque handle to a loaded diffusion model unit exposed to nodes via SDK (A-03, A-40).</summary>
public interface IModelHandle
{
    /// <summary>Gets the architecture identifier.</summary>
    string ArchitectureId { get; }

    /// <summary>Gets the model fingerprint.</summary>
    string Fingerprint { get; }
}

/// <summary>
/// Immutable decorator wrapping an <see cref="IModelHandle"/> with structured runtime configuration
/// (e.g. ControlNet conditioning, AuraFlow shift, cache policy) so modifier nodes never silently discard inputs (Audit S0-02).
/// </summary>
public sealed class ConfiguredModelHandle : IModelHandle
{
    /// <summary>Creates a new configured model wrapper.</summary>
    public ConfiguredModelHandle(IModelHandle inner, string modifierTag, IReadOnlyDictionary<string, object?> parameters)
    {
        Inner = inner ?? throw new ArgumentNullException(nameof(inner));
        ArgumentException.ThrowIfNullOrWhiteSpace(modifierTag);
        ModifierTag = modifierTag;
        Parameters = parameters ?? throw new ArgumentNullException(nameof(parameters));
    }

    /// <summary>Gets the wrapped base model handle.</summary>
    public IModelHandle Inner { get; }

    /// <summary>Gets the modifier identifier (e.g. <c>auraflow</c>, <c>controlnet</c>, <c>longcat_cache</c>).</summary>
    public string ModifierTag { get; }

    /// <summary>Gets the immutable modifier parameters.</summary>
    public IReadOnlyDictionary<string, object?> Parameters { get; }

    /// <inheritdoc />
    public string ArchitectureId => Inner.ArchitectureId;

    /// <inheritdoc />
    public string Fingerprint => $"{Inner.Fingerprint}+{ModifierTag}";
}

/// <summary>Port schema declaration for a node input or output (AGENTS.md A-47).</summary>
public sealed record PortDescriptor(string Name, string PortType, bool Optional = false);

/// <summary>Node metadata including cache versioning and determinism flags (AGENTS.md A-51, A-52).</summary>
public sealed record NodeDescriptor(
    string TypeId,
    int Version,
    bool IsDeterministic,
    bool HasSideEffects,
    IReadOnlyList<PortDescriptor> Inputs,
    IReadOnlyList<PortDescriptor> Outputs);

/// <summary>Execution context provided by the engine to a node (read-only inputs, DI services, cancellation).</summary>
public sealed class NodeExecutionContext
{
    private readonly IReadOnlyDictionary<string, object?> _inputs;
    private readonly IReadOnlyDictionary<Type, object> _services;

    /// <summary>Initializes a new execution context.</summary>
    public NodeExecutionContext(
        IReadOnlyDictionary<string, object?> inputs,
        IReadOnlyDictionary<Type, object>? services = null,
        CancellationToken cancellationToken = default)
    {
        _inputs = inputs ?? throw new ArgumentNullException(nameof(inputs));
        _services = services ?? new Dictionary<Type, object>();
        CancellationToken = cancellationToken;
    }

    /// <summary>Gets the cancellation token for cooperative cancellation (K-07).</summary>
    public CancellationToken CancellationToken { get; }

    /// <summary>Reads a required strongly-typed input port value.</summary>
    public T GetInput<T>(string name)
    {
        if (!_inputs.TryGetValue(name, out object? val) || val is not T typed)
        {
            throw new InvalidOperationException($"Missing or invalid input port '{name}' (expected {typeof(T).Name}).");
        }
        return typed;
    }

    /// <summary>Attempts to read an optional strongly-typed input port value.</summary>
    public bool TryGetInput<T>(string name, out T value)
    {
        if (_inputs.TryGetValue(name, out object? val) && val is T typed)
        {
            value = typed;
            return true;
        }
        value = default!;
        return false;
    }

    /// <summary>Resolves a host service registered for the current execution.</summary>
    public TService GetRequiredService<TService>()
        where TService : class
    {
        if (!_services.TryGetValue(typeof(TService), out object? svc) || svc is not TService typed)
        {
            throw new InvalidOperationException($"Required host service '{typeof(TService).Name}' is not registered.");
        }
        return typed;
    }
}

/// <summary>Host-provided loader service interface so loader nodes remain decoupled from L0/L1 (A-03).</summary>
public interface IModelAssetLoader
{
    /// <summary>Loads a diffusion model by path and returns an opaque handle.</summary>
    IModelHandle LoadDiffusionModel(string filePath);

    /// <summary>Loads a VAE model by path and returns an opaque handle.</summary>
    IVaeHandle LoadVae(string filePath);

    /// <summary>Loads a text encoder model by path and returns an opaque handle.</summary>
    ITextEncoderHandle LoadTextEncoder(string filePath);

    /// <summary>Overlays an immutable LoRA weight patch onto a base model handle without mutating base weights (A-33).</summary>
    IModelHandle ApplyLora(IModelHandle baseModel, string loraPath, float strength) =>
        throw new NotSupportedException("LoRA overlay is not supported by this loader.");

    /// <summary>Loads an audio encoder model by path and returns an opaque handle.</summary>
    IAudioEncoderHandle LoadAudioEncoder(string filePath) =>
        throw new NotSupportedException("Audio encoder loading is not supported by this loader.");
}

/// <summary>Stateless, reusable graph node contract (AGENTS.md A-03, A-20, A-49..A-52).</summary>
public interface INode
{
    /// <summary>Gets the static descriptor for schema generation and cache signature computation.</summary>
    NodeDescriptor Descriptor { get; }

    /// <summary>Executes the node without mutating inputs or storing input references in instance fields (A-20).</summary>
    IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context);
}
