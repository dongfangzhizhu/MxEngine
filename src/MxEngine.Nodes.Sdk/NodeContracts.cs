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
    bool HasTemporalDimension,
    float ScaleFactor = 1.0f,
    float ShiftFactor = 0.0f);

/// <summary>
/// Immutable latent payload passed between nodes (AGENTS.md A-16, A-20).
/// Spatial latents use <see cref="Height"/>/<see cref="Width"/>; audio latents carry the frame count in
/// <see cref="Width"/> with <see cref="Height"/> = 1 and <see cref="LatentFormatInfo.HasTemporalDimension"/> = true.
/// Optional <see cref="Metadata"/> carries family-specific extras (e.g. frame rate, duration in seconds).
/// </summary>
public sealed record LatentPayload(
    LatentFormatInfo Format,
    int BatchSize,
    int Height,
    int Width,
    float[] Data,
    IReadOnlyDictionary<string, object?>? Metadata = null);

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
    IReadOnlyDictionary<string, object?>? Metadata = null,
    IReadOnlyDictionary<string, TensorPayload>? ExtraTensors = null);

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

/// <summary>Canonical container/codec identifiers for <see cref="IMediaCodecService.WriteAudio"/> (E-11).</summary>
public static class AudioFormats
{
    /// <summary>Uncompressed PCM WAV (always available in pure managed code).</summary>
    public const string Wav = "wav";
    /// <summary>MP3 (requires a host lossy encoder such as system ffmpeg).</summary>
    public const string Mp3 = "mp3";
    /// <summary>FLAC lossless compressed audio.</summary>
    public const string Flac = "flac";
    /// <summary>Opus in Ogg container.</summary>
    public const string Opus = "opus";
}

/// <summary>Encoding options for <see cref="IMediaCodecService.WriteAudio"/> (E-11).</summary>
/// <param name="Format">Target format identifier (see <see cref="AudioFormats"/>); derived from the output extension when null.</param>
/// <param name="Quality">Encoder quality token (e.g. <c>V0</c> for MP3 VBR V0); optional.</param>
/// <param name="BitrateKbps">Target bitrate in kbit/s for lossy codecs; optional.</param>
public sealed record AudioWriteOptions(
    string? Format = null,
    string? Quality = null,
    int? BitrateKbps = null);

/// <summary>Host-provided media codec service for audio/video I/O so <c>Nodes.Core</c> stays decoupled (A-03).</summary>
public interface IMediaCodecService
{
    /// <summary>Reads a WAV (or supported audio) file into an <see cref="AudioPayload"/>.</summary>
    AudioPayload ReadAudio(string filePath);

    /// <summary>Writes an <see cref="AudioPayload"/> to a PCM16 WAV file.</summary>
    string WriteWav(AudioPayload audio, string outputPath);

    /// <summary>
    /// Writes an <see cref="AudioPayload"/> in the requested container/codec (E-11).
    /// Hosts that cannot produce the requested format must throw <see cref="NotSupportedException"/> explicitly
    /// instead of silently switching containers (AGENTS.md C-18).
    /// </summary>
    string WriteAudio(AudioPayload audio, string outputPath, AudioWriteOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        string? format = options?.Format;
        if (string.IsNullOrWhiteSpace(format))
        {
            format = Path.GetExtension(outputPath).TrimStart('.').ToLowerInvariant();
        }
        if (string.IsNullOrEmpty(format) || string.Equals(format, AudioFormats.Wav, StringComparison.OrdinalIgnoreCase))
        {
            return WriteWav(audio, outputPath);
        }
        throw new NotSupportedException($"Audio format '{format}' is not supported by this host media codec.");
    }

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

/// <summary>
/// Optional capability interface for audio encoders that can transcribe audio directly into ABC musical notation
/// (e.g. SheetSage2). Nodes must check for this capability and never fabricate placeholder notation (Audit P0-02).
/// </summary>
public interface IMusicNotationEncoder
{
    /// <summary>Transcribes an audio waveform into ABC musical notation.</summary>
    string AudioToAbc(AudioPayload audio);
}

/// <summary>
/// Optional capability interface for music models that can generate ABC notation from genre tags and lyrics
/// (e.g. YuE2). Nodes must check for this capability instead of returning hardcoded scores (Audit P0-02).
/// </summary>
public interface IAbcNotationGenerator
{
    /// <summary>Generates ABC musical notation from genre tags and lyrics.</summary>
    string GenerateAbc(string tags, string lyrics);
}

/// <summary>
/// Optional capability interface for music models that encode tags/lyrics/ABC into real conditioning tensors
/// (e.g. YuE2). Nodes must check for this capability instead of emitting zero-filled conditioning (Audit P0-02).
/// </summary>
public interface IMusicConditioningEncoder
{
    /// <summary>Encodes music generation prompt fields into positive and negative conditioning tensors.</summary>
    (ConditioningPayload Positive, ConditioningPayload Negative) EncodeMusicConditioning(
        string tags,
        string lyrics,
        string? abcNotation);
}

/// <summary>Opaque handle to a loaded text encoder unit exposed to nodes via SDK (A-03, A-40).</summary>
public interface ITextEncoderHandle
{
    /// <summary>Gets the model fingerprint of this text encoder.</summary>
    string Fingerprint { get; }

    /// <summary>Tokenizes and encodes a prompt string into conditioning hidden states.</summary>
    ConditioningPayload Encode(string prompt);
}

/// <summary>
/// Optional capability interface for VAEs that decode/encode temporal audio latents into PCM waveforms (E-08).
/// Nodes must check for this capability instead of assuming an <see cref="IVaeHandle"/> can produce audio.
/// </summary>
public interface IAudioVaeHandle
{
    /// <summary>Gets the model fingerprint of this VAE.</summary>
    string Fingerprint { get; }

    /// <summary>Decodes an audio latent payload (see <see cref="LatentPayload"/> temporal convention) into a waveform.</summary>
    AudioPayload DecodeAudio(LatentPayload latent);

    /// <summary>Encodes a PCM waveform into an audio latent payload; unsupported VAEs throw explicitly (C-18).</summary>
    LatentPayload EncodeAudio(AudioPayload audio) =>
        throw new NotSupportedException("Audio VAE encoding is not supported by this handle.");
}

/// <summary>
/// Host-provided tokenizer service contract (E-10). Implementations may load vocabularies from external files
/// or from bytes embedded inside a checkpoint (e.g. a tokenizer JSON stored as a uint8 tensor).
/// </summary>
public interface ITokenizerService
{
    /// <summary>Gets a stable identifier for the tokenizer (e.g. model family + vocabulary hash).</summary>
    string Id { get; }

    /// <summary>Gets the vocabulary size.</summary>
    int VocabularySize { get; }

    /// <summary>Tokenizes <paramref name="text"/>; <paramref name="maxLength"/> &lt;= 0 means no explicit limit.</summary>
    IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true);

    /// <summary>Detokenizes token ids back to text.</summary>
    string Decode(IReadOnlyList<int> tokenIds);
}

/// <summary>
/// Optional capability interface implemented by host CLIP byte-level BPE tokenizers (SD1.5 / SDXL text encoders).
/// Provides fixed-length <c>[BOS] + content + [EOS] + [EOS/PAD...]</c> encoding with explicit special-token ids so
/// plugins never hand-roll hash/whitespace pseudo-tokenizers (Audit P0-1).
/// </summary>
public interface IClipTokenizerService : ITokenizerService
{
    /// <summary>Gets the start-of-text token id (49406 for official CLIP).</summary>
    int BosTokenId { get; }

    /// <summary>Gets the end-of-text token id (49407 for official CLIP).</summary>
    int EosTokenId { get; }

    /// <summary>Gets the padding token id (EOS by default for CLIP).</summary>
    int PadTokenId { get; }

    /// <summary>Encodes text into a fixed-length CLIP token sequence (BOS + content + EOS/padding).</summary>
    IReadOnlyList<int> EncodeClip(string text, int sequenceLength = 77);

    /// <summary>Encodes text into raw CLIP BPE content tokens without BOS/EOS or padding.</summary>
    IReadOnlyList<int> EncodeClipContent(string text);
}

/// <summary>Sampling options for autoregressive text generation (E-10).</summary>
/// <param name="Temperature">Softmax temperature; 0 selects greedy decoding.</param>
/// <param name="TopK">Top-k truncation (0 disables).</param>
/// <param name="TopP">Nucleus sampling threshold (1.0 disables).</param>
/// <param name="MaxNewTokens">Maximum number of generated tokens.</param>
/// <param name="StopSequences">Strings that terminate generation when matched.</param>
/// <param name="Seed">Deterministic sampling seed.</param>
/// <param name="SystemPrompt">Optional system prompt / instruction prefix.</param>
/// <param name="Extra">Provider-specific extra options.</param>
public sealed record TextGenerationOptions(
    float Temperature = 1.0f,
    int TopK = 0,
    float TopP = 1.0f,
    int MaxNewTokens = 256,
    IReadOnlyList<string>? StopSequences = null,
    long Seed = 0,
    string? SystemPrompt = null,
    IReadOnlyDictionary<string, object?>? Extra = null);

/// <summary>
/// Optional capability interface for text encoders that can generate text autoregressively (E-10),
/// e.g. music-structure (ABC / plan) generation from a lyrics prompt.
/// </summary>
public interface ITextGenerationHandle
{
    /// <summary>Gets the model fingerprint of this generator.</summary>
    string Fingerprint { get; }

    /// <summary>Generates text from <paramref name="prompt"/> using the supplied sampling options.</summary>
    string Generate(string prompt, TextGenerationOptions options, CancellationToken cancellationToken = default);
}

/// <summary>Canonical sampler identifiers understood by host <see cref="IDiffusionSamplerService"/> implementations.</summary>
public static class SamplerNames
{
    /// <summary>Plain Euler integration over the flow-matching trajectory.</summary>
    public const string Euler = "euler";
}

/// <summary>Canonical scheduler identifiers understood by host <see cref="IDiffusionSamplerService"/> implementations.</summary>
public static class SchedulerNames
{
    /// <summary>Uniform-in-time flow-matching sigma schedule with optional shift.</summary>
    public const string Simple = "simple";
}

/// <summary>
/// Extended sampling options carrying sampler/scheduler selection and family-specific extras (E-09).
/// Replaces the fixed-signature overload for nodes that must forward user-selected sampler names.
/// </summary>
public sealed record SamplerOptions(
    string SamplerName = SamplerNames.Euler,
    string Scheduler = SchedulerNames.Simple,
    float Shift = 3.0f,
    float Denoise = 1.0f,
    string? UncondSkipLayers = null,
    IReadOnlyDictionary<string, object?>? Extra = null,
    Action<int, int>? OnStepProgress = null)
{
    /// <summary>Gets whether this request uses the built-in Euler sampler with the simple schedule.</summary>
    public bool IsDefaultEulerSimple =>
        string.Equals(SamplerName, SamplerNames.Euler, StringComparison.OrdinalIgnoreCase) &&
        string.Equals(Scheduler, SchedulerNames.Simple, StringComparison.OrdinalIgnoreCase);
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

    /// <summary>
    /// Runs a denoising sampling loop with explicit sampler/scheduler options (E-09).
    /// The default implementation supports only <see cref="SamplerNames.Euler"/> + <see cref="SchedulerNames.Simple"/>
    /// and rejects any other selection explicitly (AGENTS.md C-18: no silent fallback).
    /// </summary>
    LatentPayload Sample(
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
        ArgumentNullException.ThrowIfNull(options);
        if (!options.IsDefaultEulerSimple)
        {
            throw new NotSupportedException(
                $"Sampler '{options.SamplerName}' with scheduler '{options.Scheduler}' is not supported by this host.");
        }
        if (negative is null)
        {
            throw new ArgumentNullException(nameof(negative), "Negative conditioning is required by the legacy sampler signature.");
        }
        return Sample(
            model, positive, negative, initialLatent, seed, steps, cfgScale,
            options.Shift, cancellationToken, options.Denoise, options.UncondSkipLayers);
    }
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

/// <summary>Canonical literal value kinds used to drive server-side widget coercion without key-name hardcoding (A-47).</summary>
public static class PortValueKinds
{
    /// <summary>UTF-8 text literal.</summary>
    public const string Text = "string";
    /// <summary>32-bit signed integer literal.</summary>
    public const string Whole = "int";
    /// <summary>64-bit signed integer literal (e.g. seeds, step counts read as <see cref="long"/>).</summary>
    public const string WideInteger = "int64";
    /// <summary>32-bit floating-point literal.</summary>
    public const string RealNumber = "float";
    /// <summary>Boolean literal.</summary>
    public const string Bool = "bool";
    /// <summary>Path literal resolved relative to a model asset root.</summary>
    public const string Path = "path";
}

/// <summary>
/// Port schema declaration for a node input or output (AGENTS.md A-47).
/// Literal widget inputs may carry a server-side <see cref="DefaultValue"/> so direct API submissions behave identically
/// to WebUI submissions (Audit P1-02). Optional <see cref="ValueKind"/> and <see cref="AssetRoot"/> let Worker
/// coercion be fully descriptor-driven (no hardcoded key/typeId tables).
/// </summary>
public sealed record PortDescriptor(
    string Name,
    string PortType,
    bool Optional = false,
    object? DefaultValue = null,
    string? ValueKind = null,
    string? AssetRoot = null)
{
    /// <summary>
    /// Resolves the literal value kind for this port: explicit <see cref="ValueKind"/> first, otherwise inferred
    /// from <see cref="PortType"/> and <see cref="DefaultValue"/> runtime type.
    /// </summary>
    public string ResolveValueKind()
    {
        if (!string.IsNullOrWhiteSpace(ValueKind))
        {
            return ValueKind;
        }
        if (PortType == PortTypes.WholeNumber)
        {
            return DefaultValue is long or ulong or short or byte ? PortValueKinds.WideInteger : PortValueKinds.Whole;
        }
        if (PortType == PortTypes.Number)
        {
            return PortValueKinds.RealNumber;
        }
        if (PortType == PortTypes.Boolean)
        {
            return PortValueKinds.Bool;
        }
        if (PortType == PortTypes.Text)
        {
            return !string.IsNullOrWhiteSpace(AssetRoot) ? PortValueKinds.Path : PortValueKinds.Text;
        }
        return PortValueKinds.Text;
    }
}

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
        if (TryGetInput<T>(name, out T typed))
        {
            return typed;
        }
        throw new InvalidOperationException($"Missing or invalid input port '{name}' (expected {typeof(T).Name}).");
    }

    /// <summary>Attempts to read an optional strongly-typed input port value.</summary>
    public bool TryGetInput<T>(string name, out T value)
    {
        if (_inputs.TryGetValue(name, out object? val) && val is not null)
        {
            if (val is T typed)
            {
                value = typed;
                return true;
            }
            // Safe numeric coercion for JSON/IPC scalar round-trips (e.g. int 2 -> float 2.0f, int -> long, double -> float)
            if (typeof(T) == typeof(float) && val is int or long or double or decimal)
            {
                value = (T)(object)Convert.ToSingle(val, System.Globalization.CultureInfo.InvariantCulture);
                return true;
            }
            if (typeof(T) == typeof(double) && val is int or long or float or decimal)
            {
                value = (T)(object)Convert.ToDouble(val, System.Globalization.CultureInfo.InvariantCulture);
                return true;
            }
            if (typeof(T) == typeof(long) && val is int iVal)
            {
                value = (T)(object)(long)iVal;
                return true;
            }
            if (typeof(T) == typeof(int) && val is long lVal && lVal is >= int.MinValue and <= int.MaxValue)
            {
                value = (T)(object)(int)lVal;
                return true;
            }
        }
        value = default!;
        return false;
    }

    /// <summary>Resolves an optional host service registered for the current execution.</summary>
    public bool TryGetService<TService>(out TService? service)
        where TService : class
    {
        if (_services.TryGetValue(typeof(TService), out object? svc) && svc is TService typed)
        {
            service = typed;
            return true;
        }
        service = null;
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

    /// <summary>
    /// Loads a composite checkpoint (single file carrying multiple units) as an <see cref="IModelBundle"/> (E-07).
    /// Hosts that only support independent per-unit files throw explicitly (C-18).
    /// </summary>
    IModelBundle LoadBundle(string filePath) =>
        throw new NotSupportedException("Composite checkpoint loading is not supported by this loader.");
}

/// <summary>Stateless, reusable graph node contract (AGENTS.md A-03, A-20, A-49..A-52).</summary>
public interface INode
{
    /// <summary>Gets the static descriptor for schema generation and cache signature computation.</summary>
    NodeDescriptor Descriptor { get; }

    /// <summary>Executes the node without mutating inputs or storing input references in instance fields (A-20).</summary>
    IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context);
}
