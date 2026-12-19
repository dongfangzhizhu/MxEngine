using MxEngine.Formats;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

/// <summary>
/// Builds <see cref="CheckpointProbe"/> instances from on-disk checkpoint headers without loading tensor payloads
/// (E-06, AGENTS.md A-35). Unreadable headers degrade to an empty tensor list so providers can still fall back to
/// filename hints, matching the previous detector behavior.
/// </summary>
public static class CheckpointProbeFactory
{
    /// <summary>Probes <paramref name="filePath"/> and returns header-derived tensor names and metadata.</summary>
    public static CheckpointProbe Create(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fileName = Path.GetFileName(filePath);

        if (filePath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            return new CheckpointProbe(filePath, fileName, Array.Empty<string>(), null);
        }

        try
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            return new CheckpointProbe(
                filePath,
                fileName,
                new List<string>(header.Tensors.Keys),
                header.Metadata);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return new CheckpointProbe(filePath, fileName, Array.Empty<string>(), null);
        }
    }
}

/// <summary>Delegate-backed built-in diffusion family provider (E-06).</summary>
internal sealed class BuiltInDiffusionProvider(
    string familyId,
    string architectureId,
    bool endToEnd,
    string statusNote,
    Func<CheckpointProbe, bool> detect,
    Func<ModelFamilyLoadContext, IModelHandle> create)
    : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => familyId;
    /// <inheritdoc />
    public string ArchitectureId => architectureId;
    /// <inheritdoc />
    public bool EndToEndExecutable => endToEnd;
    /// <inheritdoc />
    public string StatusNote => statusNote;
    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe) => detect(probe);
    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context) => create(context);
}

/// <summary>Delegate-backed built-in VAE provider (E-06).</summary>
internal sealed class BuiltInVaeProvider(
    string familyId,
    string architectureId,
    Func<CheckpointProbe, bool> detect,
    Func<ModelFamilyLoadContext, IVaeHandle> create)
    : IVaeFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => familyId;
    /// <inheritdoc />
    public string ArchitectureId => architectureId;
    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe) => detect(probe);
    /// <inheritdoc />
    public IVaeHandle CreateHandle(ModelFamilyLoadContext context) => create(context);
}

/// <summary>Delegate-backed built-in text encoder provider (E-06).</summary>
internal sealed class BuiltInTextEncoderProvider(
    string familyId,
    string architectureId,
    Func<CheckpointProbe, bool> detect,
    Func<ModelFamilyLoadContext, ITextEncoderHandle> create)
    : ITextEncoderFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => familyId;
    /// <inheritdoc />
    public string ArchitectureId => architectureId;
    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe) => detect(probe);
    /// <inheritdoc />
    public ITextEncoderHandle CreateHandle(ModelFamilyLoadContext context) => create(context);
}

/// <summary>Delegate-backed built-in audio encoder provider (E-06).</summary>
internal sealed class BuiltInAudioEncoderProvider(
    string familyId,
    string architectureId,
    Func<CheckpointProbe, bool> detect,
    Func<ModelFamilyLoadContext, IAudioEncoderHandle> create)
    : IAudioEncoderFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => familyId;
    /// <inheritdoc />
    public string ArchitectureId => architectureId;
    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe) => detect(probe);
    /// <inheritdoc />
    public IAudioEncoderHandle CreateHandle(ModelFamilyLoadContext context) => create(context);
}

/// <summary>
/// Registers the built-in model families as default <see cref="ModelFamilyRegistry"/> providers (E-06).
/// Detection reuses <see cref="ModelFamilyDetector"/> predicates over the probe's tensor names, while handle
/// creation delegates back to the composition root (<see cref="MossImageHostServices"/>) so no model code lives here.
/// </summary>
public static class BuiltInModelFamilies
{
    /// <summary>
    /// Creates a registry populated with every built-in diffusion, VAE, text encoder and audio encoder provider.
    /// Pass <c>null</c> for <paramref name="host"/> to obtain a detection-only registry (creation throws).
    /// </summary>
    public static ModelFamilyRegistry CreateRegistry(MossImageHostServices? host)
    {
        var registry = new ModelFamilyRegistry();

        foreach (ModelFamilyKind kind in Enum.GetValues<ModelFamilyKind>())
        {
            if (kind == ModelFamilyKind.Unknown) continue;
            ModelFamilyCapability cap = ModelFamilyCapabilities.All[kind];
            ModelFamilyKind captured = kind;
            registry.Register(new BuiltInDiffusionProvider(
                cap.FamilyId,
                cap.ArchitectureId,
                cap.EndToEndWorkflowExecutable,
                cap.StatusNote,
                probe => ModelFamilyDetector.DetectFromTensorNames(probe.TensorNames, probe.FileName) == captured,
                context => RequireHost(host).CreateDiffusionHandle(captured, context)));
        }

        RegisterVae(registry, host, "flux2", "flux2_vae", VaeKind.Flux2,
            static (k, f) => ModelFamilyDetector.DetectVaeFromTensorNames(k, f) == VaeKind.Flux2);
        RegisterVae(registry, host, "wan21", "wan21_vae", VaeKind.Wan21,
            static (k, f) => ModelFamilyDetector.DetectVaeFromTensorNames(k, f) == VaeKind.Wan21);
        RegisterVae(registry, host, "minimax_sol_vae", "minimax_sol_vae", VaeKind.MiniMaxSolVae,
            static (k, f) => ModelFamilyDetector.DetectVaeFromTensorNames(k, f) == VaeKind.MiniMaxSolVae);
        RegisterVae(registry, host, "minimax_audio_vae", "minimax_audio_vae", VaeKind.MiniMaxAudioVae,
            static (k, f) => ModelFamilyDetector.DetectVaeFromTensorNames(k, f) == VaeKind.MiniMaxAudioVae);
        RegisterVae(registry, host, "flux_style_image_vae", "flux_style_image_vae", VaeKind.FluxStyleImageVae,
            static (k, f) => ModelFamilyDetector.DetectVaeFromTensorNames(k, f) == VaeKind.FluxStyleImageVae);

        RegisterTextEncoder(registry, host, "qwen35", "qwen35_9b", TextEncoderKind.Qwen35,
            static (k, f) => ModelFamilyDetector.DetectTextEncoderFromTensorNames(k, f) == TextEncoderKind.Qwen35);
        RegisterTextEncoder(registry, host, "umt5", "umt5_xxl", TextEncoderKind.Umt5,
            static (k, f) => ModelFamilyDetector.DetectTextEncoderFromTensorNames(k, f) == TextEncoderKind.Umt5);
        RegisterTextEncoder(registry, host, "qwen3_vl", "qwen3_vl_8b", TextEncoderKind.Qwen3Vl,
            static (k, f) => ModelFamilyDetector.DetectTextEncoderFromTensorNames(k, f) == TextEncoderKind.Qwen3Vl);

        RegisterAudioEncoder(registry, host, "whisper", "whisper_large_v3", AudioEncoderKind.Whisper,
            static (k, f) => ModelFamilyDetector.DetectAudioEncoderFromTensorNames(k, f) == AudioEncoderKind.Whisper);
        RegisterAudioEncoder(registry, host, "sheetsage2", "sheetsage2", AudioEncoderKind.SheetSage2,
            static (k, f) => ModelFamilyDetector.DetectAudioEncoderFromTensorNames(k, f) == AudioEncoderKind.SheetSage2);

        // ACE-Music-V1-Flash combined checkpoint (single file: DiT + FlashLM/prompt/lyrics encoders + audio VAE).
        registry.Register(new BuiltInDiffusionProvider(
            "ace_music",
            "ace_music_v1_flash",
            endToEnd: true,
            statusNote: "End-to-end ACE-Music-V1-Flash (Golden-aligned): FlashLM + prompt/lyrics encoders + 24L DiT + ab3 sampler + audio VAE.",
            detect: static probe => MossImageHostServices.IsAceMusicCheckpoint(probe),
            create: context => RequireHost(host).CreateAceDiffusionHandle(context)));
        registry.Register(new BuiltInTextEncoderProvider(
            "ace_music_text_encoder",
            "ace_music_v1_flash",
            detect: static probe => MossImageHostServices.IsAceMusicCheckpoint(probe),
            create: context => RequireHost(host).CreateAceTextEncoderHandle(context)));
        registry.Register(new BuiltInVaeProvider(
            "ace_music_audio_vae",
            "ace_music_v1_flash",
            detect: static probe => MossImageHostServices.IsAceMusicCheckpoint(probe),
            create: context => RequireHost(host).CreateAceVaeHandle(context)));

        // YuE2 3B combined checkpoint (single file: 28L Music DiT + text conditioning + Oobleck 1D Snake Audio VAE).
        registry.Register(new BuiltInTextEncoderProvider(
            "yue2_text_encoder",
            "yue2_3b_music",
            detect: static probe => MossImageHostServices.IsYuE2Checkpoint(probe),
            create: static context => MossImageHostServices.CreateYuE2TextEncoderHandle(context)));
        registry.Register(new BuiltInVaeProvider(
            "yue2_audio_vae",
            "yue2_3b_music",
            detect: static probe => MossImageHostServices.IsYuE2Checkpoint(probe),
            create: context => RequireHost(host).CreateYuE2VaeHandle(context)));

        return registry;
    }

    private static MossImageHostServices RequireHost(MossImageHostServices? host) =>
        host ?? throw new InvalidOperationException(
            "Built-in model family providers require a host instance to create handles (detection-only registry).");

    private static void RegisterVae(
        ModelFamilyRegistry registry,
        MossImageHostServices? host,
        string familyId,
        string architectureId,
        VaeKind kind,
        Func<IReadOnlyCollection<string>, string?, bool> detect)
    {
        registry.Register(new BuiltInVaeProvider(
            familyId,
            architectureId,
            probe => detect(probe.TensorNames, probe.FileName),
            context => RequireHost(host).CreateVaeHandle(kind, context)));
    }

    private static void RegisterTextEncoder(
        ModelFamilyRegistry registry,
        MossImageHostServices? host,
        string familyId,
        string architectureId,
        TextEncoderKind kind,
        Func<IReadOnlyCollection<string>, string?, bool> detect)
    {
        registry.Register(new BuiltInTextEncoderProvider(
            familyId,
            architectureId,
            probe => detect(probe.TensorNames, probe.FileName),
            context => RequireHost(host).CreateTextEncoderHandle(kind, context)));
    }

    private static void RegisterAudioEncoder(
        ModelFamilyRegistry registry,
        MossImageHostServices? host,
        string familyId,
        string architectureId,
        AudioEncoderKind kind,
        Func<IReadOnlyCollection<string>, string?, bool> detect)
    {
        registry.Register(new BuiltInAudioEncoderProvider(
            familyId,
            architectureId,
            probe => detect(probe.TensorNames, probe.FileName),
            context => RequireHost(host).CreateAudioEncoderHandle(kind, context)));
    }
}
