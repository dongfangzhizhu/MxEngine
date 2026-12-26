using MxEngine.Models.Abstractions;

namespace MxEngine.Models.AceMusic;

/// <summary>Model family descriptor for ACE-Music-V1-Flash (AGENTS.md A-38, ADR-0005).</summary>
public sealed class AceMusicModelFamily : IModelFamily
{
    /// <summary>Canonical architecture identifier for the ACE-Music-V1-Flash family (A-38).</summary>
    public const string ArchitectureIdValue = "ace_music_v1_flash";

    /// <summary>Mandatory sentinel tensor keys identifying an ACE-Music-V1-Flash combined checkpoint (A-38).</summary>
    public static IReadOnlyList<string> RequiredSentinelKeys { get; } =
    [
        "text_encoders.lm.embed_tokens.weight",
        "text_encoders.lm.norm.weight",
        "model.diffusion_model.silence_latents",
        "vae.bottleneck_block.act.alpha",
    ];

    /// <summary>Canonical audio latent format (128 channels at 25 frames per second, temporal axis enabled).</summary>
    public static LatentFormat DefaultLatentFormat { get; } = new(
        ModelFamilyId: "ace_music_v1_flash",
        Channels: 128,
        SpatialDownsampleFactor: 1,
        HasTemporalDimension: true,
        ScaleFactor: 1.0f,
        ShiftFactor: 0.0f);

    /// <inheritdoc />
    public string ArchitectureId => ArchitectureIdValue;

    /// <inheritdoc />
    public ModelWeightSchema Weights { get; } = new(
        DiffusionPrefix: "model.diffusion_model.",
        TextEncoderPrefix: "text_encoders.",
        VaePrefix: "vae.",
        RequiredSentinelKeys: RequiredSentinelKeys,
        RequiredPrefixes: ["model.diffusion_model.", "text_encoders.lm.", "vae."],
        SupportedDtypes: ["BF16", "F32"],
        SupportedQuantizationSchemes: ["none", "int8_convrot"]);

    /// <inheritdoc />
    public ModelLoaderBinding Loaders { get; } = new(
        DiffusionLoaderId: "ace_music.checkpoint_loader",
        TextEncoderLoaderId: "ace_music.checkpoint_loader",
        VaeLoaderId: "ace_music.checkpoint_loader",
        WeightFormat: "safetensors");

    /// <inheritdoc />
    public ModelPlanBuilderBinding PlanBuilders { get; } = new(
        DiffusionPlanBuilderId: "ace-music-dit-plan",
        TextEncoderPlanBuilderId: "ace-music-flash-lm-plan",
        VaePlanBuilderId: "ace-music-vae-decoder-plan",
        PlanFormat: "native-plan.v1");

    /// <inheritdoc />
    public ModelConditioningBinding Conditioning { get; } = new(
        StrategyId: "ace_music_lm_abc",
        PromptEncoding: "huggingface_chat_template+lm_plan",
        NegativeBranch: "zeroed_conditioning",
        DefaultSequenceLength: null);

    /// <inheritdoc />
    public ModelSamplingDefaults SamplingDefaults { get; } = new(
        Sampler: "ab3",
        Scheduler: "simple",
        Steps: 15,
        CfgScale: 1.0f,
        Shift: 1.0f,
        Denoise: 1.0f,
        DefaultSeed: 7,
        UncondSkipLayers: null);

    /// <inheritdoc />
    public DynamicShapeContract Shapes { get; } = new(
        ArchitectureId: "ace_music_v1_flash",
        Axes:
        [
            new("frames", 1, 7500, MultipleOf: 1, Default: 775),
            new("batch_size", 1, 8, MultipleOf: 1, Default: 1),
        ],
        LatentLayout: "LATENT [B, 128, 1, frames] (audio, 25 frames/s; DiT pads odd frame counts)");

    /// <inheritdoc />
    public LatentFormat LatentFormat => DefaultLatentFormat;

    /// <inheritdoc />
    public bool MatchesArchitecture(IReadOnlyCollection<string> tensorNames, IReadOnlyDictionary<string, string>? metadata = null) =>
        Weights.Matches(tensorNames);

    /// <inheritdoc />
    public void ValidateWeights(IReadOnlyCollection<string> tensorNames) => Weights.Validate(tensorNames);

    /// <inheritdoc />
    public ModelStateMachine CreateRuntimeState() => new(ArchitectureId);
}
