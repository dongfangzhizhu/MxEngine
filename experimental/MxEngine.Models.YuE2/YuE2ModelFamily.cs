using MxEngine.Models.Abstractions;

namespace MxEngine.Models.YuE2;

/// <summary>Model family descriptor for YuE2 3B Music Generation (AGENTS.md A-38, Audit P2-01).</summary>
public sealed class YuE2ModelFamily : IModelFamily
{
    /// <summary>Mandatory sentinel tensor keys identifying a YuE2-3B combined checkpoint (A-38).</summary>
    public static IReadOnlyList<string> RequiredSentinelKeys { get; } =
    [
        "model.diffusion_model.latent_pos_embed.pe",
        "model.diffusion_model.llm2vae.weight",
        "text_encoders.model.norm.weight",
        "vae.decoder.layers.0.weight_g",
    ];

    /// <inheritdoc />
    public string ArchitectureId => "yue2_3b_music";

    /// <inheritdoc />
    public ModelWeightSchema Weights { get; } = new(
        DiffusionPrefix: "model.diffusion_model.",
        TextEncoderPrefix: "text_encoders.",
        VaePrefix: "vae.",
        RequiredSentinelKeys: RequiredSentinelKeys,
        RequiredPrefixes: ["model.diffusion_model.", "text_encoders.model.", "vae.decoder."],
        SupportedDtypes: ["BF16", "F16", "F32"],
        SupportedQuantizationSchemes: ["none", "convrot_int8"]);

    /// <inheritdoc />
    public ModelLoaderBinding Loaders { get; } = new(
        DiffusionLoaderId: "yue2.checkpoint_loader",
        TextEncoderLoaderId: "yue2.checkpoint_loader",
        VaeLoaderId: "yue2.checkpoint_loader",
        WeightFormat: "safetensors");

    /// <inheritdoc />
    public ModelPlanBuilderBinding PlanBuilders { get; } = new(
        DiffusionPlanBuilderId: "yue2-music-dit-plan",
        TextEncoderPlanBuilderId: "yue2-sheetsage2-plan",
        VaePlanBuilderId: "yue2-audio-vae-decoder-plan",
        PlanFormat: "native-plan.v1");

    /// <inheritdoc />
    public ModelConditioningBinding Conditioning { get; } = new(
        StrategyId: "yue2_lm_abc",
        PromptEncoding: "yue2_tokenizer+lm_plan",
        NegativeBranch: "zeroed_conditioning",
        DefaultSequenceLength: null);

    /// <inheritdoc />
    public ModelSamplingDefaults SamplingDefaults { get; } = new(
        Sampler: "euler",
        Scheduler: "simple",
        Steps: 30,
        CfgScale: 1.0f,
        Shift: 1.0f,
        Denoise: 1.0f,
        DefaultSeed: null,
        UncondSkipLayers: null);

    /// <inheritdoc />
    public DynamicShapeContract Shapes { get; } = new(
        ArchitectureId: "yue2_3b_music",
        Axes:
        [
            new("frames", 1, 7500, MultipleOf: 1, Default: 25),
            new("batch_size", 1, 8, MultipleOf: 1, Default: 1),
        ],
        LatentLayout: "LATENT [B, 64, 1, frames] (audio, 25 frames/s)");

    /// <inheritdoc />
    public LatentFormat LatentFormat { get; } = new(
        ModelFamilyId: "yue2_3b_music",
        Channels: YuE2MusicDitPlan.LatentDim,
        SpatialDownsampleFactor: 1,
        HasTemporalDimension: true,
        ScaleFactor: 1.0f,
        ShiftFactor: 0.0f);
}
