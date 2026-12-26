using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.Abstractions;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Inferred MOSS-Image DiT configuration from safetensors weights (AGENTS.md A-37, A-38, V-04).
/// Shared identically across bf16 and int8-convrot checkpoints.
/// </summary>
public sealed record MossImageDitConfig(
    int Dim,
    int NumHeads,
    int HeadDim,
    int NumLayers,
    int FfnDim,
    int LatentChannels,
    int TextDim,
    int FreqDim,
    double RopeBase,
    bool HasFusedQkv,
    MxQuantScheme PrimaryQuantScheme);

/// <summary>
/// MOSS-Image model family registration and checkpoint validator (AGENTS.md A-38, A-39).
/// </summary>
public sealed class MossImageModelFamily : IModelFamily
{
    /// <summary>Canonical architecture identifier for the MOSS-Image DiT family (A-38).</summary>
    public const string ArchitectureIdValue = "moss-image-dit";

    /// <inheritdoc />
    public string ArchitectureId => ArchitectureIdValue;

    /// <summary>Official FLUX.2 128-channel patchified latent format (V-08).</summary>
    public static LatentFormat DefaultLatentFormat { get; } = new(
        ModelFamilyId: "moss-image-dit",
        Channels: 128,
        SpatialDownsampleFactor: 16,
        HasTemporalDimension: false,
        ScaleFactor: 1.0f,
        ShiftFactor: 0.0f);

    /// <summary>Mandatory sentinel tensor keys identifying a MOSS-Image DiT checkpoint (A-38).</summary>
    public static IReadOnlyList<string> RequiredSentinelKeys { get; } =
    [
        "video_embedder.bias",
        "text_embedder.proj.weight",
        "text_embedder.blocks.0.qkv.weight",
        "shared_block_modulation.weight",
        "layers.0.q_norm.weight",
        "layers.0.proj.ffn_up_gate.weight",
        "final_linear_video.weight",
        "video_head_modulation.weight",
        "time_embedding.0.bias",
    ];

    /// <inheritdoc />
    public ModelWeightSchema Weights { get; } = new(
        DiffusionPrefix: string.Empty,
        TextEncoderPrefix: "model.language_model.",
        VaePrefix: string.Empty,
        RequiredSentinelKeys: RequiredSentinelKeys,
        RequiredPrefixes: Array.Empty<string>(),
        SupportedDtypes: ["BF16", "F32", "I8"],
        SupportedQuantizationSchemes: ["none", "int8_convrot"]);

    /// <inheritdoc />
    public ModelLoaderBinding Loaders { get; } = new(
        DiffusionLoaderId: "moss_image.dit_loader",
        TextEncoderLoaderId: "moss_image.text_encoder_loader",
        VaeLoaderId: "moss_image.vae_loader",
        WeightFormat: "safetensors");

    /// <inheritdoc />
    public ModelPlanBuilderBinding PlanBuilders { get; } = new(
        DiffusionPlanBuilderId: "moss-image-dit-plan",
        TextEncoderPlanBuilderId: "qwen35-text-encoder-plan",
        VaePlanBuilderId: "flux2-vae-plan",
        PlanFormat: "native-plan.v1");

    /// <inheritdoc />
    public ModelConditioningBinding Conditioning { get; } = new(
        StrategyId: "qwen35_chat_prompt",
        PromptEncoding: "qwen3.5_chat_template",
        NegativeBranch: "separate_uncond_prompt",
        DefaultSequenceLength: 512);

    /// <inheritdoc />
    public ModelSamplingDefaults SamplingDefaults { get; } = new(
        Sampler: "euler",
        Scheduler: "simple",
        Steps: 8,
        CfgScale: 1.0f,
        Shift: 5.0f,
        Denoise: 1.0f,
        DefaultSeed: null,
        UncondSkipLayers: "22");

    /// <inheritdoc />
    public DynamicShapeContract Shapes { get; } = new(
        ArchitectureId: "moss-image-dit",
        Axes:
        [
            new("width", 64, 4096, MultipleOf: 16, Default: 1024),
            new("height", 64, 4096, MultipleOf: 16, Default: 1024),
            new("batch_size", 1, 16, MultipleOf: 1, Default: 1),
        ],
        LatentLayout: "LATENT [B, 128, H/16, W/16] (FLUX.2 16x patchified)");

    /// <inheritdoc />
    public LatentFormat LatentFormat => DefaultLatentFormat;

    /// <inheritdoc />
    public bool MatchesArchitecture(IReadOnlyCollection<string> tensorNames, IReadOnlyDictionary<string, string>? metadata = null) =>
        Weights.Matches(tensorNames);

    /// <inheritdoc />
    public void ValidateWeights(IReadOnlyCollection<string> tensorNames) => Weights.Validate(tensorNames);

    /// <inheritdoc />
    public ModelStateMachine CreateRuntimeState() => new(ArchitectureId);

    /// <summary>
    /// Infers and validates a <see cref="MossImageDitConfig"/> from a safetensors header.
    /// Throws <see cref="InvalidDataException"/> if the checkpoint is incomplete or inconsistent (A-38).
    /// </summary>
    public static MossImageDitConfig InspectDitHeader(SafeTensorsHeader header)
    {
        ArgumentNullException.ThrowIfNull(header);

        foreach (string required in RequiredSentinelKeys)
        {
            if (!header.Tensors.ContainsKey(required))
            {
                throw new InvalidDataException($"Not a valid MOSS-Image DiT checkpoint: missing required tensor '{required}'.");
            }
        }

        int dim = checked((int)header.Tensors["video_embedder.bias"].Shape[0]);
        int headDim = checked((int)header.Tensors["layers.0.q_norm.weight"].Shape[0]);
        if (headDim <= 0 || dim % headDim != 0 || headDim % 8 != 0)
        {
            throw new InvalidDataException($"Invalid MOSS-Image DiT dimensions: dim={dim}, head_dim={headDim}.");
        }

        int numHeads = dim / headDim;
        int ffnDim = checked((int)header.Tensors["layers.0.proj.ffn_up_gate.weight"].Shape[0] / 2);
        int latentChannels = checked((int)header.Tensors["final_linear_video.weight"].Shape[0]);
        int textDim = checked((int)header.Tensors["text_embedder.proj.weight"].Shape[1]);
        int freqDim = checked((int)header.Tensors["time_embedding.0.weight"].Shape[1]);

        int maxLayer = -1;
        foreach (string key in header.Tensors.Keys)
        {
            if (key.StartsWith("layers.", StringComparison.Ordinal))
            {
                int dot = key.IndexOf('.', 7);
                if (dot > 7 && int.TryParse(key.AsSpan(7, dot - 7), out int layerIdx) && layerIdx > maxLayer)
                {
                    maxLayer = layerIdx;
                }
            }
        }

        int numLayers = maxLayer + 1;
        if (numLayers <= 0)
        {
            throw new InvalidDataException("MOSS-Image DiT checkpoint contains zero transformer layers.");
        }

        bool hasFusedQkv = header.Tensors.ContainsKey("layers.0.proj.qkv.weight");
        bool hasSplitQkv = header.Tensors.ContainsKey("layers.0.proj.q.weight") &&
                           header.Tensors.ContainsKey("layers.0.proj.k.weight") &&
                           header.Tensors.ContainsKey("layers.0.proj.v.weight");
        if (!hasFusedQkv && !hasSplitQkv)
        {
            throw new InvalidDataException("Layer 0 missing both fused proj.qkv and split proj.{q,k,v} weights.");
        }

        string sampleProjKey = hasFusedQkv ? "layers.0.proj.qkv.weight" : "layers.0.proj.q.weight";
        string sampleQuantKey = hasFusedQkv ? "layers.0.proj.qkv.comfy_quant" : "layers.0.proj.q.comfy_quant";
        string projDtype = header.Tensors[sampleProjKey].DType;

        MxQuantScheme scheme = (projDtype, header.Tensors.ContainsKey(sampleQuantKey)) switch
        {
            ("BF16", false) => MxQuantScheme.None,
            ("F32", false) => MxQuantScheme.None,
            ("I8", true) => MxQuantScheme.Int8ConvRot,
            _ => throw new InvalidDataException(
                $"Unsupported MOSS-Image DiT projection dtype/quant combo: dtype={projDtype}, hasComfyQuant={header.Tensors.ContainsKey(sampleQuantKey)}."),
        };

        return new MossImageDitConfig(
            Dim: dim,
            NumHeads: numHeads,
            HeadDim: headDim,
            NumLayers: numLayers,
            FfnDim: ffnDim,
            LatentChannels: latentChannels,
            TextDim: textDim,
            FreqDim: freqDim,
            RopeBase: 10000.0,
            HasFusedQkv: hasFusedQkv,
            PrimaryQuantScheme: scheme);
    }
}
