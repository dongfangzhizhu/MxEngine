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
    /// <inheritdoc />
    public string ArchitectureId => "moss-image-dit";

    /// <summary>Official FLUX.2 128-channel patchified latent format (V-08).</summary>
    public static LatentFormat DefaultLatentFormat { get; } = new(
        ModelFamilyId: "moss-image-dit",
        Channels: 128,
        SpatialDownsampleFactor: 16,
        HasTemporalDimension: false,
        ScaleFactor: 1.0f,
        ShiftFactor: 0.0f);

    private static readonly string[] RequiredSentinelKeys =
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
