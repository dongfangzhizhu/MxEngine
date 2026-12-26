using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Models.Abstractions;
using MxEngine.Models.MossImage;

namespace MxEngine.Worker;

/// <summary>Diffusion model families recognized by the Worker composition root.</summary>
public enum ModelFamilyKind
{
    /// <summary>Unrecognized checkpoint layout.</summary>
    Unknown = 0,
    /// <summary>MOSS-Image 42-layer DiT (production end-to-end).</summary>
    MossImage,
    /// <summary>Z-Image NitroFusion2 / Nunchaku DiT (official plugin <c>plugins/z-image</c>).</summary>
    ZImage,
    /// <summary>Qwen-Image 2.1 / 2.1-V4 DiT (official plugin <c>plugins/qwen-image</c>).</summary>
    QwenImage21,
}

/// <summary>VAE checkpoint kinds recognized by the Worker host.</summary>
public enum VaeKind
{
    /// <summary>Unrecognized VAE layout.</summary>
    Unknown = 0,
    /// <summary>FLUX.2 Small VAE (128-channel MOSS-Image latent).</summary>
    Flux2,
    /// <summary>Z-Image / Qwen-Image Flux-style autoencoder (16-channel image latent).</summary>
    FluxStyleImageVae,
}

/// <summary>Text encoder checkpoint kinds recognized by the Worker host.</summary>
public enum TextEncoderKind
{
    /// <summary>Unrecognized text encoder layout.</summary>
    Unknown = 0,
    /// <summary>Qwen3.5-9B (MOSS-Image).</summary>
    Qwen35,
    /// <summary>Qwen3-4B / Qwen3-VL-8B (Z-Image / Qwen-Image 2.1).</summary>
    Qwen3Vl,
}

/// <summary>Audio encoder checkpoint kinds recognized by the Worker host.</summary>
public enum AudioEncoderKind
{
    /// <summary>Unrecognized audio encoder layout.</summary>
    Unknown = 0,
}

/// <summary>Honest maturity classification enforced by CI and README (Audit P0-01..P0-03, P3-03).</summary>
public enum ModelMaturityLevel
{
    /// <summary>Golden-aligned end-to-end production pipeline verified against reference PyTorch tensors.</summary>
    ProductionGoldenAligned = 0,
    /// <summary>Real-weight end-to-end pipeline wired on GPU; pixel-level reference golden parity pending.</summary>
    RealWeightEndToEnd = 1,
    /// <summary>GPU kernel-verified only; end-to-end sampling/generation is NOT wired and throws NotSupportedException.</summary>
    KernelVerifiedOnly = 2,
}

/// <summary>
/// Capability description for one model family. Single source of truth for honest maturity reporting (Audit P0-01, P2-01, P3-03).
/// </summary>
public sealed record ModelFamilyCapability(
    string FamilyId,
    string ArchitectureId,
    bool EndToEndWorkflowExecutable,
    string StatusNote,
    ModelMaturityLevel Maturity = ModelMaturityLevel.KernelVerifiedOnly);

/// <summary>
/// Central registry of model family capabilities and architecture identifiers (AGENTS.md A-38, A-39).
/// </summary>
public static class ModelFamilyCapabilities
{
    /// <summary>Gets capability metadata keyed by <see cref="ModelFamilyKind"/>.</summary>
    public static IReadOnlyDictionary<ModelFamilyKind, ModelFamilyCapability> All { get; } =
        new Dictionary<ModelFamilyKind, ModelFamilyCapability>
        {
            [ModelFamilyKind.MossImage] = new(
                "moss_image", MossImageModelFamily.ArchitectureIdValue, true,
                "Production end-to-end (Golden-aligned): Qwen3.5 TE + 42L DiT + FLUX.2 VAE + LoRA overlay.",
                ModelMaturityLevel.ProductionGoldenAligned),
            [ModelFamilyKind.ZImage] = new(
                "z_image", "z_image_nitrofusion2", true,
                "Production end-to-end (Golden-aligned TE/VAE): Qwen3-4B TE + 34-block Z-Image DiT (Int8-ConvRot / SVDQ INT4) + ControlNet Union + AuraFlow Euler + FLUX.1 AE.",
                ModelMaturityLevel.ProductionGoldenAligned),
            [ModelFamilyKind.QwenImage21] = new(
                "qwen_image_21", "qwen_image_2_1", true,
                "Production plugin end-to-end (plugins/qwen-image): Qwen3-VL-8B Int8-ConvRot TE + 32L declarative MxGraph DiT (3D mRoPE) + 64ch 16x VAE.",
                ModelMaturityLevel.RealWeightEndToEnd),
        };

    /// <summary>Gets the architecture identifier for a family.</summary>
    public static string GetArchitectureId(ModelFamilyKind kind) =>
        All.TryGetValue(kind, out ModelFamilyCapability? cap) ? cap.ArchitectureId : "unknown";

    /// <summary>Gets the stable family identifier for a family.</summary>
    public static string GetFamilyId(ModelFamilyKind kind) =>
        All.TryGetValue(kind, out ModelFamilyCapability? cap) ? cap.FamilyId : "unknown";

    /// <summary>Gets the routing kind declaring <paramref name="architectureId"/>, or <see cref="ModelFamilyKind.Unknown"/> when none does.</summary>
    public static ModelFamilyKind FindByArchitectureId(string? architectureId)
    {
        if (string.IsNullOrWhiteSpace(architectureId))
        {
            return ModelFamilyKind.Unknown;
        }

        foreach ((ModelFamilyKind kind, ModelFamilyCapability capability) in All)
        {
            if (string.Equals(capability.ArchitectureId, architectureId, StringComparison.Ordinal))
            {
                return kind;
            }
        }

        return ModelFamilyKind.Unknown;
    }
}

/// <summary>
/// Fast header-only checkpoint classifier for all supported model families and auxiliary encoders/VAEs.
/// Reads only safetensors JSON headers (or GGUF filename hints), never uploads weights (Audit P0-01).
/// </summary>
public static class ModelFamilyDetector
{
    /// <summary>Detects the diffusion model family of a checkpoint from header tensor signatures and filename.</summary>
    public static ModelFamilyKind DetectDiffusionModel(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fileName = Path.GetFileName(filePath);

        if (filePath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            return DetectFromFileName(fileName);
        }

        try
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            return DetectFromTensorNames(header.Tensors.Keys, fileName, header.Metadata);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            ModelFamilyKind byName = DetectFromFileName(fileName);
            if (byName != ModelFamilyKind.Unknown) return byName;
            throw new InvalidDataException($"Failed to inspect diffusion model checkpoint '{fileName}': {ex.Message}", ex);
        }
    }

    /// <summary>Classifies a diffusion checkpoint from its tensor names, optional filename and optional header metadata.</summary>
    public static ModelFamilyKind DetectFromTensorNames(
        IEnumerable<string> tensorNames,
        string? fileName = null,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        HashSet<string> keys = tensorNames as HashSet<string> ?? new HashSet<string>(tensorNames, StringComparer.Ordinal);

        // AGENTS.md A-38: the host IModelFamilyCatalog has first say (strict sentinel schema or explicit architecture_id metadata).
        IModelFamily? inferredFamily = ModelFamilyHostCatalog.TryInferFamily(keys, metadata);
        if (inferredFamily is not null)
        {
            ModelFamilyKind catalogKind = ModelFamilyHostCatalog.ToModelFamilyKind(inferredFamily.ArchitectureId);
            if (catalogKind != ModelFamilyKind.Unknown)
            {
                return catalogKind;
            }
        }

        // Loose MOSS-Image heuristic for partial/synthetic headers: sentinel keys come exclusively from the
        // A-38 IModelFamily weight schema (single source of truth; no duplicated tensor key literals here).
        if (ModelFamilyHostCatalog.TryResolveArchitecture(MossImageModelFamily.ArchitectureIdValue) is { } mossFamily &&
            mossFamily.Weights.RequiredSentinelKeys.Any(keys.Contains))
        {
            return ModelFamilyKind.MossImage;
        }

        // Qwen-Image 2.1 DiT (served by official plugin plugins/qwen-image)
        if (keys.Any(static k => k.StartsWith("transformer_blocks.0.attn.", StringComparison.Ordinal)) ||
            (keys.Contains("img_in.weight") && keys.Contains("proj_out.weight")))
        {
            return ModelFamilyKind.QwenImage21;
        }

        // Z-Image NitroFusion2 DiT (served by official plugin plugins/z-image)
        if (keys.Contains("x_embedder.weight") ||
            keys.Contains("final_layer.linear.weight") ||
            keys.Any(static k => k.StartsWith("layers.0.adaLN_modulation.", StringComparison.Ordinal)) ||
            keys.Any(static k => k.StartsWith("noise_refiner.0.", StringComparison.Ordinal)))
        {
            return ModelFamilyKind.ZImage;
        }

        return DetectFromFileName(fileName);
    }

    /// <summary>Classifies a diffusion checkpoint by filename hints (used for GGUF and unreadable headers).</summary>
    public static ModelFamilyKind DetectFromFileName(string? fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)) return ModelFamilyKind.Unknown;
        string n = fileName.ToLowerInvariant();
        if (n.Contains("moss", StringComparison.Ordinal)) return ModelFamilyKind.MossImage;
        if (n.Contains("nitrofusion", StringComparison.Ordinal) || n.Contains("nf2", StringComparison.Ordinal) ||
            n.Contains("z-image", StringComparison.Ordinal) || n.Contains("zimage", StringComparison.Ordinal))
        {
            return ModelFamilyKind.ZImage;
        }
        if (n.Contains("qwen_image", StringComparison.Ordinal) || n.Contains("qwen-image", StringComparison.Ordinal))
        {
            return ModelFamilyKind.QwenImage21;
        }
        return ModelFamilyKind.Unknown;
    }

    /// <summary>Detects the VAE kind from header tensor signatures and filename.</summary>
    public static VaeKind DetectVae(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fileName = Path.GetFileName(filePath);

        try
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            return DetectVaeFromTensorNames(header.Tensors.Keys, fileName);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            // Fall through to filename hints.
        }

        return DetectVaeFromTensorNames(Array.Empty<string>(), fileName);
    }

    /// <summary>Classifies a VAE checkpoint from its tensor names and optional filename (E-06 probe-driven detection).</summary>
    public static VaeKind DetectVaeFromTensorNames(IEnumerable<string> tensorNames, string? fileName = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        HashSet<string> keys = tensorNames as HashSet<string> ?? new HashSet<string>(tensorNames, StringComparer.Ordinal);
        bool HasPrefix(string p) => keys.Any(k => k.StartsWith(p, StringComparison.Ordinal));
        string lower = (fileName ?? string.Empty).ToLowerInvariant();

        if (keys.Contains("bn.running_mean") && HasPrefix("decoder.conv_in."))
        {
            return VaeKind.Flux2;
        }
        if (keys.Contains("conv1.weight") && HasPrefix("decoder.conv1.") && lower.Contains("qwen", StringComparison.Ordinal))
        {
            return VaeKind.FluxStyleImageVae;
        }
        if (HasPrefix("decoder.mid.attn_1.") && HasPrefix("decoder.conv_in."))
        {
            return VaeKind.FluxStyleImageVae;
        }

        if (lower.Contains("flux2", StringComparison.Ordinal)) return VaeKind.Flux2;
        return VaeKind.Unknown;
    }

    /// <summary>Detects the text encoder kind from header tensor signatures and filename.</summary>
    public static TextEncoderKind DetectTextEncoder(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fileName = Path.GetFileName(filePath);

        try
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            return DetectTextEncoderFromTensorNames(header.Tensors.Keys, fileName);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            // Fall through to filename hints.
        }

        return DetectTextEncoderFromTensorNames(Array.Empty<string>(), fileName);
    }

    /// <summary>Classifies a text encoder checkpoint from its tensor names and optional filename (E-06 probe-driven detection).</summary>
    public static TextEncoderKind DetectTextEncoderFromTensorNames(IEnumerable<string> tensorNames, string? fileName = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        HashSet<string> keys = tensorNames as HashSet<string> ?? new HashSet<string>(tensorNames, StringComparer.Ordinal);
        bool HasPrefix(string p) => keys.Any(k => k.StartsWith(p, StringComparison.Ordinal));
        string lower = (fileName ?? string.Empty).ToLowerInvariant();

        if (HasPrefix("model.language_model.") || HasPrefix("model.language_model.layers."))
        {
            return TextEncoderKind.Qwen35;
        }
        if (HasPrefix("model.layers.0.mlp.") || keys.Contains("lm_head.weight"))
        {
            return TextEncoderKind.Qwen3Vl;
        }

        if (lower.Contains("qwen3vl", StringComparison.Ordinal) || lower.Contains("qwen3-vl", StringComparison.Ordinal))
        {
            return TextEncoderKind.Qwen3Vl;
        }
        if (lower.Contains("qwen3.5", StringComparison.Ordinal) || lower.Contains("qwen35", StringComparison.Ordinal))
        {
            return TextEncoderKind.Qwen35;
        }
        return TextEncoderKind.Unknown;
    }

    /// <summary>Detects the audio encoder kind from header tensor signatures and filename.</summary>
    public static AudioEncoderKind DetectAudioEncoder(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fileName = Path.GetFileName(filePath);

        try
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            return DetectAudioEncoderFromTensorNames(header.Tensors.Keys, fileName);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            // Fall through to filename hints.
        }

        return DetectAudioEncoderFromTensorNames(Array.Empty<string>(), fileName);
    }

    /// <summary>Classifies an audio encoder checkpoint from its tensor names and optional filename (E-06 probe-driven detection).</summary>
    public static AudioEncoderKind DetectAudioEncoderFromTensorNames(IEnumerable<string> tensorNames, string? fileName = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        _ = fileName;
        return AudioEncoderKind.Unknown;
    }

    /// <summary>
    /// Computes a stable content-addressed fingerprint from path metadata without uploading weights to VRAM.
    /// </summary>
    public static string ComputeFileFingerprint(string filePath)
    {
        var info = new FileInfo(filePath);
        string material = $"{Path.GetFullPath(filePath)}|{info.Length}|{info.LastWriteTimeUtc.Ticks}";
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(material));
        return Convert.ToHexString(hash);
    }
}
