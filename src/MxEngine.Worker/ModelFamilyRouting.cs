using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;

namespace MxEngine.Worker;

/// <summary>Diffusion model families supported by the Worker composition root.</summary>
public enum ModelFamilyKind
{
    /// <summary>Unrecognized checkpoint layout.</summary>
    Unknown = 0,
    /// <summary>MOSS-Image 42-layer DiT (production end-to-end).</summary>
    MossImage,
    /// <summary>Z-Image NitroFusion2 / Nunchaku DiT (GPU kernel-verified).</summary>
    ZImage,
    /// <summary>Qwen-Image 2.1 / 2.1-V4 DiT (GPU kernel-verified).</summary>
    QwenImage21,
    /// <summary>LongCat-Video-Avatar 1.6 3D DiT (GPU kernel-verified).</summary>
    LongCatAvatar,
    /// <summary>MiniMax-H3-V8 HyperFlow Flash joint video+audio DiT (GPU kernel-verified).</summary>
    MiniMaxH3,
    /// <summary>YuE2 3B music generation transformer (GPU kernel-verified).</summary>
    YuE2,
}

/// <summary>VAE checkpoint kinds recognized by the Worker host.</summary>
public enum VaeKind
{
    /// <summary>Unrecognized VAE layout.</summary>
    Unknown = 0,
    /// <summary>FLUX.2 Small VAE (128-channel MOSS-Image latent).</summary>
    Flux2,
    /// <summary>Wan 2.1 3D causal VAE (16-channel video latent).</summary>
    Wan21,
    /// <summary>MiniMax-H3 SolVAE transformer decoder.</summary>
    MiniMaxSolVae,
    /// <summary>MiniMax-H3 BigVGAN audio VAE.</summary>
    MiniMaxAudioVae,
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
    /// <summary>UMT5-XXL (LongCat-Video-Avatar).</summary>
    Umt5,
    /// <summary>Qwen3-VL-8B (Qwen-Image 2.1).</summary>
    Qwen3Vl,
}

/// <summary>Audio encoder checkpoint kinds recognized by the Worker host.</summary>
public enum AudioEncoderKind
{
    /// <summary>Unrecognized audio encoder layout.</summary>
    Unknown = 0,
    /// <summary>Whisper-Large-V3 encoder (LongCat-Video-Avatar).</summary>
    Whisper,
    /// <summary>SheetSage2 audio-to-ABC encoder (YuE2).</summary>
    SheetSage2,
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
                "moss_image", "moss-image-dit", true,
                "Production end-to-end (Golden-aligned): Qwen3.5 TE + 42L DiT + FLUX.2 VAE + LoRA overlay.",
                ModelMaturityLevel.ProductionGoldenAligned),
            [ModelFamilyKind.ZImage] = new(
                "z_image", "z_image_nitrofusion2", true,
                "Production end-to-end (Golden-aligned TE/VAE): Qwen3-4B TE + 34-block Z-Image DiT (Int8-ConvRot / SVDQ INT4) + ControlNet Union + AuraFlow Euler + FLUX.1 AE.",
                ModelMaturityLevel.ProductionGoldenAligned),
            [ModelFamilyKind.QwenImage21] = new(
                "qwen_image_21", "qwen_image_2_1", true,
                "Real-weight end-to-end (Golden image parity pending): Qwen3-VL-8B Int8-ConvRot TE + 32L Qwen-Image 2.1 DiT (3D mRoPE) + 64ch 16x VAE.",
                ModelMaturityLevel.RealWeightEndToEnd),
            [ModelFamilyKind.LongCatAvatar] = new(
                "longcat_avatar", "longcat_avatar_1_6", false,
                "GPU kernel-verified only (Whisper/UMT5/48L DiT/Wan2.1 channel-proj slice); full 3D RoPE/AdaLN denoising & 8x/4x Wan2.1 upsampling not wired.",
                ModelMaturityLevel.KernelVerifiedOnly),
            [ModelFamilyKind.MiniMaxH3] = new(
                "minimax_h3", "minimax_h3_hyperflow_v8", false,
                "GPU kernel-verified only; end-to-end audiovisual sampling pipeline not wired.",
                ModelMaturityLevel.KernelVerifiedOnly),
            [ModelFamilyKind.YuE2] = new(
                "yue2", "yue2_3b_music", false,
                "GPU kernel-verified only (28L Music DiT + 1920x Oobleck 1D Snake Audio VAE + SheetSage2); autoregressive ABC/conditioning LM & flow sampler not wired.",
                ModelMaturityLevel.KernelVerifiedOnly),
        };

    /// <summary>Gets the architecture identifier for a family.</summary>
    public static string GetArchitectureId(ModelFamilyKind kind) =>
        All.TryGetValue(kind, out ModelFamilyCapability? cap) ? cap.ArchitectureId : "unknown";

    /// <summary>Gets the stable family identifier for a family.</summary>
    public static string GetFamilyId(ModelFamilyKind kind) =>
        All.TryGetValue(kind, out ModelFamilyCapability? cap) ? cap.FamilyId : "unknown";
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
            return DetectFromTensorNames(header.Tensors.Keys, fileName);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            ModelFamilyKind byName = DetectFromFileName(fileName);
            if (byName != ModelFamilyKind.Unknown) return byName;
            throw new InvalidDataException($"Failed to inspect diffusion model checkpoint '{fileName}': {ex.Message}", ex);
        }
    }

    /// <summary>Classifies a diffusion checkpoint from its tensor names and optional filename.</summary>
    public static ModelFamilyKind DetectFromTensorNames(IEnumerable<string> tensorNames, string? fileName = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        HashSet<string> keys = tensorNames as HashSet<string> ?? new HashSet<string>(tensorNames, StringComparer.Ordinal);

        // MOSS-Image sentinel keys (see MossImageModelFamily.RequiredSentinelKeys)
        if (keys.Contains("video_embedder.bias") ||
            keys.Contains("text_embedder.proj.weight") ||
            keys.Contains("final_linear_video.weight") ||
            (keys.Contains("layers.0.proj.qkv.weight") && keys.Contains("layers.0.q_norm.weight")))
        {
            return ModelFamilyKind.MossImage;
        }

        // YuE2 checkpoint embeds diffusion model + text encoders + VAE in one file
        if (keys.Contains("model.diffusion_model.llm2vae.weight") ||
            keys.Contains("model.diffusion_model.latent_pos_embed.pe") ||
            keys.Any(static k => k.StartsWith("model.diffusion_model.model.layers.", StringComparison.Ordinal)))
        {
            return ModelFamilyKind.YuE2;
        }

        // MiniMax-H3 joint video+audio DiT
        if (keys.Contains("video_patch_proj.weight") ||
            keys.Contains("audio_patch_proj.weight") ||
            keys.Contains("condition_proj.weight") ||
            keys.Any(static k => k.StartsWith("blocks.0.attn.qkv_proj", StringComparison.Ordinal)))
        {
            return ModelFamilyKind.MiniMaxH3;
        }

        // LongCat-Video-Avatar 3D DiT
        if (keys.Contains("patch_embedding.weight") ||
            keys.Contains("head.head.weight") ||
            keys.Any(static k => k.StartsWith("blocks.0.self_attn.q.", StringComparison.Ordinal)))
        {
            return ModelFamilyKind.LongCatAvatar;
        }

        // Qwen-Image 2.1 DiT
        if (keys.Any(static k => k.StartsWith("transformer_blocks.0.attn.", StringComparison.Ordinal)) ||
            (keys.Contains("img_in.weight") && keys.Contains("proj_out.weight")))
        {
            return ModelFamilyKind.QwenImage21;
        }

        // Z-Image NitroFusion2 DiT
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
        if (n.Contains("longcat", StringComparison.Ordinal)) return ModelFamilyKind.LongCatAvatar;
        if (n.Contains("minimax", StringComparison.Ordinal)) return ModelFamilyKind.MiniMaxH3;
        if (n.Contains("yue2", StringComparison.Ordinal)) return ModelFamilyKind.YuE2;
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
        if (keys.Contains("dec_in_proj.weight") || HasPrefix("decoder.activation_post."))
        {
            return VaeKind.MiniMaxAudioVae;
        }
        if (HasPrefix("decoder.blocks.0.attn."))
        {
            return VaeKind.MiniMaxSolVae;
        }
        if (keys.Contains("conv1.weight") && HasPrefix("decoder.conv1."))
        {
            return lower.Contains("qwen", StringComparison.Ordinal) ? VaeKind.FluxStyleImageVae : VaeKind.Wan21;
        }
        if (HasPrefix("decoder.mid.attn_1.") && HasPrefix("decoder.conv_in."))
        {
            return VaeKind.FluxStyleImageVae;
        }

        if (lower.Contains("flux2", StringComparison.Ordinal)) return VaeKind.Flux2;
        if (lower.Contains("wan", StringComparison.Ordinal)) return VaeKind.Wan21;
        if (lower.Contains("sol_vae", StringComparison.Ordinal)) return VaeKind.MiniMaxSolVae;
        if (lower.Contains("audio_vae", StringComparison.Ordinal)) return VaeKind.MiniMaxAudioVae;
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

        if (HasPrefix("encoder.block.0.layer.0.SelfAttention."))
        {
            return TextEncoderKind.Umt5;
        }
        if (HasPrefix("model.language_model.") || HasPrefix("model.language_model.layers."))
        {
            return TextEncoderKind.Qwen35;
        }
        if (HasPrefix("model.layers.0.mlp.") || keys.Contains("lm_head.weight"))
        {
            return TextEncoderKind.Qwen3Vl;
        }

        if (lower.Contains("umt5", StringComparison.Ordinal)) return TextEncoderKind.Umt5;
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
        HashSet<string> keys = tensorNames as HashSet<string> ?? new HashSet<string>(tensorNames, StringComparer.Ordinal);
        bool HasPrefix(string p) => keys.Any(k => k.StartsWith(p, StringComparison.Ordinal));
        string lower = (fileName ?? string.Empty).ToLowerInvariant();

        if (keys.Contains("model.encoder.conv1.weight") || HasPrefix("model.encoder.layers."))
        {
            return AudioEncoderKind.Whisper;
        }
        if (keys.Contains("encoder.feature_extractor.mel_mean") ||
            keys.Contains("decoder.embed_positions.weight"))
        {
            return AudioEncoderKind.SheetSage2;
        }

        if (lower.Contains("whisper", StringComparison.Ordinal)) return AudioEncoderKind.Whisper;
        if (lower.Contains("sheetsage", StringComparison.Ordinal)) return AudioEncoderKind.SheetSage2;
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
