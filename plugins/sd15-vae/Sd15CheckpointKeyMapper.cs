using System.Globalization;
using System.Text.RegularExpressions;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Lossless weight-key translator between single-file Civitai / A1111 / ComfyUI Stable Diffusion 1.5
/// <c>.safetensors</c> checkpoints (<c>model.diffusion_model.*</c>, <c>first_stage_model.*</c>,
/// <c>cond_stage_model.transformer.text_model.*</c>), Kohya-ss LoRAs (<c>lora_unet_*</c>), and canonical
/// HuggingFace Diffusers keys (Audit I02).
/// </summary>
public static partial class Sd15CheckpointKeyMapper
{
    private static readonly Regex s_inRes = new(@"^input_blocks\.(\d+)\.0\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_inAttn = new(@"^input_blocks\.(\d+)\.1\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_inDown = new(@"^input_blocks\.(\d+)\.0\.op\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_outRes = new(@"^output_blocks\.(\d+)\.0\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_outAttn = new(@"^output_blocks\.(\d+)\.1\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_outUp1 = new(@"^output_blocks\.(\d+)\.1\.conv\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_outUp2 = new(@"^output_blocks\.(\d+)\.2\.conv\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_vaeDown = new(@"^encoder\.down\.(\d+)\.block\.(\d+)\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_vaeDownDs = new(@"^encoder\.down\.(\d+)\.downsample\.conv\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_vaeUp = new(@"^decoder\.up\.(\d+)\.block\.(\d+)\.(.+)$", RegexOptions.Compiled);
    private static readonly Regex s_vaeUpUs = new(@"^decoder\.up\.(\d+)\.upsample\.conv\.(.+)$", RegexOptions.Compiled);

    /// <summary>Returns whether <paramref name="probe"/> matches a single-file Civitai/A1111 SD 1.5 checkpoint.</summary>
    public static bool IsSingleFileSd15Checkpoint(CheckpointProbe probe) =>
        probe.HasTensor("model.diffusion_model.input_blocks.0.0.weight") &&
        probe.HasTensor("model.diffusion_model.time_embed.0.weight") &&
        probe.HasTensor("model.diffusion_model.out.2.weight");

    /// <summary>Maps a single-file or Diffusers CLIP tensor name to canonical <c>text_model.*</c>, or <c>null</c> if unrelated.</summary>
    public static string? MapClipKey(string rawKey)
    {
        if (rawKey.StartsWith("text_model.", StringComparison.Ordinal)) return rawKey;
        const string compvisPrefix = "cond_stage_model.transformer.text_model.";
        if (rawKey.StartsWith(compvisPrefix, StringComparison.Ordinal))
        {
            return "text_model." + rawKey[compvisPrefix.Length..];
        }
        return null;
    }

    /// <summary>Maps a single-file (<c>first_stage_model.*</c>) or Diffusers VAE tensor name to canonical Diffusers VAE key.</summary>
    public static string? MapVaeKey(string rawKey)
    {
        string k = rawKey;
        const string prefix = "first_stage_model.";
        if (k.StartsWith(prefix, StringComparison.Ordinal))
        {
            k = k[prefix.Length..];
        }
        else if (k.StartsWith("model.", StringComparison.Ordinal) || k.StartsWith("cond_stage_model.", StringComparison.Ordinal))
        {
            return null;
        }

        // Already Diffusers canonical?
        if (k.StartsWith("decoder.up_blocks.", StringComparison.Ordinal) ||
            k.StartsWith("encoder.down_blocks.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.mid_block.", StringComparison.Ordinal) ||
            k.StartsWith("encoder.mid_block.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_norm_out.", StringComparison.Ordinal) ||
            k.StartsWith("encoder.conv_norm_out.", StringComparison.Ordinal) ||
            k.StartsWith("quant_conv.", StringComparison.Ordinal) ||
            k.StartsWith("post_quant_conv.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_in.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_out.", StringComparison.Ordinal) ||
            k.StartsWith("encoder.conv_in.", StringComparison.Ordinal) ||
            k.StartsWith("encoder.conv_out.", StringComparison.Ordinal))
        {
            return k;
        }

        if (k.StartsWith("decoder.norm_out.", StringComparison.Ordinal))
            return "decoder.conv_norm_out." + k["decoder.norm_out.".Length..];
        if (k.StartsWith("encoder.norm_out.", StringComparison.Ordinal))
            return "encoder.conv_norm_out." + k["encoder.norm_out.".Length..];

        if (k.StartsWith("decoder.mid.block_1.", StringComparison.Ordinal))
            return "decoder.mid_block.resnets.0." + MapVaeResSuffix(k["decoder.mid.block_1.".Length..]);
        if (k.StartsWith("decoder.mid.block_2.", StringComparison.Ordinal))
            return "decoder.mid_block.resnets.1." + MapVaeResSuffix(k["decoder.mid.block_2.".Length..]);
        if (k.StartsWith("decoder.mid.attn_1.", StringComparison.Ordinal))
            return "decoder.mid_block.attentions.0." + MapVaeAttnSuffix(k["decoder.mid.attn_1.".Length..]);

        if (k.StartsWith("encoder.mid.block_1.", StringComparison.Ordinal))
            return "encoder.mid_block.resnets.0." + MapVaeResSuffix(k["encoder.mid.block_1.".Length..]);
        if (k.StartsWith("encoder.mid.block_2.", StringComparison.Ordinal))
            return "encoder.mid_block.resnets.1." + MapVaeResSuffix(k["encoder.mid.block_2.".Length..]);
        if (k.StartsWith("encoder.mid.attn_1.", StringComparison.Ordinal))
            return "encoder.mid_block.attentions.0." + MapVaeAttnSuffix(k["encoder.mid.attn_1.".Length..]);

        Match m;
        if ((m = s_vaeDown.Match(k)).Success)
        {
            return $"encoder.down_blocks.{m.Groups[1].Value}.resnets.{m.Groups[2].Value}.{MapVaeResSuffix(m.Groups[3].Value)}";
        }
        if ((m = s_vaeDownDs.Match(k)).Success)
        {
            return $"encoder.down_blocks.{m.Groups[1].Value}.downsamplers.0.conv.{m.Groups[2].Value}";
        }
        if ((m = s_vaeUp.Match(k)).Success)
        {
            // CompVis decoder.up is indexed in reverse order (3 -> 0) relative to Diffusers up_blocks (0 -> 3)
            int compIdx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            int diffIdx = 3 - compIdx;
            return $"decoder.up_blocks.{diffIdx}.resnets.{m.Groups[2].Value}.{MapVaeResSuffix(m.Groups[3].Value)}";
        }
        if ((m = s_vaeUpUs.Match(k)).Success)
        {
            int compIdx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            int diffIdx = 3 - compIdx;
            return $"decoder.up_blocks.{diffIdx}.upsamplers.0.conv.{m.Groups[2].Value}";
        }
        return null;
    }

    private static string MapVaeResSuffix(string s) =>
        s.StartsWith("nin_shortcut.", StringComparison.Ordinal)
            ? "conv_shortcut." + s["nin_shortcut.".Length..]
            : s;

    private static string MapVaeAttnSuffix(string s)
    {
        if (s.StartsWith("norm.", StringComparison.Ordinal)) return "group_norm." + s["norm.".Length..];
        if (s.StartsWith("q.", StringComparison.Ordinal)) return "query." + s["q.".Length..];
        if (s.StartsWith("k.", StringComparison.Ordinal)) return "key." + s["k.".Length..];
        if (s.StartsWith("v.", StringComparison.Ordinal)) return "value." + s["v.".Length..];
        if (s.StartsWith("proj_out.", StringComparison.Ordinal)) return "proj_attn." + s["proj_out.".Length..];
        return s;
    }

    /// <summary>Maps a single-file (<c>model.diffusion_model.*</c>) or Diffusers SD 1.5 UNet tensor name to canonical Diffusers key.</summary>
    public static string? MapUnetKey(string rawKey)
    {
        string k = rawKey;
        const string prefix = "model.diffusion_model.";
        if (k.StartsWith(prefix, StringComparison.Ordinal))
        {
            k = k[prefix.Length..];
        }
        else if (k.StartsWith("first_stage_model.", StringComparison.Ordinal) ||
                 k.StartsWith("cond_stage_model.", StringComparison.Ordinal) ||
                 k.StartsWith("model_ema.", StringComparison.Ordinal))
        {
            return null;
        }

        // Already canonical Diffusers?
        if (k.StartsWith("conv_in.", StringComparison.Ordinal) ||
            k.StartsWith("conv_out.", StringComparison.Ordinal) ||
            k.StartsWith("conv_norm_out.", StringComparison.Ordinal) ||
            k.StartsWith("time_embedding.", StringComparison.Ordinal) ||
            k.StartsWith("down_blocks.", StringComparison.Ordinal) ||
            k.StartsWith("mid_block.", StringComparison.Ordinal) ||
            k.StartsWith("up_blocks.", StringComparison.Ordinal))
        {
            return k;
        }

        if (k.StartsWith("time_embed.0.", StringComparison.Ordinal)) return "time_embedding.linear_1." + k["time_embed.0.".Length..];
        if (k.StartsWith("time_embed.2.", StringComparison.Ordinal)) return "time_embedding.linear_2." + k["time_embed.2.".Length..];
        if (k.StartsWith("input_blocks.0.0.", StringComparison.Ordinal)) return "conv_in." + k["input_blocks.0.0.".Length..];
        if (k.StartsWith("out.0.", StringComparison.Ordinal)) return "conv_norm_out." + k["out.0.".Length..];
        if (k.StartsWith("out.2.", StringComparison.Ordinal)) return "conv_out." + k["out.2.".Length..];

        if (k.StartsWith("middle_block.0.", StringComparison.Ordinal))
            return "mid_block.resnets.0." + MapUnetResSuffix(k["middle_block.0.".Length..]);
        if (k.StartsWith("middle_block.1.", StringComparison.Ordinal))
            return "mid_block.attentions.0." + k["middle_block.1.".Length..];
        if (k.StartsWith("middle_block.2.", StringComparison.Ordinal))
            return "mid_block.resnets.1." + MapUnetResSuffix(k["middle_block.2.".Length..]);

        Match m;
        // Downsamplers: input_blocks.{3,6,9}.0.op.{weight,bias} -> down_blocks.{0,1,2}.downsamplers.0.conv.{weight,bias}
        if ((m = s_inDown.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is 3 or 6 or 9)
            {
                return $"down_blocks.{(idx / 3) - 1}.downsamplers.0.conv.{m.Groups[2].Value}";
            }
        }
        if ((m = s_inRes.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is 1 or 2 or 4 or 5 or 7 or 8 or 10 or 11)
            {
                int block = (idx - 1) / 3;
                int layer = (idx - 1) % 3;
                return $"down_blocks.{block}.resnets.{layer}.{MapUnetResSuffix(m.Groups[2].Value)}";
            }
        }
        if ((m = s_inAttn.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is 1 or 2 or 4 or 5 or 7 or 8)
            {
                int block = (idx - 1) / 3;
                int layer = (idx - 1) % 3;
                return $"down_blocks.{block}.attentions.{layer}.{m.Groups[2].Value}";
            }
        }
        // Output upsamplers: output_blocks.2.1.conv.* -> up_blocks.0, output_blocks.{5,8}.2.conv.* -> up_blocks.{1,2}
        if ((m = s_outUp1.Match(k)).Success && m.Groups[1].Value == "2")
        {
            return $"up_blocks.0.upsamplers.0.conv.{m.Groups[2].Value}";
        }
        if ((m = s_outUp2.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is 5 or 8)
            {
                return $"up_blocks.{idx / 3}.upsamplers.0.conv.{m.Groups[2].Value}";
            }
        }
        if ((m = s_outRes.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is >= 0 and <= 11)
            {
                return $"up_blocks.{idx / 3}.resnets.{idx % 3}.{MapUnetResSuffix(m.Groups[2].Value)}";
            }
        }
        if ((m = s_outAttn.Match(k)).Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            if (idx is >= 3 and <= 11)
            {
                return $"up_blocks.{idx / 3}.attentions.{idx % 3}.{m.Groups[2].Value}";
            }
        }
        return null;
    }

    private static string MapUnetResSuffix(string s)
    {
        if (s.StartsWith("in_layers.0.", StringComparison.Ordinal)) return "norm1." + s["in_layers.0.".Length..];
        if (s.StartsWith("in_layers.2.", StringComparison.Ordinal)) return "conv1." + s["in_layers.2.".Length..];
        if (s.StartsWith("emb_layers.1.", StringComparison.Ordinal)) return "time_emb_proj." + s["emb_layers.1.".Length..];
        if (s.StartsWith("out_layers.0.", StringComparison.Ordinal)) return "norm2." + s["out_layers.0.".Length..];
        if (s.StartsWith("out_layers.3.", StringComparison.Ordinal)) return "conv2." + s["out_layers.3.".Length..];
        if (s.StartsWith("skip_connection.", StringComparison.Ordinal)) return "conv_shortcut." + s["skip_connection.".Length..];
        return s;
    }

    /// <summary>
    /// Resolves a Diffusers SD 1.5 linear layer prefix against an <see cref="IGpuWeightPatch"/>,
    /// supporting Diffusers native keys, <c>unet.</c> prefixed keys, and Kohya-ss / Civitai <c>lora_unet_*</c> keys.
    /// </summary>
    public static string? ResolveLoraKey(IGpuWeightPatch patch, string diffusersPrefix)
    {
        if (patch.HasLayer(diffusersPrefix)) return diffusersPrefix;
        string unetPrefixed = "unet." + diffusersPrefix;
        if (patch.HasLayer(unetPrefixed)) return unetPrefixed;
        string kohya = "lora_unet_" + diffusersPrefix.Replace('.', '_');
        if (patch.HasLayer(kohya)) return kohya;
        return null;
    }
}

/// <summary>
/// Single-file Civitai / A1111 / ComfyUI SD 1.5 Checkpoint Loader node (<c>sd15.checkpoint_loader</c>, Audit I02).
/// Outputs <c>(model, clip, vae)</c> from a single <c>.safetensors</c> checkpoint file.
/// </summary>
public sealed class Sd15CheckpointLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sd15.checkpoint_loader";
    /// <inheritdoc />
    public override string DisplayName => "SD 1.5 Single-File Checkpoint Loader (Plugin)";
    /// <inheritdoc />
    public override string Category => "SD 1.5 (Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("ckpt_path", PortTypes.Text, DefaultValue: "v1-5-pruned-emaonly.safetensors", AssetRoot: "checkpoints"),
        new("tokenizer_dir", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
        new("clip", PortTypes.TextEncoder),
        new("vae", PortTypes.Vae),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string ckptPath = context.GetInput<string>("ckpt_path");
        string? tokDir = context.TryGetInput<string>("tokenizer_dir", out string? td) && !string.IsNullOrWhiteSpace(td) ? td : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model"] = new Sd15UNet2DHandle(gpu, ckptPath),
            ["clip"] = new Sd15ClipTextEncoderHandle(gpu, ckptPath, tokDir),
            ["vae"] = new Sd15AutoencoderKlHandle(gpu, ckptPath),
        };
    }
}
