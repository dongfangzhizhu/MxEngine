using System.Text.RegularExpressions;

namespace MxEngine.Plugins.Sdxl;

/// <summary>
/// Maps SDXL text-encoder / VAE checkpoint tensor names (canonical plugin layout, HuggingFace Diffusers
/// <c>text_encoder/model.safetensors</c> layout, and single-file <c>first_stage_model.*</c> / <c>conditioner.embedders.*</c>
/// layouts) onto the canonical key names consumed by the embedded declarative graphs and decoder plans.
/// </summary>
internal static partial class SdxlCheckpointKeyMapper
{
    [GeneratedRegex(@"^decoder\.mid\.block_([12])\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex s_vaeMidRes();

    [GeneratedRegex(@"^decoder\.up\.(\d+)\.block\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex s_vaeUpRes();

    [GeneratedRegex(@"^decoder\.up\.(\d+)\.upsample\.conv\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex s_vaeUpSample();

    /// <summary>Maps an SDXL Dual CLIP tensor name to canonical <c>clip_l.*</c> / <c>clip_g.*</c>, or null when unrelated.</summary>
    public static string? MapClipKey(string rawKey)
    {
        if (rawKey.StartsWith("clip_l.", StringComparison.Ordinal)) return NormalizeClip("clip_l.", rawKey["clip_l.".Length..]);
        if (rawKey.StartsWith("clip_g.", StringComparison.Ordinal)) return NormalizeClip("clip_g.", rawKey["clip_g.".Length..]);
        if (rawKey.StartsWith("text_encoder.text_model.", StringComparison.Ordinal))
            return NormalizeClip("clip_l.", rawKey["text_encoder.text_model.".Length..]);
        if (rawKey.StartsWith("text_encoder_2.text_model.", StringComparison.Ordinal))
            return NormalizeClip("clip_g.", rawKey["text_encoder_2.text_model.".Length..]);
        if (rawKey.StartsWith("text_encoder_2.text_projection.", StringComparison.Ordinal))
            return "clip_g.text_projection." + rawKey["text_encoder_2.text_projection.".Length..];
        const string emb0 = "conditioner.embedders.0.transformer.text_model.";
        const string emb1 = "conditioner.embedders.1.transformer.text_model.";
        const string emb1Proj = "conditioner.embedders.1.transformer.text_projection.";
        if (rawKey.StartsWith(emb0, StringComparison.Ordinal)) return NormalizeClip("clip_l.", rawKey[emb0.Length..]);
        if (rawKey.StartsWith(emb1, StringComparison.Ordinal)) return NormalizeClip("clip_g.", rawKey[emb1.Length..]);
        if (rawKey.StartsWith(emb1Proj, StringComparison.Ordinal))
            return "clip_g.text_projection." + rawKey[emb1Proj.Length..];
        return null;
    }

    private static string? NormalizeClip(string encoderPrefix, string suffix)
    {
        if (suffix.StartsWith("text_model.", StringComparison.Ordinal)) suffix = suffix["text_model.".Length..];
        if (suffix.StartsWith("embeddings.token_embedding.", StringComparison.Ordinal))
            suffix = "token_embedding." + suffix["embeddings.token_embedding.".Length..];
        else if (suffix.StartsWith("embeddings.position_embedding.", StringComparison.Ordinal))
            suffix = "position_embedding." + suffix["embeddings.position_embedding.".Length..];
        else if (suffix.StartsWith("embeddings.", StringComparison.Ordinal))
            return null;
        if (suffix.StartsWith("text_projection.", StringComparison.Ordinal))
            return encoderPrefix == "clip_g." ? "clip_g." + suffix : null;
        if (suffix.StartsWith("logit_scale", StringComparison.Ordinal) ||
            suffix.StartsWith("visual.", StringComparison.Ordinal) ||
            suffix.StartsWith("position_ids", StringComparison.Ordinal))
            return null;
        return encoderPrefix + suffix;
    }

    /// <summary>Maps an SDXL VAE decoder / post_quant_conv tensor name to canonical Diffusers keys, or null when unrelated.</summary>
    public static string? MapVaeKey(string rawKey)
    {
        string k = rawKey;
        const string prefix = "first_stage_model.";
        if (k.StartsWith(prefix, StringComparison.Ordinal))
        {
            k = k[prefix.Length..];
        }
        else if (k.StartsWith("model.", StringComparison.Ordinal) ||
                 k.StartsWith("conditioner.", StringComparison.Ordinal) ||
                 k.StartsWith("text_encoder", StringComparison.Ordinal))
        {
            return null;
        }

        if (k.StartsWith("post_quant_conv.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_in.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_out.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.conv_norm_out.", StringComparison.Ordinal))
        {
            return k;
        }
        if (k.StartsWith("decoder.mid_block.", StringComparison.Ordinal) ||
            k.StartsWith("decoder.up_blocks.", StringComparison.Ordinal))
        {
            return NormalizeDecoderAttention(k);
        }
        if (k.StartsWith("decoder.norm_out.", StringComparison.Ordinal))
            return "decoder.conv_norm_out." + k["decoder.norm_out.".Length..];

        Match m = s_vaeMidRes().Match(k);
        if (m.Success)
        {
            int idx = m.Groups[1].Value == "1" ? 0 : 1;
            return $"decoder.mid_block.resnets.{idx}.{MapResSuffix(m.Groups[2].Value)}";
        }
        if (k.StartsWith("decoder.mid.attn_1.", StringComparison.Ordinal))
            return "decoder.mid_block.attentions.0." + MapAttnSuffix(k["decoder.mid.attn_1.".Length..]);

        m = s_vaeUpRes().Match(k);
        if (m.Success)
        {
            int compIdx = int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            return $"decoder.up_blocks.{3 - compIdx}.resnets.{m.Groups[2].Value}.{MapResSuffix(m.Groups[3].Value)}";
        }
        m = s_vaeUpSample().Match(k);
        if (m.Success)
        {
            int compIdx = int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            return $"decoder.up_blocks.{3 - compIdx}.upsamplers.0.conv.{m.Groups[2].Value}";
        }
        return null;
    }

    private static string MapResSuffix(string s) =>
        s.StartsWith("nin_shortcut.", StringComparison.Ordinal)
            ? "conv_shortcut." + s["nin_shortcut.".Length..]
            : s;

    /// <summary>
    /// Diffusers' <c>AutoencoderKL</c> decoder stores the MidBlock self-attention as <c>to_q/to_k/to_v/to_out.0</c>
    /// while this plugin's decoder plan consumes canonical <c>query/key/value/proj_attn</c> names. Pass other
    /// decoder tensors through untouched.
    /// </summary>
    private static string NormalizeDecoderAttention(string k)
    {
        const string marker = ".attentions.";
        int idx = k.IndexOf(marker, StringComparison.Ordinal);
        if (idx < 0) return k;
        int dot = k.IndexOf('.', idx + marker.Length);
        if (dot < 0) return k;
        string head = k[..(dot + 1)];
        string tail = k[(dot + 1)..];
        if (tail.StartsWith("to_q.", StringComparison.Ordinal)) return head + "query." + tail["to_q.".Length..];
        if (tail.StartsWith("to_k.", StringComparison.Ordinal)) return head + "key." + tail["to_k.".Length..];
        if (tail.StartsWith("to_v.", StringComparison.Ordinal)) return head + "value." + tail["to_v.".Length..];
        if (tail.StartsWith("to_out.0.", StringComparison.Ordinal)) return head + "proj_attn." + tail["to_out.0.".Length..];
        return k;
    }

    private static string MapAttnSuffix(string s)
    {
        if (s.StartsWith("norm.", StringComparison.Ordinal)) return "group_norm." + s["norm.".Length..];
        if (s.StartsWith("q.", StringComparison.Ordinal)) return "query." + s["q.".Length..];
        if (s.StartsWith("k.", StringComparison.Ordinal)) return "key." + s["k.".Length..];
        if (s.StartsWith("v.", StringComparison.Ordinal)) return "value." + s["v.".Length..];
        if (s.StartsWith("proj_out.", StringComparison.Ordinal)) return "proj_attn." + s["proj_out.".Length..];
        return s;
    }
}
