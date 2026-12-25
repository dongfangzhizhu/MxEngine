using System.Text;
using System.Text.Json;
using MxEngine.Interop;

namespace MxEngine.Models.MossImage;

/// <summary>
/// Parsed per-layer quantization descriptor from a <c>*.comfy_quant</c> UTF-8 JSON tensor
/// (AGENTS.md A-34, A-36, V-10, ADR-0001).
/// </summary>
public sealed record LayerQuantMetadata(
    MxQuantScheme Scheme,
    string FormatName,
    bool ConvRotEnabled,
    int ConvRotGroupSize,
    int GroupSize);

/// <summary>
/// Strict parser for per-layer quantization metadata. Throws on unknown or corrupt schemas (AGENTS.md A-36).
/// </summary>
public static class QuantMetadataParser
{
    /// <summary>Parses raw UTF-8 JSON bytes from a <c>*.comfy_quant</c> tensor.</summary>
    public static LayerQuantMetadata Parse(ReadOnlySpan<byte> utf8Json, string tensorName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(tensorName);
        if (utf8Json.IsEmpty)
        {
            throw new InvalidDataException($"Empty quantization metadata for '{tensorName}'.");
        }

        string json = Encoding.UTF8.GetString(utf8Json);
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"Expected JSON object in '{tensorName}', got {root.ValueKind}.");
        }

        if (!root.TryGetProperty("format", out JsonElement formatElem) || formatElem.ValueKind != JsonValueKind.String)
        {
            throw new InvalidDataException($"Missing required string 'format' in '{tensorName}'.");
        }

        string format = formatElem.GetString()!;
        bool convRot = root.TryGetProperty("convrot", out JsonElement crElem) && crElem.GetBoolean();
        int convRotGroupSize = root.TryGetProperty("convrot_groupsize", out JsonElement crGsElem)
            ? crGsElem.GetInt32()
            : 0;
        int groupSize = root.TryGetProperty("group_size", out JsonElement gsElem)
            ? gsElem.GetInt32()
            : 0;

        MxQuantScheme scheme = format switch
        {
            "int8_tensorwise" when convRot && convRotGroupSize == 256 => MxQuantScheme.Int8ConvRot,
            "asym_w4a8_int8" when convRot && convRotGroupSize == 256 && groupSize == 16 => MxQuantScheme.AsymW4A8Int8,
            _ => throw new InvalidDataException(
                $"Unsupported or invalid quantization metadata in '{tensorName}': format='{format}', convrot={convRot}, convrot_groupsize={convRotGroupSize}, group_size={groupSize}."),
        };

        return new LayerQuantMetadata(scheme, format, convRot, convRotGroupSize, groupSize);
    }
}
