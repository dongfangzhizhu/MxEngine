using MxEngine.Models.Abstractions;

namespace MxEngine.Models.QwenImage;

/// <summary>Model family descriptor for Qwen-Image 2.1 / 2.1-V4 (AGENTS.md A-38, Audit P2-01).</summary>
public sealed class QwenImageModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "qwen_image_2_1";
}
