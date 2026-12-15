using MxEngine.Models.Abstractions;

namespace MxEngine.Models.ZImage;

/// <summary>Model family descriptor for Z-Image (V6 / ControlNet / Nunchaku, AGENTS.md A-38, Audit P2-01).</summary>
public sealed class ZImageModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "z_image_nitrofusion2";
}
