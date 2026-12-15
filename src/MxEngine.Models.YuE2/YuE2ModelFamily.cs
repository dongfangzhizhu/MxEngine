using MxEngine.Models.Abstractions;

namespace MxEngine.Models.YuE2;

/// <summary>Model family descriptor for YuE2 3B Music Generation (AGENTS.md A-38, Audit P2-01).</summary>
public sealed class YuE2ModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "yue2_3b_music";
}
