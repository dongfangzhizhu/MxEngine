using MxEngine.Models.Abstractions;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>Model family descriptor for LongCat-Video-Avatar 1.6 (AGENTS.md A-38, Audit P2-01).</summary>
public sealed class LongCatAvatarModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "longcat_avatar_1_6";
}
