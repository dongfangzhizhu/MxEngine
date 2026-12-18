using MxEngine.Models.Abstractions;

namespace MxEngine.Models.AceMusic;

/// <summary>Model family descriptor for ACE-Music-V1-Flash (AGENTS.md A-38, ADR-0005).</summary>
public sealed class AceMusicModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "ace_music_v1_flash";
}
