namespace MxEngine.Models.Abstractions;

/// <summary>
/// Latent tensor format metadata carried by <c>LATENT</c> ports (AGENTS.md A-16).
/// </summary>
public sealed record LatentFormat(
    string ModelFamilyId,
    int Channels,
    int SpatialDownsampleFactor,
    bool HasTemporalDimension,
    float ScaleFactor,
    float ShiftFactor);

/// <summary>
/// Model family registration contract (AGENTS.md A-38, A-39).
/// </summary>
public interface IModelFamily
{
    /// <summary>Gets the unique architecture identifier.</summary>
    string ArchitectureId { get; }
}
