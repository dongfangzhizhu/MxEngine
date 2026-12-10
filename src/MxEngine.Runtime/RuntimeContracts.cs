namespace MxEngine.Runtime;

/// <summary>
/// Device backend kind (AGENTS.md A-14). Phase 1 implements <see cref="Cuda"/> only.
/// </summary>
public enum DeviceKind
{
    /// <summary>NVIDIA CUDA GPU backend.</summary>
    Cuda = 0,
    /// <summary>Reserved CPU backend placeholder.</summary>
    Cpu = 1,
}

/// <summary>
/// Weight access provider interface (AGENTS.md A-32).
/// Phase 1 uses resident GPU weights; future phases may implement streaming/offload.
/// </summary>
public interface IWeightProvider
{
    /// <summary>Gets the model fingerprint associated with this weight provider.</summary>
    string ModelFingerprint { get; }
}
