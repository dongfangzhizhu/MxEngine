namespace MxEngine.Nodes.Sdk;

/// <summary>Delegate receiving canonical byte chunks for collision-free hashing (Audit P0-4).</summary>
public delegate void CanonicalHashWriter(ReadOnlySpan<byte> bytes);

/// <summary>
/// Explicit canonical serialization contract for custom static node inputs used in
/// <c>GraphExecutor</c> SHA-256 cache keys (Audit P0-4: eliminates silent <c>object.ToString()</c> collisions).
/// </summary>
public interface ICanonicalHashable
{
    /// <summary>Writes deterministic, collision-free canonical bytes representing this value's full state.</summary>
    void WriteCanonicalHash(CanonicalHashWriter writeBytes);
}

/// <summary>
/// Immutable model identity reference passed across nodes and cached safely in graph executors without
/// holding raw GPU buffer ownership (P2-1, P0-1).
/// </summary>
public sealed record ModelRef(
    string ComponentKind,
    string FilePath,
    string Fingerprint,
    string ArchitectureId);

/// <summary>
/// Reference-counted lease protecting an active GPU resource from LRU/VRAM eviction until all borrowers
/// dispose their leases (P2-1, P3-5).
/// </summary>
public sealed class ResourceLease<T> : IDisposable
    where T : class
{
    private readonly Action _onRelease;
    private int _released;

    /// <summary>Creates a new active lease over <paramref name="resource"/> with a release callback.</summary>
    public ResourceLease(T resource, Action onRelease)
    {
        Value = resource ?? throw new ArgumentNullException(nameof(resource));
        _onRelease = onRelease ?? throw new ArgumentNullException(nameof(onRelease));
    }

    /// <summary>Gets the leased resource instance.</summary>
    public T Value { get; }

    /// <summary>Gets whether this lease has been released.</summary>
    public bool IsReleased => Volatile.Read(ref _released) != 0;

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _released, 1) == 0)
        {
            _onRelease();
        }
    }
}
