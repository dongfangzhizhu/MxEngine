namespace MxEngine.Runtime;

/// <summary>
/// VRAM residency policy for multi-model pipelines (AGENTS.md A-21, A-23).
/// Video pipelines (e.g. LongCat-Video-Avatar 24+ GB, MiniMax-H3 33+ GB) exceed 24 GiB RTX 4090 VRAM
/// when loaded simultaneously, so <see cref="StageOnDemand"/> guarantees explicit stage-by-stage
/// eviction before loading the next stage's weights, avoiding silent WDDM system-RAM paging cliffs (A-23).
/// </summary>
public enum ResidencyPolicy
{
    /// <summary>Keep all loaded stages resident in VRAM simultaneously (default for MOSS-Image int8).</summary>
    AllResident = 0,

    /// <summary>Evict conflicting stages before loading a new stage so tracked VRAM stays within budget.</summary>
    StageOnDemand = 1,
}

/// <summary>Represents a stage-scoped GPU resource managed by <see cref="StageResidencyManager"/>.</summary>
public sealed record StageRegistration(
    string StageKey,
    long EstimatedVramBytes,
    IDisposable Resource);

/// <summary>
/// Deterministic stage-level VRAM residency coordinator (AGENTS.md A-21, A-23, C-18).
/// Tracks explicit byte budgets and evicts LRU stages before activating a new stage when
/// <see cref="Policy"/> is <see cref="ResidencyPolicy.StageOnDemand"/> or budget would be exceeded.
/// </summary>
public sealed class StageResidencyManager : IDisposable
{
    private readonly long _vramBudgetBytes;
    private readonly object _gate = new();
    private readonly LinkedList<StageRegistration> _lru = new();
    private readonly Dictionary<string, LinkedListNode<StageRegistration>> _byKey = new(StringComparer.Ordinal);
    private readonly List<string> _evictionLog = [];
    private long _residentBytes;
    private bool _disposed;

    /// <summary>Creates a new residency manager with an explicit VRAM budget in bytes.</summary>
    public StageResidencyManager(long vramBudgetBytes, ResidencyPolicy policy = ResidencyPolicy.StageOnDemand)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vramBudgetBytes);
        _vramBudgetBytes = vramBudgetBytes;
        Policy = policy;
    }

    /// <summary>Gets the active residency policy.</summary>
    public ResidencyPolicy Policy { get; }

    /// <summary>Gets the configured VRAM budget in bytes.</summary>
    public long VramBudgetBytes => _vramBudgetBytes;

    /// <summary>Gets the currently resident tracked VRAM bytes.</summary>
    public long ResidentBytes { get { lock (_gate) return _residentBytes; } }

    /// <summary>Gets the number of currently resident stages.</summary>
    public int ResidentCount { get { lock (_gate) return _byKey.Count; } }

    /// <summary>Gets a snapshot of the structured eviction history for C-18 observability.</summary>
    public IReadOnlyList<string> EvictionLog { get { lock (_gate) return _evictionLog.ToArray(); } }

    /// <summary>
    /// Ensures <paramref name="stageKey"/> is resident in VRAM, loading it via <paramref name="factory"/>
    /// if absent and evicting older stages first whenever required by <see cref="Policy"/> or budget.
    /// Rejects any single stage whose <paramref name="estimatedVramBytes"/> exceeds <see cref="VramBudgetBytes"/> (Audit P1-02).
    /// </summary>
    public T AcquireStage<T>(string stageKey, long estimatedVramBytes, Func<T> factory)
        where T : class, IDisposable
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stageKey);
        ArgumentNullException.ThrowIfNull(factory);
        ArgumentOutOfRangeException.ThrowIfNegative(estimatedVramBytes);

        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (estimatedVramBytes > _vramBudgetBytes)
            {
                throw new InvalidOperationException(
                    $"Stage '{stageKey}' requires {estimatedVramBytes} bytes, exceeding total VRAM budget {_vramBudgetBytes} bytes (Audit P1-02).");
            }

            if (_byKey.TryGetValue(stageKey, out LinkedListNode<StageRegistration>? existing))
            {
                _lru.Remove(existing);
                _lru.AddFirst(existing);
                return (T)existing.Value.Resource;
            }

            // Evict LRU stages until estimatedVramBytes fits within budget
            while (_lru.Last is not null &&
                   (_residentBytes + estimatedVramBytes > _vramBudgetBytes ||
                    (Policy == ResidencyPolicy.StageOnDemand && _residentBytes + estimatedVramBytes > (long)(_vramBudgetBytes * 0.90))))
            {
                EvictNodeUnlocked(_lru.Last, reason: "budget_stage_evict");
            }

            T resource = factory();
            var reg = new StageRegistration(stageKey, estimatedVramBytes, resource);
            LinkedListNode<StageRegistration> node = _lru.AddFirst(reg);
            _byKey[stageKey] = node;
            _residentBytes += estimatedVramBytes;
            return resource;
        }
    }

    /// <summary>Explicitly evicts a single stage by key if resident.</summary>
    public bool EvictStage(string stageKey, string reason = "explicit_evict")
    {
        lock (_gate)
        {
            if (_byKey.TryGetValue(stageKey, out LinkedListNode<StageRegistration>? node))
            {
                EvictNodeUnlocked(node, reason);
                return true;
            }
            return false;
        }
    }

    /// <summary>Evicts all currently resident stages, freeing all tracked GPU memory.</summary>
    public void EvictAll(string reason = "evict_all")
    {
        lock (_gate)
        {
            while (_lru.Last is not null)
            {
                EvictNodeUnlocked(_lru.Last, reason);
            }
        }
    }

    private void EvictNodeUnlocked(LinkedListNode<StageRegistration> node, string reason)
    {
        StageRegistration reg = node.Value;
        _lru.Remove(node);
        _byKey.Remove(reg.StageKey);
        _residentBytes = Math.Max(0, _residentBytes - reg.EstimatedVramBytes);
        _evictionLog.Add($"evict:{reg.StageKey}:{reg.EstimatedVramBytes}:{reason}");
        reg.Resource.Dispose();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            while (_lru.Last is not null)
            {
                EvictNodeUnlocked(_lru.Last, "manager_dispose");
            }
        }
    }
}
