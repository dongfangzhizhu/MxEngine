namespace MxEngine.Runtime;

/// <summary>
/// Reference-counted runtime lease protecting an active GPU resource from LRU/VRAM eviction until all borrowers
/// dispose their leases (P2-1, P3-5, AGENTS.md A-01 L1-isolated).
/// </summary>
public sealed class RuntimeLease<T> : IDisposable
    where T : class
{
    private readonly Action _onRelease;
    private int _released;

    /// <summary>Creates a new active lease over <paramref name="resource"/> with a release callback.</summary>
    public RuntimeLease(T resource, Action onRelease)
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

/// <summary>
/// Thread-safe byte-budgeted LRU cache with active reference-counted lease protection (P2-1, P3-5, AGENTS.md A-50).
/// Entries with active <see cref="RuntimeLease{T}"/> borrowers are pinned and CANNOT be evicted until all leases
/// are released. Once idle, entries are evicted in least-recently-used order only when total resident bytes exceed
/// the configured VRAM budget (eliminating artificial <c>capacity=1</c> model thrashing when VRAM headroom allows).
/// </summary>
public sealed class ByteBudgetLruCache<TKey, TValue> : IDisposable
    where TKey : notnull
    where TValue : class
{
    private sealed class Entry(TKey key, TValue value, ulong sizeBytes)
    {
        public TKey Key { get; } = key;
        public TValue Value { get; } = value;
        public ulong SizeBytes { get; } = sizeBytes;
        public int ActiveLeaseCount;
        public LinkedListNode<Entry>? LruNode;
    }

    private readonly ulong _maxBytes;
    private readonly object _gate = new();
    private readonly Dictionary<TKey, Entry> _map;
    private readonly LinkedList<Entry> _lru = new();
    private ulong _currentBytes;
    private bool _disposed;

    /// <summary>Creates a byte-budgeted LRU cache with the specified maximum resident byte budget.</summary>
    public ByteBudgetLruCache(ulong maxBytes, IEqualityComparer<TKey>? comparer = null)
    {
        if (maxBytes == 0) throw new ArgumentOutOfRangeException(nameof(maxBytes), "Max bytes must be positive.");
        _maxBytes = maxBytes;
        _map = new Dictionary<TKey, Entry>(comparer);
    }

    /// <summary>Gets the configured maximum byte budget.</summary>
    public ulong MaxBytes => _maxBytes;

    /// <summary>Gets the total resident bytes across all cached entries.</summary>
    public ulong CurrentBytes { get { lock (_gate) return _currentBytes; } }

    /// <summary>Gets the current number of cached entries.</summary>
    public int Count { get { lock (_gate) return _map.Count; } }

    /// <summary>Gets the total number of evicted entries.</summary>
    public long EvictionCount { get; private set; }

    /// <summary>
    /// Acquires a pinned <see cref="RuntimeLease{TValue}"/> for <paramref name="key"/>, invoking
    /// <paramref name="factory"/> on a cache miss after evicting idle unleased entries to fit within budget.
    /// </summary>
    public RuntimeLease<TValue> Acquire(TKey key, ulong estimatedBytes, Func<TKey, (TValue Value, ulong ActualBytes)> factory)
    {
        ArgumentNullException.ThrowIfNull(factory);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_map.TryGetValue(key, out Entry? existing))
            {
                PromoteUnlocked(existing);
                existing.ActiveLeaseCount++;
                return new RuntimeLease<TValue>(existing.Value, () => ReleaseLease(existing));
            }

            EvictIdleUntilFitsUnlocked(estimatedBytes);

            (TValue created, ulong actualBytes) = factory(key);
            ulong trackedBytes = actualBytes > 0 ? actualBytes : Math.Max(1UL, estimatedBytes);
            var entry = new Entry(key, created, trackedBytes) { ActiveLeaseCount = 1 };
            entry.LruNode = _lru.AddFirst(entry);
            _map[key] = entry;
            _currentBytes += trackedBytes;

            EvictIdleOverBudgetUnlocked();
            return new RuntimeLease<TValue>(created, () => ReleaseLease(entry));
        }
    }

    /// <summary>Evicts idle unleased entries until at least <paramref name="bytesToFree"/> bytes are reclaimed (or no idle entries remain).</summary>
    public ulong EvictIdleBytes(ulong bytesToFree)
    {
        lock (_gate)
        {
            if (_disposed) return 0UL;
            ulong freed = 0UL;
            LinkedListNode<Entry>? node = _lru.Last;
            while (node is not null && freed < bytesToFree)
            {
                LinkedListNode<Entry>? prev = node.Previous;
                if (node.Value.ActiveLeaseCount == 0)
                {
                    freed += EvictNodeUnlocked(node);
                }
                node = prev;
            }
            return freed;
        }
    }

    /// <summary>Evicts all currently unleased idle entries.</summary>
    public ulong ClearIdle() => EvictIdleBytes(ulong.MaxValue);

    private void ReleaseLease(Entry entry)
    {
        lock (_gate)
        {
            if (entry.ActiveLeaseCount > 0) entry.ActiveLeaseCount--;
            if (_disposed && entry.ActiveLeaseCount == 0 && entry.LruNode is not null)
            {
                EvictNodeUnlocked(entry.LruNode);
            }
            else if (!_disposed)
            {
                EvictIdleOverBudgetUnlocked();
            }
        }
    }

    private void PromoteUnlocked(Entry entry)
    {
        if (entry.LruNode is not null)
        {
            _lru.Remove(entry.LruNode);
            _lru.AddFirst(entry.LruNode);
        }
    }

    private void EvictIdleUntilFitsUnlocked(ulong incomingBytes)
    {
        LinkedListNode<Entry>? node = _lru.Last;
        while (node is not null && _currentBytes + incomingBytes > _maxBytes)
        {
            LinkedListNode<Entry>? prev = node.Previous;
            if (node.Value.ActiveLeaseCount == 0)
            {
                EvictNodeUnlocked(node);
            }
            node = prev;
        }
    }

    private void EvictIdleOverBudgetUnlocked()
    {
        LinkedListNode<Entry>? node = _lru.Last;
        while (node is not null && _currentBytes > _maxBytes)
        {
            LinkedListNode<Entry>? prev = node.Previous;
            if (node.Value.ActiveLeaseCount == 0)
            {
                EvictNodeUnlocked(node);
            }
            node = prev;
        }
    }

    private ulong EvictNodeUnlocked(LinkedListNode<Entry> node)
    {
        Entry e = node.Value;
        _lru.Remove(node);
        e.LruNode = null;
        _map.Remove(e.Key);
        _currentBytes = _currentBytes >= e.SizeBytes ? _currentBytes - e.SizeBytes : 0UL;
        EvictionCount++;
        if (e.Value is IDisposable disp)
        {
            disp.Dispose();
        }
        return e.SizeBytes;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            LinkedListNode<Entry>? node = _lru.Last;
            while (node is not null)
            {
                LinkedListNode<Entry>? prev = node.Previous;
                if (node.Value.ActiveLeaseCount == 0)
                {
                    EvictNodeUnlocked(node);
                }
                node = prev;
            }
        }
    }
}
