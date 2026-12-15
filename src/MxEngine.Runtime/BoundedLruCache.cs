namespace MxEngine.Runtime;

/// <summary>
/// Deterministic token-length bucketing helper preventing unbounded CUDA Graph recompilation
/// across varying prompt lengths (Audit P0-01).
/// </summary>
public static class TokenLengthBucketer
{
    private static readonly int[] Buckets = [64, 128, 256, 512, 1024, 2048, 4096];

    /// <summary>Rounds <paramref name="actualLength"/> up to the nearest fixed bucket size.</summary>
    public static int Bucketize(int actualLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(actualLength);
        foreach (int b in Buckets)
        {
            if (actualLength <= b) return b;
        }
        // Round up to next multiple of 512 above 4096
        return ((actualLength + 511) / 512) * 512;
    }
}

/// <summary>
/// Thread-safe bounded LRU cache that deterministically invokes <see cref="IDisposable.Dispose"/>
/// on evicted entries to prevent GPU/host memory leaks (Audit P0-01, P0-02, P1-04).
/// </summary>
public sealed class BoundedLruCache<TKey, TValue> : IDisposable
    where TKey : notnull
{
    private readonly int _capacity;
    private readonly object _gate = new();
    private readonly Dictionary<TKey, LinkedListNode<(TKey Key, TValue Value)>> _map;
    private readonly LinkedList<(TKey Key, TValue Value)> _lru = new();
    private bool _disposed;

    /// <summary>Creates a bounded LRU cache with the specified maximum capacity.</summary>
    public BoundedLruCache(int capacity, IEqualityComparer<TKey>? comparer = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        _capacity = capacity;
        _map = new Dictionary<TKey, LinkedListNode<(TKey, TValue)>>(capacity, comparer);
    }

    /// <summary>Gets the configured maximum entry count.</summary>
    public int Capacity => _capacity;

    /// <summary>Gets the current number of cached entries.</summary>
    public int Count
    {
        get { lock (_gate) return _map.Count; }
    }

    /// <summary>Gets the total number of evicted entries since creation.</summary>
    public long EvictionCount { get; private set; }

    /// <summary>Attempts to retrieve an entry, promoting it to most-recently-used.</summary>
    public bool TryGet(TKey key, out TValue value)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_map.TryGetValue(key, out LinkedListNode<(TKey Key, TValue Value)>? node))
            {
                _lru.Remove(node);
                _lru.AddFirst(node);
                value = node.Value.Value;
                return true;
            }
            value = default!;
            return false;
        }
    }

    /// <summary>
    /// Gets an existing entry or creates and inserts a new one via <paramref name="factory"/>,
    /// evicting and disposing the least-recently-used entry when at capacity.
    /// </summary>
    public TValue GetOrAdd(TKey key, Func<TKey, TValue> factory)
    {
        ArgumentNullException.ThrowIfNull(factory);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_map.TryGetValue(key, out LinkedListNode<(TKey Key, TValue Value)>? existing))
            {
                _lru.Remove(existing);
                _lru.AddFirst(existing);
                return existing.Value.Value;
            }

            // Evict BEFORE invoking factory so GPU memory is freed before allocating the new Plan/WeightPatch!
            while (_lru.Count >= _capacity && _lru.Last is not null)
            {
                EvictLastUnlocked();
            }

            TValue created = factory(key);
            var node = _lru.AddFirst((key, created));
            _map[key] = node;
            return created;
        }
    }

    /// <summary>Inserts or replaces an entry, disposing any replaced or evicted <see cref="IDisposable"/> value.</summary>
    public void Set(TKey key, TValue value)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_map.TryGetValue(key, out LinkedListNode<(TKey Key, TValue Value)>? existing))
            {
                _lru.Remove(existing);
                _map.Remove(key);
                if (!ReferenceEquals(existing.Value.Value, value) && existing.Value.Value is IDisposable oldDisp)
                {
                    oldDisp.Dispose();
                }
            }

            while (_lru.Count >= _capacity && _lru.Last is not null)
            {
                EvictLastUnlocked();
            }

            var node = _lru.AddFirst((key, value));
            _map[key] = node;
        }
    }

    /// <summary>Clears all entries and disposes any <see cref="IDisposable"/> values.</summary>
    public void Clear()
    {
        lock (_gate)
        {
            while (_lru.Last is not null)
            {
                EvictLastUnlocked();
            }
        }
    }

    private void EvictLastUnlocked()
    {
        LinkedListNode<(TKey Key, TValue Value)>? last = _lru.Last;
        if (last is null) return;
        _lru.RemoveLast();
        _map.Remove(last.Value.Key);
        EvictionCount++;
        if (last.Value.Value is IDisposable disp)
        {
            disp.Dispose();
        }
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
                EvictLastUnlocked();
            }
        }
    }
}
