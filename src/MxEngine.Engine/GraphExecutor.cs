using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Engine;

/// <summary>Directed edge connecting an upstream node output port to a downstream node input port.</summary>
public sealed record GraphEdge(string FromNodeId, string FromPort, string ToNodeId, string ToPort);

/// <summary>A node instance inside a versioned workflow graph (AGENTS.md A-49, A-53).</summary>
public sealed record GraphNodeInstance(
    string NodeId,
    INode Node,
    IReadOnlyDictionary<string, object?> StaticInputs);

/// <summary>Versioned DAG workflow definition (AGENTS.md C-21, A-53).</summary>
public sealed record WorkflowGraph(
    int FormatVersion,
    IReadOnlyList<GraphNodeInstance> Nodes,
    IReadOnlyList<GraphEdge> Edges);

/// <summary>Execution result containing per-node outputs and cache hit counters.</summary>
public sealed record GraphExecutionResult(
    IReadOnlyDictionary<string, IReadOnlyDictionary<string, object?>> Outputs,
    int ExecutedNodeCount,
    int CachedNodeCount);

/// <summary>
/// Reusable DAG workflow executor with topological sorting, cycle detection, pin-guarded refcounted LRU
/// eviction disposal, and strict collision-free input-signature caching (AGENTS.md A-49, A-51, A-52, Audit P0-4).
/// </summary>
public sealed class GraphExecutor : IDisposable
{
    private sealed class CacheEntry(string key, IReadOnlyDictionary<string, object?> outputs)
    {
        public string Key { get; } = key;
        public IReadOnlyDictionary<string, object?> Outputs { get; } = outputs;
        public int ActivePins;
        public bool Evicted;
        public bool Disposed;
    }

    private readonly object _cacheGate = new();
    private readonly int _maxCacheEntries;
    private readonly Dictionary<string, LinkedListNode<CacheEntry>> _cache = new(StringComparer.Ordinal);
    private readonly LinkedList<CacheEntry> _cacheLru = new();
    private readonly PortTypeRegistry _portRegistry;

    /// <summary>Initializes a new graph executor with an optional custom port type registry and bounded cache capacity (Audit P1-04).</summary>
    public GraphExecutor(PortTypeRegistry? portRegistry = null, int maxCacheEntries = 64)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxCacheEntries);
        _portRegistry = portRegistry ?? new PortTypeRegistry();
        _maxCacheEntries = maxCacheEntries;
    }

    /// <summary>Gets the current number of cached node outputs.</summary>
    public int CachedEntryCount
    {
        get { lock (_cacheGate) { return _cache.Count; } }
    }

    /// <summary>Clears all cached node outputs and disposes any unpinned <see cref="IDisposable"/> cached values (P0-4).</summary>
    public void ClearCache()
    {
        List<CacheEntry> toDispose = [];
        lock (_cacheGate)
        {
            foreach (CacheEntry entry in _cacheLru)
            {
                entry.Evicted = true;
                if (entry.ActivePins == 0 && !entry.Disposed)
                {
                    entry.Disposed = true;
                    toDispose.Add(entry);
                }
            }
            _cache.Clear();
            _cacheLru.Clear();
        }
        foreach (CacheEntry entry in toDispose)
        {
            DisposeOutputs(entry.Outputs);
        }
    }

    /// <inheritdoc />
    public void Dispose() => ClearCache();

    private static void DisposeOutputs(IReadOnlyDictionary<string, object?> outputs)
    {
        foreach (object? val in outputs.Values)
        {
            if (val is IDisposable disp)
            {
                try { disp.Dispose(); } catch { }
            }
        }
    }

    /// <summary>Executes all nodes in topological order, reusing cached outputs for deterministic nodes.</summary>
    public GraphExecutionResult Execute(
        WorkflowGraph graph,
        IReadOnlyDictionary<Type, object>? services = null,
        CancellationToken cancellationToken = default) =>
        Execute(graph, services, onNodeProgress: null, cancellationToken);

    /// <summary>
    /// Executes all nodes in topological order with optional per-node progress callback
    /// <c>(nodeId, completedOrCurrentIndex, totalNodes, fromCache)</c> (Audit P3-01).
    /// </summary>
    public GraphExecutionResult Execute(
        WorkflowGraph graph,
        IReadOnlyDictionary<Type, object>? services,
        Action<string, int, int, bool>? onNodeProgress,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(graph);
        if (graph.FormatVersion != 1)
        {
            throw new InvalidDataException($"Unsupported workflow format_version {graph.FormatVersion} (expected 1).");
        }

        var nodeMap = graph.Nodes.ToDictionary(static n => n.NodeId, StringComparer.Ordinal);
        var inDegree = graph.Nodes.ToDictionary(static n => n.NodeId, static _ => 0, StringComparer.Ordinal);
        var outgoing = graph.Nodes.ToDictionary(static n => n.NodeId, static _ => new List<GraphEdge>(), StringComparer.Ordinal);
        var incoming = graph.Nodes.ToDictionary(static n => n.NodeId, static _ => new List<GraphEdge>(), StringComparer.Ordinal);

        foreach (GraphEdge edge in graph.Edges)
        {
            if (!nodeMap.TryGetValue(edge.FromNodeId, out GraphNodeInstance? srcNode) ||
                !nodeMap.TryGetValue(edge.ToNodeId, out GraphNodeInstance? dstNode))
            {
                throw new InvalidOperationException($"Edge references unknown node: {edge.FromNodeId} -> {edge.ToNodeId}.");
            }

            PortDescriptor srcPort = srcNode.Node.Descriptor.Outputs.FirstOrDefault(p => p.Name == edge.FromPort)
                ?? throw new InvalidOperationException($"Unknown output port '{edge.FromPort}' on node '{edge.FromNodeId}'.");
            PortDescriptor dstPort = dstNode.Node.Descriptor.Inputs.FirstOrDefault(p => p.Name == edge.ToPort)
                ?? throw new InvalidOperationException($"Unknown input port '{edge.ToPort}' on node '{edge.ToNodeId}'.");

            if (!_portRegistry.AreCompatible(srcPort.PortType, dstPort.PortType))
            {
                throw new InvalidOperationException(
                    $"Incompatible port types: {edge.FromNodeId}.{edge.FromPort} ({srcPort.PortType}) -> {edge.ToNodeId}.{edge.ToPort} ({dstPort.PortType}).");
            }

            outgoing[edge.FromNodeId].Add(edge);
            incoming[edge.ToNodeId].Add(edge);
            inDegree[edge.ToNodeId]++;
        }

        // Kahn's topological sort
        var queue = new Queue<string>(inDegree.Where(static kv => kv.Value == 0).Select(static kv => kv.Key));
        var order = new List<string>(graph.Nodes.Count);
        while (queue.Count > 0)
        {
            string id = queue.Dequeue();
            order.Add(id);
            foreach (GraphEdge e in outgoing[id])
            {
                inDegree[e.ToNodeId]--;
                if (inDegree[e.ToNodeId] == 0) queue.Enqueue(e.ToNodeId);
            }
        }

        if (order.Count != graph.Nodes.Count)
        {
            throw new InvalidOperationException("Workflow graph contains a cycle.");
        }

        var allOutputs = new Dictionary<string, IReadOnlyDictionary<string, object?>>(StringComparer.Ordinal);
        var signatures = new Dictionary<string, string>(StringComparer.Ordinal);
        var pinnedEntries = new List<CacheEntry>();
        int executed = 0;
        int cached = 0;

        try
        {
            for (int nodeIdx = 0; nodeIdx < order.Count; nodeIdx++)
            {
                string nodeId = order[nodeIdx];
                cancellationToken.ThrowIfCancellationRequested();
                GraphNodeInstance inst = nodeMap[nodeId];
                var inputs = new Dictionary<string, object?>(inst.StaticInputs, StringComparer.Ordinal);
                foreach (GraphEdge e in incoming[nodeId])
                {
                    inputs[e.ToPort] = allOutputs[e.FromNodeId][e.FromPort];
                }

                string signature = ComputeInputSignature(inst, incoming[nodeId], signatures);
                signatures[nodeId] = signature;

                NodeDescriptor desc = inst.Node.Descriptor;
                if (desc.IsDeterministic && !desc.HasSideEffects)
                {
                    CacheEntry? hit = null;
                    lock (_cacheGate)
                    {
                        if (_cache.TryGetValue(signature, out LinkedListNode<CacheEntry>? hitNode) &&
                            !HoldsResource(hitNode.Value.Outputs))
                        {
                            _cacheLru.Remove(hitNode);
                            _cacheLru.AddFirst(hitNode);
                            hitNode.Value.ActivePins++;
                            hit = hitNode.Value;
                        }
                    }
                    if (hit is not null)
                    {
                        pinnedEntries.Add(hit);
                        allOutputs[nodeId] = hit.Outputs;
                        cached++;
                        onNodeProgress?.Invoke(nodeId, nodeIdx + 1, order.Count, true);
                        continue;
                    }
                }

                onNodeProgress?.Invoke(nodeId, nodeIdx + 1, order.Count, false);
                IReadOnlyDictionary<Type, object>? nodeServices = services;
                if (services is not null &&
                    services.TryGetValue(typeof(INodeGpuComputeScopeResolver), out object? rawResolver) &&
                    rawResolver is INodeGpuComputeScopeResolver scopeResolver)
                {
                    var scoped = new Dictionary<Type, object>(services);
                    scoped[typeof(IGpuComputeService)] = scopeResolver.ResolveForNodeType(desc.TypeId);
                    nodeServices = scoped;
                }
                var ctx = new NodeExecutionContext(inputs, nodeServices, cancellationToken);
                IReadOnlyDictionary<string, object?> result = inst.Node.Execute(ctx);
                allOutputs[nodeId] = result;
                // P0-1 & P0-4: NEVER cache node outputs holding GPU/model resource handles; evict LRU safely with pin-guarded disposal!
                if (desc.IsDeterministic && !desc.HasSideEffects && !HoldsResource(result))
                {
                    List<CacheEntry>? evictedToDispose = null;
                    lock (_cacheGate)
                    {
                        while (_cacheLru.Count >= _maxCacheEntries && _cacheLru.Last is not null)
                        {
                            LinkedListNode<CacheEntry> oldest = _cacheLru.Last;
                            _cacheLru.RemoveLast();
                            _cache.Remove(oldest.Value.Key);
                            oldest.Value.Evicted = true;
                            if (oldest.Value.ActivePins == 0 && !oldest.Value.Disposed)
                            {
                                oldest.Value.Disposed = true;
                                (evictedToDispose ??= []).Add(oldest.Value);
                            }
                        }
                        var entry = new CacheEntry(signature, result);
                        var newNode = _cacheLru.AddFirst(entry);
                        _cache[signature] = newNode;
                    }
                    if (evictedToDispose is not null)
                    {
                        foreach (CacheEntry evicted in evictedToDispose)
                        {
                            DisposeOutputs(evicted.Outputs);
                        }
                    }
                }
                executed++;
            }
        }
        finally
        {
            if (pinnedEntries.Count > 0)
            {
                List<CacheEntry>? deferredToDispose = null;
                lock (_cacheGate)
                {
                    foreach (CacheEntry pinned in pinnedEntries)
                    {
                        if (pinned.ActivePins > 0) pinned.ActivePins--;
                        if (pinned.Evicted && pinned.ActivePins == 0 && !pinned.Disposed)
                        {
                            pinned.Disposed = true;
                            (deferredToDispose ??= []).Add(pinned);
                        }
                    }
                }
                if (deferredToDispose is not null)
                {
                    foreach (CacheEntry disp in deferredToDispose)
                    {
                        DisposeOutputs(disp.Outputs);
                    }
                }
            }
        }

        return new GraphExecutionResult(allOutputs, executed, cached);
    }

    /// <summary>
    /// Returns true if any output value holds a GPU/model resource handle whose lifecycle is managed by the host
    /// LRU/lease arbiter rather than the graph execution cache (P0-1: prevents returning disposed handles on A->B->A).
    /// </summary>
    private static bool HoldsResource(IReadOnlyDictionary<string, object?> outputs)
    {
        foreach (object? val in outputs.Values)
        {
            if (val is IModelHandle or IVaeHandle or ITextEncoderHandle or IAudioEncoderHandle
                or IAudioVaeHandle or ITextGenerationHandle or IModelBundle
                or IGpuBuffer or IGpuWeightStore or IGpuWeightPatch or IGpuPlan or IGpuCompiledMxGraph)
            {
                return true;
            }
        }
        return false;
    }

    private static string ComputeInputSignature(
        GraphNodeInstance inst,
        List<GraphEdge> incomingEdges,
        Dictionary<string, string> upstreamSignatures)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.UTF8.GetBytes($"{inst.Node.Descriptor.TypeId}@{inst.Node.Descriptor.Version}|"));
        foreach (KeyValuePair<string, object?> kv in inst.StaticInputs.OrderBy(static k => k.Key, StringComparer.Ordinal))
        {
            sha.AppendData(Encoding.UTF8.GetBytes($"{kv.Key}="));
            AppendCanonicalValue(sha, kv.Value);
            sha.AppendData(";"u8);
        }
        foreach (GraphEdge e in incomingEdges.OrderBy(static x => x.ToPort, StringComparer.Ordinal))
        {
            sha.AppendData(Encoding.UTF8.GetBytes($"{e.ToPort}<-{upstreamSignatures[e.FromNodeId]}:{e.FromPort};"));
        }
        return Convert.ToHexString(sha.GetHashAndReset());
    }

    /// <summary>
    /// Strict collision-free structural canonical hashing for static input values (Audit P0-1, P0-4).
    /// Fails fast with <see cref="NotSupportedException"/> on unrecognized custom reference types instead of
    /// silently falling back to <c>object.ToString()</c> (which collides on type name!).
    /// </summary>
    private static void AppendCanonicalValue(IncrementalHash sha, object? value)
    {
        Span<byte> numBuf = stackalloc byte[16];
        switch (value)
        {
            case null:
                sha.AppendData("<null>"u8);
                break;
            case ICanonicalHashable hashable:
                sha.AppendData(Encoding.UTF8.GetBytes($"canon({hashable.GetType().FullName}):"));
                hashable.WriteCanonicalHash(bytes => sha.AppendData(bytes));
                break;
            case string s:
                sha.AppendData("str:"u8);
                sha.AppendData(Encoding.UTF8.GetBytes(s));
                TryAppendFileFingerprint(sha, s);
                break;
            case bool b:
                sha.AppendData(b ? "bool:1"u8 : "bool:0"u8);
                break;
            case byte u8:
                sha.AppendData("u8:"u8);
                numBuf[0] = u8;
                sha.AppendData(numBuf[..1]);
                break;
            case sbyte i8:
                sha.AppendData("i8:"u8);
                numBuf[0] = unchecked((byte)i8);
                sha.AppendData(numBuf[..1]);
                break;
            case short i16:
                sha.AppendData("i16:"u8);
                BinaryPrimitives.WriteInt16LittleEndian(numBuf, i16);
                sha.AppendData(numBuf[..2]);
                break;
            case ushort u16:
                sha.AppendData("u16:"u8);
                BinaryPrimitives.WriteUInt16LittleEndian(numBuf, u16);
                sha.AppendData(numBuf[..2]);
                break;
            case int i32:
                sha.AppendData("i32:"u8);
                BinaryPrimitives.WriteInt32LittleEndian(numBuf, i32);
                sha.AppendData(numBuf[..4]);
                break;
            case uint u32:
                sha.AppendData("u32:"u8);
                BinaryPrimitives.WriteUInt32LittleEndian(numBuf, u32);
                sha.AppendData(numBuf[..4]);
                break;
            case long i64:
                sha.AppendData("i64:"u8);
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, i64);
                sha.AppendData(numBuf[..8]);
                break;
            case ulong u64:
                sha.AppendData("u64:"u8);
                BinaryPrimitives.WriteUInt64LittleEndian(numBuf, u64);
                sha.AppendData(numBuf[..8]);
                break;
            case float f32:
                sha.AppendData("f32:"u8);
                BinaryPrimitives.WriteInt32LittleEndian(numBuf, BitConverter.SingleToInt32Bits(f32));
                sha.AppendData(numBuf[..4]);
                break;
            case double f64:
                sha.AppendData("f64:"u8);
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, BitConverter.DoubleToInt64Bits(f64));
                sha.AppendData(numBuf[..8]);
                break;
            case decimal dec:
                sha.AppendData("dec:"u8);
                sha.AppendData(Encoding.UTF8.GetBytes(dec.ToString(CultureInfo.InvariantCulture)));
                break;
            case char ch:
                sha.AppendData("ch:"u8);
                BinaryPrimitives.WriteUInt16LittleEndian(numBuf, ch);
                sha.AppendData(numBuf[..2]);
                break;
            case Guid guid:
                sha.AppendData("guid:"u8);
                guid.TryWriteBytes(numBuf);
                sha.AppendData(numBuf);
                break;
            case DateTime dt:
                sha.AppendData("dt:"u8);
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, dt.ToUniversalTime().Ticks);
                sha.AppendData(numBuf[..8]);
                break;
            case DateTimeOffset dto:
                sha.AppendData("dto:"u8);
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, dto.UtcTicks);
                sha.AppendData(numBuf[..8]);
                break;
            case TimeSpan ts:
                sha.AppendData("ts:"u8);
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, ts.Ticks);
                sha.AppendData(numBuf[..8]);
                break;
            case Enum e:
                sha.AppendData(Encoding.UTF8.GetBytes($"enum({e.GetType().FullName}):"));
                BinaryPrimitives.WriteInt64LittleEndian(numBuf, Convert.ToInt64(e, CultureInfo.InvariantCulture));
                sha.AppendData(numBuf[..8]);
                break;
            case JsonNode jn:
                sha.AppendData("json:"u8);
                sha.AppendData(Encoding.UTF8.GetBytes(jn.ToJsonString()));
                break;
            case JsonElement je:
                sha.AppendData("je:"u8);
                sha.AppendData(Encoding.UTF8.GetBytes(je.GetRawText()));
                break;
            case SamplerOptions so:
                sha.AppendData(Encoding.UTF8.GetBytes($"sampler({so.SamplerName}|{so.Scheduler}|{BitConverter.SingleToInt32Bits(so.Shift)}|{BitConverter.SingleToInt32Bits(so.Denoise)})"));
                break;
            case LatentFormatInfo lf:
                sha.AppendData(Encoding.UTF8.GetBytes($"latfmt({lf.ModelFamilyId}|{lf.Channels}|{lf.SpatialDownsampleFactor}|{lf.HasTemporalDimension}|{BitConverter.SingleToInt32Bits(lf.ScaleFactor)}|{BitConverter.SingleToInt32Bits(lf.ShiftFactor)})"));
                break;
            case ImagePayload img:
                sha.AppendData(Encoding.UTF8.GetBytes($"img({img.BatchSize}x{img.Height}x{img.Width}):"));
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(img.DataNhwc.AsSpan()));
                break;
            case LatentPayload lat:
                sha.AppendData(Encoding.UTF8.GetBytes($"lat({lat.BatchSize}x{lat.Height}x{lat.Width}):"));
                AppendCanonicalValue(sha, lat.Format);
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(lat.Data.AsSpan()));
                if (lat.Metadata is not null) AppendCanonicalValue(sha, lat.Metadata);
                break;
            case ConditioningPayload cond:
                sha.AppendData(Encoding.UTF8.GetBytes($"cond({cond.SequenceLength}x{cond.HiddenDim}):"));
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(cond.HiddenStatesBf16.AsSpan()));
                sha.AppendData(cond.AttentionMask);
                if (cond.Metadata is not null) AppendCanonicalValue(sha, cond.Metadata);
                break;
            case AudioPayload audio:
                sha.AppendData(Encoding.UTF8.GetBytes($"aud({audio.SampleRate}x{audio.Channels}):"));
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(audio.SamplesInterleaved.AsSpan()));
                break;
            case AudioConditioningPayload ac:
                sha.AppendData(Encoding.UTF8.GetBytes($"acond({ac.FrameCount}x{ac.HiddenDim}):"));
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ac.Features.AsSpan()));
                break;
            case VideoPayload vid:
                sha.AppendData(Encoding.UTF8.GetBytes($"vid({vid.FrameCount}x{vid.Height}x{vid.Width}@{BitConverter.SingleToInt32Bits(vid.Fps)}):"));
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(vid.FramesNhwc.AsSpan()));
                if (vid.Audio is not null) AppendCanonicalValue(sha, vid.Audio);
                break;
            case IModelHandle mh:
                sha.AppendData(Encoding.UTF8.GetBytes($"model({mh.GetType().FullName}|{mh.ArchitectureId}|{mh.Fingerprint})"));
                break;
            case IVaeHandle vh:
                sha.AppendData(Encoding.UTF8.GetBytes($"vae({vh.GetType().FullName}|{vh.Fingerprint})"));
                break;
            case ITextEncoderHandle teh:
                sha.AppendData(Encoding.UTF8.GetBytes($"te({teh.GetType().FullName}|{teh.Fingerprint})"));
                break;
            case IAudioEncoderHandle aeh:
                sha.AppendData(Encoding.UTF8.GetBytes($"ae({aeh.GetType().FullName}|{aeh.Fingerprint})"));
                break;
            case IAudioVaeHandle avh:
                sha.AppendData(Encoding.UTF8.GetBytes($"avae({avh.GetType().FullName}|{avh.Fingerprint})"));
                break;
            case ITextGenerationHandle tgh:
                sha.AppendData(Encoding.UTF8.GetBytes($"tgh({tgh.GetType().FullName}|{tgh.Fingerprint})"));
                break;
            case IModelBundle mb:
                sha.AppendData(Encoding.UTF8.GetBytes($"bundle({mb.GetType().FullName}|{mb.Fingerprint})"));
                break;
            case byte[] bytes:
                sha.AppendData("b[]:"u8);
                sha.AppendData(bytes);
                break;
            case float[] floats:
                sha.AppendData("f[]:"u8);
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(floats.AsSpan()));
                break;
            case ushort[] ushorts:
                sha.AppendData("u16[]:"u8);
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ushorts.AsSpan()));
                break;
            case int[] ints:
                sha.AppendData("i32[]:"u8);
                sha.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ints.AsSpan()));
                break;
            case Array arr:
                sha.AppendData(Encoding.UTF8.GetBytes($"arr({arr.GetType().Name}:{arr.Length})["));
                for (int i = 0; i < arr.Length; i++)
                {
                    AppendCanonicalValue(sha, arr.GetValue(i));
                    sha.AppendData(","u8);
                }
                sha.AppendData("]"u8);
                break;
            case IReadOnlyDictionary<string, object?> dict:
                sha.AppendData("dict{"u8);
                foreach (KeyValuePair<string, object?> kv in dict.OrderBy(static x => x.Key, StringComparer.Ordinal))
                {
                    sha.AppendData(Encoding.UTF8.GetBytes(kv.Key));
                    sha.AppendData("="u8);
                    AppendCanonicalValue(sha, kv.Value);
                    sha.AppendData(";"u8);
                }
                sha.AppendData("}"u8);
                break;
            default:
                throw new NotSupportedException(
                    $"Static input of type '{value.GetType().FullName}' cannot be canonically hashed for GraphExecutor caching. " +
                    $"Implement {nameof(ICanonicalHashable)} or use primitive/supported types (Audit P0-4).");
        }
    }

    private static void TryAppendFileFingerprint(IncrementalHash sha, string candidate)
    {
        if (string.IsNullOrWhiteSpace(candidate) || candidate.Length > 1024 || candidate.IndexOfAny(['\0', '\r', '\n']) >= 0)
        {
            return;
        }
        try
        {
            if (File.Exists(candidate))
            {
                var info = new FileInfo(candidate);
                sha.AppendData(Encoding.UTF8.GetBytes($"|file:{info.Length}:{info.LastWriteTimeUtc.Ticks}"));
            }
        }
        catch
        {
            // Non-path strings or inaccessible paths simply hash their string value.
        }
    }
}
