using System.Security.Cryptography;
using System.Text;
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
/// Reusable DAG workflow executor with topological sorting, cycle detection, and
/// node-version + input-signature caching (AGENTS.md A-49, A-51, A-52).
/// </summary>
public sealed class GraphExecutor
{
    private readonly int _maxCacheEntries;
    private readonly Dictionary<string, LinkedListNode<(string Key, IReadOnlyDictionary<string, object?> Outputs)>> _cache = new(StringComparer.Ordinal);
    private readonly LinkedList<(string Key, IReadOnlyDictionary<string, object?> Outputs)> _cacheLru = new();
    private readonly PortTypeRegistry _portRegistry;

    /// <summary>Initializes a new graph executor with an optional custom port type registry and bounded cache capacity (Audit P1-04).</summary>
    public GraphExecutor(PortTypeRegistry? portRegistry = null, int maxCacheEntries = 64)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxCacheEntries);
        _portRegistry = portRegistry ?? new PortTypeRegistry();
        _maxCacheEntries = maxCacheEntries;
    }

    /// <summary>Gets the current number of cached node outputs.</summary>
    public int CachedEntryCount => _cache.Count;

    /// <summary>Clears all cached node outputs.</summary>
    public void ClearCache()
    {
        _cache.Clear();
        _cacheLru.Clear();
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
        int executed = 0;
        int cached = 0;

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
            if (desc.IsDeterministic && !desc.HasSideEffects && _cache.TryGetValue(signature, out LinkedListNode<(string Key, IReadOnlyDictionary<string, object?> Outputs)>? hitNode))
            {
                _cacheLru.Remove(hitNode);
                _cacheLru.AddFirst(hitNode);
                allOutputs[nodeId] = hitNode.Value.Outputs;
                cached++;
                onNodeProgress?.Invoke(nodeId, nodeIdx + 1, order.Count, true);
                continue;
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
            if (desc.IsDeterministic && !desc.HasSideEffects)
            {
                while (_cacheLru.Count >= _maxCacheEntries && _cacheLru.Last is not null)
                {
                    var oldest = _cacheLru.Last;
                    _cacheLru.RemoveLast();
                    _cache.Remove(oldest.Value.Key);
                }
                var newNode = _cacheLru.AddFirst((signature, result));
                _cache[signature] = newNode;
            }
            executed++;
        }

        return new GraphExecutionResult(allOutputs, executed, cached);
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

    /// <summary>Structurally hashes static input values including arrays/buffers so distinct arrays never collide (Audit P1-04).</summary>
    private static void AppendCanonicalValue(IncrementalHash sha, object? value)
    {
        switch (value)
        {
            case null:
                sha.AppendData("<null>"u8);
                break;
            case string s:
                sha.AppendData("str:"u8);
                sha.AppendData(Encoding.UTF8.GetBytes(s));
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
            default:
                sha.AppendData(Encoding.UTF8.GetBytes($"{value.GetType().FullName}:{Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)}"));
                break;
        }
    }
}
