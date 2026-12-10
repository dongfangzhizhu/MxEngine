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
    private readonly Dictionary<string, IReadOnlyDictionary<string, object?>> _cache = new(StringComparer.Ordinal);
    private readonly PortTypeRegistry _portRegistry;

    /// <summary>Initializes a new graph executor with an optional custom port type registry.</summary>
    public GraphExecutor(PortTypeRegistry? portRegistry = null)
    {
        _portRegistry = portRegistry ?? new PortTypeRegistry();
    }

    /// <summary>Clears all cached node outputs.</summary>
    public void ClearCache() => _cache.Clear();

    /// <summary>Executes all nodes in topological order, reusing cached outputs for deterministic nodes.</summary>
    public GraphExecutionResult Execute(
        WorkflowGraph graph,
        IReadOnlyDictionary<Type, object>? services = null,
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

        foreach (string nodeId in order)
        {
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
            if (desc.IsDeterministic && !desc.HasSideEffects && _cache.TryGetValue(signature, out IReadOnlyDictionary<string, object?>? hit))
            {
                allOutputs[nodeId] = hit;
                cached++;
                continue;
            }

            var ctx = new NodeExecutionContext(inputs, services, cancellationToken);
            IReadOnlyDictionary<string, object?> result = inst.Node.Execute(ctx);
            allOutputs[nodeId] = result;
            if (desc.IsDeterministic && !desc.HasSideEffects)
            {
                _cache[signature] = result;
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
        var sb = new StringBuilder();
        sb.Append(inst.Node.Descriptor.TypeId).Append('@').Append(inst.Node.Descriptor.Version).Append('|');
        foreach (KeyValuePair<string, object?> kv in inst.StaticInputs.OrderBy(static k => k.Key, StringComparer.Ordinal))
        {
            sb.Append(kv.Key).Append('=').Append(kv.Value?.ToString() ?? "<null>").Append(';');
        }
        foreach (GraphEdge e in incomingEdges.OrderBy(static x => x.ToPort, StringComparer.Ordinal))
        {
            sb.Append(e.ToPort).Append("<-").Append(upstreamSignatures[e.FromNodeId]).Append(':').Append(e.FromPort).Append(';');
        }
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString()));
        return Convert.ToHexString(hash);
    }
}
