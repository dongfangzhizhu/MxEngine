using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;

namespace MxEngine.Server.ComfyCompat;

/// <summary>
/// Standalone protocol translation layer for standard workflow HTTP schemas (<c>/object_info</c>, <c>/prompt</c>, <c>/history</c>)
/// based solely on public API schemas (AGENTS.md A-04, C-15). Deleting this project affects nothing else.
/// </summary>
public static class ComfyCompatProtocolTranslator
{
    private static readonly JsonSerializerOptions CompactJson = new() { WriteIndented = false };

    /// <summary>
    /// Generates an <c>/object_info</c> JSON catalog directly from registered <see cref="NodeDescriptor"/> metadata.
    /// </summary>
    public static string BuildObjectInfoJson(IEnumerable<NodeDescriptor> descriptors)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        var root = new JsonObject();
        foreach (NodeDescriptor desc in descriptors)
        {
            var reqInputs = new JsonObject();
            var optInputs = new JsonObject();
            foreach (PortDescriptor inp in desc.Inputs)
            {
                var spec = new JsonArray(inp.PortType);
                if (inp.Optional) optInputs[inp.Name] = spec;
                else reqInputs[inp.Name] = spec;
            }

            var outTypes = new JsonArray();
            var outNames = new JsonArray();
            foreach (PortDescriptor o in desc.Outputs)
            {
                outTypes.Add(o.PortType);
                outNames.Add(o.Name);
            }

            root[desc.TypeId] = new JsonObject
            {
                ["name"] = desc.TypeId,
                ["version"] = desc.Version,
                ["deterministic"] = desc.IsDeterministic,
                ["input"] = new JsonObject
                {
                    ["required"] = reqInputs,
                    ["optional"] = optInputs,
                },
                ["output"] = outTypes,
                ["output_name"] = outNames,
                ["output_node"] = desc.HasSideEffects,
            };
        }

        return root.ToJsonString(CompactJson);
    }

    /// <summary>
    /// Builds a <c>/history/{prompt_id}</c> JSON status response from a <see cref="WorkerIpcResponse"/> with
    /// multi-modal output routing (<c>images</c>, <c>audio</c>, <c>videos</c>, <c>files</c>) instead of hardcoded save/images (Audit P2-1).
    /// </summary>
    public static string BuildHistoryResponseJson(string promptId, WorkerIpcResponse response, string? outputNodeId = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(promptId);
        ArgumentNullException.ThrowIfNull(response);

        string nodeKey = string.IsNullOrWhiteSpace(outputNodeId) ? "save" : outputNodeId;
        var outputsObj = new JsonObject();
        if (!string.IsNullOrWhiteSpace(response.OutputPath))
        {
            // Normalize both Windows and POSIX separators so Windows-style OutputPaths (C:\out\x.png)
            // still yield the bare filename when the server runs on Linux/macOS.
            string filename = Path.GetFileName(response.OutputPath.Replace('\\', '/'));
            string mediaBucket = ClassifyMediaBucket(filename);
            var item = new JsonObject
            {
                ["filename"] = filename,
                ["subfolder"] = string.Empty,
                ["type"] = "output",
                ["full_path"] = response.OutputPath,
            };
            outputsObj[nodeKey] = new JsonObject
            {
                [mediaBucket] = new JsonArray(item),
            };
        }

        var entry = new JsonObject
        {
            ["status"] = new JsonObject
            {
                ["status_str"] = response.Success ? "success" : "error",
                ["completed"] = true,
                ["elapsed_ms"] = response.ElapsedMs,
                ["error_message"] = response.ErrorMessage,
            },
            ["outputs"] = outputsObj,
        };

        var root = new JsonObject { [promptId] = entry };
        return root.ToJsonString(CompactJson);
    }

    /// <summary>
    /// Translates a ComfyUI <c>/prompt</c> node-map DAG JSON payload into a topologically validated list of
    /// MxEngine workflow nodes and edges using a registered node class-type map (Audit P2-1).
    /// </summary>
    public static JsonObject TranslateComfyPromptDag(
        JsonObject comfyPrompt,
        IReadOnlyDictionary<string, string>? classTypeAliases = null) =>
        TranslateComfyPromptDag(comfyPrompt, classTypeAliases, null);

    /// <summary>
    /// Translates and validates a ComfyUI <c>/prompt</c> DAG: Kahn topological sort, cycle detection,
    /// link endpoint validation, and optional port-type compatibility checking against a node catalog (Audit P2-1).
    /// </summary>
    public static JsonObject TranslateComfyPromptDag(
        JsonObject comfyPrompt,
        IReadOnlyDictionary<string, string>? classTypeAliases,
        IReadOnlyDictionary<string, NodeDescriptor>? nodeCatalog)
    {
        ArgumentNullException.ThrowIfNull(comfyPrompt);
        var nodeEntries = new List<(string Id, string MappedType, JsonObject Literals, List<JsonObject> Links)>();
        var rawIds = new List<string>();
        var nodeIndex = new Dictionary<string, int>(StringComparer.Ordinal);

        foreach (KeyValuePair<string, JsonNode?> kv in comfyPrompt)
        {
            if (kv.Value is not JsonObject nodeObj) continue;
            string nodeId = kv.Key;
            string rawClass = nodeObj["class_type"]?.GetValue<string>()
                ?? throw new InvalidDataException($"Comfy prompt node '{nodeId}' missing 'class_type'.");
            string mappedType = classTypeAliases is not null && classTypeAliases.TryGetValue(rawClass, out string? alias)
                ? alias
                : rawClass;

            var literals = new JsonObject();
            var links = new List<JsonObject>();
            if (nodeObj["inputs"] is JsonObject inpObj)
            {
                foreach (KeyValuePair<string, JsonNode?> inp in inpObj)
                {
                    if (inp.Value is JsonArray linkArr)
                    {
                        string fromNode = ReadLinkNodeId(nodeId, inp.Key, linkArr);
                        int fromPortIndex = ReadLinkPortIndex(nodeId, inp.Key, linkArr);
                        links.Add(new JsonObject
                        {
                            ["from_node"] = fromNode,
                            ["from_port_index"] = fromPortIndex,
                            ["to_node"] = nodeId,
                            ["to_port"] = inp.Key,
                        });
                    }
                    else
                    {
                        literals[inp.Key] = inp.Value?.DeepClone();
                    }
                }
            }

            nodeIndex[nodeId] = rawIds.Count;
            rawIds.Add(nodeId);
            nodeEntries.Add((nodeId, mappedType, literals, links));
        }

        // Kahn topological sort with deterministic tie-breaking by prompt declaration order.
        int n = nodeEntries.Count;
        var dependencies = new List<int>[n];
        var dependents = new List<int>[n];
        int[] inDegree = new int[n];
        for (int i = 0; i < n; i++)
        {
            dependencies[i] = [];
            dependents[i] = [];
        }
        for (int to = 0; to < n; to++)
        {
            var seenFrom = new HashSet<int>();
            foreach (JsonObject link in nodeEntries[to].Links)
            {
                string fromId = link["from_node"]!.GetValue<string>();
                int fromPort = link["from_port_index"]!.GetValue<int>();
                if (!nodeIndex.TryGetValue(fromId, out int from))
                {
                    throw new InvalidDataException(
                        $"Comfy prompt node '{nodeEntries[to].Id}' input '{link["to_port"]}' references unknown node '{fromId}'.");
                }
                if (fromPort < 0)
                {
                    throw new InvalidDataException(
                        $"Comfy prompt link from '{fromId}' to '{nodeEntries[to].Id}' has negative port index {fromPort}.");
                }
                if (nodeCatalog is not null)
                {
                    ValidatePortTypes(nodeCatalog, nodeEntries[from], fromPort, nodeEntries[to], link["to_port"]!.GetValue<string>());
                }
                if (seenFrom.Add(from))
                {
                    dependencies[to].Add(from);
                    dependents[from].Add(to);
                    inDegree[to]++;
                }
            }
        }

        var ready = new PriorityQueue<int, int>();
        for (int i = 0; i < n; i++)
        {
            if (inDegree[i] == 0) ready.Enqueue(i, i);
        }
        var topo = new List<int>(n);
        while (ready.Count > 0)
        {
            int u = ready.Dequeue();
            topo.Add(u);
            foreach (int v in dependents[u])
            {
                if (--inDegree[v] == 0) ready.Enqueue(v, v);
            }
        }
        if (topo.Count != n)
        {
            throw new InvalidDataException("Comfy prompt contains a dependency cycle; refusing to execute an invalid DAG.");
        }

        var nodes = new JsonArray();
        var edges = new JsonArray();
        foreach (int i in topo)
        {
            var entry = nodeEntries[i];
            nodes.Add(new JsonObject
            {
                ["id"] = entry.Id,
                ["type_id"] = entry.MappedType,
                ["inputs"] = entry.Literals,
            });
            foreach (JsonObject link in entry.Links) edges.Add(link);
        }

        return new JsonObject
        {
            ["schema_version"] = 1,
            ["nodes"] = nodes,
            ["edges"] = edges,
            ["topological_order_validated"] = true,
        };
    }

    private static string ReadLinkNodeId(string nodeId, string inputName, JsonArray linkArr)
    {
        if (linkArr.Count != 2)
        {
            throw new InvalidDataException(
                $"Comfy prompt node '{nodeId}' input '{inputName}' has malformed link array: expected 2 elements [nodeId, portIndex], got {linkArr.Count}.");
        }
        if (linkArr[0] is not JsonValue sourceValue || !sourceValue.TryGetValue<string>(out string? fromNode))
        {
            throw new InvalidDataException(
                $"Comfy prompt node '{nodeId}' input '{inputName}' has malformed link source node id: expected non-empty string, got '{linkArr[0]?.ToJsonString() ?? "null"}'.");
        }
        if (string.IsNullOrWhiteSpace(fromNode))
        {
            throw new InvalidDataException(
                $"Comfy prompt node '{nodeId}' input '{inputName}' has malformed link source node id: expected non-empty string, got '{linkArr[0]?.ToJsonString() ?? "null"}'.");
        }
        return fromNode;
    }

    private static int ReadLinkPortIndex(string nodeId, string inputName, JsonArray linkArr)
    {
        if (linkArr.Count != 2)
        {
            throw new InvalidDataException(
                $"Comfy prompt node '{nodeId}' input '{inputName}' has malformed link array: expected 2 elements [nodeId, portIndex], got {linkArr.Count}.");
        }
        if (linkArr[1] is not JsonValue portValue || !portValue.TryGetValue<int>(out int fromPort))
        {
            throw new InvalidDataException(
                $"Comfy prompt node '{nodeId}' input '{inputName}' has malformed link port index: expected integer, got '{linkArr[1]?.ToJsonString() ?? "null"}'.");
        }
        return fromPort;
    }

    private static void ValidatePortTypes(
        IReadOnlyDictionary<string, NodeDescriptor> catalog,
        (string Id, string MappedType, JsonObject Literals, List<JsonObject> Links) from,
        int fromPort,
        (string Id, string MappedType, JsonObject Literals, List<JsonObject> Links) to,
        string toPort)
    {
        if (catalog.TryGetValue(from.MappedType, out NodeDescriptor? fromDesc))
        {
            if (fromPort >= fromDesc.Outputs.Count)
            {
                throw new InvalidDataException(
                    $"Comfy prompt link from '{from.Id}' port {fromPort} exceeds output count {fromDesc.Outputs.Count}.");
            }
        }
        if (catalog.TryGetValue(to.MappedType, out NodeDescriptor? toDesc))
        {
            PortDescriptor? input = toDesc.Inputs.FirstOrDefault(p => string.Equals(p.Name, toPort, StringComparison.Ordinal));
            if (input is not null && !string.Equals(input.PortType, "*", StringComparison.Ordinal) &&
                catalog.TryGetValue(from.MappedType, out NodeDescriptor? srcDesc) && fromPort < srcDesc.Outputs.Count)
            {
                string outType = srcDesc.Outputs[fromPort].PortType;
                if (!string.Equals(outType, "*", StringComparison.Ordinal) &&
                    !string.Equals(outType, input.PortType, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException(
                        $"Comfy prompt port type mismatch: '{from.Id}'[{fromPort}] ({outType}) -> '{to.Id}'.{toPort} ({input.PortType}).");
                }
            }
        }
    }

    private static string ClassifyMediaBucket(string filename) =>
        Path.GetExtension(filename).ToLowerInvariant() switch
        {
            ".wav" or ".mp3" or ".flac" or ".ogg" => "audio",
            ".mp4" or ".avi" or ".webm" or ".mov" => "videos",
            ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp" => "images",
            _ => "files",
        };
}
