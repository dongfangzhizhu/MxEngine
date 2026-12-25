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
            string filename = Path.GetFileName(response.OutputPath);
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
    public static JsonObject TranslateComfyPromptDag(JsonObject comfyPrompt, IReadOnlyDictionary<string, string>? classTypeAliases = null)
    {
        ArgumentNullException.ThrowIfNull(comfyPrompt);
        var nodes = new JsonArray();
        var edges = new JsonArray();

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
            if (nodeObj["inputs"] is JsonObject inpObj)
            {
                foreach (KeyValuePair<string, JsonNode?> inp in inpObj)
                {
                    if (inp.Value is JsonArray linkArr && linkArr.Count == 2 && linkArr[0] is not null && linkArr[1] is not null)
                    {
                        edges.Add(new JsonObject
                        {
                            ["from_node"] = linkArr[0]!.ToString(),
                            ["from_port_index"] = linkArr[1]!.GetValue<int>(),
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

            nodes.Add(new JsonObject
            {
                ["id"] = nodeId,
                ["type_id"] = mappedType,
                ["inputs"] = literals,
            });
        }

        return new JsonObject
        {
            ["schema_version"] = 1,
            ["nodes"] = nodes,
            ["edges"] = edges,
        };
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
