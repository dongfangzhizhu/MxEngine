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

        return root.ToJsonString(new JsonSerializerOptions { WriteIndented = false });
    }

    /// <summary>
    /// Builds a <c>/history/{prompt_id}</c> JSON status response from a <see cref="WorkerIpcResponse"/>.
    /// </summary>
    public static string BuildHistoryResponseJson(string promptId, WorkerIpcResponse response)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(promptId);
        ArgumentNullException.ThrowIfNull(response);

        var entry = new JsonObject
        {
            ["status"] = new JsonObject
            {
                ["status_str"] = response.Success ? "success" : "error",
                ["completed"] = true,
                ["elapsed_ms"] = response.ElapsedMs,
                ["error_message"] = response.ErrorMessage,
            },
            ["outputs"] = new JsonObject
            {
                ["save"] = new JsonObject
                {
                    ["images"] = new JsonArray(new JsonObject
                    {
                        ["filename"] = response.OutputPath is not null ? Path.GetFileName(response.OutputPath) : string.Empty,
                        ["full_path"] = response.OutputPath ?? string.Empty,
                    }),
                },
            },
        };

        var root = new JsonObject { [promptId] = entry };
        return root.ToJsonString(new JsonSerializerOptions { WriteIndented = false });
    }
}
