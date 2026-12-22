using System.Text.Json;

namespace MxEngine.Platform;

/// <summary>
/// Versioned IPC protocol between <c>MxEngine.Server</c> and isolated <c>MxEngine.Worker</c> processes
/// (AGENTS.md C-17, C-21, A-60..A-65).
/// </summary>
public static class WorkerIpcProtocol
{
    /// <summary>Current wire protocol version (checked on every message, C-21).</summary>
    public const int CurrentVersion = 1;

    /// <summary>Shared JSON serializer options for single-line NDJSON IPC framing.</summary>
    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = false,
    };

    /// <summary>Serializes an IPC request to a single JSON line.</summary>
    public static string Serialize(WorkerIpcRequest request) =>
        JsonSerializer.Serialize(request, JsonOptions);

    /// <summary>Serializes an IPC response to a single JSON line.</summary>
    public static string Serialize(WorkerIpcResponse response) =>
        JsonSerializer.Serialize(response, JsonOptions);

    /// <summary>Deserializes and version-validates an IPC request (C-21).</summary>
    public static WorkerIpcRequest DeserializeRequest(string line)
    {
        WorkerIpcRequest req = JsonSerializer.Deserialize<WorkerIpcRequest>(line, JsonOptions)
            ?? throw new InvalidDataException("Empty IPC request.");
        if (req.ProtocolVersion != CurrentVersion)
        {
            throw new InvalidDataException($"Unsupported IPC protocol_version={req.ProtocolVersion} (expected {CurrentVersion}).");
        }
        return req;
    }

    /// <summary>Deserializes and version-validates an IPC response (C-21).</summary>
    public static WorkerIpcResponse DeserializeResponse(string line)
    {
        WorkerIpcResponse resp = JsonSerializer.Deserialize<WorkerIpcResponse>(line, JsonOptions)
            ?? throw new InvalidDataException("Empty IPC response.");
        if (resp.ProtocolVersion != CurrentVersion)
        {
            throw new InvalidDataException($"Unsupported IPC protocol_version={resp.ProtocolVersion} (expected {CurrentVersion}).");
        }
        return resp;
    }
}

/// <summary>Text-to-image job parameters sent over Worker IPC.</summary>
public sealed record T2IJobPayload(
    string Prompt,
    string NegativePrompt,
    int Width,
    int Height,
    int Steps,
    float Cfg,
    float Shift,
    long Seed,
    string OutputPath,
    string TextEncoderPath,
    string DitPath,
    string VaePath,
    string? LoraPath = null,
    float LoraStrength = 1.0f,
    string? TokenizerDir = null);

/// <summary>Versioned Server → Worker IPC request envelope.</summary>
public sealed record WorkerIpcRequest(
    int ProtocolVersion,
    string RequestId,
    string Command,
    T2IJobPayload? T2I = null,
    string? WorkflowJson = null,
    string? CancelRequestId = null);

/// <summary>Serialized port descriptor for the dynamic node catalog (<c>GET /api/v1/nodes</c>, AGENTS.md A-47).</summary>
public sealed record NodeCatalogPort(
    string Name,
    string PortType,
    bool Optional = false,
    object? DefaultValue = null,
    string? ValueKind = null,
    string? AssetRoot = null);

/// <summary>Serialized widget metadata for the dynamic node catalog.</summary>
public sealed record NodeCatalogWidget(
    string Name,
    string Control,
    object? Default = null,
    double? Min = null,
    double? Max = null,
    double? Step = null,
    string? Label = null);

/// <summary>Serialized node descriptor returned by the Worker <c>nodes</c> IPC command.</summary>
public sealed record NodeCatalogEntry(
    string TypeId,
    string Title,
    string Category,
    int Version,
    bool Deterministic,
    bool HasSideEffects,
    IReadOnlyList<NodeCatalogPort> Inputs,
    IReadOnlyList<NodeCatalogPort> Outputs,
    IReadOnlyList<NodeCatalogWidget> Widgets,
    string Source = "builtin");

/// <summary>Serialized plugin-declared ComfyUI class_type mapping.</summary>
public sealed record ComfyNodeMappingDto(
    string TypeId,
    IReadOnlyDictionary<string, string>? WidgetMap = null,
    IReadOnlyDictionary<string, string>? PortMap = null,
    IReadOnlyList<string>? Outputs = null,
    IReadOnlyDictionary<string, IReadOnlyList<string>>? When = null,
    string? ClassType = null);

/// <summary>Artifact produced by a workflow execution (image/audio/video file on disk).</summary>
public sealed record ArtifactInfo(string Path, string Kind);

/// <summary>Versioned Worker → Server IPC response or streaming progress event envelope (Audit P1-01, P3-01).</summary>
public sealed record WorkerIpcResponse(
    int ProtocolVersion,
    string RequestId,
    bool Success,
    string? ErrorCode = null,
    string? ErrorMessage = null,
    string? OutputPath = null,
    double ElapsedMs = 0.0,
    ulong WeightVramBytes = 0,
    ulong ActPeakVramBytes = 0,
    int WorkerPid = 0,
    IReadOnlyList<NodeCatalogEntry>? Nodes = null,
    IReadOnlyDictionary<string, ComfyNodeMappingDto>? ComfyMappings = null,
    IReadOnlyList<ArtifactInfo>? Artifacts = null,
    string? EventType = null,
    string? NodeId = null,
    int? Step = null,
    int? TotalSteps = null,
    string? Message = null);
