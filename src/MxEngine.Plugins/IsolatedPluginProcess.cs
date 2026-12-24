using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>Metadata describing a node hosted inside an <see cref="IsolatedPluginProcess"/> (Audit G01).</summary>
public sealed record SandboxedNodeDescriptor(
    string TypeId,
    string DisplayName,
    string Category,
    IReadOnlyList<PortDescriptor> Inputs,
    IReadOnlyList<PortDescriptor> Outputs);

/// <summary>Metadata describing an <see cref="IModelFamilyProvider"/> hosted inside an <see cref="IsolatedPluginProcess"/> (Audit H02).</summary>
public sealed record SandboxedModelProviderDescriptor(
    string Kind,
    string FamilyId,
    string ArchitectureId,
    bool EndToEndExecutable,
    string StatusNote,
    int DetectionPriority);

/// <summary>Full capability catalog queried from an isolated plugin sandbox process (Audit H02).</summary>
public sealed record SandboxedPluginCapabilities(
    IReadOnlyList<SandboxedNodeDescriptor> Nodes,
    IReadOnlyList<string> PortTypes,
    IReadOnlyDictionary<string, ComfyNodeMapping> ComfyMappings,
    IReadOnlyList<SandboxedModelProviderDescriptor> ModelProviders);

/// <summary>
/// Out-of-process OS sandbox runner for untrusted or commercial third-party plugins (Audit F03, G01, G08, AGENTS.md C-17).
/// <para>
/// Spawns a dedicated child OS process (<c>MxEngine.Worker --plugin-sandbox &lt;pluginDir&gt;</c>) with
/// host secrets scrubbed from its environment (<c>MXENGINE_API_KEY</c>, <c>MXENGINE_TRUSTED_*</c>),
/// continuously drains <c>stderr</c> asynchronously (preventing 64 KiB OS pipe deadlocks), and transfers
/// full binary <see cref="LatentPayload"/>, <see cref="ImagePayload"/>, <see cref="AudioPayload"/>,
/// <see cref="ConditioningPayload"/>, and opaque GPU handles via <see cref="SandboxPayloadCodec"/>.
/// </para>
/// </summary>
public sealed class IsolatedPluginProcess : IDisposable
{
    private const int MaxRetainedStderrLines = 256;

    private static readonly string[] s_scrubbedEnvVars =
    [
        "MXENGINE_API_KEY",
        "MXENGINE_TRUSTED_PLUGIN_KEYS",
        "MXENGINE_TRUSTED_LICENSE_KEYS",
        "MXENGINE_CORS_ORIGIN",
    ];

    private readonly Process _process;
    private readonly StreamWriter _stdin;
    private readonly StreamReader _stdout;
    private readonly object _rpcLock = new();
    private readonly object _stderrLock = new();
    private readonly Queue<string> _stderrRing = new();
    private readonly Task _stderrDrainTask;
    private HostGpuRpcDispatcher? _hostGpuDispatcher;
    private SandboxResourceQuota? _quota;
    private long _totalStderrBytes;
    private bool _disposed;

    /// <summary>Gets the child OS process identifier (guaranteed distinct from host PID).</summary>
    public int ChildProcessId { get; private set; }

    /// <summary>Gets the verified plugin identifier running inside this OS sandbox.</summary>
    public string PluginId { get; private set; }

    /// <summary>Gets whether the child OS sandbox has access to GPU execution (via Host's SINGLE CUDA Context remote RPC; Audit I04).</summary>
    public bool HasGpuContext { get; private set; }

    /// <summary>Gets whether the child OS sandbox initialized its own local CUDA Context (MUST be <c>false</c> under Audit I04).</summary>
    public bool HasLocalCudaContext { get; private set; }

    /// <summary>Gets the number of control-plane GPU RPCs executed on the Host's SINGLE CUDA Context by this sandbox (Audit I04).</summary>
    public long HostGpuCallsExecuted => _hostGpuDispatcher?.CallsExecuted ?? 0L;

    /// <summary>Gets currently tracked VRAM bytes charged against this plugin's zero-trust quota (Audit J02).</summary>
    public ulong TrackedVramBytes => _hostGpuDispatcher?.TrackedVramBytes ?? 0UL;

    /// <summary>Gets total bytes drained asynchronously from child <c>stderr</c>.</summary>
    public long DrainedStderrBytes => Volatile.Read(ref _totalStderrBytes);

    /// <summary>
    /// Binds this isolated plugin sandbox's control-plane GPU RPCs to the Host's SINGLE <see cref="IGpuComputeService"/>
    /// with optional per-plugin zero-trust <see cref="SandboxResourceQuota"/> enforcement (Audit I04, J02).
    /// </summary>
    public void AttachHostGpu(IGpuComputeService hostGpu, SandboxResourceQuota? quota = null)
    {
        ArgumentNullException.ThrowIfNull(hostGpu);
        lock (_rpcLock)
        {
            if (quota is not null) _quota = quota;
            if (_hostGpuDispatcher is not null) return;
            _hostGpuDispatcher = new HostGpuRpcDispatcher(hostGpu, PluginId, _quota);
        }
    }

    private IsolatedPluginProcess(Process process, StreamWriter stdin, StreamReader stdout, int childPid, string pluginId)
    {
        _process = process;
        _stdin = stdin;
        _stdout = stdout;
        ChildProcessId = childPid;
        PluginId = pluginId;
        // Audit G01: continuously drain stderr on a background task from process start so OS 64 KiB pipe NEVER deadlocks!
        _stderrDrainTask = Task.Run(DrainStderrLoopAsync);
    }

    private async Task DrainStderrLoopAsync()
    {
        try
        {
            while (true)
            {
                string? errLine = await _process.StandardError.ReadLineAsync().ConfigureAwait(false);
                if (errLine is null) break;
                Interlocked.Add(ref _totalStderrBytes, Encoding.UTF8.GetByteCount(errLine) + 1);
                lock (_stderrLock)
                {
                    if (_stderrRing.Count >= MaxRetainedStderrLines) _stderrRing.Dequeue();
                    _stderrRing.Enqueue(errLine);
                }
            }
        }
        catch (Exception ex) when (ex is IOException or ObjectDisposedException or InvalidOperationException)
        {
            // Stream closed on process exit
        }
    }

    /// <summary>Returns the most recent lines captured from child <c>stderr</c>.</summary>
    public string GetRecentStderr()
    {
        lock (_stderrLock)
        {
            return string.Join(Environment.NewLine, _stderrRing);
        }
    }

    /// <summary>Spawns an isolated child OS sandbox process for <paramref name="pluginDirectory"/>.</summary>
    public static IsolatedPluginProcess Start(
        string workerExecutable,
        string workerAssemblyOrArgs,
        string pluginDirectory,
        IEnumerable<string>? extraSecurityArgs = null,
        int startupTimeoutMs = 20000,
        IGpuComputeService? hostGpuCompute = null,
        SandboxResourceQuota? quota = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(workerExecutable);
        ArgumentException.ThrowIfNullOrWhiteSpace(pluginDirectory);

        string fullPluginDir = Path.GetFullPath(pluginDirectory);
        var psi = new ProcessStartInfo
        {
            FileName = workerExecutable,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = new UTF8Encoding(false),
            StandardErrorEncoding = new UTF8Encoding(false),
        };

        if (!string.IsNullOrWhiteSpace(workerAssemblyOrArgs))
        {
            psi.ArgumentList.Add(workerAssemblyOrArgs);
        }
        psi.ArgumentList.Add("--plugin-sandbox");
        psi.ArgumentList.Add(fullPluginDir);
        if (extraSecurityArgs is not null)
        {
            foreach (string arg in extraSecurityArgs) psi.ArgumentList.Add(arg);
        }

        // Scrub sensitive host environment variables from the child plugin sandbox (Audit F03, G01)
        foreach (string secretVar in s_scrubbedEnvVars)
        {
            psi.Environment.Remove(secretVar);
        }

        Process proc = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start isolated plugin sandbox process for '{fullPluginDir}'.");

        IsolatedPluginProcess client = new(proc, proc.StandardInput, proc.StandardOutput, proc.Id, Path.GetFileName(fullPluginDir));
        client._quota = quota;
        if (hostGpuCompute is not null)
        {
            client.AttachHostGpu(hostGpuCompute, quota);
        }
        try
        {
            JsonObject ping = client.SendCommand(new JsonObject { ["cmd"] = "ping" }, startupTimeoutMs);
            if (ping["ok"]?.GetValue<bool>() != true)
            {
                string err = ping["error"]?.GetValue<string>() ?? "sandbox startup failed";
                throw new UnauthorizedAccessException($"Isolated plugin sandbox rejected '{fullPluginDir}': {err}");
            }
            client.ChildProcessId = ping["pid"]?.GetValue<int>() ?? proc.Id;
            client.PluginId = ping["plugin_id"]?.GetValue<string>() ?? Path.GetFileName(fullPluginDir);
            client.HasGpuContext = ping["has_gpu"]?.GetValue<bool>() == true;
            client.HasLocalCudaContext = ping["has_local_cuda_context"]?.GetValue<bool>() == true;
            return client;
        }
        catch
        {
            client.Dispose();
            throw;
        }
    }

    /// <summary>Queries all node type IDs exported by the sandboxed plugin.</summary>
    public IReadOnlyList<string> ListNodeTypes(int timeoutMs = 10000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "list_nodes" }, timeoutMs);
        EnsureOk(resp, "list_nodes");
        var list = new List<string>();
        if (resp["nodes"] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                if (n?.GetValue<string>() is { Length: > 0 } id) list.Add(id);
            }
        }
        return list;
    }

    /// <summary>Queries full port/display metadata for all nodes hosted inside the sandboxed plugin (Audit G01).</summary>
    public IReadOnlyList<SandboxedNodeDescriptor> ListNodeDescriptors(int timeoutMs = 10000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "list_node_descriptors" }, timeoutMs);
        EnsureOk(resp, "list_node_descriptors");
        var list = new List<SandboxedNodeDescriptor>();
        if (resp["descriptors"] is JsonArray arr)
        {
            foreach (JsonNode? item in arr)
            {
                if (item is not JsonObject obj) continue;
                string typeId = obj["type_id"]?.GetValue<string>() ?? string.Empty;
                string displayName = obj["display_name"]?.GetValue<string>() ?? typeId;
                string category = obj["category"]?.GetValue<string>() ?? "Sandboxed Plugins";
                var inputs = ParsePorts(obj["inputs"] as JsonArray);
                var outputs = ParsePorts(obj["outputs"] as JsonArray);
                if (!string.IsNullOrWhiteSpace(typeId))
                {
                    list.Add(new SandboxedNodeDescriptor(typeId, displayName, category, inputs, outputs));
                }
            }
        }
        return list;
    }

    /// <summary>Checks whether an environment variable is visible inside the child OS sandbox (for security verification).</summary>
    public bool HasEnvironmentVariable(string name, int timeoutMs = 10000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "check_env", ["name"] = name }, timeoutMs);
        EnsureOk(resp, "check_env");
        return resp["present"]?.GetValue<bool>() == true;
    }

    /// <summary>Writes <paramref name="byteCount"/> bytes to child <c>stderr</c> before replying (pipe deadlock regression probe, Audit G01).</summary>
    public int WriteStderrBurst(int byteCount, int timeoutMs = 15000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "stderr_burst", ["bytes"] = byteCount }, timeoutMs);
        EnsureOk(resp, "stderr_burst");
        return resp["written"]?.GetValue<int>() ?? 0;
    }

    /// <summary>Executes a node inside the isolated child OS process with JSON inputs and returns raw JSON outputs.</summary>
    public JsonObject ExecuteNode(string typeId, JsonObject inputs, int timeoutMs = 30000)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(typeId);
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "execute_node",
            ["type_id"] = typeId,
            ["inputs"] = inputs.DeepClone(),
        }, timeoutMs);
        EnsureOk(resp, $"execute_node({typeId})");
        return resp["outputs"] as JsonObject ?? new JsonObject();
    }

    /// <summary>
    /// Executes a node inside the isolated child OS process with FULL lossless binary payload transfer
    /// (<see cref="LatentPayload"/>, <see cref="ImagePayload"/>, <see cref="AudioPayload"/>,
    /// <see cref="ConditioningPayload"/>, and <see cref="SandboxedRemoteHandle"/>; Audit G01).
    /// </summary>
    public IReadOnlyDictionary<string, object?> ExecuteNodeTyped(
        string typeId,
        IReadOnlyDictionary<string, object?> inputs,
        int timeoutMs = 120000)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(typeId);
        var wireInputs = new JsonObject();
        foreach (KeyValuePair<string, object?> kv in inputs)
        {
            wireInputs[kv.Key] = SandboxPayloadCodec.SerializeValue(kv.Value, PluginId);
        }
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "execute_node",
            ["type_id"] = typeId,
            ["inputs"] = wireInputs,
        }, timeoutMs);
        EnsureOk(resp, $"execute_node({typeId})");

        var outputs = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (resp["outputs"] is JsonObject outObj)
        {
            foreach (KeyValuePair<string, JsonNode?> kv in outObj)
            {
                outputs[kv.Key] = SandboxPayloadCodec.DeserializeValue(kv.Value);
            }
        }
        return outputs;
    }

    /// <summary>Creates a production <see cref="NodeBase"/> proxy that routes <c>GraphExecutor</c> execution to this child OS PID (Audit G01).</summary>
    public NodeBase CreateProxyNode(SandboxedNodeDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        return new SandboxedProxyNode(this, descriptor);
    }

    /// <summary>
    /// Queries the complete capability surface of the sandboxed plugin: nodes, custom port types, ComfyUI mappings,
    /// and all registered <see cref="IModelFamilyProvider"/>s (Audit H02).
    /// </summary>
    public SandboxedPluginCapabilities ListCapabilities(int timeoutMs = 15000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "list_capabilities" }, timeoutMs);
        EnsureOk(resp, "list_capabilities");

        var nodes = new List<SandboxedNodeDescriptor>();
        if (resp["descriptors"] is JsonArray dArr)
        {
            foreach (JsonNode? item in dArr)
            {
                if (item is not JsonObject obj) continue;
                string typeId = obj["type_id"]?.GetValue<string>() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(typeId)) continue;
                nodes.Add(new SandboxedNodeDescriptor(
                    typeId,
                    obj["display_name"]?.GetValue<string>() ?? typeId,
                    obj["category"]?.GetValue<string>() ?? "Sandboxed Plugins",
                    ParsePorts(obj["inputs"] as JsonArray),
                    ParsePorts(obj["outputs"] as JsonArray)));
            }
        }

        var portTypes = new List<string>();
        if (resp["port_types"] is JsonArray pArr)
        {
            foreach (JsonNode? n in pArr)
            {
                if (n?.GetValue<string>() is { Length: > 0 } pt) portTypes.Add(pt);
            }
        }

        var comfy = new Dictionary<string, ComfyNodeMapping>(StringComparer.Ordinal);
        if (resp["comfy_mappings"] is JsonObject cObj)
        {
            foreach (KeyValuePair<string, JsonNode?> kv in cObj)
            {
                if (kv.Value is not JsonObject mo) continue;
                string tid = mo["type_id"]?.GetValue<string>() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(tid)) continue;
                string? classType = mo["class_type"]?.GetValue<string>();
                Dictionary<string, string>? widgetMap = null;
                if (mo["widget_map"] is JsonObject wmObj)
                {
                    widgetMap = new Dictionary<string, string>(StringComparer.Ordinal);
                    foreach ((string wk, JsonNode? wv) in wmObj)
                        if (wv?.GetValue<string>() is string ws) widgetMap[wk] = ws;
                }
                Dictionary<string, string>? portMap = null;
                if (mo["port_map"] is JsonObject pmObj)
                {
                    portMap = new Dictionary<string, string>(StringComparer.Ordinal);
                    foreach ((string pk, JsonNode? pv) in pmObj)
                        if (pv?.GetValue<string>() is string ps) portMap[pk] = ps;
                }
                List<string>? outputs = null;
                if (mo["outputs"] is JsonArray outArr)
                {
                    outputs = new List<string>(outArr.Count);
                    foreach (JsonNode? ov in outArr)
                        if (ov?.GetValue<string>() is string os) outputs.Add(os);
                }
                Dictionary<string, IReadOnlyList<string>>? when = null;
                if (mo["when"] is JsonObject whObj)
                {
                    when = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
                    foreach ((string wk, JsonNode? wv) in whObj)
                    {
                        if (wv is JsonArray wa)
                        {
                            var vals = new List<string>(wa.Count);
                            foreach (JsonNode? item in wa)
                                if (item?.GetValue<string>() is string s) vals.Add(s);
                            when[wk] = vals;
                        }
                    }
                }
                comfy[kv.Key] = new ComfyNodeMapping(tid, widgetMap, portMap, outputs, when, classType);
            }
        }

        var providers = new List<SandboxedModelProviderDescriptor>();
        if (resp["model_providers"] is JsonArray mpArr)
        {
            foreach (JsonNode? item in mpArr)
            {
                if (item is not JsonObject mo) continue;
                string kind = mo["kind"]?.GetValue<string>() ?? string.Empty;
                string fam = mo["family_id"]?.GetValue<string>() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(kind) || string.IsNullOrWhiteSpace(fam)) continue;
                providers.Add(new SandboxedModelProviderDescriptor(
                    kind,
                    fam,
                    mo["architecture_id"]?.GetValue<string>() ?? fam,
                    mo["end_to_end"]?.GetValue<bool>() == true,
                    mo["status_note"]?.GetValue<string>() ?? string.Empty,
                    mo["priority"]?.GetValue<int>() ?? 0));
            }
        }

        return new SandboxedPluginCapabilities(nodes, portTypes, comfy, providers);
    }

    /// <summary>Creates a host-side <see cref="IModelFamilyProvider"/> proxy forwarding calls into this child OS sandbox (Audit H02).</summary>
    public IModelFamilyProvider CreateModelFamilyProxy(SandboxedModelProviderDescriptor desc) => desc.Kind switch
    {
        "vae" => new SandboxedVaeFamilyProviderProxy(this, desc),
        "text_encoder" => new SandboxedTextEncoderFamilyProviderProxy(this, desc),
        "diffusion" => new SandboxedDiffusionModelFamilyProviderProxy(this, desc),
        _ => throw new NotSupportedException($"Unsupported sandboxed model provider kind '{desc.Kind}'."),
    };

    internal bool TryDetectModelProvider(string kind, string familyId, string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return false;
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "detect_model_provider",
            ["kind"] = kind,
            ["family_id"] = familyId,
            ["file_path"] = filePath,
        }, 15000);
        EnsureOk(resp, $"detect_model_provider({familyId})");
        return resp["matched"]?.GetValue<bool>() == true;
    }

    internal SandboxedRemoteHandle CreateRemoteModelHandle(string kind, string familyId, string filePath)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "create_model_handle",
            ["kind"] = kind,
            ["family_id"] = familyId,
            ["file_path"] = filePath,
        }, 120000);
        EnsureOk(resp, $"create_model_handle({familyId})");
        return new SandboxedRemoteHandle(
            PluginId,
            resp["handle_id"]?.GetValue<string>() ?? string.Empty,
            kind,
            resp["fingerprint"]?.GetValue<string>() ?? familyId,
            resp["architecture_id"]?.GetValue<string>() ?? familyId);
    }

    internal LatentPayload InvokeRemoteVaeEncode(string handleId, ImagePayload image)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "invoke_vae_encode",
            ["handle_id"] = handleId,
            ["image"] = SandboxPayloadCodec.SerializeValue(image, PluginId),
        }, 120000);
        EnsureOk(resp, "invoke_vae_encode");
        return SandboxPayloadCodec.DeserializeValue(resp["latent"]) as LatentPayload
            ?? throw new InvalidDataException("Sandbox invoke_vae_encode returned invalid latent payload.");
    }

    internal ImagePayload InvokeRemoteVaeDecode(string handleId, LatentPayload latent)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "invoke_vae_decode",
            ["handle_id"] = handleId,
            ["latent"] = SandboxPayloadCodec.SerializeValue(latent, PluginId),
        }, 120000);
        EnsureOk(resp, "invoke_vae_decode");
        return SandboxPayloadCodec.DeserializeValue(resp["image"]) as ImagePayload
            ?? throw new InvalidDataException("Sandbox invoke_vae_decode returned invalid image payload.");
    }

    internal ConditioningPayload InvokeRemoteTextEncode(string handleId, string prompt)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "invoke_text_encode",
            ["handle_id"] = handleId,
            ["prompt"] = prompt,
        }, 120000);
        EnsureOk(resp, "invoke_text_encode");
        return SandboxPayloadCodec.DeserializeValue(resp["conditioning"]) as ConditioningPayload
            ?? throw new InvalidDataException("Sandbox invoke_text_encode returned invalid conditioning payload.");
    }

    internal LatentPayload InvokeRemoteDiffusionSample(
        string handleId,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "invoke_diffusion_sample",
            ["handle_id"] = handleId,
            ["positive"] = SandboxPayloadCodec.SerializeValue(positive, PluginId),
            ["negative"] = negative is not null ? SandboxPayloadCodec.SerializeValue(negative, PluginId) : null,
            ["latent"] = SandboxPayloadCodec.SerializeValue(initialLatent, PluginId),
            ["seed"] = seed,
            ["steps"] = steps,
            ["cfg"] = cfgScale,
            ["sampler_name"] = options.SamplerName,
            ["scheduler"] = options.Scheduler,
            ["shift"] = options.Shift,
            ["denoise"] = options.Denoise,
        }, 300000);
        EnsureOk(resp, "invoke_diffusion_sample");
        return SandboxPayloadCodec.DeserializeValue(resp["latent"]) as LatentPayload
            ?? throw new InvalidDataException("Sandbox invoke_diffusion_sample returned invalid latent payload.");
    }

    internal SandboxedRemoteHandle InvokeRemoteApplyLora(string handleId, string loraPath, float strength)
    {
        JsonObject resp = SendCommand(new JsonObject
        {
            ["cmd"] = "invoke_apply_lora",
            ["handle_id"] = handleId,
            ["lora_path"] = loraPath,
            ["strength"] = strength,
        }, 120000);
        EnsureOk(resp, "invoke_apply_lora");
        return new SandboxedRemoteHandle(
            PluginId,
            resp["handle_id"]?.GetValue<string>() ?? string.Empty,
            "diffusion",
            resp["fingerprint"]?.GetValue<string>() ?? handleId,
            resp["architecture_id"]?.GetValue<string>() ?? "diffusion");
    }

    internal void DisposeRemoteHandle(string handleId)
    {
        if (_disposed || string.IsNullOrWhiteSpace(handleId)) return;
        try
        {
            _ = SendCommand(new JsonObject { ["cmd"] = "dispose_handle", ["handle_id"] = handleId }, 5000);
        }
        catch (Exception ex) when (ex is IOException or ObjectDisposedException or InvalidOperationException or TimeoutException)
        {
            // Sandbox already exiting
        }
    }

    private JsonObject SendCommand(JsonObject req, int timeoutMs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_rpcLock)
        {
            _stdin.WriteLine(req.ToJsonString());
            _stdin.Flush();

            Stopwatch sw = Stopwatch.StartNew();
            while (true)
            {
                int remaining = Math.Max(1000, timeoutMs - (int)sw.ElapsedMilliseconds);
                Task<string?> readTask = _stdout.ReadLineAsync();
                if (!readTask.Wait(remaining))
                {
                    throw new TimeoutException(
                        $"Isolated plugin sandbox '{PluginId}' timed out after {timeoutMs} ms. Recent stderr: {GetRecentStderr()}");
                }
                string? line = readTask.Result;
                if (string.IsNullOrWhiteSpace(line))
                {
                    _stderrDrainTask.Wait(1000);
                    throw new IOException(
                        $"Isolated plugin sandbox exited unexpectedly (exit={(_process.HasExited ? _process.ExitCode : -1)}): {GetRecentStderr()}");
                }
                JsonObject msg = JsonNode.Parse(line)?.AsObject()
                    ?? throw new InvalidDataException("Invalid JSON response from isolated plugin sandbox.");

                // Audit I04: handle synchronous control-plane -> host data-plane GPU RPCs on Host's SINGLE CUDA Context!
                if (msg["host_gpu_call"] is JsonObject gpuCall)
                {
                    JsonObject reply = _hostGpuDispatcher is not null
                        ? _hostGpuDispatcher.Dispatch(gpuCall)
                        : new JsonObject
                        {
                            ["ok"] = false,
                            ["error"] = "No host IGpuComputeService is attached to this isolated plugin sandbox.",
                        };
                    _stdin.WriteLine(new JsonObject { ["host_gpu_reply"] = reply }.ToJsonString());
                    _stdin.Flush();
                    continue;
                }

                return msg;
            }
        }
    }

    private static List<PortDescriptor> ParsePorts(JsonArray? arr)
    {
        if (arr is null) return [];
        var list = new List<PortDescriptor>(arr.Count);
        foreach (JsonNode? item in arr)
        {
            if (item is not JsonObject obj) continue;
            string name = obj["name"]?.GetValue<string>() ?? string.Empty;
            string portType = obj["port_type"]?.GetValue<string>() ?? PortTypes.Text;
            bool optional = obj["optional"]?.GetValue<bool>() == true;
            object? defaultVal = SandboxPayloadCodec.DeserializeValue(obj["default_value"]);
            string? assetRoot = obj["asset_root"]?.GetValue<string>();
            if (!string.IsNullOrWhiteSpace(name))
            {
                list.Add(new PortDescriptor(name, portType, optional, defaultVal, assetRoot));
            }
        }
        return list;
    }

    private static void EnsureOk(JsonObject resp, string op)
    {
        if (resp["ok"]?.GetValue<bool>() != true)
        {
            string err = resp["error"]?.GetValue<string>() ?? "unknown error";
            string? errType = resp["error_type"]?.GetValue<string>();
            if (string.Equals(errType, nameof(UnauthorizedAccessException), StringComparison.Ordinal))
            {
                throw new UnauthorizedAccessException($"Isolated plugin sandbox '{op}' denied: {err}");
            }
            throw new InvalidOperationException($"Isolated plugin sandbox '{op}' failed: {err}");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            if (!_process.HasExited)
            {
                _stdin.WriteLine("{\"cmd\":\"shutdown\"}");
                _stdin.Flush();
                if (!_process.WaitForExit(2000))
                {
                    _process.Kill(entireProcessTree: true);
                }
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ObjectDisposedException)
        {
            try { if (!_process.HasExited) _process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
        }
        finally
        {
            try { _stderrDrainTask.Wait(1000); } catch { }
            _hostGpuDispatcher?.Dispose();
            _hostGpuDispatcher = null;
            _process.Dispose();
        }
    }

    private sealed class SandboxedProxyNode : NodeBase
    {
        private readonly IsolatedPluginProcess _sandbox;
        private readonly SandboxedNodeDescriptor _desc;

        public SandboxedProxyNode(IsolatedPluginProcess sandbox, SandboxedNodeDescriptor desc)
        {
            _sandbox = sandbox;
            _desc = desc;
        }

        public override string TypeId => _desc.TypeId;
        public override string DisplayName => _desc.DisplayName;
        public override string Category => _desc.Category;
        public override IReadOnlyList<PortDescriptor> Inputs => _desc.Inputs;
        public override IReadOnlyList<PortDescriptor> Outputs => _desc.Outputs;

        protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
        {
            if (context.TryGetService<IGpuComputeService>(out IGpuComputeService? hostGpu) && hostGpu is not null)
            {
                _sandbox.AttachHostGpu(hostGpu);
            }
            var inputs = new Dictionary<string, object?>(StringComparer.Ordinal);
            foreach (PortDescriptor port in _desc.Inputs)
            {
                if (context.TryGetInput<object>(port.Name, out object? val))
                {
                    inputs[port.Name] = val;
                }
            }
            return _sandbox.ExecuteNodeTyped(_desc.TypeId, inputs);
        }
    }

    private sealed class SandboxedVaeFamilyProviderProxy(IsolatedPluginProcess sandbox, SandboxedModelProviderDescriptor desc) : IVaeFamilyProvider
    {
        public string FamilyId => desc.FamilyId;
        public string ArchitectureId => desc.ArchitectureId;
        public bool EndToEndExecutable => desc.EndToEndExecutable;
        public string StatusNote => desc.StatusNote;
        public int DetectionPriority => desc.DetectionPriority;
        public bool TryDetect(CheckpointProbe probe) => sandbox.TryDetectModelProvider("vae", desc.FamilyId, probe.FilePath);
        public IVaeHandle CreateHandle(ModelFamilyLoadContext context)
        {
            if (context.GpuCompute is not null) sandbox.AttachHostGpu(context.GpuCompute);
            return new SandboxedVaeHandleProxy(sandbox, sandbox.CreateRemoteModelHandle("vae", desc.FamilyId, context.FilePath));
        }
    }

    private sealed class SandboxedVaeHandleProxy(IsolatedPluginProcess sandbox, SandboxedRemoteHandle remote) : IVaeHandle, IDisposable
    {
        private bool _disposed;
        public string Fingerprint => remote.Fingerprint;
        public ImagePayload Decode(LatentPayload latent) => sandbox.InvokeRemoteVaeDecode(remote.HandleId, latent);
        public LatentPayload Encode(ImagePayload image) => sandbox.InvokeRemoteVaeEncode(remote.HandleId, image);
        public void Dispose() { if (_disposed) return; _disposed = true; sandbox.DisposeRemoteHandle(remote.HandleId); }
    }

    private sealed class SandboxedTextEncoderFamilyProviderProxy(IsolatedPluginProcess sandbox, SandboxedModelProviderDescriptor desc) : ITextEncoderFamilyProvider
    {
        public string FamilyId => desc.FamilyId;
        public string ArchitectureId => desc.ArchitectureId;
        public bool EndToEndExecutable => desc.EndToEndExecutable;
        public string StatusNote => desc.StatusNote;
        public int DetectionPriority => desc.DetectionPriority;
        public bool TryDetect(CheckpointProbe probe) => sandbox.TryDetectModelProvider("text_encoder", desc.FamilyId, probe.FilePath);
        public ITextEncoderHandle CreateHandle(ModelFamilyLoadContext context)
        {
            if (context.GpuCompute is not null) sandbox.AttachHostGpu(context.GpuCompute);
            return new SandboxedTextEncoderHandleProxy(sandbox, sandbox.CreateRemoteModelHandle("text_encoder", desc.FamilyId, context.FilePath));
        }
    }

    private sealed class SandboxedTextEncoderHandleProxy(IsolatedPluginProcess sandbox, SandboxedRemoteHandle remote) : ITextEncoderHandle, IDisposable
    {
        private bool _disposed;
        public string Fingerprint => remote.Fingerprint;
        public ConditioningPayload Encode(string prompt) => sandbox.InvokeRemoteTextEncode(remote.HandleId, prompt);
        public void Dispose() { if (_disposed) return; _disposed = true; sandbox.DisposeRemoteHandle(remote.HandleId); }
    }

    private sealed class SandboxedDiffusionModelFamilyProviderProxy(IsolatedPluginProcess sandbox, SandboxedModelProviderDescriptor desc) : IDiffusionModelFamilyProvider
    {
        public string FamilyId => desc.FamilyId;
        public string ArchitectureId => desc.ArchitectureId;
        public bool EndToEndExecutable => desc.EndToEndExecutable;
        public string StatusNote => desc.StatusNote;
        public int DetectionPriority => desc.DetectionPriority;
        public bool TryDetect(CheckpointProbe probe) => sandbox.TryDetectModelProvider("diffusion", desc.FamilyId, probe.FilePath);
        public IModelHandle CreateHandle(ModelFamilyLoadContext context)
        {
            if (context.GpuCompute is not null) sandbox.AttachHostGpu(context.GpuCompute);
            return new SandboxedDiffusionModelHandleProxy(sandbox, sandbox.CreateRemoteModelHandle("diffusion", desc.FamilyId, context.FilePath));
        }
    }

    private sealed class SandboxedDiffusionModelHandleProxy(IsolatedPluginProcess sandbox, SandboxedRemoteHandle remote) : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
    {
        private bool _disposed;
        public string ArchitectureId => remote.ArchitectureId;
        public string Fingerprint => remote.Fingerprint;
        public IModelHandle ApplyLora(string loraPath, float strength)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            SandboxedRemoteHandle adapted = sandbox.InvokeRemoteApplyLora(remote.HandleId, loraPath, strength);
            return new SandboxedDiffusionModelHandleProxy(sandbox, adapted);
        }
        public LatentPayload Sample(
            IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
            LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return sandbox.InvokeRemoteDiffusionSample(remote.HandleId, positive, negative, initialLatent, seed, steps, cfgScale, options);
        }
        public void Dispose() { if (_disposed) return; _disposed = true; sandbox.DisposeRemoteHandle(remote.HandleId); }
    }
}
