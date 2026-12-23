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
    private long _totalStderrBytes;
    private bool _disposed;

    /// <summary>Gets the child OS process identifier (guaranteed distinct from host PID).</summary>
    public int ChildProcessId { get; private set; }

    /// <summary>Gets the verified plugin identifier running inside this OS sandbox.</summary>
    public string PluginId { get; private set; }

    /// <summary>Gets whether the child OS sandbox initialized a live GPU compute context.</summary>
    public bool HasGpuContext { get; private set; }

    /// <summary>Gets total bytes drained asynchronously from child <c>stderr</c>.</summary>
    public long DrainedStderrBytes => Volatile.Read(ref _totalStderrBytes);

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
        int startupTimeoutMs = 20000)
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

        IsolatedPluginProcess client = new(proc, proc.StandardInput, proc.StandardOutput, proc.Id, string.Empty);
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

    private JsonObject SendCommand(JsonObject req, int timeoutMs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_rpcLock)
        {
            _stdin.WriteLine(req.ToJsonString());
            _stdin.Flush();

            Task<string?> readTask = _stdout.ReadLineAsync();
            if (!readTask.Wait(timeoutMs))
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
            return JsonNode.Parse(line)?.AsObject()
                ?? throw new InvalidDataException("Invalid JSON response from isolated plugin sandbox.");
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
            throw new InvalidOperationException(
                $"Isolated plugin sandbox '{op}' failed: {resp["error"]?.GetValue<string>() ?? "unknown error"}");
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
}
