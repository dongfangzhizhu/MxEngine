using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace MxEngine.Plugins;

/// <summary>
/// Out-of-process OS sandbox runner for untrusted third-party plugins (Audit F03, AGENTS.md C-17).
/// <para>
/// Spawns a dedicated child OS process (<c>MxEngine.Worker --plugin-sandbox &lt;pluginDir&gt;</c>) with
/// host secrets scrubbed from its environment (<c>MXENGINE_API_KEY</c>, <c>MXENGINE_TRUSTED_*</c>),
/// communicating strictly over newline-delimited JSON IPC. Reflection or <c>NativeLibrary.Load</c>
/// inside the child plugin CANNOT access host memory, host keys, or sibling plugins.
/// </para>
/// </summary>
public sealed class IsolatedPluginProcess : IDisposable
{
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
    private bool _disposed;

    /// <summary>Gets the child OS process identifier (guaranteed distinct from host PID).</summary>
    public int ChildProcessId { get; }

    /// <summary>Gets the verified plugin identifier running inside this OS sandbox.</summary>
    public string PluginId { get; }

    private IsolatedPluginProcess(Process process, StreamWriter stdin, StreamReader stdout, int childPid, string pluginId)
    {
        _process = process;
        _stdin = stdin;
        _stdout = stdout;
        ChildProcessId = childPid;
        PluginId = pluginId;
    }

    /// <summary>Spawns an isolated child OS sandbox process for <paramref name="pluginDirectory"/>.</summary>
    public static IsolatedPluginProcess Start(
        string workerExecutable,
        string workerAssemblyOrArgs,
        string pluginDirectory,
        IEnumerable<string>? extraSecurityArgs = null,
        int startupTimeoutMs = 15000)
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

        // Scrub sensitive host environment variables from the child plugin sandbox (Audit F03)
        foreach (string secretVar in s_scrubbedEnvVars)
        {
            psi.Environment.Remove(secretVar);
        }

        Process proc = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start isolated plugin sandbox process for '{fullPluginDir}'.");

        try
        {
            var client = new IsolatedPluginProcess(proc, proc.StandardInput, proc.StandardOutput, proc.Id, string.Empty);
            JsonObject ping = client.SendCommand(new JsonObject { ["cmd"] = "ping" }, startupTimeoutMs);
            if (ping["ok"]?.GetValue<bool>() != true)
            {
                string err = ping["error"]?.GetValue<string>() ?? "sandbox startup failed";
                throw new UnauthorizedAccessException($"Isolated plugin sandbox rejected '{fullPluginDir}': {err}");
            }
            int reportedPid = ping["pid"]?.GetValue<int>() ?? proc.Id;
            string pluginId = ping["plugin_id"]?.GetValue<string>() ?? Path.GetFileName(fullPluginDir);
            return new IsolatedPluginProcess(proc, proc.StandardInput, proc.StandardOutput, reportedPid, pluginId);
        }
        catch
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            proc.Dispose();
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

    /// <summary>Checks whether an environment variable is visible inside the child OS sandbox (for security verification).</summary>
    public bool HasEnvironmentVariable(string name, int timeoutMs = 10000)
    {
        JsonObject resp = SendCommand(new JsonObject { ["cmd"] = "check_env", ["name"] = name }, timeoutMs);
        EnsureOk(resp, "check_env");
        return resp["present"]?.GetValue<bool>() == true;
    }

    /// <summary>Executes a node inside the isolated child OS process and returns its JSON-serialized output summary.</summary>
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
                throw new TimeoutException($"Isolated plugin sandbox '{PluginId}' timed out after {timeoutMs} ms.");
            }
            string? line = readTask.Result;
            if (string.IsNullOrWhiteSpace(line))
            {
                string stderr = _process.StandardError.ReadToEnd();
                throw new IOException($"Isolated plugin sandbox exited unexpectedly (exit={(_process.HasExited ? _process.ExitCode : -1)}): {stderr}");
            }
            return JsonNode.Parse(line)?.AsObject()
                ?? throw new InvalidDataException("Invalid JSON response from isolated plugin sandbox.");
        }
    }

    private static void EnsureOk(JsonObject resp, string op)
    {
        if (resp["ok"]?.GetValue<bool>() != true)
        {
            throw new InvalidOperationException($"Isolated plugin sandbox '{op}' failed: {resp["error"]?.GetValue<string>() ?? "unknown error"}");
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
            _process.Dispose();
        }
    }
}
