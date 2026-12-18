using System.Net;
using System.Text;
using System.Text.Json;
using MxEngine.Platform;

namespace MxEngine.Server;

/// <summary>
/// Offline HTTP API supervisor host (<c>MxEngine.Server</c>, AGENTS.md C-06, C-17, A-60).
/// Delegates all GPU inference to an isolated <c>MxEngine.Worker</c> child process via <see cref="WorkerSupervisor"/>.
/// </summary>
public static class Program
{
    private static readonly string[] SupportedFamilies = ["moss_image", "longcat_avatar", "minimax_h3", "z_image", "qwen_image_21", "yue2"];
    /// <summary>Server entry point.</summary>
    public static async Task<int> Main(string[] args)
    {
        string listenPrefix = FindArg(args, "--listen") ?? "http://127.0.0.1:8188/";
        string workerExe = FindArg(args, "--worker") ?? "dotnet";
        string workerArgs = FindArg(args, "--worker-args") ?? "MxEngine.Worker.dll --ipc";
        string? pluginsDir = FindArg(args, "--plugins-dir");
        if (!string.IsNullOrWhiteSpace(pluginsDir) &&
            !workerArgs.Contains("--plugins-dir", StringComparison.OrdinalIgnoreCase))
        {
            workerArgs += $" --plugins-dir \"{pluginsDir.Replace("\"", "\\\"")}\"";
        }
        string wwwroot = Path.Combine(AppContext.BaseDirectory, "wwwroot");
        string workflowsDir = FindArg(args, "--workflows-dir") ?? Path.Combine(Directory.GetCurrentDirectory(), "workflows");
        string outputsDir = FindArg(args, "--outputs-dir") ?? Path.Combine(Directory.GetCurrentDirectory(), "outputs");
        Directory.CreateDirectory(workflowsDir);
        Directory.CreateDirectory(outputsDir);

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        using var supervisor = new WorkerSupervisor(workerExe, workerArgs);
        using var listener = new HttpListener();
        listener.Prefixes.Add(listenPrefix);
        listener.Start();
        Console.WriteLine($"MxEngine.Server + WebUI listening on {listenPrefix} (wwwroot={wwwroot}, workflows={workflowsDir}, outputs={outputsDir})");

        try
        {
            while (!cts.IsCancellationRequested)
            {
                HttpListenerContext httpCtx = await listener.GetContextAsync().WaitAsync(cts.Token).ConfigureAwait(false);
                _ = HandleRequestSafeAsync(httpCtx, supervisor, wwwroot, workflowsDir, outputsDir, cts.Token);
            }
        }
        catch (OperationCanceledException)
        {
            // graceful shutdown
        }

        return 0;
    }

    private static async Task HandleRequestSafeAsync(
        HttpListenerContext ctx, WorkerSupervisor supervisor, string wwwroot, string workflowsDir, string outputsDir, CancellationToken ct)
    {
        try
        {
            await HandleRequestAsync(ctx, supervisor, wwwroot, workflowsDir, outputsDir, ct).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[MxEngine.Server] Unhandled request error: {ex.Message}");
        }
    }

    private static async Task HandleRequestAsync(
        HttpListenerContext ctx, WorkerSupervisor supervisor, string wwwroot, string workflowsDir, string outputsDir, CancellationToken ct)
    {
        try
        {
            string path = ctx.Request.Url?.AbsolutePath ?? "/";
            string method = ctx.Request.HttpMethod;

            if (method == "GET" && path == "/api/v1/workflows")
            {
                string[] files = Directory.EnumerateFiles(workflowsDir, "*.json")
                    .Select(static f => Path.GetFileNameWithoutExtension(f))
                    .OrderBy(static n => n, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
                await WriteJsonAsync(ctx.Response, 200, new { workflows = files }, ct).ConfigureAwait(false);
                return;
            }

            if (path.StartsWith("/api/v1/workflows/", StringComparison.Ordinal))
            {
                string rawName = Uri.UnescapeDataString(path["/api/v1/workflows/".Length..]);
                string safeName = SanitizeWorkflowName(rawName);
                if (string.IsNullOrEmpty(safeName))
                {
                    await WriteJsonAsync(ctx.Response, 400, new { error = "Invalid workflow name." }, ct).ConfigureAwait(false);
                    return;
                }
                string wfFile = Path.Combine(workflowsDir, $"{safeName}.json");

                if (method == "GET")
                {
                    if (!File.Exists(wfFile))
                    {
                        await WriteJsonAsync(ctx.Response, 404, new { error = "Workflow not found." }, ct).ConfigureAwait(false);
                        return;
                    }
                    byte[] bytes = await File.ReadAllBytesAsync(wfFile, ct).ConfigureAwait(false);
                    ctx.Response.StatusCode = 200;
                    ctx.Response.ContentType = "application/json; charset=utf-8";
                    ctx.Response.ContentLength64 = bytes.Length;
                    await ctx.Response.OutputStream.WriteAsync(bytes, ct).ConfigureAwait(false);
                    ctx.Response.OutputStream.Close();
                    return;
                }

                if (method == "POST" || method == "PUT")
                {
                    using var reader = new StreamReader(ctx.Request.InputStream, Encoding.UTF8);
                    string content = await reader.ReadToEndAsync(ct).ConfigureAwait(false);
                    using JsonDocument _ = JsonDocument.Parse(content); // validate JSON
                    await File.WriteAllTextAsync(wfFile, content, Encoding.UTF8, ct).ConfigureAwait(false);
                    await WriteJsonAsync(ctx.Response, 200, new { saved = true, name = safeName }, ct).ConfigureAwait(false);
                    return;
                }

                if (method == "DELETE")
                {
                    if (File.Exists(wfFile)) File.Delete(wfFile);
                    await WriteJsonAsync(ctx.Response, 200, new { deleted = true, name = safeName }, ct).ConfigureAwait(false);
                    return;
                }
            }

            if (method == "GET" && path == "/healthz")
            {
                WorkerIpcResponse ping = await supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "ping"), ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, 200, ping, ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/api/v1/worker/restart")
            {
                await supervisor.RestartAsync(ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, 200, new { restarted = true, worker_pid = supervisor.CurrentWorkerPid }, ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/api/v1/workflow")
            {
                using var reader = new StreamReader(ctx.Request.InputStream, Encoding.UTF8);
                string workflowJson = await reader.ReadToEndAsync(ct).ConfigureAwait(false);
                WorkerIpcResponse resp = await supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "workflow", WorkflowJson: workflowJson), ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 500, resp, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/api/v1/nodes")
            {
                WorkerIpcResponse nodesResp = await supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "nodes"), ct).ConfigureAwait(false);
                if (!nodesResp.Success)
                {
                    await WriteJsonAsync(ctx.Response, 500, new { error = nodesResp.ErrorMessage ?? "Failed to enumerate nodes." }, ct).ConfigureAwait(false);
                    return;
                }
                await WriteJsonAsync(ctx.Response, 200, new
                {
                    engine = "MxEngine",
                    protocol_version = WorkerIpcProtocol.CurrentVersion,
                    nodes = nodesResp.Nodes ?? Array.Empty<NodeCatalogEntry>(),
                    comfy_mappings = nodesResp.ComfyMappings ?? new Dictionary<string, ComfyNodeMappingDto>(),
                }, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/api/v1/image")
            {
                string? imgPath = ctx.Request.QueryString["path"];
                if (!ServerPathGuard.TryResolveAllowedImagePath(outputsDir, imgPath, out string safeImgPath))
                {
                    await WriteJsonAsync(ctx.Response, 403, new { error = "Access denied: image path outside allowed outputs directory." }, ct).ConfigureAwait(false);
                    return;
                }
                if (!File.Exists(safeImgPath))
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Image not found." }, ct).ConfigureAwait(false);
                    return;
                }
                byte[] imgBytes = await File.ReadAllBytesAsync(safeImgPath, ct).ConfigureAwait(false);
                ctx.Response.StatusCode = 200;
                ctx.Response.ContentType = ServerPathGuard.GetMediaContentType(safeImgPath);
                ctx.Response.ContentLength64 = imgBytes.Length;
                await ctx.Response.OutputStream.WriteAsync(imgBytes, ct).ConfigureAwait(false);
                ctx.Response.OutputStream.Close();
                return;
            }

            if (method == "GET" && path == "/api/v1/media")
            {
                string? mediaPath = ctx.Request.QueryString["path"];
                if (!ServerPathGuard.TryResolveAllowedMediaPath(outputsDir, mediaPath, out string safeMediaPath))
                {
                    await WriteJsonAsync(ctx.Response, 403, new { error = "Access denied: media path outside allowed outputs directory." }, ct).ConfigureAwait(false);
                    return;
                }
                if (!File.Exists(safeMediaPath))
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Media not found." }, ct).ConfigureAwait(false);
                    return;
                }
                byte[] mediaBytes = await File.ReadAllBytesAsync(safeMediaPath, ct).ConfigureAwait(false);
                ctx.Response.StatusCode = 200;
                ctx.Response.ContentType = ServerPathGuard.GetMediaContentType(safeMediaPath);
                ctx.Response.ContentLength64 = mediaBytes.Length;
                await ctx.Response.OutputStream.WriteAsync(mediaBytes, ct).ConfigureAwait(false);
                ctx.Response.OutputStream.Close();
                return;
            }

            if (method == "POST" && path == "/api/v1/t2i")
            {
                using var reader = new StreamReader(ctx.Request.InputStream, Encoding.UTF8);
                string body = await reader.ReadToEndAsync(ct).ConfigureAwait(false);
                T2IJobPayload? job = JsonSerializer.Deserialize<T2IJobPayload>(body, WorkerIpcProtocol.JsonOptions);
                if (job is null)
                {
                    await WriteJsonAsync(ctx.Response, 400, new { error = "Invalid T2I payload." }, ct).ConfigureAwait(false);
                    return;
                }

                WorkerIpcResponse resp = await supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "t2i", job), ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 500, resp, ct).ConfigureAwait(false);
                return;
            }

            // Audit P1-06: ComfyUI-compatible HTTP endpoints (/object_info, /prompt, /history)
            if (method == "GET" && path == "/object_info")
            {
                await WriteJsonAsync(ctx.Response, 200, new
                {
                    engine = "MxEngine",
                    protocol_version = WorkerIpcProtocol.CurrentVersion,
                    supported_families = SupportedFamilies,
                }, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && (path == "/history" || path.StartsWith("/history/", StringComparison.Ordinal)))
            {
                await WriteJsonAsync(ctx.Response, 200, new Dictionary<string, object>(), ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/prompt")
            {
                using var reader = new StreamReader(ctx.Request.InputStream, Encoding.UTF8);
                string promptJson = await reader.ReadToEndAsync(ct).ConfigureAwait(false);
                string promptId = Guid.NewGuid().ToString("N");
                WorkerIpcResponse resp = await supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, promptId, "workflow", WorkflowJson: promptJson), ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 400, new
                {
                    prompt_id = promptId,
                    success = resp.Success,
                    error = resp.ErrorMessage,
                    output_path = resp.OutputPath,
                }, ct).ConfigureAwait(false);
                return;
            }

            // Static WebUI files from wwwroot/ (canonical trailing-separator traversal guard, Audit P0-05)
            if (method == "GET" && ServerPathGuard.TryResolveSafeStaticFile(wwwroot, path, out string full) && File.Exists(full))
            {
                byte[] bytes = await File.ReadAllBytesAsync(full, ct).ConfigureAwait(false);
                ctx.Response.StatusCode = 200;
                ctx.Response.ContentType = Path.GetExtension(full).ToLowerInvariant() switch
                {
                    ".html" => "text/html; charset=utf-8",
                    ".css" => "text/css; charset=utf-8",
                    ".js" => "application/javascript; charset=utf-8",
                    ".json" => "application/json; charset=utf-8",
                    ".png" => "image/png",
                    ".svg" => "image/svg+xml",
                    _ => "application/octet-stream",
                };
                ctx.Response.ContentLength64 = bytes.Length;
                await ctx.Response.OutputStream.WriteAsync(bytes, ct).ConfigureAwait(false);
                ctx.Response.OutputStream.Close();
                return;
            }

            await WriteJsonAsync(ctx.Response, 404, new { error = "Not Found" }, ct).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            try
            {
                await WriteJsonAsync(ctx.Response, 500, new { error = ex.Message }, ct).ConfigureAwait(false);
            }
            catch
            {
                // client disconnected or headers already sent
            }
        }
    }

    private static async Task WriteJsonAsync(HttpListenerResponse response, int statusCode, object payload, CancellationToken ct)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload, WorkerIpcProtocol.JsonOptions));
        response.StatusCode = statusCode;
        response.ContentType = "application/json; charset=utf-8";
        response.ContentLength64 = bytes.Length;
        await response.OutputStream.WriteAsync(bytes, ct).ConfigureAwait(false);
        response.OutputStream.Close();
    }

    private static string SanitizeWorkflowName(string name)
    {
        var sb = new StringBuilder(name.Length);
        foreach (char c in name.Trim())
        {
            if (char.IsLetterOrDigit(c) || c is '-' or '_' or ' ')
            {
                sb.Append(c);
            }
        }
        return sb.ToString().Trim();
    }

    private static string? FindArg(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        }
        return null;
    }
}
