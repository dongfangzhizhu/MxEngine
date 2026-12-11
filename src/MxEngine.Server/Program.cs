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
    /// <summary>Server entry point.</summary>
    public static async Task<int> Main(string[] args)
    {
        string listenPrefix = FindArg(args, "--listen") ?? "http://127.0.0.1:8188/";
        string workerExe = FindArg(args, "--worker") ?? "dotnet";
        string workerArgs = FindArg(args, "--worker-args") ?? "MxEngine.Worker.dll --ipc";
        string wwwroot = Path.Combine(AppContext.BaseDirectory, "wwwroot");
        string workflowsDir = FindArg(args, "--workflows-dir") ?? Path.Combine(Directory.GetCurrentDirectory(), "workflows");
        Directory.CreateDirectory(workflowsDir);

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        using var supervisor = new WorkerSupervisor(workerExe, workerArgs);
        using var listener = new HttpListener();
        listener.Prefixes.Add(listenPrefix);
        listener.Start();
        Console.WriteLine($"MxEngine.Server + WebUI listening on {listenPrefix} (wwwroot={wwwroot}, workflows={workflowsDir})");

        try
        {
            while (!cts.IsCancellationRequested)
            {
                HttpListenerContext httpCtx = await listener.GetContextAsync().WaitAsync(cts.Token).ConfigureAwait(false);
                _ = Task.Run(() => HandleRequestAsync(httpCtx, supervisor, wwwroot, workflowsDir, cts.Token), cts.Token);
            }
        }
        catch (OperationCanceledException)
        {
            // graceful shutdown
        }

        return 0;
    }

    private static async Task HandleRequestAsync(HttpListenerContext ctx, WorkerSupervisor supervisor, string wwwroot, string workflowsDir, CancellationToken ct)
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

            if (method == "GET" && path == "/api/v1/image")
            {
                string? imgPath = ctx.Request.QueryString["path"];
                if (string.IsNullOrWhiteSpace(imgPath) || !File.Exists(imgPath) ||
                    !imgPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase))
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Image not found." }, ct).ConfigureAwait(false);
                    return;
                }
                byte[] png = await File.ReadAllBytesAsync(imgPath, ct).ConfigureAwait(false);
                ctx.Response.StatusCode = 200;
                ctx.Response.ContentType = "image/png";
                ctx.Response.ContentLength64 = png.Length;
                await ctx.Response.OutputStream.WriteAsync(png, ct).ConfigureAwait(false);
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

            // Static WebUI files from wwwroot/ (safe path traversal guard)
            if (method == "GET")
            {
                string rel = path == "/" ? "index.html" : path.TrimStart('/');
                string full = Path.GetFullPath(Path.Combine(wwwroot, rel));
                string rootFull = Path.GetFullPath(wwwroot);
                if (full.StartsWith(rootFull, StringComparison.OrdinalIgnoreCase) && File.Exists(full))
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
            }

            await WriteJsonAsync(ctx.Response, 404, new { error = "Not Found" }, ct).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            await WriteJsonAsync(ctx.Response, 500, new { error = ex.Message }, ct).ConfigureAwait(false);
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
