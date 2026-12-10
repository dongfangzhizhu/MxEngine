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

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        using var supervisor = new WorkerSupervisor(workerExe, workerArgs);
        using var listener = new HttpListener();
        listener.Prefixes.Add(listenPrefix);
        listener.Start();
        Console.WriteLine($"MxEngine.Server listening on {listenPrefix} (worker={workerExe})");

        try
        {
            while (!cts.IsCancellationRequested)
            {
                HttpListenerContext httpCtx = await listener.GetContextAsync().WaitAsync(cts.Token).ConfigureAwait(false);
                _ = Task.Run(() => HandleRequestAsync(httpCtx, supervisor, cts.Token), cts.Token);
            }
        }
        catch (OperationCanceledException)
        {
            // graceful shutdown
        }

        return 0;
    }

    private static async Task HandleRequestAsync(HttpListenerContext ctx, WorkerSupervisor supervisor, CancellationToken ct)
    {
        try
        {
            string path = ctx.Request.Url?.AbsolutePath ?? "/";
            string method = ctx.Request.HttpMethod;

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

    private static string? FindArg(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        }
        return null;
    }
}
