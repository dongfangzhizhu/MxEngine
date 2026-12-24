using System.Net;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using MxEngine.Platform;

namespace MxEngine.Server;

/// <summary>
/// Offline HTTP API supervisor host (<c>MxEngine.Server</c>, AGENTS.md C-06, C-17, A-60).
/// Delegates all GPU inference to an isolated <c>MxEngine.Worker</c> child process via <see cref="WorkerSupervisor"/>
/// and <see cref="JobQueueManager"/>.
/// </summary>
public static class Program
{
    /// <summary>Server entry point.</summary>
    public static async Task<int> Main(string[] args)
    {
        string listenPrefix = FindArg(args, "--listen") ?? "http://127.0.0.1:8188/";
        string workerExe = FindArg(args, "--worker") ?? "dotnet";
        string workerArgs = BuildWorkerArguments(args);
        string wwwroot = Path.Combine(AppContext.BaseDirectory, "wwwroot");
        string workflowsDir = FindArg(args, "--workflows-dir") ?? Path.Combine(Directory.GetCurrentDirectory(), "workflows");
        string outputsDir = FindArg(args, "--outputs-dir") ?? Path.Combine(Directory.GetCurrentDirectory(), "outputs");

        string? trustedProxiesRaw = FindArg(args, "--trusted-proxies") ?? Environment.GetEnvironmentVariable("MXENGINE_TRUSTED_PROXIES");
        HashSet<string>? trustedProxies = string.IsNullOrWhiteSpace(trustedProxiesRaw)
            ? null
            : trustedProxiesRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

        var security = new ServerSecurityOptions
        {
            ApiKey = FindArg(args, "--api-key") ?? Environment.GetEnvironmentVariable("MXENGINE_API_KEY"),
            CorsOrigin = FindArg(args, "--cors-origin") ?? Environment.GetEnvironmentVariable("MXENGINE_CORS_ORIGIN"),
            MaxRequestBodyBytes = long.TryParse(FindArg(args, "--max-body-bytes"), out long maxBytes) && maxBytes > 0
                ? maxBytes
                : 4L * 1024 * 1024,
            MaxRequestsPerMinute = int.TryParse(FindArg(args, "--rate-limit-rpm"), out int rpm) && rpm >= 0
                ? rpm
                : 240,
            TrustProxyHeaders = args.Contains("--trust-proxy-headers", StringComparer.OrdinalIgnoreCase) || trustedProxies is { Count: > 0 },
            TrustedProxies = trustedProxies,
            CookieSecureMode = FindArg(args, "--cookie-secure") ?? Environment.GetEnvironmentVariable("MXENGINE_COOKIE_SECURE") ?? "auto",
            SessionSigningSecret = FindArg(args, "--session-secret") ?? Environment.GetEnvironmentVariable("MXENGINE_SESSION_SECRET"),
            MaxAuthAttemptsPerMinute = int.TryParse(FindArg(args, "--auth-rate-limit-rpm"), out int authRpm) && authRpm >= 0
                ? authRpm
                : 10,
        };

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

        using var supervisor = new WorkerSupervisor(workerExe, workerArgs);
        using var server = new MxHttpServer(listenPrefix, supervisor, wwwroot, workflowsDir, outputsDir, security);
        server.Start();
        Console.WriteLine($"MxEngine.Server + WebUI listening on {listenPrefix} (wwwroot={wwwroot}, workflows={workflowsDir}, outputs={outputsDir})");
        await server.WaitUntilStoppedAsync(cts.Token).ConfigureAwait(false);
        return 0;
    }

    /// <summary>
    /// Builds Worker CLI arguments, forwarding <c>--plugins-dir</c> AND all plugin security enforcement flags
    /// (<c>--require-plugin-hashes</c>, <c>--require-signed-plugins</c>, <c>--trusted-plugin-keys</c>,
    /// <c>--allowed-plugin-permissions</c>) from <c>MxEngine.Server</c> to <c>MxEngine.Worker</c> (Audit D06).
    /// </summary>
    public static string BuildWorkerArguments(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);
        string workerArgs = FindArg(args, "--worker-args") ?? "MxEngine.Worker.dll --ipc";

        void AppendValueFlag(string flag)
        {
            string? val = FindArg(args, flag);
            if (!string.IsNullOrWhiteSpace(val) &&
                !workerArgs.Contains(flag, StringComparison.OrdinalIgnoreCase))
            {
                workerArgs += $" {flag} \"{val.Replace("\"", "\\\"")}\"";
            }
        }

        void AppendSwitchFlag(string flag)
        {
            if (args.Contains(flag, StringComparer.OrdinalIgnoreCase) &&
                !workerArgs.Contains(flag, StringComparison.OrdinalIgnoreCase))
            {
                workerArgs += $" {flag}";
            }
        }

        AppendValueFlag("--plugins-dir");
        AppendValueFlag("--models-dir");
        AppendValueFlag("--allowed-asset-roots");
        AppendValueFlag("--max-plugin-vram-gb");
        AppendSwitchFlag("--require-plugin-hashes");
        AppendSwitchFlag("--require-signed-plugins");
        AppendValueFlag("--trusted-plugin-keys");
        AppendValueFlag("--allowed-plugin-permissions");
        AppendSwitchFlag("--require-plugin-license");
        AppendValueFlag("--trusted-license-keys");
        AppendValueFlag("--revoked-plugin-keys");
        AppendValueFlag("--revoked-license-ids");
        AppendValueFlag("--machine-fingerprint");
        AppendSwitchFlag("--isolated-plugins");
        AppendSwitchFlag("--isolate-plugins");
        AppendSwitchFlag("--dev-unsafe");
        AppendSwitchFlag("--dev-unsafe-disable-sandbox");
        AppendSwitchFlag("--dev-unsafe-allow-unhashed");
        return workerArgs;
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

/// <summary>
/// Testable HTTP server implementing MxEngine v1 REST + SSE + multi-job queue + ComfyUI-compatible
/// <c>/object_info</c>, <c>/prompt</c>, <c>/history</c>, <c>/queue</c> + Range-streaming media + API security
/// (Audit P1-01, P1-02, P1-05, P3-01, P3-02).
/// </summary>
public sealed class MxHttpServer : IDisposable
{
    private readonly string _listenPrefix;
    private readonly WorkerSupervisor _supervisor;
    private readonly JobQueueManager _queue;
    private readonly string _wwwroot;
    private readonly string _workflowsDir;
    private readonly string _outputsDir;
    private readonly ServerSecurityOptions _security;
    private readonly ServerRateLimiter _rateLimiter;
    private readonly ServerRateLimiter.AuthBruteForceLimiter _authLimiter;
    private readonly ServerRateLimiter.StreamTicketStore _streamTickets = new();
    private readonly AuthSessionStore _sessions;
    private readonly HttpListener _listener = new();
    private readonly CancellationTokenSource _cts = new();
    private readonly SemaphoreSlim _catalogCacheLock = new(1, 1);
    private int _cachedCatalogWorkerPid = -1;
    private WorkerIpcResponse? _cachedNodesResp;
    private Dictionary<string, object>? _cachedObjectInfo;
    private int _catalogFetchCount;
    private Task? _acceptLoop;
    private bool _disposed;

    /// <summary>Gets the backing job queue manager.</summary>
    public JobQueueManager Queue => _queue;

    /// <summary>Gets how many times the server fetched the node catalog from the Worker over IPC (Audit D15 cache observability).</summary>
    public int CatalogFetchCount => Volatile.Read(ref _catalogFetchCount);

    /// <summary>Initializes an HTTP server bound to <paramref name="listenPrefix"/>.</summary>
    public MxHttpServer(
        string listenPrefix,
        WorkerSupervisor supervisor,
        string wwwroot,
        string workflowsDir,
        string outputsDir,
        ServerSecurityOptions? security = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(listenPrefix);
        _listenPrefix = listenPrefix;
        _supervisor = supervisor ?? throw new ArgumentNullException(nameof(supervisor));
        _wwwroot = wwwroot;
        _workflowsDir = workflowsDir;
        _outputsDir = outputsDir;
        _security = security ?? new ServerSecurityOptions();
        _rateLimiter = new ServerRateLimiter(_security.MaxRequestsPerMinute, _security.MaxTrackedRateLimitClients);
        _authLimiter = new ServerRateLimiter.AuthBruteForceLimiter(_security.MaxAuthAttemptsPerMinute);
        Directory.CreateDirectory(_workflowsDir);
        Directory.CreateDirectory(_outputsDir);
        _sessions = new AuthSessionStore(_security.SessionSigningSecret, Path.Combine(_workflowsDir, ".mx_session_secret"));
        _queue = new JobQueueManager(supervisor, Path.Combine(_workflowsDir, "history.json"));
        _listener.Prefixes.Add(_listenPrefix);
    }

    /// <summary>Starts listening for HTTP requests.</summary>
    public void Start()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _listener.Start();
        _acceptLoop = Task.Run(AcceptLoopAsync);
    }

    /// <summary>Waits until <paramref name="ct"/> is cancelled or the server stops.</summary>
    public async Task WaitUntilStoppedAsync(CancellationToken ct)
    {
        using CancellationTokenRegistration reg = ct.Register(() =>
        {
            try { _cts.Cancel(); _listener.Stop(); } catch { }
        });
        if (_acceptLoop is not null)
        {
            await _acceptLoop.ConfigureAwait(false);
        }
    }

    private async Task AcceptLoopAsync()
    {
        try
        {
            while (!_cts.IsCancellationRequested)
            {
                HttpListenerContext httpCtx = await _listener.GetContextAsync().WaitAsync(_cts.Token).ConfigureAwait(false);
                _ = HandleRequestSafeAsync(httpCtx, _cts.Token);
            }
        }
        catch (OperationCanceledException)
        {
            // graceful stop
        }
        catch (HttpListenerException)
        {
            // listener closed
        }
        catch (ObjectDisposedException)
        {
            // disposed
        }
    }

    private async Task HandleRequestSafeAsync(HttpListenerContext ctx, CancellationToken ct)
    {
        try
        {
            await HandleRequestAsync(ctx, ct).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[MxEngine.Server] Unhandled request error: {ex.Message}");
        }
    }

    private async Task HandleRequestAsync(HttpListenerContext ctx, CancellationToken ct)
    {
        try
        {
            string path = ctx.Request.Url?.AbsolutePath ?? "/";
            string method = ctx.Request.HttpMethod;

            // Audit P1-05: optional CORS headers & preflight handling
            if (!string.IsNullOrWhiteSpace(_security.CorsOrigin))
            {
                ctx.Response.Headers["Access-Control-Allow-Origin"] = _security.CorsOrigin;
                ctx.Response.Headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key";
                ctx.Response.Headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS";
                if (method == "OPTIONS")
                {
                    ctx.Response.StatusCode = 204;
                    ctx.Response.OutputStream.Close();
                    return;
                }
            }

            // Audit P1-05, D14, H07: bounded per-IP sliding window rate limiter honoring trusted reverse proxies
            string? remoteIp = ctx.Request.RemoteEndPoint?.Address.ToString();
            string clientIp = ServerRateLimiter.ResolveClientIp(
                remoteIp,
                ctx.Request.Headers["X-Forwarded-For"],
                _security.TrustProxyHeaders,
                _security.TrustedProxies);
            if (!_rateLimiter.TryAcquire(clientIp))
            {
                ctx.Response.Headers["Retry-After"] = "60";
                await WriteJsonAsync(ctx.Response, 429, new { error = "Too Many Requests" }, ct).ConfigureAwait(false);
                return;
            }

            // Audit G06: public auth status check (never leaks secrets; lets WebUI show accurate lock badge)
            if (method == "GET" && path == "/api/v1/auth/status")
            {
                bool authReq = !string.IsNullOrEmpty(_security.ApiKey);
                bool authed = !authReq ||
                    ServerRateLimiter.IsAuthorized(_security.ApiKey, ctx.Request.Headers["Authorization"], ctx.Request.Headers["X-API-Key"]) ||
                    _sessions.IsValid(ExtractSessionCookie(ctx.Request));
                await WriteJsonAsync(ctx.Response, 200, new { auth_required = authReq, authenticated = authed }, ct).ConfigureAwait(false);
                return;
            }

            // Audit G06, H07: logout revokes the HttpOnly session cookie even if already expired
            if (method == "POST" && path == "/api/v1/auth/logout")
            {
                string? sid = ExtractSessionCookie(ctx.Request);
                if (!string.IsNullOrEmpty(sid)) _sessions.Revoke(sid);
                bool secureCookie = ServerRateLimiter.ShouldSetSecureCookie(
                    ctx.Request.IsSecureConnection, remoteIp, ctx.Request.Headers["X-Forwarded-Proto"], _security);
                string secureAttr = secureCookie ? "; Secure" : string.Empty;
                ctx.Response.Headers.Add("Set-Cookie", $"mx_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0{secureAttr}");
                await WriteJsonAsync(ctx.Response, 200, new { logged_out = true }, ct).ConfigureAwait(false);
                return;
            }

            // Audit G06, H07: dedicated brute-force rate-limited login endpoint issuing stateless HMAC-SHA256 HttpOnly cookie
            if (method == "POST" && path == "/api/v1/auth/session")
            {
                if (!_authLimiter.TryAllowAttempt(clientIp, out int retryAfterSec))
                {
                    ctx.Response.Headers["Retry-After"] = retryAfterSec.ToString(System.Globalization.CultureInfo.InvariantCulture);
                    await WriteJsonAsync(ctx.Response, 429, new { error = "Too many authentication attempts. Please retry later.", retry_after_seconds = retryAfterSec }, ct).ConfigureAwait(false);
                    return;
                }

                bool headerAuthed = ServerRateLimiter.IsAuthorized(
                    _security.ApiKey,
                    ctx.Request.Headers["Authorization"],
                    ctx.Request.Headers["X-API-Key"]);
                if (!headerAuthed)
                {
                    int backoff = _authLimiter.RecordFailure(clientIp);
                    if (backoff > 0)
                    {
                        ctx.Response.Headers["Retry-After"] = backoff.ToString(System.Globalization.CultureInfo.InvariantCulture);
                        await WriteJsonAsync(ctx.Response, 429, new { error = "Too many failed authentication attempts.", retry_after_seconds = backoff }, ct).ConfigureAwait(false);
                        return;
                    }
                    await WriteJsonAsync(ctx.Response, 401, new { error = "Unauthorized: valid API key header required to start session." }, ct).ConfigureAwait(false);
                    return;
                }

                _authLimiter.RecordSuccess(clientIp);
                bool remember = false;
                if (ctx.Request.HasEntityBody)
                {
                    using var sr = new StreamReader(ctx.Request.InputStream, Encoding.UTF8, leaveOpen: true);
                    char[] buf = new char[4096];
                    int nRead = await sr.ReadAsync(buf.AsMemory(0, buf.Length), ct).ConfigureAwait(false);
                    string rawBody = new(buf, 0, nRead);
                    if (!string.IsNullOrWhiteSpace(rawBody))
                    {
                        try
                        {
                            using JsonDocument doc = JsonDocument.Parse(rawBody);
                            if (doc.RootElement.TryGetProperty("remember", out JsonElement remEl) && remEl.ValueKind == JsonValueKind.True)
                            {
                                remember = true;
                            }
                        }
                        catch (JsonException) { }
                    }
                }
                int ttlSeconds = remember ? 86400 : 1800;
                string token = _sessions.CreateSession(TimeSpan.FromSeconds(ttlSeconds));
                bool secureCookie = ServerRateLimiter.ShouldSetSecureCookie(
                    ctx.Request.IsSecureConnection, remoteIp, ctx.Request.Headers["X-Forwarded-Proto"], _security);
                string secureAttr = secureCookie ? "; Secure" : string.Empty;
                string maxAgeAttr = remember ? $"; Max-Age={ttlSeconds}" : string.Empty;
                ctx.Response.Headers.Add("Set-Cookie", $"mx_session={token}; HttpOnly; SameSite=Strict; Path=/{maxAgeAttr}{secureAttr}");
                await WriteJsonAsync(ctx.Response, 200, new { authenticated = true, expires_in_seconds = ttlSeconds, secure_cookie = secureCookie }, ct).ConfigureAwait(false);
                return;
            }

            // Audit P1-05, D14, E02, G06, H07:
            // - Standard API routes accept Header-Only API key (Authorization: Bearer or X-API-Key) OR a stateless
            //   HMAC-SHA256 HttpOnly; SameSite=Strict session cookie (mx_session) created via POST /api/v1/auth/session.
            //   Query-string ?api_key= is ALWAYS rejected!
            // - Browser streaming endpoints (/ws, /api/v1/events) ALSO accept a short-lived single-use ?ticket=
            //   issued by POST /api/v1/auth/stream-ticket.
            bool isStreamingRoute = method == "GET" && path is "/ws" or "/api/v1/events";
            bool isProtectedRoute = path.StartsWith("/api/", StringComparison.Ordinal) ||
                path is "/prompt" or "/queue" or "/history" or "/object_info" or "/ws" ||
                path.StartsWith("/history/", StringComparison.Ordinal) ||
                path.StartsWith("/object_info/", StringComparison.Ordinal);

            if (isProtectedRoute)
            {
                bool headerAuthed = ServerRateLimiter.IsAuthorized(
                    _security.ApiKey,
                    ctx.Request.Headers["Authorization"],
                    ctx.Request.Headers["X-API-Key"]);
                bool sessionAuthed = !headerAuthed &&
                    (string.IsNullOrEmpty(_security.ApiKey) || _sessions.IsValid(ExtractSessionCookie(ctx.Request)));
                bool ticketAuthed = !headerAuthed && !sessionAuthed && isStreamingRoute &&
                    _streamTickets.TryConsumeTicket(ctx.Request.QueryString["ticket"]);
                if (!headerAuthed && !sessionAuthed && !ticketAuthed)
                {
                    await WriteJsonAsync(
                        ctx.Response,
                        401,
                        new
                        {
                            error = isStreamingRoute
                                ? "Unauthorized: provide Authorization/X-API-Key header, an HttpOnly mx_session cookie, or a single-use ?ticket=."
                                : "Unauthorized: valid API key header or HttpOnly mx_session cookie required.",
                        },
                        ct).ConfigureAwait(false);
                    return;
                }
            }

            // Audit E02: short-lived single-use stream ticket exchange for browser WebSocket (/ws) & SSE (/api/v1/events)
            if (method == "POST" && path == "/api/v1/auth/stream-ticket")
            {
                (string ticket, int expiresInSeconds) = _streamTickets.IssueTicket();
                await WriteJsonAsync(ctx.Response, 200, new { ticket, expires_in_seconds = expiresInSeconds }, ct).ConfigureAwait(false);
                return;
            }

            // Audit D15: standard ComfyUI WebSocket progress endpoint (/ws)
            if (method == "GET" && path == "/ws")
            {
                if (!ctx.Request.IsWebSocketRequest)
                {
                    await WriteJsonAsync(ctx.Response, 400, new { error = "Expected WebSocket upgrade request on /ws." }, ct).ConfigureAwait(false);
                    return;
                }
                await HandleComfyWebSocketAsync(ctx, ct).ConfigureAwait(false);
                return;
            }

            // Audit P3-01: real Server-Sent Events (SSE) progress stream
            if (method == "GET" && path == "/api/v1/events")
            {
                await HandleSseStreamAsync(ctx, ct).ConfigureAwait(false);
                return;
            }

            // Audit P3-02: multi-job queue inspection & cooperative cancellation
            if (method == "GET" && (path == "/api/v1/queue" || path == "/queue"))
            {
                await WriteJsonAsync(ctx.Response, 200, _queue.GetQueueSnapshot(), ct).ConfigureAwait(false);
                return;
            }

            if (path.StartsWith("/api/v1/queue/", StringComparison.Ordinal))
            {
                string rest = path["/api/v1/queue/".Length..];
                if (method == "POST" && rest.EndsWith("/cancel", StringComparison.Ordinal))
                {
                    string jobId = Uri.UnescapeDataString(rest[..^"/cancel".Length]);
                    bool cancelled = await _queue.CancelJobAsync(jobId, ct).ConfigureAwait(false);
                    await WriteJsonAsync(ctx.Response, cancelled ? 200 : 404, new { job_id = jobId, cancelled }, ct).ConfigureAwait(false);
                    return;
                }
                if (method == "DELETE")
                {
                    string jobId = Uri.UnescapeDataString(rest);
                    bool cancelled = await _queue.CancelJobAsync(jobId, ct).ConfigureAwait(false);
                    await WriteJsonAsync(ctx.Response, cancelled ? 200 : 404, new { job_id = jobId, deleted = cancelled }, ct).ConfigureAwait(false);
                    return;
                }
            }

            if (method == "GET" && path.StartsWith("/api/v1/jobs/", StringComparison.Ordinal))
            {
                string jobId = Uri.UnescapeDataString(path["/api/v1/jobs/".Length..]);
                ServerJobRecord? rec = _queue.GetJob(jobId);
                if (rec is null)
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Job not found." }, ct).ConfigureAwait(false);
                    return;
                }
                await WriteJsonAsync(ctx.Response, 200, new
                {
                    job_id = rec.JobId,
                    number = rec.Number,
                    kind = rec.Kind,
                    status = rec.Status,
                    current_node = rec.CurrentNodeId,
                    step = rec.Step,
                    total_steps = rec.TotalSteps,
                    output_path = rec.OutputPath,
                    artifacts = rec.Artifacts,
                    error = rec.ErrorMessage,
                    elapsed_ms = rec.ElapsedMs,
                    worker_pid = rec.WorkerPid,
                }, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/api/v1/workflows")
            {
                string[] files = Directory.EnumerateFiles(_workflowsDir, "*.json")
                    .Select(static f => Path.GetFileNameWithoutExtension(f))
                    .Where(static n => !string.Equals(n, "history", StringComparison.OrdinalIgnoreCase))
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
                string wfFile = Path.Combine(_workflowsDir, $"{safeName}.json");

                if (method == "GET")
                {
                    if (!File.Exists(wfFile))
                    {
                        await WriteJsonAsync(ctx.Response, 404, new { error = "Workflow not found." }, ct).ConfigureAwait(false);
                        return;
                    }
                    await JobQueueManager.StreamFileWithRangeAsync(
                        ctx.Request, ctx.Response, wfFile, "application/json; charset=utf-8", ct).ConfigureAwait(false);
                    return;
                }

                if (method == "POST" || method == "PUT")
                {
                    (bool tooLarge, string content) = await JobQueueManager.ReadBodyWithLimitAsync(
                        ctx.Request, _security.MaxRequestBodyBytes, ct).ConfigureAwait(false);
                    if (tooLarge)
                    {
                        ctx.Response.KeepAlive = false;
                        await WriteJsonAsync(ctx.Response, 413, new { error = "Request body exceeds maximum size limit." }, ct).ConfigureAwait(false);
                        return;
                    }
                    using JsonDocument _ = JsonDocument.Parse(content);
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
                WorkerIpcResponse ping = await _supervisor.SendAsync(
                    new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "ping"), ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, 200, ping, ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/api/v1/worker/restart")
            {
                await _supervisor.RestartAsync(ct).ConfigureAwait(false);
                InvalidateCatalogCache();
                await WriteJsonAsync(ctx.Response, 200, new { restarted = true, worker_pid = _supervisor.CurrentWorkerPid }, ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/api/v1/workflow")
            {
                (bool tooLarge, string workflowJson) = await JobQueueManager.ReadBodyWithLimitAsync(
                    ctx.Request, _security.MaxRequestBodyBytes, ct).ConfigureAwait(false);
                if (tooLarge)
                {
                    ctx.Response.KeepAlive = false;
                    await WriteJsonAsync(ctx.Response, 413, new { error = "Request body exceeds maximum size limit." }, ct).ConfigureAwait(false);
                    return;
                }

                ServerJobRecord rec = _queue.EnqueueWorkflow(workflowJson, kind: "workflow");
                if (string.Equals(ctx.Request.QueryString["async"], "1", StringComparison.Ordinal))
                {
                    await WriteJsonAsync(ctx.Response, 202, new { job_id = rec.JobId, number = rec.Number, status = rec.Status }, ct).ConfigureAwait(false);
                    return;
                }

                WorkerIpcResponse resp = await rec.Completion.Task.WaitAsync(ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 500, resp, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/api/v1/nodes")
            {
                (WorkerIpcResponse nodesResp, _) = await GetCachedCatalogAsync(ct).ConfigureAwait(false);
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

            // Audit P1-05: streaming FileStream + HTTP Range (206 Partial Content) for image and media files
            if (method == "GET" && path == "/api/v1/image")
            {
                string? imgPath = ctx.Request.QueryString["path"];
                if (!ServerPathGuard.TryResolveAllowedImagePath(_outputsDir, imgPath, out string safeImgPath))
                {
                    await WriteJsonAsync(ctx.Response, 403, new { error = "Access denied: image path outside allowed outputs directory." }, ct).ConfigureAwait(false);
                    return;
                }
                if (!File.Exists(safeImgPath))
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Image not found." }, ct).ConfigureAwait(false);
                    return;
                }
                await JobQueueManager.StreamFileWithRangeAsync(
                    ctx.Request, ctx.Response, safeImgPath, ServerPathGuard.GetMediaContentType(safeImgPath), ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/api/v1/media")
            {
                string? mediaPath = ctx.Request.QueryString["path"];
                if (!ServerPathGuard.TryResolveAllowedMediaPath(_outputsDir, mediaPath, out string safeMediaPath))
                {
                    await WriteJsonAsync(ctx.Response, 403, new { error = "Access denied: media path outside allowed outputs directory." }, ct).ConfigureAwait(false);
                    return;
                }
                if (!File.Exists(safeMediaPath))
                {
                    await WriteJsonAsync(ctx.Response, 404, new { error = "Media not found." }, ct).ConfigureAwait(false);
                    return;
                }
                await JobQueueManager.StreamFileWithRangeAsync(
                    ctx.Request, ctx.Response, safeMediaPath, ServerPathGuard.GetMediaContentType(safeMediaPath), ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/api/v1/t2i")
            {
                (bool tooLarge, string body) = await JobQueueManager.ReadBodyWithLimitAsync(
                    ctx.Request, _security.MaxRequestBodyBytes, ct).ConfigureAwait(false);
                if (tooLarge)
                {
                    ctx.Response.KeepAlive = false;
                    await WriteJsonAsync(ctx.Response, 413, new { error = "Request body exceeds maximum size limit." }, ct).ConfigureAwait(false);
                    return;
                }
                T2IJobPayload? job = JsonSerializer.Deserialize<T2IJobPayload>(body, WorkerIpcProtocol.JsonOptions);
                if (job is null)
                {
                    await WriteJsonAsync(ctx.Response, 400, new { error = "Invalid T2I payload." }, ct).ConfigureAwait(false);
                    return;
                }

                ServerJobRecord rec = _queue.EnqueueT2I(job);
                WorkerIpcResponse resp = await rec.Completion.Task.WaitAsync(ct).ConfigureAwait(false);
                await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 500, resp, ct).ConfigureAwait(false);
                return;
            }

            // Audit P1-02, D15: ComfyUI-compatible /object_info cached by Worker PID (zero redundant IPC round-trips!)
            if (method == "GET" && (path == "/object_info" || path.StartsWith("/object_info/", StringComparison.Ordinal)))
            {
                (WorkerIpcResponse nodesResp, Dictionary<string, object> fullSchema) = await GetCachedCatalogAsync(ct).ConfigureAwait(false);
                if (!nodesResp.Success)
                {
                    await WriteJsonAsync(ctx.Response, 500, new { error = nodesResp.ErrorMessage ?? "Failed to enumerate nodes." }, ct).ConfigureAwait(false);
                    return;
                }
                if (path == "/object_info")
                {
                    await WriteJsonAsync(ctx.Response, 200, fullSchema, ct).ConfigureAwait(false);
                    return;
                }
                string requestedClass = Uri.UnescapeDataString(path["/object_info/".Length..]);
                if (fullSchema.TryGetValue(requestedClass, out object? entry))
                {
                    await WriteJsonAsync(ctx.Response, 200, new Dictionary<string, object> { [requestedClass] = entry }, ct).ConfigureAwait(false);
                }
                else
                {
                    await WriteJsonAsync(ctx.Response, 404, new Dictionary<string, object>(), ct).ConfigureAwait(false);
                }
                return;
            }

            if (method == "GET" && (path == "/history" || path.StartsWith("/history/", StringComparison.Ordinal)))
            {
                string? promptId = path.Length > "/history/".Length
                    ? Uri.UnescapeDataString(path["/history/".Length..])
                    : null;
                await WriteJsonAsync(ctx.Response, 200, _queue.GetComfyHistory(promptId), ct).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/prompt")
            {
                (bool tooLarge, string rawBody) = await JobQueueManager.ReadBodyWithLimitAsync(
                    ctx.Request, _security.MaxRequestBodyBytes, ct).ConfigureAwait(false);
                if (tooLarge)
                {
                    ctx.Response.KeepAlive = false;
                    await WriteJsonAsync(ctx.Response, 413, new { error = "Request body exceeds maximum size limit." }, ct).ConfigureAwait(false);
                    return;
                }
                string normalizedWorkflow;
                try
                {
                    normalizedWorkflow = JobQueueManager.NormalizePromptPayload(rawBody);
                }
                catch (Exception ex) when (ex is JsonException or InvalidDataException)
                {
                    await WriteJsonAsync(ctx.Response, 400, new { error = ex.Message, node_errors = new Dictionary<string, object>() }, ct).ConfigureAwait(false);
                    return;
                }

                ServerJobRecord rec = _queue.EnqueueWorkflow(normalizedWorkflow, kind: "prompt");
                if (string.Equals(ctx.Request.QueryString["sync"], "1", StringComparison.Ordinal))
                {
                    WorkerIpcResponse resp = await rec.Completion.Task.WaitAsync(ct).ConfigureAwait(false);
                    await WriteJsonAsync(ctx.Response, resp.Success ? 200 : 400, new
                    {
                        prompt_id = rec.JobId,
                        number = rec.Number,
                        node_errors = new Dictionary<string, object>(),
                        success = resp.Success,
                        error = resp.ErrorMessage,
                        output_path = resp.OutputPath,
                    }, ct).ConfigureAwait(false);
                    return;
                }

                await WriteJsonAsync(ctx.Response, 200, new
                {
                    prompt_id = rec.JobId,
                    number = rec.Number,
                    node_errors = new Dictionary<string, object>(),
                }, ct).ConfigureAwait(false);
                return;
            }

            // Static WebUI files from wwwroot/ (canonical trailing-separator traversal guard)
            if (method == "GET" && ServerPathGuard.TryResolveSafeStaticFile(_wwwroot, path, out string full) && File.Exists(full))
            {
                string contentType = Path.GetExtension(full).ToLowerInvariant() switch
                {
                    ".html" => "text/html; charset=utf-8",
                    ".css" => "text/css; charset=utf-8",
                    ".js" => "application/javascript; charset=utf-8",
                    ".json" => "application/json; charset=utf-8",
                    ".png" => "image/png",
                    ".svg" => "image/svg+xml",
                    _ => "application/octet-stream",
                };
                await JobQueueManager.StreamFileWithRangeAsync(ctx.Request, ctx.Response, full, contentType, ct).ConfigureAwait(false);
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

    private void InvalidateCatalogCache()
    {
        _cachedCatalogWorkerPid = -1;
        _cachedNodesResp = null;
        _cachedObjectInfo = null;
    }

    private async Task<(WorkerIpcResponse NodesResp, Dictionary<string, object> ObjectInfo)> GetCachedCatalogAsync(CancellationToken ct)
    {
        int currentPid = _supervisor.CurrentWorkerPid;
        if (currentPid > 0 && currentPid == _cachedCatalogWorkerPid &&
            _cachedNodesResp is not null && _cachedObjectInfo is not null)
        {
            return (_cachedNodesResp, _cachedObjectInfo);
        }

        await _catalogCacheLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            currentPid = _supervisor.CurrentWorkerPid;
            if (currentPid > 0 && currentPid == _cachedCatalogWorkerPid &&
                _cachedNodesResp is not null && _cachedObjectInfo is not null)
            {
                return (_cachedNodesResp, _cachedObjectInfo);
            }

            WorkerIpcResponse resp = await _supervisor.SendAsync(
                new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, Guid.NewGuid().ToString("N"), "nodes"), ct).ConfigureAwait(false);
            Interlocked.Increment(ref _catalogFetchCount);
            Dictionary<string, object> schema = resp.Success
                ? JobQueueManager.BuildComfyObjectInfo(resp.Nodes ?? [])
                : new Dictionary<string, object>(StringComparer.Ordinal);
            if (resp.Success)
            {
                _cachedCatalogWorkerPid = resp.WorkerPid > 0 ? resp.WorkerPid : _supervisor.CurrentWorkerPid;
                _cachedNodesResp = resp;
                _cachedObjectInfo = schema;
            }
            return (resp, schema);
        }
        finally
        {
            _catalogCacheLock.Release();
        }
    }

    /// <summary>
    /// Standard ComfyUI WebSocket progress endpoint (<c>GET /ws</c>, Audit D15) emitting authentic
    /// <c>status</c>, <c>execution_start</c>, <c>executing</c>, <c>progress</c>, <c>executed</c>,
    /// and <c>execution_error</c> JSON frames.
    /// </summary>
    private async Task HandleComfyWebSocketAsync(HttpListenerContext ctx, CancellationToken ct)
    {
        string sid = ctx.Request.QueryString["clientId"] ?? Guid.NewGuid().ToString("N");
        HttpListenerWebSocketContext wsCtx = await ctx.AcceptWebSocketAsync(subProtocol: null).ConfigureAwait(false);
        using WebSocket ws = wsCtx.WebSocket;
        using var wsCts = CancellationTokenSource.CreateLinkedTokenSource(ct);

        (Guid subId, ChannelReader<ServerProgressEvent> reader) = _queue.SubscribeSse();
        Task recvTask = Task.Run(async () =>
        {
            byte[] buf = new byte[1024];
            try
            {
                while (ws.State == WebSocketState.Open && !wsCts.IsCancellationRequested)
                {
                    WebSocketReceiveResult r = await ws.ReceiveAsync(buf, wsCts.Token).ConfigureAwait(false);
                    if (r.MessageType == WebSocketMessageType.Close)
                    {
                        await ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "bye", CancellationToken.None).ConfigureAwait(false);
                        break;
                    }
                }
            }
            catch
            {
                // client disconnected
            }
            finally
            {
                wsCts.Cancel();
            }
        }, CancellationToken.None);

        async Task SendWsJsonAsync(object payload)
        {
            if (ws.State != WebSocketState.Open) return;
            byte[] bytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload, WorkerIpcProtocol.JsonOptions));
            await ws.SendAsync(bytes, WebSocketMessageType.Text, endOfMessage: true, wsCts.Token).ConfigureAwait(false);
        }

        try
        {
            await SendWsJsonAsync(new
            {
                type = "status",
                data = new
                {
                    status = new { exec_info = new { queue_remaining = _queue.RemainingQueueCount } },
                    sid,
                },
            }).ConfigureAwait(false);

            await foreach (ServerProgressEvent evt in reader.ReadAllAsync(wsCts.Token).ConfigureAwait(false))
            {
                switch (evt.EventType)
                {
                    case "job_queued":
                        await SendWsJsonAsync(new
                        {
                            type = "status",
                            data = new { status = new { exec_info = new { queue_remaining = _queue.RemainingQueueCount } } },
                        }).ConfigureAwait(false);
                        break;
                    case "job_started":
                        await SendWsJsonAsync(new
                        {
                            type = "execution_start",
                            data = new { prompt_id = evt.JobId },
                        }).ConfigureAwait(false);
                        break;
                    case "progress":
                        if (!string.IsNullOrWhiteSpace(evt.NodeId))
                        {
                            await SendWsJsonAsync(new
                            {
                                type = "executing",
                                data = new { node = evt.NodeId, prompt_id = evt.JobId },
                            }).ConfigureAwait(false);
                        }
                        if (evt.Step.HasValue && evt.TotalSteps.HasValue)
                        {
                            await SendWsJsonAsync(new
                            {
                                type = "progress",
                                data = new
                                {
                                    value = evt.Step.Value,
                                    max = evt.TotalSteps.Value,
                                    prompt_id = evt.JobId,
                                    node = evt.NodeId,
                                },
                            }).ConfigureAwait(false);
                        }
                        break;
                    case "job_completed":
                        await SendWsJsonAsync(new
                        {
                            type = "executed",
                            data = new
                            {
                                node = evt.NodeId ?? "output",
                                prompt_id = evt.JobId,
                                output = new { path = evt.OutputPath },
                            },
                        }).ConfigureAwait(false);
                        await SendWsJsonAsync(new
                        {
                            type = "executing",
                            data = new { node = (string?)null, prompt_id = evt.JobId },
                        }).ConfigureAwait(false);
                        await SendWsJsonAsync(new
                        {
                            type = "status",
                            data = new { status = new { exec_info = new { queue_remaining = _queue.RemainingQueueCount } } },
                        }).ConfigureAwait(false);
                        break;
                    case "job_failed":
                    case "job_cancelled":
                        await SendWsJsonAsync(new
                        {
                            type = "execution_error",
                            data = new
                            {
                                prompt_id = evt.JobId,
                                node_id = evt.NodeId,
                                exception_message = evt.Message ?? evt.Status,
                            },
                        }).ConfigureAwait(false);
                        await SendWsJsonAsync(new
                        {
                            type = "executing",
                            data = new { node = (string?)null, prompt_id = evt.JobId },
                        }).ConfigureAwait(false);
                        break;
                }
            }
        }
        catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or HttpListenerException or IOException)
        {
            // client closed WebSocket
        }
        finally
        {
            _queue.UnsubscribeSse(subId);
            wsCts.Cancel();
            try { await recvTask.ConfigureAwait(false); } catch { }
        }
    }

    private async Task HandleSseStreamAsync(HttpListenerContext ctx, CancellationToken ct)
    {
        ctx.Response.StatusCode = 200;
        ctx.Response.ContentType = "text/event-stream; charset=utf-8";
        ctx.Response.Headers["Cache-Control"] = "no-cache";
        ctx.Response.Headers["X-Accel-Buffering"] = "no";
        ctx.Response.SendChunked = true;

        (Guid subId, ChannelReader<ServerProgressEvent> reader) = _queue.SubscribeSse();
        try
        {
            byte[] connected = Encoding.UTF8.GetBytes("event: connected\ndata: {\"engine\":\"MxEngine\"}\n\n");
            await ctx.Response.OutputStream.WriteAsync(connected, ct).ConfigureAwait(false);
            await ctx.Response.OutputStream.FlushAsync(ct).ConfigureAwait(false);

            await foreach (ServerProgressEvent evt in reader.ReadAllAsync(ct).ConfigureAwait(false))
            {
                string json = JsonSerializer.Serialize(evt, WorkerIpcProtocol.JsonOptions);
                byte[] frame = Encoding.UTF8.GetBytes($"event: {evt.EventType}\ndata: {json}\n\n");
                await ctx.Response.OutputStream.WriteAsync(frame, ct).ConfigureAwait(false);
                await ctx.Response.OutputStream.FlushAsync(ct).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is OperationCanceledException or HttpListenerException or IOException)
        {
            // client closed SSE stream
        }
        finally
        {
            _queue.UnsubscribeSse(subId);
            try { ctx.Response.OutputStream.Close(); } catch { }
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

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _cts.Cancel();
        try { _listener.Stop(); _listener.Close(); } catch { }
        _queue.Dispose();
        _catalogCacheLock.Dispose();
        _cts.Dispose();
    }

    private static string? ExtractSessionCookie(HttpListenerRequest request)
    {
        string? rawCookie = request.Headers["Cookie"];
        if (string.IsNullOrWhiteSpace(rawCookie)) return null;
        foreach (string part in rawCookie.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int eq = part.IndexOf('=');
            if (eq > 0 && part[..eq].Trim().Equals("mx_session", StringComparison.Ordinal))
            {
                return part[(eq + 1)..].Trim();
            }
        }
        return null;
    }

    /// <summary>
    /// Stateless HMAC-SHA256 signed session token store that survives server restarts via persistent signing key
    /// while supporting immediate logout revocation (Audit H07).
    /// </summary>
    private sealed class AuthSessionStore
    {
        private const int MaxRevoked = 4096;
        private readonly byte[] _signingKey;
        private readonly object _lock = new();
        private readonly Dictionary<string, long> _revokedNonces = new(StringComparer.Ordinal);

        public AuthSessionStore(string? configuredSecret, string persistentSecretFilePath)
        {
            if (!string.IsNullOrWhiteSpace(configuredSecret))
            {
                _signingKey = System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(configuredSecret));
                return;
            }

            try
            {
                if (File.Exists(persistentSecretFilePath))
                {
                    string existing = File.ReadAllText(persistentSecretFilePath, Encoding.UTF8).Trim();
                    byte[] decoded = Convert.FromHexString(existing);
                    if (decoded.Length == 32)
                    {
                        _signingKey = decoded;
                        return;
                    }
                }
                byte[] fresh = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
                File.WriteAllText(persistentSecretFilePath, Convert.ToHexString(fresh).ToLowerInvariant(), Encoding.UTF8);
                _signingKey = fresh;
                return;
            }
            catch
            {
                _signingKey = System.Security.Cryptography.RandomNumberGenerator.GetBytes(32);
            }
        }

        public string CreateSession(TimeSpan ttl)
        {
            long expUnix = DateTimeOffset.UtcNow.Add(ttl).ToUnixTimeSeconds();
            string nonce = Convert.ToHexString(System.Security.Cryptography.RandomNumberGenerator.GetBytes(16)).ToLowerInvariant();
            string payload = $"v1.{expUnix}.{nonce}";
            byte[] mac = System.Security.Cryptography.HMACSHA256.HashData(_signingKey, Encoding.ASCII.GetBytes(payload));
            string sig = Convert.ToBase64String(mac).TrimEnd('=').Replace('+', '-').Replace('/', '_');
            return $"{payload}.{sig}";
        }

        public bool IsValid(string? token)
        {
            if (string.IsNullOrWhiteSpace(token)) return false;
            string[] parts = token.Split('.');
            if (parts.Length != 4 || !string.Equals(parts[0], "v1", StringComparison.Ordinal)) return false;
            if (!long.TryParse(parts[1], System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long expUnix))
            {
                return false;
            }
            long nowUnix = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            if (expUnix <= nowUnix) return false;

            string nonce = parts[2];
            lock (_lock)
            {
                if (_revokedNonces.ContainsKey(nonce)) return false;
            }

            string payload = $"{parts[0]}.{parts[1]}.{parts[2]}";
            byte[] expectedMac = System.Security.Cryptography.HMACSHA256.HashData(_signingKey, Encoding.ASCII.GetBytes(payload));
            string padded = parts[3].Replace('-', '+').Replace('_', '/');
            int padMod = padded.Length % 4;
            if (padMod == 2) padded += "==";
            else if (padMod == 3) padded += "=";
            else if (padMod != 0) return false;
            byte[] actualMac;
            try { actualMac = Convert.FromBase64String(padded); }
            catch (FormatException) { return false; }

            return actualMac.Length == expectedMac.Length &&
                System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(expectedMac, actualMac);
        }

        public void Revoke(string token)
        {
            string[] parts = token.Split('.');
            if (parts.Length != 4) return;
            long expUnix = long.TryParse(parts[1], out long exp) ? exp : DateTimeOffset.UtcNow.AddHours(24).ToUnixTimeSeconds();
            long nowUnix = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            lock (_lock)
            {
                if (_revokedNonces.Count >= MaxRevoked)
                {
                    foreach (string k in _revokedNonces.Where(kv => kv.Value <= nowUnix).Select(static kv => kv.Key).ToArray())
                    {
                        _revokedNonces.Remove(k);
                    }
                }
                _revokedNonces[parts[2]] = expUnix;
            }
        }
    }
}
