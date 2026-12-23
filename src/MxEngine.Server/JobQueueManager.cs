using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using MxEngine.Platform;

namespace MxEngine.Server;

/// <summary>Security and resource-limit options for <c>MxEngine.Server</c> (Audit P1-05, H07).</summary>
public sealed class ServerSecurityOptions
{
    /// <summary>Optional API key enforced via <c>Authorization: Bearer</c> or <c>X-API-Key</c> headers.</summary>
    public string? ApiKey { get; init; }

    /// <summary>Maximum allowed HTTP request body size in bytes (default 4 MiB).</summary>
    public long MaxRequestBodyBytes { get; init; } = 4L * 1024 * 1024;

    /// <summary>Optional allowed CORS origin (e.g. <c>http://127.0.0.1:8188</c>).</summary>
    public string? CorsOrigin { get; init; }

    /// <summary>Per-IP sliding window maximum requests per minute (0 disables rate limiting).</summary>
    public int MaxRequestsPerMinute { get; init; } = 240;

    /// <summary>Maximum number of tracked client IP buckets kept in memory (Audit D14).</summary>
    public int MaxTrackedRateLimitClients { get; init; } = 4096;

    /// <summary>When true, honors <c>X-Forwarded-For</c> and <c>X-Forwarded-Proto</c> behind trusted reverse proxies (Audit D14, H07).</summary>
    public bool TrustProxyHeaders { get; init; }

    /// <summary>Optional explicit allow-list of trusted reverse-proxy peer IPs (e.g. <c>127.0.0.1</c>, <c>::1</c>; Audit H07).</summary>
    public IReadOnlySet<string>? TrustedProxies { get; init; }

    /// <summary>
    /// Controls the <c>; Secure</c> attribute on <c>mx_session</c> cookies:
    /// <c>auto</c> (default: TLS or trusted proxy <c>X-Forwarded-Proto: https</c>), <c>always</c>, or <c>never</c> (Audit H07).
    /// </summary>
    public string CookieSecureMode { get; init; } = "auto";

    /// <summary>
    /// Optional HMAC-SHA256 signing secret for stateless <c>mx_session</c> cookies surviving server restarts (Audit H07).
    /// When omitted, a persistent 32-byte key is automatically stored in <c>&lt;workflowsDir&gt;/.mx_session_secret</c>.
    /// </summary>
    public string? SessionSigningSecret { get; init; }

    /// <summary>Per-IP maximum failed login attempts per minute on <c>POST /api/v1/auth/session</c> before HTTP 429 exponential backoff (Audit H07).</summary>
    public int MaxAuthAttemptsPerMinute { get; init; } = 10;
}

/// <summary>
/// Bounded per-IP sliding-window rate limiter with stale-bucket eviction protecting server endpoints
/// from both request floods and IP-spoofing memory exhaustion (Audit P1-05, D14).
/// </summary>
public sealed class ServerRateLimiter
{
    private sealed class ClientBucket
    {
        public readonly Queue<long> Timestamps = new();
        public long LastSeenMs;
    }

    private readonly int _maxPerMinute;
    private readonly int _maxTrackedClients;
    private readonly ConcurrentDictionary<string, ClientBucket> _buckets = new(StringComparer.Ordinal);
    private long _lastSweepMs;

    /// <summary>Initializes a bounded per-IP rate limiter.</summary>
    public ServerRateLimiter(int maxRequestsPerMinute, int maxTrackedClients = 4096)
    {
        _maxPerMinute = maxRequestsPerMinute;
        _maxTrackedClients = Math.Max(16, maxTrackedClients);
    }

    /// <summary>Gets the current number of tracked client IP buckets.</summary>
    public int TrackedClientCount => _buckets.Count;

    /// <summary>Returns whether <paramref name="remoteIp"/> is trusted to forward reverse-proxy headers (Audit H07).</summary>
    public static bool IsTrustedProxy(string? remoteIp, ServerSecurityOptions security)
    {
        ArgumentNullException.ThrowIfNull(security);
        if (security.TrustedProxies is { Count: > 0 })
        {
            return !string.IsNullOrWhiteSpace(remoteIp) && security.TrustedProxies.Contains(remoteIp.Trim());
        }
        return security.TrustProxyHeaders;
    }

    /// <summary>Resolves the client IP address, honoring <c>X-Forwarded-For</c> only from trusted proxies (Audit D14, H07).</summary>
    public static string ResolveClientIp(string? remoteIp, string? xForwardedFor, bool trustProxyHeaders, IReadOnlySet<string>? trustedProxies = null)
    {
        bool allowed = trustedProxies is { Count: > 0 }
            ? (!string.IsNullOrWhiteSpace(remoteIp) && trustedProxies.Contains(remoteIp.Trim()))
            : trustProxyHeaders;
        if (allowed && !string.IsNullOrWhiteSpace(xForwardedFor))
        {
            int comma = xForwardedFor.IndexOf(',');
            string first = (comma >= 0 ? xForwardedFor[..comma] : xForwardedFor).Trim();
            if (!string.IsNullOrEmpty(first))
            {
                return first;
            }
        }
        return string.IsNullOrWhiteSpace(remoteIp) ? "unknown" : remoteIp.Trim();
    }

    /// <summary>
    /// Determines whether the <c>; Secure</c> cookie attribute must be attached, honoring <c>CookieSecureMode</c>,
    /// native TLS (<c>IsSecureConnection</c>), and trusted reverse-proxy <c>X-Forwarded-Proto: https</c> (Audit H07).
    /// </summary>
    public static bool ShouldSetSecureCookie(bool isSecureConnection, string? remoteIp, string? xForwardedProto, ServerSecurityOptions security)
    {
        ArgumentNullException.ThrowIfNull(security);
        if (string.Equals(security.CookieSecureMode, "always", StringComparison.OrdinalIgnoreCase)) return true;
        if (string.Equals(security.CookieSecureMode, "never", StringComparison.OrdinalIgnoreCase)) return false;
        if (isSecureConnection) return true;
        if (IsTrustedProxy(remoteIp, security) && !string.IsNullOrWhiteSpace(xForwardedProto))
        {
            int comma = xForwardedProto.IndexOf(',');
            string proto = (comma >= 0 ? xForwardedProto[..comma] : xForwardedProto).Trim();
            if (string.Equals(proto, "https", StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }

    /// <summary>
    /// Dedicated per-IP sliding-window brute-force limiter with exponential backoff for <c>POST /api/v1/auth/session</c> (Audit H07).
    /// </summary>
    public sealed class AuthBruteForceLimiter
    {
        private sealed class FailureState
        {
            public readonly Queue<long> WindowMs = new();
            public int ConsecutiveFailures;
            public long LockedUntilMs;
        }

        private readonly int _maxPerMinute;
        private readonly ConcurrentDictionary<string, FailureState> _states = new(StringComparer.Ordinal);

        /// <summary>Initializes an auth brute-force limiter.</summary>
        public AuthBruteForceLimiter(int maxAttemptsPerMinute = 10)
        {
            _maxPerMinute = maxAttemptsPerMinute;
        }

        /// <summary>Checks whether <paramref name="clientIp"/> is currently allowed to attempt authentication.</summary>
        public bool TryAllowAttempt(string clientIp, out int retryAfterSeconds)
        {
            retryAfterSeconds = 0;
            if (_maxPerMinute <= 0) return true;
            long nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if (!_states.TryGetValue(clientIp, out FailureState? state)) return true;
            lock (state)
            {
                if (state.LockedUntilMs > nowMs)
                {
                    retryAfterSeconds = Math.Max(1, (int)Math.Ceiling((state.LockedUntilMs - nowMs) / 1000.0));
                    return false;
                }
                long cutoff = nowMs - 60_000L;
                while (state.WindowMs.Count > 0 && state.WindowMs.Peek() < cutoff) state.WindowMs.Dequeue();
                if (state.WindowMs.Count >= _maxPerMinute)
                {
                    long oldest = state.WindowMs.Peek();
                    retryAfterSeconds = Math.Max(1, (int)Math.Ceiling((oldest + 60_000L - nowMs) / 1000.0));
                    return false;
                }
                return true;
            }
        }

        /// <summary>Records a failed login attempt and computes exponential backoff lockout if thresholds are exceeded.</summary>
        public int RecordFailure(string clientIp)
        {
            if (_maxPerMinute <= 0) return 0;
            long nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            FailureState state = _states.GetOrAdd(clientIp, static _ => new FailureState());
            lock (state)
            {
                long cutoff = nowMs - 60_000L;
                while (state.WindowMs.Count > 0 && state.WindowMs.Peek() < cutoff) state.WindowMs.Dequeue();
                state.WindowMs.Enqueue(nowMs);
                state.ConsecutiveFailures++;
                if (state.WindowMs.Count >= _maxPerMinute)
                {
                    int shift = Math.Min(8, Math.Max(0, state.ConsecutiveFailures - _maxPerMinute));
                    int backoffSec = Math.Min(300, 2 << shift);
                    state.LockedUntilMs = Math.Max(state.LockedUntilMs, nowMs + backoffSec * 1000L);
                    return backoffSec;
                }
                return 0;
            }
        }

        /// <summary>Resets failure tracking after a valid authentication.</summary>
        public void RecordSuccess(string clientIp) => _states.TryRemove(clientIp, out _);
    }

    /// <summary>Returns <c>true</c> if the request from <paramref name="clientKey"/> is allowed.</summary>
    public bool TryAcquire(string clientKey)
    {
        if (_maxPerMinute <= 0) return true;
        long nowTicks = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        long cutoff = nowTicks - 60_000L;

        // Audit D14: periodic stale sweep + hard cap eviction to bound memory under IP-spoofing floods
        if (_buckets.Count > _maxTrackedClients || nowTicks - Interlocked.Read(ref _lastSweepMs) >= 60_000L)
        {
            SweepAndCap(nowTicks, cutoff);
        }

        ClientBucket bucket = _buckets.GetOrAdd(clientKey, static _ => new ClientBucket());
        lock (bucket)
        {
            bucket.LastSeenMs = nowTicks;
            while (bucket.Timestamps.Count > 0 && bucket.Timestamps.Peek() < cutoff)
            {
                bucket.Timestamps.Dequeue();
            }
            if (bucket.Timestamps.Count >= _maxPerMinute)
            {
                return false;
            }
            bucket.Timestamps.Enqueue(nowTicks);
            return true;
        }
    }

    private void SweepAndCap(long nowTicks, long cutoff)
    {
        Interlocked.Exchange(ref _lastSweepMs, nowTicks);
        foreach (KeyValuePair<string, ClientBucket> kv in _buckets)
        {
            lock (kv.Value)
            {
                while (kv.Value.Timestamps.Count > 0 && kv.Value.Timestamps.Peek() < cutoff)
                {
                    kv.Value.Timestamps.Dequeue();
                }
                if (kv.Value.Timestamps.Count == 0 && kv.Value.LastSeenMs < cutoff)
                {
                    _buckets.TryRemove(kv.Key, out _);
                }
            }
        }

        // Hard cap: if still above _maxTrackedClients, evict oldest-seen buckets down to 75% capacity
        if (_buckets.Count > _maxTrackedClients)
        {
            int target = Math.Max(1, (_maxTrackedClients * 3) / 4);
            int toRemove = _buckets.Count - target;
            foreach (string key in _buckets
                .OrderBy(static kv => kv.Value.LastSeenMs)
                .Take(toRemove)
                .Select(static kv => kv.Key)
                .ToArray())
            {
                _buckets.TryRemove(key, out _);
            }
        }
    }

    /// <summary>
    /// Short-lived, cryptographically random, single-use stream tickets enabling browser <c>EventSource</c> and
    /// <c>WebSocket</c> clients to authenticate with <c>--api-key</c> enabled without exposing the long-lived API key
    /// in URL query strings (Audit E02).
    /// </summary>
    public sealed class StreamTicketStore
    {
        private readonly ConcurrentDictionary<string, long> _tickets = new(StringComparer.Ordinal);
        private readonly int _maxTickets;
        private readonly TimeSpan _defaultTtl;

        /// <summary>Initializes a bounded single-use stream ticket store.</summary>
        public StreamTicketStore(int maxTickets = 1024, TimeSpan? defaultTtl = null)
        {
            _maxTickets = Math.Max(16, maxTickets);
            _defaultTtl = defaultTtl ?? TimeSpan.FromSeconds(30);
        }

        /// <summary>Gets the current number of unconsumed tickets.</summary>
        public int ActiveCount => _tickets.Count;

        /// <summary>Issues a new opaque single-use ticket valid for <paramref name="ttl"/> (default 30 seconds).</summary>
        public (string Ticket, int ExpiresInSeconds) IssueTicket(TimeSpan? ttl = null)
        {
            TimeSpan actualTtl = ttl ?? _defaultTtl;
            long nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            SweepExpired(nowMs);
            if (_tickets.Count >= _maxTickets)
            {
                foreach (string oldest in _tickets.OrderBy(static kv => kv.Value).Take(_tickets.Count - _maxTickets + 1).Select(static kv => kv.Key).ToArray())
                {
                    _tickets.TryRemove(oldest, out _);
                }
            }

            Span<byte> randomBytes = stackalloc byte[32];
            RandomNumberGenerator.Fill(randomBytes);
            string token = Convert.ToBase64String(randomBytes).TrimEnd('=').Replace('+', '-').Replace('/', '_');
            long expiresAtMs = nowMs + Math.Max(1_000L, (long)actualTtl.TotalMilliseconds);
            _tickets[token] = expiresAtMs;
            return (token, Math.Max(1, (int)Math.Ceiling(actualTtl.TotalSeconds)));
        }

        /// <summary>Atomically consumes <paramref name="ticket"/> and returns <c>true</c> iff it was valid and unexpired.</summary>
        public bool TryConsumeTicket(string? ticket)
        {
            if (string.IsNullOrWhiteSpace(ticket)) return false;
            if (!_tickets.TryRemove(ticket.Trim(), out long expiresAtMs)) return false;
            return DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() <= expiresAtMs;
        }

        private void SweepExpired(long nowMs)
        {
            foreach (KeyValuePair<string, long> kv in _tickets)
            {
                if (kv.Value < nowMs) _tickets.TryRemove(kv.Key, out _);
            }
        }
    }

    /// <summary>Constant-time API key check supporting Bearer token or X-API-Key header.</summary>
    public static bool IsAuthorized(string? expectedApiKey, string? authorizationHeader, string? apiKeyHeader)
    {
        if (string.IsNullOrEmpty(expectedApiKey)) return true;

        string? supplied = apiKeyHeader;
        if (string.IsNullOrEmpty(supplied) &&
            !string.IsNullOrEmpty(authorizationHeader) &&
            authorizationHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            supplied = authorizationHeader["Bearer ".Length..].Trim();
        }
        if (string.IsNullOrEmpty(supplied)) return false;

        byte[] expectedBytes = Encoding.UTF8.GetBytes(expectedApiKey);
        byte[] suppliedBytes = Encoding.UTF8.GetBytes(supplied);
        if (expectedBytes.Length != suppliedBytes.Length) return false;
        return CryptographicOperations.FixedTimeEquals(expectedBytes, suppliedBytes);
    }
}

/// <summary>Observable state of a queued, running, or completed server job (Audit P1-02, P3-01, P3-02).</summary>
public sealed class ServerJobRecord
{
    /// <summary>Unique job / prompt identifier.</summary>
    public required string JobId { get; init; }

    /// <summary>Monotonically increasing ComfyUI queue sequence number.</summary>
    public required long Number { get; init; }

    /// <summary>Job type (<c>workflow</c>, <c>t2i</c>, or <c>prompt</c>).</summary>
    public required string Kind { get; init; }

    /// <summary>Current status (<c>queued</c>, <c>running</c>, <c>completed</c>, <c>failed</c>, <c>cancelled</c>).</summary>
    public string Status { get; set; } = "queued";

    /// <summary>UTC timestamp when the job was submitted.</summary>
    public DateTimeOffset SubmittedUtc { get; init; } = DateTimeOffset.UtcNow;

    /// <summary>UTC timestamp when execution began.</summary>
    public DateTimeOffset? StartedUtc { get; set; }

    /// <summary>UTC timestamp when execution finished.</summary>
    public DateTimeOffset? CompletedUtc { get; set; }

    /// <summary>Latest node being executed.</summary>
    public string? CurrentNodeId { get; set; }

    /// <summary>Current progress step.</summary>
    public int Step { get; set; }

    /// <summary>Total progress steps.</summary>
    public int TotalSteps { get; set; }

    /// <summary>Primary output file path if any.</summary>
    public string? OutputPath { get; set; }

    /// <summary>All output artifacts produced by the job.</summary>
    public IReadOnlyList<ArtifactInfo>? Artifacts { get; set; }

    /// <summary>Error message if failed or cancelled.</summary>
    public string? ErrorMessage { get; set; }

    /// <summary>Wall-clock execution time in milliseconds.</summary>
    public double ElapsedMs { get; set; }

    /// <summary>Worker PID that executed the job.</summary>
    public int WorkerPid { get; set; }

    /// <summary>Final raw IPC response once terminal.</summary>
    internal WorkerIpcResponse? FinalResponse { get; set; }

    /// <summary>Completion task awaited by synchronous endpoints.</summary>
    internal TaskCompletionSource<WorkerIpcResponse> Completion { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>Per-job cancellation source triggered by cooperative cancel API.</summary>
    internal CancellationTokenSource Cts { get; } = new();
}

/// <summary>Server-Sent Event payload streamed over <c>GET /api/v1/events</c> (Audit P3-01).</summary>
public sealed record ServerProgressEvent(
    string EventType,
    string JobId,
    string Status,
    string? NodeId = null,
    int? Step = null,
    int? TotalSteps = null,
    string? Message = null,
    string? OutputPath = null,
    int WorkerPid = 0);

/// <summary>
/// Multi-job FIFO queue, real-time SSE progress broadcaster, and ComfyUI <c>/history</c> + <c>/object_info</c>
/// state manager backed by <see cref="WorkerSupervisor"/> (Audit P1-01, P1-02, P3-01, P3-02).
/// </summary>
public sealed class JobQueueManager : IDisposable
{
    private readonly WorkerSupervisor _supervisor;
    private readonly string? _historyFilePath;
    private readonly object _historyPersistLock = new();
    private readonly Channel<(ServerJobRecord Record, WorkerIpcRequest Request)> _queue =
        Channel.CreateUnbounded<(ServerJobRecord, WorkerIpcRequest)>(new UnboundedChannelOptions { SingleReader = true });
    private readonly ConcurrentDictionary<string, ServerJobRecord> _jobs = new(StringComparer.Ordinal);
    private readonly List<string> _jobOrder = new();
    private readonly object _orderLock = new();
    private readonly ConcurrentDictionary<Guid, Channel<ServerProgressEvent>> _sseSubscribers = new();
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly Task _consumerTask;
    private long _sequence;
    private volatile string? _runningJobId;
    private bool _disposed;

    /// <summary>Initializes a job queue manager attached to <paramref name="supervisor"/>, optionally persisting history to <paramref name="historyFilePath"/> (Audit D15).</summary>
    public JobQueueManager(WorkerSupervisor supervisor, string? historyFilePath = null)
    {
        _supervisor = supervisor ?? throw new ArgumentNullException(nameof(supervisor));
        _historyFilePath = historyFilePath;
        LoadPersistedHistory();
        _supervisor.ProgressReceived += HandleWorkerProgress;
        _consumerTask = Task.Run(ConsumeLoopAsync);
    }

    /// <summary>Gets the count of currently queued + running jobs (for ComfyUI WebSocket <c>exec_info.queue_remaining</c>).</summary>
    public int RemainingQueueCount
    {
        get
        {
            int count = 0;
            foreach (ServerJobRecord rec in _jobs.Values)
            {
                if (rec.Status is "queued" or "running") count++;
            }
            return count;
        }
    }

    private sealed record PersistedHistoryEntry(
        string JobId,
        long Number,
        string Kind,
        string Status,
        DateTimeOffset SubmittedUtc,
        DateTimeOffset? StartedUtc,
        DateTimeOffset? CompletedUtc,
        string? OutputPath,
        IReadOnlyList<ArtifactInfo>? Artifacts,
        string? ErrorMessage,
        double ElapsedMs,
        int WorkerPid);

    private sealed record PersistedHistoryDocument(int SchemaVersion, List<PersistedHistoryEntry> Entries);

    private void LoadPersistedHistory()
    {
        if (string.IsNullOrWhiteSpace(_historyFilePath) || !File.Exists(_historyFilePath)) return;
        try
        {
            string json = File.ReadAllText(_historyFilePath, Encoding.UTF8);
            PersistedHistoryDocument? doc = JsonSerializer.Deserialize<PersistedHistoryDocument>(json, WorkerIpcProtocol.JsonOptions);
            if (doc is null || doc.SchemaVersion != 1 || doc.Entries is null) return;
            long maxNum = 0;
            lock (_orderLock)
            {
                foreach (PersistedHistoryEntry e in doc.Entries)
                {
                    if (string.IsNullOrWhiteSpace(e.JobId) || _jobs.ContainsKey(e.JobId)) continue;
                    var rec = new ServerJobRecord
                    {
                        JobId = e.JobId,
                        Number = e.Number,
                        Kind = e.Kind,
                        Status = e.Status,
                        SubmittedUtc = e.SubmittedUtc,
                        StartedUtc = e.StartedUtc,
                        CompletedUtc = e.CompletedUtc,
                        OutputPath = e.OutputPath,
                        Artifacts = e.Artifacts,
                        ErrorMessage = e.ErrorMessage,
                        ElapsedMs = e.ElapsedMs,
                        WorkerPid = e.WorkerPid,
                    };
                    if (_jobs.TryAdd(rec.JobId, rec))
                    {
                        _jobOrder.Add(rec.JobId);
                        if (rec.Number > maxNum) maxNum = rec.Number;
                    }
                }
            }
            if (maxNum > 0) Interlocked.Exchange(ref _sequence, maxNum);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[MxEngine.Server] Failed to load persisted history '{_historyFilePath}': {ex.Message}");
        }
    }

    private void SavePersistedHistory()
    {
        if (string.IsNullOrWhiteSpace(_historyFilePath)) return;
        List<PersistedHistoryEntry> entries = new();
        lock (_orderLock)
        {
            foreach (string id in _jobOrder)
            {
                if (_jobs.TryGetValue(id, out ServerJobRecord? r) &&
                    r.Status is "completed" or "failed" or "cancelled")
                {
                    entries.Add(new PersistedHistoryEntry(
                        r.JobId, r.Number, r.Kind, r.Status,
                        r.SubmittedUtc, r.StartedUtc, r.CompletedUtc,
                        r.OutputPath, r.Artifacts, r.ErrorMessage,
                        r.ElapsedMs, r.WorkerPid));
                }
            }
        }
        try
        {
            lock (_historyPersistLock)
            {
                string? dir = Path.GetDirectoryName(_historyFilePath);
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                string tmp = _historyFilePath + ".tmp";
                string json = JsonSerializer.Serialize(new PersistedHistoryDocument(1, entries), WorkerIpcProtocol.JsonOptions);
                File.WriteAllText(tmp, json, Encoding.UTF8);
                File.Move(tmp, _historyFilePath, overwrite: true);
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[MxEngine.Server] Failed to persist history '{_historyFilePath}': {ex.Message}");
        }
    }

    /// <summary>Enqueues a workflow JSON job for FIFO execution.</summary>
    public ServerJobRecord EnqueueWorkflow(string workflowJson, string kind = "workflow", string? explicitJobId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string jobId = string.IsNullOrWhiteSpace(explicitJobId) ? Guid.NewGuid().ToString("N") : explicitJobId;
        var req = new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, jobId, "workflow", WorkflowJson: workflowJson);
        return EnqueueCore(jobId, kind, req);
    }

    /// <summary>Enqueues a T2I job for FIFO execution.</summary>
    public ServerJobRecord EnqueueT2I(T2IJobPayload payload, string? explicitJobId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string jobId = string.IsNullOrWhiteSpace(explicitJobId) ? Guid.NewGuid().ToString("N") : explicitJobId;
        var req = new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, jobId, "t2i", T2I: payload);
        return EnqueueCore(jobId, "t2i", req);
    }

    private ServerJobRecord EnqueueCore(string jobId, string kind, WorkerIpcRequest req)
    {
        long num = Interlocked.Increment(ref _sequence);
        var record = new ServerJobRecord { JobId = jobId, Number = num, Kind = kind };
        if (!_jobs.TryAdd(jobId, record))
        {
            throw new InvalidOperationException($"Duplicate job id '{jobId}'.");
        }
        lock (_orderLock)
        {
            _jobOrder.Add(jobId);
            while (_jobOrder.Count > 256)
            {
                string oldestId = _jobOrder[0];
                if (_jobs.TryGetValue(oldestId, out ServerJobRecord? oldRec) &&
                    oldRec.Status is "completed" or "failed" or "cancelled")
                {
                    _jobOrder.RemoveAt(0);
                    _jobs.TryRemove(oldestId, out _);
                }
                else
                {
                    break;
                }
            }
        }
        _queue.Writer.TryWrite((record, req));
        PublishEvent(new ServerProgressEvent("job_queued", jobId, "queued"));
        return record;
    }

    /// <summary>Gets a job record by id.</summary>
    public ServerJobRecord? GetJob(string jobId) =>
        _jobs.TryGetValue(jobId, out ServerJobRecord? rec) ? rec : null;

    /// <summary>
    /// Cooperatively cancels a queued or running job. Running jobs receive an IPC <c>cancel</c> signal so the
    /// Worker stays alive with resident GPU VRAM preserved (Audit P1-01, P3-02).
    /// </summary>
    public async Task<bool> CancelJobAsync(string jobId, CancellationToken ct = default)
    {
        if (!_jobs.TryGetValue(jobId, out ServerJobRecord? rec)) return false;
        if (rec.Status is "completed" or "failed" or "cancelled") return false;

        try { rec.Cts.Cancel(); } catch (ObjectDisposedException) { }

        if (string.Equals(_runningJobId, jobId, StringComparison.Ordinal))
        {
            try
            {
                await _supervisor.CancelRequestAsync(jobId, ct).ConfigureAwait(false);
            }
            catch
            {
                // supervisor SendAsync will also handle cancellation
            }
        }
        else if (rec.Status == "queued")
        {
            rec.Status = "cancelled";
            rec.CompletedUtc = DateTimeOffset.UtcNow;
            rec.ErrorMessage = "Cancelled while queued.";
            var resp = new WorkerIpcResponse(
                WorkerIpcProtocol.CurrentVersion, jobId, Success: false,
                ErrorCode: "CANCELLED", ErrorMessage: rec.ErrorMessage,
                WorkerPid: _supervisor.CurrentWorkerPid);
            rec.FinalResponse = resp;
            rec.Completion.TrySetResult(resp);
            SavePersistedHistory();
            PublishEvent(new ServerProgressEvent("job_cancelled", jobId, "cancelled", Message: rec.ErrorMessage));
        }

        return true;
    }

    /// <summary>Returns ComfyUI-compatible queue snapshot (<c>queue_running</c> and <c>queue_pending</c>).</summary>
    public object GetQueueSnapshot()
    {
        var running = new List<object>();
        var pending = new List<object>();
        lock (_orderLock)
        {
            foreach (string id in _jobOrder)
            {
                if (!_jobs.TryGetValue(id, out ServerJobRecord? rec)) continue;
                var entry = new
                {
                    job_id = rec.JobId,
                    number = rec.Number,
                    kind = rec.Kind,
                    status = rec.Status,
                    current_node = rec.CurrentNodeId,
                    step = rec.Step,
                    total_steps = rec.TotalSteps,
                    submitted_utc = rec.SubmittedUtc,
                    started_utc = rec.StartedUtc,
                };
                if (rec.Status == "running") running.Add(entry);
                else if (rec.Status == "queued") pending.Add(entry);
            }
        }
        return new { queue_running = running, queue_pending = pending };
    }

    /// <summary>Returns ComfyUI-compatible <c>/history</c> dictionary (all finished jobs or a specific prompt id).</summary>
    public Dictionary<string, object> GetComfyHistory(string? promptId = null)
    {
        var result = new Dictionary<string, object>(StringComparer.Ordinal);
        IEnumerable<ServerJobRecord> candidates;
        if (!string.IsNullOrWhiteSpace(promptId))
        {
            candidates = _jobs.TryGetValue(promptId, out ServerJobRecord? single) ? [single] : [];
        }
        else
        {
            lock (_orderLock)
            {
                candidates = _jobOrder
                    .Select(id => _jobs.TryGetValue(id, out ServerJobRecord? r) ? r : null)
                    .Where(static r => r is not null && r.Status is "completed" or "failed" or "cancelled")
                    .Cast<ServerJobRecord>()
                    .ToArray();
            }
        }

        foreach (ServerJobRecord rec in candidates)
        {
            var outputs = new Dictionary<string, object>(StringComparer.Ordinal);
            if (rec.Artifacts is { Count: > 0 })
            {
                outputs["artifacts"] = new
                {
                    images = rec.Artifacts
                        .Where(static a => a.Kind == "image")
                        .Select(static a => new { filename = Path.GetFileName(a.Path), path = a.Path, type = "output" })
                        .ToArray(),
                    audio = rec.Artifacts
                        .Where(static a => a.Kind == "audio")
                        .Select(static a => new { filename = Path.GetFileName(a.Path), path = a.Path, type = "output" })
                        .ToArray(),
                    videos = rec.Artifacts
                        .Where(static a => a.Kind == "video")
                        .Select(static a => new { filename = Path.GetFileName(a.Path), path = a.Path, type = "output" })
                        .ToArray(),
                };
            }

            result[rec.JobId] = new
            {
                prompt = new object[] { rec.Number, rec.JobId, rec.Kind },
                outputs,
                status = new
                {
                    status_str = rec.Status == "completed" ? "success" : rec.Status,
                    completed = rec.Status is "completed" or "failed" or "cancelled",
                    elapsed_ms = rec.ElapsedMs,
                    worker_pid = rec.WorkerPid,
                    error = rec.ErrorMessage,
                },
            };
        }

        return result;
    }

    /// <summary>Subscribes a new SSE client to real-time job and progress events (Audit P3-01).</summary>
    public (Guid SubscriptionId, ChannelReader<ServerProgressEvent> Reader) SubscribeSse()
    {
        Guid id = Guid.NewGuid();
        var ch = Channel.CreateBounded<ServerProgressEvent>(new BoundedChannelOptions(128)
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
        });
        _sseSubscribers[id] = ch;
        return (id, ch.Reader);
    }

    /// <summary>Unsubscribes an SSE client.</summary>
    public void UnsubscribeSse(Guid subscriptionId)
    {
        if (_sseSubscribers.TryRemove(subscriptionId, out Channel<ServerProgressEvent>? ch))
        {
            ch.Writer.TryComplete();
        }
    }

    private void PublishEvent(ServerProgressEvent evt)
    {
        foreach (Channel<ServerProgressEvent> ch in _sseSubscribers.Values)
        {
            ch.Writer.TryWrite(evt);
        }
    }

    private void HandleWorkerProgress(WorkerIpcResponse progress)
    {
        if (_jobs.TryGetValue(progress.RequestId, out ServerJobRecord? rec))
        {
            rec.CurrentNodeId = progress.NodeId;
            if (progress.Step.HasValue) rec.Step = progress.Step.Value;
            if (progress.TotalSteps.HasValue) rec.TotalSteps = progress.TotalSteps.Value;
            rec.WorkerPid = progress.WorkerPid;
        }
        PublishEvent(new ServerProgressEvent(
            progress.EventType ?? "progress",
            progress.RequestId,
            "running",
            progress.NodeId,
            progress.Step,
            progress.TotalSteps,
            progress.Message,
            WorkerPid: progress.WorkerPid));
    }

    private async Task ConsumeLoopAsync()
    {
        try
        {
            await foreach ((ServerJobRecord rec, WorkerIpcRequest req) in _queue.Reader.ReadAllAsync(_shutdownCts.Token).ConfigureAwait(false))
            {
                if (rec.Cts.IsCancellationRequested || rec.Status == "cancelled")
                {
                    if (!rec.Completion.Task.IsCompleted)
                    {
                        var cancelled = new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, rec.JobId, Success: false,
                            ErrorCode: "CANCELLED", ErrorMessage: "Cancelled before execution.",
                            WorkerPid: _supervisor.CurrentWorkerPid);
                        rec.Status = "cancelled";
                        rec.CompletedUtc = DateTimeOffset.UtcNow;
                        rec.FinalResponse = cancelled;
                        rec.Completion.TrySetResult(cancelled);
                    }
                    continue;
                }

                _runningJobId = rec.JobId;
                rec.Status = "running";
                rec.StartedUtc = DateTimeOffset.UtcNow;
                PublishEvent(new ServerProgressEvent("job_started", rec.JobId, "running", WorkerPid: _supervisor.CurrentWorkerPid));

                using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(_shutdownCts.Token, rec.Cts.Token);
                WorkerIpcResponse resp;
                try
                {
                    resp = await _supervisor.SendAsync(req, linkedCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    resp = new WorkerIpcResponse(
                        WorkerIpcProtocol.CurrentVersion, rec.JobId, Success: false,
                        ErrorCode: "CANCELLED", ErrorMessage: "Job cancelled cooperatively.",
                        WorkerPid: _supervisor.CurrentWorkerPid);
                }
                catch (Exception ex)
                {
                    resp = new WorkerIpcResponse(
                        WorkerIpcProtocol.CurrentVersion, rec.JobId, Success: false,
                        ErrorCode: ex.GetType().Name, ErrorMessage: ex.Message,
                        WorkerPid: _supervisor.CurrentWorkerPid);
                }
                finally
                {
                    _runningJobId = null;
                }

                rec.CompletedUtc = DateTimeOffset.UtcNow;
                rec.ElapsedMs = resp.ElapsedMs;
                rec.WorkerPid = resp.WorkerPid;
                rec.OutputPath = resp.OutputPath;
                rec.Artifacts = resp.Artifacts;
                rec.ErrorMessage = resp.ErrorMessage;
                rec.Status = resp.Success
                    ? "completed"
                    : string.Equals(resp.ErrorCode, "CANCELLED", StringComparison.OrdinalIgnoreCase)
                        ? "cancelled"
                        : "failed";
                rec.FinalResponse = resp;
                rec.Completion.TrySetResult(resp);
                SavePersistedHistory();

                PublishEvent(new ServerProgressEvent(
                    rec.Status switch { "completed" => "job_completed", "cancelled" => "job_cancelled", _ => "job_failed" },
                    rec.JobId,
                    rec.Status,
                    Message: rec.ErrorMessage,
                    OutputPath: rec.OutputPath,
                    WorkerPid: rec.WorkerPid));
            }
        }
        catch (OperationCanceledException)
        {
            // shutting down
        }
    }

    /// <summary>
    /// Converts Worker <see cref="NodeCatalogEntry"/> descriptors into authentic ComfyUI <c>/object_info</c> schema
    /// (Audit P1-02).
    /// </summary>
    public static Dictionary<string, object> BuildComfyObjectInfo(IReadOnlyList<NodeCatalogEntry> nodes)
    {
        var schema = new Dictionary<string, object>(StringComparer.Ordinal);
        foreach (NodeCatalogEntry n in nodes)
        {
            var required = new Dictionary<string, object>(StringComparer.Ordinal);
            var optional = new Dictionary<string, object>(StringComparer.Ordinal);
            foreach (NodeCatalogPort p in n.Inputs)
            {
                var meta = new Dictionary<string, object?>(StringComparer.Ordinal);
                if (p.DefaultValue is not null) meta["default"] = p.DefaultValue;
                if (!string.IsNullOrWhiteSpace(p.ValueKind)) meta["value_kind"] = p.ValueKind;
                if (!string.IsNullOrWhiteSpace(p.AssetRoot)) meta["asset_root"] = p.AssetRoot;
                object spec = meta.Count > 0 ? new object[] { p.PortType, meta } : new object[] { p.PortType };
                if (p.Optional) optional[p.Name] = spec;
                else required[p.Name] = spec;
            }

            schema[n.TypeId] = new
            {
                input = new { required, optional },
                output = n.Outputs.Select(static o => o.PortType).ToArray(),
                output_is_list = n.Outputs.Select(static _ => false).ToArray(),
                output_name = n.Outputs.Select(static o => o.Name).ToArray(),
                name = n.TypeId,
                display_name = n.Title,
                description = $"{n.Title} ({n.Source})",
                category = n.Category,
                output_node = n.HasSideEffects,
            };
        }
        return schema;
    }

    /// <summary>
    /// Unwraps ComfyUI <c>POST /prompt</c> payloads (<c>{"prompt": {...}}</c>) or passes through native MxEngine
    /// schema_version=1 workflow JSON directly (Audit P1-02).
    /// </summary>
    public static string NormalizePromptPayload(string rawBody)
    {
        JsonObject root = JsonNode.Parse(rawBody)?.AsObject()
            ?? throw new InvalidDataException("Prompt payload must be a JSON object.");
        if (root["schema_version"] is not null)
        {
            return rawBody;
        }
        if (root["prompt"] is JsonObject inner)
        {
            if (inner["schema_version"] is not null)
            {
                return inner.ToJsonString();
            }
            // Convert ComfyUI prompt graph {"1": {"class_type": "...", "inputs": {...}}} into MxEngine schema_version=1
            var nodesArr = new JsonArray();
            var edgesArr = new JsonArray();
            foreach (KeyValuePair<string, JsonNode?> kv in inner)
            {
                if (kv.Value is not JsonObject nodeObj) continue;
                string classType = nodeObj["class_type"]?.GetValue<string>() ?? string.Empty;
                if (string.IsNullOrWhiteSpace(classType)) continue;
                var widgets = new JsonObject();
                if (nodeObj["inputs"] is JsonObject inputsObj)
                {
                    foreach (KeyValuePair<string, JsonNode?> inp in inputsObj)
                    {
                        if (inp.Value is JsonArray linkArr && linkArr.Count == 2 &&
                            linkArr[0] is JsonValue fromIdVal)
                        {
                            string fromNode = fromIdVal.ToString();
                            string fromPort = linkArr[1]?.ToString() ?? "0";
                            edgesArr.Add(new JsonObject
                            {
                                ["from_node"] = fromNode,
                                ["from_port"] = fromPort,
                                ["to_node"] = kv.Key,
                                ["to_port"] = inp.Key,
                            });
                        }
                        else if (inp.Value is not null)
                        {
                            widgets[inp.Key] = inp.Value.DeepClone();
                        }
                    }
                }
                nodesArr.Add(new JsonObject
                {
                    ["id"] = kv.Key,
                    ["type_id"] = classType,
                    ["widgets"] = widgets,
                });
            }
            return new JsonObject
            {
                ["schema_version"] = 1,
                ["nodes"] = nodesArr,
                ["edges"] = edgesArr,
            }.ToJsonString();
        }
        throw new InvalidDataException("Prompt payload must contain 'schema_version' or 'prompt'.");
    }

    /// <summary>
    /// Streams a file from disk with HTTP <c>Range</c> (<c>206 Partial Content</c>) support and 64 KiB chunking
    /// so large audio/video files never load whole-file byte arrays into RAM (Audit P1-05).
    /// </summary>
    public static async Task StreamFileWithRangeAsync(
        HttpListenerRequest request,
        HttpListenerResponse response,
        string filePath,
        string contentType,
        CancellationToken ct)
    {
        var fi = new FileInfo(filePath);
        long totalLen = fi.Length;
        response.ContentType = contentType;
        response.Headers["Accept-Ranges"] = "bytes";

        long start = 0;
        long end = totalLen - 1;
        bool isPartial = false;

        string? rangeHeader = request.Headers["Range"];
        if (!string.IsNullOrWhiteSpace(rangeHeader) &&
            rangeHeader.StartsWith("bytes=", StringComparison.OrdinalIgnoreCase) &&
            totalLen > 0)
        {
            string spec = rangeHeader["bytes=".Length..].Split(',')[0].Trim();
            string[] parts = spec.Split('-');
            if (parts.Length == 2)
            {
                bool hasStart = long.TryParse(parts[0], out long reqStart);
                bool hasEnd = long.TryParse(parts[1], out long reqEnd);
                if (hasStart)
                {
                    start = reqStart;
                    end = hasEnd ? Math.Min(reqEnd, totalLen - 1) : totalLen - 1;
                }
                else if (hasEnd && reqEnd > 0)
                {
                    start = Math.Max(0, totalLen - reqEnd);
                    end = totalLen - 1;
                }

                if (start < 0 || start >= totalLen || end < start)
                {
                    response.StatusCode = 416;
                    response.Headers["Content-Range"] = $"bytes */{totalLen}";
                    response.OutputStream.Close();
                    return;
                }
                isPartial = true;
            }
        }

        long bytesToSend = totalLen == 0 ? 0 : (end - start + 1);
        response.StatusCode = isPartial ? 206 : 200;
        if (isPartial)
        {
            response.Headers["Content-Range"] = $"bytes {start}-{end}/{totalLen}";
        }
        response.ContentLength64 = bytesToSend;

        if (bytesToSend > 0)
        {
            await using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, useAsync: true);
            if (start > 0) fs.Seek(start, SeekOrigin.Begin);
            byte[] buffer = new byte[65536];
            long remaining = bytesToSend;
            while (remaining > 0)
            {
                int toRead = (int)Math.Min(buffer.Length, remaining);
                int read = await fs.ReadAsync(buffer.AsMemory(0, toRead), ct).ConfigureAwait(false);
                if (read <= 0) break;
                await response.OutputStream.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                remaining -= read;
            }
        }
        response.OutputStream.Close();
    }

    /// <summary>Reads an HTTP request body enforcing <paramref name="maxBytes"/> (returns <c>null</c> if exceeded, Audit P1-05).</summary>
    public static async Task<(bool TooLarge, string Body)> ReadBodyWithLimitAsync(
        HttpListenerRequest request,
        long maxBytes,
        CancellationToken ct)
    {
        if (request.ContentLength64 > maxBytes)
        {
            return (true, string.Empty);
        }
        using var ms = new MemoryStream();
        byte[] buf = new byte[16384];
        long total = 0;
        while (true)
        {
            int n = await request.InputStream.ReadAsync(buf, ct).ConfigureAwait(false);
            if (n <= 0) break;
            total += n;
            if (total > maxBytes)
            {
                return (true, string.Empty);
            }
            ms.Write(buf, 0, n);
        }
        return (false, Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _supervisor.ProgressReceived -= HandleWorkerProgress;
        _queue.Writer.TryComplete();
        _shutdownCts.Cancel();
        foreach (Channel<ServerProgressEvent> ch in _sseSubscribers.Values) ch.Writer.TryComplete();
        _sseSubscribers.Clear();
        try { _consumerTask.Wait(TimeSpan.FromSeconds(2)); } catch { }
        _shutdownCts.Dispose();
    }
}
