using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Platform;
using MxEngine.Server;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Integration tests for Audit P1-01 (multiplexed IPC & cooperative cancellation preserving Worker PID),
/// P1-02 (real ComfyUI /object_info, /prompt, /history, /queue), P1-05 (API key auth, 413 body limit,
/// 429 rate limit, CORS, HTTP Range 206 streaming), and P3-01/P3-02 (SSE /api/v1/events & multi-job queue).
/// </summary>
public sealed class ServerApiAndIpcTests
{
    private static int GetFreeLoopbackPort()
    {
        using var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        return ((IPEndPoint)l.LocalEndpoint).Port;
    }

    private static string ResolveWorkerDll()
    {
        string dll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Worker.dll");
        Assert.True(File.Exists(dll), $"Expected MxEngine.Worker.dll at {dll}");
        return dll;
    }

    [Fact]
    public async Task WorkerSupervisor_MultiplexedIpc_And_CooperativeCancel_PreservesWorkerPid()
    {
        // Audit P1-01: verify control commands ('ping', 'nodes', 'cancel') work without killing Worker or losing VRAM.
        using var supervisor = new WorkerSupervisor("dotnet", $"\"{ResolveWorkerDll()}\" --ipc --no-gpu");
        await supervisor.EnsureStartedAsync();
        int initialPid = supervisor.CurrentWorkerPid;
        Assert.True(initialPid > 0);
        Assert.Equal(1, supervisor.SpawnCount);

        // Concurrent ping + nodes requests multiplex cleanly by RequestId
        Task<WorkerIpcResponse> tPing = supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "req_ping_1", "ping"));
        Task<WorkerIpcResponse> tNodes = supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "req_nodes_1", "nodes"));
        WorkerIpcResponse[] responses = await Task.WhenAll(tPing, tNodes);

        Assert.True(responses[0].Success);
        Assert.Equal("req_ping_1", responses[0].RequestId);
        Assert.True(responses[1].Success);
        Assert.Equal("req_nodes_1", responses[1].RequestId);
        Assert.NotNull(responses[1].Nodes);
        Assert.True(responses[1].Nodes!.Count >= 30);

        // Cooperative cancel command returns cleanly AND keeps the exact same Worker PID alive!
        WorkerIpcResponse cancelResp = await supervisor.CancelRequestAsync("nonexistent_job_id");
        Assert.True(cancelResp.Success);
        Assert.Equal(initialPid, supervisor.CurrentWorkerPid);
        Assert.Equal(1, supervisor.SpawnCount);

        // Verify progress events arrive when running a real CPU-only workflow
        var progressEvents = new List<WorkerIpcResponse>();
        supervisor.ProgressReceived += evt => { lock (progressEvents) progressEvents.Add(evt); };

        string simpleWf = """
            {
              "schema_version": 1,
              "nodes": [
                { "id": "p1", "type_id": "core.primitive_string", "widgets": { "value": "hello" } },
                { "id": "s1", "type_id": "core.seed", "widgets": { "seed": 42 } }
              ],
              "edges": []
            }
            """;
        WorkerIpcResponse wfResp = await supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "req_wf_1", "workflow", WorkflowJson: simpleWf));
        Assert.True(wfResp.Success, wfResp.ErrorMessage);
        Assert.Equal(initialPid, wfResp.WorkerPid);
        Assert.Equal(1, supervisor.SpawnCount);
        lock (progressEvents)
        {
            Assert.True(progressEvents.Count >= 2, $"Expected >=2 node progress events, got {progressEvents.Count}");
            Assert.All(progressEvents, e => Assert.Equal("progress", e.EventType));
        }
    }

    [Fact]
    public async Task HttpServer_ComfyEndpoints_Queue_Sse_Security_AndRangeStreaming_WorkEndToEnd()
    {
        int port = GetFreeLoopbackPort();
        string baseUrl = $"http://127.0.0.1:{port}/";
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_srv_test_{Guid.NewGuid():N}");
        string wwwroot = Path.Combine(tmp, "wwwroot");
        string workflows = Path.Combine(tmp, "workflows");
        string outputs = Path.Combine(tmp, "outputs");
        Directory.CreateDirectory(wwwroot);
        Directory.CreateDirectory(workflows);
        Directory.CreateDirectory(outputs);

        string sampleMedia = Path.Combine(outputs, "clip.wav");
        byte[] mediaPayload = Enumerable.Range(0, 1024).Select(static i => (byte)(i & 0xFF)).ToArray();
        File.WriteAllBytes(sampleMedia, mediaPayload);

        const string apiKey = "mx-test-secret-key-2026";
        var security = new ServerSecurityOptions
        {
            ApiKey = apiKey,
            CorsOrigin = "http://localhost:3000",
            MaxRequestBodyBytes = 1024, // 1 KiB limit for 413 verification
            MaxRequestsPerMinute = 500,
        };

        try
        {
            using var supervisor = new WorkerSupervisor("dotnet", $"\"{ResolveWorkerDll()}\" --ipc --no-gpu");
            using var server = new MxHttpServer(baseUrl, supervisor, wwwroot, workflows, outputs, security);
            server.Start();

            using var handler = new SocketsHttpHandler { UseProxy = false };
            using var http = new HttpClient(handler) { BaseAddress = new Uri(baseUrl) };

            // 1. P1-05 & D14: Unauthenticated AND query-string ?api_key= MUST both return 401; /healthz stays accessible
            using (HttpResponseMessage unauth = await http.GetAsync("/object_info"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, unauth.StatusCode);
            }
            using (HttpResponseMessage queryKeyRejected = await http.GetAsync($"/object_info?api_key={apiKey}"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, queryKeyRejected.StatusCode);
            }
            using (HttpResponseMessage health = await http.GetAsync("/healthz"))
            {
                Assert.Equal(HttpStatusCode.OK, health.StatusCode);
                Assert.Equal("http://localhost:3000", health.Headers.GetValues("Access-Control-Allow-Origin").First());
            }

            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);

            // 2. P1-02 & D15: Real ComfyUI /object_info returns full node schemas AND caches by Worker PID!
            string objectInfoJson = await http.GetStringAsync("/object_info");
            JsonObject objInfo = JsonNode.Parse(objectInfoJson)!.AsObject();
            Assert.True(objInfo.Count >= 30, $"Expected >=30 nodes in /object_info, got {objInfo.Count}");
            Assert.NotNull(objInfo["core.ksampler"]?["input"]?["required"]);
            Assert.NotNull(objInfo["core.ksampler"]?["output"]);
            int fetchesAfterFirst = server.CatalogFetchCount;
            Assert.Equal(1, fetchesAfterFirst);
            _ = await http.GetStringAsync("/object_info");
            _ = await http.GetStringAsync("/object_info/core.ksampler");
            Assert.Equal(1, server.CatalogFetchCount); // Cache hit: ZERO extra Worker IPC round-trips!

            // 3. P1-05: Oversized request body returns 413 Payload Too Large
            string hugePayload = new string('a', 2048);
            using (HttpResponseMessage tooLarge = await http.PostAsync("/api/v1/workflow", new StringContent(hugePayload, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.RequestEntityTooLarge, tooLarge.StatusCode);
            }

            // 4. P1-05: Streaming HTTP Range (206 Partial Content) on /api/v1/media
            using (var rangeReq = new HttpRequestMessage(HttpMethod.Get, "/api/v1/media?path=clip.wav"))
            {
                rangeReq.Headers.Range = new RangeHeaderValue(100, 199);
                using HttpResponseMessage rangeResp = await http.SendAsync(rangeReq);
                Assert.Equal(HttpStatusCode.PartialContent, rangeResp.StatusCode);
                Assert.Equal("bytes", rangeResp.Headers.AcceptRanges.First());
                Assert.Equal("bytes 100-199/1024", rangeResp.Content.Headers.ContentRange?.ToString());
                byte[] slice = await rangeResp.Content.ReadAsByteArrayAsync();
                Assert.Equal(100, slice.Length);
                Assert.Equal(mediaPayload.AsSpan(100, 100).ToArray(), slice);
            }

            // 5. P3-01: Open SSE stream (/api/v1/events) BEFORE submitting a ComfyUI /prompt job
            using var sseCts = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            using var sseReq = new HttpRequestMessage(HttpMethod.Get, "/api/v1/events");
            using HttpResponseMessage sseResp = await http.SendAsync(sseReq, HttpCompletionOption.ResponseHeadersRead, sseCts.Token);
            Assert.Equal(HttpStatusCode.OK, sseResp.StatusCode);
            Assert.Equal("text/event-stream", sseResp.Content.Headers.ContentType?.MediaType);
            using var sseStream = await sseResp.Content.ReadAsStreamAsync(sseCts.Token);
            using var sseReader = new StreamReader(sseStream, Encoding.UTF8);
            string? firstSseLine = await sseReader.ReadLineAsync(sseCts.Token);
            Assert.Equal("event: connected", firstSseLine);

            // 5b. D15 & E02: Prove browser-style WebSocket (/ws) and SSE (/api/v1/events) work WITH --api-key
            //     via short-lived single-use stream tickets (ZERO custom headers on WS/EventSource, ?api_key= rejected!)
            using var noAuthHttp = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { BaseAddress = new Uri(baseUrl) };
            using (HttpResponseMessage sseNoAuth = await noAuthHttp.GetAsync("/api/v1/events"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, sseNoAuth.StatusCode);
            }
            using (HttpResponseMessage sseQueryKeyRejected = await noAuthHttp.GetAsync($"/api/v1/events?api_key={apiKey}"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, sseQueryKeyRejected.StatusCode);
            }

            // Exchange header-authenticated API key for two single-use stream tickets (one for /ws, one for /api/v1/events)
            string wsTicket;
            using (HttpResponseMessage tResp = await http.PostAsync("/api/v1/auth/stream-ticket", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.OK, tResp.StatusCode);
                JsonObject tj = JsonNode.Parse(await tResp.Content.ReadAsStringAsync())!.AsObject();
                wsTicket = tj["ticket"]!.GetValue<string>();
                Assert.False(string.IsNullOrWhiteSpace(wsTicket));
                Assert.True(tj["expires_in_seconds"]!.GetValue<int>() > 0);
            }
            string sseTicket;
            using (HttpResponseMessage tResp2 = await http.PostAsync("/api/v1/auth/stream-ticket", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.OK, tResp2.StatusCode);
                sseTicket = JsonNode.Parse(await tResp2.Content.ReadAsStringAsync())!.AsObject()["ticket"]!.GetValue<string>();
            }

            // Browser-style SSE (ZERO Authorization/X-API-Key headers!) succeeds with ?ticket=
            using (var ticketSseReq = new HttpRequestMessage(HttpMethod.Get, $"/api/v1/events?ticket={Uri.EscapeDataString(sseTicket)}"))
            using (HttpResponseMessage ticketSseResp = await noAuthHttp.SendAsync(ticketSseReq, HttpCompletionOption.ResponseHeadersRead, sseCts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, ticketSseResp.StatusCode);
                Assert.Equal("text/event-stream", ticketSseResp.Content.Headers.ContentType?.MediaType);
            }
            // Replaying the same single-use ticket MUST return 401 Unauthorized!
            using (HttpResponseMessage replayRejected = await noAuthHttp.GetAsync($"/api/v1/events?ticket={Uri.EscapeDataString(sseTicket)}"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, replayRejected.StatusCode);
            }

            // Browser-style ComfyUI WebSocket (/ws?clientId=test-ws&ticket=...) with ZERO custom headers!
            using var ws = new ClientWebSocket();
            ws.Options.Proxy = null;
            await ws.ConnectAsync(new Uri($"ws://127.0.0.1:{port}/ws?clientId=test-ws&ticket={Uri.EscapeDataString(wsTicket)}"), sseCts.Token);
            byte[] wsBuf = new byte[4096];
            WebSocketReceiveResult firstWs = await ws.ReceiveAsync(wsBuf, sseCts.Token);
            string firstWsMsg = Encoding.UTF8.GetString(wsBuf, 0, firstWs.Count);
            Assert.Contains("\"type\":\"status\"", firstWsMsg, StringComparison.Ordinal);
            Assert.Contains("\"sid\":\"test-ws\"", firstWsMsg, StringComparison.Ordinal);

            // 6. P1-02 & P3-02: Submit ComfyUI-wrapped POST /prompt and verify /history + /queue + SSE + WebSocket events
            string comfyPrompt = """
                {
                  "prompt": {
                    "1": { "class_type": "core.primitive_string", "inputs": { "value": "comfy_test" } },
                    "2": { "class_type": "core.seed", "inputs": { "seed": 123 } }
                  }
                }
                """;
            using HttpResponseMessage promptResp = await http.PostAsync(
                "/prompt?sync=1",
                new StringContent(comfyPrompt, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, promptResp.StatusCode);
            JsonObject promptJson = JsonNode.Parse(await promptResp.Content.ReadAsStringAsync())!.AsObject();
            string promptId = promptJson["prompt_id"]!.GetValue<string>();
            Assert.False(string.IsNullOrWhiteSpace(promptId));
            Assert.True(promptJson["success"]!.GetValue<bool>());

            // Verify real /history/{promptId} contains the completed job
            JsonObject history = JsonNode.Parse(await http.GetStringAsync($"/history/{promptId}"))!.AsObject();
            Assert.NotNull(history[promptId]);
            Assert.Equal("success", history[promptId]!["status"]!["status_str"]!.GetValue<string>());

            // Verify /queue returns ComfyUI queue_running / queue_pending arrays
            JsonObject queueJson = JsonNode.Parse(await http.GetStringAsync("/queue"))!.AsObject();
            Assert.NotNull(queueJson["queue_running"]);
            Assert.NotNull(queueJson["queue_pending"]);

            // Verify SSE stream received job_completed event for promptId
            bool sawCompleted = false;
            for (int i = 0; i < 40 && !sawCompleted; i++)
            {
                string? line = await sseReader.ReadLineAsync(sseCts.Token);
                if (line is null) break;
                if (line.Contains(promptId, StringComparison.Ordinal) && line.Contains("job_completed", StringComparison.Ordinal))
                {
                    sawCompleted = true;
                }
            }
            Assert.True(sawCompleted, "Expected SSE stream to emit job_completed event for executed /prompt job.");

            // Verify ComfyUI WebSocket (/ws) received 'executed' frame for promptId (Audit D15)
            bool sawWsExecuted = false;
            for (int i = 0; i < 20 && !sawWsExecuted; i++)
            {
                WebSocketReceiveResult r = await ws.ReceiveAsync(wsBuf, sseCts.Token);
                string msg = Encoding.UTF8.GetString(wsBuf, 0, r.Count);
                if (msg.Contains("\"type\":\"executed\"", StringComparison.Ordinal) &&
                    msg.Contains(promptId, StringComparison.Ordinal))
                {
                    sawWsExecuted = true;
                }
            }
            Assert.True(sawWsExecuted, "Expected ComfyUI /ws WebSocket to emit 'executed' frame for promptId.");
            await ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "done", sseCts.Token);

            // D15: Restart MxHttpServer with the same workflowsDir and verify /history/{promptId} survived disk persistence!
            server.Dispose();
            int port2 = GetFreeLoopbackPort();
            string baseUrl2 = $"http://127.0.0.1:{port2}/";
            using var server2 = new MxHttpServer(baseUrl2, supervisor, wwwroot, workflows, outputs, security);
            server2.Start();
            using var http2 = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { BaseAddress = new Uri(baseUrl2) };
            http2.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
            JsonObject persistedHistory = JsonNode.Parse(await http2.GetStringAsync($"/history/{promptId}"))!.AsObject();
            Assert.NotNull(persistedHistory[promptId]);
            Assert.Equal("success", persistedHistory[promptId]!["status"]!["status_str"]!.GetValue<string>());

            // Audit G06: verify server-issued HttpOnly; SameSite=Strict session cookie flow (ZERO localStorage API key!)
            var cookieJar = new System.Net.CookieContainer();
            using var cookieHttp = new HttpClient(new SocketsHttpHandler { UseProxy = false, CookieContainer = cookieJar, UseCookies = true })
            {
                BaseAddress = new Uri(baseUrl2),
            };
            using (var loginReq = new HttpRequestMessage(HttpMethod.Post, "/api/v1/auth/session"))
            {
                loginReq.Headers.Add("X-API-Key", apiKey);
                loginReq.Content = new StringContent("{\"remember\":false}", Encoding.UTF8, "application/json");
                using HttpResponseMessage loginResp = await cookieHttp.SendAsync(loginReq);
                Assert.Equal(HttpStatusCode.OK, loginResp.StatusCode);
                string setCookie = string.Join(";", loginResp.Headers.GetValues("Set-Cookie"));
                Assert.Contains("mx_session=", setCookie, StringComparison.Ordinal);
                Assert.Contains("HttpOnly", setCookie, StringComparison.OrdinalIgnoreCase);
                Assert.Contains("SameSite=Strict", setCookie, StringComparison.OrdinalIgnoreCase);
            }
            // Subsequent protected API call works with ZERO X-API-Key header using the HttpOnly cookie!
            using (HttpResponseMessage cookieNodesResp = await cookieHttp.GetAsync("/api/v1/nodes"))
            {
                Assert.Equal(HttpStatusCode.OK, cookieNodesResp.StatusCode);
            }
            // Logout revokes the server-side session token immediately!
            using (HttpResponseMessage logoutResp = await cookieHttp.PostAsync("/api/v1/auth/logout", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.OK, logoutResp.StatusCode);
            }
            using (HttpResponseMessage postLogoutResp = await cookieHttp.GetAsync("/api/v1/nodes"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, postLogoutResp.StatusCode);
            }

            // Audit F07, G06: verify WebUI static assets include the built-in auth modal and NEVER store API keys in localStorage/sessionStorage!
            string repoRoot = GpuTestSupport.FindRepoRoot()!;
            string webIndex = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Server", "wwwroot", "index.html"));
            string webAppJs = File.ReadAllText(Path.Combine(repoRoot, "src", "MxEngine.Server", "wwwroot", "js", "app.js"));
            Assert.Contains("id=\"btn-api-key\"", webIndex, StringComparison.Ordinal);
            Assert.Contains("id=\"auth-modal\"", webIndex, StringComparison.Ordinal);
            Assert.Contains("id=\"auth-api-key-input\"", webIndex, StringComparison.Ordinal);
            Assert.Contains("id=\"btn-auth-submit\"", webIndex, StringComparison.Ordinal);
            Assert.Contains("async function apiFetch(", webAppJs, StringComparison.Ordinal);
            Assert.Contains("/api/v1/auth/session", webAppJs, StringComparison.Ordinal);
            Assert.DoesNotContain("localStorage", webAppJs, StringComparison.Ordinal);
            Assert.DoesNotContain("mxengine_api_key", webAppJs, StringComparison.Ordinal);
            Assert.DoesNotContain("localStorage", webIndex, StringComparison.Ordinal);
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ServerRateLimiter_EnforcesPerIpLimit_BoundedEviction_AndProxyHeaders()
    {
        // Audit P1-05 & D14: per-IP sliding window rejects floods, caps tracked IP count under IP spoofing,
        // and honors X-Forwarded-For only when TrustProxyHeaders=true.
        var limiter = new ServerRateLimiter(maxRequestsPerMinute: 3, maxTrackedClients: 32);
        Assert.True(limiter.TryAcquire("127.0.0.1"));
        Assert.True(limiter.TryAcquire("127.0.0.1"));
        Assert.True(limiter.TryAcquire("127.0.0.1"));
        Assert.False(limiter.TryAcquire("127.0.0.1"));
        Assert.True(limiter.TryAcquire("10.0.0.2"));

        // Flood with 200 distinct spoofed IPs -> bucket dictionary MUST stay bounded!
        for (int i = 0; i < 200; i++)
        {
            Assert.True(limiter.TryAcquire($"198.51.100.{i}"));
        }
        Assert.True(limiter.TrackedClientCount <= 33, $"Expected bounded rate-limiter buckets (<=33), got {limiter.TrackedClientCount}");

        // X-Forwarded-For resolution
        Assert.Equal("127.0.0.1", ServerRateLimiter.ResolveClientIp("127.0.0.1", "203.0.113.9, 10.0.0.1", trustProxyHeaders: false));
        Assert.Equal("203.0.113.9", ServerRateLimiter.ResolveClientIp("127.0.0.1", "203.0.113.9, 10.0.0.1", trustProxyHeaders: true));
    }
}
