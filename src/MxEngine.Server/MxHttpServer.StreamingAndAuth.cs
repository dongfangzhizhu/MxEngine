using System.Net;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using MxEngine.Platform;

namespace MxEngine.Server;

public sealed partial class MxHttpServer
{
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
