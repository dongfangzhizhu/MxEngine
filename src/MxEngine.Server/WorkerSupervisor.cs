using System.Collections.Concurrent;
using System.Diagnostics;
using MxEngine.Platform;

namespace MxEngine.Server;

/// <summary>
/// Supervises an isolated <c>MxEngine.Worker</c> child process over full-duplex multiplexed NDJSON IPC
/// (AGENTS.md C-17, A-60..A-65, Audit P1-01, P3-01).
/// <para>
/// Unlike a synchronous single-lock request/reply pipe, a dedicated background stdout reader correlates
/// responses by <see cref="WorkerIpcResponse.RequestId"/> and dispatches streaming progress events
/// (<see cref="ProgressReceived"/>) concurrently. Control commands (<c>ping</c>, <c>nodes</c>, <c>cancel</c>)
/// execute without head-of-line blocking, and cancelling an in-flight job sends a cooperative <c>cancel</c>
/// command to preserve resident GPU VRAM instead of killing the Worker process unless it genuinely hangs.
/// </para>
/// </summary>
public sealed class WorkerSupervisor : IDisposable
{
    private readonly string _workerExecutable;
    private readonly string _workerArguments;
    private readonly SemaphoreSlim _lifecycleLock = new(1, 1);
    private readonly SemaphoreSlim _writeLock = new(1, 1);
    private readonly ConcurrentDictionary<string, TaskCompletionSource<WorkerIpcResponse>> _pending = new(StringComparer.Ordinal);
    private readonly object _stderrLock = new();
    private readonly Queue<string> _recentStderr = new();
    private Process? _process;
    private Task? _stdoutReadTask;
    private Task? _stderrDrainTask;
    private bool _disposed;

    /// <summary>Grace period in milliseconds to wait for cooperative cancellation before forcing process termination.</summary>
    public int CooperativeCancelGraceMs { get; init; } = 3000;

    /// <summary>Raised on the reader loop whenever the Worker emits a streaming progress event (<c>EventType != null</c>).</summary>
    public event Action<WorkerIpcResponse>? ProgressReceived;

    /// <summary>Gets the PID of the currently running Worker process, or 0 if not started.</summary>
    public int CurrentWorkerPid => _process is { HasExited: false } p ? p.Id : 0;

    /// <summary>Gets the number of times a Worker process has been spawned.</summary>
    public int SpawnCount { get; private set; }

    /// <summary>Gets a snapshot of recent stderr lines drained from the Worker process.</summary>
    public IReadOnlyList<string> GetRecentStderrLines()
    {
        lock (_stderrLock) return _recentStderr.ToArray();
    }

    /// <summary>Initializes a supervisor targeting the specified Worker executable and arguments.</summary>
    public WorkerSupervisor(string workerExecutable, string workerArguments = "--ipc")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(workerExecutable);
        _workerExecutable = workerExecutable;
        _workerArguments = workerArguments;
    }

    /// <summary>Ensures a healthy Worker child process is running, spawning one if needed.</summary>
    public async Task EnsureStartedAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _lifecycleLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedUnlockedAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _lifecycleLock.Release();
        }
    }

    /// <summary>
    /// Sends a versioned IPC request over the multiplexed channel without head-of-line blocking on other requests.
    /// If <paramref name="cancellationToken"/> is triggered while awaiting a job, sends a cooperative <c>cancel</c>
    /// IPC request so the Worker aborts cleanly while preserving resident VRAM (Audit P1-01).
    /// </summary>
    public async Task<WorkerIpcResponse> SendAsync(WorkerIpcRequest request, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        await EnsureStartedAsync(cancellationToken).ConfigureAwait(false);
        Process proc = _process ?? throw new IOException("Worker process unavailable.");

        var tcs = new TaskCompletionSource<WorkerIpcResponse>(TaskCreationOptions.RunContinuationsAsynchronously);
        if (!_pending.TryAdd(request.RequestId, tcs))
        {
            throw new InvalidOperationException($"Duplicate in-flight IPC RequestId '{request.RequestId}'.");
        }

        try
        {
            await WriteRequestAsync(proc, request, cancellationToken).ConfigureAwait(false);

            if (!cancellationToken.CanBeCanceled)
            {
                return await tcs.Task.ConfigureAwait(false);
            }

            var cancelSignal = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            using CancellationTokenRegistration reg = cancellationToken.Register(() => cancelSignal.TrySetResult(true));

            Task completed = await Task.WhenAny(tcs.Task, cancelSignal.Task).ConfigureAwait(false);
            if (ReferenceEquals(completed, tcs.Task))
            {
                return await tcs.Task.ConfigureAwait(false);
            }

            // Audit P1-01: attempt cooperative cancellation BEFORE resorting to killing the Worker process!
            if (request.Command is "workflow" or "t2i")
            {
                await TrySendCooperativeCancelAsync(proc, request.RequestId).ConfigureAwait(false);
                Task grace = Task.Delay(Math.Max(100, CooperativeCancelGraceMs), CancellationToken.None);
                Task waited = await Task.WhenAny(tcs.Task, grace).ConfigureAwait(false);
                if (ReferenceEquals(waited, tcs.Task))
                {
                    // Worker exited the job cleanly and stayed alive with VRAM intact!
                    throw new OperationCanceledException(cancellationToken);
                }

                // Genuine Worker hang (e.g. stuck CUDA kernel): fall back to process restart to recover.
                await ForceKillAndFailPendingAsync("Worker did not respond to cooperative cancel within grace period.").ConfigureAwait(false);
            }
            throw new OperationCanceledException(cancellationToken);
        }
        finally
        {
            _pending.TryRemove(request.RequestId, out _);
        }
    }

    /// <summary>Sends a cooperative <c>cancel</c> control command for <paramref name="targetRequestId"/>.</summary>
    public Task<WorkerIpcResponse> CancelRequestAsync(string targetRequestId, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targetRequestId);
        return SendAsync(
            new WorkerIpcRequest(
                WorkerIpcProtocol.CurrentVersion,
                $"cancel_{Guid.NewGuid():N}",
                "cancel",
                CancelRequestId: targetRequestId),
            cancellationToken);
    }

    /// <summary>Forces termination of the current Worker process so the next request spawns a clean instance (C-17).</summary>
    public async Task RestartAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _lifecycleLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            KillUnlocked("Worker restarted by supervisor.");
            await EnsureStartedUnlockedAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _lifecycleLock.Release();
        }
    }

    private async Task WriteRequestAsync(Process proc, WorkerIpcRequest request, CancellationToken cancellationToken)
    {
        string payload = WorkerIpcProtocol.Serialize(request);
        await _writeLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await proc.StandardInput.WriteLineAsync(payload.AsMemory(), cancellationToken).ConfigureAwait(false);
            await proc.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (IOException)
        {
            await ForceKillAndFailPendingAsync("Worker stdin pipe closed unexpectedly.").ConfigureAwait(false);
            throw;
        }
        finally
        {
            _writeLock.Release();
        }
    }

    private async Task TrySendCooperativeCancelAsync(Process proc, string targetRequestId)
    {
        try
        {
            var cancelReq = new WorkerIpcRequest(
                WorkerIpcProtocol.CurrentVersion,
                $"cancel_{Guid.NewGuid():N}",
                "cancel",
                CancelRequestId: targetRequestId);
            await WriteRequestAsync(proc, cancelReq, CancellationToken.None).ConfigureAwait(false);
        }
        catch
        {
            // best-effort cooperative cancel
        }
    }

    private async Task EnsureStartedUnlockedAsync(CancellationToken cancellationToken)
    {
        if (_process is { HasExited: false })
        {
            return;
        }

        KillUnlocked("Worker process exited; respawning.");

        var psi = new ProcessStartInfo
        {
            FileName = _workerExecutable,
            Arguments = _workerArguments,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        Process proc = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start worker process '{_workerExecutable}'.");

        Task drainTask = DrainStderrAsync(proc.StandardError);

        string? readyLine = await proc.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false);
        if (readyLine is null)
        {
            await Task.WhenAny(drainTask, Task.Delay(500, CancellationToken.None)).ConfigureAwait(false);
            string stderr = string.Join(Environment.NewLine, GetRecentStderrLines());
            proc.Dispose();
            throw new InvalidOperationException($"Worker process exited before ready handshake. stderr: {stderr}");
        }

        WorkerIpcResponse ready = WorkerIpcProtocol.DeserializeResponse(readyLine);
        if (!ready.Success || ready.RequestId != "ready")
        {
            proc.Kill(entireProcessTree: true);
            proc.Dispose();
            throw new InvalidOperationException($"Worker ready handshake failed: {ready.ErrorMessage}");
        }

        _process = proc;
        _stderrDrainTask = drainTask;
        _stdoutReadTask = ReadStdoutLoopAsync(proc);
        SpawnCount++;
    }

    private Task ReadStdoutLoopAsync(Process proc)
    {
        return Task.Run(async () =>
        {
            try
            {
                while (await proc.StandardOutput.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    WorkerIpcResponse resp;
                    try
                    {
                        resp = WorkerIpcProtocol.DeserializeResponse(line);
                    }
                    catch
                    {
                        continue;
                    }

                    if (!string.IsNullOrWhiteSpace(resp.EventType))
                    {
                        try { ProgressReceived?.Invoke(resp); } catch { }
                        continue;
                    }

                    if (_pending.TryRemove(resp.RequestId, out TaskCompletionSource<WorkerIpcResponse>? waiter))
                    {
                        waiter.TrySetResult(resp);
                    }
                }
            }
            catch
            {
                // process exited or pipe closed
            }
            finally
            {
                FailAllPending(new IOException("Worker process exited unexpectedly before replying (possible CUDA sticky error)."));
            }
        });
    }

    private Task DrainStderrAsync(StreamReader stderrReader)
    {
        return Task.Run(async () =>
        {
            try
            {
                while (await stderrReader.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    lock (_stderrLock)
                    {
                        _recentStderr.Enqueue(line);
                        while (_recentStderr.Count > 128) _recentStderr.Dequeue();
                    }
                }
            }
            catch
            {
                // stream closed on process exit
            }
        });
    }

    private async Task ForceKillAndFailPendingAsync(string reason)
    {
        await _lifecycleLock.WaitAsync(CancellationToken.None).ConfigureAwait(false);
        try
        {
            KillUnlocked(reason);
        }
        finally
        {
            _lifecycleLock.Release();
        }
    }

    private void FailAllPending(Exception ex)
    {
        foreach (string key in _pending.Keys.ToArray())
        {
            if (_pending.TryRemove(key, out TaskCompletionSource<WorkerIpcResponse>? tcs))
            {
                tcs.TrySetException(ex);
            }
        }
    }

    private void KillUnlocked(string reason)
    {
        if (_process is null) return;
        try
        {
            if (!_process.HasExited)
            {
                _process.Kill(entireProcessTree: true);
                _process.WaitForExit(2000);
            }
        }
        catch
        {
            // best-effort cleanup
        }
        finally
        {
            _process.Dispose();
            _process = null;
            FailAllPending(new IOException(reason));
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        KillUnlocked("Supervisor disposed.");
        _lifecycleLock.Dispose();
        _writeLock.Dispose();
    }
}
