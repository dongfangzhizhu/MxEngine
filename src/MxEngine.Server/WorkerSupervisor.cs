using System.Diagnostics;
using MxEngine.Platform;

namespace MxEngine.Server;

/// <summary>
/// Supervises an isolated <c>MxEngine.Worker</c> child process over versioned NDJSON IPC
/// (AGENTS.md C-17, A-60..A-65). Automatically respawns the worker if it crashes (e.g. CUDA sticky error).
/// </summary>
public sealed class WorkerSupervisor : IDisposable
{
    private readonly string _workerExecutable;
    private readonly string _workerArguments;
    private readonly SemaphoreSlim _ipcLock = new(1, 1);
    private readonly object _stderrLock = new();
    private readonly Queue<string> _recentStderr = new();
    private Process? _process;
    private Task? _stderrDrainTask;
    private bool _disposed;

    /// <summary>Gets the PID of the currently running Worker process, or 0 if not started.</summary>
    public int CurrentWorkerPid => _process is { HasExited: false } p ? p.Id : 0;

    /// <summary>Gets the number of times a Worker process has been spawned.</summary>
    public int SpawnCount { get; private set; }

    /// <summary>Gets a snapshot of recent stderr lines drained from the Worker process (Audit P0-03).</summary>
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
        await _ipcLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedUnlockedAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _ipcLock.Release();
        }
    }

    /// <summary>Sends a versioned IPC request to the Worker, automatically respawning on prior crash.</summary>
    public async Task<WorkerIpcResponse> SendAsync(WorkerIpcRequest request, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        await _ipcLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedUnlockedAsync(cancellationToken).ConfigureAwait(false);
            Process proc = _process!;

            string payload = WorkerIpcProtocol.Serialize(request);
            await proc.StandardInput.WriteLineAsync(payload.AsMemory(), cancellationToken).ConfigureAwait(false);
            await proc.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);

            string? respLine;
            try
            {
                respLine = await proc.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Audit P1-01: kill abandoned in-flight worker so stale stdout lines cannot desync the next request!
                KillUnlocked();
                throw;
            }

            if (respLine is null)
            {
                KillUnlocked();
                throw new IOException("Worker process exited unexpectedly before replying (possible CUDA sticky error).");
            }

            return WorkerIpcProtocol.DeserializeResponse(respLine);
        }
        finally
        {
            _ipcLock.Release();
        }
    }

    /// <summary>Forces termination of the current Worker process so the next request spawns a clean instance (C-17).</summary>
    public async Task RestartAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _ipcLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            KillUnlocked();
            await EnsureStartedUnlockedAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _ipcLock.Release();
        }
    }

    private async Task EnsureStartedUnlockedAsync(CancellationToken cancellationToken)
    {
        if (_process is { HasExited: false })
        {
            return;
        }

        KillUnlocked();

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

        // Audit P0-03: immediately drain StandardError in the background to prevent OS pipe buffer deadlock!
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
        SpawnCount++;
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

    private void KillUnlocked()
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
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        KillUnlocked();
        _ipcLock.Dispose();
    }
}
