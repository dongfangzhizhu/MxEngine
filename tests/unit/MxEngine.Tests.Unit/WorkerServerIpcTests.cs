using System.Diagnostics;
using MxEngine.Platform;
using MxEngine.Server;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

public sealed class WorkerServerIpcTests
{
    private readonly ITestOutputHelper _output;

    public WorkerServerIpcTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void WorkerIpcProtocol_RejectsMismatchedVersion()
    {
        string badJson = "{\"protocol_version\":99,\"request_id\":\"r1\",\"command\":\"ping\"}";
        Assert.Throws<InvalidDataException>(() => WorkerIpcProtocol.DeserializeRequest(badJson));
    }

    [Fact]
    public async Task WorkerSupervisor_SpawnsIsolatedWorkerAndAutoRespawnsAfterCrash()
    {
        string workerDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Worker.dll");
        Assert.True(File.Exists(workerDll), $"Expected MxEngine.Worker.dll at {workerDll}");

        using var supervisor = new WorkerSupervisor("dotnet", $"\"{workerDll}\" --ipc --no-gpu");

        WorkerIpcResponse r1 = await supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "ping-1", "ping"));
        Assert.True(r1.Success);
        Assert.Equal("ping-1", r1.RequestId);
        Assert.True(r1.WorkerPid > 0);
        Assert.NotEqual(Environment.ProcessId, r1.WorkerPid); // C-17: separate process
        Assert.Equal(1, supervisor.SpawnCount);

        int firstPid = r1.WorkerPid;
        _output.WriteLine($"Worker spawned with isolated PID={firstPid} (Server PID={Environment.ProcessId})");

        // Simulate fatal CUDA sticky-error crash by killing the Worker process externally
        using (Process victim = Process.GetProcessById(firstPid))
        {
            victim.Kill(entireProcessTree: true);
            victim.WaitForExit(3000);
        }

        // Next request must automatically respawn a clean Worker process with a new PID
        WorkerIpcResponse r2 = await supervisor.SendAsync(
            new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "ping-2", "ping"));
        Assert.True(r2.Success);
        Assert.Equal("ping-2", r2.RequestId);
        Assert.NotEqual(firstPid, r2.WorkerPid);
        Assert.Equal(2, supervisor.SpawnCount);
        _output.WriteLine($"Worker auto-respawned cleanly after crash with new PID={r2.WorkerPid}");
    }
}
