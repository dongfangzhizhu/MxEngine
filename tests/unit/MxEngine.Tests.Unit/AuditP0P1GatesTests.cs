using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P0-3 / P1-3 / P2-1 / A-11 gates: sandbox per-device quota isolation, cross-device buffer
/// ownership, real ComfyUI DAG topological validation, and native device capability query.
/// </summary>
public sealed class AuditP0P1GatesTests
{
    [Fact]
    public void HostGpuRpcDispatcher_IsolatesQuotaPerDevice_AndBlocksCrossDeviceBufferHandles()
    {
        using var mockGpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 4, sd15Mode: true);
        Type dispatcherType = typeof(PluginHost).Assembly.GetType("MxEngine.Plugins.HostGpuRpcDispatcher", throwOnError: true)!;
        var quota = new SandboxResourceQuota(
            AllowedDeviceIndices: [0, 1],
            MaxVramBytes: 1024UL,
            EnforceAssetRootWhitelist: false);
        using var dispatcher = (IDisposable)Activator.CreateInstance(
            dispatcherType, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null,
            new object[] { mockGpu, "multi_gpu_plugin", quota }, null)!;
        MethodInfo dispatch = dispatcherType.GetMethod("Dispatch", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!;
        MethodInfo trackedOnDevice = dispatcherType.GetMethod("TrackedVramBytesOnDevice", BindingFlags.Instance | BindingFlags.Public)!;

        JsonObject Call(JsonObject req) => (JsonObject)dispatch.Invoke(dispatcher, [req])!;
        ulong OnDevice(int phys) => (ulong)trackedOnDevice.Invoke(dispatcher, [phys])!;

        JsonObject alloc0 = Call(new JsonObject { ["op"] = "alloc", ["device_index"] = 0, ["pool"] = 1, ["size"] = 600UL });
        Assert.True(alloc0["ok"]?.GetValue<bool>());
        string buf0 = alloc0["id"]!.GetValue<string>();

        JsonObject alloc1 = Call(new JsonObject { ["op"] = "alloc", ["device_index"] = 1, ["pool"] = 1, ["size"] = 600UL });
        Assert.True(alloc1["ok"]?.GetValue<bool>());
        // Per-physical-device quota: 600 + 600 > 1024 globally, but each card is below its own 1024 cap.
        Assert.Equal(600UL, OnDevice(0));
        Assert.Equal(600UL, OnDevice(1));

        JsonObject overflow0 = Call(new JsonObject { ["op"] = "alloc", ["device_index"] = 0, ["pool"] = 1, ["size"] = 500UL });
        Assert.False(overflow0["ok"]?.GetValue<bool>());
        Assert.Contains("ResourceExhausted", overflow0["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);

        // Passing a GPU-0 buffer handle to a GPU-1 operation MUST be rejected before touching the GPU.
        JsonObject cross = Call(new JsonObject
        {
            ["op"] = "zero",
            ["device_index"] = 1,
            ["dst"] = buf0,
            ["size"] = 16UL,
        });
        Assert.False(cross["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", cross["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        Assert.Equal(600UL, OnDevice(0));
        Assert.Equal(600UL, OnDevice(1));
    }

    [Fact]
    public void ComfyCompatProtocolTranslator_ValidatesTopologyAndRejectsCycles()
    {
        string repoRoot = FindRepoRoot();
        string cfg = AppContext.BaseDirectory.Contains("Release", StringComparison.OrdinalIgnoreCase) ? "Release" : "Debug";
        string dll = Path.Combine(repoRoot, "src", "MxEngine.Server.ComfyCompat", "bin", cfg, "net8.0", "MxEngine.Server.ComfyCompat.dll");
        Assembly asm = Assembly.LoadFrom(dll);
        Type translator = asm.GetType("MxEngine.Server.ComfyCompat.ComfyCompatProtocolTranslator", throwOnError: true)!;
        MethodInfo translateDag = translator.GetMethod("TranslateComfyPromptDag", [typeof(JsonObject), typeof(IReadOnlyDictionary<string, string>)])!;

        // Out-of-order linear DAG must be emitted in topological order.
        var valid = JsonNode.Parse("""
        {
          "3": { "class_type": "SaveImage", "inputs": { "images": ["2", 0] } },
          "2": { "class_type": "VAEDecode", "inputs": { "samples": ["1", 0] } },
          "1": { "class_type": "EmptyLatentImage", "inputs": { "width": 512 } }
        }
        """)!.AsObject();
        JsonObject translated = (JsonObject)translateDag.Invoke(null, [valid, null])!;
        Assert.True(translated["topological_order_validated"]?.GetValue<bool>());
        var order = translated["nodes"]!.AsArray().Select(n => n!["id"]!.GetValue<string>()).ToArray();
        Assert.Equal(["1", "2", "3"], order);

        // Cyclic graph MUST fail fast with a clear cycle error.
        var cyclic = JsonNode.Parse("""
        {
          "1": { "class_type": "A", "inputs": { "x": ["2", 0] } },
          "2": { "class_type": "B", "inputs": { "x": ["1", 0] } }
        }
        """)!.AsObject();
        TargetInvocationException ex = Assert.Throws<TargetInvocationException>(() => translateDag.Invoke(null, [cyclic, null]));
        Assert.IsType<InvalidDataException>(ex.InnerException);
        Assert.Contains("cycle", ex.InnerException!.Message, StringComparison.OrdinalIgnoreCase);

        // Unknown upstream node MUST fail fast.
        var dangling = JsonNode.Parse("""
        { "1": { "class_type": "A", "inputs": { "x": ["99", 0] } } }
        """)!.AsObject();
        TargetInvocationException danglingEx = Assert.Throws<TargetInvocationException>(() => translateDag.Invoke(null, [dangling, null]));
        Assert.IsType<InvalidDataException>(danglingEx.InnerException);
        Assert.Contains("unknown node", danglingEx.InnerException!.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void QueryDeviceCaps_ExposesHardwareCapabilities_AndPoolControls()
    {
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            var gpu = new CudaGpuComputeService(ctx);
            GpuDeviceCaps caps = gpu.QueryDeviceCaps(0);
            Assert.True(caps.ComputeMajor >= 8);
            Assert.True(caps.SupportsBf16);
            Assert.True(caps.SupportsFp8);
            Assert.True(caps.SupportsTensorCore);
            Assert.True(caps.SupportsMemPool);
            Assert.True(caps.SmCount > 0);
            Assert.True(caps.MemoryBandwidthBytesPerSec > 0);
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextGetStream(ctx, MxDeviceCaps.StreamCompute, out IntPtr computeStream));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextGetStream(ctx, MxDeviceCaps.StreamH2dCopy, out IntPtr h2dStream));
            Assert.NotEqual(IntPtr.Zero, computeStream);
            Assert.NotEqual(IntPtr.Zero, h2dStream);
            Assert.NotEqual(computeStream, h2dStream);
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextTrimPool(ctx, 0UL));
        }
    }

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Repository root not found.");
    }
}
