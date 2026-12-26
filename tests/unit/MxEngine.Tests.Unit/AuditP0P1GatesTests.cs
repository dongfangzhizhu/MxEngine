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
    public void HostGpuRpcDispatcher_BlocksCrossDeviceDisposePlanRunEventsAndPlanOps_WhileAllowingIdempotentDispose()
    {
        using var mockGpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 4, sd15Mode: false);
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
        FieldInfo buffersField = dispatcherType.GetField("_buffers", BindingFlags.Instance | BindingFlags.NonPublic)!;

        JsonObject Call(JsonObject req) => (JsonObject)dispatch.Invoke(dispatcher, [req])!;
        ulong OnDevice(int phys) => (ulong)trackedOnDevice.Invoke(dispatcher, [phys])!;
        int BufferCount() => ((System.Collections.ICollection)buffersField.GetValue(dispatcher)!).Count;

        JsonObject Alloc(int dev, ulong size)
        {
            JsonObject r = Call(new JsonObject { ["op"] = "alloc", ["device_index"] = dev, ["pool"] = 1, ["size"] = size });
            Assert.True(r["ok"]?.GetValue<bool>());
            return r;
        }

        string buf1 = Alloc(1, 128UL)["id"]!.GetValue<string>();
        string x1 = Alloc(1, 64UL)["id"]!.GetValue<string>();
        string y1 = Alloc(1, 64UL)["id"]!.GetValue<string>();
        Assert.Equal(256UL, OnDevice(1));
        int buffersBefore = BufferCount();

        JsonObject planResp = Call(new JsonObject
        {
            ["op"] = "plan_compile",
            ["device_index"] = 1,
            ["ops"] = new JsonArray(new JsonObject { ["op"] = "gelu", ["x"] = x1, ["y"] = y1, ["n"] = 16L }),
        });
        Assert.True(planResp["ok"]?.GetValue<bool>());
        string planId = planResp["id"]!.GetValue<string>();

        // 1. dispose of a GPU-1 buffer while the RPC targets device 0 must fail fast and leave ownership untouched.
        JsonObject crossDisposeBuf = Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "buf", ["id"] = buf1 });
        Assert.False(crossDisposeBuf["ok"]?.GetValue<bool>());
        string crossDisposeBufErr = crossDisposeBuf["error"]?.GetValue<string>() ?? string.Empty;
        Assert.Contains("PermissionDenied", crossDisposeBufErr, StringComparison.Ordinal);
        Assert.Contains(buf1, crossDisposeBufErr, StringComparison.Ordinal);
        Assert.Contains("physical GPU 1", crossDisposeBufErr, StringComparison.Ordinal);
        Assert.Contains("physical GPU 0", crossDisposeBufErr, StringComparison.Ordinal);
        Assert.Equal(buffersBefore, BufferCount());
        Assert.Equal(256UL, OnDevice(1));
        Assert.True(Call(new JsonObject { ["op"] = "zero", ["device_index"] = 1, ["dst"] = buf1, ["size"] = 16UL })["ok"]?.GetValue<bool>());

        // Disposing an unknown id remains a silent, idempotent no-op.
        Assert.True(Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "buf", ["id"] = "b_does_not_exist" })["ok"]?.GetValue<bool>());

        // 2. plan_run / dispose of a plan compiled on GPU 1 cannot be driven from device 0.
        JsonObject crossPlanRun = Call(new JsonObject { ["op"] = "plan_run", ["device_index"] = 0, ["id"] = planId });
        Assert.False(crossPlanRun["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", crossPlanRun["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        JsonObject crossPlanDispose = Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "plan", ["id"] = planId });
        Assert.False(crossPlanDispose["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", crossPlanDispose["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        Assert.True(Call(new JsonObject { ["op"] = "plan_run", ["device_index"] = 1, ["id"] = planId })["ok"]?.GetValue<bool>());

        // 3. record_event_into / wait_event / dispose of an event created on GPU 1 are rejected on device 0.
        JsonObject evResp = Call(new JsonObject { ["op"] = "create_event", ["device_index"] = 1 });
        Assert.True(evResp["ok"]?.GetValue<bool>());
        string evId = evResp["id"]!.GetValue<string>();
        foreach (JsonObject crossEv in new[]
        {
            Call(new JsonObject { ["op"] = "record_event_into", ["device_index"] = 0, ["id"] = evId }),
            Call(new JsonObject { ["op"] = "wait_event", ["device_index"] = 0, ["id"] = evId }),
            Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "ev", ["id"] = evId }),
        })
        {
            Assert.False(crossEv["ok"]?.GetValue<bool>());
            Assert.Contains("PermissionDenied", crossEv["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        }
        Assert.True(Call(new JsonObject { ["op"] = "record_event_into", ["device_index"] = 1, ["id"] = evId })["ok"]?.GetValue<bool>());
        Assert.True(Call(new JsonObject { ["op"] = "wait_event", ["device_index"] = 1, ["id"] = evId })["ok"]?.GetValue<bool>());

        // 4. Weight stores / LoRA patches registered on GPU 1 cannot be referenced from a plan compiled for device 0.
        string missingAssetPath = Path.Combine(Path.GetTempPath(), $"mx_audit_missing_{Guid.NewGuid():N}.safetensors");
        JsonObject patchResp = Call(new JsonObject { ["op"] = "load_lora", ["device_index"] = 1, ["path"] = missingAssetPath });
        Assert.True(patchResp["ok"]?.GetValue<bool>());
        string patchId = patchResp["id"]!.GetValue<string>();
        JsonObject storeResp = Call(new JsonObject { ["op"] = "load_safetensors", ["device_index"] = 1, ["file_path"] = missingAssetPath });
        Assert.True(storeResp["ok"]?.GetValue<bool>());
        string storeId = storeResp["id"]!.GetValue<string>();
        int buffersBeforeFailedPlans = BufferCount();

        JsonObject crossStorePlan = Call(new JsonObject
        {
            ["op"] = "plan_compile",
            ["device_index"] = 0,
            ["ops"] = new JsonArray(new JsonObject
            {
                ["op"] = "convrot_linear", ["st"] = storeId, ["pfx"] = "p",
                ["x"] = buf1, ["y"] = buf1, ["ai8"] = buf1, ["asc"] = buf1, ["g32"] = buf1,
                ["rows"] = 1, ["idim"] = 4, ["odim"] = 4, ["bias"] = true,
            }),
        });
        Assert.False(crossStorePlan["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", crossStorePlan["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);

        JsonObject crossPatchPlan = Call(new JsonObject
        {
            ["op"] = "plan_compile",
            ["device_index"] = 0,
            ["ops"] = new JsonArray(new JsonObject
            {
                ["op"] = "lora_bypass", ["p"] = patchId, ["key"] = "layer",
                ["x"] = buf1, ["y"] = buf1, ["mid"] = buf1, ["rows"] = 4,
            }),
        });
        Assert.False(crossPatchPlan["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", crossPatchPlan["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        Assert.Equal(buffersBeforeFailedPlans, BufferCount());

        // Same-device plan_compile with the owning store/patch succeeds (ownership is not a blanket rejection).
        JsonObject ownStorePlan = Call(new JsonObject
        {
            ["op"] = "plan_compile",
            ["device_index"] = 1,
            ["ops"] = new JsonArray(new JsonObject
            {
                ["op"] = "convrot_linear", ["st"] = storeId, ["pfx"] = "p",
                ["x"] = buf1, ["y"] = buf1, ["ai8"] = buf1, ["asc"] = buf1, ["g32"] = buf1,
                ["rows"] = 1, ["idim"] = 4, ["odim"] = 4, ["bias"] = true,
            }),
        });
        Assert.True(ownStorePlan["ok"]?.GetValue<bool>());

        // Cross-device dispose of store / patch is rejected; same-device dispose succeeds.
        Assert.False(Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "store", ["id"] = storeId })["ok"]?.GetValue<bool>());
        Assert.False(Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 0, ["kind"] = "patch", ["id"] = patchId })["ok"]?.GetValue<bool>());
        Assert.True(Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 1, ["kind"] = "store", ["id"] = storeId })["ok"]?.GetValue<bool>());
        Assert.True(Call(new JsonObject { ["op"] = "dispose", ["device_index"] = 1, ["kind"] = "patch", ["id"] = patchId })["ok"]?.GetValue<bool>());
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
    public void ComfyCompatProtocolTranslator_ValidatesPortTypesAgainstCatalog_AndDedupesMultiPortDependencies()
    {
        MethodInfo translate = LoadComfyCompatTranslatorWithCatalog();
        var catalog = new Dictionary<string, NodeDescriptor>(StringComparer.Ordinal)
        {
            ["ImageSrc"] = new NodeDescriptor("ImageSrc", 1, true, false, [],
                [new PortDescriptor("image", PortTypes.Image), new PortDescriptor("mask", PortTypes.Mask)]),
            ["ImageSink"] = new NodeDescriptor("ImageSink", 1, true, false,
                [new PortDescriptor("images", PortTypes.Image)], []),
            ["LowerImageSink"] = new NodeDescriptor("LowerImageSink", 1, true, false,
                [new PortDescriptor("images", "image")], []),
            ["LatentSink"] = new NodeDescriptor("LatentSink", 1, true, false,
                [new PortDescriptor("samples", PortTypes.Latent)], []),
            ["WildcardSink"] = new NodeDescriptor("WildcardSink", 1, true, false,
                [new PortDescriptor("anything", "*")], []),
            ["WildcardSrc"] = new NodeDescriptor("WildcardSrc", 1, true, false, [],
                [new PortDescriptor("out", "*")]),
            ["MultiSink"] = new NodeDescriptor("MultiSink", 1, true, false,
                [new PortDescriptor("a", PortTypes.Image), new PortDescriptor("b", PortTypes.Mask)], []),
        };

        // (a) Output port index beyond the source descriptor's output count -> InvalidDataException.
        InvalidDataException badPort = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "ImageSrc", "inputs": {} },
          "2": { "class_type": "ImageSink", "inputs": { "images": ["1", 5] } }
        }
        """), null, catalog]));
        Assert.Contains("exceeds output count", badPort.Message, StringComparison.OrdinalIgnoreCase);

        // (b) Incompatible port types (IMAGE -> LATENT) -> InvalidDataException.
        InvalidDataException mismatch = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "ImageSrc", "inputs": {} },
          "2": { "class_type": "LatentSink", "inputs": { "samples": ["1", 0] } }
        }
        """), null, catalog]));
        Assert.Contains("port type mismatch", mismatch.Message, StringComparison.OrdinalIgnoreCase);

        // (c) Matching types, case-insensitive compare (IMAGE vs image), and '*' wildcard on either side are accepted.
        JsonObject accepted = (JsonObject)translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "ImageSrc", "inputs": {} },
          "2": { "class_type": "ImageSink", "inputs": { "images": ["1", 0] } },
          "3": { "class_type": "LowerImageSink", "inputs": { "images": ["1", 0] } },
          "4": { "class_type": "WildcardSink", "inputs": { "anything": ["1", 1] } },
          "5": { "class_type": "LatentSink", "inputs": { "samples": ["6", 0] } },
          "6": { "class_type": "WildcardSrc", "inputs": {} }
        }
        """), null, catalog])!;
        Assert.True(accepted["topological_order_validated"]?.GetValue<bool>());
        Assert.Equal(6, accepted["nodes"]!.AsArray().Count);
        JsonArray acceptedEdges = accepted["edges"]!.AsArray();
        Assert.Equal(4, acceptedEdges.Count);

        // (d) Self-loop must still be rejected as a dependency cycle.
        InvalidDataException selfLoop = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        { "1": { "class_type": "ImageSrc", "inputs": { "image": ["1", 0] } } }
        """), null, null]));
        Assert.Contains("cycle", selfLoop.Message, StringComparison.OrdinalIgnoreCase);

        // (e) One source feeding two inputs of the same target via two different output ports:
        // the Kahn dependency graph records a single (source -> target) dependency (deduped via seenFrom),
        // while the emitted 'edges' array keeps one link record per input as produced by the translator.
        JsonObject multiPort = (JsonObject)translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "ImageSrc", "inputs": {} },
          "2": { "class_type": "MultiSink", "inputs": { "a": ["1", 0], "b": ["1", 1] } }
        }
        """), null, catalog])!;
        Assert.True(multiPort["topological_order_validated"]?.GetValue<bool>());
        var multiPortOrder = multiPort["nodes"]!.AsArray().Select(n => n!["id"]!.GetValue<string>()).ToArray();
        Assert.Equal(["1", "2"], multiPortOrder);
        JsonArray multiPortEdges = multiPort["edges"]!.AsArray();
        Assert.Equal(2, multiPortEdges.Count);
        Assert.All(multiPortEdges, e =>
        {
            Assert.Equal("1", e!["from_node"]!.GetValue<string>());
            Assert.Equal("2", e!["to_node"]!.GetValue<string>());
        });
        int[] multiPortPorts = multiPortEdges.Select(e => e!["from_port_index"]!.GetValue<int>()).OrderBy(p => p).ToArray();
        Assert.Equal(2, multiPortPorts.Length);
        Assert.Equal(0, multiPortPorts[0]);
        Assert.Equal(1, multiPortPorts[1]);
    }

    [Fact]
    public void ComfyCompatProtocolTranslator_RejectsMalformedLinks_WithInvalidDataException()
    {
        MethodInfo translate = LoadComfyCompatTranslatorWithCatalog();

        // (f) Non-integer port index must surface as InvalidDataException (not InvalidOperationException).
        InvalidDataException nonIntPort = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "A", "inputs": {} },
          "2": { "class_type": "B", "inputs": { "x": ["1", "zero"] } }
        }
        """), null, null]));
        Assert.Contains("port index", nonIntPort.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("'2'", nonIntPort.Message, StringComparison.Ordinal);
        Assert.Contains("'x'", nonIntPort.Message, StringComparison.Ordinal);

        // Fractional port index is not an integer either.
        InvalidDataException fractionalPort = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "A", "inputs": {} },
          "2": { "class_type": "B", "inputs": { "x": ["1", 1.5] } }
        }
        """), null, null]));
        Assert.Contains("port index", fractionalPort.Message, StringComparison.OrdinalIgnoreCase);

        // Non-string link source node id -> InvalidDataException.
        InvalidDataException numericNodeId = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "A", "inputs": {} },
          "2": { "class_type": "B", "inputs": { "x": [1, 0] } }
        }
        """), null, null]));
        Assert.Contains("source node id", numericNodeId.Message, StringComparison.OrdinalIgnoreCase);

        // Malformed link array arity (Count != 2) -> InvalidDataException.
        InvalidDataException wrongArity = ExpectInvalidData(() => translate.Invoke(null, [PromptJson("""
        {
          "1": { "class_type": "A", "inputs": {} },
          "2": { "class_type": "B", "inputs": { "x": ["1"] } }
        }
        """), null, null]));
        Assert.Contains("malformed link array", wrongArity.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void QueryDeviceCaps_ExposesHardwareCapabilities_AndPoolControls()
    {
        // Order-independent native library resolution (filtered single-test runs must not depend on
        // another GPU test having configured the resolver first).
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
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

    private static JsonObject PromptJson(string json) => JsonNode.Parse(json)!.AsObject();

    private static MethodInfo LoadComfyCompatTranslatorWithCatalog()
    {
        string repoRoot = FindRepoRoot();
        string cfg = AppContext.BaseDirectory.Contains("Release", StringComparison.OrdinalIgnoreCase) ? "Release" : "Debug";
        string dll = Path.Combine(repoRoot, "src", "MxEngine.Server.ComfyCompat", "bin", cfg, "net8.0", "MxEngine.Server.ComfyCompat.dll");
        Assembly asm = Assembly.LoadFrom(dll);
        Type translator = asm.GetType("MxEngine.Server.ComfyCompat.ComfyCompatProtocolTranslator", throwOnError: true)!;
        return translator.GetMethod(
            "TranslateComfyPromptDag",
            [typeof(JsonObject), typeof(IReadOnlyDictionary<string, string>), typeof(IReadOnlyDictionary<string, NodeDescriptor>)])!;
    }

    private static InvalidDataException ExpectInvalidData(Action action)
    {
        TargetInvocationException tie = Assert.Throws<TargetInvocationException>(action);
        return Assert.IsType<InvalidDataException>(tie.InnerException);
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
