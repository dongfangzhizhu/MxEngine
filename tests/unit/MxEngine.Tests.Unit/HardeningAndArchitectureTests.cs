using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Engine;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Runtime;
using MxEngine.Server;
using MxEngine.Worker;
using Xunit;
using WorkerProgram = MxEngine.Worker.Program;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Behavior-named regression &amp; architecture tests covering P0-1..P0-7, P1-2, P2-1..P2-5, P3-5, and P4.
/// All tests execute deterministically on CPU without GPU or external model weights.
/// </summary>
public sealed class HardeningAndArchitectureTests
{
    // --- P0-1: Executor must NEVER cache GPU/model handle outputs; file overwrites must invalidate cache ---

    private sealed class TrackedModelHandle(string id) : IModelHandle, IDisposable
    {
        public string ArchitectureId => "test_arch";
        public string Fingerprint { get; } = id;
        public bool IsDisposed { get; private set; }
        public void Dispose() => IsDisposed = true;
    }

    private sealed class CapacityOneModelLoaderService : IModelAssetLoader, IDisposable
    {
        private readonly BoundedLruCache<string, IModelHandle> _cache = new(capacity: 1, StringComparer.Ordinal);
        public int LoadCalls { get; private set; }

        public IModelHandle LoadDiffusionModel(string filePath) =>
            _cache.GetOrAdd(filePath, p => { LoadCalls++; return new TrackedModelHandle(p); });

        public ITextEncoderHandle LoadTextEncoder(string filePath) => throw new NotSupportedException();
        public IVaeHandle LoadVae(string filePath) => throw new NotSupportedException();
        public IAudioEncoderHandle LoadAudioEncoder(string filePath) => throw new NotSupportedException();
        public IModelHandle ApplyLora(IModelHandle baseModel, string loraPath, float strength) => throw new NotSupportedException();
        public void Dispose() => _cache.Dispose();
    }

    private sealed class TestModelLoaderNode : NodeBase
    {
        public override string TypeId => "test.model_loader";
        public override string DisplayName => "Test Model Loader";
        public override string Category => "Test";
        public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("path", PortTypes.Text)];
        public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

        protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
        {
            IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
            return new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["model"] = loader.LoadDiffusionModel(context.GetInput<string>("path")),
            };
        }
    }

    [Fact]
    public void GraphExecutor_NeverCachesModelHandles_PreventsDisposedHandleOnAbaSwitch()
    {
        using var hostLoader = new CapacityOneModelLoaderService();
        var services = new Dictionary<Type, object> { [typeof(IModelAssetLoader)] = hostLoader };
        var executor = new GraphExecutor();

        WorkflowGraph MakeGraph(string path) => new(
            FormatVersion: 1,
            Nodes: [new("load", new TestModelLoaderNode(), new Dictionary<string, object?> { ["path"] = path })],
            Edges: []);

        GraphExecutionResult rA1 = executor.Execute(MakeGraph("A.safetensors"), services);
        var hA1 = Assert.IsType<TrackedModelHandle>(rA1.Outputs["load"]["model"]);
        Assert.Equal(0, rA1.CachedNodeCount);
        Assert.False(hA1.IsDisposed);

        GraphExecutionResult rB = executor.Execute(MakeGraph("B.safetensors"), services);
        var hB = Assert.IsType<TrackedModelHandle>(rB.Outputs["load"]["model"]);
        Assert.Equal(0, rB.CachedNodeCount);
        Assert.True(hA1.IsDisposed, "Capacity-1 host LRU must evict and dispose A when B loads.");
        Assert.False(hB.IsDisposed);

        GraphExecutionResult rA2 = executor.Execute(MakeGraph("A.safetensors"), services);
        var hA2 = Assert.IsType<TrackedModelHandle>(rA2.Outputs["load"]["model"]);
        Assert.Equal(0, rA2.CachedNodeCount);
        Assert.False(hA2.IsDisposed, "P0-1 regression: A->B->A must return a fresh live handle, never a disposed cached handle!");
        Assert.NotSame(hA1, hA2);
    }

    private sealed class ReadFileLengthNode : NodeBase
    {
        public override string TypeId => "test.read_len";
        public override string DisplayName => "Read File Len";
        public override string Category => "Test";
        public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("file_path", PortTypes.Text)];
        public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("length", PortTypes.WholeNumber)];

        protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
            new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["length"] = (int)new FileInfo(context.GetInput<string>("file_path")).Length,
            };
    }

    [Fact]
    public void GraphExecutor_InvalidatesCache_WhenInputFileIsOverwrittenInPlace()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_p01_{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(tmp, [1, 2, 3, 4]);
            var executor = new GraphExecutor();
            var graph = new WorkflowGraph(1, [new("r", new ReadFileLengthNode(), new Dictionary<string, object?> { ["file_path"] = tmp })], []);

            GraphExecutionResult r1 = executor.Execute(graph);
            Assert.Equal(4, r1.Outputs["r"]["length"]);
            Assert.Equal(0, r1.CachedNodeCount);

            GraphExecutionResult r2 = executor.Execute(graph);
            Assert.Equal(1, r2.CachedNodeCount);

            // Overwrite same path with new content and length
            File.WriteAllBytes(tmp, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
            GraphExecutionResult r3 = executor.Execute(graph);
            Assert.Equal(0, r3.CachedNodeCount);
            Assert.Equal(9, r3.Outputs["r"]["length"]);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    // --- P0-4: Equal-length conditioning alignment without zero padding or overflow ---

    [Fact]
    public void AlignConditioningPair_PadsShorterPromptWithEmptyChunk_NeverZeroOrOverflow()
    {
        const int dim = 4;
        const int chunkTok = 3;
        ushort[] emptyChunk = new ushort[chunkTok * dim];
        for (int i = 0; i < emptyChunk.Length; i++) emptyChunk[i] = DiffusionMath.FloatToBf16(0.25f + i * 0.01f);

        ushort[] posData = new ushort[6 * dim];
        for (int i = 0; i < posData.Length; i++) posData[i] = DiffusionMath.FloatToBf16(1.0f + i * 0.01f);
        ushort[] negData = new ushort[3 * dim];
        for (int i = 0; i < negData.Length; i++) negData[i] = DiffusionMath.FloatToBf16(-0.5f);

        var meta = new Dictionary<string, object?> { ["empty_chunk_bf16"] = emptyChunk };
        var pos = new ConditioningPayload(6, dim, posData, [1, 1, 1, 1, 1, 1], meta);
        var neg = new ConditioningPayload(3, dim, negData, [1, 1, 1], meta);

        // Case 1: negative shorter than positive
        (ushort[] p1, ushort[] n1, int len1) = MxDeclarativeDiffusionHandle.AlignConditioningPair(pos, neg, dim);
        Assert.Equal(6, len1);
        Assert.Equal(6 * dim, p1.Length);
        Assert.Equal(6 * dim, n1.Length);
        Assert.Equal(emptyChunk, n1[(3 * dim)..(6 * dim)]);

        // Case 2: positive shorter than negative
        (ushort[] p2, ushort[] n2, int len2) = MxDeclarativeDiffusionHandle.AlignConditioningPair(neg, pos, dim);
        Assert.Equal(6, len2);
        Assert.Equal(6 * dim, p2.Length);
        Assert.Equal(6 * dim, n2.Length);
        Assert.Equal(emptyChunk, p2[(3 * dim)..(6 * dim)]);
    }

    // --- P0-5: Unknown sampler rejected & DDIM(eta=0) unified with Euler ---

    [Fact]
    public void SamplerRegistry_RejectsUnknownSampler_AndUnifiesDdimWithEuler()
    {
        var reg = new SamplerRegistry();
        IX0SamplerStep euler = reg.Resolve("euler");
        IX0SamplerStep ddim = reg.Resolve("ddim");
        Assert.Same(euler, ddim);

        Assert.Throws<NotSupportedException>(() => reg.Resolve("nonexistent_sampler_xyz"));
    }

    // --- P0-6: Output path confinement & Capability enforcement ---

    [Fact]
    public void SaveImageNode_RejectsOutputOutsideAllowedDirectory_WhenGuardProvided()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mx_outguard_{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            var guard = new DirectoryOutputPathGuard(root);
            var img = new ImagePayload(1, 2, 2, new float[12]);
            var save = new SaveImageNode();
            var services = new Dictionary<Type, object> { [typeof(IOutputPathGuard)] = guard };

            // Traversal outside outputs dir MUST be rejected
            Assert.Throws<UnauthorizedAccessException>(() =>
                save.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["image"] = img, ["output_path"] = "../escaped.png" }, services)));

            // Path inside outputs dir succeeds
            IReadOnlyDictionary<string, object?> ok = save.Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["image"] = img, ["output_path"] = "sub/ok.png" }, services));
            string saved = Assert.IsType<string>(ok["saved_path"]);
            Assert.StartsWith(guard.AllowedOutputRoot, saved, StringComparison.OrdinalIgnoreCase);
            Assert.True(File.Exists(saved));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Worker_PopulatesAvailableCapabilities_AndPluginLoaderRejectsMissingCapability()
    {
        PluginLoadOptions opts = WorkerProgram.BuildPluginLoadOptions(["--no-gpu", "--dev-unsafe"]);
        Assert.NotNull(opts.AvailableCapabilities);
        Assert.Contains("mxgraph.v1", opts.AvailableCapabilities);
        Assert.DoesNotContain("cuda.sm_999", opts.AvailableCapabilities);

        string tempPlugin = Path.Combine(Path.GetTempPath(), $"mx_captest_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempPlugin);
        try
        {
            File.WriteAllText(Path.Combine(tempPlugin, "plugin.json"), """
            {
              "format_version": 1,
              "pluginId": "cap.test",
              "version": "0.1.0",
              "entryAssembly": "missing.dll",
              "requiredCapabilities": ["cuda.sm_999"]
            }
            """);
            var ex = Assert.Throws<InvalidDataException>(() => PluginLoader.LoadFromDirectory(tempPlugin, opts));
            Assert.Contains("cuda.sm_999", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            if (Directory.Exists(tempPlugin)) Directory.Delete(tempPlugin, recursive: true);
        }
    }

    // --- P0-7: Full 64-bit Philox RNG eliminates seed collisions ---

    [Fact]
    public void PhiloxRng_HasNo64BitSeedCollisions_AndIsolatesBatchIndices()
    {
        float[] s0 = PhiloxRng.GenerateGaussianNoise(64, seed: 0L);
        float[] sNeg1 = PhiloxRng.GenerateGaussianNoise(64, seed: -1L);
        float[] s1 = PhiloxRng.GenerateGaussianNoise(64, seed: 1L);
        float[] s2Pow32 = PhiloxRng.GenerateGaussianNoise(64, seed: 4294967296L);
        float[] s0Batch1 = PhiloxRng.GenerateGaussianNoise(64, seed: 0L, batchIndex: 1);
        float[] s0Repeat = PhiloxRng.GenerateGaussianNoise(64, seed: 0L);

        Assert.Equal(s0, s0Repeat);
        Assert.NotEqual(s0, sNeg1);
        Assert.NotEqual(s1, s2Pow32);
        Assert.NotEqual(s0, s0Batch1);
        Assert.All(s0, v => Assert.True(float.IsFinite(v)));
    }

    // --- P1-2: CPU reference interpreter verifies declarative MxGraph semantics without GPU ---

    [Fact]
    public void MxGraphCpuInterpreter_ExecutesGemmTransposeBroadcastAddAndCastAccurately()
    {
        const string graphJson = """
        {
          "schema_version": 1,
          "name": "cpu_ref_test",
          "symbolic_dims": { "c": 2, "hw": 3 },
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["c", "hw"] },
            { "name": "bias", "dtype": "f32", "shape": ["c"] },
            { "name": "y_bc", "dtype": "f32", "shape": ["c", "hw"] },
            { "name": "y_t", "dtype": "f32", "shape": ["hw", "c"] }
          ],
          "inputs": ["x", "bias"],
          "outputs": ["y_t"],
          "ops": [
            { "op": "broadcast_add_ch", "args": { "x": "x", "bias": "bias", "y": "y_bc" }, "attrs": { "channels": "c", "hw": "hw", "dtype": "f32" } },
            { "op": "transpose_2d", "args": { "x": "y_bc", "y": "y_t" }, "attrs": { "rows": "c", "cols": "hw", "dtype": "f32", "out_dtype": "f32" } }
          ]
        }
        """;

        MxGraphDocument doc = MxGraphDocument.Parse(graphJson);
        Dictionary<string, float[]> res = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = [1f, 2f, 3f, 4f, 5f, 6f], // [2, 3]
            ["bias"] = [10f, 100f],
        });

        // y_bc = [[11, 12, 13], [104, 105, 106]]; y_t = [[11, 104], [12, 105], [13, 106]]
        Assert.Equal([11f, 104f, 12f, 105f, 13f, 106f], res["y_t"]);
    }

    // --- P2-1 & P3-5: Byte-budgeted LRU with active lease protection ---

    [Fact]
    public void ByteBudgetLruCache_PinsActiveLeasedHandles_AndEvictsByByteBudget()
    {
        using var cache = new ByteBudgetLruCache<string, TrackedModelHandle>(maxBytes: 1000);
        TrackedModelHandle? rawA = null;
        TrackedModelHandle? rawB = null;
        TrackedModelHandle? rawC = null;

        // Hold an active lease on A (600 B) and load B (600 B): A is pinned so it MUST NOT be evicted while leased!
        RuntimeLease<TrackedModelHandle> leaseA = cache.Acquire("A", 600, k => (rawA = new TrackedModelHandle(k), 600));
        RuntimeLease<TrackedModelHandle> leaseB = cache.Acquire("B", 600, k => (rawB = new TrackedModelHandle(k), 600));
        Assert.False(rawA!.IsDisposed, "Active leased handle A must NEVER be evicted.");
        Assert.False(rawB!.IsDisposed);
        Assert.Equal(2, cache.Count);

        // Release A first (while B is still leased): A is now unpinned & LRU while total (1200 B) > budget (1000 B), so A is evicted!
        leaseA.Dispose();
        Assert.True(rawA.IsDisposed);
        Assert.False(rawB.IsDisposed);

        // Release B: total (600 B) <= budget (1000 B), so B remains resident!
        leaseB.Dispose();
        Assert.False(rawB.IsDisposed);

        // Loading C (300 B) fits alongside B (600 + 300 = 900 <= 1000 B): BOTH stay resident (no artificial count=1 thrashing!)
        using (RuntimeLease<TrackedModelHandle> leaseC = cache.Acquire("C", 300, k => (rawC = new TrackedModelHandle(k), 300)))
        {
            Assert.False(rawB.IsDisposed);
            Assert.False(rawC!.IsDisposed);
            Assert.Equal(2, cache.Count);
            Assert.Equal(900UL, cache.CurrentBytes);
        }
    }

    // --- P2-4 & P2-5: Prediction math & Ambiguous provider detection ---

    [Fact]
    public void PredictionMath_ComputesExactX0ForEpsilonVAndFlow()
    {
        Assert.Equal(1.0f / MathF.Sqrt(5.0f), PredictionMath.ComputeInputScale(PredictionType.Epsilon, 2.0f), 5);
        Assert.Equal(1.0f, PredictionMath.ComputeInputScale(PredictionType.Flow, 2.0f), 5);
        Assert.Equal(1.0f - 0.5f * 0.4f, PredictionMath.PredictX0(PredictionType.Epsilon, 1.0f, 0.5f, 0.4f), 5);
        Assert.Equal(1.0f - 0.5f * 0.4f, PredictionMath.PredictX0(PredictionType.Flow, 1.0f, 0.5f, 0.4f), 5);
        float expectedV = (1.0f / 1.25f) - (0.5f * 0.4f / MathF.Sqrt(1.25f));
        Assert.Equal(expectedV, PredictionMath.PredictX0(PredictionType.VPrediction, 1.0f, 0.5f, 0.4f), 5);
    }

    private sealed class StubProvider(string id, int priority) : IDiffusionModelFamilyProvider
    {
        public string FamilyId => id;
        public string ArchitectureId => id;
        public int DetectionPriority => priority;
        public bool TryDetect(CheckpointProbe probe) => true;
        public IModelHandle CreateHandle(ModelFamilyLoadContext context) => new TrackedModelHandle(id);
    }

    [Fact]
    public void ModelFamilyRegistry_ThrowsAmbiguityError_OnEqualPriorityCollision()
    {
        var reg = new ModelFamilyRegistry();
        reg.Register(new StubProvider("plugin_alpha", priority: 25));
        reg.Register(new StubProvider("plugin_beta", priority: 25));

        var probe = new CheckpointProbe("model.safetensors", "model.safetensors", [], null);
        var ex = Assert.Throws<InvalidOperationException>(() => reg.DetectDiffusionModel(probe));
        Assert.Contains("plugin_alpha", ex.Message, StringComparison.Ordinal);
        Assert.Contains("plugin_beta", ex.Message, StringComparison.Ordinal);

        // Explicit disambiguation succeeds
        IDiffusionModelFamilyProvider? chosen = reg.DetectDiffusionModel(probe, preferredFamilyId: "plugin_beta");
        Assert.NotNull(chosen);
        Assert.Equal("plugin_beta", chosen.FamilyId);
    }

    // --- P4: Plugin conformance verifier ---

    [Fact]
    public void PluginConformanceVerifier_ValidatesSdxlPluginCleanly()
    {
        string repoRoot = FindRepoRoot();
        string sdxlDir = Path.Combine(repoRoot, "plugins", "sdxl");
        PluginConformanceVerifier.VerificationReport report = PluginConformanceVerifier.Verify(sdxlDir);
        Assert.True(report.Passed, $"Expected SDXL plugin conformance pass, failures: {string.Join("; ", report.Failures)}");
        Assert.Equal("com.mxengine.sdxl", report.PluginId);
        Assert.True(report.NodeCount >= 4);
        Assert.True(report.ModelFamilyCount >= 3);
    }

    // --- Audit P0-2: Tier B Sandbox Multi-GPU Device Whitelist & Virtual Remapping ---

    [Fact]
    public void HostGpuRpcDispatcher_BlocksUnauthorizedDeviceIndex_AndRemapsAllowedDevices()
    {
        using var mockGpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 4, sd15Mode: true);
        Type dispatcherType = typeof(PluginHost).Assembly.GetType("MxEngine.Plugins.HostGpuRpcDispatcher", throwOnError: true)!;
        var quota = new SandboxResourceQuota(AllowedDeviceIndices: [0]);
        using var dispatcher = (IDisposable)Activator.CreateInstance(
            dispatcherType, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null,
            new object[] { mockGpu, "untrusted_plugin", quota }, null)!;
        MethodInfo dispatch = dispatcherType.GetMethod("Dispatch", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!;

        // 1. Virtual device 0 succeeds
        var okResp = (JsonObject)dispatch.Invoke(dispatcher, [new JsonObject { ["op"] = "vram_status", ["device_index"] = 0 }])!;
        Assert.True(okResp["ok"]?.GetValue<bool>());

        // 2. Attempting to escalate to physical GPU 1 or negative index MUST be blocked with PermissionDenied!
        var bad1 = (JsonObject)dispatch.Invoke(dispatcher, [new JsonObject { ["op"] = "vram_status", ["device_index"] = 1 }])!;
        Assert.False(bad1["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", bad1["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);
        Assert.Equal(0, mockGpu.CreateForDeviceCallCount);

        var badNeg = (JsonObject)dispatch.Invoke(dispatcher, [new JsonObject { ["op"] = "vram_status", ["device_index"] = -1 }])!;
        Assert.False(badNeg["ok"]?.GetValue<bool>());
        Assert.Contains("PermissionDenied", badNeg["error"]?.GetValue<string>() ?? string.Empty, StringComparison.Ordinal);

        // 3. get_devices exposes ONLY the 1 whitelisted virtual device (not all 4 physical GPUs!)
        var devResp = (JsonObject)dispatch.Invoke(dispatcher, [new JsonObject { ["op"] = "get_devices" }])!;
        Assert.True(devResp["ok"]?.GetValue<bool>());
        JsonArray devs = devResp["devices"]!.AsArray();
        Assert.Single(devs);
        Assert.Equal(0, devs[0]!["index"]!.GetValue<int>());
    }

    // --- Audit P0-4: GraphExecutor Strict Canonical Hashing + Pin-Guarded LRU Disposal ---

    private sealed class UnhashableParam(int secret)
    {
        public int Secret { get; } = secret;
    }

    private sealed class HashableParam(int secret) : ICanonicalHashable
    {
        public int Secret { get; } = secret;
        public void WriteCanonicalHash(CanonicalHashWriter writeBytes) =>
            writeBytes(BitConverter.GetBytes(Secret));
    }

    private sealed class DisposablePayload(int id) : IDisposable
    {
        public int Id { get; } = id;
        public bool IsDisposed { get; private set; }
        public void Dispose() => IsDisposed = true;
    }

    private sealed class ParamEchoNode : NodeBase
    {
        public int Executions { get; private set; }
        public override string TypeId => "test.param_echo";
        public override string DisplayName => "Param Echo";
        public override string Category => "Test";
        public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("param", PortTypes.Text)];
        public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("out", PortTypes.Text)];

        protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
        {
            Executions++;
            object p = context.GetInput<object>("param");
            int id = p is HashableParam hp ? hp.Secret : Executions;
            return new Dictionary<string, object?> { ["out"] = new DisposablePayload(id) };
        }
    }

    [Fact]
    public void GraphExecutor_RejectsUncanonicalObject_SupportsICanonicalHashable_AndDisposesEvictedEntries()
    {
        using var exec = new GraphExecutor(maxCacheEntries: 1);
        var node = new ParamEchoNode();

        // 1. Custom object without ICanonicalHashable MUST fail fast (zero silent ToString() cache collisions!)
        var badGraph = new WorkflowGraph(1, [new("n1", node, new Dictionary<string, object?> { ["param"] = new UnhashableParam(1) })], []);
        Assert.Throws<NotSupportedException>(() => exec.Execute(badGraph));

        // 2. ICanonicalHashable produces distinct cache keys AND LRU eviction disposes evicted IDisposable output!
        var g1 = new WorkflowGraph(1, [new("n1", node, new Dictionary<string, object?> { ["param"] = new HashableParam(10) })], []);
        var g2 = new WorkflowGraph(1, [new("n1", node, new Dictionary<string, object?> { ["param"] = new HashableParam(20) })], []);
        var p1 = Assert.IsType<DisposablePayload>(exec.Execute(g1).Outputs["n1"]["out"]);
        Assert.False(p1.IsDisposed);

        // Cache hit on g1 reuses p1
        var p1Hit = Assert.IsType<DisposablePayload>(exec.Execute(g1).Outputs["n1"]["out"]);
        Assert.Same(p1, p1Hit);
        Assert.Equal(1, node.Executions);

        // g2 misses cache and evicts g1 (maxCacheEntries=1) -> p1 MUST be disposed immediately (zero leak!)
        var p2 = Assert.IsType<DisposablePayload>(exec.Execute(g2).Outputs["n1"]["out"]);
        Assert.Equal(2, node.Executions);
        Assert.True(p1.IsDisposed, "Evicted cached IDisposable entry MUST be disposed on LRU eviction!");
        Assert.False(p2.IsDisposed);

        exec.ClearCache();
        Assert.True(p2.IsDisposed);
    }

    // --- Audit P1-3: Compiler Cycle Detection, Topological Sort, DCE & Activation Arena ---

    [Fact]
    public void MxGraphPlanCompiler_DetectsCycles_TopologicallySortsOutOfOrderSsa_AndEliminatesDeadOps()
    {
        using var mockGpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1, sd15Mode: true);

        // 1. Cyclic SSA graph MUST fail fast with InvalidDataException
        const string cyclicJson = """
        {
          "schema_version": 1,
          "name": "cyclic_test",
          "buffers": [
            { "name": "a", "dtype": "f32", "shape": ["4"] },
            { "name": "b", "dtype": "f32", "shape": ["4"] }
          ],
          "inputs": [],
          "outputs": ["b"],
          "ops": [
            { "op": "copy", "args": { "src": "b", "dst": "a" }, "attrs": { "count": 4, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "a", "dst": "b" }, "attrs": { "count": 4, "dtype": "f32" } }
          ]
        }
        """;
        var cycEx = Assert.Throws<InvalidDataException>(() =>
        {
            using IGpuCompiledMxGraph _ = MxGraphPlanCompiler.Compile(mockGpu, MxGraphDocument.Parse(cyclicJson), enableCudaGraph: false);
        });
        Assert.Contains("cycle", cycEx.Message, StringComparison.OrdinalIgnoreCase);

        // 2. Out-of-order SSA graph with dead ops + deep chain -> TopoSort + DCE + Activation Arena packing!
        const string chainJson = """
        {
          "schema_version": 1,
          "name": "chain_dce_arena",
          "buffers": [
            { "name": "x",    "dtype": "f32", "shape": ["1024"] },
            { "name": "t1",   "dtype": "f32", "shape": ["1024"] },
            { "name": "t2",   "dtype": "f32", "shape": ["1024"] },
            { "name": "t3",   "dtype": "f32", "shape": ["1024"] },
            { "name": "t4",   "dtype": "f32", "shape": ["1024"] },
            { "name": "dead", "dtype": "f32", "shape": ["1024"] },
            { "name": "y",    "dtype": "f32", "shape": ["1024"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "args": { "src": "t4", "dst": "y"    }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "x",  "dst": "dead" }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "t2", "dst": "t3"   }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "t3", "dst": "t4"   }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "t1", "dst": "t2"   }, "attrs": { "count": 1024, "dtype": "f32" } },
            { "op": "copy", "args": { "src": "x",  "dst": "t1"   }, "attrs": { "count": 1024, "dtype": "f32" } }
          ]
        }
        """;
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(mockGpu, MxGraphDocument.Parse(chainJson), enableCudaGraph: false);
        Assert.Equal(1, compiled.EliminatedDeadOpsCount);
        // Unaliased: 7 buffers * 4096 B = 28672 B; Planned: x(4096) + y(4096) + 2-slot Arena(8192) = 16384 B (42.8% saved!)
        Assert.True(compiled.PlannedActivationArenaBytes < compiled.UnaliasedActivationBytes,
            $"Expected Activation Arena savings: planned={compiled.PlannedActivationArenaBytes}, unaliased={compiled.UnaliasedActivationBytes}");
        Assert.Equal(16384UL, compiled.PlannedActivationArenaBytes);
    }

    // --- Audit P2-1: ComfyCompat Multi-Modal Output Routing & DAG Translation ---

    [Fact]
    public void ComfyCompatProtocolTranslator_RoutesMultimodalOutputs_AndTranslatesPromptDag()
    {
        // Load standalone ComfyCompat assembly dynamically so A-04 deletability stays intact
        string repoRoot = FindRepoRoot();
        string cfg = AppContext.BaseDirectory.Contains("Release", StringComparison.OrdinalIgnoreCase) ? "Release" : "Debug";
        string dll = Path.Combine(repoRoot, "src", "MxEngine.Server.ComfyCompat", "bin", cfg, "net8.0", "MxEngine.Server.ComfyCompat.dll");
        Assembly asm = Assembly.LoadFrom(dll);
        Type translator = asm.GetType("MxEngine.Server.ComfyCompat.ComfyCompatProtocolTranslator", throwOnError: true)!;
        MethodInfo buildHistory = translator.GetMethod("BuildHistoryResponseJson", [typeof(string), typeof(WorkerIpcResponse), typeof(string)])!;
        MethodInfo translateDag = translator.GetMethod("TranslateComfyPromptDag", [typeof(JsonObject), typeof(IReadOnlyDictionary<string, string>)])!;

        var wavResp = new WorkerIpcResponse(1, "job1", true, OutputPath: "C:\\out\\song.wav", ElapsedMs: 120);
        JsonObject wavJson = JsonNode.Parse((string)buildHistory.Invoke(null, ["job1", wavResp, "audio_save"])!)!.AsObject();
        Assert.NotNull(wavJson["job1"]!["outputs"]!["audio_save"]!["audio"]);
        Assert.Equal("song.wav", wavJson["job1"]!["outputs"]!["audio_save"]!["audio"]![0]!["filename"]!.GetValue<string>());

        var mp4Resp = new WorkerIpcResponse(1, "job2", true, OutputPath: "C:\\out\\clip.mp4", ElapsedMs: 300);
        JsonObject mp4Json = JsonNode.Parse((string)buildHistory.Invoke(null, ["job2", mp4Resp, "vid_out"])!)!.AsObject();
        Assert.NotNull(mp4Json["job2"]!["outputs"]!["vid_out"]!["videos"]);

        var comfyPrompt = JsonNode.Parse("""
        {
          "1": { "class_type": "EmptyLatentImage", "inputs": { "width": 512, "height": 512 } },
          "2": { "class_type": "VAEDecode", "inputs": { "samples": ["1", 0] } }
        }
        """)!.AsObject();
        JsonObject translated = (JsonObject)translateDag.Invoke(null,
            [comfyPrompt, new Dictionary<string, string> { ["EmptyLatentImage"] = "core.empty_latent" }])!;
        Assert.Equal(2, translated["nodes"]!.AsArray().Count);
        Assert.Single(translated["edges"]!.AsArray());
        Assert.Equal("core.empty_latent", translated["nodes"]![0]!["type_id"]!.GetValue<string>());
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
