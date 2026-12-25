using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Physical RTX 4090 GPU tests validating P0-2 native buffer bounds enforcement, P3-2 native tiled transpose
/// and channel broadcast kernels (numerical parity vs CPU interpreter + speedup over identity GEMM),
/// and P3-6 single-arena double-buffered async weight loading throughput.
/// </summary>
[Trait("Category", "Gpu")]
public sealed class GpuPrimitiveOpsAndBoundsTests
{
    private readonly ITestOutputHelper _output;

    public GpuPrimitiveOpsAndBoundsTests(ITestOutputHelper output) => _output = output;

    private static MxContextHandle CreateGpuContext()
    {
        string repoRoot = FindRepoRoot();
        string dll = Path.Combine(repoRoot, "native", "build", "win-release", "mxengine_native.dll");
        if (File.Exists(dll)) MxNativeMethods.SetNativeLibrarySearchPath(dll);
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 0,
        };
        MxStatus st = MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx);
        Assert.Equal(MxStatus.Ok, st);
        return ctx;
    }

    [Fact]
    public void NativePlanBuilder_RejectsOutOfBoundsResidualGemmAndPrimitiveOps()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        // Allocate tiny 16-byte buffers (4 floats) — note physical alloc is 256B aligned, but requested_bytes is 16B!
        using IGpuBuffer smallA = gpu.Alloc(GpuMemoryPool.Activation, 16);
        using IGpuBuffer smallB = gpu.Alloc(GpuMemoryPool.Activation, 16);
        using IGpuBuffer smallOut = gpu.Alloc(GpuMemoryPool.Activation, 16);

        // P0-2: Out-of-bounds AddResidual (count=10 floats > 4 floats requested) MUST fail at plan-build time!
        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            Assert.Throws<InvalidOperationException>(() =>
                pb.AddResidual(smallA, smallB, smallOut, count: 10, dtype: GpuDType.F32));
        }

        // P0-2: Out-of-bounds AddGemm (m=4, n=4, k=4 -> 16 floats > 4 floats) MUST fail at plan-build time!
        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            Assert.Throws<InvalidOperationException>(() =>
                pb.AddGemm(smallA, smallB, smallOut, m: 4, n: 4, k: 4, GpuDType.F32, GpuDType.F32, GpuDType.F32));
        }

        // P0-2: Out-of-bounds mx.primitive.transpose_2d (4x4 > 4 floats) MUST fail at plan-build time!
        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            byte[] args = new byte[16];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(args.AsSpan(0, 4), 4);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(args.AsSpan(4, 4), 4);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(args.AsSpan(8, 4), (int)GpuDType.F32);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(args.AsSpan(12, 4), (int)GpuDType.F32);
            Assert.Throws<InvalidOperationException>(() =>
                pb.AddCustomOp("mx.primitive.transpose_2d", [smallA, smallOut], args));
        }

        _output.WriteLine("[P0-2] Out-of-bounds AddResidual, AddGemm, and mx.primitive.transpose_2d all cleanly rejected at plan-build time.");
    }

    [Fact]
    public void GpuPrimitiveTransposeBroadcastCast_MatchCpuInterpreterExactly_AndMeasureSpeedup()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        // 1. Numerical parity against MxGraphCpuInterpreter (non-power-of-two odd dimensions!)
        const int c = 37;
        const int hw = 73;
        const string graphJson = """
        {
          "schema_version": 1,
          "name": "gpu_vs_cpu_primitive_parity",
          "symbolic_dims": { "c": 37, "hw": 73 },
          "buffers": [
            { "name": "x",      "dtype": "f32",  "shape": ["c", "hw"] },
            { "name": "bias",   "dtype": "f32",  "shape": ["c"] },
            { "name": "y_bc",   "dtype": "f32",  "shape": ["c", "hw"] },
            { "name": "y_t_bf", "dtype": "bf16", "shape": ["hw", "c"] },
            { "name": "y_out",  "dtype": "f32",  "shape": ["c", "hw"] }
          ],
          "inputs": ["x", "bias"],
          "outputs": ["y_out"],
          "ops": [
            { "op": "broadcast_add_ch", "segment": "0", "args": { "x": "x", "bias": "bias", "y": "y_bc" }, "attrs": { "channels": "c", "hw": "hw", "dtype": "f32" } },
            { "op": "transpose_2d",     "segment": "0", "args": { "x": "y_bc", "y": "y_t_bf" }, "attrs": { "rows": "c", "cols": "hw", "dtype": "f32", "out_dtype": "bf16" } },
            { "op": "transpose_2d",     "segment": "0", "args": { "x": "y_t_bf", "y": "y_out" }, "attrs": { "rows": "hw", "cols": "c", "dtype": "bf16", "out_dtype": "f32" } }
          ]
        }
        """;

        MxGraphDocument doc = MxGraphDocument.Parse(graphJson);
        float[] xHost = PhiloxRng.GenerateGaussianNoise(c * hw, seed: 2026);
        float[] biasHost = PhiloxRng.GenerateGaussianNoise(c, seed: 2027);

        Dictionary<string, float[]> cpuRef = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = xHost,
            ["bias"] = biasHost,
        });

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
        Assert.Equal(1, compiled.StageCount); // Entire chain compiled into ONE single CUDA Graph!
        gpu.CopyH2D<float>(compiled.GetBuffer("x"), xHost);
        gpu.CopyH2D<float>(compiled.GetBuffer("bias"), biasHost);
        compiled.Run();
        float[] gpuOut = new float[c * hw];
        gpu.CopyD2H<float>(gpuOut, compiled.GetBuffer("y_out"));

        float maxAbsErr = 0f;
        for (int i = 0; i < gpuOut.Length; i++)
        {
            maxAbsErr = MathF.Max(maxAbsErr, MathF.Abs(gpuOut[i] - cpuRef["y_out"][i]));
        }
        Assert.True(maxAbsErr <= 1e-5f, $"GPU vs CPU parity failed: maxAbsErr={maxAbsErr}");

        // 2. Performance comparison on SD1.5/SDXL hotspot shape: [1280, 1024] tiled transpose vs legacy identity GEMM
        const int benchC = 1280;
        const int benchHw = 1024;
        using IGpuBuffer dIn = gpu.Alloc(GpuMemoryPool.Activation, (ulong)benchC * benchHw * sizeof(float));
        using IGpuBuffer dOut = gpu.Alloc(GpuMemoryPool.Activation, (ulong)benchC * benchHw * sizeof(float));
        using IGpuBuffer dEye = gpu.Alloc(GpuMemoryPool.Activation, (ulong)benchC * benchC * sizeof(float));

        using IGpuPlanBuilder pbFast = gpu.CreatePlanBuilder();
        Span<byte> tArgs = stackalloc byte[16];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(tArgs[0..4], benchC);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(tArgs[4..8], benchHw);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(tArgs[8..12], (int)GpuDType.F32);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(tArgs[12..16], (int)GpuDType.F32);
        pbFast.AddCustomOp("mx.primitive.transpose_2d", [dIn, dOut], tArgs);
        using IGpuPlan fastPlan = pbFast.Compile(enableCudaGraph: true);

        using IGpuPlanBuilder pbGemm = gpu.CreatePlanBuilder();
        pbGemm.AddGemm(dIn, dEye, dOut, benchHw, benchC, benchC, GpuDType.F32, GpuDType.F32, GpuDType.F32, transA: true, transB: false);
        using IGpuPlan gemmPlan = pbGemm.Compile(enableCudaGraph: true);

        for (int i = 0; i < 5; i++) { fastPlan.Run(); gemmPlan.Run(); }
        gpu.Sync();

        const int iters = 100;
        var swFast = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) fastPlan.Run();
        gpu.Sync();
        swFast.Stop();

        var swGemm = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) gemmPlan.Run();
        gpu.Sync();
        swGemm.Stop();

        double fastMs = swFast.Elapsed.TotalMilliseconds / iters;
        double gemmMs = swGemm.Elapsed.TotalMilliseconds / iters;
        double speedup = gemmMs / Math.Max(fastMs, 1e-6);
        _output.WriteLine($"[P3-2] Parity maxAbsErr={maxAbsErr:E2} | [1280x1024] Tiled Transpose={fastMs:F4} ms vs Identity-GEMM={gemmMs:F4} ms ({speedup:F1}x speedup)");
        Assert.True(fastMs < gemmMs, $"Expected tiled transpose ({fastMs:F4} ms) to beat identity GEMM ({gemmMs:F4} ms).");
    }

    [Fact]
    public void ResidentWeightStore_UsesSingleContiguousArena_AndHighThroughputAsyncRingH2D()
    {
        using MxContextHandle ctx = CreateGpuContext();
        string tmpFile = Path.Combine(Path.GetTempPath(), $"mx_arena_weights_{Guid.NewGuid():N}.safetensors");
        try
        {
            // Write a synthetic 64 MiB multi-tensor safetensors checkpoint (64 tensors x 1 MiB)
            const int tensorCount = 64;
            const int elemsPerTensor = 262144; // 1 MiB of F32
            WriteSyntheticSafeTensors(tmpFile, tensorCount, elemsPerTensor);

            var sw = Stopwatch.StartNew();
            using ResidentWeightStore store = ResidentWeightStore.LoadFromSafeTensors(ctx, tmpFile);
            sw.Stop();

            Assert.Equal(1, store.PhysicalAllocationCount);
            Assert.Equal((ulong)tensorCount * elemsPerTensor * sizeof(float), store.TotalUploadedBytes);

            // Verify first & last tensor contents survived the arena slice + async ring H2D upload intact
            float[] checkFirst = new float[16];
            float[] checkLast = new float[16];
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync<float>(ctx, checkFirst, store.GetRequiredWeight("layer.0.weight")));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync<float>(ctx, checkLast, store.GetRequiredWeight($"layer.{tensorCount - 1}.weight")));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
            Assert.Equal(1.0f, checkFirst[0], 5);
            Assert.Equal((float)tensorCount, checkLast[0], 5);

            double gbPerSec = (store.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0)) / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
            _output.WriteLine($"[P3-6] Single-arena async ring load: {store.TotalUploadedBytes / (1024.0 * 1024.0):F1} MiB in {sw.Elapsed.TotalMilliseconds:F2} ms ({gbPerSec:F2} GB/s), physicalAllocs={store.PhysicalAllocationCount}");
        }
        finally
        {
            if (File.Exists(tmpFile)) File.Delete(tmpFile);
        }
    }

    [Fact]
    public void NativeAllocator_RefcountedSlicesPreventUaf_AndConcurrentAllocsRespectBudgetWithZeroToctou()
    {
        // 1. P0-3 GPU UAF prevention: free parent buffer BEFORE using child slice -> storage stays alive until slice frees!
        using (MxContextHandle ctx = CreateGpuContext())
        {
            const ulong totalBytes = 4096UL;
            const ulong sliceOff = 1024UL;
            const ulong sliceBytes = 1024UL;
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, totalBytes, out IntPtr parent));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufSlice(ctx, parent, sliceOff, sliceBytes, out IntPtr slice));

            float[] pattern = Enumerable.Range(1, 256).Select(static i => i * 1.5f).ToArray();
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync<float>(ctx, slice, pattern));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));

            // Free parent BEFORE reading/writing slice — MUST NOT free backing GPU storage!
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufFree(ctx, parent));

            float[] readBack = new float[256];
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync<float>(ctx, readBack, slice));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
            Assert.Equal(pattern, readBack);

            // Freeing the last child slice finally releases the backing GPU storage cleanly!
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufFree(ctx, slice));
            var stats = new MxMemStats
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref stats));
            Assert.Equal(0UL, stats.ActivationCurrentBytes);
        }

        // 2. P0-3 Zero-TOCTOU Reservation-First Accounting under 8-thread concurrent allocation pressure!
        const ulong budgetBytes = 4UL * 1024UL * 1024UL; // 4 MiB strict budget
        const ulong chunkBytes = 1UL * 1024UL * 1024UL;  // 1 MiB per alloc -> at most 4 can ever succeed simultaneously!
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = budgetBytes,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle tightCtx));
        using (tightCtx)
        {
            var allocated = new System.Collections.Concurrent.ConcurrentBag<IntPtr>();
            Parallel.For(0, 16, _ =>
            {
                if (MxNativeMethods.BufAlloc(tightCtx, MxMemPool.Activation, chunkBytes, out IntPtr b) == MxStatus.Ok)
                {
                    allocated.Add(b);
                }
            });

            var st = new MxMemStats
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(tightCtx, ref st));
            Assert.True(allocated.Count <= 4, $"TOCTOU budget breach: {allocated.Count} x 1 MiB succeeded under 4 MiB budget!");
            Assert.True(st.ActivationPeakBytes <= budgetBytes, $"Peak bytes {st.ActivationPeakBytes} exceeded strict budget {budgetBytes}!");
            foreach (IntPtr b in allocated) Assert.Equal(MxStatus.Ok, MxNativeMethods.BufFree(tightCtx, b));
            _output.WriteLine($"[P0-3] Refcounted slice survived parent free (0 UAF) | 16-thread race capped at {allocated.Count}/4 MiB (peak={st.ActivationPeakBytes / (1024 * 1024)} MiB, 0 TOCTOU)");
        }
    }

    [Fact]
    public void MxGraphPlanCompiler_StaticLivenessActivationArena_AndMultiSegmentCudaGraph_MatchCpuReferenceOnGpu()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        // Out-of-order 6-step chain across 3 distinct CUDA Graph segments (A-27) + 1 dead op (DCE) + Static Liveness Arena!
        const string graphJson = """
        {
          "schema_version": 1,
          "name": "gpu_arena_multiseg_test",
          "symbolic_dims": { "n": 2048 },
          "buffers": [
            { "name": "x",    "dtype": "f32", "shape": ["n"] },
            { "name": "b1",   "dtype": "f32", "shape": ["n"] },
            { "name": "b2",   "dtype": "f32", "shape": ["n"] },
            { "name": "b3",   "dtype": "f32", "shape": ["n"] },
            { "name": "b4",   "dtype": "f32", "shape": ["n"] },
            { "name": "dead", "dtype": "f32", "shape": ["n"] },
            { "name": "y",    "dtype": "f32", "shape": ["n"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "copy", "segment": "2", "args": { "src": "b4", "dst": "y"    }, "attrs": { "count": "n", "dtype": "f32" } },
            { "op": "copy", "segment": "0", "args": { "src": "x",  "dst": "dead" }, "attrs": { "count": "n", "dtype": "f32" } },
            { "op": "copy", "segment": "1", "args": { "src": "b2", "dst": "b3"   }, "attrs": { "count": "n", "dtype": "f32" } },
            { "op": "copy", "segment": "1", "args": { "src": "b3", "dst": "b4"   }, "attrs": { "count": "n", "dtype": "f32" } },
            { "op": "copy", "segment": "0", "args": { "src": "b1", "dst": "b2"   }, "attrs": { "count": "n", "dtype": "f32" } },
            { "op": "copy", "segment": "0", "args": { "src": "x",  "dst": "b1"   }, "attrs": { "count": "n", "dtype": "f32" } }
          ]
        }
        """;

        MxGraphDocument doc = MxGraphDocument.Parse(graphJson);
        float[] xHost = PhiloxRng.GenerateGaussianNoise(2048, seed: 9001);
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);

        Assert.True(compiled.UsingCudaGraph, "Expected all 3 segments to capture into per-segment CUDA Graphs (A-27)!");
        Assert.Equal(1, compiled.EliminatedDeadOpsCount);
        Assert.True(compiled.PlannedActivationArenaBytes <= (compiled.UnaliasedActivationBytes * 60UL) / 100UL,
            $"Expected >=40% Activation Arena savings: planned={compiled.PlannedActivationArenaBytes}, unaliased={compiled.UnaliasedActivationBytes}");

        gpu.CopyH2D<float>(compiled.GetBuffer("x"), xHost);
        compiled.Run();
        float[] yOut = new float[2048];
        gpu.CopyD2H<float>(yOut, compiled.GetBuffer("y"));
        Assert.Equal(xHost, yOut);

        double pctSaved = 100.0 * (1.0 - (double)compiled.PlannedActivationArenaBytes / compiled.UnaliasedActivationBytes);
        _output.WriteLine($"[P1-3 + A-27] TopoSort+DCE({compiled.EliminatedDeadOpsCount} dead) + Arena saved {pctSaved:F1}% VRAM ({compiled.UnaliasedActivationBytes} -> {compiled.PlannedActivationArenaBytes} B) + 3-segment CUDA Graph bit-exact!");
    }

    [Fact]
    public void GpuInGraphTimeEmbeddingPrimitives_SincosEmbeddingAndQuickGelu_MatchCpuReference()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        // Audit P0-1: in-graph Diffusers sinusoidal embedding (timestep dim=320 + ADM time_ids 6x256, cos-first)
        // and in-graph CLIP QuickGELU must match the CPU reference interpreter bit-for-bit in FP32.
        const string graphJson = """
        {
          "schema_version": 1,
          "name": "gpu_in_graph_time_embedding_primitives",
          "symbolic_dims": { "time_dim": 320, "time_ids_count": 6, "time_ids_dim": 256, "time_ids_emb": 1536, "gelu_n": 2048 },
          "buffers": [
            { "name": "ts",        "dtype": "f32", "shape": ["1"] },
            { "name": "emb_t",     "dtype": "f32", "shape": ["time_dim"] },
            { "name": "ids",       "dtype": "f32", "shape": ["time_ids_count"] },
            { "name": "emb_ids",   "dtype": "f32", "shape": ["time_ids_emb"] },
            { "name": "gelu_in",   "dtype": "f32", "shape": ["gelu_n"] },
            { "name": "gelu_out",  "dtype": "f32", "shape": ["gelu_n"] }
          ],
          "inputs": ["ts", "ids", "gelu_in"],
          "outputs": ["emb_t", "emb_ids", "gelu_out"],
          "ops": [
            { "op": "sincos_embedding", "segment": "0", "args": { "x": "ts",  "y": "emb_t" },   "attrs": { "count": 1, "dim": "time_dim",     "dtype": "f32", "flip_sin_to_cos": true } },
            { "op": "sincos_embedding", "segment": "1", "args": { "x": "ids", "y": "emb_ids" }, "attrs": { "count": 6, "dim": "time_ids_dim", "dtype": "f32", "flip_sin_to_cos": true } },
            { "op": "quick_gelu",       "segment": "2", "args": { "x": "gelu_in", "y": "gelu_out" }, "attrs": { "count": "gelu_n", "dtype": "f32" } }
          ]
        }
        """;

        MxGraphDocument doc = MxGraphDocument.Parse(graphJson);
        float[] tsHost = [981.5f];
        float[] idsHost = [1024f, 1024f, 0f, 0f, 1024f, 1024f];
        float[] geluHost = PhiloxRng.GenerateGaussianNoise(2048, seed: 4242);

        Dictionary<string, float[]> cpuRef = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["ts"] = tsHost,
            ["ids"] = idsHost,
            ["gelu_in"] = geluHost,
        });

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
        gpu.CopyH2D<float>(compiled.GetBuffer("ts"), tsHost);
        gpu.CopyH2D<float>(compiled.GetBuffer("ids"), idsHost);
        gpu.CopyH2D<float>(compiled.GetBuffer("gelu_in"), geluHost);
        compiled.Run();

        float[] embT = new float[320];
        float[] embIds = new float[6 * 256];
        float[] geluOut = new float[2048];
        gpu.CopyD2H<float>(embT, compiled.GetBuffer("emb_t"));
        gpu.CopyD2H<float>(embIds, compiled.GetBuffer("emb_ids"));
        gpu.CopyD2H<float>(geluOut, compiled.GetBuffer("gelu_out"));

        double logMax = Math.Log(10000.0);
        float maxErr = 0f;
        for (int i = 0; i < 160; i++)
        {
            double ang = tsHost[0] * Math.Exp(-logMax * i / 160.0);
            maxErr = MathF.Max(maxErr, MathF.Abs(embT[i] - (float)Math.Cos(ang)));
            maxErr = MathF.Max(maxErr, MathF.Abs(embT[160 + i] - (float)Math.Sin(ang)));
            maxErr = MathF.Max(maxErr, MathF.Abs(embT[i] - cpuRef["emb_t"][i]));
        }
        for (int ti = 0; ti < 6; ti++)
        {
            for (int i = 0; i < 128; i++)
            {
                double ang = idsHost[ti] * Math.Exp(-logMax * i / 128.0);
                int off = ti * 256;
                maxErr = MathF.Max(maxErr, MathF.Abs(embIds[off + i] - (float)Math.Cos(ang)));
                maxErr = MathF.Max(maxErr, MathF.Abs(embIds[off + 128 + i] - (float)Math.Sin(ang)));
                maxErr = MathF.Max(maxErr, MathF.Abs(embIds[off + i] - cpuRef["emb_ids"][off + i]));
            }
        }
        for (int i = 0; i < 2048; i++)
        {
            float expected = geluHost[i] / (1.0f + MathF.Exp(-1.702f * geluHost[i]));
            maxErr = MathF.Max(maxErr, MathF.Abs(geluOut[i] - expected));
        }
        Assert.True(maxErr <= 1e-5f, $"GPU vs CPU timestep/QuickGELU primitive parity failed: maxErr={maxErr}");

        // QuickGELU BF16 path (OpenCLIP CLIP-L MLP activation dtype).
        const string geluBf16Json = """
        {
          "schema_version": 1,
          "name": "gpu_quick_gelu_bf16",
          "symbolic_dims": { "n": 512 },
          "buffers": [
            { "name": "x", "dtype": "bf16", "shape": ["n"] },
            { "name": "y", "dtype": "bf16", "shape": ["n"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            { "op": "quick_gelu", "segment": "0", "args": { "x": "x", "y": "y" }, "attrs": { "count": "n", "dtype": "bf16" } }
          ]
        }
        """;
        MxGraphDocument bfDoc = MxGraphDocument.Parse(geluBf16Json);
        ushort[] xBf = new ushort[512];
        float[] xF = PhiloxRng.GenerateGaussianNoise(512, seed: 4343);
        for (int i = 0; i < 512; i++) xBf[i] = DiffusionMath.FloatToBf16(xF[i]);
        using IGpuCompiledMxGraph bfCompiled = MxGraphPlanCompiler.Compile(gpu, bfDoc, enableCudaGraph: true);
        gpu.CopyH2D<ushort>(bfCompiled.GetBuffer("x"), xBf);
        bfCompiled.Run();
        ushort[] yBf = new ushort[512];
        gpu.CopyD2H<ushort>(yBf, bfCompiled.GetBuffer("y"));
        float bfErr = 0f;
        for (int i = 0; i < 512; i++)
        {
            float v = DiffusionMath.Bf16ToFloat(xBf[i]);
            float expected = DiffusionMath.Bf16ToFloat(DiffusionMath.FloatToBf16(v / (1.0f + MathF.Exp(-1.702f * v))));
            bfErr = MathF.Max(bfErr, MathF.Abs(DiffusionMath.Bf16ToFloat(yBf[i]) - expected));
        }
        Assert.True(bfErr <= 1e-4f, $"QuickGELU BF16 parity failed: maxErr={bfErr}");
        _output.WriteLine($"[P0-1] In-graph sincos_embedding + quick_gelu GPU/CPU parity maxErr={maxErr:E2}, bf16 maxErr={bfErr:E2}");
    }

    private static void WriteSyntheticSafeTensors(string path, int tensorCount, int elemsPerTensor)
    {
        var header = new Dictionary<string, object>(StringComparer.Ordinal);
        long bytesPerTensor = (long)elemsPerTensor * sizeof(float);
        for (int i = 0; i < tensorCount; i++)
        {
            header[$"layer.{i}.weight"] = new Dictionary<string, object>
            {
                ["dtype"] = "F32",
                ["shape"] = new[] { elemsPerTensor },
                ["data_offsets"] = new[] { i * bytesPerTensor, (i + 1) * bytesPerTensor },
            };
        }
        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(BitConverter.GetBytes((ulong)headerBytes.Length));
        fs.Write(headerBytes);
        byte[] buf = new byte[bytesPerTensor];
        for (int i = 0; i < tensorCount; i++)
        {
            MemoryMarshal.Cast<byte, float>(buf).Fill(i + 1.0f);
            fs.Write(buf);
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
