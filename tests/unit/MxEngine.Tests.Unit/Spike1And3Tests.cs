using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Platform;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// M0 Spike 1 (C# -> C ABI -> cuBLASLt GEMM + CUDA Graph + overhead + zero-alloc)
/// and Spike 3 (safetensors -> pinned staging -> async H2D throughput).
/// </summary>
[Trait("Category", "Gpu")]
public sealed class Spike1And3Tests
{
    private static bool s_resolverConfigured;
    private static readonly object s_resolverLock = new();
    private readonly ITestOutputHelper _output;

    public Spike1And3Tests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static string EnsureNativeLibraryLoaded()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        string? repoRoot = null;
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md")) &&
                Directory.Exists(Path.Combine(dir.FullName, "native")))
            {
                repoRoot = dir.FullName;
                break;
            }
            dir = dir.Parent;
        }

        Assert.NotNull(repoRoot);
        string preset = PlatformServices.IsWindows ? "win-release" : "linux-release";
        string libFile = PlatformServices.GetNativeLibraryFileName("mxengine_native");
        string fullPath = Path.Combine(repoRoot!, "native", "build", preset, libFile);
        Assert.True(File.Exists(fullPath), $"Native library not found at {fullPath}. Build native preset '{preset}' first.");

        lock (s_resolverLock)
        {
            if (!s_resolverConfigured)
            {
                MxNativeMethods.SetNativeLibrarySearchPath(fullPath);
                s_resolverConfigured = true;
            }
        }

        return fullPath;
    }

    [Fact]
    public void Spike1_InteropPlanGemmCudaGraph_MatchesCpuAndZeroAllocHotPath()
    {
        EnsureNativeLibraryLoaded();

        Assert.Equal(MxNativeMethods.ExpectedAbiVersion, MxNativeMethods.GetAbiVersion());

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 512UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            const int M = 64, K = 128, N = 64;
            float[] hostA = new float[M * K];
            float[] hostB = new float[K * N];
            float[] hostC = new float[M * N];
            float[] refC = new float[M * N];

            for (int i = 0; i < hostA.Length; i++) hostA[i] = MathF.Sin(i * 0.011f);
            for (int i = 0; i < hostB.Length; i++) hostB[i] = MathF.Cos(i * 0.019f);
            for (int m = 0; m < M; m++)
            {
                for (int n = 0; n < N; n++)
                {
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) acc += (double)hostA[(m * K) + k] * hostB[(k * N) + n];
                    refC[(m * N) + n] = (float)acc;
                }
            }

            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)(M * K * sizeof(float)), out IntPtr dA));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)(K * N * sizeof(float)), out IntPtr dB));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)(M * N * sizeof(float)), out IntPtr dC));

            try
            {
                Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync<float>(ctx, dA, hostA));
                Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync<float>(ctx, dB, hostB));

                Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan));
                using (plan)
                {
                    MxGemmDesc gd = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        M = M,
                        N = N,
                        K = K,
                        DTypeA = MxDType.F32,
                        DTypeB = MxDType.F32,
                        DTypeC = MxDType.F32,
                        QuantScheme = MxQuantScheme.None,
                        SegmentId = 0,
                        Alpha = 1.0f,
                        Beta = 0.0f,
                        A = dA,
                        B = dB,
                        C = dC,
                    };
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddGemm(plan, in gd));
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanCompile(plan, enableCudaGraph: true));

                    MxPlanInfo pinfo = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    };
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanGetInfo(plan, ref pinfo));
                    Assert.Equal(1u, pinfo.UsingCudaGraph);

                    // Warmup + measure managed->native call overhead & verify 0 allocations on hot path (A-22, C-09)
                    for (int w = 0; w < 5; w++)
                    {
                        Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanRun(plan));
                    }
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));

                    MxMemStats before = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    };
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref before));

                    long managedBytesBefore = GC.GetAllocatedBytesForCurrentThread();
                    const int iters = 200;
                    long t0 = Stopwatch.GetTimestamp();
                    MxStatus lastStatus = MxStatus.Ok;
                    for (int i = 0; i < iters; i++)
                    {
                        lastStatus = MxNativeMethods.PlanRun(plan);
                        if (lastStatus != MxStatus.Ok) break;
                    }
                    MxStatus syncStatus = MxNativeMethods.ContextSync(ctx);
                    long t1 = Stopwatch.GetTimestamp();
                    long managedBytesAfter = GC.GetAllocatedBytesForCurrentThread();

                    Assert.Equal(MxStatus.Ok, lastStatus);
                    Assert.Equal(MxStatus.Ok, syncStatus);
                    double elapsedUs = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;

                    MxMemStats after = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    };
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextMemStats(ctx, ref after));

                    Assert.Equal(before.TotalAllocCalls, after.TotalAllocCalls);
                    Assert.Equal(0L, managedBytesAfter - managedBytesBefore);

                    Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync<float>(ctx, hostC, dC));
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));

                    float maxAbsErr = 0f;
                    double errSq = 0.0;
                    double refSq = 0.0;
                    for (int i = 0; i < hostC.Length; i++)
                    {
                        float diff = MathF.Abs(hostC[i] - refC[i]);
                        if (diff > maxAbsErr) maxAbsErr = diff;
                        errSq += (double)diff * diff;
                        refSq += (double)refC[i] * refC[i];
                    }
                    float relL2Err = (float)Math.Sqrt(errSq / (refSq > 0.0 ? refSq : 1.0));

                    double usPerRun = elapsedUs / iters;
                    _output.WriteLine($"Spike 1: CUDA Graph={pinfo.UsingCudaGraph}, {usPerRun:F2} us/run, rel_l2_err={relL2Err:E3}, max_abs_err={maxAbsErr:E3}, managed_alloc=0 B");
                    Assert.True(relL2Err <= 1e-5f, $"GEMM rel_l2_err {relL2Err} > 1e-5");
                }
            }
            finally
            {
                _ = MxNativeMethods.BufFree(ctx, dC);
                _ = MxNativeMethods.BufFree(ctx, dB);
                _ = MxNativeMethods.BufFree(ctx, dA);
            }
        }
    }

    [Fact]
    public void Spike3_PinnedStagingStreamUpload_MeasuresH2DThroughput()
    {
        EnsureNativeLibraryLoaded();

        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 512UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            const ulong totalBytes = 64UL * 1024UL * 1024UL; // 64 MiB chunked upload test
            const ulong chunkBytes = 16UL * 1024UL * 1024UL;

            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, totalBytes, out IntPtr dWeight));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufAlloc(ctx, MxMemPool.PinnedStaging, chunkBytes, out IntPtr pStaging));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.BufHostPtr(pStaging, out IntPtr hostPtr));

            try
            {
                Stopwatch sw = Stopwatch.StartNew();
                for (ulong off = 0; off < totalBytes; off += chunkBytes)
                {
                    Assert.Equal(MxStatus.Ok, MxNativeMethods.BufCopyH2DAsync(ctx, dWeight, hostPtr, chunkBytes, off));
                }
                Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
                sw.Stop();

                double gbPerSec = (totalBytes / (1024.0 * 1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds;
                _output.WriteLine($"Spike 3: Pinned H2D 64 MiB in {sw.Elapsed.TotalMilliseconds:F2} ms ({gbPerSec:F2} GiB/s)");
                Assert.True(gbPerSec > 0.5, $"Unexpectedly slow H2D throughput: {gbPerSec:F2} GiB/s");
            }
            finally
            {
                _ = MxNativeMethods.BufFree(ctx, pStaging);
                _ = MxNativeMethods.BufFree(ctx, dWeight);
            }
        }
    }
}
