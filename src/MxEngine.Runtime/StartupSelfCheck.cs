using System.Runtime.InteropServices;
using System.Text.Json;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Machine-readable startup self-check report (AGENTS.md §10.3, C-20, C-21).
/// </summary>
public sealed record SelfCheckReport(
    int FormatVersion,
    bool Passed,
    int DeviceIndex,
    string DeviceName,
    int ComputeMajor,
    int ComputeMinor,
    int CudaDriverVersion,
    int CudaRuntimeVersion,
    int CublasVersion,
    ulong TotalVramBytes,
    ulong FreeVramBytes,
    uint NativeAbiVersion,
    uint ExpectedAbiVersion,
    bool GemmSelfTestPassed,
    IReadOnlyList<string> Failures)
{
    /// <summary>Serializes this report to indented JSON.</summary>
    public string ToJson() => JsonSerializer.Serialize(this, s_jsonOptions);

    private static readonly JsonSerializerOptions s_jsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
    };
}

/// <summary>
/// Mandatory Worker startup self-check (AGENTS.md §10.3, C-20).
/// Refuses to start (exit code 71) if any check fails.
/// </summary>
public static class StartupSelfCheck
{
    /// <summary>Worker exit code when startup self-check fails (AGENTS.md A-63).</summary>
    public const int ExitCodeSelfCheckFailed = 71;

    /// <summary>Runs all startup self-checks against the specified CUDA device.</summary>
    public static SelfCheckReport Run(
        int deviceIndex = 0,
        int minComputeMajor = 8,
        int minComputeMinor = 9,
        ulong minFreeVramBytes = 4UL * 1024UL * 1024UL * 1024UL)
    {
        var failures = new List<string>();
        uint nativeAbi = MxNativeMethods.GetAbiVersion();
        if (nativeAbi != MxNativeMethods.ExpectedAbiVersion)
        {
            failures.Add($"ABI version mismatch: native=0x{nativeAbi:X}, expected=0x{MxNativeMethods.ExpectedAbiVersion:X}");
        }

        MxDeviceInfo info = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxDeviceInfo>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        MxStatus qStatus = MxNativeMethods.DeviceQuery(deviceIndex, ref info);
        string deviceName = string.Empty;
        if (qStatus != MxStatus.Ok)
        {
            failures.Add($"mx_device_query({deviceIndex}) failed: {qStatus} ({MxNativeMethods.GetLastError()})");
        }
        else
        {
            deviceName = ReadDeviceName(in info);
            if (info.ComputeMajor < minComputeMajor ||
                (info.ComputeMajor == minComputeMajor && info.ComputeMinor < minComputeMinor))
            {
                failures.Add($"Unsupported compute capability sm_{info.ComputeMajor}{info.ComputeMinor}; require >= sm_{minComputeMajor}{minComputeMinor}");
            }

            if (info.FreeVramBytes < minFreeVramBytes)
            {
                failures.Add($"Insufficient free VRAM: {info.FreeVramBytes} < {minFreeVramBytes} bytes");
            }
        }

        bool gemmPassed = false;
        if (failures.Count == 0)
        {
            gemmPassed = RunTinyGemmSelfTest(deviceIndex, failures);
        }

        return new SelfCheckReport(
            FormatVersion: 1,
            Passed: failures.Count == 0 && gemmPassed,
            DeviceIndex: deviceIndex,
            DeviceName: deviceName,
            ComputeMajor: info.ComputeMajor,
            ComputeMinor: info.ComputeMinor,
            CudaDriverVersion: info.CudaDriverVersion,
            CudaRuntimeVersion: info.CudaRuntimeVersion,
            CublasVersion: info.CublasVersion,
            TotalVramBytes: info.TotalVramBytes,
            FreeVramBytes: info.FreeVramBytes,
            NativeAbiVersion: nativeAbi,
            ExpectedAbiVersion: MxNativeMethods.ExpectedAbiVersion,
            GemmSelfTestPassed: gemmPassed,
            Failures: failures);
    }

    private static string ReadDeviceName(in MxDeviceInfo info)
    {
        // Safe copy without unsafe keyword (C-10)
        MxDeviceInfo copy = info;
        byte[] raw = new byte[Marshal.SizeOf<MxDeviceInfo>()];
        IntPtr mem = Marshal.AllocHGlobal(raw.Length);
        try
        {
            Marshal.StructureToPtr(copy, mem, fDeleteOld: false);
            Marshal.Copy(mem, raw, 0, raw.Length);
            int offset = (int)Marshal.OffsetOf<MxDeviceInfo>(nameof(MxDeviceInfo.DeviceName));
            int len = 0;
            while (len < 128 && raw[offset + len] != 0) len++;
            return System.Text.Encoding.UTF8.GetString(raw, offset, len);
        }
        finally
        {
            Marshal.FreeHGlobal(mem);
        }
    }

    private static bool RunTinyGemmSelfTest(int deviceIndex, List<string> failures)
    {
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = deviceIndex,
            VramBudgetBytes = 128UL * 1024UL * 1024UL,
        };
        MxStatus st = MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx);
        if (st != MxStatus.Ok)
        {
            failures.Add($"Self-test context create failed: {st}");
            return false;
        }

        using (ctx)
        {
            const int N = 16;
            float[] a = new float[N * N];
            float[] b = new float[N * N];
            float[] c = new float[N * N];
            for (int i = 0; i < N; i++)
            {
                a[(i * N) + i] = 2.0f;
                b[(i * N) + i] = 3.0f;
            }

            if (MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, N * N * sizeof(float), out IntPtr dA) != MxStatus.Ok ||
                MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, N * N * sizeof(float), out IntPtr dB) != MxStatus.Ok ||
                MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, N * N * sizeof(float), out IntPtr dC) != MxStatus.Ok)
            {
                failures.Add("Self-test buffer allocation failed.");
                return false;
            }

            try
            {
                _ = MxNativeMethods.CopySpanH2DAsync<float>(ctx, dA, a);
                _ = MxNativeMethods.CopySpanH2DAsync<float>(ctx, dB, b);
                if (MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan) != MxStatus.Ok)
                {
                    failures.Add("Self-test plan create failed.");
                    return false;
                }

                using (plan)
                {
                    MxGemmDesc gd = new()
                    {
                        StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                        AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                        M = N,
                        N = N,
                        K = N,
                        DTypeA = MxDType.F32,
                        DTypeB = MxDType.F32,
                        DTypeC = MxDType.F32,
                        Alpha = 1.0f,
                        Beta = 0.0f,
                        A = dA,
                        B = dB,
                        C = dC,
                    };
                    if (MxNativeMethods.PlanAddGemm(plan, in gd) != MxStatus.Ok ||
                        MxNativeMethods.PlanCompile(plan, enableCudaGraph: true) != MxStatus.Ok ||
                        MxNativeMethods.PlanRun(plan) != MxStatus.Ok ||
                        MxNativeMethods.CopySpanD2HAsync<float>(ctx, c, dC) != MxStatus.Ok ||
                        MxNativeMethods.ContextSync(ctx) != MxStatus.Ok)
                    {
                        failures.Add($"Self-test GEMM execution failed: {MxNativeMethods.GetLastError()}");
                        return false;
                    }

                    for (int i = 0; i < N; i++)
                    {
                        for (int j = 0; j < N; j++)
                        {
                            float expected = i == j ? 6.0f : 0.0f;
                            if (MathF.Abs(c[(i * N) + j] - expected) > 1e-4f)
                            {
                                failures.Add($"Self-test GEMM mismatch at ({i},{j}): got {c[(i * N) + j]}, expected {expected}");
                                return false;
                            }
                        }
                    }

                    return true;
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
}
