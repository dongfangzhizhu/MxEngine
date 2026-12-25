using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P1-2 (L0 C ABI v2, MX_ABI_VERSION 0.10): the typed op-family entry points replace both the
/// legacy per-op exports and the double-track <c>"mx.primitive.*"</c> string custom ops. These gates
/// prove the 11 typed built-in primitives build and execute through the managed PlanBuilder on the
/// real CUDA runtime, and that malformed descriptors / reserved custom-op names are rejected.
/// </summary>
[Trait("Category", "Gpu")]
public sealed class AuditP1AbiV2Tests
{
    private static MxContextHandle CreateGpuContext()
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }

    private static float RoundToBf16AsF32(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }

    [Fact]
    public void TypedBuiltinPrimitives_CompileAndRunOnRealGpu_MatchCpuReference()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        float[] xHost = [0.5f, -1.0f, 2.0f, 1.5f, 0.25f, -0.75f];
        float[] biasHost = [0.5f, -0.25f, 1.0f];
        float[] scalarHost = [2.0f];
        float[] posHost = [0.0f, 1.0f];

        using IGpuBuffer xBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer smBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer trBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer biasBuf = gpu.Alloc(GpuMemoryPool.Activation, 3 * sizeof(float));
        using IGpuBuffer bcBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer scalarBuf = gpu.Alloc(GpuMemoryPool.Activation, sizeof(float));
        using IGpuBuffer ebBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer pmBuf = gpu.Alloc(GpuMemoryPool.Activation, 6 * sizeof(float));
        using IGpuBuffer slBuf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(float));
        using IGpuBuffer cpBuf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(float));
        using IGpuBuffer bf16Buf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(ushort));
        using IGpuBuffer castBackBuf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(float));
        using IGpuBuffer qgBuf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(float));
        using IGpuBuffer ndOutBuf = gpu.Alloc(GpuMemoryPool.Activation, 4 * sizeof(float));
        using IGpuBuffer posBuf = gpu.Alloc(GpuMemoryPool.Activation, 2 * sizeof(float));
        using IGpuBuffer embBuf = gpu.Alloc(GpuMemoryPool.Activation, 8 * sizeof(float));

        gpu.CopyH2D<float>(xBuf, xHost);
        gpu.CopyH2D<float>(biasBuf, biasHost);
        gpu.CopyH2D<float>(scalarBuf, scalarHost);
        gpu.CopyH2D<float>(posBuf, posHost);

        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            pb.AddSoftmax(xBuf, smBuf, rows: 2, cols: 3, GpuDType.F32);
            pb.AddTranspose2d(smBuf, trBuf, rows: 2, cols: 3, GpuDType.F32, GpuDType.F32);
            pb.AddBroadcastAddCh(trBuf, biasBuf, bcBuf, channels: 3, hw: 2, GpuDType.F32);
            pb.AddElemBinaryBc(bcBuf, scalarBuf, ebBuf, rows: 3, cols: 2, opCode: 0, bcMode: 3, GpuDType.F32);
            pb.AddPermute(ebBuf, pmBuf, rank: 2, inShape: [3, 2], perm: [1, 0], GpuDType.F32, GpuDType.F32);
            pb.AddSlice(pmBuf, slBuf, rank: 2, inShape: [2, 3], outShape: [2, 2], starts: [0, 0], steps: [1, 1], GpuDType.F32);
            pb.AddCopy(slBuf, cpBuf, bytes: 4 * sizeof(float));
            pb.AddCast(cpBuf, bf16Buf, count: 4, inDtype: GpuDType.F32, outDtype: GpuDType.Bf16);
            pb.AddCast(bf16Buf, castBackBuf, count: 4, inDtype: GpuDType.Bf16, outDtype: GpuDType.F32);
            pb.AddQuickGelu(cpBuf, qgBuf, count: 4, GpuDType.F32);
            pb.AddElemBinaryNd(qgBuf, castBackBuf, ndOutBuf, rank: 2, aShape: [2, 2], bShape: [2, 2], outShape: [2, 2], opCode: 0, GpuDType.F32);
            pb.AddSincosEmbedding(posBuf, embBuf, count: 2, embeddingDim: 4, flipSinToCos: true);

            using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
            plan.Run();
            gpu.Sync();
        }

        var ndOut = new float[4];
        var castBack = new float[4];
        var emb = new float[8];
        gpu.CopyD2H(ndOut.AsSpan(), ndOutBuf);
        gpu.CopyD2H(castBack.AsSpan(), castBackBuf);
        gpu.CopyD2H(emb.AsSpan(), embBuf);

        // CPU reference chain: softmax[2,3] -> transpose[3,2] -> +bias[c] -> +scalar -> permute[1,0]
        // -> slice[2,2] -> cast f32->bf16->f32, quick_gelu -> elem add.
        var smRef = new float[6];
        for (int r = 0; r < 2; r++)
        {
            float max = float.NegativeInfinity;
            for (int c = 0; c < 3; c++) max = MathF.Max(max, xHost[r * 3 + c]);
            float sum = 0f;
            for (int c = 0; c < 3; c++)
            {
                smRef[r * 3 + c] = MathF.Exp(xHost[r * 3 + c] - max);
                sum += smRef[r * 3 + c];
            }
            for (int c = 0; c < 3; c++) smRef[r * 3 + c] /= sum;
        }

        var ebRef = new float[6];
        for (int c = 0; c < 3; c++)
        {
            for (int hw = 0; hw < 2; hw++)
            {
                ebRef[c * 2 + hw] = smRef[hw * 3 + c] + biasHost[c] + scalarHost[0];
            }
        }

        var pmRef = new float[6];
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                pmRef[j * 3 + i] = ebRef[i * 2 + j];
            }
        }

        var slRef = new float[4];
        for (int r = 0; r < 2; r++)
        {
            for (int c = 0; c < 2; c++)
            {
                slRef[r * 2 + c] = pmRef[r * 3 + c];
            }
        }

        for (int k = 0; k < 4; k++)
        {
            float back = RoundToBf16AsF32(slRef[k]);
            Assert.True(MathF.Abs(back - castBack[k]) <= 1e-6f, $"bf16 cast round-trip mismatch at {k}: gpu={castBack[k]} cpu={back}");
            float qg = slRef[k] / (1.0f + MathF.Exp(-1.702f * slRef[k]));
            float expected = qg + back;
            Assert.True(MathF.Abs(expected - ndOut[k]) <= 1e-5f, $"typed primitive chain mismatch at {k}: gpu={ndOut[k]} cpu={expected}");
        }

        // sincos embedding: finite, and for pos=0 exactly one half is 1.0 (cos) and the other 0.0 (sin).
        for (int k = 0; k < emb.Length; k++)
        {
            Assert.True(float.IsFinite(emb[k]), $"sincos embedding non-finite at {k}");
        }
        int ones = 0, zeros = 0;
        for (int k = 0; k < 4; k++)
        {
            if (MathF.Abs(emb[k] - 1.0f) <= 1e-6f) ones++;
            if (MathF.Abs(emb[k]) <= 1e-6f) zeros++;
        }
        Assert.Equal(2, ones);
        Assert.Equal(2, zeros);
    }

    [Fact]
    public void AbiV2_RejectsMalformedDescriptors_AndReservedCustomOpNamespace()
    {
        using MxContextHandle ctx = CreateGpuContext();
        Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan));
        try
        {
            // 1) The family wrapper preserves the payload's own ABI header: stale 0.9 payloads and
            //    truncated struct_size values must surface as ABI mismatch.
            var staleAbi = new MxGemmDesc { StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(), AbiVersion = 9u };
            Assert.Equal(MxStatus.AbiMismatch, MxNativeMethods.PlanAddGemm(plan, in staleAbi));

            var shortStruct = new MxGemmDesc { StructSize = 4u, AbiVersion = MxNativeMethods.ExpectedAbiVersion };
            Assert.Equal(MxStatus.AbiMismatch, MxNativeMethods.PlanAddGemm(plan, in shortStruct));

            // 2) Typed built-in wrappers reject invalid dtype / dim / rank before compile.
            Assert.Equal(MxStatus.Unsupported, MxNativeMethods.PlanAddQuickGelu(plan, IntPtr.Zero, IntPtr.Zero, 4, MxDType.F16, 0));
            Assert.Equal(MxStatus.InvalidArgument, MxNativeMethods.PlanAddTranspose2d(plan, IntPtr.Zero, IntPtr.Zero, 2, 2, MxDType.F32, MxDType.F32, 0));
            Assert.Equal(MxStatus.InvalidArgument, MxNativeMethods.PlanAddSincosEmbedding(plan, IntPtr.Zero, IntPtr.Zero, 2, 3, true, 0));
            Assert.Equal(MxStatus.InvalidArgument, MxNativeMethods.PlanAddPermute(plan, IntPtr.Zero, IntPtr.Zero, 9, [1], [0], MxDType.F32, MxDType.F32, 0));

            // 3) "mx." is reserved for engine built-ins: they no longer travel through CustomOpRegistry.
            Assert.Equal(MxStatus.InvalidArgument, MxNativeMethods.PlanAddCustomOp(plan, "mx.primitive.transpose_2d", ReadOnlySpan<IntPtr>.Empty));
            Assert.Equal(MxStatus.InvalidArgument, MxNativeMethods.PlanAddCustomOp(plan, "mx.anything", ReadOnlySpan<IntPtr>.Empty));
            Assert.Equal(MxStatus.Unsupported, MxNativeMethods.PlanAddCustomOp(plan, "vendor.unregistered.op", ReadOnlySpan<IntPtr>.Empty));
        }
        finally
        {
            plan.Dispose();
        }
    }

    [Fact]
    public void PlanBuilder_AddCustomOp_RejectsBuiltInPrimitiveNames_EvenForHostScope()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);
        using IGpuPlanBuilder pb = gpu.CreatePlanBuilder(); // host scope has allowNativeOps=true

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() =>
            pb.AddCustomOp("mx.primitive.transpose_2d", []));
        Assert.Contains("InvalidArgument", ex.Message, StringComparison.Ordinal);
    }
}
