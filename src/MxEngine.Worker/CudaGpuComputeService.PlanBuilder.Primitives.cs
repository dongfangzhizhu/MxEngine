using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

public sealed partial class CudaGpuComputeService
{
    private sealed partial class CudaGpuPlanBuilder
    {
        // Audit P1-2 (L0 ABI v2): typed built-in tensor primitives routed through the typed
        // mx_plan_add_layout / mx_plan_add_activation / mx_plan_add_binary / mx_plan_add_embedding
        // family entry points (replaces the former stringly-typed "mx.primitive.*" custom ops).

        public void AddTranspose2d(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.Bf16, GpuDType? outDtype = null, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddTranspose2d(
                Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, rows, cols,
                MapDType(dtype), MapDType(outDtype ?? dtype), segmentId), "PlanAddTranspose2d");

        public void AddBroadcastAddCh(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int channels, int hw, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddBroadcastAddCh(
                Plan, Unwrap(x).NativeHandle, Unwrap(bias).NativeHandle, Unwrap(y).NativeHandle,
                channels, hw, MapDType(dtype), segmentId), "PlanAddBroadcastAddCh");

        public void AddCast(IGpuBuffer src, IGpuBuffer dst, long count, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddCast(
                Plan, Unwrap(src).NativeHandle, Unwrap(dst).NativeHandle, count,
                MapDType(inDtype), MapDType(outDtype), segmentId), "PlanAddCast");

        public void AddElemBinaryBc(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rows, int cols, int opCode, int bcMode, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddElemBinaryBc(
                Plan, Unwrap(a).NativeHandle, Unwrap(b).NativeHandle, Unwrap(y).NativeHandle,
                rows, cols, MapDType(dtype), opCode, bcMode, segmentId), "PlanAddElemBinaryBc");

        public void AddCopy(IGpuBuffer src, IGpuBuffer dst, ulong bytes, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddCopy(
                Plan, Unwrap(src).NativeHandle, Unwrap(dst).NativeHandle, bytes, segmentId), "PlanAddCopy");

        public void AddSoftmax(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddSoftmax(
                Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, rows, cols,
                MapDType(dtype), segmentId), "PlanAddSoftmax");

        public void AddPermute(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> perm, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddPermute(
                Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, rank, inShape, perm,
                MapDType(inDtype), MapDType(outDtype), segmentId), "PlanAddPermute");

        public void AddSlice(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> outShape, ReadOnlySpan<int> starts, ReadOnlySpan<int> steps, GpuDType dtype, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddSlice(
                Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, rank, inShape, outShape, starts, steps,
                MapDType(dtype), segmentId), "PlanAddSlice");

        public void AddElemBinaryNd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rank, ReadOnlySpan<int> aShape, ReadOnlySpan<int> bShape, ReadOnlySpan<int> outShape, int opCode, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddElemBinaryNd(
                Plan, Unwrap(a).NativeHandle, Unwrap(b).NativeHandle, Unwrap(y).NativeHandle,
                rank, aShape, bShape, outShape, MapDType(dtype), opCode, segmentId), "PlanAddElemBinaryNd");

        public void AddSincosEmbedding(IGpuBuffer positionsF32, IGpuBuffer outF32, int count, int embeddingDim, bool flipSinToCos = true, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddSincosEmbedding(
                Plan, Unwrap(positionsF32).NativeHandle, Unwrap(outF32).NativeHandle,
                count, embeddingDim, flipSinToCos, segmentId), "PlanAddSincosEmbedding");

        public void AddQuickGelu(IGpuBuffer x, IGpuBuffer y, long count, GpuDType dtype = GpuDType.Bf16, int segmentId = 0) =>
            Check(MxNativeMethods.PlanAddQuickGelu(
                Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, count,
                MapDType(dtype), segmentId), "PlanAddQuickGelu");
    }
}
