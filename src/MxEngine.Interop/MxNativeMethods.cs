using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>
/// L0 native status codes matching <c>mx_status</c> in <c>mx_abi.h</c> (AGENTS.md A-07, A-09).
/// </summary>
public enum MxStatus : int
{
    /// <summary>Operation succeeded.</summary>
    Ok = 0,
    /// <summary>Invalid argument or shape mismatch.</summary>
    InvalidArgument = 1,
    /// <summary>Unsupported dtype, architecture, or shape.</summary>
    Unsupported = 2,
    /// <summary>Insufficient VRAM or host memory budget.</summary>
    ResourceExhausted = 3,
    /// <summary>Corrupted weight file or hash mismatch.</summary>
    DataCorrupt = 4,
    /// <summary>Recoverable CUDA runtime error.</summary>
    CudaRecoverable = 5,
    /// <summary>Unrecoverable sticky CUDA error; worker must exit with code 70.</summary>
    CudaSticky = 6,
    /// <summary>Internal invariant violation.</summary>
    InternalBug = 7,
    /// <summary>C ABI struct size or version mismatch.</summary>
    AbiMismatch = 8,
}

/// <summary>
/// Tensor element dtype matching <c>mx_dtype</c> in <c>mx_abi.h</c> (AGENTS.md A-13).
/// </summary>
public enum MxDType : int
{
    /// <summary>Unknown or uninitialized dtype.</summary>
    Unknown = 0,
    /// <summary>32-bit IEEE 754 floating point.</summary>
    F32 = 1,
    /// <summary>16-bit IEEE 754 floating point.</summary>
    F16 = 2,
    /// <summary>16-bit brain floating point.</summary>
    BF16 = 3,
    /// <summary>Signed 8-bit integer.</summary>
    I8 = 4,
    /// <summary>Unsigned 8-bit integer.</summary>
    U8 = 5,
    /// <summary>Signed 32-bit integer.</summary>
    I32 = 6,
    /// <summary>Signed 64-bit integer.</summary>
    I64 = 7,
    /// <summary>8-bit floating point E4M3.</summary>
    Fp8E4M3 = 8,
    /// <summary>8-bit floating point E5M2.</summary>
    Fp8E5M2 = 9,
    /// <summary>4-bit floating point E2M1.</summary>
    Fp4E2M1 = 10,
    /// <summary>Block-scaled quantized tensor descriptor.</summary>
    BlockQuant = 11,
}

/// <summary>
/// Quantization scheme matching <c>mx_quant_scheme</c> in <c>mx_abi.h</c> (AGENTS.md A-34, ADR-0001).
/// </summary>
public enum MxQuantScheme : int
{
    /// <summary>Unquantized (dense bf16/fp16/fp32).</summary>
    None = 0,
    /// <summary>Int8 per-channel with group-256 Hadamard rotation (ConvRot).</summary>
    Int8ConvRot = 1,
    /// <summary>Asymmetric W4A8 GPTQ with codebook, channel/relative scales, and ConvRot.</summary>
    AsymW4A8Int8 = 2,
}

/// <summary>
/// Three-pool memory allocator category matching <c>mx_mem_pool</c> (AGENTS.md A-18).
/// </summary>
public enum MxMemPool : int
{
    /// <summary>Immutable model weights pool.</summary>
    Weight = 0,
    /// <summary>Plan activation and workspace pool.</summary>
    Activation = 1,
    /// <summary>Pinned host staging pool for H2D/D2H.</summary>
    PinnedStaging = 2,
}

/// <summary>
/// Context creation options matching <c>mx_ctx_options</c> (AGENTS.md C-12).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxCtxOptions
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>CUDA device ordinal.</summary>
    public int DeviceIndex;
    /// <summary>Reserved option flags.</summary>
    public uint Flags;
    /// <summary>Explicit VRAM budget in bytes (0 = auto).</summary>
    public ulong VramBudgetBytes;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved3;
}

/// <summary>
/// Device query snapshot matching <c>mx_device_info</c> (AGENTS.md §10.3, C-12).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct MxDeviceInfo
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>CUDA device ordinal.</summary>
    public int DeviceIndex;
    /// <summary>Compute capability major version.</summary>
    public int ComputeMajor;
    /// <summary>Compute capability minor version.</summary>
    public int ComputeMinor;
    /// <summary>CUDA driver API version.</summary>
    public int CudaDriverVersion;
    /// <summary>CUDA runtime API version.</summary>
    public int CudaRuntimeVersion;
    /// <summary>cuBLASLt runtime version.</summary>
    public int CublasVersion;
    /// <summary>Total device VRAM in bytes.</summary>
    public ulong TotalVramBytes;
    /// <summary>Free device VRAM in bytes at query time.</summary>
    public ulong FreeVramBytes;
    /// <summary>Null-terminated UTF-8 device name.</summary>
    public fixed byte DeviceName[128];
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding for ABI forward compatibility.</summary>
    public ulong Reserved3;

    /// <summary>Decodes the fixed UTF-8 <see cref="DeviceName"/> buffer as a managed string (AGENTS.md C-10).</summary>
    public string ReadDeviceName()
    {
        fixed (byte* ptr = DeviceName)
        {
            return Marshal.PtrToStringUTF8((IntPtr)ptr) ?? string.Empty;
        }
    }
}

/// <summary>
/// Hardware capability snapshot matching <c>mx_device_caps</c> (Audit A-11, C-12).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDeviceCaps
{
    /// <summary>FP8 hardware support flag.</summary>
    public const uint CapFp8 = 1u << 0;
    /// <summary>BF16 hardware support flag.</summary>
    public const uint CapBf16 = 1u << 1;
    /// <summary>Tensor Core support flag.</summary>
    public const uint CapTensorCore = 1u << 2;
    /// <summary>Stream-ordered memory pool support flag.</summary>
    public const uint CapMemPool = 1u << 3;
    /// <summary>Unified virtual addressing flag.</summary>
    public const uint CapUva = 1u << 4;
    /// <summary>FP16 hardware support flag.</summary>
    public const uint CapFp16 = 1u << 5;
    /// <summary>CUDA IPC support flag.</summary>
    public const uint CapIpc = 1u << 6;
    /// <summary>TF32 hardware support flag.</summary>
    public const uint CapTf32 = 1u << 7;
    /// <summary>Context compute stream selector.</summary>
    public const int StreamCompute = 0;
    /// <summary>Context H2D copy stream selector.</summary>
    public const int StreamH2dCopy = 1;

    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>CUDA device ordinal.</summary>
    public int DeviceIndex;
    /// <summary>Compute capability major.</summary>
    public int ComputeMajor;
    /// <summary>Compute capability minor.</summary>
    public int ComputeMinor;
    /// <summary>Number of streaming multiprocessors.</summary>
    public int SmCount;
    /// <summary>Maximum resident threads per SM.</summary>
    public int MaxThreadsPerSm;
    /// <summary>Maximum shared memory per block in bytes.</summary>
    public int MaxSharedMemoryPerBlock;
    /// <summary>Maximum shared memory per SM in bytes.</summary>
    public int MaxSharedMemoryPerSm;
    /// <summary>L2 cache size in bytes.</summary>
    public int L2CacheSize;
    /// <summary>Bitmask of hardware capability flags.</summary>
    public uint CapabilityFlags;
    /// <summary>Memory clock in kHz.</summary>
    public int MemoryClockKhz;
    /// <summary>Memory bus width in bits.</summary>
    public int MemoryBusWidthBits;
    /// <summary>Estimated theoretical memory bandwidth in bytes/sec.</summary>
    public ulong MemoryBandwidthBytesPerSec;
    /// <summary>Total device VRAM in bytes.</summary>
    public ulong TotalVramBytes;
    /// <summary>Free device VRAM in bytes.</summary>
    public ulong FreeVramBytes;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>
/// Memory allocator statistics matching <c>mx_mem_stats</c> (AGENTS.md A-22, C-12).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxMemStats
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Configured VRAM budget in bytes.</summary>
    public ulong VramBudgetBytes;
    /// <summary>Current weight pool allocation in bytes.</summary>
    public ulong WeightCurrentBytes;
    /// <summary>Peak weight pool allocation in bytes.</summary>
    public ulong WeightPeakBytes;
    /// <summary>Current activation pool allocation in bytes.</summary>
    public ulong ActivationCurrentBytes;
    /// <summary>Peak activation pool allocation in bytes.</summary>
    public ulong ActivationPeakBytes;
    /// <summary>Current pinned staging pool allocation in bytes.</summary>
    public ulong PinnedCurrentBytes;
    /// <summary>Peak pinned staging pool allocation in bytes.</summary>
    public ulong PinnedPeakBytes;
    /// <summary>Total allocation calls across all pools.</summary>
    public ulong TotalAllocCalls;
    /// <summary>Total free calls across all pools.</summary>
    public ulong TotalFreeCalls;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>
/// Row-major GEMM op descriptor matching <c>mx_gemm_desc</c> (AGENTS.md C-12, N-01).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxGemmDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Rows of op(A) and C.</summary>
    public int M;
    /// <summary>Columns of op(B) and C.</summary>
    public int N;
    /// <summary>Inner dimension K.</summary>
    public int K;
    /// <summary>DType of matrix A.</summary>
    public MxDType DTypeA;
    /// <summary>DType of matrix B.</summary>
    public MxDType DTypeB;
    /// <summary>DType of matrix C.</summary>
    public MxDType DTypeC;
    /// <summary>Transpose flag for A (0 or 1).</summary>
    public int TransA;
    /// <summary>Transpose flag for B (0 or 1).</summary>
    public int TransB;
    /// <summary>Quantization scheme.</summary>
    public MxQuantScheme QuantScheme;
    /// <summary>Plan segment index (AGENTS.md A-27).</summary>
    public int SegmentId;
    /// <summary>GEMM alpha scalar.</summary>
    public float Alpha;
    /// <summary>GEMM beta scalar.</summary>
    public float Beta;
    /// <summary>Opaque handle to buffer A.</summary>
    public IntPtr A;
    /// <summary>Opaque handle to buffer B.</summary>
    public IntPtr B;
    /// <summary>Opaque handle to buffer C.</summary>
    public IntPtr C;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>
/// Compiled Plan metadata matching <c>mx_plan_info</c> (AGENTS.md A-29, C-12).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxPlanInfo
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Total op count in the Plan.</summary>
    public uint OpCount;
    /// <summary>Distinct segment count in the Plan.</summary>
    public uint SegmentCount;
    /// <summary>Non-zero if CUDA Graph capture succeeded.</summary>
    public uint UsingCudaGraph;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Allocated workspace size in bytes.</summary>
    public ulong WorkspaceBytes;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>
/// SafeHandle wrapper for opaque <c>mx_ctx</c> handle (AGENTS.md A-06, K-03).
/// </summary>
public sealed class MxContextHandle : SafeHandle
{
    /// <summary>Initializes an empty context handle.</summary>
    public MxContextHandle()
        : base(IntPtr.Zero, ownsHandle: true)
    {
    }

    /// <inheritdoc />
    public override bool IsInvalid => handle == IntPtr.Zero;

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        return MxNativeMethods.ContextDestroy(handle) == MxStatus.Ok;
    }
}

/// <summary>
/// SafeHandle wrapper for opaque <c>mx_plan</c> handle (AGENTS.md A-06, K-03).
/// </summary>
public sealed class MxPlanHandle : SafeHandle
{
    /// <summary>Initializes an empty plan handle.</summary>
    public MxPlanHandle()
        : base(IntPtr.Zero, ownsHandle: true)
    {
    }

    /// <inheritdoc />
    public override bool IsInvalid => handle == IntPtr.Zero;

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        return MxNativeMethods.PlanDestroy(handle) == MxStatus.Ok;
    }
}

/// <summary>
/// Low-level P/Invoke bindings for <c>mxengine_native</c> (AGENTS.md C-02, C-10, A-08).
/// </summary>
public static partial class MxNativeMethods
{
    /// <summary>Expected L0 ABI version (0.10).</summary>
    public const uint ExpectedAbiVersion = (0u << 16) | 10u;

    private const string LibraryName = "mxengine_native";

    [LibraryImport(LibraryName, EntryPoint = "mx_abi_version")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial uint NativeGetAbiVersion();

    [LibraryImport(LibraryName, EntryPoint = "mx_last_error")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial IntPtr NativeGetLastErrorPtr();

    [LibraryImport(LibraryName, EntryPoint = "mx_device_query")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeDeviceQuery(int deviceIndex, ref MxDeviceInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mx_query_device_caps")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeQueryDeviceCaps(int deviceIndex, ref MxDeviceCaps caps);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_get_stream")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxGetStream(MxContextHandle ctx, int streamKind, out IntPtr outStream);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_record_stream")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufRecordStream(MxContextHandle ctx, IntPtr buf, IntPtr cudaStream);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_trim_pool")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxTrimPool(MxContextHandle ctx, ulong minKeepBytes);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_create")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeContextCreate(in MxCtxOptions options, out MxContextHandle context);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_destroy")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    internal static partial MxStatus ContextDestroy(IntPtr context);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_sync")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeContextSync(MxContextHandle context);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_mem_stats")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeContextMemStats(MxContextHandle context, ref MxMemStats stats);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_alloc")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufAlloc(MxContextHandle context, MxMemPool pool, ulong bytes, out IntPtr buf);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_free")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufFree(MxContextHandle context, IntPtr buf);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_slice")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufSlice(MxContextHandle context, IntPtr parent, ulong offsetBytes, ulong sizeBytes, out IntPtr view);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_host_ptr")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufHostPtr(IntPtr buf, out IntPtr ptr);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_copy_h2d_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufCopyH2DAsync(MxContextHandle context, IntPtr dstDevice, IntPtr srcHost, ulong bytes, ulong dstOffset);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_copy_d2h_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufCopyD2HAsync(MxContextHandle context, IntPtr dstHost, IntPtr srcDevice, ulong bytes, ulong srcOffset);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_create")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanCreate(MxContextHandle context, out MxPlanHandle plan);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_linear")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddLinearDesc(MxPlanHandle plan, in MxLinearDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_conv")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddConvDesc(MxPlanHandle plan, in MxConvDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_norm")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddNormDesc(MxPlanHandle plan, in MxNormDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_activation")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddActivationDesc(MxPlanHandle plan, in MxActivationDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_binary")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddBinaryDesc(MxPlanHandle plan, in MxBinaryDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_attention")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddAttentionDesc(MxPlanHandle plan, in MxAttentionDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_layout")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddLayoutDesc(MxPlanHandle plan, in MxLayoutDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_embedding")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddEmbeddingDesc(MxPlanHandle plan, in MxEmbeddingDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_quantize")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddQuantizeDesc(MxPlanHandle plan, in MxQuantizeDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_transform")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddTransformDesc(MxPlanHandle plan, in MxTransformDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_state")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddStateDesc(MxPlanHandle plan, in MxStateDesc desc);
    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_prefetch_h2d_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxPrefetchH2DAsync(MxContextHandle ctx, IntPtr dstDevice, IntPtr srcHost, ulong bytes);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_compute_wait_h2d")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxComputeWaitH2D(MxContextHandle ctx);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_h2d_wait_compute")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxH2DWaitCompute(MxContextHandle ctx);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_export_ipc_handle")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufExportIpcHandle(MxContextHandle ctx, IntPtr buf, out MxIpcMemHandle outHandle);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_import_ipc_handle")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufImportIpcHandle(MxContextHandle ctx, in MxIpcMemHandle handle, ulong sizeBytes, out IntPtr outView);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_create")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCommCreate(int numDevices, ref int deviceIndices, out MxCommHandle outComm);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_destroy")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial void NativeCommDestroy(IntPtr comm);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_get_backend")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static unsafe partial MxStatus NativeCommGetBackend(MxCommHandle comm, byte* outName, uint cap);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_copy_peer_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCommCopyPeerAsync(MxCommHandle comm, int dstRank, IntPtr dstBuf, int srcRank, IntPtr srcBuf, ulong bytes);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_all_reduce_f32")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCommAllReduceF32(MxCommHandle comm, int numRanks, ref IntPtr rankBufs, long count);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_upload_encrypted_aead")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static unsafe partial MxStatus NativeBufUploadEncryptedAead(
        MxContextHandle ctx, IntPtr dstDevice, int alg, byte* ciphertext, ulong bytes, byte* key32, byte* nonce12, byte* tag16);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_upload_encrypted_chacha20")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static unsafe partial MxStatus NativeBufUploadEncryptedChaCha20(
        MxContextHandle ctx, IntPtr dstDevice, byte* ciphertext, ulong bytes, byte* key32, byte* nonce12, byte* tag16);

    [LibraryImport(LibraryName, EntryPoint = "mx_crypto_ed25519_verify")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static unsafe partial MxStatus NativeCryptoEd25519Verify(
        byte* pubkey32, byte* msg, ulong msgLen, byte* sig64, out int outValid);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_memset_zero_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufMemsetZeroAsync(MxContextHandle context, IntPtr dstDevice, ulong bytes);

    [LibraryImport(LibraryName, EntryPoint = "mx_sampler_linear_combine_f32")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeSamplerLinearCombineF32(
        MxContextHandle context, IntPtr dstF32, IntPtr aF32, float wa, IntPtr bF32, float wb, IntPtr cF32, float wc, long count);

    [LibraryImport(LibraryName, EntryPoint = "mx_sampler_f32_to_bf16")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeSamplerF32ToBf16(MxContextHandle context, IntPtr srcF32, IntPtr dstBf16, long count);

    [LibraryImport(LibraryName, EntryPoint = "mx_sampler_euler_step")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeSamplerEulerStep(
        MxContextHandle context, IntPtr xF32, IntPtr vCondBf16, IntPtr vUncondBf16, float cfgScale, float dt, long count);

    [LibraryImport(LibraryName, EntryPoint = "mx_buf_copy_d2d_async")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeBufCopyD2DAsync(MxContextHandle context, IntPtr dstDevice, IntPtr srcDevice, ulong bytes);

    [LibraryImport(LibraryName, EntryPoint = "mx_sampler_scale_bf16")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeSamplerScaleBf16(MxContextHandle context, IntPtr srcBf16, IntPtr dstBf16, float scale, long count);

    [LibraryImport(LibraryName, EntryPoint = "mx_load_native_op_library", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeLoadNativeOpLibrary(string libraryPath);

    [LibraryImport(LibraryName, EntryPoint = "mx_ptx_module_load", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePtxModuleLoad(MxContextHandle context, string moduleId, IntPtr ptxBytes, ulong ptxSize);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_custom_op")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddCustomOp(MxPlanHandle plan, in MxCustomOpDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_add_ptx_kernel")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanAddPtxKernel(MxPlanHandle plan, in MxPtxKernelDesc desc);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_compile")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanCompile(MxPlanHandle plan, int enableCudaGraph);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_get_info")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanGetInfo(MxPlanHandle plan, ref MxPlanInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_run")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativePlanRun(MxPlanHandle plan);

    [LibraryImport(LibraryName, EntryPoint = "mx_plan_destroy")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    internal static partial MxStatus PlanDestroy(IntPtr plan);

    /// <summary>Returns the compiled L0 ABI version.</summary>
    public static uint GetAbiVersion() => NativeGetAbiVersion();

    /// <summary>Queries CUDA device metadata for startup self-check.</summary>
    public static MxStatus DeviceQuery(int deviceIndex, ref MxDeviceInfo info) => NativeDeviceQuery(deviceIndex, ref info);

    /// <summary>Queries hardware capabilities for dynamic kernel dispatch (A-11).</summary>
    public static MxStatus QueryDeviceCaps(int deviceIndex, ref MxDeviceCaps caps)
    {
        caps.StructSize = (uint)Marshal.SizeOf<MxDeviceCaps>();
        caps.AbiVersion = ExpectedAbiVersion;
        return NativeQueryDeviceCaps(deviceIndex, ref caps);
    }

    /// <summary>Returns a context-owned CUDA stream handle (compute or H2D copy).</summary>
    public static MxStatus ContextGetStream(MxContextHandle context, int streamKind, out IntPtr stream) =>
        NativeCtxGetStream(context, streamKind, out stream);

    /// <summary>Records an auxiliary CUDA stream on a buffer for stream-ordered allocation safety (P0-3).</summary>
    public static MxStatus BufRecordStream(MxContextHandle context, IntPtr buf, IntPtr cudaStream) =>
        NativeBufRecordStream(context, buf, cudaStream);

    /// <summary>Returns idle cached pages from activation/weight mempools to the CUDA driver (P0-3).</summary>
    public static MxStatus ContextTrimPool(MxContextHandle context, ulong minKeepBytes) =>
        NativeCtxTrimPool(context, minKeepBytes);

    /// <summary>Creates a new L0 execution context.</summary>
    public static MxStatus ContextCreate(in MxCtxOptions options, out MxContextHandle context) => NativeContextCreate(in options, out context);

    /// <summary>Synchronizes the context's compute stream.</summary>
    public static MxStatus ContextSync(MxContextHandle context) => NativeContextSync(context);

    /// <summary>Queries current memory pool statistics.</summary>
    public static MxStatus ContextMemStats(MxContextHandle context, ref MxMemStats stats) => NativeContextMemStats(context, ref stats);

    /// <summary>Allocates a buffer in the specified memory pool.</summary>
    public static MxStatus BufAlloc(MxContextHandle context, MxMemPool pool, ulong bytes, out IntPtr buf) =>
        NativeBufAlloc(context, pool, bytes, out buf);

    /// <summary>Frees a buffer or slice view previously created by <see cref="BufAlloc"/> or <see cref="BufSlice"/>.</summary>
    public static MxStatus BufFree(MxContextHandle context, IntPtr buf) => NativeBufFree(context, buf);

    /// <summary>Creates a zero-copy sub-buffer view into an existing buffer (AGENTS.md A-19).</summary>
    public static MxStatus BufSlice(MxContextHandle context, IntPtr parent, ulong offsetBytes, ulong sizeBytes, out IntPtr view) =>
        NativeBufSlice(context, parent, offsetBytes, sizeBytes, out view);

    /// <summary>Gets the host address for a pinned staging buffer.</summary>
    public static MxStatus BufHostPtr(IntPtr buf, out IntPtr hostAddress) => NativeBufHostPtr(buf, out hostAddress);

    /// <summary>Copies bytes asynchronously from pinned/host memory to a device buffer.</summary>
    public static MxStatus BufCopyH2DAsync(MxContextHandle context, IntPtr dstDevice, IntPtr srcHost, ulong bytes, ulong dstOffset = 0) =>
        NativeBufCopyH2DAsync(context, dstDevice, srcHost, bytes, dstOffset);

    /// <summary>Copies bytes asynchronously from a device buffer to pinned/host memory.</summary>
    public static MxStatus BufCopyD2HAsync(MxContextHandle context, IntPtr dstHost, IntPtr srcDevice, ulong bytes, ulong srcOffset = 0) =>
        NativeBufCopyD2HAsync(context, dstHost, srcDevice, bytes, srcOffset);

    /// <summary>Copies a managed span to a device buffer via a temporary fixed pin.</summary>
    public static unsafe MxStatus CopySpanH2DAsync<T>(MxContextHandle context, IntPtr dstDevice, ReadOnlySpan<T> src, ulong dstOffset = 0)
        where T : unmanaged
    {
        fixed (T* ptr = src)
        {
            return NativeBufCopyH2DAsync(context, dstDevice, (IntPtr)ptr, (ulong)src.Length * (ulong)sizeof(T), dstOffset);
        }
    }

    /// <summary>Copies from a device buffer into a managed span via a temporary fixed pin.</summary>
    public static unsafe MxStatus CopySpanD2HAsync<T>(MxContextHandle context, Span<T> dst, IntPtr srcDevice, ulong srcOffset = 0)
        where T : unmanaged
    {
        fixed (T* ptr = dst)
        {
            return NativeBufCopyD2HAsync(context, (IntPtr)ptr, srcDevice, (ulong)dst.Length * (ulong)sizeof(T), srcOffset);
        }
    }

    /// <summary>Copies bytes from a stream directly into a pinned staging buffer in chunks without full managed buffering.</summary>
    public static unsafe void CopyStreamToPinned(Stream source, IntPtr pinnedHostPtr, long byteCount)
    {
        ArgumentNullException.ThrowIfNull(source);
        Span<byte> dst = new((void*)pinnedHostPtr, checked((int)byteCount));
        source.ReadExactly(dst);
    }

    /// <summary>Creates an empty Plan bound to a context.</summary>
    public static MxStatus PlanCreate(MxContextHandle context, out MxPlanHandle plan) => NativePlanCreate(context, out plan);

    /// <summary>Appends a GEMM op to an uncompiled Plan.</summary>
    public static MxStatus PlanAddGemm(MxPlanHandle plan, in MxGemmDesc desc)
    {
        MxLinearDesc v2 = MxAbiV2.LinearDense(in desc);
        return NativePlanAddLinearDesc(plan, in v2);
    }

    /// <summary>Appends an RMSNorm (with optional AdaLN modulation) op.</summary>
    public static MxStatus PlanAddRmsNorm(MxPlanHandle plan, in MxRmsNormDesc desc)
    {
        MxNormDesc v2 = MxAbiV2.NormRmsNorm(in desc);
        return NativePlanAddNormDesc(plan, in v2);
    }

    /// <summary>Appends a Residual+Gate op.</summary>
    public static MxStatus PlanAddResidualGate(MxPlanHandle plan, in MxResidualGateDesc desc)
    {
        MxBinaryDesc v2 = MxAbiV2.BinaryResidualGate(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends a MOSS-Image _situ split activation op.</summary>
    public static MxStatus PlanAddSitu(MxPlanHandle plan, in MxSituDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationSitu(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a QKV split op.</summary>
    public static MxStatus PlanAddSplitQkv(MxPlanHandle plan, in MxSplitQkvDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutSplitQkv(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a 4D RoPE rotation op.</summary>
    public static MxStatus PlanAddRope(MxPlanHandle plan, in MxRopeDesc desc)
    {
        MxEmbeddingDesc v2 = MxAbiV2.EmbeddingRope(in desc);
        return NativePlanAddEmbeddingDesc(plan, in v2);
    }

    /// <summary>Appends an SDPA attention op.</summary>
    public static MxStatus PlanAddSdpa(MxPlanHandle plan, in MxSdpaDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionSdpa(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends a Group-256 FWHT op.</summary>
    public static MxStatus PlanAddFwht256(MxPlanHandle plan, in MxFwht256Desc desc)
    {
        MxTransformDesc v2 = MxAbiV2.TransformFwht256(in desc);
        return NativePlanAddTransformDesc(plan, in v2);
    }

    /// <summary>Appends a row-wise Int8 dequantization op.</summary>
    public static MxStatus PlanAddDequantI8(MxPlanHandle plan, in MxDequantI8Desc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantI8(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a SiLU activation op.</summary>
    public static MxStatus PlanAddSilu(MxPlanHandle plan, in MxElemUnaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationSilu(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a row-broadcast AddBias op.</summary>
    public static MxStatus PlanAddAddBias(MxPlanHandle plan, in MxAddBiasDesc desc)
    {
        MxBinaryDesc v2 = MxAbiV2.BinaryAddBias(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends an elementwise residual add op.</summary>
    public static MxStatus PlanAddAddResidual(MxPlanHandle plan, in MxElemBinaryDesc desc)
    {
        MxBinaryDesc v2 = MxAbiV2.BinaryAddResidual(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends a two-input _situ(hidden, gate) op.</summary>
    public static MxStatus PlanAddSituPair(MxPlanHandle plan, in MxElemBinaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationSituPair(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a sequence concatenation op.</summary>
    public static MxStatus PlanAddConcatSeq(MxPlanHandle plan, in MxConcatSeqDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutConcatSeq(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a FLUX.2 VAE BN-denorm + 2x2 unpatchify op.</summary>
    public static MxStatus PlanAddVaeUnpatchify(MxPlanHandle plan, in MxVaeUnpatchDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutVaeUnpatchify(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends an NCHW GroupNorm (+ optional SiLU) op.</summary>
    public static MxStatus PlanAddGroupNorm(MxPlanHandle plan, in MxGroupNormDesc desc)
    {
        MxNormDesc v2 = MxAbiV2.NormGroupNorm(in desc);
        return NativePlanAddNormDesc(plan, in v2);
    }

    /// <summary>Appends an NCHW FP32 Conv2d op.</summary>
    public static MxStatus PlanAddConv2d(MxPlanHandle plan, in MxConv2dDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv2D(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends an NCHW 2x nearest-neighbor upsample op.</summary>
    public static MxStatus PlanAddUpsample2x(MxPlanHandle plan, in MxUpsample2xDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutUpsample2x(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a VAE single-head spatial self-attention op.</summary>
    public static MxStatus PlanAddVaeAttn(MxPlanHandle plan, in MxVaeAttnDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionVaeAttn(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends an NCHW [-1,1] to NHWC [0,1] RGB conversion op.</summary>
    public static MxStatus PlanAddNchwToNhwc(MxPlanHandle plan, in MxNchwToNhwcDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutNchwToNhwc(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a fused FWHT-256 + dynamic per-row INT8 quantization op.</summary>
    public static MxStatus PlanAddFwht256QuantI8(MxPlanHandle plan, in MxFwht256QuantI8Desc desc)
    {
        MxTransformDesc v2 = MxAbiV2.TransformFwht256QuantI8(in desc);
        return NativePlanAddTransformDesc(plan, in v2);
    }

    /// <summary>Appends a fused RMSNorm + FWHT-256 + per-row INT8 quantization op.</summary>
    public static MxStatus PlanAddFwht256QuantI8RmsNorm(MxPlanHandle plan, in MxFwht256QuantI8RmsNormDesc desc)
    {
        MxTransformDesc v2 = MxAbiV2.TransformFwht256QuantI8RmsNorm(in desc);
        return NativePlanAddTransformDesc(plan, in v2);
    }

    /// <summary>Appends a fused SwiGLU + FWHT-256 + per-row INT8 quantization op.</summary>
    public static MxStatus PlanAddFwht256QuantI8Swiglu(MxPlanHandle plan, in MxFwht256QuantI8SwigluDesc desc)
    {
        MxTransformDesc v2 = MxAbiV2.TransformFwht256QuantI8Swiglu(in desc);
        return NativePlanAddTransformDesc(plan, in v2);
    }

    /// <summary>Appends an INT32 GEMM output dequantization op.</summary>
    public static MxStatus PlanAddDequantI32(MxPlanHandle plan, in MxDequantI32Desc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantI32(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends an asymmetric W4A8 GPTQ dequantization op.</summary>
    public static MxStatus PlanAddDequantW4A8(MxPlanHandle plan, in MxDequantW4A8Desc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantW4A8(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a SwiGLU(gate, up) op.</summary>
    public static MxStatus PlanAddSwigluPair(MxPlanHandle plan, in MxElemBinaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationSwigluPair(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a causal depthwise Conv1d (k=4) + SiLU op.</summary>
    public static MxStatus PlanAddConv1dK4(MxPlanHandle plan, in MxConv1dK4Desc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv1DK4(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends a Qwen3.5 zero-centered (1+weight) RMSNorm op.</summary>
    public static MxStatus PlanAddRmsNormUnitOffset(MxPlanHandle plan, in MxRmsNormDesc desc)
    {
        MxNormDesc v2 = MxAbiV2.NormRmsNormUnitOffset(in desc);
        return NativePlanAddNormDesc(plan, in v2);
    }

    /// <summary>Appends an Int8 embedding lookup op.</summary>
    public static MxStatus PlanAddEmbedI8(MxPlanHandle plan, in MxEmbedI8Desc desc)
    {
        MxEmbeddingDesc v2 = MxAbiV2.EmbeddingEmbedI8(in desc);
        return NativePlanAddEmbeddingDesc(plan, in v2);
    }

    /// <summary>Appends a Qwen3.5 Gated DeltaNet linear_attn op.</summary>
    public static MxStatus PlanAddDeltaNet(MxPlanHandle plan, in MxDeltaNetDesc desc)
    {
        MxStateDesc v2 = MxAbiV2.StateDeltaNet(in desc);
        return NativePlanAddStateDesc(plan, in v2);
    }

    /// <summary>Appends a Qwen3.5 causal GQA self_attn op.</summary>
    public static MxStatus PlanAddQwen35Gqa(MxPlanHandle plan, in MxQwen35GqaDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionGqaFusedQNorm(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends a BF16 embedding lookup op.</summary>
    public static MxStatus PlanAddEmbedBf16(MxPlanHandle plan, in MxEmbedBf16Desc desc)
    {
        MxEmbeddingDesc v2 = MxAbiV2.EmbeddingEmbedBf16(in desc);
        return NativePlanAddEmbeddingDesc(plan, in v2);
    }

    /// <summary>Appends a looped-LM state injection op.</summary>
    public static MxStatus PlanAddStateInject(MxPlanHandle plan, in MxStateInjectDesc desc)
    {
        MxStateDesc v2 = MxAbiV2.StateStateInject(in desc);
        return NativePlanAddStateDesc(plan, in v2);
    }

    /// <summary>Appends a causal Conv1d k=4 + SiLU op with BF16 state.</summary>
    public static MxStatus PlanAddConv1dK4State(MxPlanHandle plan, in MxConv1dK4StateDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv1DK4Stateful(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends a Gated DeltaNet op with FP32 state I/O.</summary>
    public static MxStatus PlanAddDeltaNetState(MxPlanHandle plan, in MxDeltaNetStateDesc desc)
    {
        MxStateDesc v2 = MxAbiV2.StateDeltaNetStateful(in desc);
        return NativePlanAddStateDesc(plan, in v2);
    }

    /// <summary>Appends a Gated GQA op with KV cache.</summary>
    public static MxStatus PlanAddGqaAttnCache(MxPlanHandle plan, in MxGqaAttnCacheDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionGqaAttnCache(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends a BF16 logits GEMV op (x[k] against table[rows, k]).</summary>
    public static MxStatus PlanAddLogitsGemvBf16(MxPlanHandle plan, in MxLogitsGemvBf16Desc desc)
    {
        MxLinearDesc v2 = MxAbiV2.LinearLogitsBf16(in desc);
        return NativePlanAddLinearDesc(plan, in v2);
    }

    /// <summary>Appends a column-wise BF16 concatenation op (up to 4 inputs).</summary>
    public static MxStatus PlanAddConcatCols(MxPlanHandle plan, in MxConcatColsDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutConcatCols(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a sequence-axis row flip op for BF16 matrices.</summary>
    public static MxStatus PlanAddSeqFlip(MxPlanHandle plan, in MxSeqFlipDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutSeqFlip(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a FoldedSnake F32 activation op.</summary>
    public static MxStatus PlanAddFoldedSnake(MxPlanHandle plan, in MxFoldedSnakeDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationFoldedSnake(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends an F32 ConvTranspose2d op.</summary>
    public static MxStatus PlanAddConvTranspose2d(MxPlanHandle plan, in MxConvTranspose2dDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConvTranspose2D(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends a nearest-neighbor upsample op with independent (sh, sw).</summary>
    public static MxStatus PlanAddUpsampleNearest(MxPlanHandle plan, in MxUpsampleNearestDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutUpsampleNearest(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a strided BF16 submatrix copy op.</summary>
    public static MxStatus PlanAddCopySubmatrix(MxPlanHandle plan, in MxCopySubmatrixDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutCopySubmatrix(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends an F32 split/transpose reshape op.</summary>
    public static MxStatus PlanAddSplitTransposeF32(MxPlanHandle plan, in MxSplitTransposeDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutSplitTransposeF32(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends an F32 transposed-conv phase scatter op.</summary>
    public static MxStatus PlanAddPhaseScatterF32(MxPlanHandle plan, in MxPhaseScatterDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutPhaseScatterF32(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends an NHWC [0,1] to NCHW [-1,1] conversion op for VAE encoder.</summary>
    public static MxStatus PlanAddNhwcToNchw(MxPlanHandle plan, in MxNchwToNhwcDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutNhwcToNchw(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a stride-2 asymmetric-padded 3x3 Conv2d op for VAE encoder.</summary>
    public static MxStatus PlanAddConv2dS2(MxPlanHandle plan, in MxConv2dDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv2DS2(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends a FLUX.2 VAE 2x2 patchify + BN-norm op for VAE encoder.</summary>
    public static MxStatus PlanAddVaePatchify(MxPlanHandle plan, in MxVaeUnpatchDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutVaePatchify(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a LayerNorm (+ optional AdaLN shift/scale) op (ABI v0.9).</summary>
    public static MxStatus PlanAddLayerNorm(MxPlanHandle plan, in MxLayerNormDesc desc)
    {
        MxNormDesc v2 = MxAbiV2.NormLayerNorm(in desc);
        return NativePlanAddNormDesc(plan, in v2);
    }

    /// <summary>Appends a GELU activation op (ABI v0.9).</summary>
    public static MxStatus PlanAddGelu(MxPlanHandle plan, in MxElemUnaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationGelu(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a GeGLU(a, b) op (ABI v0.9).</summary>
    public static MxStatus PlanAddGegluPair(MxPlanHandle plan, in MxElemBinaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationGegluPair(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a general 1D convolution op (ABI v0.9).</summary>
    public static MxStatus PlanAddConv1d(MxPlanHandle plan, in MxConv1dDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv1D(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends a multi-head cross-attention op (ABI v0.9).</summary>
    public static MxStatus PlanAddCrossAttn(MxPlanHandle plan, in MxCrossAttnDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionCrossAttn(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends a BigVGAN Snake activation op (ABI v0.9).</summary>
    public static MxStatus PlanAddSnake(MxPlanHandle plan, in MxSnakeDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationSnake(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a GGUF Q4_K_M dequantization op (ABI v0.9).</summary>
    public static MxStatus PlanAddDequantQ4KM(MxPlanHandle plan, in MxDequantQ4KMDesc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantQ4KM(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a Causal 3D convolution op (ABI v0.9).</summary>
    public static MxStatus PlanAddConv3dCausal(MxPlanHandle plan, in MxConv3dCausalDesc desc)
    {
        MxConvDesc v2 = MxAbiV2.ConvConv3DCausal(in desc);
        return NativePlanAddConvDesc(plan, in v2);
    }

    /// <summary>Appends an elementwise hyperbolic tangent op.</summary>
    public static MxStatus PlanAddTanh(MxPlanHandle plan, in MxElemUnaryDesc desc)
    {
        MxActivationDesc v2 = MxAbiV2.ActivationTanh(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends an interleaved complex RoPE rotation op (Z-Image / Qwen-Image / FLUX).</summary>
    public static MxStatus PlanAddRopeInterleaved(MxPlanHandle plan, in MxRopeDesc desc)
    {
        MxEmbeddingDesc v2 = MxAbiV2.EmbeddingRopeInterleaved(in desc);
        return NativePlanAddEmbeddingDesc(plan, in v2);
    }

    /// <summary>Appends a general (causal or bidirectional) GQA SDPA op (Qwen3 / Qwen3-VL / YuE2).</summary>
    public static MxStatus PlanAddGqaSdpa(MxPlanHandle plan, in MxGqaSdpaDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionGqaSdpa(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends an SVDQuant INT4 + group-scale + smooth-factor to BF16 dequantization op.</summary>
    public static MxStatus PlanAddSvdqInt4DequantBf16(MxPlanHandle plan, in MxSvdqInt4DequantDesc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeSvdqInt4DequantBf16(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Converts an FP32 device buffer to BF16 on the compute stream (zero host round-trip).</summary>
    public static MxStatus SamplerF32ToBf16(MxContextHandle context, IntPtr srcF32, IntPtr dstBf16, long count) =>
        NativeSamplerF32ToBf16(context, srcF32, dstBf16, count);

    /// <summary>Executes a fused CFG + Euler step directly on GPU FP32 latent state (zero host round-trip).</summary>
    public static MxStatus SamplerEulerStep(
        MxContextHandle context, IntPtr xF32, IntPtr vCondBf16, IntPtr vUncondBf16, float cfgScale, float dt, long count) =>
        NativeSamplerEulerStep(context, xF32, vCondBf16, vUncondBf16, cfgScale, dt, count);

    /// <summary>Copies bytes asynchronously between two device buffers on the context stream (Audit D07, C-09).</summary>
    public static MxStatus BufCopyD2DAsync(MxContextHandle context, IntPtr dstDevice, IntPtr srcDevice, ulong bytes) =>
        NativeBufCopyD2DAsync(context, dstDevice, srcDevice, bytes);

    /// <summary>Scales a BF16 device buffer in-place or out-of-place on GPU (Audit D07, C-09).</summary>
    public static MxStatus SamplerScaleBf16(MxContextHandle context, IntPtr srcBf16, IntPtr dstBf16, float scale, long count) =>
        NativeSamplerScaleBf16(context, srcBf16, dstBf16, scale, count);

    /// <summary>Appends a dynamic key-padding-masked FlashAttention-2 SDPA op (Audit D13).</summary>
    public static MxStatus PlanAddSdpaMasked(MxPlanHandle plan, in MxSdpaMaskedDesc desc)
    {
        MxAttentionDesc v2 = MxAbiV2.AttentionSdpaMasked(in desc);
        return NativePlanAddAttentionDesc(plan, in v2);
    }

    /// <summary>Appends a native FP8 E4M3 / E5M2 to BF16 dequantization op (Audit F02).</summary>
    public static MxStatus PlanAddDequantFp8(MxPlanHandle plan, in MxDequantFp8Desc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantFp8(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a community GGUF (Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K) dequantization op (Audit F05).</summary>
    public static MxStatus PlanAddDequantGguf(MxPlanHandle plan, in MxDequantGgufDesc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeDequantGguf(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a Wan 2.1 causal 2× temporal pixel-unshuffle op (Audit F06).</summary>
    public static MxStatus PlanAddTimeUnshuffle2x(MxPlanHandle plan, in MxTimeUnshuffle2xDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutTimeUnshuffle2X(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a native Ada/Hopper FP8 Tensor Core GEMM op via cuBLASLt (Audit G02).</summary>
    public static MxStatus PlanAddFp8Gemm(MxPlanHandle plan, in MxFp8GemmDesc desc)
    {
        MxLinearDesc v2 = MxAbiV2.LinearFp8(in desc);
        return NativePlanAddLinearDesc(plan, in v2);
    }

    /// <summary>Appends a dynamic BF16→FP8 E4M3FN absmax quantization op (Audit G02).</summary>
    public static MxStatus PlanAddQuantFp8(MxPlanHandle plan, in MxQuantFp8Desc desc)
    {
        MxQuantizeDesc v2 = MxAbiV2.QuantizeQuantFp8(in desc);
        return NativePlanAddQuantizeDesc(plan, in v2);
    }

    /// <summary>Appends a Wan 2.2 / Qwen-Image 2.1 residual VAE stage shortcut op (AvgDown2D or DupUp2D).</summary>
    public static MxStatus PlanAddVaeResShortcut(MxPlanHandle plan, in MxVaeResShortcutDesc desc)
    {
        MxLayoutDesc v2 = MxAbiV2.LayoutResShortcut(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a fused register-level W8A16 FP8 GEMM (zero BF16 weight scratch, supports 128x128 blockwise; Audit H04).</summary>
    public static MxStatus PlanAddFusedW8A16Fp8Gemm(MxPlanHandle plan, in MxFusedW8A16Fp8GemmDesc desc)
    {
        MxLinearDesc v2 = MxAbiV2.LinearFusedW8A16Fp8(in desc);
        return NativePlanAddLinearDesc(plan, in v2);
    }

    /// <summary>Appends a fused register-level W4A16 AWQ/GPTQ INT4 GEMM (zero BF16 weight scratch; Audit H04).</summary>
    public static MxStatus PlanAddW4A16Gemm(MxPlanHandle plan, in MxW4A16GemmDesc desc)
    {
        MxLinearDesc v2 = MxAbiV2.LinearW4A16(in desc);
        return NativePlanAddLinearDesc(plan, in v2);
    }

    /// <summary>Asynchronously prefetches bytes from a memory-mapped file view directly to GPU via dual-stream pinned ring buffer (zero managed heap copy, zero ContextSync; Audit H03).</summary>
    public static unsafe MxStatus CtxPrefetchFromMappedViewAsync(
        MxContextHandle context,
        IntPtr dstDevice,
        Microsoft.Win32.SafeHandles.SafeMemoryMappedViewHandle viewHandle,
        long fileOffset,
        ulong bytes)
    {
        ArgumentNullException.ThrowIfNull(viewHandle);
        byte* basePtr = null;
        viewHandle.AcquirePointer(ref basePtr);
        try
        {
            return NativeCtxPrefetchH2DAsync(context, dstDevice, (IntPtr)(basePtr + fileOffset), bytes);
        }
        finally
        {
            viewHandle.ReleasePointer();
        }
    }

    /// <summary>Inserts a GPU-side stream wait on <c>compute_stream</c> for the latest async H2D prefetch event (zero host blocking; Audit H03).</summary>
    public static MxStatus CtxComputeWaitH2D(MxContextHandle context) => NativeCtxComputeWaitH2D(context);

    /// <summary>Inserts a GPU-side stream wait on <c>h2d_copy_stream</c> for the latest compute event (zero host blocking; Audit H03).</summary>
    public static MxStatus CtxH2DWaitCompute(MxContextHandle context) => NativeCtxH2DWaitCompute(context);

    /// <summary>Exports a 64-byte CUDA IPC handle for zero-copy cross-process GPU sharing (Audit H02).</summary>
    public static MxStatus BufExportIpcHandle(MxContextHandle context, IntPtr buf, out byte[] handle64)
    {
        MxStatus st = NativeBufExportIpcHandle(context, buf, out MxIpcMemHandle raw);
        handle64 = st == MxStatus.Ok ? raw.ToByteArray() : Array.Empty<byte>();
        return st;
    }

    /// <summary>Imports a 64-byte CUDA IPC handle as a GPU buffer view in <paramref name="context"/> (Audit H02).</summary>
    public static MxStatus BufImportIpcHandle(MxContextHandle context, ReadOnlySpan<byte> handle64, ulong sizeBytes, out IntPtr outView)
    {
        MxIpcMemHandle raw = MxIpcMemHandle.FromByteArray(handle64);
        return NativeBufImportIpcHandle(context, in raw, sizeBytes, out outView);
    }

    /// <summary>Creates a multi-GPU collective communication group (NCCL on Linux, CUDA P2P fallback; Audit H03).</summary>
    public static MxStatus CommCreate(ReadOnlySpan<int> deviceIndices, out MxCommHandle outComm)
    {
        if (deviceIndices.IsEmpty)
        {
            outComm = new MxCommHandle();
            return MxStatus.InvalidArgument;
        }
        int[] arr = deviceIndices.ToArray();
        return NativeCommCreate(arr.Length, ref arr[0], out outComm);
    }

    internal static void CommDestroy(IntPtr comm) => NativeCommDestroy(comm);

    /// <summary>Queries the active communication backend name (<c>nccl</c>, <c>cuda_p2p</c>, or <c>cuda_peer_staged</c>).</summary>
    public static unsafe string CommGetBackend(MxCommHandle comm)
    {
        Span<byte> buf = stackalloc byte[64];
        fixed (byte* p = buf)
        {
            if (NativeCommGetBackend(comm, p, (uint)buf.Length) != MxStatus.Ok) return "unknown";
            int len = buf.IndexOf((byte)0);
            if (len < 0) len = buf.Length;
            return System.Text.Encoding.UTF8.GetString(buf[..len]);
        }
    }

    /// <summary>Asynchronously copies bytes between two GPU ranks via <c>cudaMemcpyPeerAsync</c> (Audit H03).</summary>
    public static MxStatus CommCopyPeerAsync(MxCommHandle comm, int dstRank, IntPtr dstBuf, int srcRank, IntPtr srcBuf, ulong bytes) =>
        NativeCommCopyPeerAsync(comm, dstRank, dstBuf, srcRank, srcBuf, bytes);

    /// <summary>Performs multi-GPU in-place FP32 sum AllReduce across rank buffers (Audit H03).</summary>
    public static MxStatus CommAllReduceF32(MxCommHandle comm, ReadOnlySpan<IntPtr> rankBufs, long count)
    {
        if (rankBufs.IsEmpty) return MxStatus.InvalidArgument;
        IntPtr[] arr = rankBufs.ToArray();
        return NativeCommAllReduceF32(comm, arr.Length, ref arr[0], count);
    }

    /// <summary>
    /// Decrypts an authenticated AEAD weight payload (<paramref name="algorithm"/>: 0 = AES-256-GCM via Windows CNG / OpenSSL 3,
    /// 1 = ChaCha20-Poly1305 via OpenSSL 3) in native non-pageable memory straight to VRAM and immediately wipes plaintext (Audit H08, I03).
    /// </summary>
    public static unsafe MxStatus BufUploadEncryptedAead(
        MxContextHandle context,
        IntPtr dstDevice,
        int algorithm,
        ReadOnlySpan<byte> ciphertext,
        ReadOnlySpan<byte> key32,
        ReadOnlySpan<byte> nonce12,
        ReadOnlySpan<byte> tag16)
    {
        if (ciphertext.IsEmpty || key32.Length != 32 || nonce12.Length != 12 || tag16.Length != 16)
        {
            return MxStatus.InvalidArgument;
        }
        fixed (byte* pCt = ciphertext)
        fixed (byte* pKey = key32)
        fixed (byte* pNonce = nonce12)
        fixed (byte* pTag = tag16)
        {
            return NativeBufUploadEncryptedAead(context, dstDevice, algorithm, pCt, (ulong)ciphertext.Length, pKey, pNonce, pTag);
        }
    }

    /// <summary>Decrypts an authenticated ChaCha20-Poly1305 weight payload via OS OpenSSL 3 directly to VRAM and wipes plaintext (Audit H08, I03).</summary>
    public static unsafe MxStatus BufUploadEncryptedChaCha20(
        MxContextHandle context,
        IntPtr dstDevice,
        ReadOnlySpan<byte> ciphertext,
        ReadOnlySpan<byte> key32,
        ReadOnlySpan<byte> nonce12,
        ReadOnlySpan<byte> tag16) =>
        BufUploadEncryptedAead(context, dstDevice, 1, ciphertext, key32, nonce12, tag16);

    /// <summary>Verifies an Ed25519 signature via audited OS OpenSSL 3 <c>EVP_PKEY_ED25519</c> (Audit I03).</summary>
    public static unsafe MxStatus CryptoEd25519Verify(
        ReadOnlySpan<byte> pubkey32,
        ReadOnlySpan<byte> message,
        ReadOnlySpan<byte> sig64,
        out bool valid)
    {
        valid = false;
        if (pubkey32.Length != 32 || sig64.Length != 64) return MxStatus.InvalidArgument;
        fixed (byte* pPub = pubkey32)
        fixed (byte* pMsg = message)
        fixed (byte* pSig = sig64)
        {
            MxStatus st = NativeCryptoEd25519Verify(pPub, pMsg, (ulong)message.Length, pSig, out int v);
            valid = st == MxStatus.Ok && v != 0;
            return st;
        }
    }

    /// <summary>Zero-fills a GPU device buffer asynchronously on the compute stream with zero host allocation (Audit G04).</summary>
    public static MxStatus BufMemsetZeroAsync(MxContextHandle context, IntPtr dstDevice, ulong bytes) =>
        NativeBufMemsetZeroAsync(context, dstDevice, bytes);

    /// <summary>Computes deterministic FP32 linear combination <c>dst = wa*a + wb*b + wc*c</c> on GPU (Audit G05).</summary>
    public static MxStatus SamplerLinearCombineF32(
        MxContextHandle context, IntPtr dstF32, IntPtr aF32, float wa, IntPtr bF32, float wb, IntPtr cF32, float wc, long count) =>
        NativeSamplerLinearCombineF32(context, dstF32, aF32, wa, bF32, wb, cF32, wc, count);

    /// <summary>Dynamically loads a plugin native C++/CUDA op library and invokes <c>mx_plugin_register_ops</c> (Audit D03).</summary>
    public static MxStatus LoadNativeOpLibrary(string libraryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(libraryPath);
        return NativeLoadNativeOpLibrary(libraryPath);
    }

    /// <summary>Loads a PTX module into the active CUDA context via CUDA Driver API (Audit D04).</summary>
    public static unsafe MxStatus PtxModuleLoad(MxContextHandle context, string moduleId, ReadOnlySpan<byte> ptxBytes)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(moduleId);
        if (ptxBytes.IsEmpty) return MxStatus.InvalidArgument;
        fixed (byte* ptr = ptxBytes)
        {
            return NativePtxModuleLoad(context, moduleId, (IntPtr)ptr, (ulong)ptxBytes.Length);
        }
    }

    /// <summary>Appends a tiled shared-memory 2D transpose op (ABI v2 <c>mx_plan_add_layout</c>, variant Transpose2D).</summary>
    public static MxStatus PlanAddTranspose2d(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr y,
        int rows,
        int cols,
        MxDType inDType,
        MxDType outDType,
        int segmentId = 0)
    {
        var desc = new MxTranspose2dDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxTranspose2dDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            InDType = (int)inDType,
            OutDType = (int)outDType,
            Rows = rows,
            Cols = cols,
            X = x,
            Out = y,
        };
        MxLayoutDesc v2 = MxAbiV2.LayoutTranspose2D(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a channel-broadcast add op (ABI v2 <c>mx_plan_add_binary</c>, variant BroadcastAddCh).</summary>
    public static MxStatus PlanAddBroadcastAddCh(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr bias,
        IntPtr y,
        int channels,
        int hw,
        MxDType dtype,
        int segmentId = 0)
    {
        var desc = new MxBroadcastAddChDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxBroadcastAddChDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)dtype,
            Channels = channels,
            Hw = hw,
            X = x,
            Bias = bias,
            Out = y,
        };
        MxBinaryDesc v2 = MxAbiV2.BinaryBroadcastAddCh(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends an in-graph dtype cast op (ABI v2 <c>mx_plan_add_activation</c>, variant Cast).</summary>
    public static MxStatus PlanAddCast(
        MxPlanHandle plan,
        IntPtr src,
        IntPtr dst,
        long count,
        MxDType inDType,
        MxDType outDType,
        int segmentId = 0)
    {
        var desc = new MxCastDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxCastDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            InDType = (int)inDType,
            OutDType = (int)outDType,
            Count = count,
            X = src,
            Out = dst,
        };
        MxActivationDesc v2 = MxAbiV2.ActivationCast(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a 2D broadcast elementwise binary op (ABI v2 <c>mx_plan_add_binary</c>, variant ElemBc).</summary>
    public static MxStatus PlanAddElemBinaryBc(
        MxPlanHandle plan,
        IntPtr a,
        IntPtr b,
        IntPtr y,
        int rows,
        int cols,
        MxDType dtype,
        int opCode,
        int bcMode,
        int segmentId = 0)
    {
        var desc = new MxElemBinaryBcDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemBinaryBcDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)dtype,
            Rows = rows,
            Cols = cols,
            OpCode = opCode,
            BcMode = bcMode,
            A = a,
            B = b,
            Out = y,
        };
        MxBinaryDesc v2 = MxAbiV2.BinaryElemBc(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends a device-to-device byte copy op (ABI v2 <c>mx_plan_add_layout</c>, variant Copy).</summary>
    public static MxStatus PlanAddCopy(
        MxPlanHandle plan,
        IntPtr src,
        IntPtr dst,
        ulong bytes,
        int segmentId = 0)
    {
        var desc = new MxCopyDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxCopyDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            Bytes = bytes,
            X = src,
            Out = dst,
        };
        MxLayoutDesc v2 = MxAbiV2.LayoutCopy(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a row-wise softmax op (ABI v2 <c>mx_plan_add_activation</c>, variant Softmax).</summary>
    public static MxStatus PlanAddSoftmax(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr y,
        int rows,
        int cols,
        MxDType dtype,
        int segmentId = 0)
    {
        var desc = new MxSoftmaxDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSoftmaxDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)dtype,
            Rows = rows,
            Cols = cols,
            X = x,
            Out = y,
        };
        MxActivationDesc v2 = MxAbiV2.ActivationSoftmax(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a general N-D permute op (ABI v2 <c>mx_plan_add_layout</c>, variant Permute; rank 1..8).</summary>
    public static unsafe MxStatus PlanAddPermute(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr y,
        int rank,
        ReadOnlySpan<int> inShape,
        ReadOnlySpan<int> perm,
        MxDType inDType,
        MxDType outDType,
        int segmentId = 0)
    {
        if (rank < 1 || rank > 8 || inShape.Length < rank || perm.Length < rank)
            return MxStatus.InvalidArgument;
        var desc = new MxPermuteDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxPermuteDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            InDType = (int)inDType,
            OutDType = (int)outDType,
            Rank = rank,
            X = x,
            Out = y,
        };
        for (int i = 0; i < rank; i++)
        {
            desc.InShape[i] = inShape[i];
            desc.Perm[i] = perm[i];
        }
        MxLayoutDesc v2 = MxAbiV2.LayoutPermute(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a general N-D strided slice op (ABI v2 <c>mx_plan_add_layout</c>, variant Slice; rank 1..8).</summary>
    public static unsafe MxStatus PlanAddSlice(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr y,
        int rank,
        ReadOnlySpan<int> inShape,
        ReadOnlySpan<int> outShape,
        ReadOnlySpan<int> starts,
        ReadOnlySpan<int> steps,
        MxDType dtype,
        int segmentId = 0)
    {
        if (rank < 1 || rank > 8 || inShape.Length < rank || outShape.Length < rank ||
            starts.Length < rank || steps.Length < rank)
            return MxStatus.InvalidArgument;
        var desc = new MxSliceDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSliceDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)dtype,
            Rank = rank,
            X = x,
            Out = y,
        };
        for (int i = 0; i < rank; i++)
        {
            desc.InShape[i] = inShape[i];
            desc.OutShape[i] = outShape[i];
            desc.Starts[i] = starts[i];
            desc.Steps[i] = steps[i];
        }
        MxLayoutDesc v2 = MxAbiV2.LayoutSlice(in desc);
        return NativePlanAddLayoutDesc(plan, in v2);
    }

    /// <summary>Appends a general N-D broadcast elementwise binary op (ABI v2 <c>mx_plan_add_binary</c>, variant ElemNd; rank 1..8).</summary>
    public static unsafe MxStatus PlanAddElemBinaryNd(
        MxPlanHandle plan,
        IntPtr a,
        IntPtr b,
        IntPtr y,
        int rank,
        ReadOnlySpan<int> aShape,
        ReadOnlySpan<int> bShape,
        ReadOnlySpan<int> outShape,
        MxDType dtype,
        int opCode,
        int segmentId = 0)
    {
        if (rank < 1 || rank > 8 || aShape.Length < rank || bShape.Length < rank || outShape.Length < rank)
            return MxStatus.InvalidArgument;
        var desc = new MxElemBinaryNdDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemBinaryNdDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)dtype,
            OpCode = opCode,
            Rank = rank,
            A = a,
            B = b,
            Out = y,
        };
        for (int i = 0; i < rank; i++)
        {
            desc.AShape[i] = aShape[i];
            desc.BShape[i] = bShape[i];
            desc.OutShape[i] = outShape[i];
        }
        MxBinaryDesc v2 = MxAbiV2.BinaryElemNd(in desc);
        return NativePlanAddBinaryDesc(plan, in v2);
    }

    /// <summary>Appends a sinusoidal timestep embedding op (ABI v2 <c>mx_plan_add_embedding</c>, variant Sincos; FP32 only).</summary>
    public static MxStatus PlanAddSincosEmbedding(
        MxPlanHandle plan,
        IntPtr positionsF32,
        IntPtr outF32,
        int count,
        int dim,
        bool flipSinToCos,
        int segmentId = 0)
    {
        var desc = new MxSincosEmbeddingDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSincosEmbeddingDesc>(),
            AbiVersion = ExpectedAbiVersion,
            SegmentId = segmentId,
            DType = (int)MxDType.F32,
            Count = count,
            Dim = dim,
            FlipSinToCos = flipSinToCos ? 1 : 0,
            X = positionsF32,
            Out = outF32,
        };
        MxEmbeddingDesc v2 = MxAbiV2.EmbeddingSincos(in desc);
        return NativePlanAddEmbeddingDesc(plan, in v2);
    }

    /// <summary>Appends a QuickGELU activation op (ABI v2 <c>mx_plan_add_activation</c>, variant QuickGelu; BF16 or F32 only).</summary>
    public static MxStatus PlanAddQuickGelu(
        MxPlanHandle plan,
        IntPtr x,
        IntPtr y,
        long count,
        MxDType dtype,
        int segmentId = 0)
    {
        var desc = new MxElemUnaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
            AbiVersion = ExpectedAbiVersion,
            DType = dtype,
            SegmentId = segmentId,
            Count = count,
            X = x,
            Out = y,
        };
        MxActivationDesc v2 = MxAbiV2.ActivationQuickGelu(in desc);
        return NativePlanAddActivationDesc(plan, in v2);
    }

    /// <summary>Appends a registered custom native op to a Plan (Audit D03).</summary>
    public static unsafe MxStatus PlanAddCustomOp(
        MxPlanHandle plan,
        string opName,
        ReadOnlySpan<IntPtr> buffers,
        ReadOnlySpan<byte> userData = default,
        int segmentId = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(opName);
        if (buffers.Length > 16) return MxStatus.InvalidArgument;
        byte[] nameUtf8 = System.Text.Encoding.UTF8.GetBytes(opName + "\0");
        fixed (byte* namePtr = nameUtf8)
        fixed (byte* dataPtr = userData)
        {
            var desc = new MxCustomOpDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCustomOpDesc>(),
                AbiVersion = ExpectedAbiVersion,
                OpName = (IntPtr)namePtr,
                SegmentId = segmentId,
                NumBuffers = (uint)buffers.Length,
                UserData = userData.IsEmpty ? IntPtr.Zero : (IntPtr)dataPtr,
                UserDataSize = (ulong)userData.Length,
            };
            for (int i = 0; i < buffers.Length; i++) desc.Buffers[i] = buffers[i].ToInt64();
            return NativePlanAddCustomOp(plan, in desc);
        }
    }

    /// <summary>Appends a PTX kernel launch op to a Plan (captured inside CUDA Graphs, Audit D04).</summary>
    public static unsafe MxStatus PlanAddPtxKernel(
        MxPlanHandle plan,
        string moduleId,
        string kernelName,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemBytes,
        ReadOnlySpan<IntPtr> buffers,
        ReadOnlySpan<byte> scalarArgs = default,
        ReadOnlySpan<uint> scalarArgSizes = default,
        int segmentId = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(moduleId);
        ArgumentException.ThrowIfNullOrWhiteSpace(kernelName);
        if (buffers.Length > 16 || scalarArgSizes.Length > 8) return MxStatus.InvalidArgument;
        byte[] modUtf8 = System.Text.Encoding.UTF8.GetBytes(moduleId + "\0");
        byte[] fnUtf8 = System.Text.Encoding.UTF8.GetBytes(kernelName + "\0");
        fixed (byte* modPtr = modUtf8)
        fixed (byte* fnPtr = fnUtf8)
        fixed (byte* scalarPtr = scalarArgs)
        {
            var desc = new MxPtxKernelDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxPtxKernelDesc>(),
                AbiVersion = ExpectedAbiVersion,
                ModuleId = (IntPtr)modPtr,
                KernelName = (IntPtr)fnPtr,
                GridX = gridX,
                GridY = gridY,
                GridZ = gridZ,
                BlockX = blockX,
                BlockY = blockY,
                BlockZ = blockZ,
                SharedMemBytes = sharedMemBytes,
                SegmentId = segmentId,
                NumBuffers = (uint)buffers.Length,
                ScalarArgs = scalarArgs.IsEmpty ? IntPtr.Zero : (IntPtr)scalarPtr,
                ScalarArgCount = (uint)scalarArgSizes.Length,
            };
            for (int i = 0; i < buffers.Length; i++) desc.Buffers[i] = buffers[i].ToInt64();
            for (int i = 0; i < scalarArgSizes.Length; i++) desc.ScalarArgSizes[i] = scalarArgSizes[i];
            return NativePlanAddPtxKernel(plan, in desc);
        }
    }

    /// <summary>Compiles a Plan and optionally captures a CUDA Graph.</summary>
    public static MxStatus PlanCompile(MxPlanHandle plan, bool enableCudaGraph = true) =>
        NativePlanCompile(plan, enableCudaGraph ? 1 : 0);

    /// <summary>Queries compiled Plan metadata.</summary>
    public static MxStatus PlanGetInfo(MxPlanHandle plan, ref MxPlanInfo info) => NativePlanGetInfo(plan, ref info);

    /// <summary>Executes a compiled Plan on the context stream (zero allocations on hot path).</summary>
    public static MxStatus PlanRun(MxPlanHandle plan) => NativePlanRun(plan);

    [LibraryImport(LibraryName, EntryPoint = "mx_event_create")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeEventCreate(MxContextHandle context, out IntPtr ev);

    [LibraryImport(LibraryName, EntryPoint = "mx_event_destroy")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeEventDestroy(MxContextHandle context, IntPtr ev);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_record_event")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxRecordEvent(MxContextHandle context, IntPtr ev);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_wait_event")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCtxWaitEvent(MxContextHandle context, IntPtr ev);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_record_event")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCommRecordEvent(MxCommHandle comm, int rank, IntPtr ev);

    [LibraryImport(LibraryName, EntryPoint = "mx_comm_wait_event")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeCommWaitEvent(MxCommHandle comm, int rank, IntPtr ev);

    /// <summary>Creates a lightweight zero-timing GPU CUDA event on <paramref name="context"/> (Audit J03).</summary>
    public static MxStatus EventCreate(MxContextHandle context, out IntPtr ev) => NativeEventCreate(context, out ev);

    /// <summary>Destroys a GPU CUDA event created on <paramref name="context"/> (Audit J03).</summary>
    public static MxStatus EventDestroy(MxContextHandle context, IntPtr ev) => NativeEventDestroy(context, ev);

    /// <summary>Records <paramref name="ev"/> on <paramref name="context"/>'s compute stream without host blocking (Audit J03).</summary>
    public static MxStatus CtxRecordEvent(MxContextHandle context, IntPtr ev) => NativeCtxRecordEvent(context, ev);

    /// <summary>Makes <paramref name="context"/>'s compute stream wait on <paramref name="ev"/> without host blocking (Audit J03).</summary>
    public static MxStatus CtxWaitEvent(MxContextHandle context, IntPtr ev) => NativeCtxWaitEvent(context, ev);

    /// <summary>Records <paramref name="ev"/> on <paramref name="comm"/> rank stream without host blocking (Audit J03).</summary>
    public static MxStatus CommRecordEvent(MxCommHandle comm, int rank, IntPtr ev) => NativeCommRecordEvent(comm, rank, ev);

    /// <summary>Makes <paramref name="comm"/> rank stream wait on <paramref name="ev"/> without host blocking (Audit J03).</summary>
    public static MxStatus CommWaitEvent(MxCommHandle comm, int rank, IntPtr ev) => NativeCommWaitEvent(comm, rank, ev);

    /// <summary>Returns the thread-local last error message as a managed string.</summary>
    public static string GetLastError()
    {
        IntPtr ptr = NativeGetLastErrorPtr();
        return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
    }

    private static readonly object s_resolverLock = new();
    private static bool s_resolverRegistered;

    /// <summary>Registers an explicit native library resolver for a specific directory (idempotent, thread-safe, AGENTS.md §11).</summary>
    public static void SetNativeLibrarySearchPath(string nativeLibraryFullPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nativeLibraryFullPath);
        lock (s_resolverLock)
        {
            if (s_resolverRegistered) return;
            NativeLibrary.SetDllImportResolver(
                typeof(MxNativeMethods).Assembly,
                (name, _, _) => name == LibraryName ? NativeLibrary.Load(nativeLibraryFullPath) : IntPtr.Zero);
            s_resolverRegistered = true;
        }
    }
}
