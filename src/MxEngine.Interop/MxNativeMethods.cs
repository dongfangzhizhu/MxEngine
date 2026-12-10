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
/// Low-level P/Invoke bindings for <c>mxengine_native</c> (AGENTS.md C-02, C-10, A-08).
/// </summary>
public static partial class MxNativeMethods
{
    /// <summary>Expected L0 ABI version (0.1).</summary>
    public const uint ExpectedAbiVersion = (0u << 16) | 1u;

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

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_create")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static partial MxStatus NativeContextCreate(in MxCtxOptions options, out MxContextHandle context);

    [LibraryImport(LibraryName, EntryPoint = "mx_ctx_destroy")]
    [UnmanagedCallConv(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    internal static partial MxStatus ContextDestroy(IntPtr context);

    /// <summary>Returns the compiled L0 ABI version.</summary>
    public static uint GetAbiVersion() => NativeGetAbiVersion();

    /// <summary>Queries CUDA device metadata for startup self-check.</summary>
    public static MxStatus DeviceQuery(int deviceIndex, ref MxDeviceInfo info) => NativeDeviceQuery(deviceIndex, ref info);

    /// <summary>Creates a new L0 execution context.</summary>
    public static MxStatus ContextCreate(in MxCtxOptions options, out MxContextHandle context) => NativeContextCreate(in options, out context);

    /// <summary>Returns the thread-local last error message as a managed string.</summary>
    public static string GetLastError()
    {
        IntPtr ptr = NativeGetLastErrorPtr();
        return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
    }
}
