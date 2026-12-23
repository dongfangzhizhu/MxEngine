using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>Fused register-level W8A16 FP8 GEMM descriptor matching <c>mx_fused_w8a16_fp8_gemm_desc</c> (Audit H04).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFusedW8A16Fp8GemmDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>FP8 weight dtype (<c>MxDType.Fp8E4M3</c> or <c>Fp8E5M2</c>).</summary>
    public MxDType Fp8DType;
    /// <summary>0=none, 1=scalar, 2=per-row, 3=128x128 blockwise.</summary>
    public int ScaleMode;
    /// <summary>Rows of A and C.</summary>
    public int M;
    /// <summary>Rows of B (cols of C).</summary>
    public int N;
    /// <summary>Inner K dimension.</summary>
    public int K;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Alpha scalar.</summary>
    public float Alpha;
    /// <summary>Beta scalar.</summary>
    public float Beta;
    /// <summary>BF16 A [M, K] buffer.</summary>
    public IntPtr ABf16;
    /// <summary>FP8 B [N, K] buffer.</summary>
    public IntPtr BFp8;
    /// <summary>Optional F32 scale buffer.</summary>
    public IntPtr BScaleF32;
    /// <summary>BF16 C [M, N] buffer.</summary>
    public IntPtr CBf16;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Fused register-level W4A16 AWQ/GPTQ INT4 GEMM descriptor matching <c>mx_w4a16_gemm_desc</c> (Audit H04).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxW4A16GemmDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>0 = AWQ, 1 = GPTQ.</summary>
    public int Format;
    /// <summary>Quantization group size (e.g. 32, 64, 128).</summary>
    public int GroupSize;
    /// <summary>Rows of A and C.</summary>
    public int M;
    /// <summary>Rows of B (cols of C).</summary>
    public int N;
    /// <summary>Inner K dimension (multiple of 8).</summary>
    public int K;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>BF16 A [M, K] buffer.</summary>
    public IntPtr ABf16;
    /// <summary>Packed U32 qweight [N, K/8] buffer.</summary>
    public IntPtr QWeightU32;
    /// <summary>BF16 group scales [N, ceil(K/GroupSize)] buffer.</summary>
    public IntPtr ScalesBf16;
    /// <summary>Optional packed U32 qzeros buffer.</summary>
    public IntPtr QZerosU32;
    /// <summary>BF16 C [M, N] buffer.</summary>
    public IntPtr CBf16;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>CUDA IPC 64-byte opaque cross-process GPU memory handle matching <c>mx_ipc_mem_handle</c> (Audit H02).</summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct MxIpcMemHandle
{
    /// <summary>Raw 64-byte CUDA IPC handle bytes.</summary>
    public fixed byte Bytes[64];

    /// <summary>Copies the 64-byte handle into a managed array.</summary>
    public byte[] ToByteArray()
    {
        byte[] dst = new byte[64];
        fixed (byte* src = Bytes)
        {
            Marshal.Copy((IntPtr)src, dst, 0, 64);
        }
        return dst;
    }

    /// <summary>Constructs a handle struct from a 64-byte managed array.</summary>
    public static MxIpcMemHandle FromByteArray(ReadOnlySpan<byte> src)
    {
        if (src.Length != 64) throw new ArgumentException("CUDA IPC handle must be exactly 64 bytes.", nameof(src));
        MxIpcMemHandle h = default;
        for (int i = 0; i < 64; i++) h.Bytes[i] = src[i];
        return h;
    }
}

/// <summary>SafeHandle wrapping an opaque multi-GPU collective communication group (<c>mx_comm</c>, Audit H03).</summary>
public sealed class MxCommHandle : SafeHandle
{
    /// <summary>Creates an uninitialized communication group handle.</summary>
    public MxCommHandle() : base(IntPtr.Zero, ownsHandle: true) { }

    /// <inheritdoc />
    public override bool IsInvalid => handle == IntPtr.Zero;

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        if (handle != IntPtr.Zero)
        {
            MxNativeMethods.CommDestroy(handle);
            handle = IntPtr.Zero;
        }
        return true;
    }
}
