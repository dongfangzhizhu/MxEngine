using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>Fused FWHT-256 + per-row symmetric INT8 quantization descriptor matching <c>mx_fwht256_quant_i8_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFwht256QuantI8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Input tensor dtype (BF16 or F32).</summary>
    public MxDType InDType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns (multiple of 256, max 8192).</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>Output INT8 buffer.</summary>
    public IntPtr OutI8;
    /// <summary>Output F32 per-row scale buffer [rows].</summary>
    public IntPtr OutScale;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Fused (1+weight) RMSNorm (FP32) + FWHT-256 + per-row INT8 quantization descriptor.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFwht256QuantI8RmsNormDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns (multiple of 256, max 8192).</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>RMSNorm epsilon.</summary>
    public float Eps;
    /// <summary>Input BF16 buffer [rows, cols].</summary>
    public IntPtr X;
    /// <summary>Raw BF16 norm weight [cols] (zero-centered, kernel adds 1).</summary>
    public IntPtr NormWeight;
    /// <summary>Output INT8 buffer [rows, cols].</summary>
    public IntPtr OutI8;
    /// <summary>Output F32 per-row scale buffer [rows].</summary>
    public IntPtr OutScale;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Fused SwiGLU (FP32) + FWHT-256 + per-row INT8 quantization descriptor.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFwht256QuantI8SwigluDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns (multiple of 256, max 8192).</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>BF16 gate buffer [rows, cols].</summary>
    public IntPtr Gate;
    /// <summary>BF16 up buffer [rows, cols].</summary>
    public IntPtr Up;
    /// <summary>Output INT8 buffer [rows, cols].</summary>
    public IntPtr OutI8;
    /// <summary>Output F32 per-row scale buffer [rows].</summary>
    public IntPtr OutScale;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>INT32 GEMM output dequantization descriptor matching <c>mx_dequant_i32_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantI32Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output tensor dtype (BF16 or F32).</summary>
    public MxDType OutDType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns.</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input INT32 GEMM accumulator buffer.</summary>
    public IntPtr CI32;
    /// <summary>Input F32 per-row activation scale buffer [rows].</summary>
    public IntPtr XScale;
    /// <summary>Input F32 per-column weight scale buffer [cols].</summary>
    public IntPtr WScale;
    /// <summary>Output dequantized buffer.</summary>
    public IntPtr Out;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Native Ada/Hopper FP8 Tensor Core GEMM descriptor matching <c>mx_fp8_gemm_desc</c> (Audit G02).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFp8GemmDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Input A dtype (FP8_E4M3 or FP8_E5M2).</summary>
    public MxDType DTypeA;
    /// <summary>Input B dtype (FP8_E4M3 or FP8_E5M2).</summary>
    public MxDType DTypeB;
    /// <summary>Output C dtype (BF16, F16, or F32).</summary>
    public MxDType DTypeC;
    /// <summary>Rows of A and C (multiple of 16).</summary>
    public int M;
    /// <summary>Columns of C / rows of B (multiple of 16).</summary>
    public int N;
    /// <summary>Inner dimension (multiple of 16).</summary>
    public int K;
    /// <summary>Scalar alpha.</summary>
    public float Alpha;
    /// <summary>Scalar beta.</summary>
    public float Beta;
    /// <summary>1 to enable Ada/Hopper fast accumulation.</summary>
    public int FastAccum;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input FP8 activation matrix [M, K].</summary>
    public IntPtr A;
    /// <summary>Input FP8 weight matrix [N, K].</summary>
    public IntPtr B;
    /// <summary>Output matrix [M, N].</summary>
    public IntPtr C;
    /// <summary>Optional device F32[1] dequantization scale for A.</summary>
    public IntPtr AScaleF32;
    /// <summary>Optional device F32[1] dequantization scale for B.</summary>
    public IntPtr BScaleF32;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Dynamic BF16 -> OCP FP8 E4M3FN quantization descriptor matching <c>mx_quant_fp8_desc</c> (Audit G02).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxQuantFp8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Matrix rows.</summary>
    public int Rows;
    /// <summary>Matrix cols.</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment field.</summary>
    public int ReservedI32;
    /// <summary>Input BF16 buffer [rows, cols].</summary>
    public IntPtr SrcBf16;
    /// <summary>Output FP8_E4M3 buffer [rows, cols].</summary>
    public IntPtr OutFp8;
    /// <summary>Output device F32[1] dequant scale (absmax / 448.0f).</summary>
    public IntPtr OutScaleF32;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}
