using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>RMSNorm + optional AdaLN modulation descriptor matching <c>mx_rmsnorm_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxRmsNormDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Hidden dimension per row.</summary>
    public int HiddenDim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Normalization epsilon.</summary>
    public float Eps;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>Weight buffer.</summary>
    public IntPtr Weight;
    /// <summary>Optional AdaLN shift buffer.</summary>
    public IntPtr Shift;
    /// <summary>Optional AdaLN scale buffer.</summary>
    public IntPtr Scale;
    /// <summary>Output buffer.</summary>
    public IntPtr Y;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Residual + gate descriptor matching <c>mx_residual_gate_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxResidualGateDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Hidden dimension per row.</summary>
    public int HiddenDim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Base input buffer.</summary>
    public IntPtr X;
    /// <summary>Residual buffer.</summary>
    public IntPtr Residual;
    /// <summary>Gate vector buffer.</summary>
    public IntPtr Gate;
    /// <summary>Output buffer.</summary>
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

/// <summary>MOSS-Image _situ split activation descriptor matching <c>mx_situ_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSituDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>FFN intermediate dimension (half of up_gate width).</summary>
    public int FfnDim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Concatenated [hidden, gate] buffer.</summary>
    public IntPtr UpGate;
    /// <summary>Output buffer.</summary>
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

/// <summary>Fused QKV split descriptor matching <c>mx_split_qkv_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSplitQkvDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Sequence length.</summary>
    public int Rows;
    /// <summary>Model hidden dimension (one third of qkv width).</summary>
    public int Dim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Fused QKV buffer.</summary>
    public IntPtr Qkv;
    /// <summary>Output Q buffer.</summary>
    public IntPtr Q;
    /// <summary>Output K buffer.</summary>
    public IntPtr K;
    /// <summary>Output V buffer.</summary>
    public IntPtr V;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>4D RoPE application descriptor matching <c>mx_rope_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxRopeDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Number of attention heads.</summary>
    public int NumHeads;
    /// <summary>Dimension per head.</summary>
    public int HeadDim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>F32 [seq_len, head_dim] sin/cos table.</summary>
    public IntPtr RopeSinCos;
    /// <summary>Output buffer.</summary>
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

/// <summary>SDPA attention descriptor matching <c>mx_sdpa_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSdpaDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Number of attention heads.</summary>
    public int NumHeads;
    /// <summary>Dimension per head.</summary>
    public int HeadDim;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Query buffer.</summary>
    public IntPtr Q;
    /// <summary>Key buffer.</summary>
    public IntPtr K;
    /// <summary>Value buffer.</summary>
    public IntPtr V;
    /// <summary>Output buffer.</summary>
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

/// <summary>Group-256 FWHT descriptor matching <c>mx_fwht256_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFwht256Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns (multiple of 256).</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>Output buffer.</summary>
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

/// <summary>Row-wise Int8 dequantization descriptor matching <c>mx_dequant_i8_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantI8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output tensor dtype.</summary>
    public MxDType OutDType;
    /// <summary>Number of output rows.</summary>
    public int Rows;
    /// <summary>Number of columns.</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Int8 weight buffer.</summary>
    public IntPtr WeightI8;
    /// <summary>F32 per-row scale buffer.</summary>
    public IntPtr WeightScale;
    /// <summary>Dequantized output buffer.</summary>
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

/// <summary>Elementwise unary op descriptor matching <c>mx_elem_unary_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxElemUnaryDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Total element count.</summary>
    public long Count;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>Output buffer.</summary>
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

/// <summary>Row-broadcast add-bias descriptor matching <c>mx_add_bias_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxAddBiasDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns.</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input buffer.</summary>
    public IntPtr X;
    /// <summary>Bias vector buffer.</summary>
    public IntPtr Bias;
    /// <summary>Output buffer.</summary>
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

/// <summary>Elementwise binary op descriptor matching <c>mx_elem_binary_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxElemBinaryDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Total element count.</summary>
    public long Count;
    /// <summary>First input buffer.</summary>
    public IntPtr A;
    /// <summary>Second input buffer.</summary>
    public IntPtr B;
    /// <summary>Output buffer.</summary>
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

/// <summary>Sequence concatenation descriptor matching <c>mx_concat_seq_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConcatSeqDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Element count in first buffer.</summary>
    public long CountA;
    /// <summary>Element count in second buffer.</summary>
    public long CountB;
    /// <summary>First buffer.</summary>
    public IntPtr A;
    /// <summary>Second buffer.</summary>
    public IntPtr B;
    /// <summary>Output buffer.</summary>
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
