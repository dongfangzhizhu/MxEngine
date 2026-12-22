#pragma warning disable CS1591 // Blittable C ABI mirror fields match mx_abi.h directly
using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>LayerNorm op descriptor matching <c>mx_layernorm_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxLayerNormDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public MxDType DType;
    public int Rows;
    public int HiddenDim;
    public int SegmentId;
    public float Eps;
    public uint ReservedU32;
    public IntPtr X;
    public IntPtr Weight;
    public IntPtr Bias;
    public IntPtr Shift;
    public IntPtr Scale;
    public IntPtr Y;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>General 1D convolution op descriptor matching <c>mx_conv1d_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConv1dDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public MxDType DType;
    public int CIn;
    public int COut;
    public int LIn;
    public int KSize;
    public int Stride;
    public int Pad;
    public int Dilation;
    public int ApplyGelu;
    public int SegmentId;
    public IntPtr X;
    public IntPtr Weight;
    public IntPtr Bias;
    public IntPtr Y;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>Multi-head cross-attention op descriptor matching <c>mx_cross_attn_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxCrossAttnDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public MxDType DType;
    public int SeqQ;
    public int SeqKv;
    public int NumHeads;
    public int HeadDim;
    public int SegmentId;
    public float Scale;
    public uint ReservedU32;
    public IntPtr Q;
    public IntPtr K;
    public IntPtr V;
    public IntPtr AttnBias;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>BigVGAN Snake activation descriptor matching <c>mx_snake_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSnakeDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Channels;
    public int Length;
    public int SegmentId;
    public int ReservedI32;
    public IntPtr X;
    public IntPtr Alpha;
    public IntPtr Y;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>GGUF Q4_K_M dequantization op descriptor matching <c>mx_dequant_q4_k_m_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantQ4KMDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public long NumBlocks;
    public int SegmentId;
    public int ReservedI32;
    public IntPtr Blocks;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>Causal 3D convolution op descriptor matching <c>mx_conv3d_causal_desc</c> (ABI v0.9).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConv3dCausalDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int CIn;
    public int COut;
    public int TLen;
    public int H;
    public int W;
    public int Kt;
    public int Kh;
    public int Kw;
    public int PadH;
    public int PadW;
    public int SegmentId;
    public int ReservedI32;
    public IntPtr X;
    public IntPtr Weight;
    public IntPtr Bias;
    public IntPtr Y;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>C ABI descriptor for <c>mx_sdpa_masked_desc</c> (Audit D13).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSdpaMaskedDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public MxDType DType;
    public int SeqLen;
    public int NumHeads;
    public int HeadDim;
    public int SegmentId;
    public int ReservedI32;
    public IntPtr Q;
    public IntPtr K;
    public IntPtr V;
    public IntPtr ValidSeqLenI32;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>C ABI descriptor for <c>mx_custom_op_desc</c> (Audit D03).</summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct MxCustomOpDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public IntPtr OpName;
    public int SegmentId;
    public uint NumBuffers;
    public fixed long Buffers[16];
    public IntPtr UserData;
    public ulong UserDataSize;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

/// <summary>C ABI descriptor for <c>mx_ptx_kernel_desc</c> (Audit D04).</summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct MxPtxKernelDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public IntPtr ModuleId;
    public IntPtr KernelName;
    public uint GridX;
    public uint GridY;
    public uint GridZ;
    public uint BlockX;
    public uint BlockY;
    public uint BlockZ;
    public uint SharedMemBytes;
    public int SegmentId;
    public uint NumBuffers;
    public fixed long Buffers[16];
    public IntPtr ScalarArgs;
    public uint ScalarArgCount;
    public fixed uint ScalarArgSizes[8];
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}
#pragma warning restore CS1591
