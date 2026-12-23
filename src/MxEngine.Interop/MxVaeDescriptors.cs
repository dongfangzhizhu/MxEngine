using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>VAE BN denorm + 2x2 unpatchify descriptor matching <c>mx_vae_unpatch_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxVaeUnpatchDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Patchified latent height.</summary>
    public int H;
    /// <summary>Patchified latent width.</summary>
    public int W;
    /// <summary>1 if input is [H*W, 128], 0 if [128, H, W].</summary>
    public int LayoutTokens;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>BatchNorm epsilon (1e-4).</summary>
    public float BnEps;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input 128-channel latent buffer.</summary>
    public IntPtr X;
    /// <summary>BN running mean [128].</summary>
    public IntPtr BnMean;
    /// <summary>BN running var [128].</summary>
    public IntPtr BnVar;
    /// <summary>Output [32, 2H, 2W] NCHW buffer.</summary>
    public IntPtr OutNchw;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>GroupNorm + optional SiLU descriptor matching <c>mx_groupnorm_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxGroupNormDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Channel count.</summary>
    public int C;
    /// <summary>Spatial height.</summary>
    public int H;
    /// <summary>Spatial width.</summary>
    public int W;
    /// <summary>Number of groups (e.g. 32).</summary>
    public int NumGroups;
    /// <summary>1 to fuse SiLU after GroupNorm.</summary>
    public int ApplySilu;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Normalization epsilon (1e-6).</summary>
    public float Eps;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input NCHW buffer.</summary>
    public IntPtr X;
    /// <summary>Weight buffer [C].</summary>
    public IntPtr Weight;
    /// <summary>Bias buffer [C].</summary>
    public IntPtr Bias;
    /// <summary>Output NCHW buffer.</summary>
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

/// <summary>FP32 Conv2d NCHW descriptor matching <c>mx_conv2d_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConv2dDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Input channels.</summary>
    public int CIn;
    /// <summary>Output channels.</summary>
    public int COut;
    /// <summary>Spatial height.</summary>
    public int H;
    /// <summary>Spatial width.</summary>
    public int W;
    /// <summary>Kernel size (1 or 3).</summary>
    public int KSize;
    /// <summary>Padding (0 or 1).</summary>
    public int Pad;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input NCHW buffer.</summary>
    public IntPtr X;
    /// <summary>Weight buffer [COut, CIn, K, K].</summary>
    public IntPtr Weight;
    /// <summary>Optional bias buffer [COut].</summary>
    public IntPtr Bias;
    /// <summary>Output NCHW buffer.</summary>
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

/// <summary>Nearest-neighbor 2x upsample descriptor matching <c>mx_upsample2x_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxUpsample2xDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Channel count.</summary>
    public int C;
    /// <summary>Input height.</summary>
    public int H;
    /// <summary>Input width.</summary>
    public int W;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input NCHW buffer.</summary>
    public IntPtr X;
    /// <summary>Output [C, 2H, 2W] NCHW buffer.</summary>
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

/// <summary>Wan 2.2 / Qwen-Image 2.1 residual VAE stage shortcut descriptor matching <c>mx_vae_res_shortcut_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxVaeResShortcutDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>0 = AvgDown2D, 1 = DupUp2D.</summary>
    public int Mode;
    /// <summary>Input channel count.</summary>
    public int CIn;
    /// <summary>Output channel count.</summary>
    public int COut;
    /// <summary>Input height.</summary>
    public int HIn;
    /// <summary>Input width.</summary>
    public int WIn;
    /// <summary>Spatial factor (1 or 2).</summary>
    public int FactorS;
    /// <summary>Temporal factor (1 or 2).</summary>
    public int FactorT;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input FP32 [CIn, HIn, WIn] buffer.</summary>
    public IntPtr X;
    /// <summary>Output FP32 [COut, HOut, WOut] buffer.</summary>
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

/// <summary>VAE single-head spatial self-attention descriptor matching <c>mx_vae_attn_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxVaeAttnDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Channel count.</summary>
    public int C;
    /// <summary>Spatial sequence length (H * W).</summary>
    public int SpatialLen;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Query [C, S] buffer.</summary>
    public IntPtr Q;
    /// <summary>Key [C, S] buffer.</summary>
    public IntPtr K;
    /// <summary>Value [C, S] buffer.</summary>
    public IntPtr V;
    /// <summary>Output [C, S] buffer.</summary>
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

/// <summary>NCHW [-1,1] to NHWC [0,1] RGB conversion descriptor matching <c>mx_nchw_to_nhwc_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxNchwToNhwcDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Image height.</summary>
    public int H;
    /// <summary>Image width.</summary>
    public int W;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public uint ReservedU32;
    /// <summary>Input [3, H, W] buffer.</summary>
    public IntPtr XNchw;
    /// <summary>Output [H, W, 3] buffer in [0, 1] sRGB.</summary>
    public IntPtr YNhwc;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Native FP8 E4M3 / E5M2 dequantization descriptor matching <c>mx_dequant_fp8_desc</c> (Audit F02).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantFp8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Source FP8 dtype (<see cref="MxDType.Fp8E4M3"/> or <see cref="MxDType.Fp8E5M2"/>).</summary>
    public MxDType Fp8DType;
    /// <summary>Scale mode: 0 = none, 1 = scalar F32[1], 2 = per-row F32[rows].</summary>
    public int ScaleMode;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Number of columns.</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public int ReservedI32;
    /// <summary>Input FP8 device buffer.</summary>
    public IntPtr SrcFp8;
    /// <summary>Optional FP32 scale device buffer.</summary>
    public IntPtr ScaleF32;
    /// <summary>Output BF16 device buffer.</summary>
    public IntPtr OutBf16;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Unified GGUF community dequantization descriptor matching <c>mx_dequant_gguf_desc</c> (Audit F05).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantGgufDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>GGML quant type id (2=Q4_0, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K).</summary>
    public int GgmlType;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Number of quantized blocks / super-blocks.</summary>
    public long NumBlocks;
    /// <summary>Input raw quantized bytes device buffer.</summary>
    public IntPtr Blocks;
    /// <summary>Output BF16 device buffer.</summary>
    public IntPtr OutBf16;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Wan 2.1 causal 2× temporal pixel-unshuffle descriptor matching <c>mx_time_unshuffle_2x_desc</c> (Audit F06).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxTimeUnshuffle2xDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output channel count C (input has 2*C channels).</summary>
    public int COut;
    /// <summary>Input temporal frame count T_in (output has 2*T_in - 1 frames).</summary>
    public int TIn;
    /// <summary>Spatial height H.</summary>
    public int H;
    /// <summary>Spatial width W.</summary>
    public int W;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved alignment padding.</summary>
    public int ReservedI32;
    /// <summary>Input BF16 buffer [2*C, T_in, H, W].</summary>
    public IntPtr X;
    /// <summary>Output BF16 buffer [C, 2*T_in - 1, H, W].</summary>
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
