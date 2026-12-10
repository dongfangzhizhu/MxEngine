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
