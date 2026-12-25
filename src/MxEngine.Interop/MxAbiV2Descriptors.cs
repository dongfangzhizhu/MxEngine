using System.Runtime.InteropServices;

namespace MxEngine.Interop;

// Audit P1-2 (L0 ABI v2, MX_ABI_VERSION 0.10): managed mirrors of the 11 orthogonal primitive
// families declared in native/include/mxengine/mx_abi.h. The legacy per-op payload structs
// (MxGemmDesc, MxRmsNormDesc, ...) are unchanged and embedded as variant payloads inside the
// family unions, so every existing public PlanAdd* signature keeps its exact semantics.

/// <summary>A-34 unified quantization scheme descriptor matching <c>mx_quant_scheme_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct MxQuantSchemeDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Kind;
    public int GroupSize;
    public int ScaleMode;
    public int Format;
    public int SegmentId;
    public int ReservedI32;
    public IntPtr Scales;
    public IntPtr ScaleA;
    public IntPtr ScaleB;
    public IntPtr Zeros;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

internal enum MxQuantSchemeKind : int
{
    None = 0,
    Fp8E4M3 = 1,
    Fp8E5M2 = 2,
    Int8ConvRot = 3,
    AsymW4A8Int8 = 4,
    W4A16Awq = 5,
    W4A16Gptq = 6,
    W8A16Fp8 = 7,
    Q4KM = 8,
    Gguf = 9,
    SvdqInt4 = 10,
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxTranspose2dDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int InDType;
    public int OutDType;
    public int Rows;
    public int Cols;
    public int ReservedI32;
    public IntPtr X;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxCopyDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int ReservedI32;
    public ulong Bytes;
    public IntPtr X;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxCastDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int InDType;
    public int OutDType;
    public int ReservedI32;
    public long Count;
    public IntPtr X;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxSoftmaxDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int Rows;
    public int Cols;
    public int ReservedI32;
    public int ReservedI32_2;
    public IntPtr X;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MxPermuteDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int InDType;
    public int OutDType;
    public int Rank;
    public int ReservedI32;
    public int ReservedI32_2;
    public IntPtr X;
    public IntPtr Out;
    public fixed int InShape[8];
    public fixed int Perm[8];
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MxSliceDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int Rank;
    public int ReservedI32;
    public int ReservedI32_2;
    public int ReservedI32_3;
    public IntPtr X;
    public IntPtr Out;
    public fixed int InShape[8];
    public fixed int OutShape[8];
    public fixed int Starts[8];
    public fixed int Steps[8];
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxBroadcastAddChDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int Channels;
    public int Hw;
    public int ReservedI32;
    public int ReservedI32_2;
    public IntPtr X;
    public IntPtr Bias;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxElemBinaryBcDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int Rows;
    public int Cols;
    public int OpCode;
    public int BcMode;
    public IntPtr A;
    public IntPtr B;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MxElemBinaryNdDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int OpCode;
    public int Rank;
    public int ReservedI32;
    public int ReservedI32_2;
    public IntPtr A;
    public IntPtr B;
    public IntPtr Out;
    public fixed int AShape[8];
    public fixed int BShape[8];
    public fixed int OutShape[8];
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MxSincosEmbeddingDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int SegmentId;
    public int DType;
    public int Count;
    public int Dim;
    public int FlipSinToCos;
    public int ReservedI32;
    public IntPtr X;
    public IntPtr Out;
    public ulong Reserved0;
    public ulong Reserved1;
    public ulong Reserved2;
    public ulong Reserved3;
}

internal enum MxLinearVariant : int
{
    Dense = 0,
    Fp8 = 1,
    FusedW8A16Fp8 = 2,
    W4A16 = 3,
    LogitsBf16 = 4,
}

internal enum MxConvVariant : int
{
    Conv1D = 0,
    Conv2D = 1,
    Conv2DS2 = 2,
    Conv3DCausal = 3,
    Conv1DK4 = 4,
    Conv1DK4Stateful = 5,
    ConvTranspose2D = 6,
}

internal enum MxNormVariant : int
{
    RmsNorm = 0,
    RmsNormUnitOffset = 1,
    LayerNorm = 2,
    GroupNorm = 3,
}

internal enum MxActivationVariant : int
{
    Silu = 0,
    Gelu = 1,
    Tanh = 2,
    QuickGelu = 3,
    Cast = 4,
    Softmax = 5,
    Snake = 6,
    FoldedSnake = 7,
    Situ = 8,
    SituPair = 9,
    SwigluPair = 10,
    GegluPair = 11,
}

internal enum MxBinaryVariant : int
{
    AddBias = 0,
    AddResidual = 1,
    ResidualGate = 2,
    BroadcastAddCh = 3,
    ElemBc = 4,
    ElemNd = 5,
}

internal enum MxAttentionVariant : int
{
    Sdpa = 0,
    SdpaMasked = 1,
    GqaSdpa = 2,
    CrossAttn = 3,
    VaeAttn = 4,
    GqaAttnCache = 5,
    GqaFusedQNorm = 6,
}

internal enum MxLayoutVariant : int
{
    Transpose2D = 0,
    Permute = 1,
    Slice = 2,
    Copy = 3,
    SplitQkv = 4,
    ConcatSeq = 5,
    ConcatCols = 6,
    SeqFlip = 7,
    NchwToNhwc = 8,
    NhwcToNchw = 9,
    VaePatchify = 10,
    VaeUnpatchify = 11,
    Upsample2x = 12,
    UpsampleNearest = 13,
    CopySubmatrix = 14,
    SplitTransposeF32 = 15,
    PhaseScatterF32 = 16,
    TimeUnshuffle2X = 17,
    ResShortcut = 18,
}

internal enum MxEmbeddingVariant : int
{
    EmbedBf16 = 0,
    EmbedI8 = 1,
    Rope = 2,
    RopeInterleaved = 3,
    Sincos = 4,
}

internal enum MxQuantizeVariant : int
{
    QuantFp8 = 0,
    DequantI8 = 1,
    DequantI32 = 2,
    DequantW4A8 = 3,
    DequantFp8 = 4,
    DequantGguf = 5,
    DequantQ4KM = 6,
    SvdqInt4DequantBf16 = 7,
}

internal enum MxTransformVariant : int
{
    Fwht256 = 0,
    Fwht256QuantI8 = 1,
    Fwht256QuantI8RmsNorm = 2,
    Fwht256QuantI8Swiglu = 3,
}

internal enum MxStateVariant : int
{
    StateInject = 0,
    DeltaNet = 1,
    DeltaNetStateful = 2,
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxLinearPayload
{
    [FieldOffset(0)] public MxGemmDesc Dense;
    [FieldOffset(0)] public MxFp8GemmDesc Fp8;
    [FieldOffset(0)] public MxFusedW8A16Fp8GemmDesc FusedW8A16Fp8;
    [FieldOffset(0)] public MxW4A16GemmDesc W4A16;
    [FieldOffset(0)] public MxLogitsGemvBf16Desc LogitsBf16;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxLinearDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxQuantSchemeDesc Quant;
    public MxLinearPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxConvPayload
{
    [FieldOffset(0)] public MxConv1dDesc Conv1d;
    [FieldOffset(0)] public MxConv2dDesc Conv2d;
    [FieldOffset(0)] public MxConv3dCausalDesc Conv3dCausal;
    [FieldOffset(0)] public MxConv1dK4Desc Conv1dK4;
    [FieldOffset(0)] public MxConv1dK4StateDesc Conv1dK4State;
    [FieldOffset(0)] public MxConvTranspose2dDesc Transpose2d;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxConvDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxConvPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxNormPayload
{
    [FieldOffset(0)] public MxRmsNormDesc Rmsnorm;
    [FieldOffset(0)] public MxLayerNormDesc Layernorm;
    [FieldOffset(0)] public MxGroupNormDesc Groupnorm;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxNormDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxNormPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxActivationPayload
{
    [FieldOffset(0)] public MxElemUnaryDesc Unary;
    [FieldOffset(0)] public MxCastDesc Cast;
    [FieldOffset(0)] public MxSoftmaxDesc Softmax;
    [FieldOffset(0)] public MxSnakeDesc Snake;
    [FieldOffset(0)] public MxFoldedSnakeDesc FoldedSnake;
    [FieldOffset(0)] public MxSituDesc Situ;
    [FieldOffset(0)] public MxElemBinaryDesc Pair;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxActivationDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxActivationPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxBinaryPayload
{
    [FieldOffset(0)] public MxAddBiasDesc AddBias;
    [FieldOffset(0)] public MxElemBinaryDesc Elem;
    [FieldOffset(0)] public MxResidualGateDesc ResidualGate;
    [FieldOffset(0)] public MxBroadcastAddChDesc BroadcastAddCh;
    [FieldOffset(0)] public MxElemBinaryBcDesc ElemBc;
    [FieldOffset(0)] public MxElemBinaryNdDesc ElemNd;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxBinaryDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxBinaryPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxAttentionPayload
{
    [FieldOffset(0)] public MxSdpaDesc Sdpa;
    [FieldOffset(0)] public MxSdpaMaskedDesc SdpaMasked;
    [FieldOffset(0)] public MxGqaSdpaDesc GqaSdpa;
    [FieldOffset(0)] public MxCrossAttnDesc CrossAttn;
    [FieldOffset(0)] public MxVaeAttnDesc VaeAttn;
    [FieldOffset(0)] public MxGqaAttnCacheDesc GqaAttnCache;
    [FieldOffset(0)] public MxQwen35GqaDesc GqaFusedQNorm;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxAttentionDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxAttentionPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxLayoutPayload
{
    [FieldOffset(0)] public MxTranspose2dDesc Transpose2d;
    [FieldOffset(0)] public MxPermuteDesc Permute;
    [FieldOffset(0)] public MxSliceDesc Slice;
    [FieldOffset(0)] public MxCopyDesc Copy;
    [FieldOffset(0)] public MxSplitQkvDesc SplitQkv;
    [FieldOffset(0)] public MxConcatSeqDesc ConcatSeq;
    [FieldOffset(0)] public MxConcatColsDesc ConcatCols;
    [FieldOffset(0)] public MxSeqFlipDesc SeqFlip;
    [FieldOffset(0)] public MxNchwToNhwcDesc NchwToNhwc;
    [FieldOffset(0)] public MxVaeUnpatchDesc VaeUnpatch;
    [FieldOffset(0)] public MxUpsample2xDesc Upsample2x;
    [FieldOffset(0)] public MxUpsampleNearestDesc UpsampleNearest;
    [FieldOffset(0)] public MxCopySubmatrixDesc CopySubmatrix;
    [FieldOffset(0)] public MxSplitTransposeDesc SplitTranspose;
    [FieldOffset(0)] public MxPhaseScatterDesc PhaseScatter;
    [FieldOffset(0)] public MxTimeUnshuffle2xDesc TimeUnshuffle;
    [FieldOffset(0)] public MxVaeResShortcutDesc ResShortcut;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxLayoutDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxLayoutPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxEmbeddingPayload
{
    [FieldOffset(0)] public MxEmbedBf16Desc EmbedBf16;
    [FieldOffset(0)] public MxEmbedI8Desc EmbedI8;
    [FieldOffset(0)] public MxRopeDesc Rope;
    [FieldOffset(0)] public MxSincosEmbeddingDesc Sincos;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxEmbeddingDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxEmbeddingPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxQuantizePayload
{
    [FieldOffset(0)] public MxQuantFp8Desc QuantFp8;
    [FieldOffset(0)] public MxDequantI8Desc DequantI8;
    [FieldOffset(0)] public MxDequantI32Desc DequantI32;
    [FieldOffset(0)] public MxDequantW4A8Desc DequantW4A8;
    [FieldOffset(0)] public MxDequantFp8Desc DequantFp8;
    [FieldOffset(0)] public MxDequantGgufDesc DequantGguf;
    [FieldOffset(0)] public MxDequantQ4KMDesc DequantQ4KM;
    [FieldOffset(0)] public MxSvdqInt4DequantDesc SvdqInt4;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxQuantizeDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxQuantizePayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxTransformPayload
{
    [FieldOffset(0)] public MxFwht256Desc Fwht256;
    [FieldOffset(0)] public MxFwht256QuantI8Desc Fwht256QuantI8;
    [FieldOffset(0)] public MxFwht256QuantI8RmsNormDesc Fwht256QuantI8RmsNorm;
    [FieldOffset(0)] public MxFwht256QuantI8SwigluDesc Fwht256QuantI8Swiglu;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxTransformDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxTransformPayload U;
}

[StructLayout(LayoutKind.Explicit)]
internal struct MxStatePayload
{
    [FieldOffset(0)] public MxStateInjectDesc StateInject;
    [FieldOffset(0)] public MxDeltaNetDesc DeltaNet;
    [FieldOffset(0)] public MxDeltaNetStateDesc DeltaNetState;
}
[StructLayout(LayoutKind.Sequential)]
internal struct MxStateDesc
{
    public uint StructSize;
    public uint AbiVersion;
    public int Variant;
    public int SegmentId;
    public MxStatePayload U;
}

/// <summary>Factory helpers building ABI v2 family descriptors from legacy per-op payload descriptors.</summary>
internal static unsafe class MxAbiV2
{
    private static MxLinearDesc BeginLinear(int variant, int segmentId, int quantKind)
    {
        MxLinearDesc d = default;
        d.StructSize = (uint)sizeof(MxLinearDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = variant;
        d.SegmentId = segmentId;
        d.Quant.StructSize = (uint)sizeof(MxQuantSchemeDesc);
        d.Quant.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Quant.Kind = quantKind;
        d.Quant.SegmentId = segmentId;
        return d;
    }

    internal static MxLinearDesc LinearDense(in MxGemmDesc p)
    {
        MxLinearDesc d = BeginLinear((int)MxLinearVariant.Dense, p.SegmentId, (int)MxQuantSchemeKind.None);
        d.U.Dense = p;
        return d;
    }

    internal static MxNormDesc NormRmsNorm(in MxRmsNormDesc p)
    {
        MxNormDesc d = default;
        d.StructSize = (uint)sizeof(MxNormDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxNormVariant.RmsNorm;
        d.SegmentId = p.SegmentId;
        d.U.Rmsnorm = p;
        return d;
    }

    internal static MxBinaryDesc BinaryResidualGate(in MxResidualGateDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.ResidualGate;
        d.SegmentId = p.SegmentId;
        d.U.ResidualGate = p;
        return d;
    }

    internal static MxActivationDesc ActivationSitu(in MxSituDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Situ;
        d.SegmentId = p.SegmentId;
        d.U.Situ = p;
        return d;
    }

    internal static MxLayoutDesc LayoutSplitQkv(in MxSplitQkvDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.SplitQkv;
        d.SegmentId = p.SegmentId;
        d.U.SplitQkv = p;
        return d;
    }

    internal static MxEmbeddingDesc EmbeddingRope(in MxRopeDesc p)
    {
        MxEmbeddingDesc d = default;
        d.StructSize = (uint)sizeof(MxEmbeddingDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxEmbeddingVariant.Rope;
        d.SegmentId = p.SegmentId;
        d.U.Rope = p;
        return d;
    }

    internal static MxAttentionDesc AttentionSdpa(in MxSdpaDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.Sdpa;
        d.SegmentId = p.SegmentId;
        d.U.Sdpa = p;
        return d;
    }

    internal static MxTransformDesc TransformFwht256(in MxFwht256Desc p)
    {
        MxTransformDesc d = default;
        d.StructSize = (uint)sizeof(MxTransformDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxTransformVariant.Fwht256;
        d.SegmentId = p.SegmentId;
        d.U.Fwht256 = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantI8(in MxDequantI8Desc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantI8;
        d.SegmentId = p.SegmentId;
        d.U.DequantI8 = p;
        return d;
    }

    internal static MxActivationDesc ActivationSilu(in MxElemUnaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Silu;
        d.SegmentId = p.SegmentId;
        d.U.Unary = p;
        return d;
    }

    internal static MxActivationDesc ActivationTanh(in MxElemUnaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Tanh;
        d.SegmentId = p.SegmentId;
        d.U.Unary = p;
        return d;
    }

    internal static MxEmbeddingDesc EmbeddingRopeInterleaved(in MxRopeDesc p)
    {
        MxEmbeddingDesc d = default;
        d.StructSize = (uint)sizeof(MxEmbeddingDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxEmbeddingVariant.RopeInterleaved;
        d.SegmentId = p.SegmentId;
        d.U.Rope = p;
        return d;
    }

    internal static MxAttentionDesc AttentionGqaSdpa(in MxGqaSdpaDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.GqaSdpa;
        d.SegmentId = p.SegmentId;
        d.U.GqaSdpa = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeSvdqInt4DequantBf16(in MxSvdqInt4DequantDesc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.SvdqInt4DequantBf16;
        d.SegmentId = p.SegmentId;
        d.U.SvdqInt4 = p;
        return d;
    }

    internal static MxBinaryDesc BinaryAddBias(in MxAddBiasDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.AddBias;
        d.SegmentId = p.SegmentId;
        d.U.AddBias = p;
        return d;
    }

    internal static MxBinaryDesc BinaryAddResidual(in MxElemBinaryDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.AddResidual;
        d.SegmentId = p.SegmentId;
        d.U.Elem = p;
        return d;
    }

    internal static MxActivationDesc ActivationSituPair(in MxElemBinaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.SituPair;
        d.SegmentId = p.SegmentId;
        d.U.Pair = p;
        return d;
    }

    internal static MxLayoutDesc LayoutConcatSeq(in MxConcatSeqDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.ConcatSeq;
        d.SegmentId = p.SegmentId;
        d.U.ConcatSeq = p;
        return d;
    }

    internal static MxLayoutDesc LayoutVaeUnpatchify(in MxVaeUnpatchDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.VaeUnpatchify;
        d.SegmentId = p.SegmentId;
        d.U.VaeUnpatch = p;
        return d;
    }

    internal static MxNormDesc NormGroupNorm(in MxGroupNormDesc p)
    {
        MxNormDesc d = default;
        d.StructSize = (uint)sizeof(MxNormDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxNormVariant.GroupNorm;
        d.SegmentId = p.SegmentId;
        d.U.Groupnorm = p;
        return d;
    }

    internal static MxConvDesc ConvConv2D(in MxConv2dDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv2D;
        d.SegmentId = p.SegmentId;
        d.U.Conv2d = p;
        return d;
    }

    internal static MxLayoutDesc LayoutUpsample2x(in MxUpsample2xDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.Upsample2x;
        d.SegmentId = p.SegmentId;
        d.U.Upsample2x = p;
        return d;
    }

    internal static MxAttentionDesc AttentionVaeAttn(in MxVaeAttnDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.VaeAttn;
        d.SegmentId = p.SegmentId;
        d.U.VaeAttn = p;
        return d;
    }

    internal static MxLayoutDesc LayoutNchwToNhwc(in MxNchwToNhwcDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.NchwToNhwc;
        d.SegmentId = p.SegmentId;
        d.U.NchwToNhwc = p;
        return d;
    }

    internal static MxTransformDesc TransformFwht256QuantI8(in MxFwht256QuantI8Desc p)
    {
        MxTransformDesc d = default;
        d.StructSize = (uint)sizeof(MxTransformDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxTransformVariant.Fwht256QuantI8;
        d.SegmentId = p.SegmentId;
        d.U.Fwht256QuantI8 = p;
        return d;
    }

    internal static MxTransformDesc TransformFwht256QuantI8RmsNorm(in MxFwht256QuantI8RmsNormDesc p)
    {
        MxTransformDesc d = default;
        d.StructSize = (uint)sizeof(MxTransformDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxTransformVariant.Fwht256QuantI8RmsNorm;
        d.SegmentId = p.SegmentId;
        d.U.Fwht256QuantI8RmsNorm = p;
        return d;
    }

    internal static MxTransformDesc TransformFwht256QuantI8Swiglu(in MxFwht256QuantI8SwigluDesc p)
    {
        MxTransformDesc d = default;
        d.StructSize = (uint)sizeof(MxTransformDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxTransformVariant.Fwht256QuantI8Swiglu;
        d.SegmentId = p.SegmentId;
        d.U.Fwht256QuantI8Swiglu = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantI32(in MxDequantI32Desc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantI32;
        d.SegmentId = p.SegmentId;
        d.U.DequantI32 = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantW4A8(in MxDequantW4A8Desc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantW4A8;
        d.SegmentId = p.SegmentId;
        d.U.DequantW4A8 = p;
        return d;
    }

    internal static MxActivationDesc ActivationSwigluPair(in MxElemBinaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.SwigluPair;
        d.SegmentId = p.SegmentId;
        d.U.Pair = p;
        return d;
    }

    internal static MxConvDesc ConvConv1DK4(in MxConv1dK4Desc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv1DK4;
        d.SegmentId = p.SegmentId;
        d.U.Conv1dK4 = p;
        return d;
    }

    internal static MxNormDesc NormRmsNormUnitOffset(in MxRmsNormDesc p)
    {
        MxNormDesc d = default;
        d.StructSize = (uint)sizeof(MxNormDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxNormVariant.RmsNormUnitOffset;
        d.SegmentId = p.SegmentId;
        d.U.Rmsnorm = p;
        return d;
    }

    internal static MxEmbeddingDesc EmbeddingEmbedI8(in MxEmbedI8Desc p)
    {
        MxEmbeddingDesc d = default;
        d.StructSize = (uint)sizeof(MxEmbeddingDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxEmbeddingVariant.EmbedI8;
        d.SegmentId = p.SegmentId;
        d.U.EmbedI8 = p;
        return d;
    }

    internal static MxStateDesc StateDeltaNet(in MxDeltaNetDesc p)
    {
        MxStateDesc d = default;
        d.StructSize = (uint)sizeof(MxStateDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxStateVariant.DeltaNet;
        d.SegmentId = p.SegmentId;
        d.U.DeltaNet = p;
        return d;
    }

    internal static MxAttentionDesc AttentionGqaFusedQNorm(in MxQwen35GqaDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.GqaFusedQNorm;
        d.SegmentId = p.SegmentId;
        d.U.GqaFusedQNorm = p;
        return d;
    }

    internal static MxEmbeddingDesc EmbeddingEmbedBf16(in MxEmbedBf16Desc p)
    {
        MxEmbeddingDesc d = default;
        d.StructSize = (uint)sizeof(MxEmbeddingDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxEmbeddingVariant.EmbedBf16;
        d.SegmentId = p.SegmentId;
        d.U.EmbedBf16 = p;
        return d;
    }

    internal static MxStateDesc StateStateInject(in MxStateInjectDesc p)
    {
        MxStateDesc d = default;
        d.StructSize = (uint)sizeof(MxStateDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxStateVariant.StateInject;
        d.SegmentId = p.SegmentId;
        d.U.StateInject = p;
        return d;
    }

    internal static MxConvDesc ConvConv1DK4Stateful(in MxConv1dK4StateDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv1DK4Stateful;
        d.SegmentId = p.SegmentId;
        d.U.Conv1dK4State = p;
        return d;
    }

    internal static MxStateDesc StateDeltaNetStateful(in MxDeltaNetStateDesc p)
    {
        MxStateDesc d = default;
        d.StructSize = (uint)sizeof(MxStateDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxStateVariant.DeltaNetStateful;
        d.SegmentId = p.SegmentId;
        d.U.DeltaNetState = p;
        return d;
    }

    internal static MxAttentionDesc AttentionGqaAttnCache(in MxGqaAttnCacheDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.GqaAttnCache;
        d.SegmentId = p.SegmentId;
        d.U.GqaAttnCache = p;
        return d;
    }

    internal static MxLinearDesc LinearLogitsBf16(in MxLogitsGemvBf16Desc p)
    {
        MxLinearDesc d = BeginLinear((int)MxLinearVariant.LogitsBf16, p.SegmentId, (int)MxQuantSchemeKind.None);
        d.U.LogitsBf16 = p;
        return d;
    }

    internal static MxLayoutDesc LayoutConcatCols(in MxConcatColsDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.ConcatCols;
        d.SegmentId = p.SegmentId;
        d.U.ConcatCols = p;
        return d;
    }

    internal static MxLayoutDesc LayoutSeqFlip(in MxSeqFlipDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.SeqFlip;
        d.SegmentId = p.SegmentId;
        d.U.SeqFlip = p;
        return d;
    }

    internal static MxActivationDesc ActivationFoldedSnake(in MxFoldedSnakeDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.FoldedSnake;
        d.SegmentId = p.SegmentId;
        d.U.FoldedSnake = p;
        return d;
    }

    internal static MxConvDesc ConvConvTranspose2D(in MxConvTranspose2dDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.ConvTranspose2D;
        d.SegmentId = p.SegmentId;
        d.U.Transpose2d = p;
        return d;
    }

    internal static MxLayoutDesc LayoutUpsampleNearest(in MxUpsampleNearestDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.UpsampleNearest;
        d.SegmentId = p.SegmentId;
        d.U.UpsampleNearest = p;
        return d;
    }

    internal static MxLayoutDesc LayoutCopySubmatrix(in MxCopySubmatrixDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.CopySubmatrix;
        d.SegmentId = p.SegmentId;
        d.U.CopySubmatrix = p;
        return d;
    }

    internal static MxLayoutDesc LayoutSplitTransposeF32(in MxSplitTransposeDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.SplitTransposeF32;
        d.SegmentId = p.SegmentId;
        d.U.SplitTranspose = p;
        return d;
    }

    internal static MxLayoutDesc LayoutPhaseScatterF32(in MxPhaseScatterDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.PhaseScatterF32;
        d.SegmentId = p.SegmentId;
        d.U.PhaseScatter = p;
        return d;
    }

    internal static MxLayoutDesc LayoutNhwcToNchw(in MxNchwToNhwcDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.NhwcToNchw;
        d.SegmentId = p.SegmentId;
        d.U.NchwToNhwc = p;
        return d;
    }

    internal static MxConvDesc ConvConv2DS2(in MxConv2dDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv2DS2;
        d.SegmentId = p.SegmentId;
        d.U.Conv2d = p;
        return d;
    }

    internal static MxLayoutDesc LayoutVaePatchify(in MxVaeUnpatchDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.VaePatchify;
        d.SegmentId = p.SegmentId;
        d.U.VaeUnpatch = p;
        return d;
    }

    internal static MxNormDesc NormLayerNorm(in MxLayerNormDesc p)
    {
        MxNormDesc d = default;
        d.StructSize = (uint)sizeof(MxNormDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxNormVariant.LayerNorm;
        d.SegmentId = p.SegmentId;
        d.U.Layernorm = p;
        return d;
    }

    internal static MxActivationDesc ActivationGelu(in MxElemUnaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Gelu;
        d.SegmentId = p.SegmentId;
        d.U.Unary = p;
        return d;
    }

    internal static MxActivationDesc ActivationGegluPair(in MxElemBinaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.GegluPair;
        d.SegmentId = p.SegmentId;
        d.U.Pair = p;
        return d;
    }

    internal static MxConvDesc ConvConv1D(in MxConv1dDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv1D;
        d.SegmentId = p.SegmentId;
        d.U.Conv1d = p;
        return d;
    }

    internal static MxAttentionDesc AttentionCrossAttn(in MxCrossAttnDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.CrossAttn;
        d.SegmentId = p.SegmentId;
        d.U.CrossAttn = p;
        return d;
    }

    internal static MxActivationDesc ActivationSnake(in MxSnakeDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Snake;
        d.SegmentId = p.SegmentId;
        d.U.Snake = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantQ4KM(in MxDequantQ4KMDesc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantQ4KM;
        d.SegmentId = p.SegmentId;
        d.U.DequantQ4KM = p;
        return d;
    }

    internal static MxConvDesc ConvConv3DCausal(in MxConv3dCausalDesc p)
    {
        MxConvDesc d = default;
        d.StructSize = (uint)sizeof(MxConvDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxConvVariant.Conv3DCausal;
        d.SegmentId = p.SegmentId;
        d.U.Conv3dCausal = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantFp8(in MxDequantFp8Desc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantFp8;
        d.SegmentId = p.SegmentId;
        d.U.DequantFp8 = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeDequantGguf(in MxDequantGgufDesc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.DequantGguf;
        d.SegmentId = p.SegmentId;
        d.U.DequantGguf = p;
        return d;
    }

    internal static MxLayoutDesc LayoutTimeUnshuffle2X(in MxTimeUnshuffle2xDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.TimeUnshuffle2X;
        d.SegmentId = p.SegmentId;
        d.U.TimeUnshuffle = p;
        return d;
    }

    internal static MxLinearDesc LinearFp8(in MxFp8GemmDesc p)
    {
        int kind = p.DTypeA == MxDType.Fp8E4M3 ? (int)MxQuantSchemeKind.Fp8E4M3 : (int)MxQuantSchemeKind.Fp8E5M2;
        MxLinearDesc d = BeginLinear((int)MxLinearVariant.Fp8, p.SegmentId, kind);
        d.Quant.ScaleA = p.AScaleF32;
        d.Quant.ScaleB = p.BScaleF32;
        d.U.Fp8 = p;
        return d;
    }

    internal static MxQuantizeDesc QuantizeQuantFp8(in MxQuantFp8Desc p)
    {
        MxQuantizeDesc d = default;
        d.StructSize = (uint)sizeof(MxQuantizeDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxQuantizeVariant.QuantFp8;
        d.SegmentId = p.SegmentId;
        d.U.QuantFp8 = p;
        return d;
    }

    internal static MxLayoutDesc LayoutResShortcut(in MxVaeResShortcutDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.ResShortcut;
        d.SegmentId = p.SegmentId;
        d.U.ResShortcut = p;
        return d;
    }

    internal static MxLinearDesc LinearFusedW8A16Fp8(in MxFusedW8A16Fp8GemmDesc p)
    {
        int kind = p.Fp8DType == MxDType.Fp8E4M3 ? (int)MxQuantSchemeKind.Fp8E4M3 : (int)MxQuantSchemeKind.Fp8E5M2;
        MxLinearDesc d = BeginLinear((int)MxLinearVariant.FusedW8A16Fp8, p.SegmentId, kind);
        d.Quant.ScaleMode = p.ScaleMode;
        d.Quant.ScaleB = p.BScaleF32;
        d.U.FusedW8A16Fp8 = p;
        return d;
    }

    internal static MxLinearDesc LinearW4A16(in MxW4A16GemmDesc p)
    {
        int kind = p.Format == 1 ? (int)MxQuantSchemeKind.W4A16Gptq : (int)MxQuantSchemeKind.W4A16Awq;
        MxLinearDesc d = BeginLinear((int)MxLinearVariant.W4A16, p.SegmentId, kind);
        d.Quant.GroupSize = p.GroupSize;
        d.Quant.Scales = p.ScalesBf16;
        d.Quant.Zeros = p.QZerosU32;
        d.U.W4A16 = p;
        return d;
    }

    internal static MxAttentionDesc AttentionSdpaMasked(in MxSdpaMaskedDesc p)
    {
        MxAttentionDesc d = default;
        d.StructSize = (uint)sizeof(MxAttentionDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxAttentionVariant.SdpaMasked;
        d.SegmentId = p.SegmentId;
        d.U.SdpaMasked = p;
        return d;
    }

    internal static MxLayoutDesc LayoutTranspose2D(in MxTranspose2dDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.Transpose2D;
        d.SegmentId = p.SegmentId;
        d.U.Transpose2d = p;
        return d;
    }

    internal static MxLayoutDesc LayoutPermute(in MxPermuteDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.Permute;
        d.SegmentId = p.SegmentId;
        d.U.Permute = p;
        return d;
    }

    internal static MxLayoutDesc LayoutSlice(in MxSliceDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.Slice;
        d.SegmentId = p.SegmentId;
        d.U.Slice = p;
        return d;
    }

    internal static MxLayoutDesc LayoutCopy(in MxCopyDesc p)
    {
        MxLayoutDesc d = default;
        d.StructSize = (uint)sizeof(MxLayoutDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxLayoutVariant.Copy;
        d.SegmentId = p.SegmentId;
        d.U.Copy = p;
        return d;
    }

    internal static MxActivationDesc ActivationQuickGelu(in MxElemUnaryDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.QuickGelu;
        d.SegmentId = p.SegmentId;
        d.U.Unary = p;
        return d;
    }

    internal static MxActivationDesc ActivationCast(in MxCastDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Cast;
        d.SegmentId = p.SegmentId;
        d.U.Cast = p;
        return d;
    }

    internal static MxActivationDesc ActivationSoftmax(in MxSoftmaxDesc p)
    {
        MxActivationDesc d = default;
        d.StructSize = (uint)sizeof(MxActivationDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxActivationVariant.Softmax;
        d.SegmentId = p.SegmentId;
        d.U.Softmax = p;
        return d;
    }

    internal static MxBinaryDesc BinaryBroadcastAddCh(in MxBroadcastAddChDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.BroadcastAddCh;
        d.SegmentId = p.SegmentId;
        d.U.BroadcastAddCh = p;
        return d;
    }

    internal static MxBinaryDesc BinaryElemBc(in MxElemBinaryBcDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.ElemBc;
        d.SegmentId = p.SegmentId;
        d.U.ElemBc = p;
        return d;
    }

    internal static MxBinaryDesc BinaryElemNd(in MxElemBinaryNdDesc p)
    {
        MxBinaryDesc d = default;
        d.StructSize = (uint)sizeof(MxBinaryDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxBinaryVariant.ElemNd;
        d.SegmentId = p.SegmentId;
        d.U.ElemNd = p;
        return d;
    }

    internal static MxEmbeddingDesc EmbeddingSincos(in MxSincosEmbeddingDesc p)
    {
        MxEmbeddingDesc d = default;
        d.StructSize = (uint)sizeof(MxEmbeddingDesc);
        d.AbiVersion = MxNativeMethods.ExpectedAbiVersion;
        d.Variant = (int)MxEmbeddingVariant.Sincos;
        d.SegmentId = p.SegmentId;
        d.U.Sincos = p;
        return d;
    }
}
