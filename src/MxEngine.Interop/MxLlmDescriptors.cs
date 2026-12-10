using System.Runtime.InteropServices;

namespace MxEngine.Interop;

/// <summary>Asymmetric W4A8 GPTQ dequantization descriptor matching <c>mx_dequant_w4a8_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDequantW4A8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output tensor dtype (BF16 or F32).</summary>
    public MxDType OutDType;
    /// <summary>Output rows.</summary>
    public int Rows;
    /// <summary>Output columns (multiple of 16).</summary>
    public int Cols;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Packed 4-bit weights [rows, cols/2].</summary>
    public IntPtr WeightPacked;
    /// <summary>16-entry FP32 codebook.</summary>
    public IntPtr Codebook;
    /// <summary>Per-channel FP32 scale [rows].</summary>
    public IntPtr SChannel;
    /// <summary>Per-16-group FP8 E4M3 relative scale [rows, cols/16].</summary>
    public IntPtr SRelFp8;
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

/// <summary>Depthwise causal Conv1d (k=4) + SiLU descriptor matching <c>mx_conv1d_k4_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConv1dK4Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype.</summary>
    public MxDType DType;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Channel count.</summary>
    public int Channels;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input buffer [seq_len, channels].</summary>
    public IntPtr X;
    /// <summary>Weight buffer [channels, 4].</summary>
    public IntPtr Weight;
    /// <summary>Output buffer [seq_len, channels].</summary>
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

/// <summary>Int8 embedding lookup descriptor matching <c>mx_embed_i8_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxEmbedI8Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Hidden dimension.</summary>
    public int HiddenDim;
    /// <summary>Vocabulary size.</summary>
    public int VocabSize;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Token IDs I32 [seq_len].</summary>
    public IntPtr TokenIds;
    /// <summary>Int8 embedding table [vocab_size, hidden_dim].</summary>
    public IntPtr WeightI8;
    /// <summary>Per-row FP32 scales [vocab_size].</summary>
    public IntPtr WeightScale;
    /// <summary>Output BF16 embeddings [seq_len, hidden_dim].</summary>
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

/// <summary>Qwen3.5 Gated DeltaNet descriptor matching <c>mx_deltanet_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDeltaNetDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Conv1d-processed QKV [seq, 8192].</summary>
    public IntPtr QkvConv;
    /// <summary>Output gate Z [seq, 4096].</summary>
    public IntPtr ZGate;
    /// <summary>Decay input a [seq, 32].</summary>
    public IntPtr AIn;
    /// <summary>Update rate input b [seq, 32].</summary>
    public IntPtr BIn;
    /// <summary>A_log F32 [32].</summary>
    public IntPtr ALog;
    /// <summary>dt_bias BF16 [32].</summary>
    public IntPtr DtBias;
    /// <summary>Per-head RMSNorm weight F32 [128].</summary>
    public IntPtr NormW;
    /// <summary>Output [seq, 4096].</summary>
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

/// <summary>Qwen3.5 causal GQA descriptor matching <c>mx_qwen35_gqa_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxQwen35GqaDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Interleaved Q and output gate [seq, 8192].</summary>
    public IntPtr QAndGate;
    /// <summary>Keys [seq, 1024].</summary>
    public IntPtr KAll;
    /// <summary>Values [seq, 1024].</summary>
    public IntPtr VAll;
    /// <summary>Q RMSNorm weight BF16 [256].</summary>
    public IntPtr QNormW;
    /// <summary>K RMSNorm weight BF16 [256].</summary>
    public IntPtr KNormW;
    /// <summary>Output [seq, 4096].</summary>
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
