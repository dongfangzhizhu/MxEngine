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

/// <summary>BF16 embedding lookup descriptor matching <c>mx_embed_bf16_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxEmbedBf16Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of rows (sequence length).</summary>
    public int SeqLen;
    /// <summary>Embedding dimension.</summary>
    public int Dim;
    /// <summary>Vocabulary (table row count).</summary>
    public int VocabSize;
    /// <summary>Row base when <see cref="Ids"/> is null (<c>ids[s] = Base + s</c>).</summary>
    public int Base;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Optional explicit row ids I32 [seq_len].</summary>
    public IntPtr Ids;
    /// <summary>BF16 table [vocab_size, dim].</summary>
    public IntPtr Table;
    /// <summary>BF16 output [seq_len, dim].</summary>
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

/// <summary>Looped-LM state injection descriptor matching <c>mx_state_inject_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxStateInjectDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Row count.</summary>
    public int Rows;
    /// <summary>Hidden dimension.</summary>
    public int HiddenDim;
    /// <summary>1 when injecting the initial state (first core visit).</summary>
    public int First;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Numerical epsilon added to the anchor norm.</summary>
    public float Eps;
    /// <summary>Reserved padding.</summary>
    public uint ReservedU32;
    /// <summary>Current hidden state BF16 [rows, hidden] (read when <see cref="First"/> is 0).</summary>
    public IntPtr X;
    /// <summary>Initial state rows BF16 [rows, hidden] (used when <see cref="First"/> is 1).</summary>
    public IntPtr Initial;
    /// <summary>Projection output BF16 [rows, hidden].</summary>
    public IntPtr WriteRaw;
    /// <summary>Per-column scale BF16 [hidden].</summary>
    public IntPtr Scale;
    /// <summary>Per-column decay BF16 [hidden].</summary>
    public IntPtr Decay;
    /// <summary>Output BF16 [rows, hidden].</summary>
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

/// <summary>Causal Conv1d k=4 + SiLU with BF16 state descriptor matching <c>mx_conv1d_k4_state_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConv1dK4StateDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Channel count.</summary>
    public int Channels;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Input BF16 [seq_len, channels].</summary>
    public IntPtr X;
    /// <summary>Weight BF16 [channels, 4].</summary>
    public IntPtr Weight;
    /// <summary>State BF16 [channels, 3] oldest..newest, in/out.</summary>
    public IntPtr State;
    /// <summary>Output BF16 [seq_len, channels].</summary>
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

/// <summary>Gated DeltaNet with FP32 state I/O descriptor matching <c>mx_deltanet_state_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxDeltaNetStateDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Conv-processed QKV BF16 [seq, 6144].</summary>
    public IntPtr QkvConv;
    /// <summary>Output gate Z BF16 [seq, 2048].</summary>
    public IntPtr ZGate;
    /// <summary>Decay input a BF16 [seq, 16].</summary>
    public IntPtr AIn;
    /// <summary>Update input b BF16 [seq, 16].</summary>
    public IntPtr BIn;
    /// <summary>A_log BF16 [16].</summary>
    public IntPtr ALog;
    /// <summary>dt_bias BF16 [16].</summary>
    public IntPtr DtBias;
    /// <summary>Per-head RMSNorm weight BF16 [128].</summary>
    public IntPtr NormW;
    /// <summary>Recurrent state F32 [16, 128, 128] in/out.</summary>
    public IntPtr State;
    /// <summary>Output BF16 [seq, 2048].</summary>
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

/// <summary>BF16 logits GEMV descriptor matching <c>mx_logits_gemv_bf16_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxLogitsGemvBf16Desc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of table rows (output length).</summary>
    public int Rows;
    /// <summary>Inner dimension.</summary>
    public int K;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Input BF16 [k].</summary>
    public IntPtr X;
    /// <summary>Table BF16 [rows, k].</summary>
    public IntPtr Table;
    /// <summary>Output BF16 [rows].</summary>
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

/// <summary>Gated GQA with KV cache descriptor matching <c>mx_gqa_attn_cache_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxGqaAttnCacheDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of query rows.</summary>
    public int SeqLen;
    /// <summary>Global position of the first query row.</summary>
    public int StartPos;
    /// <summary>KV cache capacity in positions.</summary>
    public int Capacity;
    /// <summary>1 for causal attention, 0 for full (non-causal) attention.</summary>
    public int Causal;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Interleaved Q and gate BF16 [seq, 8, 512].</summary>
    public IntPtr QAndGate;
    /// <summary>Keys BF16 [seq, 512].</summary>
    public IntPtr KIn;
    /// <summary>Values BF16 [seq, 512].</summary>
    public IntPtr VIn;
    /// <summary>Q RMSNorm weight BF16 [256].</summary>
    public IntPtr QNormW;
    /// <summary>K RMSNorm weight BF16 [256].</summary>
    public IntPtr KNormW;
    /// <summary>K cache BF16 [capacity, 2, 256].</summary>
    public IntPtr KCache;
    /// <summary>V cache BF16 [capacity, 2, 256].</summary>
    public IntPtr VCache;
    /// <summary>Output BF16 [seq, 8, 256].</summary>
    public IntPtr Out;
    /// <summary>Optional device-side I32[1] start position override (may be null).</summary>
    public IntPtr PosBuf;
    /// <summary>Optional BF16 [seq, 8, 256] post-norm + post-RoPE query output (may be null).</summary>
    public IntPtr QRotOut;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved0;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved1;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved2;
    /// <summary>Reserved padding.</summary>
    public ulong Reserved3;
}

/// <summary>Column-wise concatenation of up to 4 BF16 matrices, matching <c>mx_concat_cols_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConcatColsDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of rows.</summary>
    public int Rows;
    /// <summary>Total output columns (sum of source columns).</summary>
    public int TotalCols;
    /// <summary>Number of source matrices (1..4).</summary>
    public int NumSrc;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Column count of each source matrix.</summary>
    public int SrcCol0;
    /// <summary>Column count of each source matrix.</summary>
    public int SrcCol1;
    /// <summary>Column count of each source matrix.</summary>
    public int SrcCol2;
    /// <summary>Column count of each source matrix.</summary>
    public int SrcCol3;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Source matrix 0 BF16 [rows, SrcCol0].</summary>
    public IntPtr Src0;
    /// <summary>Source matrix 1 BF16 [rows, SrcCol1] (may be null).</summary>
    public IntPtr Src1;
    /// <summary>Source matrix 2 BF16 [rows, SrcCol2] (may be null).</summary>
    public IntPtr Src2;
    /// <summary>Source matrix 3 BF16 [rows, SrcCol3] (may be null).</summary>
    public IntPtr Src3;
    /// <summary>Output BF16 [rows, total_cols].</summary>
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

/// <summary>Sequence-axis flip of a BF16 matrix, matching <c>mx_seq_flip_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSeqFlipDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Number of rows to reverse.</summary>
    public int SeqLen;
    /// <summary>Row width in elements.</summary>
    public int Width;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Input BF16 [seq_len, width].</summary>
    public IntPtr X;
    /// <summary>Output BF16 [seq_len, width].</summary>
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

/// <summary>FoldedSnake activation, matching <c>mx_folded_snake_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxFoldedSnakeDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Channel count.</summary>
    public int Channels;
    /// <summary>Height (1 for 1D inputs).</summary>
    public int Height;
    /// <summary>Width (sequence length for 1D inputs).</summary>
    public int Width;
    /// <summary>0 = channelwise alpha[C], 1 = last-dim alpha[W].</summary>
    public int Mode;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Input F32 [channels, height, width].</summary>
    public IntPtr X;
    /// <summary>Alpha F32 [C] or [W].</summary>
    public IntPtr Alpha;
    /// <summary>Inverse beta F32 [C] or [W].</summary>
    public IntPtr InverseBeta;
    /// <summary>Output F32 [channels, height, width].</summary>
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

/// <summary>F32 ConvTranspose2d (groups=1), matching <c>mx_conv_transpose2d_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxConvTranspose2dDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Input channels.</summary>
    public int CIn;
    /// <summary>Output channels.</summary>
    public int COut;
    /// <summary>Input height.</summary>
    public int HIn;
    /// <summary>Input width.</summary>
    public int WIn;
    /// <summary>Kernel height.</summary>
    public int KH;
    /// <summary>Kernel width.</summary>
    public int KW;
    /// <summary>Height stride.</summary>
    public int StrideH;
    /// <summary>Width stride.</summary>
    public int StrideW;
    /// <summary>Height padding.</summary>
    public int PadH;
    /// <summary>Width padding.</summary>
    public int PadW;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Input F32 [c_in, h_in, w_in].</summary>
    public IntPtr X;
    /// <summary>Weight F32 [c_in, c_out, k_h, k_w].</summary>
    public IntPtr Weight;
    /// <summary>Optional bias F32 [c_out] (may be null).</summary>
    public IntPtr Bias;
    /// <summary>Output F32 [c_out, h_in*stride_h, w_in*stride_w].</summary>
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

/// <summary>Nearest-neighbor upsample with independent scales, matching <c>mx_upsample_nearest_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxUpsampleNearestDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Channel count.</summary>
    public int Channels;
    /// <summary>Input height.</summary>
    public int HIn;
    /// <summary>Input width.</summary>
    public int WIn;
    /// <summary>Height scale factor.</summary>
    public int ScaleH;
    /// <summary>Width scale factor.</summary>
    public int ScaleW;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input F32 [channels, h_in, w_in].</summary>
    public IntPtr X;
    /// <summary>Output F32 [channels, h_in*scale_h, w_in*scale_w].</summary>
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

/// <summary>BF16 submatrix copy with stride, matching <c>mx_copy_submatrix_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxCopySubmatrixDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Rows to copy.</summary>
    public int Rows;
    /// <summary>Columns to copy.</summary>
    public int Cols;
    /// <summary>Source row stride in columns.</summary>
    public int SrcStrideCols;
    /// <summary>Source row offset.</summary>
    public int SrcRowOffset;
    /// <summary>Source column offset.</summary>
    public int SrcColOffset;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Source BF16 buffer.</summary>
    public IntPtr Src;
    /// <summary>Output BF16 [rows, cols].</summary>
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

/// <summary>F32 split/transpose reshape [outer*inner, frames] -&gt; [outer, frames, inner], matching <c>mx_split_transpose_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSplitTransposeDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Outer channel count (e.g. 1024).</summary>
    public int Outer;
    /// <summary>Inner channel split factor (e.g. 8).</summary>
    public int Inner;
    /// <summary>Frame count.</summary>
    public int Frames;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input F32 [outer*inner, frames].</summary>
    public IntPtr X;
    /// <summary>Output F32 [outer, frames, inner].</summary>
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

/// <summary>F32 ConvTranspose2d phase scatter, matching <c>mx_phase_scatter_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxPhaseScatterDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output channels.</summary>
    public int COut;
    /// <summary>Input height.</summary>
    public int HIn;
    /// <summary>Input width.</summary>
    public int WIn;
    /// <summary>Height stride.</summary>
    public int StrideH;
    /// <summary>Width stride.</summary>
    public int StrideW;
    /// <summary>Height phase.</summary>
    public int PhaseH;
    /// <summary>Width phase.</summary>
    public int PhaseW;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Input F32 [c_out, h_in, w_in].</summary>
    public IntPtr Src;
    /// <summary>Output F32 [c_out, h_in*stride_h, w_in*stride_w].</summary>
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

/// <summary>General GQA SDPA descriptor matching <c>mx_gqa_sdpa_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxGqaSdpaDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Tensor dtype (BF16 or F32).</summary>
    public MxDType DType;
    /// <summary>Sequence length.</summary>
    public int SeqLen;
    /// <summary>Number of query heads.</summary>
    public int NumQHeads;
    /// <summary>Number of key/value heads (divides NumQHeads).</summary>
    public int NumKvHeads;
    /// <summary>Head dimension (1..256).</summary>
    public int HeadDim;
    /// <summary>Non-zero for causal masking.</summary>
    public int IsCausal;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Reserved padding.</summary>
    public int ReservedI32;
    /// <summary>Query buffer [seq_len, num_q_heads, head_dim].</summary>
    public IntPtr Q;
    /// <summary>Key buffer [seq_len, num_kv_heads, head_dim].</summary>
    public IntPtr K;
    /// <summary>Value buffer [seq_len, num_kv_heads, head_dim].</summary>
    public IntPtr V;
    /// <summary>Output buffer [seq_len, num_q_heads, head_dim].</summary>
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

/// <summary>SVDQuant INT4 to BF16 dequantization descriptor matching <c>mx_svdq_int4_dequant_desc</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct MxSvdqInt4DequantDesc
{
    /// <summary>Size of this struct in bytes.</summary>
    public uint StructSize;
    /// <summary>Expected ABI version.</summary>
    public uint AbiVersion;
    /// <summary>Output features (N).</summary>
    public int Rows;
    /// <summary>Input features (K, multiple of GroupSize).</summary>
    public int Cols;
    /// <summary>Quantization group size (typically 64).</summary>
    public int GroupSize;
    /// <summary>Plan segment index.</summary>
    public int SegmentId;
    /// <summary>Packed signed INT4 weights I8 [Rows, Cols/2].</summary>
    public IntPtr QWeight;
    /// <summary>Per-group scales BF16 [Cols/GroupSize, Rows].</summary>
    public IntPtr WScales;
    /// <summary>Optional per-input-channel smooth_factor BF16 [Cols].</summary>
    public IntPtr SmoothFactor;
    /// <summary>Output BF16 [Rows, Cols].</summary>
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
