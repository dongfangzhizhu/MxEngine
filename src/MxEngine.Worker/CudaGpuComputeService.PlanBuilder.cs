using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

public sealed partial class CudaGpuComputeService
{
    private sealed partial class CudaGpuPlanBuilder : IGpuPlanBuilder
    {
        private MxPlanHandle? _plan;
        private readonly string _scopeId;
        private readonly bool _allowNativeOps;
        private readonly bool _allowNativePtx;
        private readonly IReadOnlySet<string>? _allowedPtxModules;

        public CudaGpuPlanBuilder(
            MxPlanHandle plan,
            string scopeId,
            bool allowNativeOps,
            bool allowNativePtx,
            IReadOnlySet<string>? allowedPtxModules)
        {
            _plan = plan;
            _scopeId = scopeId;
            _allowNativeOps = allowNativeOps;
            _allowNativePtx = allowNativePtx;
            _allowedPtxModules = allowedPtxModules;
        }

        private MxPlanHandle Plan => _plan ?? throw new ObjectDisposedException(nameof(CudaGpuPlanBuilder));

        public void AddGemm(
            IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
            int m, int n, int k,
            GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16,
            bool transA = false, bool transB = true,
            float alpha = 1.0f, float beta = 0.0f,
            int segmentId = 0)
        {
            var desc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = m,
                N = n,
                K = k,
                DTypeA = MapDType(dtA),
                DTypeB = MapDType(dtB),
                DTypeC = MapDType(dtC),
                TransA = transA ? 1 : 0,
                TransB = transB ? 1 : 0,
                SegmentId = segmentId,
                Alpha = alpha,
                Beta = beta,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                C = Unwrap(c).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in desc), "PlanAddGemm");
        }

        public void AddRmsNorm(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y,
            int rows, int hiddenDim, float eps = 1e-6f,
            IGpuBuffer? shift = null, IGpuBuffer? scale = null,
            int segmentId = 0)
        {
            ConvRotPlanOps.AddRmsNorm(
                Plan,
                Unwrap(x).NativeHandle,
                Unwrap(weight).NativeHandle,
                Unwrap(y).NativeHandle,
                rows,
                hiddenDim,
                segmentId,
                eps,
                shift is not null ? Unwrap(shift).NativeHandle : IntPtr.Zero,
                scale is not null ? Unwrap(scale).NativeHandle : IntPtr.Zero);
        }

        public void AddLayerNorm(
            IGpuBuffer x, IGpuBuffer y,
            int rows, int hiddenDim, float eps = 1e-6f,
            IGpuBuffer? weight = null, IGpuBuffer? bias = null,
            IGpuBuffer? shift = null, IGpuBuffer? scale = null,
            int segmentId = 0)
        {
            ConvRotPlanOps.AddLayerNorm(
                Plan,
                Unwrap(x).NativeHandle,
                Unwrap(y).NativeHandle,
                rows,
                hiddenDim,
                segmentId,
                eps,
                weight is not null ? Unwrap(weight).NativeHandle : IntPtr.Zero,
                bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                shift is not null ? Unwrap(shift).NativeHandle : IntPtr.Zero,
                scale is not null ? Unwrap(scale).NativeHandle : IntPtr.Zero);
        }

        public void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) =>
            ConvRotPlanOps.AddSilu(Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, count, segmentId, MapDType(dtype));

        public void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0)
        {
            var desc = new MxElemUnaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = count,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGelu(Plan, in desc), "PlanAddGelu");
        }

        public void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddTanh(Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddSwigluPair(Plan, Unwrap(gate).NativeHandle, Unwrap(up).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0)
        {
            var desc = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = count,
                SegmentId = segmentId,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGegluPair(Plan, in desc), "PlanAddGegluPair");
        }

        public void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0, GpuDType dtype = GpuDType.Bf16)
        {
            var desc = new MxAddBiasDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Bias = Unwrap(bias).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddAddBias(Plan, in desc), "PlanAddAddBias");
        }

        public void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16)
        {
            var desc = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                Count = count,
                SegmentId = segmentId,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddAddResidual(Plan, in desc), "PlanAddAddResidual");
        }

        public void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0)
        {
            var desc = new MxResidualGateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                HiddenDim = hiddenDim,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Residual = Unwrap(residual).NativeHandle,
                Gate = Unwrap(gate).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddResidualGate(Plan, in desc), "PlanAddResidualGate");
        }

        public void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0, GpuDType dtype = GpuDType.Bf16)
        {
            var desc = new MxConcatSeqDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                SegmentId = segmentId,
                CountA = countA,
                CountB = countB,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConcatSeq(Plan, in desc), "PlanAddConcatSeq");
        }

        public void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0)
        {
            var desc = new MxCopySubmatrixDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                Cols = cols,
                SrcStrideCols = srcStrideCols,
                SrcRowOffset = srcRowOffset,
                SrcColOffset = srcColOffset,
                SegmentId = segmentId,
                Src = Unwrap(src).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddCopySubmatrix(Plan, in desc), "PlanAddCopySubmatrix");
        }

        public void AddEmbedBf16(IGpuBuffer? tokenIdsI32, IGpuBuffer tableBf16, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int baseOffset = 0, int segmentId = 0)
        {
            var desc = new MxEmbedBf16Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                Dim = hiddenDim,
                VocabSize = vocabSize,
                Base = baseOffset,
                SegmentId = segmentId,
                Ids = tokenIdsI32 is not null ? Unwrap(tokenIdsI32).NativeHandle : IntPtr.Zero,
                Table = Unwrap(tableBf16).NativeHandle,
                Out = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddEmbedBf16(Plan, in desc), "PlanAddEmbedBf16");
        }

        public void AddEmbedI8(IGpuBuffer tokenIdsI32, IGpuBuffer tableI8, IGpuBuffer rowScalesF32, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int segmentId = 0)
        {
            var desc = new MxEmbedI8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxEmbedI8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                HiddenDim = hiddenDim,
                VocabSize = vocabSize,
                SegmentId = segmentId,
                TokenIds = Unwrap(tokenIdsI32).NativeHandle,
                WeightI8 = Unwrap(tableI8).NativeHandle,
                WeightScale = Unwrap(rowScalesF32).NativeHandle,
                Out = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddEmbedI8(Plan, in desc), "PlanAddEmbedI8");
        }

        public void AddRope(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddRope(Plan, Unwrap(x).NativeHandle, Unwrap(cosSinTable).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddRopeInterleaved(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddRopeInterleaved(Plan, Unwrap(x).NativeHandle, Unwrap(cosSinTable).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddFlashSdpa(Plan, Unwrap(q).NativeHandle, Unwrap(k).NativeHandle, Unwrap(v).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddSdpaMasked(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer? validSeqLenI32, IGpuBuffer y,
            int seqLen, int numHeads, int headDim, int segmentId = 0)
        {
            var desc = new MxSdpaMaskedDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSdpaMaskedDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqLen = seqLen,
                NumHeads = numHeads,
                HeadDim = headDim,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                ValidSeqLenI32 = validSeqLenI32 is not null ? Unwrap(validSeqLenI32).NativeHandle : IntPtr.Zero,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSdpaMasked(Plan, in desc), "PlanAddSdpaMasked");
        }

        public void AddGqaSdpa(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
            int seqLen, int numQHeads, int numKvHeads, int headDim,
            bool isCausal = false, int segmentId = 0)
        {
            var desc = new MxGqaSdpaDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGqaSdpaDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqLen = seqLen,
                NumQHeads = numQHeads,
                NumKvHeads = numKvHeads,
                HeadDim = headDim,
                IsCausal = isCausal ? 1 : 0,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGqaSdpa(Plan, in desc), "PlanAddGqaSdpa");
        }

        public void AddGqaAttnCache(
            IGpuBuffer qAndGate, IGpuBuffer kIn, IGpuBuffer vIn,
            IGpuBuffer qNormW, IGpuBuffer kNormW,
            IGpuBuffer kCache, IGpuBuffer vCache, IGpuBuffer y,
            int seqLen, int startPos, int capacity, bool isCausal = true,
            IGpuBuffer? posBufI32 = null, int segmentId = 0)
        {
            var desc = new MxGqaAttnCacheDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGqaAttnCacheDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                StartPos = startPos,
                Capacity = capacity,
                Causal = isCausal ? 1 : 0,
                SegmentId = segmentId,
                QAndGate = Unwrap(qAndGate).NativeHandle,
                KIn = Unwrap(kIn).NativeHandle,
                VIn = Unwrap(vIn).NativeHandle,
                QNormW = Unwrap(qNormW).NativeHandle,
                KNormW = Unwrap(kNormW).NativeHandle,
                KCache = Unwrap(kCache).NativeHandle,
                VCache = Unwrap(vCache).NativeHandle,
                Out = Unwrap(y).NativeHandle,
                PosBuf = posBufI32 is not null ? Unwrap(posBufI32).NativeHandle : IntPtr.Zero,
            };
            Check(MxNativeMethods.PlanAddGqaAttnCache(Plan, in desc), "PlanAddGqaAttnCache");
        }

        public void AddLogitsGemvBf16(IGpuBuffer xBf16, IGpuBuffer tableBf16, IGpuBuffer outBf16, int rows, int k, int segmentId = 0)
        {
            var desc = new MxLogitsGemvBf16Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxLogitsGemvBf16Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                K = k,
                SegmentId = segmentId,
                X = Unwrap(xBf16).NativeHandle,
                Table = Unwrap(tableBf16).NativeHandle,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddLogitsGemvBf16(Plan, in desc), "PlanAddLogitsGemvBf16");
        }


        public void AddSplitQkv(IGpuBuffer qkv, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, int rows, int hiddenDim, int segmentId = 0)
        {
            var desc = new MxSplitQkvDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSplitQkvDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                Dim = hiddenDim,
                SegmentId = segmentId,
                Qkv = Unwrap(qkv).NativeHandle,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSplitQkv(Plan, in desc), "PlanAddSplitQkv");
        }
    }
}
