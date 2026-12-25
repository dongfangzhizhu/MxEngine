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
    private sealed partial class CudaGpuPlanBuilder
    {
        public void AddDequantGguf(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, GgufQuantType quantType, int segmentId = 0)
        {
            var desc = new MxDequantGgufDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantGgufDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                GgmlType = (int)quantType,
                SegmentId = segmentId,
                NumBlocks = numBlocks,
                Blocks = Unwrap(blocksU8).NativeHandle,
                OutBf16 = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantGguf(Plan, in desc), $"PlanAddDequantGguf({quantType})");
        }

        public void AddVaeResShortcut(IGpuBuffer x, IGpuBuffer y, int mode, int cIn, int cOut, int hIn, int wIn, int factorS, int factorT, int segmentId = 0)
        {
            var desc = new MxVaeResShortcutDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeResShortcutDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Mode = mode,
                CIn = cIn,
                COut = cOut,
                HIn = hIn,
                WIn = wIn,
                FactorS = factorS,
                FactorT = factorT,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddVaeResShortcut(Plan, in desc), $"PlanAddVaeResShortcut(mode={mode})");
        }

        public void AddDequantFp8(
            IGpuBuffer srcFp8, IGpuBuffer? scaleF32, IGpuBuffer outBf16,
            int rows, int cols, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, int segmentId = 0)
        {
            var desc = new MxDequantFp8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantFp8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Fp8DType = MapDType(fp8DType),
                ScaleMode = scaleMode,
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                SrcFp8 = Unwrap(srcFp8).NativeHandle,
                ScaleF32 = scaleF32 is not null ? Unwrap(scaleF32).NativeHandle : IntPtr.Zero,
                OutBf16 = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantFp8(Plan, in desc), $"PlanAddDequantFp8({fp8DType})");
        }

        public void AddFp8Gemm(
            IGpuBuffer aFp8, IGpuBuffer bFp8, IGpuBuffer cOut,
            int m, int n, int k,
            GpuDType dtypeA = GpuDType.Fp8E4M3, GpuDType dtypeB = GpuDType.Fp8E4M3, GpuDType dtypeC = GpuDType.Bf16,
            IGpuBuffer? aScaleF32 = null, IGpuBuffer? bScaleF32 = null,
            float alpha = 1.0f, float beta = 0.0f, bool fastAccum = true, int segmentId = 0)
        {
            var desc = new MxFp8GemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxFp8GemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DTypeA = MapDType(dtypeA),
                DTypeB = MapDType(dtypeB),
                DTypeC = MapDType(dtypeC),
                M = m,
                N = n,
                K = k,
                Alpha = alpha,
                Beta = beta,
                FastAccum = fastAccum ? 1 : 0,
                SegmentId = segmentId,
                A = Unwrap(aFp8).NativeHandle,
                B = Unwrap(bFp8).NativeHandle,
                C = Unwrap(cOut).NativeHandle,
                AScaleF32 = aScaleF32 is not null ? Unwrap(aScaleF32).NativeHandle : IntPtr.Zero,
                BScaleF32 = bScaleF32 is not null ? Unwrap(bScaleF32).NativeHandle : IntPtr.Zero,
            };
            Check(MxNativeMethods.PlanAddFp8Gemm(Plan, in desc), $"PlanAddFp8Gemm({m}x{n}x{k})");
        }

        public void AddQuantFp8(IGpuBuffer srcBf16, IGpuBuffer outFp8, IGpuBuffer outScaleF32, int rows, int cols, int segmentId = 0)
        {
            var desc = new MxQuantFp8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxQuantFp8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                SrcBf16 = Unwrap(srcBf16).NativeHandle,
                OutFp8 = Unwrap(outFp8).NativeHandle,
                OutScaleF32 = Unwrap(outScaleF32).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddQuantFp8(Plan, in desc), $"PlanAddQuantFp8({rows}x{cols})");
        }

        public void AddFusedW8A16Fp8Gemm(
            IGpuBuffer aBf16, IGpuBuffer bFp8, IGpuBuffer? bScaleF32, IGpuBuffer cBf16,
            int m, int n, int k,
            GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, float alpha = 1.0f, float beta = 0.0f, int segmentId = 0)
        {
            var desc = new MxFusedW8A16Fp8GemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxFusedW8A16Fp8GemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Fp8DType = MapDType(fp8DType),
                ScaleMode = scaleMode,
                M = m,
                N = n,
                K = k,
                SegmentId = segmentId,
                Alpha = alpha,
                Beta = beta,
                ABf16 = Unwrap(aBf16).NativeHandle,
                BFp8 = Unwrap(bFp8).NativeHandle,
                BScaleF32 = bScaleF32 is not null ? Unwrap(bScaleF32).NativeHandle : IntPtr.Zero,
                CBf16 = Unwrap(cBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddFusedW8A16Fp8Gemm(Plan, in desc), $"PlanAddFusedW8A16Fp8Gemm({m}x{n}x{k})");
        }

        public void AddW4A16Gemm(
            IGpuBuffer aBf16, IGpuBuffer qweightU32, IGpuBuffer scalesBf16, IGpuBuffer? qzerosU32, IGpuBuffer cBf16,
            int m, int n, int k, int groupSize = 128, int format = 0, int segmentId = 0)
        {
            var desc = new MxW4A16GemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxW4A16GemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Format = format,
                GroupSize = groupSize,
                M = m,
                N = n,
                K = k,
                SegmentId = segmentId,
                ABf16 = Unwrap(aBf16).NativeHandle,
                QWeightU32 = Unwrap(qweightU32).NativeHandle,
                ScalesBf16 = Unwrap(scalesBf16).NativeHandle,
                QZerosU32 = qzerosU32 is not null ? Unwrap(qzerosU32).NativeHandle : IntPtr.Zero,
                CBf16 = Unwrap(cBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddW4A16Gemm(Plan, in desc), $"PlanAddW4A16Gemm(fmt={format},{m}x{n}x{k})");
        }

        public void AddCrossAttn(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
            int seqQ, int seqKv, int numHeads, int headDim, float scale,
            IGpuBuffer? attnBias = null, int segmentId = 0)
        {
            var desc = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = seqQ,
                SeqKv = seqKv,
                NumHeads = numHeads,
                HeadDim = headDim,
                Scale = scale,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                AttnBias = attnBias is not null ? Unwrap(attnBias).NativeHandle : IntPtr.Zero,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddCrossAttn(Plan, in desc), "PlanAddCrossAttn");
        }

        public void AddGroupNorm(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer y,
            int c, int h, int w, int numGroups = 32, bool applySilu = false, float eps = 1e-6f, int segmentId = 0)
        {
            var desc = new MxGroupNormDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGroupNormDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                H = h,
                W = w,
                NumGroups = numGroups,
                ApplySilu = applySilu ? 1 : 0,
                SegmentId = segmentId,
                Eps = eps,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = Unwrap(bias).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGroupNorm(Plan, in desc), "PlanAddGroupNorm");
        }

        public void AddConv2d(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int h, int w, int kSize, int pad, int segmentId = 0)
        {
            var desc = new MxConv2dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                H = h,
                W = w,
                KSize = kSize,
                Pad = pad,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv2d(Plan, in desc), "PlanAddConv2d");
        }

        public void AddConv2dStride2(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int h, int w, int segmentId = 0, int pad = 0)
        {
            var desc = new MxConv2dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                H = h,
                W = w,
                KSize = 3,
                Pad = pad,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv2dS2(Plan, in desc), "PlanAddConv2dS2");
        }

        public void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0)
        {
            var desc = new MxUpsample2xDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxUpsample2xDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                H = h,
                W = w,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddUpsample2x(Plan, in desc), "PlanAddUpsample2x");
        }

        public void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0)
        {
            var desc = new MxVaeAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                SpatialLen = spatialLen,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddVaeAttn(Plan, in desc), "PlanAddVaeAttn");
        }

        public void AddNchwToNhwc(IGpuBuffer xNchw, IGpuBuffer yNhwc, int h, int w, int segmentId = 0)
        {
            var desc = new MxNchwToNhwcDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h,
                W = w,
                SegmentId = segmentId,
                XNchw = Unwrap(xNchw).NativeHandle,
                YNhwc = Unwrap(yNhwc).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddNchwToNhwc(Plan, in desc), "PlanAddNchwToNhwc");
        }

        public void AddNhwcToNchw(IGpuBuffer xNhwc, IGpuBuffer yNchw, int h, int w, int segmentId = 0)
        {
            var desc = new MxNchwToNhwcDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h,
                W = w,
                SegmentId = segmentId,
                XNchw = Unwrap(xNhwc).NativeHandle,
                YNhwc = Unwrap(yNchw).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddNhwcToNchw(Plan, in desc), "PlanAddNhwcToNchw");
        }

        public void AddConv1d(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int length, int kSize, int stride = 1, int pad = 0, int dilation = 1,
            bool applyGelu = false, GpuDType dtype = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxConv1dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                CIn = cIn,
                COut = cOut,
                LIn = length,
                KSize = kSize,
                Stride = stride,
                Pad = pad,
                Dilation = dilation,
                ApplyGelu = applyGelu ? 1 : 0,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv1d(Plan, in desc), "PlanAddConv1d");
        }

        public void AddConv3dCausal(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int tLen, int h, int w, int kt, int kh, int kw, int padH = 1, int padW = 1, int segmentId = 0)
        {
            var desc = new MxConv3dCausalDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv3dCausalDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                TLen = tLen,
                H = h,
                W = w,
                Kt = kt,
                Kh = kh,
                Kw = kw,
                PadH = padH,
                PadW = padW,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv3dCausal(Plan, in desc), "PlanAddConv3dCausal");
        }

        public void AddSnake(IGpuBuffer x, IGpuBuffer alpha, IGpuBuffer y, int channels, int length, int segmentId = 0)
        {
            var desc = new MxSnakeDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSnakeDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Channels = channels,
                Length = length,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Alpha = Unwrap(alpha).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSnake(Plan, in desc), "PlanAddSnake");
        }

        public void AddConvRotLinear(
            IGpuWeightStore weights, string prefix,
            IGpuBuffer x, IGpuBuffer y,
            IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32,
            int rows, int inDim, int outDim,
            int segmentId = 0, bool hasBias = true)
        {
            if (weights is not CudaGpuWeightStore ws)
            {
                throw new ArgumentException($"ConvRot linear requires a SafeTensors IGpuWeightStore (got {weights.GetType().Name}).", nameof(weights));
            }
            ConvRotPlanOps.AddConvRotLinear(
                Plan, ws.Inner, prefix,
                Unwrap(x).NativeHandle, Unwrap(y).NativeHandle,
                Unwrap(actI8).NativeHandle, Unwrap(actScale).NativeHandle, Unwrap(gemmI32).NativeHandle,
                rows, inDim, outDim, segmentId, hasBias);
        }

        public void AddDequantQ4KM(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, int segmentId = 0)
        {
            var desc = new MxDequantQ4KMDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantQ4KMDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                NumBlocks = numBlocks,
                SegmentId = segmentId,
                Blocks = Unwrap(blocksU8).NativeHandle,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantQ4KM(Plan, in desc), "PlanAddDequantQ4KM");
        }

        public void AddSvdqInt4DequantBf16(
            IGpuBuffer qweightI8, IGpuBuffer wscalesBf16, IGpuBuffer? smoothFactorBf16, IGpuBuffer outBf16,
            int rows, int cols, int groupSize = 64, int segmentId = 0)
        {
            var desc = new MxSvdqInt4DequantDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSvdqInt4DequantDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                Cols = cols,
                GroupSize = groupSize,
                SegmentId = segmentId,
                QWeight = Unwrap(qweightI8).NativeHandle,
                WScales = Unwrap(wscalesBf16).NativeHandle,
                SmoothFactor = smoothFactorBf16 is not null ? Unwrap(smoothFactorBf16).NativeHandle : IntPtr.Zero,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSvdqInt4DequantBf16(Plan, in desc), "PlanAddSvdqInt4DequantBf16");
        }

        public void AddDequantI8(IGpuBuffer weightI8, IGpuBuffer rowScalesF32, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxDequantI8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantI8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                OutDType = MapDType(outDType),
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                WeightI8 = Unwrap(weightI8).NativeHandle,
                WeightScale = Unwrap(rowScalesF32).NativeHandle,
                Out = Unwrap(outBuf).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantI8(Plan, in desc), "PlanAddDequantI8");
        }

        public void AddDequantW4A8(
            IGpuBuffer weightPackedU8, IGpuBuffer codebookF32, IGpuBuffer sChannelF32, IGpuBuffer sRelFp8, IGpuBuffer outBuf,
            int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxDequantW4A8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantW4A8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                OutDType = MapDType(outDType),
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                WeightPacked = Unwrap(weightPackedU8).NativeHandle,
                Codebook = Unwrap(codebookF32).NativeHandle,
                SChannel = Unwrap(sChannelF32).NativeHandle,
                SRelFp8 = Unwrap(sRelFp8).NativeHandle,
                Out = Unwrap(outBuf).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantW4A8(Plan, in desc), "PlanAddDequantW4A8");
        }

        public void AddLoraLinearBypass(
            IGpuWeightPatch patch, string baseLinearKey,
            IGpuBuffer xBf16, IGpuBuffer yBf16, IGpuBuffer loraMidBf16,
            int rows, int segmentId = 0)
        {
            if (patch is not CudaGpuWeightPatch wp)
            {
                throw new ArgumentException($"Unsupported IGpuWeightPatch implementation: {patch.GetType().Name}.", nameof(patch));
            }
            if (!wp.Inner.TryGetLayer(baseLinearKey, out LoraLayerEntry entry)) return;

            var downDesc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = rows,
                N = entry.Rank,
                K = entry.InDim,
                DTypeA = MxDType.BF16,
                DTypeB = MxDType.BF16,
                DTypeC = MxDType.BF16,
                TransA = 0,
                TransB = 1,
                SegmentId = segmentId,
                Alpha = 1.0f,
                Beta = 0.0f,
                A = Unwrap(xBf16).NativeHandle,
                B = entry.DownBufferBf16,
                C = Unwrap(loraMidBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in downDesc), $"LoraDown({baseLinearKey})");

            var upDesc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = rows,
                N = entry.OutDim,
                K = entry.Rank,
                DTypeA = MxDType.BF16,
                DTypeB = MxDType.BF16,
                DTypeC = MxDType.BF16,
                TransA = 0,
                TransB = 1,
                SegmentId = segmentId,
                Alpha = entry.Scale,
                Beta = 1.0f,
                A = Unwrap(loraMidBf16).NativeHandle,
                B = entry.UpBufferBf16,
                C = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in upDesc), $"LoraUp({baseLinearKey})");
        }

        public void AddCustomOp(
            string opName,
            IReadOnlyList<IGpuBuffer> buffers,
            ReadOnlySpan<byte> userData = default,
            int segmentId = 0)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(opName);
            // P2-2 / P3-2: Audited built-in host primitives (`mx.primitive.*`) are safe for all plugins;
            // third-party native custom ops continue to require explicit `native.ops` permission (Audit E01).
            bool isBuiltInPrimitive = opName.StartsWith("mx.primitive.", StringComparison.Ordinal);
            if (!_allowNativeOps && !isBuiltInPrimitive)
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not permitted to invoke native custom op '{opName}' (requires 'native.ops' permission, Audit E01).");
            }
            ArgumentNullException.ThrowIfNull(buffers);
            Span<IntPtr> ptrs = stackalloc IntPtr[buffers.Count];
            for (int i = 0; i < buffers.Count; i++) ptrs[i] = Unwrap(buffers[i]).NativeHandle;
            Check(MxNativeMethods.PlanAddCustomOp(Plan, opName, ptrs, userData, segmentId), $"PlanAddCustomOp({opName})");
        }

        public void AddPtxKernel(
            string moduleId,
            string kernelName,
            uint gridX, uint gridY, uint gridZ,
            uint blockX, uint blockY, uint blockZ,
            uint sharedMemBytes,
            IReadOnlyList<IGpuBuffer> buffers,
            ReadOnlySpan<byte> scalarArgs = default,
            ReadOnlySpan<uint> scalarArgSizes = default,
            int segmentId = 0)
        {
            if (!_allowNativePtx)
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not permitted to launch PTX kernel '{moduleId}:{kernelName}' (requires 'native.ptx' permission, Audit E01).");
            }
            if (_allowedPtxModules is not null && !_allowedPtxModules.Contains(moduleId))
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not authorized to launch undeclared PTX module '{moduleId}' (Audit E01).");
            }
            ArgumentNullException.ThrowIfNull(buffers);
            Span<IntPtr> ptrs = stackalloc IntPtr[buffers.Count];
            for (int i = 0; i < buffers.Count; i++) ptrs[i] = Unwrap(buffers[i]).NativeHandle;
            Check(MxNativeMethods.PlanAddPtxKernel(
                Plan, moduleId, kernelName,
                gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes,
                ptrs, scalarArgs, scalarArgSizes, segmentId), $"PlanAddPtxKernel({moduleId}:{kernelName})");
        }

        public IGpuPlan Compile(bool enableCudaGraph = true)
        {
            MxPlanHandle handle = Plan;
            Check(MxNativeMethods.PlanCompile(handle, enableCudaGraph), "PlanCompile");
            var info = new MxPlanInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            _ = MxNativeMethods.PlanGetInfo(handle, ref info);
            _plan = null;
            return new CudaGpuPlan(handle, info.UsingCudaGraph != 0, (int)info.OpCount);
        }

        public void Dispose()
        {
            _plan?.Dispose();
            _plan = null;
        }
    }
}
