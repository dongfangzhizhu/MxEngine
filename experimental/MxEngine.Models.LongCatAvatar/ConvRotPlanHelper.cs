using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Shared helper for emitting Int8-ConvRot W8A8 Tensor Core Linear layers and ABI v0.9 Plan ops
/// (reused by Whisper-Large-V3, UMT5-XXL, and LongCat-Avatar-1.6 DiT).
/// </summary>
internal static class ConvRotPlanHelper
{
    public static void Check(MxStatus status, string opName)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"L0 op '{opName}' failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    public static IntPtr AllocAct(MxContextHandle ctx, ulong bytes, List<IntPtr> owned)
    {
        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr buf), "BufAlloc(Activation)");
        owned.Add(buf);
        return buf;
    }

    /// <summary>
    /// Emits W8A8 Int8-ConvRot Linear: <c>y[rows, outDim] = x[rows, inDim] @ W_i8^T + bias</c>
    /// using Regular Hadamard H4^4 rotation + INT8 Tensor Core GEMM + FP32 scale dequant.
    /// </summary>
    public static void AddConvRotLinear(
        MxPlanHandle plan,
        ResidentWeightStore weights,
        string prefix,
        IntPtr xBf16,
        IntPtr yBf16,
        IntPtr scratchActI8,
        IntPtr scratchActScaleF32,
        IntPtr scratchGemmI32,
        int rows,
        int inDim,
        int outDim,
        int segmentId,
        bool hasBias = true)
    {
        IntPtr wI8 = weights.GetRequiredWeight($"{prefix}.weight");
        IntPtr wScale = weights.GetRequiredWeight($"{prefix}.weight_scale");

        var qDesc = new MxFwht256QuantI8Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            InDType = MxDType.BF16,
            Rows = rows,
            Cols = inDim,
            SegmentId = segmentId,
            X = xBf16,
            OutI8 = scratchActI8,
            OutScale = scratchActScaleF32,
        };
        Check(MxNativeMethods.PlanAddFwht256QuantI8(plan, in qDesc), $"{prefix}.fwht_qi8");

        var gDesc = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = rows,
            N = outDim,
            K = inDim,
            DTypeA = MxDType.I8,
            DTypeB = MxDType.I8,
            DTypeC = MxDType.I32,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = segmentId,
            Alpha = 1.0f,
            Beta = 0.0f,
            A = scratchActI8,
            B = wI8,
            C = scratchGemmI32,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in gDesc), $"{prefix}.gemm_i8");

        var dDesc = new MxDequantI32Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxDequantI32Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            OutDType = MxDType.BF16,
            Rows = rows,
            Cols = outDim,
            SegmentId = segmentId,
            CI32 = scratchGemmI32,
            XScale = scratchActScaleF32,
            WScale = wScale,
            Out = yBf16,
        };
        Check(MxNativeMethods.PlanAddDequantI32(plan, in dDesc), $"{prefix}.dequant_i32");

        if (hasBias && weights.Header.Tensors.ContainsKey($"{prefix}.bias"))
        {
            IntPtr bias = weights.GetRequiredWeight($"{prefix}.bias");
            var bDesc = new MxAddBiasDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                Cols = outDim,
                SegmentId = segmentId,
                X = yBf16,
                Bias = bias,
                Out = yBf16,
            };
            Check(MxNativeMethods.PlanAddAddBias(plan, in bDesc), $"{prefix}.bias");
        }
    }

    public static void AddLayerNorm(
        MxPlanHandle plan, IntPtr x, IntPtr weight, IntPtr bias, IntPtr shift, IntPtr scale, IntPtr y,
        int rows, int hiddenDim, float eps, int segmentId)
    {
        var desc = new MxLayerNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxLayerNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Rows = rows,
            HiddenDim = hiddenDim,
            SegmentId = segmentId,
            Eps = eps,
            X = x,
            Weight = weight,
            Bias = bias,
            Shift = shift,
            Scale = scale,
            Y = y,
        };
        Check(MxNativeMethods.PlanAddLayerNorm(plan, in desc), "layernorm");
    }

    public static void AddResidual(MxPlanHandle plan, IntPtr a, IntPtr b, IntPtr dst, long count, int segmentId)
    {
        var desc = new MxElemBinaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = segmentId,
            A = a,
            B = b,
            Out = dst,
        };
        Check(MxNativeMethods.PlanAddAddResidual(plan, in desc), "add_residual");
    }

    public static ushort FloatToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return (ushort)(bits >> 16);
    }

    public static float Bf16ToFloat(ushort bf16) =>
        BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
}
