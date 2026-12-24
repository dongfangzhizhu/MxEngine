using System.Runtime.InteropServices;
using MxEngine.Interop;

namespace MxEngine.Runtime;

/// <summary>
/// Single-source-of-truth Plan builder helpers for W8A8 Int8-ConvRot Tensor Core linear layers,
/// BF16 GEMMs, RMSNorm/LayerNorm, and residual additions (eliminates 5x duplication per Audit P2-03).
/// </summary>
public static class ConvRotPlanOps
{
    /// <summary>Asserts that an L0 native call returned <see cref="MxStatus.Ok"/>.</summary>
    public static void Check(MxStatus status, string opName)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"L0 op '{opName}' failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <summary>Allocates an activation buffer in <see cref="MxMemPool.Activation"/> and tracks it for disposal.</summary>
    public static IntPtr AllocAct(MxContextHandle ctx, ulong bytes, List<IntPtr> owned)
    {
        ArgumentNullException.ThrowIfNull(owned);
        Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr buf), "BufAlloc(Activation)");
        owned.Add(buf);
        return buf;
    }

    /// <summary>Appends an RMSNorm op with optional AdaLN shift/scale.</summary>
    public static void AddRmsNorm(
        MxPlanHandle plan, IntPtr x, IntPtr weight, IntPtr y,
        int rows, int hiddenDim, int segmentId, float eps = 1e-6f, IntPtr shift = default, IntPtr scale = default)
    {
        var desc = new MxRmsNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Rows = rows,
            HiddenDim = hiddenDim,
            SegmentId = segmentId,
            Eps = eps,
            X = x,
            Weight = weight,
            Shift = shift,
            Scale = scale,
            Y = y,
        };
        Check(MxNativeMethods.PlanAddRmsNorm(plan, in desc), "rmsnorm");
    }

    /// <summary>Appends a LayerNorm op with optional weight, bias, and AdaLN shift/scale.</summary>
    public static void AddLayerNorm(
        MxPlanHandle plan, IntPtr x, IntPtr y,
        int rows, int hiddenDim, int segmentId,
        float eps = 1e-6f, IntPtr weight = default, IntPtr bias = default, IntPtr shift = default, IntPtr scale = default)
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

    /// <summary>Appends a BF16 elementwise residual addition op.</summary>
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

    /// <summary>Appends a dense BF16 GEMM op (<c>C = alpha * A @ B^T + beta * C</c>).</summary>
    public static void AddBf16Gemm(
        MxPlanHandle plan, IntPtr a, IntPtr b, IntPtr c, int m, int n, int k, int segmentId,
        string opName = "bf16_gemm", float alpha = 1.0f, float beta = 0.0f)
    {
        var g = new MxGemmDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            M = m,
            N = n,
            K = k,
            DTypeA = MxDType.BF16,
            DTypeB = MxDType.BF16,
            DTypeC = MxDType.BF16,
            TransA = 0,
            TransB = 1,
            QuantScheme = MxQuantScheme.None,
            SegmentId = segmentId,
            Alpha = alpha,
            Beta = beta,
            A = a,
            B = b,
            C = c,
        };
        Check(MxNativeMethods.PlanAddGemm(plan, in g), opName);
    }

    /// <summary>
    /// Appends a zero-copy low-rank BF16 LoRA bypass (<c>out += scale * (x @ down^T) @ up^T</c>)
    /// when <paramref name="loraPatch"/> adapts <paramref name="loraKey"/> (AGENTS.md A-33, Audit E07).
    /// </summary>
    public static bool AddLoraBypass(
        MxPlanHandle plan,
        WeightPatch? loraPatch,
        string loraKey,
        IntPtr xBf16,
        IntPtr outBf16,
        IntPtr dLoraMidBf16,
        int rows,
        int segmentId)
    {
        if (loraPatch is null || dLoraMidBf16 == IntPtr.Zero || !loraPatch.TryGetLayer(loraKey, out LoraLayerEntry lora))
        {
            return false;
        }
        AddBf16Gemm(plan, xBf16, lora.DownBufferBf16, dLoraMidBf16, rows, lora.Rank, lora.InDim, segmentId, $"lora_down({loraKey})", alpha: 1.0f, beta: 0.0f);
        AddBf16Gemm(plan, dLoraMidBf16, lora.UpBufferBf16, outBf16, rows, lora.OutDim, lora.Rank, segmentId, $"lora_up({loraKey})", alpha: lora.Scale, beta: 1.0f);
        return true;
    }

    /// <summary>
    /// Appends a W8A8 Int8-ConvRot Tensor Core linear layer (<c>FWHT-256 + INT8 GEMM + FP32 scale dequant + optional bias</c>).
    /// </summary>
    public static void AddConvRotLinear(
        MxPlanHandle plan,
        ResidentWeightStore weights,
        string prefix,
        IntPtr xBf16,
        IntPtr yBf16,
        IntPtr actI8,
        IntPtr actScale,
        IntPtr gemmI32,
        int rows,
        int inDim,
        int outDim,
        int segmentId,
        bool hasBias = false)
    {
        ArgumentNullException.ThrowIfNull(weights);
        var qDesc = new MxFwht256QuantI8Desc
        {
            StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8Desc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            InDType = MxDType.BF16,
            Rows = rows,
            Cols = inDim,
            SegmentId = segmentId,
            X = xBf16,
            OutI8 = actI8,
            OutScale = actScale,
        };
        Check(MxNativeMethods.PlanAddFwht256QuantI8(plan, in qDesc), $"{prefix}.fwht_qi8");
        AddConvRotLinearTail(plan, weights, prefix, actI8, actScale, gemmI32, yBf16,
            rows, inDim, outDim, segmentId, hasBias);
    }

    /// <summary>
    /// Appends a ConvRot linear whose input is fused RMSNorm(x) in FP32 (no BF16 round-trip before
    /// rotation), matching comfy_kitchen's <c>int8_linear(input_act="rms_norm")</c> path.
    /// </summary>
    public static void AddConvRotLinearRmsNorm(
        MxPlanHandle plan,
        ResidentWeightStore weights,
        string prefix,
        IntPtr xBf16,
        IntPtr normWeight,
        float eps,
        IntPtr yBf16,
        IntPtr actI8,
        IntPtr actScale,
        IntPtr gemmI32,
        int rows,
        int inDim,
        int outDim,
        int segmentId,
        bool hasBias = false)
    {
        ArgumentNullException.ThrowIfNull(weights);
        var qDesc = new MxFwht256QuantI8RmsNormDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8RmsNormDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            Rows = rows,
            Cols = inDim,
            SegmentId = segmentId,
            Eps = eps,
            X = xBf16,
            NormWeight = normWeight,
            OutI8 = actI8,
            OutScale = actScale,
        };
        Check(MxNativeMethods.PlanAddFwht256QuantI8RmsNorm(plan, in qDesc), $"{prefix}.fwht_qi8_rmsnorm");
        AddConvRotLinearTail(plan, weights, prefix, actI8, actScale, gemmI32, yBf16,
            rows, inDim, outDim, segmentId, hasBias);
    }

    /// <summary>
    /// Appends a ConvRot linear whose input is fused SwiGLU(gate, up) in FP32 (no BF16 round-trip
    /// before rotation), matching comfy_kitchen's <c>int8_linear(input_act="swiglu")</c> path.
    /// </summary>
    public static void AddConvRotLinearSwiglu(
        MxPlanHandle plan,
        ResidentWeightStore weights,
        string prefix,
        IntPtr gateBf16,
        IntPtr upBf16,
        IntPtr yBf16,
        IntPtr actI8,
        IntPtr actScale,
        IntPtr gemmI32,
        int rows,
        int inDim,
        int outDim,
        int segmentId,
        bool hasBias = false)
    {
        ArgumentNullException.ThrowIfNull(weights);
        var qDesc = new MxFwht256QuantI8SwigluDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxFwht256QuantI8SwigluDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            Rows = rows,
            Cols = inDim,
            SegmentId = segmentId,
            Gate = gateBf16,
            Up = upBf16,
            OutI8 = actI8,
            OutScale = actScale,
        };
        Check(MxNativeMethods.PlanAddFwht256QuantI8Swiglu(plan, in qDesc), $"{prefix}.fwht_qi8_swiglu");
        AddConvRotLinearTail(plan, weights, prefix, actI8, actScale, gemmI32, yBf16,
            rows, inDim, outDim, segmentId, hasBias);
    }

    private static void AddConvRotLinearTail(
        MxPlanHandle plan,
        ResidentWeightStore weights,
        string prefix,
        IntPtr actI8,
        IntPtr actScale,
        IntPtr gemmI32,
        IntPtr yBf16,
        int rows,
        int inDim,
        int outDim,
        int segmentId,
        bool hasBias)
    {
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
            A = actI8,
            B = weights.GetRequiredWeight($"{prefix}.weight"),
            C = gemmI32,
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
            CI32 = gemmI32,
            XScale = actScale,
            WScale = weights.GetRequiredWeight($"{prefix}.weight_scale"),
            Out = yBf16,
        };
        Check(MxNativeMethods.PlanAddDequantI32(plan, in dDesc), $"{prefix}.dequant_i32");

        if (hasBias && weights.HasWeight($"{prefix}.bias"))
        {
            var bDesc = new MxAddBiasDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                Cols = outDim,
                SegmentId = segmentId,
                X = yBf16,
                Bias = weights.GetRequiredWeight($"{prefix}.bias"),
                Out = yBf16,
            };
            Check(MxNativeMethods.PlanAddAddBias(plan, in bDesc), $"{prefix}.bias");
        }
    }

    /// <summary>Appends a 4D/1D NeoX half-split RoPE rotation op to Q or K (Audit S0-04).</summary>
    public static void AddRope(
        MxPlanHandle plan, IntPtr x, IntPtr ropeSinCosF32, IntPtr outBuf,
        int seqLen, int numHeads, int headDim, int segmentId)
    {
        var desc = new MxRopeDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxRopeDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            SeqLen = seqLen,
            NumHeads = numHeads,
            HeadDim = headDim,
            SegmentId = segmentId,
            X = x,
            RopeSinCos = ropeSinCosF32,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddRope(plan, in desc), "rope");
    }

    /// <summary>Appends an interleaved complex RoPE rotation op (<c>(cos, sin)</c> pairs) to Q or K.</summary>
    public static void AddRopeInterleaved(
        MxPlanHandle plan, IntPtr x, IntPtr ropeCosSinF32, IntPtr outBuf,
        int seqLen, int numHeads, int headDim, int segmentId)
    {
        var desc = new MxRopeDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxRopeDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            SeqLen = seqLen,
            NumHeads = numHeads,
            HeadDim = headDim,
            SegmentId = segmentId,
            X = x,
            RopeSinCos = ropeCosSinF32,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddRopeInterleaved(plan, in desc), "rope_interleaved");
    }

    /// <summary>Appends an elementwise SiLU activation op (BF16 or F32).</summary>
    public static void AddSilu(MxPlanHandle plan, IntPtr x, IntPtr outBuf, long count, int segmentId, MxDType dtype = MxDType.BF16)
    {
        var desc = new MxElemUnaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = dtype,
            Count = count,
            SegmentId = segmentId,
            X = x,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddSilu(plan, in desc), "silu");
    }

    /// <summary>Appends an elementwise BF16 Tanh activation op.</summary>
    public static void AddTanh(MxPlanHandle plan, IntPtr x, IntPtr outBuf, long count, int segmentId)
    {
        var desc = new MxElemUnaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = segmentId,
            X = x,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddTanh(plan, in desc), "tanh");
    }

    /// <summary>Appends a SwiGLU pair op (<c>SiLU(gate) * up</c>).</summary>
    public static void AddSwigluPair(MxPlanHandle plan, IntPtr gate, IntPtr up, IntPtr outBuf, long count, int segmentId)
    {
        var desc = new MxElemBinaryDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            Count = count,
            SegmentId = segmentId,
            A = gate,
            B = up,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddSwigluPair(plan, in desc), "swiglu_pair");
    }

    /// <summary>Appends a general GQA SDPA op (causal or bidirectional).</summary>
    public static void AddGqaSdpa(
        MxPlanHandle plan, IntPtr q, IntPtr k, IntPtr v, IntPtr outBuf,
        int seqLen, int numQHeads, int numKvHeads, int headDim, bool isCausal, int segmentId)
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
            Q = q,
            K = k,
            V = v,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddGqaSdpa(plan, in desc), "gqa_sdpa");
    }

    /// <summary>Builds a NeoX half-split RoPE table <c>[seqLen, headDim]</c> (<c>[sin_half, cos_half]</c>) in FP32 for <see cref="AddRope"/>.</summary>
    public static float[] BuildNeoXRopeSinCosTable(int seqLen, int headDim = 128, double theta = 1_000_000.0)
    {
        int half = headDim / 2;
        float[] table = new float[seqLen * headDim];
        double[] invFreq = new double[half];
        for (int i = 0; i < half; i++)
        {
            invFreq[i] = 1.0 / Math.Pow(theta, (2.0 * i) / headDim);
        }

        for (int pos = 0; pos < seqLen; pos++)
        {
            int row = pos * headDim;
            for (int i = 0; i < half; i++)
            {
                double angle = pos * invFreq[i];
                table[row + i] = (float)Math.Sin(angle);
                table[row + half + i] = (float)Math.Cos(angle);
            }
        }
        return table;
    }

    /// <summary>Appends PTX FlashAttention-2 SDPA for self-attention instead of scalar CrossAttn (Audit P1-03).</summary>
    public static void AddFlashSdpa(
        MxPlanHandle plan, IntPtr q, IntPtr k, IntPtr v, IntPtr outBuf,
        int seqLen, int numHeads, int headDim, int segmentId)
    {
        var desc = new MxSdpaDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxSdpaDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            SeqLen = seqLen,
            NumHeads = numHeads,
            HeadDim = headDim,
            SegmentId = segmentId,
            Q = q,
            K = k,
            V = v,
            Out = outBuf,
        };
        Check(MxNativeMethods.PlanAddSdpa(plan, in desc), "flash_sdpa");
    }

    /// <summary>Builds a deterministic RoPE [seqLen, headDim] cos/sin table in FP32 for <see cref="AddRope"/>.</summary>
    public static float[] BuildRopeSinCosTable(int seqLen, int headDim = 128, float theta = 10000.0f)
    {
        int half = headDim / 2;
        float[] table = new float[seqLen * headDim];
        for (int pos = 0; pos < seqLen; pos++)
        {
            int row = pos * headDim;
            for (int i = 0; i < half; i++)
            {
                float freq = 1.0f / MathF.Pow(theta, (2.0f * i) / headDim);
                float angle = pos * freq;
                table[row + 2 * i] = MathF.Cos(angle);
                table[row + 2 * i + 1] = MathF.Sin(angle);
            }
        }
        return table;
    }

    /// <summary>Builds a standard 256-dim sinusoidal diffusion timestep embedding in BF16 (Audit S0-04).</summary>
    public static ushort[] BuildSinusoidalTimestepBf16(float timestep, int dim = 256, float maxPeriod = 10000.0f)
    {
        int half = dim / 2;
        ushort[] emb = new ushort[dim];
        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-MathF.Log(maxPeriod) * i / half);
            float arg = timestep * freq;
            emb[i] = FloatToBf16(MathF.Cos(arg));
            emb[i + half] = FloatToBf16(MathF.Sin(arg));
        }
        return emb;
    }

    /// <summary>Converts FP32 to IEEE BF16 with round-to-nearest-even.</summary>
    public static ushort FloatToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return (ushort)(bits >> 16);
    }

    /// <summary>Converts IEEE BF16 to FP32.</summary>
    public static float Bf16ToFloat(ushort bf16) =>
        BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
}
