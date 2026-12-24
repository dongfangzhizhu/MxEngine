using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;

namespace MxEngine.Models.MiniMaxH3;

/// <summary>
/// Pure-managed GGUF Q4_K_M streamer + L0 CUDA GPU Q4_K_M dequantization verifier for
/// <c>qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf</c> (14.58 GB, zero Python, C-01, C-04).
/// </summary>
public static class Qwen3VlGgufLoader
{
    /// <summary>
    /// Reads the GGUF header, streams one real <see cref="GgmlType.Q4K"/> tensor's blocks to GPU,
    /// dequantizes it to BF16 using ABI v0.9 <c>mx_plan_add_dequant_q4_k_m</c>, and returns the dequantized FP32 values.
    /// </summary>
    public static (GgufHeader Header, string TensorName, float[] SampleValues) DequantizeFirstQ4KTensorOnGpu(
        MxContextHandle ctx,
        string ggufPath,
        int maxBlocksToDequant = 256)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);

        GgufHeader header = GgufReader.ReadHeader(ggufPath);
        GgufTensorEntry? q4k = header.Tensors.Values.FirstOrDefault(t => t.Type == GgmlType.Q4K && t.ElementCount >= 256);
        if (q4k is null)
        {
            throw new InvalidDataException($"No Q4_K tensor found in '{ggufPath}'.");
        }

        long totalBlocks = q4k.ElementCount / 256;
        long blocks = Math.Min(totalBlocks, maxBlocksToDequant);
        int rawBytes = checked((int)(blocks * 144));
        byte[] hostBlocks = new byte[rawBytes];

        using (var fs = new FileStream(ggufPath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            fs.Seek(header.DataBaseOffset + (long)q4k.OffsetBytes, SeekOrigin.Begin);
            fs.ReadExactly(hostBlocks);
        }

        MiniMaxH3DitPlan.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)rawBytes, out IntPtr devBlocks), "BufAlloc(Q4K)");
        MiniMaxH3DitPlan.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)(blocks * 256 * 2), out IntPtr devBf16), "BufAlloc(Q4KOut)");
        try
        {
            MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanH2DAsync<byte>(ctx, devBlocks, hostBlocks), "H2D(Q4K)");
            MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Q4K)");
            using (plan)
            {
                var desc = new MxDequantQ4KMDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxDequantQ4KMDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    NumBlocks = blocks,
                    SegmentId = 0,
                    Blocks = devBlocks,
                    Out = devBf16,
                };
                MiniMaxH3DitPlan.Check(MxNativeMethods.PlanAddDequantQ4KM(plan, in desc), "dequant_q4_k_m");
                MiniMaxH3DitPlan.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph: false), "PlanCompile(Q4K)");
                MiniMaxH3DitPlan.Check(MxNativeMethods.PlanRun(plan), "PlanRun(Q4K)");
            }

            ushort[] outBf16 = new ushort[blocks * 256];
            MiniMaxH3DitPlan.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(ctx, outBf16, devBf16), "D2H(Q4K)");
            MiniMaxH3DitPlan.Check(MxNativeMethods.ContextSync(ctx), "Sync(Q4K)");

            float[] res = new float[outBf16.Length];
            for (int i = 0; i < outBf16.Length; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)outBf16[i] << 16);
            return (header, q4k.Name, res);
        }
        finally
        {
            MxNativeMethods.BufFree(ctx, devBf16);
            MxNativeMethods.BufFree(ctx, devBlocks);
        }
    }
}
