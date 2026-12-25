using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P1-4 GPU gates: general N-D primitives (softmax, permute, slice, elem_binary_nd)
/// exported by the graph compiler must execute on the real CUDA runtime with exact numerics.
/// </summary>
public sealed class AuditP1PrimitivesGpuTests
{
    [Fact]
    [Trait("Category", "Gpu")]
    public void GeneralNdPrimitives_CompileAndExecuteOnRealGpu_MatchCpuReference()
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            var gpu = new CudaGpuComputeService(ctx);
            const string json = """
            {
              "schema_version": 1,
              "name": "audit_p1_nd_primitives",
              "buffers": [
                { "name": "x",    "dtype": "f32", "shape": ["2", "3", "4"] },
                { "name": "bias", "dtype": "f32", "shape": ["1", "1", "3"] },
                { "name": "sm",   "dtype": "f32", "shape": ["2", "3", "4"] },
                { "name": "pm",   "dtype": "f32", "shape": ["2", "4", "3"] },
                { "name": "sl",   "dtype": "f32", "shape": ["2", "2", "3"] },
                { "name": "out",  "dtype": "f32", "shape": ["2", "2", "3"] }
              ],
              "inputs": ["x", "bias"],
              "outputs": ["out"],
              "ops": [
                {
                  "op": "softmax", "segment": "0",
                  "args": { "x": "x", "y": "sm" },
                  "attrs": { "rows": 6, "cols": 4, "dtype": "f32" }
                },
                {
                  "op": "permute", "segment": "0",
                  "args": { "x": "sm", "y": "pm" },
                  "attrs": { "rank": 3, "in_shape": [2, 3, 4], "perm": [0, 2, 1], "dtype": "f32", "out_dtype": "f32" }
                },
                {
                  "op": "slice", "segment": "0",
                  "args": { "x": "pm", "y": "sl" },
                  "attrs": { "rank": 3, "in_shape": [2, 4, 3], "out_shape": [2, 2, 3], "starts": [0, 1, 0], "ends": [2, 3, 3], "steps": [1, 1, 1], "dtype": "f32" }
                },
                {
                  "op": "elem_binary_nd", "segment": "0",
                  "args": { "a": "sl", "b": "bias", "y": "out" },
                  "attrs": { "rank": 3, "a_shape": [2, 2, 3], "b_shape": [1, 1, 3], "out_shape": [2, 2, 3], "dtype": "f32", "op_kind": "add" }
                }
              ]
            }
            """;

            using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
                gpu, MxGraphDocument.Parse(json), enableCudaGraph: true);

            var x = new float[24];
            var bias = new float[] { 0.5f, -0.25f, 1.25f };
            for (int i = 0; i < x.Length; i++) x[i] = (i % 7) - 3.0f;

            gpu.CopyH2D<float>(compiled.GetBuffer("x"), x.AsSpan());
            gpu.CopyH2D<float>(compiled.GetBuffer("bias"), bias.AsSpan());
            compiled.Run();

            var actual = new float[12];
            gpu.CopyD2H(actual.AsSpan(), compiled.GetBuffer("out"));

            // CPU reference: softmax over dim=2 -> [b,h,k]; permute [0,2,1] -> [b,k,h];
            // slice k in [1,3) -> [b,k2,c]; broadcast bias [1,1,3] on c.
            var rowMax = new float[6];
            var rowSum = new float[6];
            for (int s = 0; s < 6; s++)
            {
                float max = 0f;
                for (int k = 0; k < 4; k++) max = MathF.Max(max, x[s * 4 + k]);
                rowMax[s] = max;
                float sum = 0f;
                for (int k = 0; k < 4; k++) sum += MathF.Exp(x[s * 4 + k] - max);
                rowSum[s] = sum;
            }
            var expected = new float[12];
            for (int b = 0; b < 2; b++)
            for (int k2 = 0; k2 < 2; k2++)
            for (int c = 0; c < 3; c++)
            {
                int row = b * 3 + c;
                int col = 1 + k2;
                expected[(b * 2 + k2) * 3 + c] = MathF.Exp(x[row * 4 + col] - rowMax[row]) / rowSum[row] + bias[c];
            }

            for (int i = 0; i < actual.Length; i++)
            {
                Assert.True(MathF.Abs(actual[i] - expected[i]) < 2e-5f,
                    $"Mismatch at [{i}]: actual={actual[i]}, expected={expected[i]}");
            }
        }
    }
}
