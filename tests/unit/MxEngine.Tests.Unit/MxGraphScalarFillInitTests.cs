using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P1-4 regression gates for scalar arithmetic lowering support: verifies the versioned
/// <c>init: "fill:&lt;float&gt;"</c> constant-buffer semantics in the CPU interpreter and the CUDA
/// plan compiler (the exact primitive emitted by <c>tools/export_mxgraph.py</c> for scalar
/// <c>aten.add</c>/<c>aten.sub</c>/<c>aten.rsub</c>).
/// </summary>
public sealed class MxGraphScalarFillInitTests
{
    private const string ScalarAddGraphJson = """
        {
          "schema_version": 1,
          "name": "fill_scalar_add",
          "symbolic_dims": { "n": 8 },
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["n"] },
            { "name": "k", "dtype": "f32", "shape": ["1"], "init": "fill:-0.5" },
            { "name": "y", "dtype": "f32", "shape": ["n"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "elem_binary_bc",
              "segment": "0",
              "args": { "a": "x", "b": "k", "y": "y" },
              "attrs": { "rows": 1, "cols": "n", "dtype": "f32", "op_kind": "add", "broadcast": "scalar" }
            }
          ]
        }
        """;

    private const string ScalarAddBf16GraphJson = """
        {
          "schema_version": 1,
          "name": "fill_scalar_add_bf16",
          "symbolic_dims": { "n": 8 },
          "buffers": [
            { "name": "x", "dtype": "bf16", "shape": ["n"] },
            { "name": "k", "dtype": "bf16", "shape": ["1"], "init": "fill:1.5" },
            { "name": "y", "dtype": "bf16", "shape": ["n"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "elem_binary_bc",
              "segment": "0",
              "args": { "a": "x", "b": "k", "y": "y" },
              "attrs": { "rows": 1, "cols": "n", "dtype": "bf16", "op_kind": "add", "broadcast": "scalar" }
            }
          ]
        }
        """;

    [Fact]
    public void CpuInterpreter_FillInitScalarAdd_MatchesSemantics()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(ScalarAddGraphJson);
        float[] x = [1.0f, 2.25f, -3.5f, 0.0f, 4.0f, -0.25f, 8.0f, 16.0f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = x,
        });
        Assert.Single(doc.Buffers.Single(b => b.Name == "k").Shape);
        Assert.Equal("fill:-0.5", doc.Buffers.Single(b => b.Name == "k").Init);
        float[] y = result["y"];
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(x[i] - 0.5f, y[i], 6);
        }
    }

    private const string ScalarDivGraphJson = """
        {
          "schema_version": 1,
          "name": "fill_scalar_div",
          "symbolic_dims": { "n": 8 },
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["n"] },
            { "name": "k", "dtype": "f32", "shape": ["1"], "init": "fill:3.0" },
            { "name": "y", "dtype": "f32", "shape": ["n"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "elem_binary_bc",
              "segment": "0",
              "args": { "a": "x", "b": "k", "y": "y" },
              "attrs": { "rows": 1, "cols": "n", "dtype": "f32", "op_kind": "div", "broadcast": "scalar" }
            }
          ]
        }
        """;

    private const string AlphaAddGraphJson = """
        {
          "schema_version": 1,
          "name": "alpha_add_scale_residual",
          "symbolic_dims": { "n": 8 },
          "buffers": [
            { "name": "a", "dtype": "f32", "shape": ["n"] },
            { "name": "b", "dtype": "f32", "shape": ["n"] },
            { "name": "k", "dtype": "f32", "shape": ["1"], "init": "fill:2.5" },
            { "name": "tmp", "dtype": "f32", "shape": ["n"] },
            { "name": "y", "dtype": "f32", "shape": ["n"] }
          ],
          "inputs": ["a", "b"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "elem_binary_bc",
              "segment": "0",
              "args": { "a": "b", "b": "k", "y": "tmp" },
              "attrs": { "rows": 1, "cols": "n", "dtype": "f32", "op_kind": "mul", "broadcast": "scalar" }
            },
            {
              "op": "residual",
              "segment": "1",
              "args": { "a": "a", "b": "tmp", "y": "y" },
              "attrs": { "count": "n", "dtype": "f32" }
            }
          ]
        }
        """;

    private const string VecVecMatMulGraphJson = """
        {
          "schema_version": 1,
          "name": "onnx_vec_vec_matmul",
          "symbolic_dims": { "k": 8 },
          "buffers": [
            { "name": "a", "dtype": "f32", "shape": ["k"] },
            { "name": "b", "dtype": "f32", "shape": ["k"] },
            { "name": "y", "dtype": "f32", "shape": ["1"] }
          ],
          "inputs": ["a", "b"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "gemm",
              "segment": "0",
              "args": { "a": "a", "b": "b", "c": "y" },
              "attrs": { "m": 1, "n": 1, "k": 8, "dt_a": "f32", "dt_b": "f32", "dt_c": "f32", "trans_a": false, "trans_b": false, "alpha": 1.0, "beta": 0.0 }
            }
          ]
        }
        """;

    [Fact]
    public void CpuInterpreter_ScalarDivLowering_UsesExactDivisor()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(ScalarDivGraphJson);
        float[] x = [1.0f, 2.25f, -3.5f, 0.0f, 4.0f, -0.25f, 8.0f, 16.0f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = x,
        });
        Assert.Equal("fill:3.0", doc.Buffers.Single(b => b.Name == "k").Init);
        float[] y = result["y"];
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(x[i] / 3.0f, y[i], 6);
        }
    }

    [Fact]
    public void CpuInterpreter_AlphaAddScaleResidual_MatchesSemantics()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(AlphaAddGraphJson);
        float[] a = [1.0f, -2.0f, 3.5f, 0.0f];
        float[] b = [0.5f, 4.0f, -1.5f, 2.0f];
        float[] a8 = [a[0], a[1], a[2], a[3], 1.25f, -0.75f, 2.0f, 6.0f];
        float[] b8 = [b[0], b[1], b[2], b[3], -3.0f, 0.25f, 1.5f, -2.5f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["a"] = a8,
            ["b"] = b8,
        });
        float[] y = result["y"];
        for (int i = 0; i < a8.Length; i++)
        {
            Assert.Equal(a8[i] + 2.5f * b8[i], y[i], 5);
        }
    }

    [Fact]
    public void CpuInterpreter_VecVecMatMul_GemmOneByOne_MatchesDotProduct()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(VecVecMatMulGraphJson);
        float[] a = [1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.0f, -3.0f];
        float[] b = [0.5f, -1.0f, 2.0f, 1.5f, 3.0f, -2.0f, 1.0f, 4.0f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["a"] = a,
            ["b"] = b,
        });
        float expected = 0f;
        for (int i = 0; i < a.Length; i++) expected += a[i] * b[i];
        Assert.Single(result["y"]);
        Assert.Equal(expected, result["y"][0], 4);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_ScalarDivAndAlphaAdd_MatchesCpuReferenceOnGpu()
    {
        float[] x = [1.0f, 2.25f, -3.5f, 0.0f, 4.0f, -0.25f, 8.0f, 16.0f];
        MxGraphDocument divDoc = MxGraphDocument.Parse(ScalarDivGraphJson);
        Dictionary<string, float[]> divCpu = MxGraphCpuInterpreter.Execute(divDoc, new Dictionary<string, float[]>
        {
            ["x"] = x,
        });

        float[] a = [1.0f, -2.0f, 3.5f, 0.0f, 1.25f, -0.75f, 2.0f, 6.0f];
        float[] b = [0.5f, 4.0f, -1.5f, 2.0f, -3.0f, 0.25f, 1.5f, -2.5f];
        MxGraphDocument alphaDoc = MxGraphDocument.Parse(AlphaAddGraphJson);
        Dictionary<string, float[]> alphaCpu = MxGraphCpuInterpreter.Execute(alphaDoc, new Dictionary<string, float[]>
        {
            ["a"] = a,
            ["b"] = b,
        });

        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);
        using IGpuCompiledMxGraph divCompiled = MxGraphPlanCompiler.Compile(gpu, divDoc, enableCudaGraph: true);
        gpu.CopyH2D<float>(divCompiled.GetBuffer("x"), x);
        divCompiled.Run();
        float[] yDiv = new float[x.Length];
        gpu.CopyD2H<float>(yDiv, divCompiled.GetBuffer("y"));
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(divCpu["y"][i], yDiv[i], 5);
        }

        using IGpuCompiledMxGraph alphaCompiled = MxGraphPlanCompiler.Compile(gpu, alphaDoc, enableCudaGraph: true);
        gpu.CopyH2D<float>(alphaCompiled.GetBuffer("a"), a);
        gpu.CopyH2D<float>(alphaCompiled.GetBuffer("b"), b);
        alphaCompiled.Run();
        float[] yAlpha = new float[a.Length];
        gpu.CopyD2H<float>(yAlpha, alphaCompiled.GetBuffer("y"));
        for (int i = 0; i < a.Length; i++)
        {
            Assert.Equal(alphaCpu["y"][i], yAlpha[i], 5);
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_VecVecMatMulGemmOneByOne_MatchesDotProductOnGpu()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(VecVecMatMulGraphJson);
        float[] a = [1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.0f, -3.0f];
        float[] b = [0.5f, -1.0f, 2.0f, 1.5f, 3.0f, -2.0f, 1.0f, 4.0f];
        float expected = 0f;
        for (int i = 0; i < a.Length; i++) expected += a[i] * b[i];

        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
        gpu.CopyH2D<float>(compiled.GetBuffer("a"), a);
        gpu.CopyH2D<float>(compiled.GetBuffer("b"), b);
        compiled.Run();
        float[] y = new float[1];
        gpu.CopyD2H<float>(y, compiled.GetBuffer("y"));
        Assert.Equal(expected, y[0], 4);
    }

    [Fact]
    public void CpuInterpreter_RejectsMalformedFillInit()
    {
        string bad = ScalarAddGraphJson.Replace("fill:-0.5", "fill:not-a-number", StringComparison.Ordinal);
        MxGraphDocument doc = MxGraphDocument.Parse(bad);
        Assert.Throws<InvalidDataException>(() => MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = new float[8],
        }));
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_FillInitScalarAdd_MatchesCpuInterpreterOnGpu()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(ScalarAddGraphJson);
        float[] x = [1.0f, 2.25f, -3.5f, 0.0f, 4.0f, -0.25f, 8.0f, 16.0f];
        Dictionary<string, float[]> cpuRef = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["x"] = x,
        });

        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
        gpu.CopyH2D<float>(compiled.GetBuffer("x"), x);
        compiled.Run();
        float[] y = new float[x.Length];
        gpu.CopyD2H<float>(y, compiled.GetBuffer("y"));
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(cpuRef["y"][i], y[i], 5);
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_FillInitScalarAdd_Bf16MatchesExpected()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(ScalarAddBf16GraphJson);
        float[] xf = [1.0f, 2.0f, -3.5f, 0.0f, 4.0f, -0.25f, 8.0f, 16.0f];
        ushort[] xBf16 = xf.Select(ToBf16).ToArray();

        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);
        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
        gpu.CopyH2D<ushort>(compiled.GetBuffer("x"), xBf16);
        compiled.Run();
        ushort[] yBf16 = new ushort[xf.Length];
        gpu.CopyD2H<ushort>(yBf16, compiled.GetBuffer("y"));
        for (int i = 0; i < xf.Length; i++)
        {
            float expected = xf[i] + 1.5f;
            Assert.InRange(MathF.Abs(FromBf16(yBf16[i]) - expected), 0f, 0.05f * MathF.Max(1f, MathF.Abs(expected)));
        }
    }

    private static ushort ToBf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        uint rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)(rounded >> 16);
    }

    private static float FromBf16(ushort v) => BitConverter.Int32BitsToSingle(v << 16);

    private static MxContextHandle CreateGpuContext()
    {
        // C-22: resolve the platform-specific native library (Windows DLL vs Linux .so) instead of probing
        // both paths (on WSL the Windows DLL exists on /mnt/d and would be loaded with an invalid ELF header).
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 0,
        };
        MxStatus st = MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx);
        Assert.Equal(MxStatus.Ok, st);
        return ctx;
    }
}
