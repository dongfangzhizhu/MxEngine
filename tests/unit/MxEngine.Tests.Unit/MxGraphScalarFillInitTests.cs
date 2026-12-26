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
        string repoRoot = FindRepoRoot();
        string dll = Path.Combine(repoRoot, "native", "build", "win-release", "mxengine_native.dll");
        if (File.Exists(dll)) MxNativeMethods.SetNativeLibrarySearchPath(dll);
        string linuxLib = Path.Combine(repoRoot, "native", "build", "linux-release", "libmxengine_native.so");
        if (File.Exists(linuxLib)) MxNativeMethods.SetNativeLibrarySearchPath(linuxLib);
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

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Repository root not found.");
    }
}
