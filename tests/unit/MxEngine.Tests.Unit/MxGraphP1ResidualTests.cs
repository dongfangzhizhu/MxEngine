using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P1-4 residual gates: N-D broadcast binary ops, additive <c>attn_bias</c> on
/// <c>cross_attn</c>, and zero-copy <c>alias_of: "w:&lt;tensor&gt;"</c> weight slices (batched
/// constant-weight GEMM) exercised across the CPU interpreter, plan compiler and real CUDA runtime.
/// </summary>
public sealed class MxGraphP1ResidualTests
{
    private const string ElemBinaryNdJson = """
        {
          "schema_version": 1,
          "name": "elem_binary_nd_mul",
          "buffers": [
            { "name": "a", "dtype": "f32", "shape": ["2", "1", "3"] },
            { "name": "b", "dtype": "f32", "shape": ["1", "4", "1"] },
            { "name": "y", "dtype": "f32", "shape": ["2", "4", "3"] }
          ],
          "inputs": ["a", "b"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "elem_binary_nd",
              "segment": "0",
              "args": { "a": "a", "b": "b", "y": "y" },
              "attrs": {
                "rank": 3,
                "a_shape": [2, 1, 3],
                "b_shape": [1, 4, 1],
                "out_shape": [2, 4, 3],
                "dtype": "f32",
                "op_kind": "mul"
              }
            }
          ]
        }
        """;

    private const string CrossAttnBiasBf16Json = """
        {
          "schema_version": 1,
          "name": "cross_attn_bias",
          "buffers": [
            { "name": "q", "dtype": "bf16", "shape": ["2", "2"] },
            { "name": "k", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "v", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "bias", "dtype": "f32", "shape": ["1", "2", "3"] },
            { "name": "y", "dtype": "bf16", "shape": ["2", "2"] }
          ],
          "inputs": ["q", "k", "v", "bias"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "cross_attn",
              "segment": "0",
              "args": { "q": "q", "k": "k", "v": "v", "y": "y", "attn_bias": "bias" },
              "attrs": { "seq_q": 2, "seq_kv": 3, "num_heads": 1, "head_dim": 2, "scale": 0.5 }
            }
          ]
        }
        """;

    private const string WeightAliasGraphJson = """
        {
          "schema_version": 1,
          "name": "weight_alias_batched_gemm",
          "buffers": [
            { "name": "x", "dtype": "bf16", "shape": ["2", "8", "16"] },
            { "name": "y", "dtype": "bf16", "shape": ["2", "8", "4"] },
            { "name": "x0", "dtype": "bf16", "shape": ["8", "16"], "alias_of": "x", "offset_elems": "0" },
            { "name": "x1", "dtype": "bf16", "shape": ["8", "16"], "alias_of": "x", "offset_elems": "128" },
            { "name": "w0", "dtype": "bf16", "shape": ["16", "4"], "alias_of": "w:w", "offset_elems": "0" },
            { "name": "w1", "dtype": "bf16", "shape": ["16", "4"], "alias_of": "w:w", "offset_elems": "64" },
            { "name": "o0", "dtype": "bf16", "shape": ["8", "4"], "alias_of": "y", "offset_elems": "0" },
            { "name": "o1", "dtype": "bf16", "shape": ["8", "4"], "alias_of": "y", "offset_elems": "32" }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "gemm", "segment": "0",
              "args": { "a": "x0", "b": "w0", "c": "o0" },
              "attrs": { "m": 8, "n": 4, "k": 16, "dt_a": "bf16", "dt_b": "bf16", "dt_c": "bf16", "trans_a": false, "trans_b": false }
            },
            {
              "op": "gemm", "segment": "0",
              "args": { "a": "x1", "b": "w1", "c": "o1" },
              "attrs": { "m": 8, "n": 4, "k": 16, "dt_a": "bf16", "dt_b": "bf16", "dt_c": "bf16", "trans_a": false, "trans_b": false }
            }
          ]
        }
        """;

    private const string WeightAliasOnlyGemmJson = """
        {
          "schema_version": 1,
          "name": "weight_alias_single_gemm",
          "buffers": [
            { "name": "x", "dtype": "f32", "shape": ["2", "2"] },
            { "name": "wb", "dtype": "f32", "shape": ["2", "2"], "alias_of": "w:w", "offset_elems": "2" },
            { "name": "y", "dtype": "f32", "shape": ["2", "2"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "gemm", "segment": "0",
              "args": { "a": "x", "b": "wb", "c": "y" },
              "attrs": { "m": 2, "n": 2, "k": 2, "trans_a": false, "trans_b": false }
            }
          ]
        }
        """;

    private const string WeightAliasOobJson = """
        {
          "schema_version": 1,
          "name": "weight_alias_oob",
          "buffers": [
            { "name": "x", "dtype": "bf16", "shape": ["8", "16"] },
            { "name": "wb", "dtype": "bf16", "shape": ["16", "4"], "alias_of": "w:w", "offset_elems": "200" },
            { "name": "y", "dtype": "bf16", "shape": ["8", "4"] }
          ],
          "inputs": ["x"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "gemm", "segment": "0",
              "args": { "a": "x", "b": "wb", "c": "y" },
              "attrs": { "m": 8, "n": 4, "k": 16, "dt_a": "bf16", "dt_b": "bf16", "dt_c": "bf16", "trans_a": false, "trans_b": false }
            }
          ]
        }
        """;

    private const string CrossAttnUndersizedBiasJson = """
        {
          "schema_version": 1,
          "name": "cross_attn_bias_too_small",
          "buffers": [
            { "name": "q", "dtype": "bf16", "shape": ["2", "2"] },
            { "name": "k", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "v", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "bias", "dtype": "f32", "shape": ["1", "2", "2"] },
            { "name": "y", "dtype": "bf16", "shape": ["2", "2"] }
          ],
          "inputs": ["q", "k", "v", "bias"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "cross_attn",
              "segment": "0",
              "args": { "q": "q", "k": "k", "v": "v", "y": "y", "attn_bias": "bias" },
              "attrs": { "seq_q": 2, "seq_kv": 3, "num_heads": 1, "head_dim": 2, "scale": 0.5 }
            }
          ]
        }
        """;

    private const string CrossAttnGqaBiasBf16Json = """
        {
          "schema_version": 1,
          "name": "cross_attn_gqa_bias",
          "buffers": [
            { "name": "q", "dtype": "bf16", "shape": ["3", "8"] },
            { "name": "k", "dtype": "bf16", "shape": ["2", "4"] },
            { "name": "v", "dtype": "bf16", "shape": ["2", "4"] },
            { "name": "bias", "dtype": "f32", "shape": ["4", "3", "2"] },
            { "name": "y", "dtype": "bf16", "shape": ["3", "8"] }
          ],
          "inputs": ["q", "k", "v", "bias"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "cross_attn",
              "segment": "0",
              "args": { "q": "q", "k": "k", "v": "v", "y": "y", "attn_bias": "bias" },
              "attrs": { "seq_q": 3, "seq_kv": 2, "num_heads": 4, "num_kv_heads": 2, "head_dim": 2, "scale": 0.5 }
            }
          ]
        }
        """;

    private const string CrossAttnKvUndersizedJson = """
        {
          "schema_version": 1,
          "name": "cross_attn_kv_undersized",
          "buffers": [
            { "name": "q", "dtype": "bf16", "shape": ["2", "4"] },
            { "name": "k", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "v", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "y", "dtype": "bf16", "shape": ["2", "4"] }
          ],
          "inputs": ["q", "k", "v"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "cross_attn",
              "segment": "0",
              "args": { "q": "q", "k": "k", "v": "v", "y": "y" },
              "attrs": { "seq_q": 2, "seq_kv": 3, "num_heads": 2, "num_kv_heads": 2, "head_dim": 2, "scale": 0.5 }
            }
          ]
        }
        """;

    private const string BoolMaskCrossAttnGqaJson = """
        {
          "schema_version": 1,
          "name": "bool_mask_gqa_cross_attn",
          "buffers": [
            { "name": "q", "dtype": "bf16", "shape": ["2", "4"] },
            { "name": "k", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "v", "dtype": "bf16", "shape": ["3", "2"] },
            { "name": "mask", "dtype": "u8", "shape": ["2", "3"] },
            { "name": "mask_f32", "dtype": "f32", "shape": ["1", "2", "3"] },
            { "name": "m1", "dtype": "f32", "shape": ["1", "2", "3"] },
            { "name": "mask_add", "dtype": "f32", "shape": ["1", "2", "3"] },
            { "name": "c_add", "dtype": "f32", "shape": ["1"], "init": "fill:-1.0" },
            { "name": "c_mul", "dtype": "f32", "shape": ["1"], "init": "fill:1000000000.0" },
            { "name": "bias", "dtype": "f32", "shape": ["2", "2", "3"] },
            { "name": "zero", "dtype": "f32", "shape": ["2", "1", "1"], "init": "zeros" },
            { "name": "y", "dtype": "bf16", "shape": ["2", "4"] }
          ],
          "inputs": ["q", "k", "v", "mask"],
          "outputs": ["y"],
          "ops": [
            {
              "op": "cast", "segment": "0",
              "args": { "src": "mask", "dst": "mask_f32" },
              "attrs": { "count": 6, "in_dtype": "u8", "out_dtype": "f32" }
            },
            {
              "op": "elem_binary_bc", "segment": "0",
              "args": { "a": "mask_f32", "b": "c_add", "y": "m1" },
              "attrs": { "rows": 2, "cols": 3, "dtype": "f32", "op_kind": "add", "broadcast": "scalar" }
            },
            {
              "op": "elem_binary_bc", "segment": "0",
              "args": { "a": "m1", "b": "c_mul", "y": "mask_add" },
              "attrs": { "rows": 2, "cols": 3, "dtype": "f32", "op_kind": "mul", "broadcast": "scalar" }
            },
            {
              "op": "elem_binary_nd", "segment": "0",
              "args": { "a": "mask_add", "b": "zero", "y": "bias" },
              "attrs": { "rank": 3, "a_shape": [1, 2, 3], "b_shape": [2, 1, 1], "out_shape": [2, 2, 3], "dtype": "f32", "op_kind": "add" }
            },
            {
              "op": "cross_attn", "segment": "0",
              "args": { "q": "q", "k": "k", "v": "v", "y": "y", "attn_bias": "bias" },
              "attrs": { "seq_q": 2, "seq_kv": 3, "num_heads": 2, "num_kv_heads": 1, "head_dim": 2, "scale": 0.5 }
            }
          ]
        }
        """;

    [Fact]
    public void CpuInterpreter_ElemBinaryNd_BroadcastMul_MatchesExpectedAndRejectsOverrun()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(ElemBinaryNdJson);
        float[] a = [1f, 2f, 3f, 4f, 5f, 6f];
        float[] b = [10f, 20f, 30f, 40f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["a"] = a,
            ["b"] = b,
        });
        float[] y = result["y"];
        Assert.Equal(24, y.Length);
        for (int i = 0; i < 2; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                for (int k = 0; k < 3; k++)
                {
                    int idx = (i * 4 + j) * 3 + k;
                    Assert.Equal(a[i * 3 + k] * b[j], y[idx], 5);
                }
            }
        }

        // out_shape exceeds the destination buffer -> explicit InvalidDataException.
        MxGraphDocument overrun = MxGraphDocument.Parse(
            ElemBinaryNdJson.Replace("\"out_shape\": [2, 4, 3]", "\"out_shape\": [2, 4, 4]", StringComparison.Ordinal));
        Assert.Throws<InvalidDataException>(() => MxGraphCpuInterpreter.Execute(overrun, new Dictionary<string, float[]>
        {
            ["a"] = a,
            ["b"] = b,
        }));
    }

    [Fact]
    public void CpuInterpreter_CrossAttnWithAttnBias_MatchesManualSoftmax()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(
            CrossAttnBiasBf16Json.Replace("\"bf16\"", "\"f32\"", StringComparison.Ordinal));
        float[] q = [1f, 0f, 0f, 1f];
        float[] k = [1f, 0f, 0f, 1f, 1f, 1f];
        float[] v = [1f, 2f, 3f, 4f, 5f, 6f];
        float[] bias = [0f, -1f, 0.5f, 1f, 0f, -0.5f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["q"] = q,
            ["k"] = k,
            ["v"] = v,
            ["bias"] = bias,
        });
        float[] y = result["y"];
        for (int iq = 0; iq < 2; iq++)
        {
            double[] scores = new double[3];
            double max = double.NegativeInfinity;
            for (int ik = 0; ik < 3; ik++)
            {
                double dot = 0.0;
                for (int d = 0; d < 2; d++) dot += q[iq * 2 + d] * k[ik * 2 + d];
                scores[ik] = dot * 0.5 + bias[iq * 3 + ik];
                max = Math.Max(max, scores[ik]);
            }
            double sum = 0.0;
            double[] w = new double[3];
            for (int ik = 0; ik < 3; ik++)
            {
                w[ik] = Math.Exp(scores[ik] - max);
                sum += w[ik];
            }
            for (int d = 0; d < 2; d++)
            {
                double acc = 0.0;
                for (int ik = 0; ik < 3; ik++) acc += (w[ik] / sum) * v[ik * 2 + d];
                // BF16 output buffer: compare against BF16-rounded expectation (exact for these values here).
                Assert.Equal((float)acc, y[iq * 2 + d], 4);
            }
        }
    }

    [Fact]
    public void CpuInterpreter_WeightAliasSlice_UsesOffsetAndRejectsMissingOrOob()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(WeightAliasOnlyGemmJson);
        float[] x = [1f, 0f, 0f, 1f];
        float[] w = [9f, 9f, 1f, 2f, 3f, 4f, 9f, 9f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(
            doc,
            new Dictionary<string, float[]> { ["x"] = x },
            new Dictionary<string, float[]> { ["w"] = w });
        Assert.Equal([1f, 2f, 3f, 4f], result["y"]);

        KeyNotFoundException missing = Assert.Throws<KeyNotFoundException>(() =>
            MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]> { ["x"] = x }, new Dictionary<string, float[]>()));
        Assert.Contains("Weight 'w'", missing.Message, StringComparison.Ordinal);

        MxGraphDocument oobDoc = MxGraphDocument.Parse(
            WeightAliasOnlyGemmJson.Replace("\"offset_elems\": \"2\"", "\"offset_elems\": \"7\"", StringComparison.Ordinal));
        Assert.Throws<InvalidDataException>(() =>
            MxGraphCpuInterpreter.Execute(oobDoc, new Dictionary<string, float[]> { ["x"] = x }, new Dictionary<string, float[]> { ["w"] = w }));
    }

    [Fact]
    public void PlanCompiler_WeightAlias_MissingWeightAndOutOfRangeSlice_AreRejected()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);
        MxGraphDocument doc = MxGraphDocument.Parse(WeightAliasOobJson);
        Assert.Throws<KeyNotFoundException>(() =>
            MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: false));

        using IGpuBuffer weight = gpu.Alloc(GpuMemoryPool.Weight, 256UL);
        var overrides = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal) { ["w"] = weight };
        InvalidDataException oob = Assert.Throws<InvalidDataException>(() =>
            MxGraphPlanCompiler.Compile(gpu, doc, weightOverrides: overrides, enableCudaGraph: false));
        Assert.Contains("exceeds parent 'w:w'", oob.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void PlanCompiler_CrossAttnUndersizedAttnBias_IsRejected()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);
        MxGraphDocument doc = MxGraphDocument.Parse(CrossAttnUndersizedBiasJson);
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() =>
            MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: false));
        Assert.Contains("attn_bias", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void CpuInterpreter_CrossAttnGqaWithAttnBias_MatchesManualSoftmax()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(
            CrossAttnGqaBiasBf16Json.Replace("\"bf16\"", "\"f32\"", StringComparison.Ordinal));
        var rng = new Random(1818);
        float[] q = Enumerable.Range(0, 24).Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0)).ToArray();
        float[] k = Enumerable.Range(0, 8).Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0)).ToArray();
        float[] v = Enumerable.Range(0, 8).Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0)).ToArray();
        float[] bias = Enumerable.Range(0, 24).Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0)).ToArray();
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["q"] = q,
            ["k"] = k,
            ["v"] = v,
            ["bias"] = bias,
        });
        float[] expected = ReferenceGqaAttention(q, k, v, bias, 3, 2, 4, 2, 2, 0.5f);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], result["y"][i], 4);
    }

    [Fact]
    public void PlanCompiler_CrossAttnInvalidGqaGeometryAndUndersizedKv_AreRejected()
    {
        using var gpu = new AuditF6f11c9GatesTests.StrictCountingMockGpuComputeService(deviceCount: 1);
        MxGraphDocument badHeads = MxGraphDocument.Parse(
            CrossAttnGqaBiasBf16Json.Replace("\"num_kv_heads\": 2", "\"num_kv_heads\": 3", StringComparison.Ordinal));
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() =>
            MxGraphPlanCompiler.Compile(gpu, badHeads, enableCudaGraph: false));
        Assert.Contains("num_kv_heads", ex.Message, StringComparison.Ordinal);

        MxGraphDocument smallKv = MxGraphDocument.Parse(CrossAttnKvUndersizedJson);
        InvalidDataException ex2 = Assert.Throws<InvalidDataException>(() =>
            MxGraphPlanCompiler.Compile(gpu, smallKv, enableCudaGraph: false));
        Assert.Contains("k/v buffers", ex2.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void CpuInterpreter_U8MaskCastAndGqaCrossAttn_MatchesManualSoftmax()
    {
        MxGraphDocument doc = MxGraphDocument.Parse(BoolMaskCrossAttnGqaJson);
        // u8 mask buffer is represented as 0/1 floats in the host-backed CPU interpreter.
        float[] q = [0.5f, -0.25f, 0.75f, 0.1f, -0.6f, 0.4f, 0.3f, -0.5f];
        float[] k = [1f, 0f, 0f, 1f, 0.5f, 0.5f, -0.5f, 1f];
        float[] v = [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f];
        float[] mask = [1f, 0f, 1f, 0f, 1f, 1f];
        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
        {
            ["q"] = q,
            ["k"] = k,
            ["v"] = v,
            ["mask"] = mask,
        });
        float[] additive = new float[2 * 2 * 3];
        for (int h = 0; h < 2; h++)
            for (int iq = 0; iq < 2; iq++)
                for (int ik = 0; ik < 3; ik++)
                    additive[(h * 2 + iq) * 3 + ik] = mask[iq * 3 + ik] != 0f ? 0f : -1e9f;
        float[] expected = ReferenceGqaAttention(q, k, v, additive, 2, 3, 2, 1, 2, 0.5f);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], result["y"][i], 5);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_BoolMaskGqaCrossAttn_U8Cast_MatchesCpuReferenceOnRealGpu()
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
            MxGraphDocument doc = MxGraphDocument.Parse(BoolMaskCrossAttnGqaJson);
            float[] qF = [0.5f, -0.25f, 0.75f, 0.1f, -0.6f, 0.4f, 0.3f, -0.5f];
            float[] kF = [1f, 0f, 0f, 1f, 0.5f, 0.5f, -0.5f, 1f];
            float[] vF = [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f];
            byte[] maskB = [1, 0, 1, 0, 1, 1];
            ushort[] qB = qF.Select(ToBf16).ToArray();
            ushort[] kB = kF.Select(ToBf16).ToArray();
            ushort[] vB = vF.Select(ToBf16).ToArray();
            float[] qDec = qB.Select(FromBf16).ToArray();
            float[] kDec = kB.Select(FromBf16).ToArray();
            float[] vDec = vB.Select(FromBf16).ToArray();

            Dictionary<string, float[]> cpuRef = MxGraphCpuInterpreter.Execute(doc, new Dictionary<string, float[]>
            {
                ["q"] = qDec,
                ["k"] = kDec,
                ["v"] = vDec,
                ["mask"] = maskB.Select(b => (float)b).ToArray(),
            });

            using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
            gpu.CopyH2D<ushort>(compiled.GetBuffer("q"), qB);
            gpu.CopyH2D<ushort>(compiled.GetBuffer("k"), kB);
            gpu.CopyH2D<ushort>(compiled.GetBuffer("v"), vB);
            gpu.CopyH2D<byte>(compiled.GetBuffer("mask"), maskB);
            compiled.Run();
            ushort[] yB = new ushort[8];
            gpu.CopyD2H<ushort>(yB.AsSpan(), compiled.GetBuffer("y"));

            for (int i = 0; i < 8; i++)
            {
                float gpuVal = FromBf16(yB[i]);
                float cpuVal = cpuRef["y"][i];
                Assert.InRange(MathF.Abs(gpuVal - cpuVal), 0f, 0.02f * MathF.Max(1f, MathF.Abs(cpuVal)) + 0.02f);
            }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_CrossAttnWithAttnBias_MatchesCpuReferenceOnRealGpu()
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
            MxGraphDocument doc = MxGraphDocument.Parse(CrossAttnBiasBf16Json);
            float[] qF = [0.5f, -1.0f, 0.25f, 0.75f];
            float[] kF = [1.0f, 0.0f, -0.5f, 0.5f, 1.0f, -1.0f];
            float[] vF = [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f];
            float[] bias = [0.0f, -1.0f, 0.5f, 1.0f, 0.0f, -0.5f];

            float[] qDec = qF.Select(v => FromBf16(ToBf16(v))).ToArray();
            float[] kDec = kF.Select(v => FromBf16(ToBf16(v))).ToArray();
            float[] vDec = vF.Select(v => FromBf16(ToBf16(v))).ToArray();

            // CPU reference through the interpreter on the same values (f32 twin of the BF16 graph).
            MxGraphDocument cpuDoc = MxGraphDocument.Parse(
                CrossAttnBiasBf16Json.Replace("\"bf16\"", "\"f32\"", StringComparison.Ordinal));
            Dictionary<string, float[]> cpuRef = MxGraphCpuInterpreter.Execute(cpuDoc, new Dictionary<string, float[]>
            {
                ["q"] = qDec,
                ["k"] = kDec,
                ["v"] = vDec,
                ["bias"] = bias,
            });

            using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, enableCudaGraph: true);
            gpu.CopyH2D<ushort>(compiled.GetBuffer("q"), qF.Select(ToBf16).ToArray());
            gpu.CopyH2D<ushort>(compiled.GetBuffer("k"), kF.Select(ToBf16).ToArray());
            gpu.CopyH2D<ushort>(compiled.GetBuffer("v"), vF.Select(ToBf16).ToArray());
            gpu.CopyH2D<float>(compiled.GetBuffer("bias"), bias);
            compiled.Run();
            ushort[] yBf = new ushort[4];
            gpu.CopyD2H<ushort>(yBf.AsSpan(), compiled.GetBuffer("y"));

            for (int i = 0; i < 4; i++)
            {
                float gpuVal = FromBf16(yBf[i]);
                float cpuVal = cpuRef["y"][i];
                Assert.InRange(MathF.Abs(gpuVal - cpuVal), 0f, 0.02f * MathF.Max(1f, MathF.Abs(cpuRef["y"][i])) + 0.02f);
            }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PlanCompiler_WeightAliasBatchedGemm_MatchesManualReferenceOnRealGpu()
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
            MxGraphDocument doc = MxGraphDocument.Parse(WeightAliasGraphJson);

            var rng = new Random(20261226);
            float[] xF = new float[2 * 8 * 16];
            for (int i = 0; i < xF.Length; i++) xF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            float[] wF = new float[2 * 16 * 4];
            for (int i = 0; i < wF.Length; i++) wF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            ushort[] xBf = xF.Select(ToBf16).ToArray();
            ushort[] wBf = wF.Select(ToBf16).ToArray();
            float[] xDec = xBf.Select(FromBf16).ToArray();
            float[] wDec = wBf.Select(FromBf16).ToArray();

            using var store = new TestWeightStore(gpu);
            store.Add("w", wBf);
            using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
                gpu, doc, weights: store, enableCudaGraph: true);
            gpu.CopyH2D<ushort>(compiled.GetBuffer("x"), xBf);
            compiled.Run();
            ushort[] yBf = new ushort[2 * 8 * 4];
            gpu.CopyD2H<ushort>(yBf.AsSpan(), compiled.GetBuffer("y"));
            float[] yGpu = yBf.Select(FromBf16).ToArray();

            for (int b = 0; b < 2; b++)
            {
                for (int i = 0; i < 8; i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        double acc = 0.0;
                        for (int k = 0; k < 16; k++)
                        {
                            acc += xDec[(b * 8 + i) * 16 + k] * wDec[(b * 16 + k) * 4 + j];
                        }
                        int outIdx = (b * 8 + i) * 4 + j;
                        float expected = (float)acc;
                        Assert.InRange(
                            MathF.Abs(yGpu[outIdx] - expected),
                            0f,
                            0.02f * MathF.Max(1f, MathF.Abs(expected)) + 0.02f);
                    }
                }
            }
        }
    }

    private sealed class TestWeightStore(CudaGpuComputeService gpu) : IGpuWeightStore
    {
        private readonly Dictionary<string, IGpuBuffer> _weights = new(StringComparer.Ordinal);
        private readonly Dictionary<string, GpuTensorInfo> _infos = new(StringComparer.Ordinal);

        public void Add(string name, ushort[] bf16Data)
        {
            IGpuBuffer buf = gpu.Alloc(GpuMemoryPool.Weight, (ulong)bf16Data.Length * sizeof(ushort));
            gpu.CopyH2D<ushort>(buf, bf16Data);
            _weights[name] = buf;
            _infos[name] = new GpuTensorInfo(name, GpuDType.Bf16, [bf16Data.Length], (ulong)bf16Data.Length * sizeof(ushort));
        }

        public string Fingerprint => "unit_test_weight_store";

        public IReadOnlyCollection<string> TensorNames => _weights.Keys.ToArray();

        public bool HasWeight(string name) => _weights.ContainsKey(name);

        public IGpuBuffer GetWeight(string name) =>
            _weights.TryGetValue(name, out IGpuBuffer? buf)
                ? buf
                : throw new KeyNotFoundException($"Weight '{name}' not found.");

        public GpuTensorInfo GetTensorInfo(string name) =>
            _infos.TryGetValue(name, out GpuTensorInfo? info)
                ? info
                : throw new KeyNotFoundException($"Weight '{name}' not found.");

        public void Dispose()
        {
            foreach (IGpuBuffer buf in _weights.Values) buf.Dispose();
            _weights.Clear();
            _infos.Clear();
        }
    }

    private static ushort ToBf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        uint rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)(rounded >> 16);
    }

    private static float FromBf16(ushort v) => BitConverter.Int32BitsToSingle(v << 16);

    private static float[] ReferenceGqaAttention(
        float[] q, float[] k, float[] v, float[]? bias,
        int seqQ, int seqKv, int heads, int kvHeads, int hd, float scale)
    {
        int hidden = heads * hd;
        int kvHidden = kvHeads * hd;
        int group = heads / kvHeads;
        float[] y = new float[seqQ * hidden];
        for (int h = 0; h < heads; h++)
        {
            int hOff = h * hd;
            int kvOff = (h / group) * hd;
            for (int iq = 0; iq < seqQ; iq++)
            {
                double[] scores = new double[seqKv];
                double max = double.NegativeInfinity;
                for (int ik = 0; ik < seqKv; ik++)
                {
                    double dot = 0.0;
                    for (int d = 0; d < hd; d++)
                        dot += (double)q[iq * hidden + hOff + d] * k[ik * kvHidden + kvOff + d];
                    double s = dot * scale;
                    if (bias is not null) s += bias[h * seqQ * seqKv + iq * seqKv + ik];
                    scores[ik] = s;
                    if (s > max) max = s;
                }
                double sum = 0.0;
                for (int ik = 0; ik < seqKv; ik++)
                {
                    scores[ik] = Math.Exp(scores[ik] - max);
                    sum += scores[ik];
                }
                for (int d = 0; d < hd; d++)
                {
                    double acc = 0.0;
                    for (int ik = 0; ik < seqKv; ik++) acc += (scores[ik] / sum) * v[ik * kvHidden + kvOff + d];
                    y[iq * hidden + hOff + d] = (float)acc;
                }
            }
        }
        return y;
    }
}
