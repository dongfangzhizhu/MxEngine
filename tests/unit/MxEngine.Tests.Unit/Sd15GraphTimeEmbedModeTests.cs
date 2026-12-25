using MxEngine.Nodes.Sdk;
using MxEngine.Plugins.Sd15Vae;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// CPU regression gates for Audit P0-1 residual: the SD 1.5 declarative UNet2D pipeline must compute its
/// sinusoidal timestep embedding, two-layer time MLP and final SiLU fully inside the compiled MxGraph
/// (<c>time_embed_mode="graph"</c>), mirroring the SDXL in-graph pattern with zero host tensor math.
/// </summary>
public sealed class Sd15GraphTimeEmbedModeTests
{
    private const string GraphResource = "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.mxgraph.json";
    private const string PipelineResource = "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.pipeline.json";
    private const string MappingResource = "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.mapping.json";

    /// <summary>
    /// Verifies the embedded SD 1.5 pipeline spec selects in-graph time embedding with a scalar <c>time_step</c> input,
    /// the graph owns the time embedding ops/buffers, and weight mapping converts the time MLP weights to GPU FP32.
    /// </summary>
    [Fact]
    public void Sd15PipelineAndGraph_UseInGraphTimeEmbedding_WithScalarTimeStepInput()
    {
        var asm = typeof(Sd15UNet2DHandle).Assembly;
        MxPipelineSpec pipeline = MxPipelineSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(asm, PipelineResource));
        Assert.Equal(1, pipeline.SchemaVersion);
        Assert.Equal("ddim_scaled_linear", pipeline.ScheduleKind);
        Assert.Equal("graph", pipeline.TimeEmbedMode);
        Assert.Equal(320, pipeline.TimeDim);
        Assert.Equal(1280, pipeline.TimeEmbDim);
        Assert.Equal("time_emb", pipeline.Buffers.TimeEmb);
        Assert.Equal("time_step", pipeline.Buffers.TimeStep);
        Assert.Null(pipeline.Buffers.TimeIds);
        Assert.Null(pipeline.Buffers.PooledEmbeds);

        MxGraphDocument graph = MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(asm, GraphResource));
        Assert.Equal(320, graph.SymbolicDims["time_dim"]);
        Assert.Equal(1280, graph.SymbolicDims["time_emb_dim"]);

        // time_step is the only external time input; time_emb is produced inside the graph and consumed by every ResBlock.
        Assert.Contains("lat_in", graph.Inputs);
        Assert.Contains("time_step", graph.Inputs);
        Assert.Contains("context", graph.Inputs);
        Assert.DoesNotContain("time_emb", graph.Inputs);

        Dictionary<string, MxGraphBufferDef> buffers = graph.Buffers.ToDictionary(b => b.Name, StringComparer.Ordinal);
        Assert.Equal("f32", buffers["time_step"].DType);
        Assert.Equal("1", Assert.Single(buffers["time_step"].Shape));
        Assert.Equal("f32", buffers["t_sin"].DType);
        Assert.Equal("time_dim", Assert.Single(buffers["t_sin"].Shape));
        Assert.Equal("f32", buffers["t_h1"].DType);
        Assert.Equal("time_emb_dim", Assert.Single(buffers["t_h1"].Shape));
        Assert.Equal("f32", buffers["time_emb"].DType);
        Assert.Equal("time_emb_dim", Assert.Single(buffers["time_emb"].Shape));

        // The first ops in the graph must be the in-graph time embedding chain (same schema as SDXL).
        List<MxGraphOpDef> timeOps = graph.Ops.TakeWhile(o => o.Op != "conv2d").ToList();
        Assert.Equal(
            "sincos_embedding,gemm,residual,silu,gemm,residual,silu",
            string.Join(",", timeOps.Select(o => o.Op)));

        foreach (MxGraphOpDef op in timeOps)
        {
            foreach (string arg in op.Args!.Values.Where(v => !v.StartsWith("w:", StringComparison.Ordinal)))
            {
                Assert.True(buffers.ContainsKey(arg), $"Op '{op.Op}' references undeclared graph buffer '{arg}'.");
            }
        }

        MxGraphOpDef sincos = timeOps[0];
        Assert.Equal("time_step", sincos.Args!["x"]);
        Assert.Equal("t_sin", sincos.Args["y"]);
        Assert.Equal(1, sincos.Attrs!["count"].GetInt32());
        Assert.Equal("time_dim", sincos.Attrs["dim"].GetString());
        Assert.Equal("f32", sincos.Attrs["dtype"].GetString());
        Assert.True(sincos.Attrs["flip_sin_to_cos"].GetBoolean());

        MxGraphOpDef linear1 = graph.Ops.Single(o => o.Op == "gemm" && o.Args!.ContainsValue("w:time_embedding.linear_1.weight"));
        Assert.Equal("t_sin", linear1.Args!["a"]);
        Assert.Equal("t_h1", linear1.Args["c"]);
        AssertTimeEmbeddingGemm(linear1, n: "time_emb_dim", k: "time_dim");

        MxGraphOpDef linear2 = graph.Ops.Single(o => o.Op == "gemm" && o.Args!.ContainsValue("w:time_embedding.linear_2.weight"));
        Assert.Equal("t_h1", linear2.Args!["a"]);
        Assert.Equal("time_emb", linear2.Args["c"]);
        AssertTimeEmbeddingGemm(linear2, n: "time_emb_dim", k: "time_emb_dim");

        List<MxGraphOpDef> timeBiases = graph.Ops
            .Where(o => o.Op == "residual" && o.Args!.Values.Any(v => v.StartsWith("w:time_embedding.", StringComparison.Ordinal)))
            .ToList();
        Assert.Equal(2, timeBiases.Count);
        Assert.All(timeBiases, o =>
        {
            Assert.Equal("time_emb_dim", o.Attrs!["count"].GetString());
            Assert.Equal("f32", o.Attrs["dtype"].GetString());
        });

        List<MxGraphOpDef> timeSilus = timeOps.Where(o => o.Op == "silu").ToList();
        Assert.Equal(2, timeSilus.Count);
        Assert.All(timeSilus, o =>
        {
            Assert.Equal("time_emb_dim", o.Attrs!["count"].GetString());
            Assert.Equal("f32", o.Attrs["dtype"].GetString());
        });

        // Weight mapping must not keep the time MLP on host FP32: convert_others_to_f32 materializes GPU F32 weights
        // (matching dt_a/dt_b/dt_c=f32), while bf16_contains stays limited to transformer blocks.
        MxWeightMappingSpec mapping = MxWeightMappingSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(asm, MappingResource));
        Assert.True(mapping.EnableDTypeConversion);
        Assert.True(mapping.ConvertOthersToF32);
        Assert.True(mapping.HostF32Tensors is null || mapping.HostF32Tensors.Length == 0);
        string[] bf16Contains = mapping.Bf16Contains ?? [];
        Assert.Equal(".transformer_blocks.", Assert.Single(bf16Contains));
        Assert.DoesNotContain(bf16Contains, p => p.Contains("time_embedding", StringComparison.Ordinal));

        // Single-file Civitai/A1111 key names must map to the exact canonical weights referenced by the graph.
        Assert.Equal("time_embedding.linear_1.weight", Sd15CheckpointKeyMapper.MapUnetKey("model.diffusion_model.time_embed.0.weight"));
        Assert.Equal("time_embedding.linear_1.bias", Sd15CheckpointKeyMapper.MapUnetKey("model.diffusion_model.time_embed.0.bias"));
        Assert.Equal("time_embedding.linear_2.weight", Sd15CheckpointKeyMapper.MapUnetKey("model.diffusion_model.time_embed.2.weight"));
        Assert.Equal("time_embedding.linear_2.bias", Sd15CheckpointKeyMapper.MapUnetKey("model.diffusion_model.time_embed.2.bias"));
        Assert.Equal("time_embedding.linear_1.weight", Sd15CheckpointKeyMapper.MapUnetKey("time_embedding.linear_1.weight"));
        Assert.Equal("time_embedding.linear_2.bias", Sd15CheckpointKeyMapper.MapUnetKey("time_embedding.linear_2.bias"));
    }

    /// <summary>
    /// Executes the exact embedded SD 1.5 time embedding ops on the CPU interpreter and checks bit-close parity
    /// with the host Diffusers DDIM timestep formula (cos-first sincos -> linear1 -> SiLU -> linear2 -> SiLU),
    /// plus confirms changing only <c>time_step</c> changes the resulting conditioning embedding.
    /// </summary>
    [Fact]
    public void Sd15InGraphTimeEmbeddingOps_MatchHostReferenceMathOnCpu()
    {
        var asm = typeof(Sd15UNet2DHandle).Assembly;
        MxGraphDocument graph = MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(asm, GraphResource));
        List<MxGraphOpDef> timeOps = graph.Ops.TakeWhile(o => o.Op != "conv2d").ToList();
        Assert.Equal(7, timeOps.Count);

        var usedBuffers = new HashSet<string>(StringComparer.Ordinal) { "time_step", "t_sin", "t_h1", "time_emb" };
        var miniDoc = new MxGraphDocument
        {
            Name = "sd15_time_embedding_ops",
            SymbolicDims = new Dictionary<string, int>(graph.SymbolicDims, StringComparer.Ordinal),
            Buffers = graph.Buffers.Where(b => usedBuffers.Contains(b.Name)).ToList(),
            Inputs = ["time_step"],
            Outputs = ["time_emb"],
            Ops = timeOps,
        };

        const int timeDim = 320, timeEmbDim = 1280;
        const float timestep = 501f;
        var weights = new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            ["time_embedding.linear_1.weight"] = BuildDeterministicWeights(timeEmbDim * timeDim, seed: 101u),
            ["time_embedding.linear_1.bias"] = BuildDeterministicWeights(timeEmbDim, seed: 202u),
            ["time_embedding.linear_2.weight"] = BuildDeterministicWeights(timeEmbDim * timeEmbDim, seed: 303u),
            ["time_embedding.linear_2.bias"] = BuildDeterministicWeights(timeEmbDim, seed: 404u),
        };

        Dictionary<string, float[]> result = MxGraphCpuInterpreter.Execute(
            miniDoc,
            new Dictionary<string, float[]>(StringComparer.Ordinal) { ["time_step"] = [timestep] },
            weights);
        float[] actual = result["time_emb"];
        float[] expected = HostReferenceTimeEmbedding(
            timestep,
            weights["time_embedding.linear_1.weight"], weights["time_embedding.linear_1.bias"],
            weights["time_embedding.linear_2.weight"], weights["time_embedding.linear_2.bias"]);

        Assert.Equal(timeEmbDim, actual.Length);
        float maxErr = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"In-graph SD 1.5 time embedding produced non-finite value at index {i}.");
            maxErr = MathF.Max(maxErr, MathF.Abs(actual[i] - expected[i]));
        }
        Assert.True(maxErr <= 1e-4f, $"In-graph SD 1.5 time embedding diverged from host reference math: maxErr={maxErr:E3}");

        // time_step must actually drive the embedding (no constant/zero fallback).
        Dictionary<string, float[]> resultOther = MxGraphCpuInterpreter.Execute(
            miniDoc,
            new Dictionary<string, float[]>(StringComparer.Ordinal) { ["time_step"] = [1f] },
            weights);
        float maxTsDelta = 0f;
        for (int i = 0; i < actual.Length; i++)
        {
            maxTsDelta = MathF.Max(maxTsDelta, MathF.Abs(actual[i] - resultOther["time_emb"][i]));
        }
        Assert.True(maxTsDelta > 1e-4f, $"In-graph SD 1.5 time embedding ignored time_step (delta={maxTsDelta:E3}).");
    }

    private static void AssertTimeEmbeddingGemm(MxGraphOpDef op, string n, string k)
    {
        Assert.Equal("gemm", op.Op);
        Assert.Equal(1, op.Attrs!["m"].GetInt32());
        Assert.Equal(n, op.Attrs["n"].GetString());
        Assert.Equal(k, op.Attrs["k"].GetString());
        Assert.Equal("f32", op.Attrs["dt_a"].GetString());
        Assert.Equal("f32", op.Attrs["dt_b"].GetString());
        Assert.Equal("f32", op.Attrs["dt_c"].GetString());
        Assert.False(op.Attrs["trans_a"].GetBoolean());
        Assert.True(op.Attrs["trans_b"].GetBoolean());
        Assert.Equal(1.0f, op.Attrs["alpha"].GetSingle());
        Assert.Equal(0.0f, op.Attrs["beta"].GetSingle());
    }

    private static float[] BuildDeterministicWeights(int count, uint seed)
    {
        var values = new float[count];
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state = unchecked(state * 1664525u + 1013904223u);
            values[i] = (((state >> 8) & 0xFFFF) / 65535.0f - 0.5f) * 0.2f;
        }
        return values;
    }

    private static float[] HostReferenceTimeEmbedding(float timestep, float[] w1, float[] b1, float[] w2, float[] b2)
    {
        const int timeDim = 320, timeEmbDim = 1280;
        int half = timeDim / 2;
        double logMax = Math.Log(10000.0);
        float[] sinEmb = new float[timeDim];
        for (int i = 0; i < half; i++)
        {
            double angle = timestep * Math.Exp(-logMax * i / half);
            sinEmb[i] = (float)Math.Cos(angle);
            sinEmb[half + i] = (float)Math.Sin(angle);
        }

        float[] h1 = new float[timeEmbDim];
        for (int o = 0; o < timeEmbDim; o++)
        {
            double acc = 0.0;
            int row = o * timeDim;
            for (int k = 0; k < timeDim; k++) acc += (double)w1[row + k] * sinEmb[k];
            float v = (float)acc + b1[o];
            h1[o] = v / (1.0f + MathF.Exp(-v));
        }

        float[] h2 = new float[timeEmbDim];
        for (int o = 0; o < timeEmbDim; o++)
        {
            double acc = 0.0;
            int row = o * timeEmbDim;
            for (int k = 0; k < timeEmbDim; k++) acc += (double)w2[row + k] * h1[k];
            float v = (float)acc + b2[o];
            h2[o] = v / (1.0f + MathF.Exp(-v));
        }
        return h2;
    }
}
