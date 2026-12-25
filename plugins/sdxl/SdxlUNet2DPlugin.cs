using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sdxl;

/// <summary>
/// External zero-core-code Stable Diffusion XL (SDXL) <c>UNet2DConditionModel</c> provider (Audit C-3, P0-2 &lt;= 200 LOC).
/// Runs 100% via <see cref="MxDeclarativeDiffusionHandle"/> + embedded <c>sdxl_unet2d.{mxgraph,pipeline,mapping}.json</c>,
/// with ZERO lines changed in <c>src/</c> or <c>native/</c>.
/// </summary>
public sealed class SdxlUNet2DProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sdxl_unet2d_plugin";
    /// <inheritdoc />
    public string ArchitectureId => "diffusers_sdxl_unet2d_v1";
    /// <inheritdoc />
    public bool EndToEndExecutable => true;
    /// <inheritdoc />
    public string StatusNote => "External zero-core-code SDXL UNet2D (ADM add_embedding + 2048d CrossAttn + Kohya/Diffusers LoRA + .mxenc) via MxGraph v1.";
    /// <inheritdoc />
    public int DetectionPriority => 30;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("conv_in.weight") &&
               probe.HasTensor("time_embedding.linear_1.weight") &&
               probe.HasTensor("add_embedding.linear_1.weight") &&
               probe.HasTensor("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight") &&
               probe.HasTensor("conv_out.weight");
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("SdxlUNet2DProvider requires IGpuComputeService from host.");
        return new SdxlUNet2DHandle(gpu, context.FilePath);
    }
}

/// <summary>Loads an SDXL UNet2DConditionModel checkpoint (or <c>.mxenc</c> encrypted container).</summary>
public sealed class SdxlUNetLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sdxl.unet_loader";
    /// <inheritdoc />
    public override string DisplayName => "SDXL UNet2D Loader (External Plugin)";
    /// <inheritdoc />
    public override string Category => "SDXL (External Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("unet_path", PortTypes.Text, DefaultValue: "sd_xl_base_1.0_unet.safetensors", AssetRoot: "diffusion_models"),
        new("encryption_key_hex", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("unet_path");
        string keyHex = context.TryGetInput("encryption_key_hex", out string? kh) && !string.IsNullOrWhiteSpace(kh) ? kh.Trim() : string.Empty;
        byte[]? key32 = keyHex.Length > 0 ? Convert.FromHexString(keyHex) : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = new SdxlUNet2DHandle(gpu, path, key32) };
    }
}

/// <summary>
/// Thin declarative SDXL UNet2D handle (&lt;= 150 LOC, Audit C-3 &amp; P0-2).
/// Supports full SDXL 1.0 (320/640/1280, depth 2/10, 2048d CrossAttn, 2816d ADM) as well as shape-parametric
/// SDXL checkpoints, Diffusers &amp; Kohya <c>lora_unet_*</c> LoRA bypass, pooled Multi-GPU CFG, and <c>.mxenc</c> weights.
/// </summary>
public sealed class SdxlUNet2DHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private static readonly Lazy<MxGraphDocument> s_graph = new(() =>
        MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(SdxlUNet2DHandle).Assembly, "MxEngine.Plugins.Sdxl.graphs.sdxl_unet2d.mxgraph.json")));
    private static readonly Lazy<MxPipelineSpec> s_pipeline = new(() =>
        MxPipelineSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(SdxlUNet2DHandle).Assembly, "MxEngine.Plugins.Sdxl.graphs.sdxl_unet2d.pipeline.json")));
    private static readonly Lazy<MxWeightMappingSpec> s_mapping = new(() =>
        MxWeightMappingSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(SdxlUNet2DHandle).Assembly, "MxEngine.Plugins.Sdxl.graphs.sdxl_unet2d.mapping.json")));

    private readonly MxDeclarativeDiffusionHandle _inner;

    /// <summary>Creates an external declarative SDXL UNet2D diffusion handle.</summary>
    public SdxlUNet2DHandle(IGpuComputeService gpu, string filePath, byte[]? encryptionKey32 = null)
    {
        _inner = new MxDeclarativeDiffusionHandle(
            gpu, filePath, s_graph.Value, s_pipeline.Value, s_mapping.Value,
            keyMapper: static raw => raw.StartsWith("model.diffusion_model.", StringComparison.Ordinal)
                ? raw["model.diffusion_model.".Length..]
                : raw,
            loraKeyResolver: ResolveSdxlLoraKey,
            extraDimsPopulator: static (dims, h0, w0, ctxLen, weights, _) =>
            {
                int c0 = weights is not null && weights.HasWeight("conv_in.weight") ? (int)weights.GetTensorInfo("conv_in.weight").Shape[0] : 320;
                int c1 = c0 * 2, c2 = c0 * 4;
                int d1 = CountTransformerBlocks(weights, "down_blocks.1.attentions.0.transformer_blocks.");
                int d2 = CountTransformerBlocks(weights, "down_blocks.2.attentions.0.transformer_blocks.");
                int ng = Math.Min(32, Math.Max(1, c0 / 4));
                while (ng > 1 && (c0 % ng) != 0) ng /= 2;
                int headDim = c1 >= 640 ? 64 : 16;
                int heads1 = Math.Max(1, c1 / headDim), heads2 = Math.Max(1, c2 / headDim);
                int hw0 = h0 * w0, hw1 = (h0 / 2) * (w0 / 2), hw2 = (h0 / 4) * (w0 / 4);

                dims["c0"] = c0; dims["c1"] = c1; dims["c2"] = c2;
                dims["d1"] = d1; dims["d2"] = d2;
                dims["heads1"] = heads1; dims["heads2"] = heads2;
                dims["num_groups"] = ng;
                dims["max_conv_elems"] = Math.Max(Math.Max(c0 * 3 * hw0, (c2 + c1) * hw1), c2 * 2 * hw2);
                dims["max_attn_elems"] = Math.Max(c1 * hw1, c2 * Math.Max(hw2, ctxLen));
                dims["max_ff_mid"] = Math.Max(4 * c1 * hw1, 4 * c2 * hw2);
                dims["max_lora_rows"] = Math.Max(Math.Max(hw1, hw2), ctxLen);
            },
            encryptionKey32: encryptionKey32,
            extraTimeEmbContributor: ComputeSdxlAdmAdditiveEmbedding);
    }

    private static float[] ComputeSdxlAdmAdditiveEmbedding(
        int timestep, ConditioningPayload? cond, int imgH, int imgW, IReadOnlyDictionary<string, float[]> hostF32)
    {
        _ = timestep;
        const int addDim = 2816, timeDim = 1280;
        if (!hostF32.TryGetValue("add_embedding.linear_1.weight", out float[]? aw1) ||
            !hostF32.TryGetValue("add_embedding.linear_1.bias", out float[]? ab1) ||
            !hostF32.TryGetValue("add_embedding.linear_2.weight", out float[]? aw2) ||
            !hostF32.TryGetValue("add_embedding.linear_2.bias", out float[]? ab2)) return [];
        float[] addIn = new float[addDim], ah1 = new float[timeDim], outEmb = new float[timeDim];
        int pooledLen = (cond?.Metadata is not null && cond.Metadata.TryGetValue("pooled_embeds", out object? peObj) && peObj is float[] pe)
            ? Math.Min(pe.Length, addDim) : 0;
        if (pooledLen > 0) Array.Copy((float[])cond!.Metadata!["pooled_embeds"]!, 0, addIn, 0, pooledLen);
        if (addDim - pooledLen >= 6 * 256)
        {
            double logMax = Math.Log(10000.0);
            ReadOnlySpan<float> timeIds = [imgH, imgW, 0f, 0f, imgH, imgW];
            for (int ti = 0, off = pooledLen; ti < 6; ti++, off += 256)
                for (int i = 0; i < 128; i++)
                {
                    double ang = timeIds[ti] * Math.Exp(-logMax * i / 128.0);
                    addIn[off + i] = (float)Math.Cos(ang);
                    addIn[off + 128 + i] = (float)Math.Sin(ang);
                }
        }
        for (int o = 0; o < timeDim; o++)
        {
            float acc = ab1[o]; int row = o * addDim;
            for (int k = 0; k < addDim; k++) acc += aw1[row + k] * addIn[k];
            ah1[o] = acc / (1.0f + MathF.Exp(-acc));
        }
        for (int o = 0; o < timeDim; o++)
        {
            float acc = ab2[o]; int row = o * timeDim;
            for (int k = 0; k < timeDim; k++) acc += aw2[row + k] * ah1[k];
            outEmb[o] = acc;
        }
        return outEmb;
    }

    /// <inheritdoc />
    public string Fingerprint => _inner.Fingerprint;
    /// <inheritdoc />
    public string ArchitectureId => _inner.ArchitectureId;
    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength) => _inner.ApplyLora(loraPath, strength);
    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken cancellationToken) =>
        _inner.Sample(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);
    /// <inheritdoc />
    public void Dispose() => _inner.Dispose();

    private static int CountTransformerBlocks(IGpuWeightStore? weights, string prefix)
    {
        if (weights is null) return 2;
        int count = 0;
        while (weights.HasWeight($"{prefix}{count}.norm1.weight")) count++;
        return Math.Max(1, count);
    }

    private static string? ResolveSdxlLoraKey(IGpuWeightPatch patch, string diffusersKey)
    {
        if (patch.HasLayer(diffusersKey)) return diffusersKey;
        string kohya = "lora_unet_" + diffusersKey.Replace('.', '_');
        return patch.HasLayer(kohya) ? kohya : null;
    }
}
