using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Declarative Stable Diffusion 1.5 <c>UNet2DConditionModel</c> provider driven 100% by embedded
/// <c>sd15_unet2d.mxgraph.json</c> + <c>.pipeline.json</c> + <c>.mapping.json</c> via
/// <see cref="MxDeclarativeDiffusionHandle"/> (AGENTS.md A-03, Audit H01, P0-2 &lt;= 200 LOC).
/// </summary>
public sealed class Sd15UNet2DProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sd15_unet2d_plugin";
    /// <inheritdoc />
    public string ArchitectureId => "diffusers_sd15_unet2d_v1";
    /// <inheritdoc />
    public bool EndToEndExecutable => true;
    /// <inheritdoc />
    public string StatusNote => "Declarative full-graph SD 1.5 UNet2D + DDIM/Euler CFG + LoRA + .mxenc running 100% via MxEngine.Nodes.Sdk.";
    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        bool diffusers = probe.HasTensor("conv_in.weight") &&
                         probe.HasTensor("time_embedding.linear_1.weight") &&
                         probe.HasTensor("down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight") &&
                         probe.HasTensor("up_blocks.3.resnets.2.conv2.weight") &&
                         probe.HasTensor("conv_out.weight");
        return diffusers || Sd15CheckpointKeyMapper.IsSingleFileSd15Checkpoint(probe);
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("Sd15UNet2DProvider requires IGpuComputeService from host.");
        return new Sd15UNet2DHandle(gpu, context.FilePath);
    }
}

/// <summary>Node allowing explicit loading of an SD 1.5 UNet2D checkpoint (or encrypted <c>.mxenc</c> container).</summary>
public sealed class Sd15UNetLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sd15.unet_loader";
    /// <inheritdoc />
    public override string DisplayName => "SD 1.5 UNet2D Loader (Plugin)";
    /// <inheritdoc />
    public override string Category => "SD 1.5 (Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("unet_path", PortTypes.Text, DefaultValue: "diffusion_pytorch_model.fp16.safetensors", AssetRoot: "diffusion_models"),
        new("encryption_key_hex", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("unet_path");
        string keyHex = context.TryGetInput<string>("encryption_key_hex", out string? kh) && !string.IsNullOrWhiteSpace(kh) ? kh.Trim() : string.Empty;
        byte[]? key32 = keyHex.Length > 0 ? Convert.FromHexString(keyHex) : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = new Sd15UNet2DHandle(gpu, path, key32) };
    }
}

/// <summary>Creates an empty 4-channel SD 1.5 latent canvas (<c>width/8 × height/8</c>).</summary>
public sealed class Sd15EmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("sd15_autoencoder_kl", 4, 8, false, Sd15AutoencoderKlHandle.ScalingFactor, 0.0f);

    /// <inheritdoc />
    public override string TypeId => "sd15.empty_latent";
    /// <inheritdoc />
    public override string DisplayName => "SD 1.5 Empty Latent (Plugin)";
    /// <inheritdoc />
    public override string Category => "SD 1.5 (Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("width", PortTypes.WholeNumber, DefaultValue: 512),
        new("height", PortTypes.WholeNumber, DefaultValue: 512),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        int width = Math.Max(64, (context.GetInput<int>("width") / 64) * 64);
        int height = Math.Max(64, (context.GetInput<int>("height") / 64) * 64);
        int batch = Math.Max(1, context.GetInput<int>("batch_size"));
        int latH = height / 8, latW = width / 8;
        var lat = new LatentPayload(s_format, batch, latH, latW, new float[batch * 4 * latH * latW]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = lat };
    }
}

/// <summary>
/// Thin declarative SD 1.5 UNet2D handle delegating full-graph compilation, DDIM/Euler sampling, LoRA bypass,
/// pooled Multi-GPU CFG, and <c>.mxenc</c> weight decryption to <see cref="MxDeclarativeDiffusionHandle"/> (Audit P0-2, P0-3, C-5).
/// </summary>
public sealed class Sd15UNet2DHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private static readonly Lazy<MxGraphDocument> s_graph = new(() =>
        MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(Sd15UNet2DHandle).Assembly, "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.mxgraph.json")));
    private static readonly Lazy<MxPipelineSpec> s_pipeline = new(() =>
        MxPipelineSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(Sd15UNet2DHandle).Assembly, "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.pipeline.json")));
    private static readonly Lazy<MxWeightMappingSpec> s_mapping = new(() =>
        MxWeightMappingSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(Sd15UNet2DHandle).Assembly, "MxEngine.Plugins.Sd15Vae.graphs.sd15_unet2d.mapping.json")));

    private readonly MxDeclarativeDiffusionHandle _inner;

    /// <summary>Creates a declarative SD 1.5 UNet2D diffusion handle (optionally decrypting an <c>.mxenc</c> checkpoint).</summary>
    public Sd15UNet2DHandle(IGpuComputeService gpu, string filePath, byte[]? encryptionKey32 = null)
    {
        _inner = new MxDeclarativeDiffusionHandle(
            gpu, filePath, s_graph.Value, s_pipeline.Value, s_mapping.Value,
            keyMapper: Sd15CheckpointKeyMapper.MapUnetKey,
            loraKeyResolver: Sd15CheckpointKeyMapper.ResolveLoraKey,
            extraDimsPopulator: static (dims, h0, w0, ctxLen, _, _) =>
            {
                int hw0 = h0 * w0, hw1 = (h0 / 2) * (w0 / 2), hw2 = (h0 / 4) * (w0 / 4), hw3 = (h0 / 8) * (w0 / 8);
                dims["max_conv_elems"] = Math.Max(Math.Max(960 * hw0, 1920 * hw1), Math.Max(2560 * hw2, 2560 * hw3));
                dims["max_attn_elems"] = Math.Max(Math.Max(320 * hw0, 640 * hw1), 1280 * Math.Max(Math.Max(hw2, hw3), ctxLen));
                dims["max_ff_mid"] = Math.Max(Math.Max(4 * 320 * hw0, 4 * 640 * hw1), 4 * 1280 * hw2);
                dims["max_lora_rows"] = Math.Max(hw0, ctxLen);
            },
            encryptionKey32: encryptionKey32);
    }

    /// <inheritdoc />
    public string Fingerprint => _inner.Fingerprint;
    /// <inheritdoc />
    public string ArchitectureId => _inner.ArchitectureId;
    /// <summary>Gets whether the last <see cref="Sample"/> call executed Multi-GPU CFG Parallel.</summary>
    public bool LastSampleUsedMultiGpuCfg => _inner.LastSampleUsedMultiGpuCfg;
    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength) => _inner.ApplyLora(loraPath, strength);
    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken cancellationToken) =>
        _inner.Sample(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);
    /// <inheritdoc />
    public void Dispose() => _inner.Dispose();
}
