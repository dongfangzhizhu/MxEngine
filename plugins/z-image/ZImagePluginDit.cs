using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImage;

/// <summary>
/// Declarative 34-block 6B Z-Image / NitroFusion2 Diffusion Transformer provider driven 100% by embedded
/// <c>z_image_dit.mxgraph.json</c> + <c>.pipeline.json</c> + <c>.mapping.json</c> via
/// <see cref="MxDeclarativeDiffusionHandle"/> (AGENTS.md A-03, Audit F01, P0-2 &lt;= 200 LOC).
/// </summary>
public sealed class ZImagePluginDitProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "z_image_dit_plugin";
    /// <inheritdoc />
    public string ArchitectureId => "z_image_nitrofusion2";
    /// <inheritdoc />
    public bool EndToEndExecutable => true;
    /// <inheritdoc />
    public string StatusNote => "Declarative full-graph 34-block Z-Image DiT + LoRA + ControlNet + .mxenc executed 100% via MxEngine.Nodes.Sdk.";
    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("x_embedder.weight") &&
               probe.HasTensor("cap_embedder.1.weight") &&
               probe.HasTensor("noise_refiner.0.attention.qkv.weight") &&
               probe.HasTensor("layers.0.attention.qkv.weight") &&
               !probe.HasTensor("layers.0.attention.to_qkv.qweight");
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("ZImagePluginDitProvider requires IGpuComputeService from host.");
        return new ZImagePluginDitHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Thin declarative 34-block Z-Image DiT handle delegating full-graph compilation, AuraFlow Euler sampling,
/// LoRA bypass, zero-copy ControlNet hints, pooled Multi-GPU CFG, and <c>.mxenc</c> decryption to
/// <see cref="MxDeclarativeDiffusionHandle"/> (Audit P0-2, P0-3, C-5).
/// </summary>
public sealed class ZImagePluginDitHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    /// <summary>Hidden dimension.</summary>
    public const int HiddenDim = 3840;
    /// <summary>Fused QKV dimension.</summary>
    public const int QkvDim = 11520;
    /// <summary>Head count.</summary>
    public const int NumHeads = 30;
    /// <summary>Head dimension.</summary>
    public const int HeadDim = 128;
    /// <summary>SwiGLU FFN intermediate dimension.</summary>
    public const int FfnDim = 10240;
    /// <summary>Caption feature dimension from Qwen3-4B.</summary>
    public const int CapFeatDim = 2560;
    /// <summary>Patch dimension (16×2×2).</summary>
    public const int PatchDim = 64;
    /// <summary>Sequence padding multiple.</summary>
    public const int SeqMultiOf = 32;
    /// <summary>Number of refiner blocks per stream.</summary>
    public const int NumRefinerLayers = 2;
    /// <summary>Number of main joint transformer layers.</summary>
    public const int NumLayers = 30;
    /// <summary>RMSNorm epsilon.</summary>
    public const float NormEps = 1e-5f;

    private static readonly Lazy<MxGraphDocument> s_graph = new(() =>
        MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(ZImagePluginDitHandle).Assembly, "MxEngine.Plugins.ZImage.graphs.z_image_dit.mxgraph.json")));
    private static readonly Lazy<MxPipelineSpec> s_pipeline = new(() =>
        MxPipelineSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(ZImagePluginDitHandle).Assembly, "MxEngine.Plugins.ZImage.graphs.z_image_dit.pipeline.json")));
    private static readonly Lazy<MxWeightMappingSpec> s_mapping = new(() =>
        MxWeightMappingSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(ZImagePluginDitHandle).Assembly, "MxEngine.Plugins.ZImage.graphs.z_image_dit.mapping.json")));

    private readonly MxDeclarativeDiffusionHandle _inner;

    /// <summary>Creates a declarative 34-block Z-Image DiT handle (optionally decrypting an <c>.mxenc</c> checkpoint).</summary>
    public ZImagePluginDitHandle(IGpuComputeService gpu, string filePath, byte[]? encryptionKey32 = null)
    {
        _inner = new MxDeclarativeDiffusionHandle(
            gpu, filePath, s_graph.Value, s_pipeline.Value, s_mapping.Value,
            extraDimsPopulator: static (dims, _, _, _, w, _) =>
            {
                bool nrConvRot = w is not null && w.HasWeight("noise_refiner.0.adaLN_modulation.0.weight_scale");
                bool layerConvRot = w is not null && w.HasWeight("layers.0.adaLN_modulation.0.weight_scale");
                dims["has_nr_adaln_convrot"] = nrConvRot ? 1 : 0;
                dims["has_nr_adaln_dense"] = nrConvRot ? 0 : 1;
                dims["has_layer_adaln_convrot"] = layerConvRot ? 1 : 0;
                dims["has_layer_adaln_dense"] = layerConvRot ? 0 : 1;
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

    /// <summary>Executes a single denoiser forward pass for debugging, custom samplers, and unit alignment.</summary>
    public float[] ForwardStep(ReadOnlySpan<float> latentNchw, int latH, int latW, float sigma, ConditioningPayload conditioning) =>
        _inner.ForwardStep(latentNchw, latH, latW, sigma, conditioning);

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken cancellationToken) =>
        _inner.Sample(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);

    /// <inheritdoc />
    public void Dispose() => _inner.Dispose();
}
