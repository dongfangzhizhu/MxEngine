using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.QwenImage;

/// <summary>
/// Official Qwen-Image 2.1 plugin DiT provider (Audit C-1, P0-2, P0-3):
/// 100% plugin-owned (ZERO core <c>MxEngine.Models.QwenImage</c> dependency), executing the 32-layer Int8-ConvRot
/// DiT with true 3D mRoPE [16, 56, 56], masked FlashAttention-2, LoRA bypass, encrypted <c>.mxenc</c> weights,
/// and pooled Dual-GPU CFG via <see cref="MxDeclarativeDiffusionHandle"/>.
/// </summary>
public sealed class QwenImage21PluginDitProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "qwen_image_2_1_dit_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "qwen_image_2_1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Official Qwen-Image 2.1 plugin 32L Int8-ConvRot DiT executed declaratively via MxGraph v1.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        if (probe.HasTensor("transformer_blocks.0.img_mlp.gate_up.weight") &&
            probe.HasTensor("modulation.1.weight") &&
            probe.HasTensor("img_in.weight"))
        {
            return true;
        }
        string lower = probe.FileName.ToLowerInvariant();
        return lower.Contains("qwen_image", StringComparison.Ordinal) ||
               lower.Contains("qwen-image", StringComparison.Ordinal);
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("QwenImage21PluginDitProvider requires IGpuComputeService from host.");
        return new QwenImage21PluginDitHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Thin declarative Qwen-Image 2.1 DiT handle (&lt;= 100 LOC, Audit P0-2 &amp; C-1).
/// All 32 transformer blocks, 3D mRoPE, masked SDPA, LoRA bypass, and pooled Multi-GPU CFG live in
/// <c>graphs/qwen_image_21_dit.{mxgraph,pipeline,mapping}.json</c>.
/// </summary>
public sealed class QwenImage21PluginDitHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private static readonly Lazy<MxGraphDocument> s_graph = new(() =>
        MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(QwenImage21PluginDitHandle).Assembly, "MxEngine.Plugins.QwenImage.graphs.qwen_image_21_dit.mxgraph.json")));
    private static readonly Lazy<MxPipelineSpec> s_pipeline = new(() =>
        MxPipelineSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(QwenImage21PluginDitHandle).Assembly, "MxEngine.Plugins.QwenImage.graphs.qwen_image_21_dit.pipeline.json")));
    private static readonly Lazy<MxWeightMappingSpec> s_mapping = new(() =>
        MxWeightMappingSpec.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(QwenImage21PluginDitHandle).Assembly, "MxEngine.Plugins.QwenImage.graphs.qwen_image_21_dit.mapping.json")));

    private readonly MxDeclarativeDiffusionHandle _inner;

    /// <summary>Creates a declarative Qwen-Image 2.1 DiT handle (supports both <c>.safetensors</c> and <c>.mxenc</c>).</summary>
    public QwenImage21PluginDitHandle(IGpuComputeService gpu, string filePath, byte[]? encryptionKey32 = null)
    {
        _inner = new MxDeclarativeDiffusionHandle(
            gpu, filePath, s_graph.Value, s_pipeline.Value, s_mapping.Value, encryptionKey32: encryptionKey32);
    }

    /// <inheritdoc />
    public string Fingerprint => _inner.Fingerprint;
    /// <inheritdoc />
    public string ArchitectureId => _inner.ArchitectureId;
    /// <summary>Indicates whether the most recent <see cref="Sample"/> call executed Multi-GPU CFG parallelization.</summary>
    public bool LastSampleUsedMultiGpuCfg => _inner.LastSampleUsedMultiGpuCfg;
    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength) => _inner.ApplyLora(loraPath, strength);

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale,
        SamplerOptions options, CancellationToken cancellationToken) =>
        _inner.Sample(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);

    /// <inheritdoc />
    public void Dispose() => _inner.Dispose();
}
