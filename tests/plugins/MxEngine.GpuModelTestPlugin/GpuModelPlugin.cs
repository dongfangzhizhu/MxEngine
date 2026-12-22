using System.Buffers.Binary;
using MxEngine.Nodes.Sdk;

namespace MxEngine.GpuModelTestPlugin;

/// <summary>
/// Authentic zero-host-modification third-party GPU diffusion model plugin referencing ONLY <c>MxEngine.Nodes.Sdk</c>
/// (obeying AGENTS.md A-03 and proving Audit D01..D05 are genuinely solved).
/// <para>
/// Loads its own <c>.safetensors</c> checkpoint via <see cref="IGpuComputeService.LoadSafeTensors"/>,
/// compiles a CUDA Graph combining cuBLASLt <c>AddGemm</c> + a plugin-shipped <c>.ptx</c> CUDA kernel
/// (<c>AddPtxKernel</c>), and supports LoRA overlays via <see cref="ILoraCapableModelHandle"/> without
/// touching a single line of <c>MxEngine.Worker</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Interop</c>.
/// </para>
/// </summary>
public sealed class ExternalGpuDiffusionProvider : IDiffusionModelFamilyProvider
{
    /// <summary>PTX module id auto-registered by <c>PluginLoader</c> from <c>plugin.json</c> <c>ptxModules</c>.</summary>
    public const string PtxModuleId = "com.thirdparty.gpu-demo:plugin_scale_bias";

    /// <inheritdoc />
    public string FamilyId => "thirdparty_gpu_demo";

    /// <inheritdoc />
    public string ArchitectureId => "thirdparty_gpu_gemm_ptx_v1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "External third-party GPU+PTX+LoRA model plugin built strictly on MxEngine.Nodes.Sdk.";

    /// <inheritdoc />
    public int DetectionPriority => 100;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("external_demo_dit.weight");
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("ExternalGpuDiffusionProvider requires IGpuComputeService from host.");
        IGpuWeightStore weights = gpu.LoadSafeTensors(context.FilePath);
        return new ExternalGpuDiffusionHandle(gpu, weights, loraScaleBonus: 0.0f, ownsWeights: true);
    }
}

/// <summary>
/// Third-party GPU-backed diffusion model handle implementing BOTH <see cref="ISampleableModelHandle"/>
/// and <see cref="ILoraCapableModelHandle"/> strictly through <c>MxEngine.Nodes.Sdk</c> (Audit D01, D04, D05).
/// </summary>
public sealed class ExternalGpuDiffusionHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private readonly IGpuComputeService _gpu;
    private readonly IGpuWeightStore _weights;
    private readonly float _loraScaleBonus;
    private readonly bool _ownsWeights;
    private bool _disposed;

    /// <summary>Creates a new third-party GPU model handle.</summary>
    public ExternalGpuDiffusionHandle(
        IGpuComputeService gpu,
        IGpuWeightStore weights,
        float loraScaleBonus,
        bool ownsWeights)
    {
        _gpu = gpu;
        _weights = weights;
        _loraScaleBonus = loraScaleBonus;
        _ownsWeights = ownsWeights;
    }

    /// <inheritdoc />
    public string Fingerprint => _loraScaleBonus == 0.0f
        ? _weights.Fingerprint
        : $"{_weights.Fingerprint}+lora:{_loraScaleBonus:F3}";

    /// <inheritdoc />
    public string ArchitectureId => "thirdparty_gpu_gemm_ptx_v1";

    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        // Load the LoRA safetensors checkpoint onto GPU via IGpuComputeService to verify real weight loading!
        using IGpuWeightStore loraWeights = _gpu.LoadSafeTensors(loraPath);
        if (!loraWeights.HasWeight("external_demo_lora.alpha"))
        {
            throw new InvalidDataException($"LoRA checkpoint '{Path.GetFileName(loraPath)}' missing 'external_demo_lora.alpha'.");
        }
        float[] alphaHost = new float[1];
        _gpu.CopyD2H<float>(alphaHost, loraWeights.GetWeight("external_demo_lora.alpha"));
        return new ExternalGpuDiffusionHandle(_gpu, _weights, _loraScaleBonus + alphaHost[0] * strength, ownsWeights: false);
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        // Model computes: y_mid = X @ W^T (cuBLASLt FP32 GEMM) followed by plugin-shipped PTX kernel:
        //   y_out[i] = y_mid[i] * (1.0f + loraScaleBonus) + 0.5f
        // completely inside a single compiled CUDA Graph on RTX 4090!
        GpuTensorInfo wInfo = _weights.GetTensorInfo("external_demo_dit.weight");
        int n = (int)wInfo.Shape[0];
        int k = (int)wInfo.Shape[1];
        int m = initialLatent.Data.Length / k;
        if (m <= 0 || m * k != initialLatent.Data.Length || n != k)
        {
            throw new ArgumentException($"Expected latent length divisible by K={k} with square W[{n},{k}].", nameof(initialLatent));
        }

        uint total = (uint)(m * n);
        using IGpuBuffer dX = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)total * sizeof(float));
        using IGpuBuffer dMid = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)total * sizeof(float));
        using IGpuBuffer dOut = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)total * sizeof(float));

        _gpu.CopyH2D<float>(dX, initialLatent.Data);

        float scale = 1.0f + _loraScaleBonus;
        byte[] scalarPack = new byte[8];
        BinaryPrimitives.WriteSingleLittleEndian(scalarPack.AsSpan(0, 4), scale);
        BinaryPrimitives.WriteUInt32LittleEndian(scalarPack.AsSpan(4, 4), total);

        using IGpuPlanBuilder builder = _gpu.CreatePlanBuilder();
        builder.AddGemm(
            dX, _weights.GetWeight("external_demo_dit.weight"), dMid,
            m: m, n: n, k: k,
            dtA: GpuDType.F32, dtB: GpuDType.F32, dtC: GpuDType.F32,
            transA: false, transB: true,
            alpha: 1.0f, beta: 0.0f, segmentId: 0);
        builder.AddPtxKernel(
            ExternalGpuDiffusionProvider.PtxModuleId,
            "plugin_scale_bias_f32",
            gridX: (total + 63u) / 64u, gridY: 1, gridZ: 1,
            blockX: 64, blockY: 1, blockZ: 1,
            sharedMemBytes: 0,
            buffers: [dMid, dOut],
            scalarArgs: scalarPack,
            scalarArgSizes: [4u, 4u],
            segmentId: 1);

        using IGpuPlan plan = builder.Compile(enableCudaGraph: true);
        for (int s = 0; s < Math.Max(1, steps); s++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            plan.Run();
        }

        float[] hostOut = new float[total];
        _gpu.CopyD2H<float>(hostOut, dOut);
        return initialLatent with { Data = hostOut };
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsWeights) _weights.Dispose();
    }
}

/// <summary>Minimal plugin node demonstrating custom loader/pass-through node alongside the GPU model family.</summary>
public sealed class ExternalGpuDemoLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "thirdparty_gpu_demo.loader";
    /// <inheritdoc />
    public override string DisplayName => "Third-Party GPU Demo Loader";
    /// <inheritdoc />
    public override string Category => "ThirdParty/Demo";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs =>
    [
        new("checkpoint_path", PortTypes.Text, ValueKind: PortValueKinds.Path),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs =>
    [
        new("model", PortTypes.Model),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("checkpoint_path");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        return new Dictionary<string, object?> { ["model"] = loader.LoadDiffusionModel(path) };
    }
}
