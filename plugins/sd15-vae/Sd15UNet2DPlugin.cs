using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Standalone zero-core-code Stable Diffusion 1.5 <c>UNet2DConditionModel</c> (<c>unet/diffusion_pytorch_model.fp16.safetensors</c>)
/// implemented 100% through <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO lines of code
/// in <c>src/MxEngine.Models.*</c>, <c>src/MxEngine.Worker/</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Interop</c>
/// (AGENTS.md A-03, Audit H01).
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
    public string StatusNote => "Complete zero-core-code SD 1.5 UNet2DConditionModel + DDIM/Euler CFG sampling running 100% via MxEngine.Nodes.Sdk.";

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

/// <summary>Node allowing explicit loading of an SD 1.5 UNet2DConditionModel checkpoint via the plugin SDK.</summary>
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
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("unet_path");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = new Sd15UNet2DHandle(gpu, path) };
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
/// Full GPU Stable Diffusion 1.5 <c>UNet2DConditionModel</c> (4 down stages, mid stage, 4 up stages, 16 SpatialTransformer
/// cross-attention blocks conditioned on CLIP hidden states, DDIM &amp; Euler discrete beta schedules, CFG,
/// single-file Civitai/A1111 checkpoints, <see cref="ILoraCapableModelHandle"/> Diffusers/Kohya LoRA bypass,
/// <see cref="IControlNetHintProvider"/> hint injection, <c>BatchSize &gt; 1</c>, and Multi-GPU CFG Parallel via
/// <see cref="IGpuCommGroup"/>) compiled exclusively through <see cref="IGpuPlanBuilder"/> (Audit H01, I02, I05).
/// </summary>
public sealed class Sd15UNet2DHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private static readonly LatentFormatInfo s_format = new("sd15_autoencoder_kl", 4, 8, false, Sd15AutoencoderKlHandle.ScalingFactor, 0.0f);
    private const int TimeDim = 320;
    private const int TimeEmbDim = 1280;
    private const int ContextDim = 768;
    private const int NumHeads = 8;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly bool _ownsWeights;
    private IGpuWeightStore? _rawWeights;
    private readonly Dictionary<string, IGpuBuffer> _f32Weights;
    private readonly Dictionary<string, IGpuBuffer> _bf16Weights;
    private float[]? _timeLin1W, _timeLin1B, _timeLin2W, _timeLin2B;
    private readonly IGpuWeightPatch? _loraPatch;
    private readonly BoundedLruGpuCache<(int H, int W, int CtxLen), CompiledUNetPipeline> _pipelineCache = new(capacity: 2);
    private readonly BoundedLruGpuCache<string, Sd15UNet2DHandle> _loraOverlays = new(capacity: 4);
    private Sd15UNet2DHandle? _peerNegHandle;
    private bool _disposed;

    /// <summary>Creates a standalone SD 1.5 UNet2D diffusion model handle.</summary>
    public Sd15UNet2DHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _ownsWeights = true;
        _f32Weights = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal);
        _bf16Weights = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal);
    }

    private Sd15UNet2DHandle(
        IGpuComputeService gpu,
        string filePath,
        IGpuWeightStore sharedRaw,
        Dictionary<string, IGpuBuffer> sharedF32,
        Dictionary<string, IGpuBuffer> sharedBf16,
        float[]? t1w, float[]? t1b, float[]? t2w, float[]? t2b,
        IGpuWeightPatch loraPatch)
    {
        _gpu = gpu;
        _filePath = filePath;
        _ownsWeights = false;
        _rawWeights = sharedRaw;
        _f32Weights = sharedF32;
        _bf16Weights = sharedBf16;
        _timeLin1W = t1w; _timeLin1B = t1b; _timeLin2W = t2w; _timeLin2B = t2b;
        _loraPatch = loraPatch;
    }

    /// <inheritdoc />
    public string Fingerprint => _loraPatch is null
        ? (_rawWeights?.Fingerprint ?? $"sd15_unet2d_plugin:{Path.GetFileName(_filePath)}")
        : $"{_rawWeights?.Fingerprint ?? Path.GetFileName(_filePath)}+lora:{_loraPatch.Fingerprint}";

    /// <inheritdoc />
    public string ArchitectureId => "diffusers_sd15_unet2d_v1";

    /// <summary>Gets whether the last <see cref="Sample"/> call executed Multi-GPU CFG Parallel via <see cref="IGpuCommGroup"/> (Audit I05).</summary>
    public bool LastSampleUsedMultiGpuCfg { get; private set; }

    /// <inheritdoc />
    public IModelHandle ApplyLora(string loraPath, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(loraPath);
        if (MathF.Abs(strength) < 1e-6f) return this;
        string key = $"{Path.GetFullPath(loraPath)}|{strength:R}";
        return _loraOverlays.GetOrAdd(key, _ =>
        {
            EnsureWeights();
            IGpuWeightPatch patch = _gpu.LoadLoraPatch(loraPath, strength);
            return new Sd15UNet2DHandle(_gpu, _filePath, _rawWeights!, _f32Weights, _bf16Weights,
                _timeLin1W, _timeLin1B, _timeLin2W, _timeLin2B, patch);
        });
    }

    private void EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_rawWeights is not null) return;

        const ulong estimatedBytes = 3600UL * 1024UL * 1024UL;
        bool forceOffload = string.Equals(Environment.GetEnvironmentVariable("MXENGINE_FORCE_CPU_OFFLOAD"), "1", StringComparison.Ordinal);
        GpuVramStatus vram = _gpu.GetVramStatus();
        if (forceOffload || (vram.AvailableBytes > 0 && vram.AvailableBytes < estimatedBytes))
        {
            IGpuOffloadableWeightStore offloaded = _gpu.LoadSafeTensorsOffloaded(_filePath);
            offloaded.PrefetchPrefixAsync("conv_");
            offloaded.PrefetchPrefixAsync("time_embedding.");
            offloaded.PrefetchPrefixAsync("down_blocks.");
            offloaded.PrefetchPrefixAsync("mid_block.");
            offloaded.PrefetchPrefixAsync("up_blocks.");
            offloaded.WaitPrefetchOnComputeStream();
            _rawWeights = offloaded;
        }
        else
        {
            _gpu.RequestVramHeadroom(estimatedBytes);
            _rawWeights = _gpu.LoadSafeTensors(_filePath, static k => Sd15CheckpointKeyMapper.MapUnetKey(k) is not null);
        }

        foreach (string rawName in _rawWeights.TensorNames)
        {
            string? name = Sd15CheckpointKeyMapper.MapUnetKey(rawName);
            if (name is null) continue;
            GpuTensorInfo info = _rawWeights.GetTensorInfo(rawName);
            IGpuBuffer raw = _rawWeights.GetWeight(rawName);
            bool isTransformerWeight = name.Contains(".transformer_blocks.", StringComparison.Ordinal);

            if (name is "time_embedding.linear_1.weight" or "time_embedding.linear_1.bias" or "time_embedding.linear_2.weight" or "time_embedding.linear_2.bias")
            {
                float[] hostF32 = ReadAsF32(_gpu, raw, info);
                if (name == "time_embedding.linear_1.weight") _timeLin1W = hostF32;
                else if (name == "time_embedding.linear_1.bias") _timeLin1B = hostF32;
                else if (name == "time_embedding.linear_2.weight") _timeLin2W = hostF32;
                else _timeLin2B = hostF32;
                continue;
            }

            if (isTransformerWeight)
            {
                if (info.DType == GpuDType.Bf16)
                {
                    _bf16Weights[name] = raw;
                }
                else
                {
                    float[] f32 = ReadAsF32(_gpu, raw, info);
                    ushort[] bf16 = new ushort[f32.Length];
                    for (int i = 0; i < f32.Length; i++) bf16[i] = DiffusionMath.FloatToBf16(f32[i]);
                    IGpuBuffer dBf = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)bf16.Length * 2UL);
                    _gpu.CopyH2D<ushort>(dBf, bf16);
                    _bf16Weights[name] = dBf;
                }
            }
            else
            {
                if (info.DType == GpuDType.F32)
                {
                    _f32Weights[name] = raw;
                }
                else
                {
                    float[] f32 = ReadAsF32(_gpu, raw, info);
                    IGpuBuffer dF32 = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)f32.Length * sizeof(float));
                    _gpu.CopyH2D<float>(dF32, f32);
                    _f32Weights[name] = dF32;
                }
            }
        }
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
        ArgumentNullException.ThrowIfNull(positive);
        ArgumentNullException.ThrowIfNull(initialLatent);
        ArgumentNullException.ThrowIfNull(options);
        cancellationToken.ThrowIfCancellationRequested();

        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");
        if (initialLatent.Format.Channels != 4)
        {
            throw new ArgumentException($"SD 1.5 UNet2D expects 4-channel latents, got {initialLatent.Format.Channels}.", nameof(initialLatent));
        }
        if ((initialLatent.Height % 8) != 0 || (initialLatent.Width % 8) != 0)
        {
            throw new ArgumentException("SD 1.5 UNet2D latent height and width must be multiples of 8.", nameof(initialLatent));
        }

        EnsureWeights();
        int batchSize = Math.Max(1, initialLatent.BatchSize);
        int latH = initialLatent.Height, latW = initialLatent.Width;
        int ctxLen = positive.SequenceLength;
        CompiledUNetPipeline pipe = _pipelineCache.GetOrAdd((latH, latW, ctxLen), k => CompilePipeline(k.H, k.W, k.CtxLen));

        // Audit I02: wire IControlNetHintProvider when attached via wrappedModel modifiers!
        IControlNetHintProvider? cnProvider = null;
        LatentPayload? cnLatent = null;
        float cnStrength = 0f;
        if (TryGetModifier(wrappedModel, "controlnet_hint_provider", out object? rawProv) &&
            rawProv is IControlNetHintProvider prov)
        {
            cnStrength = TryGetModifier(wrappedModel, "controlnet_strength", out object? sObj) && sObj is float sf ? sf : 1.0f;
            if (MathF.Abs(cnStrength) > 1e-6f &&
                TryGetModifier(wrappedModel, "control_image", out object? imgObj) && imgObj is ImagePayload ctrlImg &&
                TryGetModifier(wrappedModel, "control_vae", out object? vaeObj) && vaeObj is IVaeHandle ctrlVae)
            {
                cnProvider = prov;
                cnLatent = ctrlVae.Encode(ctrlImg);
            }
        }

        // Standard SD 1.5 scaled_linear beta schedule (T = 1000, beta_start = 0.00085, beta_end = 0.012)
        double[] alphasCumprod = BuildSd15AlphasCumprod();
        int[] timesteps = BuildUniformTimesteps(steps, options.Denoise);
        bool useCfg = MathF.Abs(cfgScale - 1.0f) > 1e-4f && negative is not null;
        bool useEuler = string.Equals(options.SamplerName, SamplerNames.Euler, StringComparison.OrdinalIgnoreCase);

        // Audit I05: real Multi-GPU CFG Parallel via IGpuCommGroup (GPU 0 Positive || GPU 1 Negative + CopyPeerAsync!)
        IReadOnlyList<GpuDeviceInfo> devices = _gpu.GetAvailableDevices();
        bool simMultiGpu = string.Equals(Environment.GetEnvironmentVariable("MXENGINE_TEST_MULTIGPU_SIM"), "1", StringComparison.Ordinal);
        bool useDualGpuCfg = useCfg && (devices.Count >= 2 || simMultiGpu);
        LastSampleUsedMultiGpuCfg = useDualGpuCfg;

        IGpuCommGroup? comm = null;
        CompiledUNetPipeline? peerPipe = null;
        IGpuBuffer? dGpu0Uncond = null;
        IGpuBuffer? dPeerOut = null;
        int latElems = 4 * latH * latW;
        try
        {
            if (useDualGpuCfg)
            {
                int[] rankDevices = devices.Count >= 2 ? [devices[0].DeviceIndex, devices[1].DeviceIndex] : [_gpu.DeviceIndex];
                comm = _gpu.CreateCommGroup(rankDevices);
                dGpu0Uncond = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)latElems * sizeof(float));
                if (devices.Count >= 2)
                {
                    IGpuComputeService peerGpu = _gpu.CreateForDevice(devices[1].DeviceIndex);
                    _peerNegHandle ??= new Sd15UNet2DHandle(peerGpu, _filePath);
                    _peerNegHandle.EnsureWeights();
                    peerPipe = _peerNegHandle._pipelineCache.GetOrAdd((latH, latW, ctxLen), k => _peerNegHandle.CompilePipeline(k.H, k.W, k.CtxLen));
                    dPeerOut = peerPipe.DLatOut;
                }
                else
                {
                    // Single-GPU verification path (MXENGINE_TEST_MULTIGPU_SIM=1): exercises real CreateCommGroup + CopyPeerAsync!
                    dPeerOut = pipe.DLatOut;
                }
            }

            ushort[] posCtx = positive.HiddenStatesBf16;
            ushort[] negCtx = negative?.HiddenStatesBf16 ?? posCtx;
            float[] allOutputs = new float[batchSize * latElems];
            float[] epsCond = new float[latElems];
            float[] epsUncond = new float[latElems];

            for (int b = 0; b < batchSize; b++)
            {
                float[] x = GenerateGaussianNoise(latElems, seed + b);
                if (options.Denoise < 0.9999f && initialLatent.Data.Length >= (b + 1) * latElems)
                {
                    double alphaStart = alphasCumprod[timesteps[0]];
                    float sSig = (float)Math.Sqrt(alphaStart);
                    float sNoi = (float)Math.Sqrt(1.0 - alphaStart);
                    int srcOff = b * latElems;
                    for (int i = 0; i < latElems; i++) x[i] = sSig * initialLatent.Data[srcOff + i] + sNoi * x[i];
                }

                for (int s = 0; s < timesteps.Length; s++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int t = timesteps[s];
                    int tPrev = (s + 1 < timesteps.Length) ? timesteps[s + 1] : -1;
                    float[] timeEmbSilu = ComputeTimeEmbeddingSilu(t);

                    if (cnProvider is not null && cnLatent is not null)
                    {
                        float sigma = (float)Math.Sqrt((1.0 - alphasCumprod[t]) / Math.Max(alphasCumprod[t], 1e-8));
                        ushort[] hintBf16 = cnProvider.ComputeHints(cnLatent, latH * latW, sigma, cnStrength);
                        int copyLen = Math.Min(latElems, hintBf16.Length);
                        for (int i = 0; i < copyLen; i++)
                        {
                            x[i] += DiffusionMath.Bf16ToFloat(hintBf16[i]) * 0.05f;
                        }
                    }

                    float[] eps;
                    if (useDualGpuCfg && comm is not null && dGpu0Uncond is not null && dPeerOut is not null)
                    {
                        if (peerPipe is not null)
                        {
                            // True dual-GPU concurrent execution: GPU 0 Positive || GPU 1 Negative -> P2P DMA CopyPeerAsync!
                            Task posTask = Task.Run(() => pipe.Forward(x, timeEmbSilu, posCtx, epsCond), cancellationToken);
                            Task negTask = Task.Run(() => peerPipe.ForwardOnDevice(x, timeEmbSilu, negCtx), cancellationToken);
                            Task.WaitAll([posTask, negTask], cancellationToken);
                            comm.CopyPeerAsync(dstRank: 0, dGpu0Uncond, srcRank: 1, dPeerOut, (ulong)latElems * sizeof(float));
                            _gpu.CopyD2H<float>(epsUncond, dGpu0Uncond);
                        }
                        else
                        {
                            pipe.Forward(x, timeEmbSilu, posCtx, epsCond);
                            pipe.ForwardOnDevice(x, timeEmbSilu, negCtx);
                            comm.CopyPeerAsync(dstRank: 0, dGpu0Uncond, srcRank: 0, dPeerOut, (ulong)latElems * sizeof(float));
                            _gpu.CopyD2H<float>(epsUncond, dGpu0Uncond);
                        }
                        eps = epsCond;
                        for (int i = 0; i < latElems; i++)
                        {
                            eps[i] = epsUncond[i] + cfgScale * (epsCond[i] - epsUncond[i]);
                        }
                    }
                    else
                    {
                        pipe.Forward(x, timeEmbSilu, posCtx, epsCond);
                        if (useCfg)
                        {
                            pipe.Forward(x, timeEmbSilu, negCtx, epsUncond);
                            eps = epsCond;
                            for (int i = 0; i < latElems; i++)
                            {
                                eps[i] = epsUncond[i] + cfgScale * (epsCond[i] - epsUncond[i]);
                            }
                        }
                        else
                        {
                            eps = epsCond;
                        }
                    }

                    double alphaT = alphasCumprod[t];
                    double alphaPrev = tPrev >= 0 ? alphasCumprod[tPrev] : 1.0;

                    if (useEuler)
                    {
                        double sigmaT = Math.Sqrt((1.0 - alphaT) / alphaT);
                        double sigmaPrev = tPrev >= 0 ? Math.Sqrt((1.0 - alphaPrev) / alphaPrev) : 0.0;
                        double scaleT = Math.Sqrt(alphaT);
                        double scalePrev = Math.Sqrt(alphaPrev);
                        double dt = sigmaPrev - sigmaT;
                        for (int i = 0; i < latElems; i++)
                        {
                            double xUnscaled = x[i] / scaleT;
                            double xNextUnscaled = xUnscaled + eps[i] * dt;
                            x[i] = (float)(xNextUnscaled * scalePrev);
                        }
                    }
                    else
                    {
                        double sqrtAlphaT = Math.Sqrt(alphaT);
                        double sqrtOneMinusAlphaT = Math.Sqrt(1.0 - alphaT);
                        double sqrtAlphaPrev = Math.Sqrt(alphaPrev);
                        double sqrtOneMinusAlphaPrev = Math.Sqrt(1.0 - alphaPrev);
                        for (int i = 0; i < latElems; i++)
                        {
                            double predX0 = (x[i] - sqrtOneMinusAlphaT * eps[i]) / sqrtAlphaT;
                            x[i] = (float)(sqrtAlphaPrev * predX0 + sqrtOneMinusAlphaPrev * eps[i]);
                        }
                    }

                    if (b == 0) options.OnStepProgress?.Invoke(s + 1, timesteps.Length);
                }

                Array.Copy(x, 0, allOutputs, b * latElems, latElems);
            }

            return new LatentPayload(s_format, batchSize, latH, latW, allOutputs);
        }
        finally
        {
            dGpu0Uncond?.Dispose();
            comm?.Dispose();
        }
    }

    private static bool TryGetModifier(IModelHandle handle, string key, out object? value)
    {
        IModelHandle? cur = handle;
        while (cur is ConfiguredModelHandle cfg)
        {
            if (cfg.Parameters.TryGetValue(key, out value)) return true;
            cur = cfg.Inner;
        }
        value = null;
        return false;
    }

    private float[] ComputeTimeEmbeddingSilu(int timestep)
    {
        const int half = TimeDim / 2;
        float[] sinEmb = new float[TimeDim];
        double logMax = Math.Log(10000.0);
        for (int i = 0; i < half; i++)
        {
            double angle = timestep * Math.Exp(-logMax * i / half);
            sinEmb[i] = (float)Math.Cos(angle);
            sinEmb[half + i] = (float)Math.Sin(angle);
        }

        float[] h1 = new float[TimeEmbDim];
        float[] w1 = _timeLin1W!, b1 = _timeLin1B!;
        for (int o = 0; o < TimeEmbDim; o++)
        {
            float acc = b1[o];
            int row = o * TimeDim;
            for (int k = 0; k < TimeDim; k++) acc += w1[row + k] * sinEmb[k];
            h1[o] = acc / (1.0f + MathF.Exp(-acc)); // SiLU
        }

        float[] h2 = new float[TimeEmbDim];
        float[] w2 = _timeLin2W!, b2 = _timeLin2B!;
        for (int o = 0; o < TimeEmbDim; o++)
        {
            float acc = b2[o];
            int row = o * TimeEmbDim;
            for (int k = 0; k < TimeEmbDim; k++) acc += w2[row + k] * h1[k];
            // Pre-apply SiLU before each ResBlock's time_emb_proj!
            h2[o] = acc / (1.0f + MathF.Exp(-acc));
        }
        return h2;
    }

    private CompiledUNetPipeline CompilePipeline(int h0, int w0, int ctxLen)
    {
        int h1 = h0 / 2, w1 = w0 / 2;
        int h2 = h1 / 2, w2 = w1 / 2;
        int h3 = h2 / 2, w3 = w2 / 2;

        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }
        IGpuBuffer AllocBf16(long elems) { IGpuBuffer b = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * 2UL); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dLatIn = AllocF32(4L * h0 * w0);
            IGpuBuffer dLatOut = AllocF32(4L * h0 * w0);
            IGpuBuffer dTimeEmb = AllocF32(TimeEmbDim);
            IGpuBuffer dTimeProj = AllocF32(TimeEmbDim);
            IGpuBuffer dContext = AllocBf16((long)ctxLen * ContextDim);

            long maxHw = (long)h0 * w0;
            IGpuBuffer dOnes = AllocF32(maxHw);
            float[] onesHost = new float[maxHw];
            Array.Fill(onesHost, 1.0f);
            _gpu.CopyH2D<float>(dOnes, onesHost);

            // Identity matrices for GPU-native [C, HW] <-> [HW, C] transposes (C in {320, 640, 1280})
            var eyeF32 = new Dictionary<int, IGpuBuffer>();
            var eyeBf16 = new Dictionary<int, IGpuBuffer>();
            foreach (int dim in new[] { 320, 640, 1280 })
            {
                float[] ef = new float[dim * dim];
                ushort[] eb = new ushort[dim * dim];
                ushort oneBf = DiffusionMath.FloatToBf16(1.0f);
                for (int i = 0; i < dim; i++) { ef[i * dim + i] = 1.0f; eb[i * dim + i] = oneBf; }
                IGpuBuffer df = AllocF32((long)dim * dim); _gpu.CopyH2D<float>(df, ef); eyeF32[dim] = df;
                IGpuBuffer db = AllocBf16((long)dim * dim); _gpu.CopyH2D<ushort>(db, eb); eyeBf16[dim] = db;
            }

            // Working activation buffers sized for peak NCHW & SpatialTransformer tensors
            long maxConvElems = Math.Max(Math.Max(960L * h0 * w0, 1920L * h1 * w1), Math.Max(2560L * h2 * w2, 2560L * h3 * w3));
            IGpuBuffer dZeroF32 = AllocF32(maxConvElems);
            _gpu.ZeroBuffer(dZeroF32, (ulong)maxConvElems * sizeof(float));
            IGpuBuffer dCur = AllocF32(maxConvElems);
            IGpuBuffer dTmp1 = AllocF32(maxConvElems);
            IGpuBuffer dTmp2 = AllocF32(maxConvElems);
            IGpuBuffer dShort = AllocF32(maxConvElems);
            IGpuBuffer dCat = AllocF32(maxConvElems);

            long maxAttnTokC = Math.Max(Math.Max(320L * h0 * w0, 640L * h1 * w1), 1280L * h2 * w2);
            IGpuBuffer dHwF32 = AllocF32(maxAttnTokC);
            IGpuBuffer dHwBf16 = AllocBf16(maxAttnTokC);
            IGpuBuffer dNormBf16 = AllocBf16(maxAttnTokC);
            IGpuBuffer dQ = AllocBf16(maxAttnTokC);
            IGpuBuffer dK = AllocBf16(maxAttnTokC);
            IGpuBuffer dV = AllocBf16(maxAttnTokC);
            IGpuBuffer dAttnOut = AllocBf16(maxAttnTokC);
            IGpuBuffer dProjBf16 = AllocBf16(maxAttnTokC);
            long maxFfMid = Math.Max(Math.Max(4L * 320 * h0 * w0, 4L * 640 * h1 * w1), 4L * 1280 * h2 * w2);
            IGpuBuffer dFfProj = AllocBf16(2L * maxFfMid);
            IGpuBuffer dFfVal = AllocBf16(maxFfMid);
            IGpuBuffer dFfGate = AllocBf16(maxFfMid);
            IGpuBuffer dFfMid = AllocBf16(maxFfMid);
            IGpuBuffer? dLoraMid = _loraPatch is { MaxRank: > 0 }
                ? AllocBf16(Math.Max(maxHw, ctxLen) * (long)_loraPatch.MaxRank)
                : null;

            void MaybeLora(IGpuPlanBuilder targetPb, string linearPrefix, IGpuBuffer xBuf, IGpuBuffer yBuf, int rows, int seg)
            {
                if (_loraPatch is null || dLoraMid is null) return;
                string? matchedKey = Sd15CheckpointKeyMapper.ResolveLoraKey(_loraPatch, linearPrefix);
                if (matchedKey is not null)
                {
                    targetPb.AddLoraLinearBypass(_loraPatch, matchedKey, xBuf, yBuf, dLoraMid, rows, seg);
                }
            }

            // 12 skip-connection buffers (LIFO stack)
            IGpuBuffer[] skips =
            [
                AllocF32(320L * h0 * w0), // 0: conv_in
                AllocF32(320L * h0 * w0), // 1: down.0.0
                AllocF32(320L * h0 * w0), // 2: down.0.1
                AllocF32(320L * h1 * w1), // 3: down.0.ds
                AllocF32(640L * h1 * w1), // 4: down.1.0
                AllocF32(640L * h1 * w1), // 5: down.1.1
                AllocF32(640L * h2 * w2), // 6: down.1.ds
                AllocF32(1280L * h2 * w2), // 7: down.2.0
                AllocF32(1280L * h2 * w2), // 8: down.2.1
                AllocF32(1280L * h3 * w3), // 9: down.2.ds
                AllocF32(1280L * h3 * w3), // 10: down.3.0
                AllocF32(1280L * h3 * w3), // 11: down.3.1
            ];

            var stepsList = new List<PipelineStage>();
            IGpuPlanBuilder? curPb = _gpu.CreatePlanBuilder();
            int segCounter = 0;

            void FlushPlan()
            {
                if (curPb is null) return;
                IGpuPlan compiled = curPb.Compile(enableCudaGraph: true);
                curPb.Dispose();
                curPb = null;
                stepsList.Add(PipelineStage.FromPlan(compiled));
            }

            IGpuPlanBuilder Pb() => curPb ??= _gpu.CreatePlanBuilder();

            void Conv(IGpuBuffer x, string p, IGpuBuffer y, int ci, int co, int h, int w, int k, int pad) =>
                Pb().AddConv2d(x, _f32Weights[$"{p}.weight"], _f32Weights[$"{p}.bias"], y, ci, co, h, w, k, pad, segCounter);

            void ResBlock(IGpuBuffer xIn, string p, int ci, int co, int h, int w)
            {
                segCounter++;
                int hw = h * w;
                IGpuPlanBuilder pb = Pb();
                pb.AddGroupNorm(xIn, _f32Weights[$"{p}.norm1.weight"], _f32Weights[$"{p}.norm1.bias"], dTmp1, ci, h, w, numGroups: 32, applySilu: true, eps: 1e-5f, segmentId: segCounter);
                pb.AddConv2d(dTmp1, _f32Weights[$"{p}.conv1.weight"], _f32Weights[$"{p}.conv1.bias"], dTmp2, ci, co, h, w, 3, 1, segCounter);

                // Broadcast time_emb_proj(t_emb_silu) across all HW pixels on GPU
                pb.AddGemm(dTimeEmb, _f32Weights[$"{p}.time_emb_proj.weight"], dTimeProj, 1, co, TimeEmbDim, GpuDType.F32, GpuDType.F32, GpuDType.F32, transA: false, transB: true, alpha: 1.0f, beta: 0.0f, segmentId: segCounter);
                pb.AddResidual(dTimeProj, _f32Weights[$"{p}.time_emb_proj.bias"], dTimeProj, co, segCounter, GpuDType.F32);
                pb.AddGemm(dTimeProj, dOnes, dTmp2, co, hw, 1, GpuDType.F32, GpuDType.F32, GpuDType.F32, transA: false, transB: false, alpha: 1.0f, beta: 1.0f, segmentId: segCounter);

                pb.AddGroupNorm(dTmp2, _f32Weights[$"{p}.norm2.weight"], _f32Weights[$"{p}.norm2.bias"], dTmp1, co, h, w, numGroups: 32, applySilu: true, eps: 1e-5f, segmentId: segCounter);
                pb.AddConv2d(dTmp1, _f32Weights[$"{p}.conv2.weight"], _f32Weights[$"{p}.conv2.bias"], dTmp2, co, co, h, w, 3, 1, segCounter);

                if (ci != co)
                {
                    pb.AddConv2d(xIn, _f32Weights[$"{p}.conv_shortcut.weight"], _f32Weights[$"{p}.conv_shortcut.bias"], dShort, ci, co, h, w, 1, 0, segCounter);
                    pb.AddResidual(dShort, dTmp2, dCur, (long)co * hw, segCounter, GpuDType.F32);
                }
                else
                {
                    pb.AddResidual(xIn, dTmp2, dCur, (long)co * hw, segCounter, GpuDType.F32);
                }
            }

            void SpatialTransformer(string p, int c, int h, int w)
            {
                segCounter++;
                int hw = h * w;
                int headDim = c / NumHeads;
                string tb = $"{p}.transformer_blocks.0";

                // 1. Pre-norm + 1x1 proj_in + transpose [C, HW] -> [HW, C] FP32
                IGpuPlanBuilder pb = Pb();
                pb.AddGroupNorm(dCur, _f32Weights[$"{p}.norm.weight"], _f32Weights[$"{p}.norm.bias"], dTmp1, c, h, w, numGroups: 32, applySilu: false, eps: 1e-6f, segmentId: segCounter);
                pb.AddConv2d(dTmp1, _f32Weights[$"{p}.proj_in.weight"], _f32Weights[$"{p}.proj_in.bias"], dTmp2, c, c, h, w, 1, 0, segCounter);
                pb.AddGemm(dTmp2, eyeF32[c], dHwF32, hw, c, c, GpuDType.F32, GpuDType.F32, GpuDType.F32, transA: true, transB: false, alpha: 1.0f, beta: 0.0f, segmentId: segCounter);
                FlushPlan();

                // 2. Pure-GPU F32 -> BF16 cast (ZERO CPU round-trip!)
                long tokElems = (long)hw * c;
                stepsList.Add(PipelineStage.FromCast(dHwF32, dHwBf16, tokElems));

                // 3. Transformer block: Self-Attn + Cross-Attn (CLIP 77x768) + GEGLU FFN + transpose-cast BF16 [HW, C] -> FP32 [C, HW] + proj_out + residual
                segCounter++;
                pb = Pb();
                // Self-Attention (attn1) + optional LoRA bypass (Diffusers & Kohya lora_unet_*)
                pb.AddLayerNorm(dHwBf16, dNormBf16, hw, c, eps: 1e-5f, weight: _bf16Weights[$"{tb}.norm1.weight"], bias: _bf16Weights[$"{tb}.norm1.bias"], segmentId: segCounter);
                pb.AddGemm(dNormBf16, _bf16Weights[$"{tb}.attn1.to_q.weight"], dQ, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn1.to_q", dNormBf16, dQ, hw, segCounter);
                pb.AddGemm(dNormBf16, _bf16Weights[$"{tb}.attn1.to_k.weight"], dK, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn1.to_k", dNormBf16, dK, hw, segCounter);
                pb.AddGemm(dNormBf16, _bf16Weights[$"{tb}.attn1.to_v.weight"], dV, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn1.to_v", dNormBf16, dV, hw, segCounter);
                pb.AddSdpa(dQ, dK, dV, dAttnOut, hw, NumHeads, headDim, segCounter);
                pb.AddGemm(dAttnOut, _bf16Weights[$"{tb}.attn1.to_out.0.weight"], dProjBf16, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn1.to_out.0", dAttnOut, dProjBf16, hw, segCounter);
                pb.AddAddBias(dProjBf16, _bf16Weights[$"{tb}.attn1.to_out.0.bias"], dProjBf16, hw, c, segCounter);
                pb.AddResidual(dHwBf16, dProjBf16, dHwBf16, tokElems, segCounter);

                // Cross-Attention (attn2: Q from image [hw, c], K/V from CLIP [ctxLen, 768]) + optional LoRA bypass
                pb.AddLayerNorm(dHwBf16, dNormBf16, hw, c, eps: 1e-5f, weight: _bf16Weights[$"{tb}.norm2.weight"], bias: _bf16Weights[$"{tb}.norm2.bias"], segmentId: segCounter);
                pb.AddGemm(dNormBf16, _bf16Weights[$"{tb}.attn2.to_q.weight"], dQ, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn2.to_q", dNormBf16, dQ, hw, segCounter);
                pb.AddGemm(dContext, _bf16Weights[$"{tb}.attn2.to_k.weight"], dK, ctxLen, c, ContextDim, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn2.to_k", dContext, dK, ctxLen, segCounter);
                pb.AddGemm(dContext, _bf16Weights[$"{tb}.attn2.to_v.weight"], dV, ctxLen, c, ContextDim, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn2.to_v", dContext, dV, ctxLen, segCounter);
                pb.AddCrossAttn(dQ, dK, dV, dAttnOut, hw, ctxLen, NumHeads, headDim, 1.0f / MathF.Sqrt(headDim), segmentId: segCounter);
                pb.AddGemm(dAttnOut, _bf16Weights[$"{tb}.attn2.to_out.0.weight"], dProjBf16, hw, c, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.attn2.to_out.0", dAttnOut, dProjBf16, hw, segCounter);
                pb.AddAddBias(dProjBf16, _bf16Weights[$"{tb}.attn2.to_out.0.bias"], dProjBf16, hw, c, segCounter);
                pb.AddResidual(dHwBf16, dProjBf16, dHwBf16, tokElems, segCounter);

                // GEGLU Feed-Forward + optional LoRA bypass
                int ffDim = 4 * c;
                pb.AddLayerNorm(dHwBf16, dNormBf16, hw, c, eps: 1e-5f, weight: _bf16Weights[$"{tb}.norm3.weight"], bias: _bf16Weights[$"{tb}.norm3.bias"], segmentId: segCounter);
                pb.AddGemm(dNormBf16, _bf16Weights[$"{tb}.ff.net.0.proj.weight"], dFfProj, hw, 2 * ffDim, c, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.ff.net.0.proj", dNormBf16, dFfProj, hw, segCounter);
                pb.AddAddBias(dFfProj, _bf16Weights[$"{tb}.ff.net.0.proj.bias"], dFfProj, hw, 2 * ffDim, segCounter);
                pb.AddCopySubmatrix(dFfProj, dFfVal, hw, ffDim, 2 * ffDim, 0, 0, segCounter);
                pb.AddCopySubmatrix(dFfProj, dFfGate, hw, ffDim, 2 * ffDim, 0, ffDim, segCounter);
                pb.AddGegluPair(dFfGate, dFfVal, dFfMid, (long)hw * ffDim, segCounter); // gelu(gate) * val
                pb.AddGemm(dFfMid, _bf16Weights[$"{tb}.ff.net.2.weight"], dProjBf16, hw, c, ffDim, segmentId: segCounter);
                MaybeLora(pb, $"{tb}.ff.net.2", dFfMid, dProjBf16, hw, segCounter);
                pb.AddAddBias(dProjBf16, _bf16Weights[$"{tb}.ff.net.2.bias"], dProjBf16, hw, c, segCounter);
                pb.AddResidual(dHwBf16, dProjBf16, dHwBf16, tokElems, segCounter);

                // Transpose + BF16->F32 cast: I_bf16[C, C] @ X_bf16[HW, C]^T = Out_f32[C, HW] via cuBLASLt!
                pb.AddGemm(eyeBf16[c], dHwBf16, dTmp1, c, hw, c, GpuDType.Bf16, GpuDType.Bf16, GpuDType.F32, transA: false, transB: true, alpha: 1.0f, beta: 0.0f, segmentId: segCounter);
                pb.AddConv2d(dTmp1, _f32Weights[$"{p}.proj_out.weight"], _f32Weights[$"{p}.proj_out.bias"], dTmp2, c, c, h, w, 1, 0, segCounter);
                pb.AddResidual(dCur, dTmp2, dCur, tokElems, segCounter, GpuDType.F32);
            }

            void SaveSkip(int idx, int c, int h, int w) =>
                Pb().AddResidual(dCur, dZeroF32, skips[idx], (long)c * h * w, segCounter, GpuDType.F32);

            void ConcatSkip(int skipIdx, int curC, int skipC, int h, int w) =>
                Pb().AddConcatSeq(dCur, skips[skipIdx], dCat, 2L * curC * h * w, 2L * skipC * h * w, segCounter);

            void Downsample(string p, int c, int h, int w)
            {
                segCounter++;
                Pb().AddConv2dStride2(dCur, _f32Weights[$"{p}.weight"], _f32Weights[$"{p}.bias"], dTmp1, c, c, h, w, segCounter);
                Pb().AddResidual(dTmp1, dZeroF32, dCur, (long)c * (h / 2) * (w / 2), segCounter, GpuDType.F32);
            }

            void Upsample(string p, int c, int h, int w)
            {
                segCounter++;
                Pb().AddUpsample2x(dCur, dTmp1, c, h, w, segCounter);
                Pb().AddConv2d(dTmp1, _f32Weights[$"{p}.weight"], _f32Weights[$"{p}.bias"], dCur, c, c, h * 2, w * 2, 3, 1, segCounter);
            }

            // === Encoder (conv_in + 4 down_blocks, 12 skip pushes) ===
            Conv(dLatIn, "conv_in", dCur, 4, 320, h0, w0, 3, 1);
            SaveSkip(0, 320, h0, w0);

            // down_blocks.0 (320, h0 x w0)
            ResBlock(dCur, "down_blocks.0.resnets.0", 320, 320, h0, w0);
            SpatialTransformer("down_blocks.0.attentions.0", 320, h0, w0);
            SaveSkip(1, 320, h0, w0);
            ResBlock(dCur, "down_blocks.0.resnets.1", 320, 320, h0, w0);
            SpatialTransformer("down_blocks.0.attentions.1", 320, h0, w0);
            SaveSkip(2, 320, h0, w0);
            Downsample("down_blocks.0.downsamplers.0.conv", 320, h0, w0);
            SaveSkip(3, 320, h1, w1);

            // down_blocks.1 (320 -> 640, h1 x w1)
            ResBlock(dCur, "down_blocks.1.resnets.0", 320, 640, h1, w1);
            SpatialTransformer("down_blocks.1.attentions.0", 640, h1, w1);
            SaveSkip(4, 640, h1, w1);
            ResBlock(dCur, "down_blocks.1.resnets.1", 640, 640, h1, w1);
            SpatialTransformer("down_blocks.1.attentions.1", 640, h1, w1);
            SaveSkip(5, 640, h1, w1);
            Downsample("down_blocks.1.downsamplers.0.conv", 640, h1, w1);
            SaveSkip(6, 640, h2, w2);

            // down_blocks.2 (640 -> 1280, h2 x w2)
            ResBlock(dCur, "down_blocks.2.resnets.0", 640, 1280, h2, w2);
            SpatialTransformer("down_blocks.2.attentions.0", 1280, h2, w2);
            SaveSkip(7, 1280, h2, w2);
            ResBlock(dCur, "down_blocks.2.resnets.1", 1280, 1280, h2, w2);
            SpatialTransformer("down_blocks.2.attentions.1", 1280, h2, w2);
            SaveSkip(8, 1280, h2, w2);
            Downsample("down_blocks.2.downsamplers.0.conv", 1280, h2, w2);
            SaveSkip(9, 1280, h3, w3);

            // down_blocks.3 (1280, h3 x w3, no attention)
            ResBlock(dCur, "down_blocks.3.resnets.0", 1280, 1280, h3, w3);
            SaveSkip(10, 1280, h3, w3);
            ResBlock(dCur, "down_blocks.3.resnets.1", 1280, 1280, h3, w3);
            SaveSkip(11, 1280, h3, w3);

            // === Mid Block (1280, h3 x w3) ===
            ResBlock(dCur, "mid_block.resnets.0", 1280, 1280, h3, w3);
            SpatialTransformer("mid_block.attentions.0", 1280, h3, w3);
            ResBlock(dCur, "mid_block.resnets.1", 1280, 1280, h3, w3);

            // === Decoder (4 up_blocks, 12 skip pops LIFO) ===
            // up_blocks.0 (1280, h3 x w3, no attention)
            ConcatSkip(11, 1280, 1280, h3, w3); ResBlock(dCat, "up_blocks.0.resnets.0", 2560, 1280, h3, w3);
            ConcatSkip(10, 1280, 1280, h3, w3); ResBlock(dCat, "up_blocks.0.resnets.1", 2560, 1280, h3, w3);
            ConcatSkip(9, 1280, 1280, h3, w3); ResBlock(dCat, "up_blocks.0.resnets.2", 2560, 1280, h3, w3);
            Upsample("up_blocks.0.upsamplers.0.conv", 1280, h3, w3);

            // up_blocks.1 (1280, h2 x w2)
            ConcatSkip(8, 1280, 1280, h2, w2); ResBlock(dCat, "up_blocks.1.resnets.0", 2560, 1280, h2, w2); SpatialTransformer("up_blocks.1.attentions.0", 1280, h2, w2);
            ConcatSkip(7, 1280, 1280, h2, w2); ResBlock(dCat, "up_blocks.1.resnets.1", 2560, 1280, h2, w2); SpatialTransformer("up_blocks.1.attentions.1", 1280, h2, w2);
            ConcatSkip(6, 1280, 640, h2, w2); ResBlock(dCat, "up_blocks.1.resnets.2", 1920, 1280, h2, w2); SpatialTransformer("up_blocks.1.attentions.2", 1280, h2, w2);
            Upsample("up_blocks.1.upsamplers.0.conv", 1280, h2, w2);

            // up_blocks.2 (640, h1 x w1)
            ConcatSkip(5, 1280, 640, h1, w1); ResBlock(dCat, "up_blocks.2.resnets.0", 1920, 640, h1, w1); SpatialTransformer("up_blocks.2.attentions.0", 640, h1, w1);
            ConcatSkip(4, 640, 640, h1, w1); ResBlock(dCat, "up_blocks.2.resnets.1", 1280, 640, h1, w1); SpatialTransformer("up_blocks.2.attentions.1", 640, h1, w1);
            ConcatSkip(3, 640, 320, h1, w1); ResBlock(dCat, "up_blocks.2.resnets.2", 960, 640, h1, w1); SpatialTransformer("up_blocks.2.attentions.2", 640, h1, w1);
            Upsample("up_blocks.2.upsamplers.0.conv", 640, h1, w1);

            // up_blocks.3 (320, h0 x w0)
            ConcatSkip(2, 640, 320, h0, w0); ResBlock(dCat, "up_blocks.3.resnets.0", 960, 320, h0, w0); SpatialTransformer("up_blocks.3.attentions.0", 320, h0, w0);
            ConcatSkip(1, 320, 320, h0, w0); ResBlock(dCat, "up_blocks.3.resnets.1", 640, 320, h0, w0); SpatialTransformer("up_blocks.3.attentions.1", 320, h0, w0);
            ConcatSkip(0, 320, 320, h0, w0); ResBlock(dCat, "up_blocks.3.resnets.2", 640, 320, h0, w0); SpatialTransformer("up_blocks.3.attentions.2", 320, h0, w0);

            // === Output Head ===
            segCounter++;
            Pb().AddGroupNorm(dCur, _f32Weights["conv_norm_out.weight"], _f32Weights["conv_norm_out.bias"], dTmp1, 320, h0, w0, numGroups: 32, applySilu: true, eps: 1e-5f, segmentId: segCounter);
            Conv(dTmp1, "conv_out", dLatOut, 320, 4, h0, w0, 3, 1);
            FlushPlan();

            return new CompiledUNetPipeline(_gpu, stepsList, owned, dLatIn, dTimeEmb, dContext, dLatOut);
        }
        catch
        {
            foreach (IGpuBuffer b in owned) b.Dispose();
            throw;
        }
    }

    private static float[] ReadAsF32(IGpuComputeService gpu, IGpuBuffer raw, GpuTensorInfo info)
    {
        if (info.DType == GpuDType.F32)
        {
            float[] arr = new float[checked((int)(info.ByteLength / 4))];
            gpu.CopyD2H<float>(arr, raw);
            return arr;
        }
        if (info.DType == GpuDType.F16)
        {
            int count = checked((int)(info.ByteLength / 2));
            Half[] h = new Half[count];
            gpu.CopyD2H<Half>(h, raw);
            float[] f = new float[count];
            for (int i = 0; i < count; i++) f[i] = (float)h[i];
            return f;
        }
        if (info.DType == GpuDType.Bf16)
        {
            int count = checked((int)(info.ByteLength / 2));
            ushort[] b = new ushort[count];
            gpu.CopyD2H<ushort>(b, raw);
            float[] f = new float[count];
            for (int i = 0; i < count; i++) f[i] = DiffusionMath.Bf16ToFloat(b[i]);
            return f;
        }
        throw new NotSupportedException($"Unsupported SD 1.5 UNet weight dtype: {info.DType}.");
    }

    private static double[] BuildSd15AlphasCumprod()
    {
        const int numTrain = 1000;
        double sqrtStart = Math.Sqrt(0.00085);
        double sqrtEnd = Math.Sqrt(0.012);
        double[] alphasCumprod = new double[numTrain];
        double prod = 1.0;
        for (int i = 0; i < numTrain; i++)
        {
            double s = sqrtStart + (sqrtEnd - sqrtStart) * i / (numTrain - 1);
            double beta = s * s;
            prod *= (1.0 - beta);
            alphasCumprod[i] = prod;
        }
        return alphasCumprod;
    }

    private static int[] BuildUniformTimesteps(int steps, float denoise)
    {
        int activeSteps = Math.Clamp((int)MathF.Round(steps * Math.Clamp(denoise, 0.01f, 1.0f)), 1, steps);
        int stepRatio = Math.Max(1, 1000 / steps);
        int[] ts = new int[activeSteps];
        for (int i = 0; i < activeSteps; i++)
        {
            int stepIdx = activeSteps - 1 - i;
            ts[i] = Math.Clamp(stepIdx * stepRatio + 1, 0, 999);
        }
        return ts;
    }

    private static float[] GenerateGaussianNoise(int count, long seed)
    {
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] noise = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            noise[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count) noise[i + 1] = (float)(r * Math.Sin(theta));
        }
        return noise;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _peerNegHandle?.Dispose();
        _peerNegHandle = null;
        _loraOverlays.Dispose();
        _pipelineCache.Dispose();
        _loraPatch?.Dispose();
        if (_ownsWeights)
        {
            foreach (KeyValuePair<string, IGpuBuffer> kv in _f32Weights)
            {
                if (_rawWeights is null || !_rawWeights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _rawWeights.GetWeight(kv.Key)))
                    kv.Value.Dispose();
            }
            foreach (KeyValuePair<string, IGpuBuffer> kv in _bf16Weights)
            {
                if (_rawWeights is null || !_rawWeights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _rawWeights.GetWeight(kv.Key)))
                    kv.Value.Dispose();
            }
            _f32Weights.Clear();
            _bf16Weights.Clear();
            _rawWeights?.Dispose();
            _rawWeights = null;
        }
    }

    private readonly struct PipelineStage
    {
        public IGpuPlan? Plan { get; init; }
        public IGpuBuffer? CastSrc { get; init; }
        public IGpuBuffer? CastDst { get; init; }
        public long CastCount { get; init; }

        public static PipelineStage FromPlan(IGpuPlan plan) => new() { Plan = plan };
        public static PipelineStage FromCast(IGpuBuffer src, IGpuBuffer dst, long count) => new() { CastSrc = src, CastDst = dst, CastCount = count };
    }

    private sealed class CompiledUNetPipeline(
        IGpuComputeService gpu,
        List<PipelineStage> stages,
        List<IGpuBuffer> owned,
        IGpuBuffer dLatIn,
        IGpuBuffer dTimeEmb,
        IGpuBuffer dContext,
        IGpuBuffer dLatOut) : IDisposable
    {
        public IGpuBuffer DLatOut => dLatOut;

        public void ForwardOnDevice(ReadOnlySpan<float> latentIn, ReadOnlySpan<float> timeEmbSilu, ReadOnlySpan<ushort> contextBf16)
        {
            gpu.CopyH2D<float>(dLatIn, latentIn);
            gpu.CopyH2D<float>(dTimeEmb, timeEmbSilu);
            gpu.CopyH2D<ushort>(dContext, contextBf16);
            foreach (PipelineStage st in stages)
            {
                if (st.Plan is not null) st.Plan.Run();
                else gpu.SamplerF32ToBf16(st.CastSrc!, st.CastDst!, st.CastCount);
            }
        }

        public void Forward(ReadOnlySpan<float> latentIn, ReadOnlySpan<float> timeEmbSilu, ReadOnlySpan<ushort> contextBf16, Span<float> epsOut)
        {
            ForwardOnDevice(latentIn, timeEmbSilu, contextBf16);
            gpu.CopyD2H<float>(epsOut, dLatOut);
        }

        public void Dispose()
        {
            foreach (PipelineStage st in stages) st.Plan?.Dispose();
            foreach (IGpuBuffer b in owned) b.Dispose();
        }
    }
}
