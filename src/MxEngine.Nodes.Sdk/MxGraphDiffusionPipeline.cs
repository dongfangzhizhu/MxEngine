using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Declarative diffusion sampling &amp; runtime specification (<c>.pipeline.json</c> v1, Audit P0-2, C-21).
/// Allows any diffusion architecture (UNet, DiT, MMDiT, SDXL, Flux, etc.) to execute end-to-end sampling,
/// LoRA bypass, ControlNet conditioning, encrypted <c>.mxenc</c> weights, and pooled Multi-GPU CFG
/// purely via declarative JSON + <see cref="MxGraphPlanCompiler"/> with minimal plugin C# glue (&lt;= 200 lines).
/// </summary>
public sealed class MxPipelineSpec
{
    /// <summary>Schema version (must equal 1).</summary>
    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; } = 1;

    /// <summary>Architecture identifier reported on <see cref="IModelHandle.ArchitectureId"/>.</summary>
    [JsonPropertyName("architecture_id")]
    public string ArchitectureId { get; init; } = string.Empty;

    /// <summary>Schedule kind: <c>"ddim_scaled_linear"</c> or <c>"flow_match"</c>.</summary>
    [JsonPropertyName("schedule_kind")]
    public string ScheduleKind { get; init; } = "flow_match";

    /// <summary>Latent family identifier.</summary>
    [JsonPropertyName("latent_family")]
    public string LatentFamily { get; init; } = "generic";

    /// <summary>Latent channel count (e.g. 4 for SD 1.5/SDXL, 16 for Flux/DiT).</summary>
    [JsonPropertyName("latent_channels")]
    public int LatentChannels { get; init; } = 4;

    /// <summary>Spatial downsampling factor (e.g. 8).</summary>
    [JsonPropertyName("spatial_downsample")]
    public int SpatialDownsample { get; init; } = 8;

    /// <summary>Latent scale factor.</summary>
    [JsonPropertyName("latent_scale")]
    public float LatentScale { get; init; } = 0.18215f;

    /// <summary>Latent shift factor.</summary>
    [JsonPropertyName("latent_shift")]
    public float LatentShift { get; init; }

    /// <summary>Patch size (1 for conv UNet, 2 for patchified DiT).</summary>
    [JsonPropertyName("patch_size")]
    public int PatchSize { get; init; } = 1;

    /// <summary>Sequence padding multiple for transformer tokens (1 if no padding).</summary>
    [JsonPropertyName("seq_multiple")]
    public int SeqMultiple { get; init; } = 1;

    /// <summary>Hidden dimension (used for ControlNet hints / transformer sizing).</summary>
    [JsonPropertyName("hidden_dim")]
    public int HiddenDim { get; init; }

    /// <summary>Context feature dimension.</summary>
    [JsonPropertyName("context_dim")]
    public int ContextDim { get; init; } = 768;

    /// <summary>Sinusoidal timestep input dimension.</summary>
    [JsonPropertyName("time_dim")]
    public int TimeDim { get; init; } = 320;

    /// <summary>Time embedding MLP hidden dimension (for host-computed DDIM time embedding).</summary>
    [JsonPropertyName("time_emb_dim")]
    public int TimeEmbDim { get; init; } = 1280;

    /// <summary>
    /// Time embedding execution mode: <c>"host"</c> (legacy host MLP, default) or <c>"graph"</c>
    /// (sinusoidal embedding + time/ADM MLPs executed inside the compiled GPU CUDA Graph, zero host tensor math).
    /// </summary>
    [JsonPropertyName("time_embed_mode")]
    public string TimeEmbedMode { get; init; } = "host";

    /// <summary>Conditioning metadata key holding host pooled text embeddings for in-graph ADM conditioning.</summary>
    [JsonPropertyName("pooled_embeds_key")]
    public string PooledEmbedsKey { get; init; } = "pooled_embeds";

    /// <summary>Optional conditioning metadata key holding per-call time-id vectors for in-graph ADM conditioning.</summary>
    [JsonPropertyName("time_ids_key")]
    public string TimeIdsKey { get; init; } = "time_ids";

    /// <summary>Default flow shift multiplier.</summary>
    [JsonPropertyName("default_shift")]
    public float DefaultShift { get; init; } = 3.0f;

    /// <summary>Scaled-linear beta start (DDIM/Euler discrete).</summary>
    [JsonPropertyName("beta_start")]
    public double BetaStart { get; init; } = 0.00085;

    /// <summary>Scaled-linear beta end (DDIM/Euler discrete).</summary>
    [JsonPropertyName("beta_end")]
    public double BetaEnd { get; init; } = 0.012;

    /// <summary>Optional 3D RoPE axis dimensions (e.g. <c>[32, 48, 48]</c>).</summary>
    [JsonPropertyName("rope_axes")]
    public int[]? RopeAxes { get; init; }

    /// <summary>RoPE theta base (e.g. 256.0 or 10000.0).</summary>
    [JsonPropertyName("rope_theta")]
    public double RopeTheta { get; init; } = 256.0;

    /// <summary>RoPE layout mode: <c>"interleaved_3d"</c> (default) or <c>"mrope_img_txt_neox"</c>.</summary>
    [JsonPropertyName("rope_layout")]
    public string RopeLayout { get; init; } = "interleaved_3d";

    /// <summary>Whether flow-matching sinusoidal timestep uses <c>(1 - sigma) * timestep_scale</c> (true) or <c>sigma * timestep_scale</c> (false).</summary>
    [JsonPropertyName("timestep_invert")]
    public bool TimestepInvert { get; init; } = true;

    /// <summary>Multiplier applied to flow-matching timestep before sinusoidal projection (default 1000.0).</summary>
    [JsonPropertyName("timestep_scale")]
    public float TimestepScale { get; init; } = 1000.0f;

    /// <summary>Sign applied to <c>(sigma_next - sigma)</c> in Euler flow step (-1.0 for inverted velocity, +1.0 for forward velocity).</summary>
    [JsonPropertyName("velocity_sign")]
    public float VelocitySign { get; init; } = -1.0f;

    /// <summary>Estimated checkpoint VRAM size in MiB for offload auto-detection.</summary>
    [JsonPropertyName("estimated_vram_mb")]
    public ulong EstimatedVramMb { get; init; } = 3600;

    /// <summary>Optional tensor prefixes to async-prefetch when offloaded.</summary>
    [JsonPropertyName("offload_prefixes")]
    public string[]? OffloadPrefixes { get; init; }

    /// <summary>Optional supported sampler whitelist (empty = allow any).</summary>
    [JsonPropertyName("supported_samplers")]
    public string[]? SupportedSamplers { get; init; }

    /// <summary>Optional supported scheduler whitelist (empty = allow any).</summary>
    [JsonPropertyName("supported_schedulers")]
    public string[]? SupportedSchedulers { get; init; }

    /// <summary>Whether 4-channel empty latents auto-adapt to <see cref="LatentChannels"/>.</summary>
    [JsonPropertyName("auto_adapt_4ch_latent")]
    public bool AutoAdapt4ChLatent { get; init; }

    /// <summary>Whether batch_size &gt; 1 is supported.</summary>
    [JsonPropertyName("supports_batch_gt1")]
    public bool SupportsBatchGt1 { get; init; } = true;

    /// <summary>Whether control hints are injected purely on GPU via <c>control_hint</c> buffer.</summary>
    [JsonPropertyName("gpu_control_hint_buffer")]
    public string? GpuControlHintBuffer { get; init; }

    /// <summary>Input/output buffer names bound inside the compiled <see cref="MxGraphDocument"/>.</summary>
    [JsonPropertyName("buffers")]
    public MxPipelineBuffers Buffers { get; init; } = new();

    /// <summary>Parses a versioned <c>.pipeline.json</c> document.</summary>
    public static MxPipelineSpec Parse(string json)
    {
        MxPipelineSpec spec = JsonSerializer.Deserialize<MxPipelineSpec>(json)
            ?? throw new InvalidDataException("Invalid MxPipelineSpec JSON.");
        if (spec.SchemaVersion != 1) throw new InvalidDataException($"Unsupported MxPipelineSpec schema_version={spec.SchemaVersion}.");
        return spec;
    }
}

/// <summary>Named graph buffer bindings for <see cref="MxPipelineSpec"/>.</summary>
public sealed class MxPipelineBuffers
{
    /// <summary>Input latent/patch buffer name.</summary>
    [JsonPropertyName("latent_in")]
    public string LatentIn { get; init; } = "lat_in";

    /// <summary>Output latent/patch buffer name.</summary>
    [JsonPropertyName("latent_out")]
    public string LatentOut { get; init; } = "lat_out";

    /// <summary>Text conditioning buffer name.</summary>
    [JsonPropertyName("context")]
    public string Context { get; init; } = "context";

    /// <summary>Timestep embedding buffer name.</summary>
    [JsonPropertyName("time_emb")]
    public string TimeEmb { get; init; } = "time_emb";

    /// <summary>Optional image-stream RoPE buffer name.</summary>
    [JsonPropertyName("rope_x")]
    public string? RopeX { get; init; }

    /// <summary>Optional caption-stream RoPE buffer name.</summary>
    [JsonPropertyName("rope_cap")]
    public string? RopeCap { get; init; }

    /// <summary>Optional unified-stream RoPE buffer name.</summary>
    [JsonPropertyName("rope_uni")]
    public string? RopeUni { get; init; }

    /// <summary>Optional int32 dynamic valid sequence length buffer name for masked attention.</summary>
    [JsonPropertyName("valid_seq_len")]
    public string? ValidSeqLen { get; init; }

    /// <summary>Optional f32 scalar timestep input buffer name for <c>time_embed_mode="graph"</c>.</summary>
    [JsonPropertyName("time_step")]
    public string? TimeStep { get; init; }

    /// <summary>Optional f32 ADM time-ids input buffer name for <c>time_embed_mode="graph"</c>.</summary>
    [JsonPropertyName("time_ids")]
    public string? TimeIds { get; init; }

    /// <summary>Optional f32 pooled text embedding input buffer name for <c>time_embed_mode="graph"</c>.</summary>
    [JsonPropertyName("pooled_embeds")]
    public string? PooledEmbeds { get; init; }
}

/// <summary>
/// Declarative checkpoint weight-key &amp; dtype conversion specification (<c>.mapping.json</c> v1, Audit P0-2, C-21).
/// </summary>
public sealed class MxWeightMappingSpec
{
    /// <summary>Schema version (must equal 1).</summary>
    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; } = 1;

    /// <summary>Substrings identifying tensors that must be converted to BF16 on load.</summary>
    [JsonPropertyName("bf16_contains")]
    public string[]? Bf16Contains { get; init; }

    /// <summary>Exact canonical tensor names kept as host FP32 arrays for CPU time-MLP evaluation.</summary>
    [JsonPropertyName("host_f32_tensors")]
    public string[]? HostF32Tensors { get; init; }

    /// <summary>When <c>true</c>, non-BF16-matched tensors are converted to GPU FP32 for Conv2d/GroupNorm blocks.</summary>
    [JsonPropertyName("convert_others_to_f32")]
    public bool ConvertOthersToF32 { get; init; }

    /// <summary>Whether to normalize weights through conversion maps (false = use raw store directly).</summary>
    [JsonPropertyName("enable_dtype_conversion")]
    public bool EnableDTypeConversion { get; init; }

    /// <summary>Parses a versioned <c>.mapping.json</c> document.</summary>
    public static MxWeightMappingSpec Parse(string json)
    {
        MxWeightMappingSpec spec = JsonSerializer.Deserialize<MxWeightMappingSpec>(json)
            ?? throw new InvalidDataException("Invalid MxWeightMappingSpec JSON.");
        if (spec.SchemaVersion != 1) throw new InvalidDataException($"Unsupported MxWeightMappingSpec schema_version={spec.SchemaVersion}.");
        return spec;
    }
}

/// <summary>
/// Generic, model-agnostic declarative diffusion runtime powered by <see cref="MxGraphPlanCompiler"/>,
/// <see cref="MxPipelineSpec"/>, and <see cref="MxWeightMappingSpec"/> (Audit P0-2, P0-3, C-5).
/// Eliminates 800+ lines of imperative C# boilerplate per model plugin while guaranteeing zero Multi-GPU
/// context leaks, pooled CUDA Events, LoRA bypass, ControlNet support, and transparent <c>.mxenc</c> decryption.
/// </summary>
public sealed class MxDeclarativeDiffusionHandle : ISampleableModelHandle, ILoraCapableModelHandle, IDisposable
{
    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly MxGraphDocument _graphDoc;
    private readonly MxPipelineSpec _pipeline;
    private readonly MxWeightMappingSpec _mapping;
    private readonly Func<string, string?>? _keyMapper;
    private readonly Func<IGpuWeightPatch, string, string?>? _loraKeyResolver;
    private readonly Action<Dictionary<string, int>, int, int, int, IGpuWeightStore?, IGpuWeightPatch?>? _extraDimsPopulator;
    private readonly bool _ownsWeights;
    private readonly byte[]? _encryptionKey32;
    private IGpuWeightStore? _rawWeights;
    private readonly Dictionary<string, IGpuBuffer> _convertedWeights;
    private readonly Dictionary<string, float[]> _hostF32;
    private readonly IGpuWeightPatch? _loraPatch;
    private readonly string? _loraPath;
    private readonly float _loraStrength;
    private readonly BoundedLruGpuCache<(int H, int W, int CtxLen), CompiledEntry> _graphCache = new(capacity: 2);
    private readonly BoundedLruGpuCache<string, MxDeclarativeDiffusionHandle> _loraOverlays = new(capacity: 4);

    // P0-3: Single-lifecycle peer GPU context + comm group + reusable pooled CUDA Events (zero per-call leak!)
    private IGpuComputeService? _peerGpu;
    private int _peerDeviceIndex = -1;
    private IGpuCommGroup? _peerComm;
    private MxDeclarativeDiffusionHandle? _peerNegHandle;
    private string? _peerNegLoraKey;
    private IGpuEvent? _evLatReady;
    private IGpuEvent? _evLatCopied;
    private IGpuEvent? _evNegDone;
    private IGpuEvent? _evGatherDone;
    private IGpuEvent? _evHintReady;
    private IGpuEvent? _evHintCopied;
    private bool _disposed;

    /// <summary>Gets whether the last <see cref="Sample"/> call executed Multi-GPU CFG Parallel via <see cref="IGpuCommGroup"/>.</summary>
    public bool LastSampleUsedMultiGpuCfg { get; private set; }

    private bool IsGraphTimeEmbedding => string.Equals(_pipeline.TimeEmbedMode?.Trim(), "graph", StringComparison.OrdinalIgnoreCase);

    /// <summary>Creates a declarative diffusion handle backed by <paramref name="graphDoc"/>, <paramref name="pipeline"/>, and <paramref name="mapping"/>.</summary>
    public MxDeclarativeDiffusionHandle(
        IGpuComputeService gpu,
        string filePath,
        MxGraphDocument graphDoc,
        MxPipelineSpec pipeline,
        MxWeightMappingSpec mapping,
        Func<string, string?>? keyMapper = null,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver = null,
        Action<Dictionary<string, int>, int, int, int, IGpuWeightStore?, IGpuWeightPatch?>? extraDimsPopulator = null,
        byte[]? encryptionKey32 = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _graphDoc = graphDoc ?? throw new ArgumentNullException(nameof(graphDoc));
        _pipeline = pipeline ?? throw new ArgumentNullException(nameof(pipeline));
        _mapping = mapping ?? throw new ArgumentNullException(nameof(mapping));
        _keyMapper = keyMapper;
        _loraKeyResolver = loraKeyResolver;
        _extraDimsPopulator = extraDimsPopulator;
        _encryptionKey32 = encryptionKey32;
        _ownsWeights = true;
        _convertedWeights = new Dictionary<string, IGpuBuffer>(StringComparer.Ordinal);
        _hostF32 = new Dictionary<string, float[]>(StringComparer.Ordinal);
    }

    private MxDeclarativeDiffusionHandle(
        IGpuComputeService gpu,
        string filePath,
        MxGraphDocument graphDoc,
        MxPipelineSpec pipeline,
        MxWeightMappingSpec mapping,
        Func<string, string?>? keyMapper,
        Func<IGpuWeightPatch, string, string?>? loraKeyResolver,
        Action<Dictionary<string, int>, int, int, int, IGpuWeightStore?, IGpuWeightPatch?>? extraDimsPopulator,
        byte[]? encryptionKey32,
        IGpuWeightStore sharedRaw,
        Dictionary<string, IGpuBuffer> sharedConverted,
        Dictionary<string, float[]> sharedHostF32,
        IGpuWeightPatch loraPatch,
        string loraPath,
        float loraStrength)
    {
        _gpu = gpu;
        _filePath = filePath;
        _graphDoc = graphDoc;
        _pipeline = pipeline;
        _mapping = mapping;
        _keyMapper = keyMapper;
        _loraKeyResolver = loraKeyResolver;
        _extraDimsPopulator = extraDimsPopulator;
        _encryptionKey32 = encryptionKey32;
        _ownsWeights = false;
        _rawWeights = sharedRaw;
        _convertedWeights = sharedConverted;
        _hostF32 = sharedHostF32;
        _loraPatch = loraPatch;
        _loraPath = loraPath;
        _loraStrength = loraStrength;
    }

    /// <inheritdoc />
    public string Fingerprint => _loraPatch is null
        ? (_rawWeights?.Fingerprint ?? $"{_pipeline.ArchitectureId}:{Path.GetFileName(_filePath)}")
        : $"{_rawWeights?.Fingerprint ?? Path.GetFileName(_filePath)}+lora:{_loraPatch.Fingerprint}";

    /// <inheritdoc />
    public string ArchitectureId => _pipeline.ArchitectureId;

    /// <summary>Loads an embedded JSON resource from <paramref name="assembly"/>.</summary>
    public static string ReadEmbeddedText(Assembly assembly, string resourceName)
    {
        ArgumentNullException.ThrowIfNull(assembly);
        using Stream stream = assembly.GetManifestResourceStream(resourceName)
            ?? throw new FileNotFoundException($"Embedded resource '{resourceName}' not found in '{assembly.GetName().Name}'.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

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
            return new MxDeclarativeDiffusionHandle(
                _gpu, _filePath, _graphDoc, _pipeline, _mapping, _keyMapper, _loraKeyResolver, _extraDimsPopulator, _encryptionKey32,
                _rawWeights!, _convertedWeights, _hostF32, patch, loraPath, strength);
        });
    }

    private IGpuWeightStore EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_rawWeights is not null) return _rawWeights;

        ulong estBytes = _pipeline.EstimatedVramMb * 1024UL * 1024UL;
        bool forceOffload = string.Equals(Environment.GetEnvironmentVariable("MXENGINE_FORCE_CPU_OFFLOAD"), "1", StringComparison.Ordinal);
        GpuVramStatus vram = _gpu.GetVramStatus();
        Func<string, bool>? filter = _keyMapper is not null ? k => _keyMapper(k) is not null : null;

        if (_encryptionKey32 is { Length: 32 })
        {
            _gpu.RequestVramHeadroom(estBytes);
            _rawWeights = _gpu.LoadEncryptedSafeTensors(_filePath, _encryptionKey32, filter);
        }
        else if (forceOffload || (vram.AvailableBytes > 0 && vram.AvailableBytes < estBytes))
        {
            IGpuOffloadableWeightStore offloaded = _gpu.LoadSafeTensorsOffloaded(_filePath, filter);
            if (_pipeline.OffloadPrefixes is not null)
            {
                foreach (string pfx in _pipeline.OffloadPrefixes) offloaded.PrefetchPrefixAsync(pfx);
                offloaded.WaitPrefetchOnComputeStream();
            }
            _rawWeights = offloaded;
        }
        else
        {
            _gpu.RequestVramHeadroom(estBytes);
            _rawWeights = _gpu.LoadSafeTensors(_filePath, filter);
        }

        if (_mapping.EnableDTypeConversion)
        {
            var hostSet = new HashSet<string>(_mapping.HostF32Tensors ?? [], StringComparer.Ordinal);
            foreach (string rawName in _rawWeights.TensorNames)
            {
                string? name = _keyMapper is not null ? _keyMapper(rawName) : rawName;
                if (name is null) continue;
                GpuTensorInfo info = _rawWeights.GetTensorInfo(rawName);
                IGpuBuffer raw = _rawWeights.GetWeight(rawName);

                if (hostSet.Contains(name))
                {
                    _hostF32[name] = ReadAsF32(_gpu, raw, info);
                    continue;
                }

                bool wantBf16 = _mapping.Bf16Contains is not null &&
                    _mapping.Bf16Contains.Any(p => name.Contains(p, StringComparison.Ordinal));
                if (wantBf16)
                {
                    if (info.DType == GpuDType.Bf16) _convertedWeights[name] = raw;
                    else
                    {
                        float[] f32 = ReadAsF32(_gpu, raw, info);
                        ushort[] bf16 = new ushort[f32.Length];
                        for (int i = 0; i < f32.Length; i++) bf16[i] = DiffusionMath.FloatToBf16(f32[i]);
                        IGpuBuffer dBf = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)bf16.Length * 2UL);
                        _gpu.CopyH2D<ushort>(dBf, bf16);
                        _convertedWeights[name] = dBf;
                    }
                }
                else if (_mapping.ConvertOthersToF32)
                {
                    if (info.DType == GpuDType.F32) _convertedWeights[name] = raw;
                    else
                    {
                        float[] f32 = ReadAsF32(_gpu, raw, info);
                        IGpuBuffer dF32 = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)f32.Length * sizeof(float));
                        _gpu.CopyH2D<float>(dF32, f32);
                        _convertedWeights[name] = dF32;
                    }
                }
            }
        }

        return _rawWeights;
    }

    /// <summary>Executes a single denoiser forward step on GPU for debugging and golden numerical alignment.</summary>
    public float[] ForwardStep(ReadOnlySpan<float> latentNchw, int latH, int latW, float sigmaOrT, ConditioningPayload conditioning)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(conditioning);
        EnsureWeights();
        int ctxLen = _pipeline.SeqMultiple > 1
            ? DiffusionMath.PadToMultiple(conditioning.SequenceLength, _pipeline.SeqMultiple)
            : conditioning.SequenceLength;
        CompiledEntry entry = GetOrCompile(latH, latW, ctxLen);

        if (_pipeline.ScheduleKind == "flow_match")
        {
            ushort[] cap = PadCapFeats(conditioning.HiddenStatesBf16, conditioning.SequenceLength, ctxLen, _pipeline.ContextDim);
            entry.SetContext(_gpu, cap);
            entry.ClearControlHint(_gpu);
            int pTokens = DiffusionMath.PadToMultiple((latH / _pipeline.PatchSize) * (latW / _pipeline.PatchSize), _pipeline.SeqMultiple);
            float[] xPatches = DiffusionMath.PatchifyToF32(latentNchw, _pipeline.LatentChannels, latH, latW, _pipeline.PatchSize, pTokens);
            using IGpuBuffer dLatF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)xPatches.Length * sizeof(float));
            _gpu.CopyH2D<float>(dLatF32, xPatches);
            _gpu.SamplerF32ToBf16(dLatF32, entry.DLatIn, xPatches.Length);
            entry.RunFlowStep(_gpu, DiffusionMath.BuildSinusoidalTimestepBf16((1.0f - sigmaOrT) * 1000.0f));
            ushort[] outBf16 = new ushort[xPatches.Length];
            _gpu.CopyD2H<ushort>(outBf16, entry.DLatOut);
            float[] outF32 = new float[outBf16.Length];
            for (int i = 0; i < outBf16.Length; i++) outF32[i] = DiffusionMath.Bf16ToFloat(outBf16[i]);
            return DiffusionMath.UnpatchifyFromF32(outF32, _pipeline.LatentChannels, latH, latW, _pipeline.PatchSize);
        }
        else
        {
            float[] outEps = new float[latentNchw.Length];
            if (IsGraphTimeEmbedding)
            {
                entry.SetGraphTimeInputs(_gpu, (int)MathF.Round(sigmaOrT), conditioning, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                entry.RunDdimStepFromGraphTime(_gpu, latentNchw, conditioning.HiddenStatesBf16, outEps);
            }
            else
            {
                float[] tEmb = ComputeDdimTimeEmbeddingSilu((int)MathF.Round(sigmaOrT));
                entry.RunDdimStep(_gpu, latentNchw, tEmb, conditioning.HiddenStatesBf16, outEps);
            }
            return outEps;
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
        if (options.Denoise is <= 0f or > 1.0001f)
            throw new ArgumentOutOfRangeException(nameof(options), $"Denoise must be in (0, 1], got {options.Denoise}.");
        if (!_pipeline.SupportsBatchGt1 && initialLatent.BatchSize != 1)
            throw new NotSupportedException($"Model '{_pipeline.ArchitectureId}' supports batch_size=1 (got {initialLatent.BatchSize}).");

        // P0-5: Always validate sampler and scheduler names strictly (never silently ignore unknown names).
        string[] allowedSamplers = _pipeline.SupportedSamplers is { Length: > 0 }
            ? _pipeline.SupportedSamplers
            : (_pipeline.ScheduleKind == "flow_match"
                ? [SamplerNames.Euler]
                : ["ddim", SamplerNames.Euler]);
        string sName = string.IsNullOrWhiteSpace(options.SamplerName) ? allowedSamplers[0] : options.SamplerName;
        if (!allowedSamplers.Any(s => s.Equals(sName, StringComparison.OrdinalIgnoreCase)))
            throw new NotSupportedException($"Model '{_pipeline.ArchitectureId}' supports samplers [{string.Join(", ", allowedSamplers)}] (got '{sName}').");

        string[] allowedSchedulers = _pipeline.SupportedSchedulers is { Length: > 0 }
            ? _pipeline.SupportedSchedulers
            : (_pipeline.ScheduleKind == "flow_match"
                ? ["sgm_uniform", SchedulerNames.Simple, "normal"]
                : ["normal", SchedulerNames.Simple, "ddim_uniform"]);
        string sch = string.IsNullOrWhiteSpace(options.Scheduler) ? allowedSchedulers[0] : options.Scheduler;
        if (!allowedSchedulers.Any(s => s.Equals(sch, StringComparison.OrdinalIgnoreCase)))
            throw new NotSupportedException($"Model '{_pipeline.ArchitectureId}' supports schedulers [{string.Join(", ", allowedSchedulers)}] (got '{sch}').");

        if (_pipeline.ScheduleKind == "flow_match" && IsGraphTimeEmbedding)
        {
            throw new NotSupportedException(
                $"Pipeline '{_pipeline.ArchitectureId}' declares time_embed_mode='graph', which is supported only for discrete DDIM/Euler pipelines.");
        }

        return _pipeline.ScheduleKind == "flow_match"
            ? SampleFlowMatch(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken)
            : SampleDdimDiscrete(wrappedModel, positive, negative, initialLatent, seed, steps, cfgScale, options, cancellationToken);
    }

    private LatentPayload SampleFlowMatch(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken ct)
    {
        float shift = options.Shift > 0f ? options.Shift : _pipeline.DefaultShift;
        if (TryGetModifier(wrappedModel, "sampling_shift", out object? shiftObj) && shiftObj is float ms && ms > 0f) shift = ms;

        LatentPayload adapted = AdaptLatentIfNeeded(initialLatent);
        int latH = adapted.Height, latW = adapted.Width;

        (IControlNetHintProvider? cnProvider, LatentPayload? cnLatent, float cnStrength) = ResolveControlNet(wrappedModel, latH, latW, strict: true);
        EnsureWeights();

        float[] sigmas = DiffusionMath.ComputeFlowMatchSigmas(steps, shift);
        int startStep = options.Denoise < 0.9999f
            ? Math.Clamp((int)MathF.Floor((1.0f - options.Denoise) * steps), 0, Math.Max(0, steps - 1))
            : 0;
        int totalActiveSteps = Math.Max(1, steps - startStep);

        float[] xInit = new float[adapted.Data.Length];
        float[] noise = GenerateGaussianNoise(xInit.Length, seed);
        float s0 = sigmas[startStep];
        for (int i = 0; i < xInit.Length; i++) xInit[i] = adapted.Data[i] * (1.0f - s0) + noise[i] * s0;

        int posLen = DiffusionMath.PadToMultiple(positive.SequenceLength, _pipeline.SeqMultiple);
        CompiledEntry posGraph = GetOrCompile(latH, latW, posLen);
        ushort[] posCap = PadCapFeats(positive.HiddenStatesBf16, positive.SequenceLength, posLen, _pipeline.ContextDim);

        ConditioningPayload neg = negative ?? positive;
        bool useCfg = cfgScale > 1.0001f && neg.SequenceLength > 0;
        int negLen = useCfg ? DiffusionMath.PadToMultiple(neg.SequenceLength, _pipeline.SeqMultiple) : 0;
        CompiledEntry? negGraph = useCfg ? GetOrCompile(latH, latW, negLen) : null;
        ushort[]? negCap = useCfg ? PadCapFeats(neg.HiddenStatesBf16, neg.SequenceLength, negLen, _pipeline.ContextDim) : null;
        bool sameGraph = useCfg && ReferenceEquals(posGraph, negGraph);

        int xPadded = DiffusionMath.PadToMultiple((latH / _pipeline.PatchSize) * (latW / _pipeline.PatchSize), _pipeline.SeqMultiple);
        float[] xPatchesF32 = DiffusionMath.PatchifyToF32(xInit, _pipeline.LatentChannels, latH, latW, _pipeline.PatchSize, xPadded);
        int elemCount = xPatchesF32.Length;

        IReadOnlyList<GpuDeviceInfo> availDevices = _gpu.GetAvailableDevices();
        bool useDualGpuCfg = useCfg && availDevices.Count >= 2;
        LastSampleUsedMultiGpuCfg = useDualGpuCfg;

        using IGpuBuffer dLatentF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * sizeof(float));
        using IGpuBuffer? dCondScratch = (sameGraph || useDualGpuCfg) ? _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elemCount * 2UL) : null;

        CompiledEntry? peerNegGraph = null;
        if (useDualGpuCfg)
        {
            EnsurePeerInitialized(availDevices[0].DeviceIndex, availDevices[1].DeviceIndex, withHintEvents: true);
            peerNegGraph = _peerNegHandle!.GetOrCompile(latH, latW, negLen);
            peerNegGraph.SetContext(_peerGpu!, negCap!, xPadded + neg.SequenceLength);
            if (cnProvider is null) peerNegGraph.ClearControlHint(_peerGpu!);
        }

        _gpu.CopyH2D<float>(dLatentF32, xPatchesF32);
        if (!sameGraph)
        {
            posGraph.SetContext(_gpu, posCap, xPadded + positive.SequenceLength);
            negGraph?.SetContext(_gpu, negCap!, xPadded + neg.SequenceLength);
        }
        if (cnProvider is null)
        {
            posGraph.ClearControlHint(_gpu);
            if (negGraph is not null && !sameGraph) negGraph.ClearControlHint(_gpu);
        }

        for (int step = startStep; step < steps; step++)
        {
            ct.ThrowIfCancellationRequested();
            float sigma = sigmas[step];
            float dtSigned = _pipeline.VelocitySign * (sigmas[step + 1] - sigma);
            float tScalar = (_pipeline.TimestepInvert ? (1.0f - sigma) : sigma) * _pipeline.TimestepScale;
            ushort[] tSin = DiffusionMath.BuildSinusoidalTimestepBf16(tScalar, dim: _pipeline.TimeDim > 0 ? _pipeline.TimeDim : 256);

            if (cnProvider is not null && cnLatent is not null && posGraph.DControlHint is not null)
            {
                ulong hintBytes = (ulong)xPadded * (ulong)_pipeline.HiddenDim * 2UL;
                cnProvider.ComputeHintsOnDevice(_gpu, cnLatent, posGraph.DControlHint, xPadded, sigma, cnStrength);
                posGraph.MarkControlHintDirty();
                if (negGraph?.DControlHint is not null && !sameGraph)
                {
                    _gpu.CopyD2D(negGraph.DControlHint, posGraph.DControlHint, hintBytes);
                    negGraph.MarkControlHintDirty();
                }
                if (peerNegGraph?.DControlHint is not null && _peerComm is not null && _peerGpu is not null)
                {
                    _gpu.RecordEvent(_evHintReady!);
                    _peerComm.WaitEvent(1, _evHintReady!);
                    _peerComm.CopyPeerAsync(1, peerNegGraph.DControlHint, 0, posGraph.DControlHint, hintBytes);
                    _peerComm.RecordEvent(1, _evHintCopied!);
                    _peerGpu.WaitEvent(_evHintCopied!);
                    peerNegGraph.MarkControlHintDirty();
                }
            }

            if (sameGraph) posGraph.SetContext(_gpu, posCap, xPadded + positive.SequenceLength);
            _gpu.SamplerF32ToBf16(dLatentF32, posGraph.DLatIn, elemCount);

            if (useDualGpuCfg && _peerComm is not null && peerNegGraph is not null && _peerGpu is not null && dCondScratch is not null)
            {
                _gpu.RecordEvent(_evLatReady!);
                _peerComm.WaitEvent(1, _evLatReady!);
                _peerComm.CopyPeerAsync(1, peerNegGraph.DLatIn, 0, posGraph.DLatIn, (ulong)elemCount * 2UL);
                _peerComm.RecordEvent(1, _evLatCopied!);
                _peerGpu.WaitEvent(_evLatCopied!);

                Task posTask = Task.Run(() => posGraph.RunFlowStep(_gpu, tSin), ct);
                Task negTask = Task.Run(() => peerNegGraph.RunFlowStep(_peerGpu, tSin), ct);
                Task.WaitAll([posTask, negTask], ct);

                _peerGpu.RecordEvent(_evNegDone!);
                _peerComm.WaitEvent(0, _evNegDone!);
                _peerComm.CopyPeerAsync(0, dCondScratch, 1, peerNegGraph.DLatOut, (ulong)elemCount * 2UL);
                _peerComm.RecordEvent(0, _evGatherDone!);
                _gpu.WaitEvent(_evGatherDone!);

                _gpu.SamplerEulerStep(dLatentF32, posGraph.DLatOut, dCondScratch, cfgScale, dtSigned, elemCount);
            }
            else if (useCfg && negGraph is not null)
            {
                posGraph.RunFlowStep(_gpu, tSin);
                IGpuBuffer condOut = posGraph.DLatOut;
                if (sameGraph && dCondScratch is not null)
                {
                    _gpu.CopyD2D(dCondScratch, posGraph.DLatOut, (ulong)elemCount * 2UL);
                    condOut = dCondScratch;
                    negGraph.SetContext(_gpu, negCap!, xPadded + neg.SequenceLength);
                }
                _gpu.SamplerF32ToBf16(dLatentF32, negGraph.DLatIn, elemCount);
                negGraph.RunFlowStep(_gpu, tSin);
                _gpu.SamplerEulerStep(dLatentF32, condOut, negGraph.DLatOut, cfgScale, dtSigned, elemCount);
            }
            else
            {
                posGraph.RunFlowStep(_gpu, tSin);
                _gpu.SamplerEulerStep(dLatentF32, posGraph.DLatOut, null, 1.0f, dtSigned, elemCount);
            }
            options.OnStepProgress?.Invoke(step - startStep + 1, totalActiveSteps);
        }

        float[] finalPatches = new float[elemCount];
        _gpu.CopyD2H<float>(finalPatches, dLatentF32);
        return adapted with { Data = DiffusionMath.UnpatchifyFromF32(finalPatches, _pipeline.LatentChannels, latH, latW, _pipeline.PatchSize) };
    }

    private LatentPayload SampleDdimDiscrete(
        IModelHandle wrappedModel, ConditioningPayload positive, ConditioningPayload? negative,
        LatentPayload initialLatent, long seed, int steps, float cfgScale, SamplerOptions options, CancellationToken ct)
    {
        if (initialLatent.Format.Channels != _pipeline.LatentChannels)
            throw new ArgumentException($"Model '{_pipeline.ArchitectureId}' expects {_pipeline.LatentChannels}-channel latents, got {initialLatent.Format.Channels}.", nameof(initialLatent));
        if ((initialLatent.Height % 8) != 0 || (initialLatent.Width % 8) != 0)
            throw new ArgumentException("Latent height and width must be multiples of 8.", nameof(initialLatent));

        EnsureWeights();
        int batchSize = Math.Max(1, initialLatent.BatchSize);
        int latH = initialLatent.Height, latW = initialLatent.Width;

        // P0-5: Reject fake ControlNet latent perturbation — discrete UNet ControlNet requires explicit GPU residual injection points!
        (IControlNetHintProvider? cnProvider, _, float cnStrength) = ResolveControlNet(wrappedModel, latH, latW, strict: false);
        if (cnProvider is not null && MathF.Abs(cnStrength) > 1e-6f && string.IsNullOrWhiteSpace(_pipeline.GpuControlHintBuffer))
        {
            throw new NotSupportedException(
                $"ControlNet residual injection is not supported on discrete UNet pipeline '{_pipeline.ArchitectureId}' " +
                "because the graph does not declare explicit ControlNet residual injection buffers (P0-5).");
        }

        bool useCfg = MathF.Abs(cfgScale - 1.0f) > 1e-4f && negative is not null;
        // P0-4: Align unequal positive/negative prompt sequence lengths using empty-prompt chunk padding (never zero-pad or overflow!)
        (ushort[] posCtx, ushort[] negCtx, int ctxLen) = AlignConditioningPair(positive, useCfg ? negative : null, _pipeline.ContextDim);

        CompiledEntry pipe = GetOrCompile(latH, latW, ctxLen);
        bool graphTime = IsGraphTimeEmbedding;

        double[] alphasCumprod = BuildScaledLinearAlphasCumprod(_pipeline.BetaStart, _pipeline.BetaEnd);
        int[] timesteps = BuildUniformTimesteps(steps, options.Denoise);

        IReadOnlyList<GpuDeviceInfo> devices = _gpu.GetAvailableDevices();
        bool simMultiGpu = string.Equals(Environment.GetEnvironmentVariable("MXENGINE_TEST_MULTIGPU_SIM"), "1", StringComparison.Ordinal);
        bool useDualGpuCfg = useCfg && (devices.Count >= 2 || simMultiGpu);
        LastSampleUsedMultiGpuCfg = useDualGpuCfg;

        int latElems = _pipeline.LatentChannels * latH * latW;
        ulong latBytes = (ulong)latElems * sizeof(float);
        ulong ctxBytes = (ulong)posCtx.Length * sizeof(ushort);

        // P3-1: Keep latent, contexts, CFG blend, and unified DDIM(eta=0)/Euler step 100% resident on GPU!
        // Upload posCtx / negCtx ONCE before the loop instead of every step; zero per-step latent H2D/D2H!
        using IGpuBuffer dX = _gpu.Alloc(GpuMemoryPool.Activation, latBytes);
        using IGpuBuffer dPosCtx = _gpu.Alloc(GpuMemoryPool.Activation, ctxBytes);
        using IGpuBuffer? dNegCtx = useCfg ? _gpu.Alloc(GpuMemoryPool.Activation, ctxBytes) : null;
        using IGpuBuffer? dEpsCond = useCfg ? _gpu.Alloc(GpuMemoryPool.Activation, latBytes) : null;
        using IGpuBuffer? dEpsBlend = useCfg ? _gpu.Alloc(GpuMemoryPool.Activation, latBytes) : null;
        using IGpuBuffer? dGpu0Uncond = useDualGpuCfg ? _gpu.Alloc(GpuMemoryPool.Activation, latBytes) : null;

        _gpu.CopyH2D<ushort>(dPosCtx, posCtx);
        if (useCfg && dNegCtx is not null) _gpu.CopyH2D<ushort>(dNegCtx, negCtx);
        if (!useCfg) _gpu.CopyD2D(pipe.DContext, dPosCtx, ctxBytes);

        CompiledEntry? peerPipe = null;
        IGpuBuffer? dPeerOut = null;

        if (useDualGpuCfg)
        {
            if (devices.Count >= 2)
            {
                EnsurePeerInitialized(devices[0].DeviceIndex, devices[1].DeviceIndex, withHintEvents: false);
                peerPipe = _peerNegHandle!.GetOrCompile(latH, latW, ctxLen);
                _peerGpu!.CopyH2D<ushort>(peerPipe.DContext, negCtx);
                dPeerOut = peerPipe.DLatOut;
            }
            else
            {
                if (_peerComm is null)
                {
                    _peerComm = _gpu.CreateCommGroup([_gpu.DeviceIndex]);
                    _evNegDone = _gpu.CreateEvent();
                    _evGatherDone = _gpu.CreateEvent();
                }
                dPeerOut = pipe.DLatOut;
            }
        }

        float[] allOutputs = new float[batchSize * latElems];
        float[] xHost = new float[latElems];

        for (int b = 0; b < batchSize; b++)
        {
            // P0-7: Collision-free 64-bit Philox RNG keyed by (seed, batchIndex)
            PhiloxRng.FillGaussianNoise(xHost, seed, (ulong)b);
            if (options.Denoise < 0.9999f && initialLatent.Data.Length >= (b + 1) * latElems)
            {
                double aStart = alphasCumprod[timesteps[0]];
                float sSig = (float)Math.Sqrt(aStart), sNoi = (float)Math.Sqrt(1.0 - aStart);
                int srcOff = b * latElems;
                for (int i = 0; i < latElems; i++) xHost[i] = sSig * initialLatent.Data[srcOff + i] + sNoi * xHost[i];
            }

            // Upload initial noisy latent ONCE per batch item (P3-1)
            _gpu.CopyH2D<float>(dX, xHost);

            for (int s = 0; s < timesteps.Length; s++)
            {
                ct.ThrowIfCancellationRequested();
                int t = timesteps[s];
                int tPrev = (s + 1 < timesteps.Length) ? timesteps[s + 1] : -1;
                float[]? timeEmbSilu = graphTime ? null : ComputeDdimTimeEmbeddingSilu(t);

                IGpuBuffer dEpsStep;
                if (useDualGpuCfg && _peerComm is not null && dGpu0Uncond is not null && dPeerOut is not null && dEpsBlend is not null)
                {
                    if (peerPipe is not null && _peerGpu is not null)
                    {
                        _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                        _gpu.CopyD2D(pipe.DContext, dPosCtx, ctxBytes);
                        if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, positive, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                        else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);

                        // Peer GPU receives current latent via P2P copy, reusing pooled GPU0 (_evGatherDone) and GPU1 (_evNegDone) events
                        _gpu.RecordEvent(_evGatherDone!);
                        _peerComm.WaitEvent(1, _evGatherDone!);
                        _peerComm.CopyPeerAsync(1, peerPipe.DLatIn, 0, pipe.DLatIn, latBytes);
                        _peerComm.RecordEvent(1, _evNegDone!);
                        _peerGpu.WaitEvent(_evNegDone!);
                        if (graphTime) peerPipe.SetGraphTimeInputs(_peerGpu, t, negative!, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                        else _peerGpu.CopyH2D<float>(peerPipe.DTimeEmb!, timeEmbSilu!);

                        Task posTask = Task.Run(() => pipe.RunOnDevice(), ct);
                        Task negTask = Task.Run(() => peerPipe.RunOnDevice(), ct);
                        Task.WaitAll([posTask, negTask], ct);

                        _peerGpu.RecordEvent(_evNegDone!);
                        _peerComm.WaitEvent(0, _evNegDone!);
                        _peerComm.CopyPeerAsync(0, dGpu0Uncond, 1, dPeerOut, latBytes);
                        _peerComm.RecordEvent(0, _evGatherDone!);
                        _gpu.WaitEvent(_evGatherDone!);

                        // CFG on GPU: eps = (1 - cfg) * epsUncond + cfg * epsCond
                        _gpu.SamplerLinearCombineF32(dEpsBlend, dGpu0Uncond, 1.0f - cfgScale, pipe.DLatOut, cfgScale, null, 0.0f, latElems);
                    }
                    else
                    {
                        // Single-GPU simulated multi-GPU comm path
                        _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                        _gpu.CopyD2D(pipe.DContext, dPosCtx, ctxBytes);
                        if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, positive, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                        else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);
                        pipe.RunOnDevice();
                        _gpu.CopyD2D(dEpsCond!, pipe.DLatOut, latBytes);

                        _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                        _gpu.CopyD2D(pipe.DContext, dNegCtx!, ctxBytes);
                        if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, negative!, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                        else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);
                        pipe.RunOnDevice();
                        _gpu.RecordEvent(_evNegDone!);
                        _peerComm.WaitEvent(0, _evNegDone!);
                        _peerComm.CopyPeerAsync(0, dGpu0Uncond, 0, dPeerOut, latBytes);
                        _peerComm.RecordEvent(0, _evGatherDone!);
                        _gpu.WaitEvent(_evGatherDone!);

                        _gpu.SamplerLinearCombineF32(dEpsBlend, dGpu0Uncond, 1.0f - cfgScale, dEpsCond!, cfgScale, null, 0.0f, latElems);
                    }
                    dEpsStep = dEpsBlend;
                }
                else if (useCfg && dNegCtx is not null && dEpsCond is not null && dEpsBlend is not null)
                {
                    _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                    _gpu.CopyD2D(pipe.DContext, dPosCtx, ctxBytes);
                    if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, positive, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                    else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);
                    pipe.RunOnDevice();
                    _gpu.CopyD2D(dEpsCond, pipe.DLatOut, latBytes);

                    _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                    _gpu.CopyD2D(pipe.DContext, dNegCtx, ctxBytes);
                    if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, negative!, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                    else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);
                    pipe.RunOnDevice();

                    // CFG on GPU: eps = (1 - cfg) * epsUncond + cfg * epsCond
                    _gpu.SamplerLinearCombineF32(dEpsBlend, pipe.DLatOut, 1.0f - cfgScale, dEpsCond, cfgScale, null, 0.0f, latElems);
                    dEpsStep = dEpsBlend;
                }
                else
                {
                    _gpu.CopyD2D(pipe.DLatIn, dX, latBytes);
                    if (graphTime) pipe.SetGraphTimeInputs(_gpu, t, positive, _pipeline.PooledEmbedsKey, _pipeline.TimeIdsKey);
                    else _gpu.CopyH2D<float>(pipe.DTimeEmb!, timeEmbSilu!);
                    pipe.RunOnDevice();
                    dEpsStep = pipe.DLatOut;
                }

                // P0-5 + P3-1: Unified exact DDIM(eta=0) / Euler-discrete GPU step:
                //   pred_x0 = (x - sqrt(1 - a_t) * eps) / sqrt(a_t)
                //   x_next  = sqrt(a_prev) * pred_x0 + sqrt(1 - a_prev) * eps
                //           = sqrt(a_prev / a_t) * x + (sqrt(1 - a_prev) - sqrt(a_prev / a_t) * sqrt(1 - a_t)) * eps
                double alphaT = alphasCumprod[t];
                double alphaPrev = tPrev >= 0 ? alphasCumprod[tPrev] : 1.0;
                double ratioSqrt = Math.Sqrt(alphaPrev / alphaT);
                float coeffX = (float)ratioSqrt;
                float coeffEps = (float)(Math.Sqrt(1.0 - alphaPrev) - ratioSqrt * Math.Sqrt(1.0 - alphaT));
                _gpu.SamplerLinearCombineF32(dX, dX, coeffX, dEpsStep, coeffEps, null, 0.0f, latElems);

                if (b == 0) options.OnStepProgress?.Invoke(s + 1, timesteps.Length);
            }

            // Download final denoised latent ONCE per batch item (P3-1)
            _gpu.CopyD2H<float>(xHost, dX);
            Array.Copy(xHost, 0, allOutputs, b * latElems, latElems);
        }

        var fmt = new LatentFormatInfo(_pipeline.LatentFamily, _pipeline.LatentChannels, _pipeline.SpatialDownsample, false, _pipeline.LatentScale, _pipeline.LatentShift);
        return new LatentPayload(fmt, batchSize, latH, latW, allOutputs);
    }

    /// <summary>
    /// Pads the shorter conditioning sequence to match the longer sequence using real empty-prompt CLIP chunks
    /// (from <c>Metadata["empty_chunk_bf16"]</c>, or repeating the trailing chunk/token — NEVER zero-vector padding)
    /// so positive and negative conditioning always share an exact matching sequence length (P0-4).
    /// </summary>
    public static (ushort[] Positive, ushort[] Negative, int SequenceLength) AlignConditioningPair(
        ConditioningPayload positive, ConditioningPayload? negative, int contextDim)
    {
        ArgumentNullException.ThrowIfNull(positive);
        if (negative is null)
        {
            return (positive.HiddenStatesBf16, positive.HiddenStatesBf16, positive.SequenceLength);
        }
        int posSeq = positive.SequenceLength;
        int negSeq = negative.SequenceLength;
        int maxSeq = Math.Max(posSeq, negSeq);
        if (posSeq == negSeq)
        {
            return (positive.HiddenStatesBf16, negative.HiddenStatesBf16, maxSeq);
        }

        ushort[]? emptyChunk = TryGetEmptyChunk(negative) ?? TryGetEmptyChunk(positive);
        ushort[] posAligned = posSeq < maxSeq ? PadConditioningToLength(positive, maxSeq, contextDim, emptyChunk) : positive.HiddenStatesBf16;
        ushort[] negAligned = negSeq < maxSeq ? PadConditioningToLength(negative, maxSeq, contextDim, emptyChunk) : negative.HiddenStatesBf16;
        return (posAligned, negAligned, maxSeq);
    }

    private static ushort[]? TryGetEmptyChunk(ConditioningPayload cond) =>
        cond.Metadata is not null && cond.Metadata.TryGetValue("empty_chunk_bf16", out object? obj) && obj is ushort[] arr && arr.Length > 0
            ? arr
            : null;

    private static ushort[] PadConditioningToLength(ConditioningPayload src, int targetSeq, int contextDim, ushort[]? emptyChunk)
    {
        int dim = src.HiddenDim > 0 ? src.HiddenDim : contextDim;
        ushort[] dst = new ushort[targetSeq * dim];
        int copyTokens = Math.Min(src.SequenceLength, targetSeq);
        Array.Copy(src.HiddenStatesBf16, 0, dst, 0, copyTokens * dim);

        int remaining = targetSeq - copyTokens;
        int dstToken = copyTokens;
        if (emptyChunk is not null && (emptyChunk.Length % dim) == 0 && emptyChunk.Length >= dim)
        {
            int chunkTokens = emptyChunk.Length / dim;
            while (remaining > 0)
            {
                int take = Math.Min(remaining, chunkTokens);
                Array.Copy(emptyChunk, 0, dst, dstToken * dim, take * dim);
                dstToken += take;
                remaining -= take;
            }
        }
        else if (src.SequenceLength > 0)
        {
            // Fallback when encoder did not attach an explicit empty_chunk_bf16: repeat the trailing chunk/EOS embedding (never zeros!)
            int lastRowOff = (src.SequenceLength - 1) * dim;
            while (remaining > 0)
            {
                Array.Copy(src.HiddenStatesBf16, lastRowOff, dst, dstToken * dim, dim);
                dstToken++;
                remaining--;
            }
        }
        return dst;
    }

    private void EnsurePeerInitialized(int primaryDev, int peerDev, bool withHintEvents)
    {
        if (_peerGpu is null || _peerDeviceIndex != peerDev)
        {
            DisposePeerResources();
            _peerGpu = _gpu.CreateForDevice(peerDev);
            _peerDeviceIndex = peerDev;
            _peerComm = _gpu.CreateCommGroup([primaryDev, peerDev]);
            _evNegDone = _peerGpu.CreateEvent();
            _evGatherDone = _gpu.CreateEvent();
            if (withHintEvents)
            {
                _evLatReady = _gpu.CreateEvent();
                _evLatCopied = _peerGpu.CreateEvent();
                _evHintReady = _gpu.CreateEvent();
                _evHintCopied = _peerGpu.CreateEvent();
            }
        }
        string desiredLoraKey = _loraPath is not null ? $"{Path.GetFullPath(_loraPath)}|{_loraStrength:R}" : string.Empty;
        if (_peerNegHandle is null || !string.Equals(_peerNegLoraKey, desiredLoraKey, StringComparison.Ordinal))
        {
            _peerNegHandle?.Dispose();
            var peerBase = new MxDeclarativeDiffusionHandle(
                _peerGpu, _filePath, _graphDoc, _pipeline, _mapping, _keyMapper, _loraKeyResolver, _extraDimsPopulator, _encryptionKey32);
            _peerNegHandle = _loraPath is not null
                ? (MxDeclarativeDiffusionHandle)peerBase.ApplyLora(_loraPath, _loraStrength)
                : peerBase;
            _peerNegLoraKey = desiredLoraKey;
        }
        _peerNegHandle.EnsureWeights();
    }

    private CompiledEntry GetOrCompile(int latH, int latW, int ctxLen) =>
        _graphCache.GetOrAdd((latH, latW, ctxLen), k => CompileGraph(k.H, k.W, k.CtxLen));

    private CompiledEntry CompileGraph(int latH, int latW, int ctxLen)
    {
        int hTok = latH / Math.Max(1, _pipeline.PatchSize);
        int wTok = latW / Math.Max(1, _pipeline.PatchSize);
        int xLen = DiffusionMath.PadToMultiple(hTok * wTok, _pipeline.SeqMultiple);
        int totalLen = xLen + ctxLen;
        int h1 = latH / 2, w1 = latW / 2, h2 = h1 / 2, w2 = w1 / 2, h3 = h2 / 2, w3 = w2 / 2;

        var dims = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["h0"] = latH, ["w0"] = latW, ["hw0"] = latH * latW,
            ["h1"] = h1, ["w1"] = w1, ["hw1"] = h1 * w1,
            ["h2"] = h2, ["w2"] = w2, ["hw2"] = h2 * w2,
            ["h3"] = h3, ["w3"] = w3, ["hw3"] = h3 * w3,
            ["ctx_len"] = ctxLen, ["cap_len"] = ctxLen,
            ["x_len"] = xLen, ["total_len"] = totalLen,
            ["lora_max_rank"] = Math.Max(1, _loraPatch?.MaxRank ?? 1),
        };
        _extraDimsPopulator?.Invoke(dims, latH, latW, ctxLen, _rawWeights, _loraPatch);

        IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            _gpu, _graphDoc,
            weights: _rawWeights,
            weightOverrides: _convertedWeights.Count > 0 ? _convertedWeights : null,
            symbolicDimOverrides: dims,
            enableCudaGraph: true,
            loraPatch: _loraPatch,
            loraKeyResolver: _loraKeyResolver);

        // Pre-populate 3D RoPE tables when configured
        if (_pipeline.RopeAxes is { Length: 3 } axes)
        {
            if (string.Equals(_pipeline.RopeLayout, "mrope_img_txt_neox", StringComparison.OrdinalIgnoreCase) &&
                !string.IsNullOrWhiteSpace(_pipeline.Buffers.RopeUni))
            {
                float[] uniRope = Build3DMRopeNeoX(hTok, wTok, ctxLen, axes, _pipeline.RopeTheta);
                _gpu.CopyH2D<float>(compiled.GetBuffer(_pipeline.Buffers.RopeUni!), uniRope);
            }
            else if (!string.IsNullOrWhiteSpace(_pipeline.Buffers.RopeX) &&
                     !string.IsNullOrWhiteSpace(_pipeline.Buffers.RopeCap) &&
                     !string.IsNullOrWhiteSpace(_pipeline.Buffers.RopeUni))
            {
                int headDim = axes[0] + axes[1] + axes[2];
                int[] capT = new int[ctxLen], capH = new int[ctxLen], capW = new int[ctxLen];
                for (int i = 0; i < ctxLen; i++) capT[i] = i + 1;
                int[] xT = new int[xLen], xH = new int[xLen], xW = new int[xLen];
                for (int ht = 0; ht < hTok; ht++)
                    for (int wt = 0; wt < wTok; wt++)
                    {
                        int idx = ht * wTok + wt;
                        xT[idx] = ctxLen + 1; xH[idx] = ht; xW[idx] = wt;
                    }
                float[] xRope = DiffusionMath.Build3DRopeInterleavedCosSin(xT, xH, xW, axes, _pipeline.RopeTheta);
                float[] capRope = DiffusionMath.Build3DRopeInterleavedCosSin(capT, capH, capW, axes, _pipeline.RopeTheta);
                float[] uniRope = new float[totalLen * headDim];
                Array.Copy(xRope, 0, uniRope, 0, xRope.Length);
                Array.Copy(capRope, 0, uniRope, xRope.Length, capRope.Length);
                _gpu.CopyH2D<float>(compiled.GetBuffer(_pipeline.Buffers.RopeX!), xRope);
                _gpu.CopyH2D<float>(compiled.GetBuffer(_pipeline.Buffers.RopeCap!), capRope);
                _gpu.CopyH2D<float>(compiled.GetBuffer(_pipeline.Buffers.RopeUni!), uniRope);
            }
        }

        IGpuBuffer? dHint = !string.IsNullOrWhiteSpace(_pipeline.GpuControlHintBuffer)
            ? compiled.GetBuffer(_pipeline.GpuControlHintBuffer!)
            : null;
        IGpuBuffer? dValidSeqLen = !string.IsNullOrWhiteSpace(_pipeline.Buffers.ValidSeqLen)
            ? compiled.GetBuffer(_pipeline.Buffers.ValidSeqLen!)
            : null;
        if (dValidSeqLen is not null) _gpu.CopyH2D<int>(dValidSeqLen, [totalLen]);

        bool graphTime = IsGraphTimeEmbedding;
        IGpuBuffer? dTimeEmb = graphTime ? null : compiled.GetBuffer(_pipeline.Buffers.TimeEmb);
        IGpuBuffer? dTimeStep = null, dTimeIds = null, dPooledEmbeds = null;
        if (graphTime)
        {
            dTimeStep = RequireExternalBuffer(compiled, _pipeline.Buffers.TimeStep, "buffers.time_step");
            // ADM time_ids / pooled_embeds inputs are optional: pure class-conditional UNets (e.g. SD 1.5)
            // run in-graph time embedding with only the scalar time_step input.
            dTimeIds = TryRequireOptionalExternalBuffer(compiled, _pipeline.Buffers.TimeIds, "buffers.time_ids");
            dPooledEmbeds = TryRequireOptionalExternalBuffer(compiled, _pipeline.Buffers.PooledEmbeds, "buffers.pooled_embeds");
            if (dTimeIds is not null)
            {
                // Default SDXL added-time-ids: [original_height, original_width, crop_top, crop_left, target_height, target_width].
                int imgH = latH * Math.Max(1, _pipeline.SpatialDownsample);
                int imgW = latW * Math.Max(1, _pipeline.SpatialDownsample);
                int idsElems = checked((int)(dTimeIds.SizeBytes / sizeof(float)));
                float[] tids = new float[idsElems];
                if (idsElems >= 6)
                {
                    tids[0] = imgH; tids[1] = imgW;
                    tids[2] = 0f; tids[3] = 0f;
                    tids[4] = imgH; tids[5] = imgW;
                }
                _gpu.CopyH2D<float>(dTimeIds, tids);
            }
        }

        return new CompiledEntry(
            compiled,
            compiled.GetBuffer(_pipeline.Buffers.LatentIn),
            compiled.GetBuffer(_pipeline.Buffers.LatentOut),
            compiled.GetBuffer(_pipeline.Buffers.Context),
            dTimeEmb,
            dHint,
            dValidSeqLen,
            dTimeStep,
            dTimeIds,
            dPooledEmbeds);
    }

    private static IGpuBuffer RequireExternalBuffer(IGpuCompiledMxGraph compiled, string? bufferName, string configPath)
    {
        if (string.IsNullOrWhiteSpace(bufferName))
        {
            throw new InvalidDataException($"Pipeline declares time_embed_mode='graph' but {configPath} is not configured.");
        }
        try
        {
            return compiled.GetBuffer(bufferName!);
        }
        catch (Exception ex) when (ex is KeyNotFoundException or InvalidOperationException)
        {
            throw new InvalidDataException(
                $"Pipeline declares time_embed_mode='graph' but graph buffer '{bufferName}' ({configPath}) is not an external input buffer.", ex);
        }
    }

    private static IGpuBuffer? TryRequireOptionalExternalBuffer(IGpuCompiledMxGraph compiled, string? bufferName, string configPath)
    {
        if (string.IsNullOrWhiteSpace(bufferName)) return null;
        return RequireExternalBuffer(compiled, bufferName, configPath);
    }

    /// <summary>Builds a 3D NeoX mRoPE table <c>[sin(0..half-1), cos(0..half-1)]</c> for <c>[img(hTok*wTok), txt(txtLen)]</c> tokens.</summary>
    public static float[] Build3DMRopeNeoX(int hTok, int wTok, int txtLen, int[] axes, double theta)
    {
        int headDim = axes[0] + axes[1] + axes[2];
        int half = headDim / 2;
        int halfT = axes[0] / 2, halfH = axes[1] / 2, halfW = axes[2] / 2;
        double[] invT = new double[halfT], invH = new double[halfH], invW = new double[halfW];
        for (int i = 0; i < halfT; i++) invT[i] = 1.0 / Math.Pow(theta, (2.0 * i) / axes[0]);
        for (int i = 0; i < halfH; i++) invH[i] = 1.0 / Math.Pow(theta, (2.0 * i) / axes[1]);
        for (int i = 0; i < halfW; i++) invW[i] = 1.0 / Math.Pow(theta, (2.0 * i) / axes[2]);

        int imgSeq = hTok * wTok;
        float[] table = new float[(imgSeq + txtLen) * headDim];
        int hCenter = hTok / 2, wCenter = wTok / 2;
        for (int y = 0; y < hTok; y++)
        {
            double py = y - hCenter;
            for (int x = 0; x < wTok; x++)
            {
                double px = x - wCenter;
                int row = (y * wTok + x) * headDim;
                for (int i = 0; i < halfT; i++) { table[row + i] = 0f; table[row + half + i] = 1f; }
                for (int i = 0; i < halfH; i++) { double a = py * invH[i]; table[row + halfT + i] = (float)Math.Sin(a); table[row + half + halfT + i] = (float)Math.Cos(a); }
                for (int i = 0; i < halfW; i++) { double a = px * invW[i]; table[row + halfT + halfH + i] = (float)Math.Sin(a); table[row + half + halfT + halfH + i] = (float)Math.Cos(a); }
            }
        }
        int txtStart = Math.Max(hTok - hCenter, wTok - wCenter) + 1;
        for (int t = 0; t < txtLen; t++)
        {
            double p = txtStart + t;
            int row = (imgSeq + t) * headDim;
            for (int i = 0; i < halfT; i++) { double a = p * invT[i]; table[row + i] = (float)Math.Sin(a); table[row + half + i] = (float)Math.Cos(a); }
            for (int i = 0; i < halfH; i++) { double a = p * invH[i]; table[row + halfT + i] = (float)Math.Sin(a); table[row + half + halfT + i] = (float)Math.Cos(a); }
            for (int i = 0; i < halfW; i++) { double a = p * invW[i]; table[row + halfT + halfH + i] = (float)Math.Sin(a); table[row + half + halfT + halfH + i] = (float)Math.Cos(a); }
        }
        return table;
    }

    private float[] ComputeDdimTimeEmbeddingSilu(int timestep)
    {
        int half = _pipeline.TimeDim / 2;
        float[] sinEmb = new float[_pipeline.TimeDim];
        double logMax = Math.Log(10000.0);
        for (int i = 0; i < half; i++)
        {
            double angle = timestep * Math.Exp(-logMax * i / half);
            sinEmb[i] = (float)Math.Cos(angle);
            sinEmb[half + i] = (float)Math.Sin(angle);
        }
        float[] w1 = _hostF32["time_embedding.linear_1.weight"], b1 = _hostF32["time_embedding.linear_1.bias"];
        float[] w2 = _hostF32["time_embedding.linear_2.weight"], b2 = _hostF32["time_embedding.linear_2.bias"];
        float[] h1 = new float[_pipeline.TimeEmbDim];
        for (int o = 0; o < _pipeline.TimeEmbDim; o++)
        {
            float acc = b1[o];
            int row = o * _pipeline.TimeDim;
            for (int k = 0; k < _pipeline.TimeDim; k++) acc += w1[row + k] * sinEmb[k];
            h1[o] = acc / (1.0f + MathF.Exp(-acc));
        }
        float[] h2 = new float[_pipeline.TimeEmbDim];
        for (int o = 0; o < _pipeline.TimeEmbDim; o++)
        {
            float acc = b2[o];
            int row = o * _pipeline.TimeEmbDim;
            for (int k = 0; k < _pipeline.TimeEmbDim; k++) acc += w2[row + k] * h1[k];
            h2[o] = acc;
        }
        for (int o = 0; o < _pipeline.TimeEmbDim; o++)
        {
            h2[o] = h2[o] / (1.0f + MathF.Exp(-h2[o]));
        }
        return h2;
    }

    private LatentPayload AdaptLatentIfNeeded(LatentPayload latent)
    {
        if (latent.Format.Channels == _pipeline.LatentChannels) return latent;
        if (_pipeline.AutoAdapt4ChLatent && latent.Format.Channels == 4)
        {
            var fmt = new LatentFormatInfo(_pipeline.LatentFamily, _pipeline.LatentChannels, _pipeline.SpatialDownsample, false, _pipeline.LatentScale, _pipeline.LatentShift);
            return new LatentPayload(fmt, latent.BatchSize, latent.Height, latent.Width, new float[latent.BatchSize * _pipeline.LatentChannels * latent.Height * latent.Width]);
        }
        throw new InvalidOperationException($"Model '{_pipeline.ArchitectureId}' expects {_pipeline.LatentChannels}-channel latents, got {latent.Format.Channels}.");
    }

    private (IControlNetHintProvider? Provider, LatentPayload? Latent, float Strength) ResolveControlNet(IModelHandle wrappedModel, int latH, int latW, bool strict)
    {
        if (!TryGetModifier(wrappedModel, "controlnet_hint_provider", out object? rawProv) || rawProv is not IControlNetHintProvider prov)
            return (null, null, 0f);
        float strength = TryGetModifier(wrappedModel, "controlnet_strength", out object? sObj) && sObj is float sf ? sf : 1.0f;
        if (MathF.Abs(strength) <= 1e-6f) return (null, null, 0f);
        if (!TryGetModifier(wrappedModel, "control_image", out object? imgObj) || imgObj is not ImagePayload ctrlImg)
            return strict ? throw new InvalidOperationException("ControlNet is attached with non-zero strength but 'control_image' is missing.") : (null, null, 0f);
        if (!TryGetModifier(wrappedModel, "control_vae", out object? vaeObj) || vaeObj is not IVaeHandle ctrlVae)
            return strict ? throw new InvalidOperationException("ControlNet is attached with non-zero strength but 'control_vae' is missing.") : (null, null, 0f);
        int targetH = latH * _pipeline.SpatialDownsample, targetW = latW * _pipeline.SpatialDownsample;
        ImagePayload aligned = (ctrlImg.Height == targetH && ctrlImg.Width == targetW) ? ctrlImg : ResizeImageBilinear(ctrlImg, targetH, targetW);
        return (prov, ctrlVae.Encode(aligned), strength);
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

    private static ushort[] PadCapFeats(ReadOnlySpan<ushort> cap, int oriLen, int paddedLen, int capDim)
    {
        ushort[] dst = new ushort[paddedLen * capDim];
        cap.Slice(0, oriLen * capDim).CopyTo(dst);
        if (oriLen > 0 && paddedLen > oriLen)
        {
            ReadOnlySpan<ushort> last = cap.Slice((oriLen - 1) * capDim, capDim);
            for (int i = oriLen; i < paddedLen; i++) last.CopyTo(dst.AsSpan(i * capDim, capDim));
        }
        return dst;
    }

    private static float[] ReadAsF32(IGpuComputeService gpu, IGpuBuffer raw, GpuTensorInfo info)
    {
        if (info.DType == GpuDType.F32) { float[] arr = new float[checked((int)(info.ByteLength / 4))]; gpu.CopyD2H<float>(arr, raw); return arr; }
        if (info.DType == GpuDType.F16) { int n = checked((int)(info.ByteLength / 2)); Half[] h = new Half[n]; gpu.CopyD2H<Half>(h, raw); float[] f = new float[n]; for (int i = 0; i < n; i++) f[i] = (float)h[i]; return f; }
        if (info.DType == GpuDType.Bf16) { int n = checked((int)(info.ByteLength / 2)); ushort[] b = new ushort[n]; gpu.CopyD2H<ushort>(b, raw); float[] f = new float[n]; for (int i = 0; i < n; i++) f[i] = DiffusionMath.Bf16ToFloat(b[i]); return f; }
        throw new NotSupportedException($"Unsupported weight dtype: {info.DType}.");
    }

    private static double[] BuildScaledLinearAlphasCumprod(double betaStart, double betaEnd)
    {
        const int numTrain = 1000;
        double sqrtStart = Math.Sqrt(betaStart), sqrtEnd = Math.Sqrt(betaEnd), prod = 1.0;
        double[] alphas = new double[numTrain];
        for (int i = 0; i < numTrain; i++)
        {
            double s = sqrtStart + (sqrtEnd - sqrtStart) * i / (numTrain - 1);
            prod *= (1.0 - s * s);
            alphas[i] = prod;
        }
        return alphas;
    }

    private static int[] BuildUniformTimesteps(int steps, float denoise)
    {
        int active = Math.Clamp((int)MathF.Round(steps * Math.Clamp(denoise, 0.01f, 1.0f)), 1, steps);
        int ratio = Math.Max(1, 1000 / steps);
        int[] ts = new int[active];
        for (int i = 0; i < active; i++) ts[i] = Math.Clamp((active - 1 - i) * ratio + 1, 0, 999);
        return ts;
    }

    private static float[] GenerateGaussianNoise(int count, long seed, ulong batchIndex = 0) =>
        PhiloxRng.GenerateGaussianNoise(count, seed, batchIndex);

    private static ImagePayload ResizeImageBilinear(ImagePayload src, int targetH, int targetW)
    {
        int srcH = src.Height, srcW = src.Width;
        float[] dst = new float[src.BatchSize * targetH * targetW * 3];
        for (int b = 0; b < src.BatchSize; b++)
        {
            int sBase = b * srcH * srcW * 3, dBase = b * targetH * targetW * 3;
            for (int y = 0; y < targetH; y++)
            {
                float sy = (y + 0.5f) * srcH / targetH - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(sy), 0, srcH - 1), y1 = Math.Clamp(y0 + 1, 0, srcH - 1);
                float fy = Math.Clamp(sy - y0, 0f, 1f);
                for (int x = 0; x < targetW; x++)
                {
                    float sx = (x + 0.5f) * srcW / targetW - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(sx), 0, srcW - 1), x1 = Math.Clamp(x0 + 1, 0, srcW - 1);
                    float fx = Math.Clamp(sx - x0, 0f, 1f);
                    int i00 = sBase + (y0 * srcW + x0) * 3, i01 = sBase + (y0 * srcW + x1) * 3;
                    int i10 = sBase + (y1 * srcW + x0) * 3, i11 = sBase + (y1 * srcW + x1) * 3;
                    int o = dBase + (y * targetW + x) * 3;
                    for (int c = 0; c < 3; c++)
                        dst[o + c] = (src.DataNhwc[i00 + c] * (1f - fx) + src.DataNhwc[i01 + c] * fx) * (1f - fy) +
                                     (src.DataNhwc[i10 + c] * (1f - fx) + src.DataNhwc[i11 + c] * fx) * fy;
                }
            }
        }
        return new ImagePayload(src.BatchSize, targetH, targetW, dst);
    }

    private void DisposePeerResources()
    {
        _evLatReady?.Dispose(); _evLatReady = null;
        _evLatCopied?.Dispose(); _evLatCopied = null;
        _evNegDone?.Dispose(); _evNegDone = null;
        _evGatherDone?.Dispose(); _evGatherDone = null;
        _evHintReady?.Dispose(); _evHintReady = null;
        _evHintCopied?.Dispose(); _evHintCopied = null;
        _peerNegHandle?.Dispose(); _peerNegHandle = null;
        _peerNegLoraKey = null;
        _peerComm?.Dispose(); _peerComm = null;
        if (_peerGpu is IDisposable dispPeer && !ReferenceEquals(_peerGpu, _gpu)) dispPeer.Dispose();
        _peerGpu = null;
        _peerDeviceIndex = -1;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposePeerResources();
        _loraOverlays.Dispose();
        _graphCache.Dispose();
        _loraPatch?.Dispose();
        if (_ownsWeights)
        {
            foreach (KeyValuePair<string, IGpuBuffer> kv in _convertedWeights)
            {
                if (_rawWeights is null || !_rawWeights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _rawWeights.GetWeight(kv.Key)))
                    kv.Value.Dispose();
            }
            _convertedWeights.Clear();
            _rawWeights?.Dispose();
            _rawWeights = null;
        }
    }

    private sealed class CompiledEntry(
        IGpuCompiledMxGraph graph, IGpuBuffer dLatIn, IGpuBuffer dLatOut, IGpuBuffer dContext, IGpuBuffer? dTimeEmb,
        IGpuBuffer? dControlHint, IGpuBuffer? dValidSeqLen, IGpuBuffer? dTimeStep = null, IGpuBuffer? dTimeIds = null,
        IGpuBuffer? dPooledEmbeds = null) : IDisposable
    {
        private bool _hintZeroed = true;
        public IGpuBuffer DLatIn => dLatIn;
        public IGpuBuffer DLatOut => dLatOut;
        public IGpuBuffer DContext => dContext;
        public IGpuBuffer? DTimeEmb => dTimeEmb;
        public IGpuBuffer? DControlHint => dControlHint;

        public void RunOnDevice() => graph.Run();

        /// <summary>
        /// Uploads the scalar timestep and pooled text embedding for <c>time_embed_mode="graph"</c> pipelines.
        /// The sinusoidal embedding, time/ADM MLPs and final SiLU all execute inside the compiled CUDA Graph.
        /// </summary>
        public void SetGraphTimeInputs(IGpuComputeService gpu, int timestep, ConditioningPayload? cond, string pooledKey, string? timeIdsKey = "time_ids")
        {
            if (dTimeStep is null)
            {
                throw new InvalidOperationException("Graph time embedding buffers are not bound on this compiled entry.");
            }
            ReadOnlySpan<float> step = [timestep];
            gpu.CopyH2D<float>(dTimeStep, step);
            if (dTimeIds is not null && !string.IsNullOrWhiteSpace(timeIdsKey) &&
                cond?.Metadata is not null && cond.Metadata.TryGetValue(timeIdsKey!, out object? rawIds) && rawIds is float[] timeIds)
            {
                int expectedIds = checked((int)(dTimeIds.SizeBytes / sizeof(float)));
                if (timeIds.Length != expectedIds)
                {
                    throw new InvalidOperationException(
                        $"Conditioning metadata '{timeIdsKey}' has {timeIds.Length} elements but graph time_ids buffer expects {expectedIds}.");
                }
                gpu.CopyH2D<float>(dTimeIds, timeIds);
            }
            if (dPooledEmbeds is not null)
            {
                int expected = checked((int)(dPooledEmbeds.SizeBytes / sizeof(float)));
                if (cond?.Metadata is null || !cond.Metadata.TryGetValue(pooledKey, out object? raw) || raw is not float[] pooled)
                {
                    throw new InvalidOperationException(
                        $"In-graph ADM time embedding requires float[] conditioning metadata '{pooledKey}' (C-18: no silent zero fallback).");
                }
                if (pooled.Length != expected)
                {
                    throw new InvalidOperationException(
                        $"Conditioning metadata '{pooledKey}' has {pooled.Length} elements but graph pooled buffer expects {expected}.");
                }
                gpu.CopyH2D<float>(dPooledEmbeds, pooled);
            }
        }

        public void RunDdimStepFromGraphTime(IGpuComputeService gpu, ReadOnlySpan<float> latIn, ReadOnlySpan<ushort> ctx, Span<float> epsOut)
        {
            gpu.CopyH2D(dLatIn, latIn);
            gpu.CopyH2D(dContext, ctx);
            graph.Run();
            gpu.CopyD2H(epsOut, dLatOut);
        }

        public void SetContext(IGpuComputeService gpu, ReadOnlySpan<ushort> cap, int validTotalSeq = 0)
        {
            gpu.CopyH2D(dContext, cap);
            if (dValidSeqLen is not null && validTotalSeq > 0) gpu.CopyH2D<int>(dValidSeqLen, [validTotalSeq]);
        }
        public void MarkControlHintDirty() => _hintZeroed = false;
        public void ClearControlHint(IGpuComputeService gpu)
        {
            if (dControlHint is not null && !_hintZeroed)
            {
                gpu.ZeroBuffer(dControlHint, dControlHint.SizeBytes);
                _hintZeroed = true;
            }
        }

        public void RunFlowStep(IGpuComputeService gpu, ReadOnlySpan<ushort> tSin)
        {
            if (dTimeEmb is null) throw new InvalidOperationException("Host time embedding buffer is not bound on this compiled entry.");
            gpu.CopyH2D(dTimeEmb, tSin);
            graph.Run();
        }

        public void RunDdimOnDevice(IGpuComputeService gpu, ReadOnlySpan<float> latIn, ReadOnlySpan<float> timeEmb, ReadOnlySpan<ushort> ctx)
        {
            if (dTimeEmb is null) throw new InvalidOperationException("Host time embedding buffer is not bound on this compiled entry.");
            gpu.CopyH2D(dLatIn, latIn);
            gpu.CopyH2D(dTimeEmb, timeEmb);
            gpu.CopyH2D(dContext, ctx);
            graph.Run();
        }

        public void RunDdimStep(IGpuComputeService gpu, ReadOnlySpan<float> latIn, ReadOnlySpan<float> timeEmb, ReadOnlySpan<ushort> ctx, Span<float> epsOut)
        {
            RunDdimOnDevice(gpu, latIn, timeEmb, ctx);
            gpu.CopyD2H(epsOut, dLatOut);
        }

        public void Dispose() => graph.Dispose();
    }
}
