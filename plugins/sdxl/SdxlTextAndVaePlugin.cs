using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sdxl;

/// <summary>
/// External zero-core-code SDXL Dual CLIP text encoder provider (CLIP-L 768d + OpenCLIP-bigG 1280d = 2048d tokens
/// + 1280d pooled ADM vector stored in <see cref="ConditioningPayload.Metadata"/>, Audit C-3).
/// </summary>
public sealed class SdxlDualClipEncoderProvider : ITextEncoderFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sdxl_dual_clip_plugin";
    /// <inheritdoc />
    public string ArchitectureId => "sdxl_dual_clip_l_bigg_v1";
    /// <inheritdoc />
    public int DetectionPriority => 30;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("clip_l.token_embedding.weight") &&
               probe.HasTensor("clip_g.token_embedding.weight") &&
               probe.HasTensor("clip_g.text_projection.weight");
    }

    /// <inheritdoc />
    public ITextEncoderHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("SdxlDualClipEncoderProvider requires IGpuComputeService from host.");
        return new SdxlDualClipEncoderHandle(gpu, context.FilePath);
    }
}

/// <summary>Loads an SDXL Dual CLIP (CLIP-L + OpenCLIP-bigG) encoder.</summary>
public sealed class SdxlDualClipLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sdxl.dual_clip_loader";
    /// <inheritdoc />
    public override string DisplayName => "SDXL Dual CLIP Loader (External Plugin)";
    /// <inheritdoc />
    public override string Category => "SDXL (External Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip_path", PortTypes.Text, DefaultValue: "sdxl_dual_clip.safetensors", AssetRoot: "text_encoders"),
        new("tokenizer_dir", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("text_encoder", PortTypes.TextEncoder)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("clip_path");
        string? tokDir = context.TryGetInput<string>("tokenizer_dir", out string? td) && !string.IsNullOrWhiteSpace(td) ? td : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["text_encoder"] = new SdxlDualClipEncoderHandle(gpu, path, tokDir),
        };
    }
}

/// <summary>
/// GPU-backed SDXL Dual CLIP text encoder emitting 2048-dim sequence embeddings and 1280-dim pooled ADM embeddings.
/// Uses the host <see cref="IClipTokenizerService"/> (real CLIP byte-level BPE, <c>&lt;/w&gt;</c> merges, BOS/EOS padding)
/// and fails fast when CLIP tokenizer files are missing or incompatible (Audit P0-1, C-18).
/// </summary>
public sealed class SdxlDualClipEncoderHandle : ITextEncoderHandle, IDisposable
{
    /// <summary>Concatenated Dual CLIP hidden dimension (768 CLIP-L + 1280 OpenCLIP-bigG).</summary>
    public const int ContextDim = 2048;
    /// <summary>Pooled ADM text embedding dimension from OpenCLIP-bigG.</summary>
    public const int PooledDim = 1280;
    /// <summary>Standard CLIP sequence length.</summary>
    public const int SeqLen = 77;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly IClipTokenizerService _tokenizer;
    private IGpuWeightStore? _weights;
    private bool _disposed;

    /// <summary>Creates an SDXL Dual CLIP text encoder handle.</summary>
    /// <exception cref="FileNotFoundException">Thrown when CLIP tokenizer files cannot be located (Audit P0-1).</exception>
    /// <exception cref="NotSupportedException">Thrown when the loaded tokenizer is not a CLIP BPE tokenizer.</exception>
    public SdxlDualClipEncoderHandle(IGpuComputeService gpu, string filePath, string? tokenizerDirectory = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        string tokenizerPath = ResolveTokenizerPath(_filePath, tokenizerDirectory);
        ITokenizerService loaded = _gpu.LoadTokenizer(tokenizerPath);
        if (loaded is not IClipTokenizerService clipTokenizer)
        {
            throw new NotSupportedException(
                $"Host tokenizer '{loaded.Id}' loaded from '{tokenizerPath}' is not a CLIP byte-level BPE tokenizer. " +
                "SDXL requires official CLIP vocab.json + merges.txt (or a CLIP tokenizer.json); refusing pseudo-tokenization (C-18).");
        }
        _tokenizer = clipTokenizer;
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"sdxl_dual_clip:{Path.GetFileName(_filePath)}";

    /// <summary>Gets the identifier of the CLIP tokenizer bound to this encoder.</summary>
    public string TokenizerId => _tokenizer.Id;

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _weights ??= _gpu.LoadSafeTensors(_filePath);

        int vocabL = (int)_weights.GetTensorInfo("clip_l.token_embedding.weight").Shape[0];
        int vocabG = (int)_weights.GetTensorInfo("clip_g.token_embedding.weight").Shape[0];
        int[] ids = _tokenizer.EncodeClip(prompt ?? string.Empty, SeqLen).ToArray();
        if (ids.Length != SeqLen)
        {
            throw new InvalidOperationException(
                $"CLIP tokenizer returned {ids.Length} tokens, expected fixed sequence length {SeqLen}.");
        }
        ValidateTokenIds(ids, vocabL, "clip_l.token_embedding.weight");
        ValidateTokenIds(ids, vocabG, "clip_g.token_embedding.weight");

        using IGpuBuffer dIdsL = _gpu.Alloc(GpuMemoryPool.Activation, SeqLen * sizeof(int));
        using IGpuBuffer dIdsG = _gpu.Alloc(GpuMemoryPool.Activation, SeqLen * sizeof(int));
        using IGpuBuffer dEmbL = _gpu.Alloc(GpuMemoryPool.Activation, SeqLen * 768UL * 2UL);
        using IGpuBuffer dEmbG = _gpu.Alloc(GpuMemoryPool.Activation, SeqLen * 1280UL * 2UL);
        using IGpuBuffer dPooledBf16 = _gpu.Alloc(GpuMemoryPool.Activation, PooledDim * 2UL);
        _gpu.CopyH2D<int>(dIdsL, ids);
        _gpu.CopyH2D<int>(dIdsG, ids);

        using IGpuPlanBuilder pb = _gpu.CreatePlanBuilder();
        pb.AddEmbedBf16(dIdsL, _weights.GetWeight("clip_l.token_embedding.weight"), dEmbL, SeqLen, 768, vocabL, segmentId: 0);
        pb.AddEmbedBf16(dIdsG, _weights.GetWeight("clip_g.token_embedding.weight"), dEmbG, SeqLen, 1280, vocabG, segmentId: 0);
        pb.AddGemm(dEmbG, _weights.GetWeight("clip_g.text_projection.weight"), dPooledBf16, 1, PooledDim, PooledDim,
            GpuDType.Bf16, GpuDType.Bf16, GpuDType.Bf16, transA: false, transB: true, segmentId: 1);
        using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
        plan.Run();
        _gpu.Sync();

        ushort[] hL = new ushort[SeqLen * 768];
        ushort[] hG = new ushort[SeqLen * 1280];
        ushort[] hPoolBf16 = new ushort[PooledDim];
        _gpu.CopyD2H<ushort>(hL, dEmbL);
        _gpu.CopyD2H<ushort>(hG, dEmbG);
        _gpu.CopyD2H<ushort>(hPoolBf16, dPooledBf16);

        ushort[] concat = new ushort[SeqLen * ContextDim];
        for (int s = 0; s < SeqLen; s++)
        {
            Array.Copy(hL, s * 768, concat, s * ContextDim, 768);
            Array.Copy(hG, s * 1280, concat, s * ContextDim + 768, 1280);
        }
        float[] pooledF32 = new float[PooledDim];
        for (int i = 0; i < PooledDim; i++) pooledF32[i] = DiffusionMath.Bf16ToFloat(hPoolBf16[i]);

        byte[] mask = new byte[SeqLen];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(SeqLen, ContextDim, concat, mask, new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["pooled_embeds"] = pooledF32,
            ["encoder_family"] = "sdxl_dual_clip",
            ["tokenizer_id"] = _tokenizer.Id,
            ["token_ids"] = ids,
            ["bos_token_id"] = _tokenizer.BosTokenId,
            ["eos_token_id"] = _tokenizer.EosTokenId,
        });
    }

    private static void ValidateTokenIds(int[] ids, int vocabSize, string weightName)
    {
        for (int i = 0; i < ids.Length; i++)
        {
            if ((uint)ids[i] >= (uint)vocabSize)
            {
                throw new InvalidDataException(
                    $"SDXL CLIP tokenizer emitted token id {ids[i]} at position {i}, outside '{weightName}' " +
                    $"vocabulary size {vocabSize}. Verify that the tokenizer files match the checkpoint.");
            }
        }
    }

    internal static string ResolveTokenizerPath(string modelPath, string? explicitTokenizerDir)
    {
        if (!string.IsNullOrWhiteSpace(explicitTokenizerDir))
        {
            string? explicitResolved = TryResolveTokenizerCandidate(explicitTokenizerDir.Trim());
            if (explicitResolved is null)
            {
                throw new FileNotFoundException(
                    $"Explicit tokenizer_dir '{explicitTokenizerDir}' does not contain CLIP tokenizer files " +
                    "(tokenizer.json or vocab.json + merges.txt).", explicitTokenizerDir);
            }
            return explicitResolved;
        }

        var searched = new List<string>();
        var candidates = new List<string?>();
        string? fullModel = null;
        try { fullModel = Path.GetFullPath(modelPath); } catch (ArgumentException) { }
        string? dir = fullModel is not null ? Path.GetDirectoryName(fullModel) : null;
        if (!string.IsNullOrWhiteSpace(dir))
        {
            candidates.Add(dir);
            candidates.Add(Path.Combine(dir, "tokenizer"));
            string? parent = Directory.GetParent(dir)?.FullName;
            if (!string.IsNullOrWhiteSpace(parent))
            {
                candidates.Add(Path.Combine(parent, "tokenizer"));
            }
        }
        candidates.Add(Environment.GetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR"));
        candidates.Add(Environment.GetEnvironmentVariable("MXENGINE_SDXL_TOKENIZER_DIR"));

        foreach (string? raw in candidates)
        {
            if (string.IsNullOrWhiteSpace(raw))
            {
                continue;
            }
            string rawPath;
            try { rawPath = Path.GetFullPath(raw.Trim()); } catch (ArgumentException) { continue; }
            if (searched.Contains(rawPath, StringComparer.OrdinalIgnoreCase))
            {
                continue;
            }
            searched.Add(rawPath);
            string? resolved = TryResolveTokenizerCandidate(rawPath);
            if (resolved is not null)
            {
                return resolved;
            }
        }

        throw new FileNotFoundException(
            $"SDXL CLIP tokenizer files (tokenizer.json or vocab.json + merges.txt) not found for '{modelPath}'. " +
            $"Searched: [{string.Join(", ", searched)}]. Pass tokenizer_dir or set MXENGINE_CLIP_TOKENIZER_DIR / MXENGINE_SDXL_TOKENIZER_DIR.",
            Path.Combine(dir ?? string.Empty, "vocab.json"));
    }

    private static string? TryResolveTokenizerCandidate(string path)
    {
        if (File.Exists(path) && path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            return path;
        }
        if (Directory.Exists(path))
        {
            if (File.Exists(Path.Combine(path, "tokenizer.json")))
            {
                return Path.Combine(path, "tokenizer.json");
            }
            if (File.Exists(Path.Combine(path, "vocab.json")) && File.Exists(Path.Combine(path, "merges.txt")))
            {
                return path;
            }
        }
        return null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights?.Dispose();
        _weights = null;
    }
}

/// <summary>External zero-core-code SDXL AutoencoderKL (4ch, 8x spatial, scale=0.13025) provider.</summary>
public sealed class SdxlVaeProvider : IVaeFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sdxl_vae_plugin";
    /// <inheritdoc />
    public string ArchitectureId => "sdxl_autoencoder_kl_v1";
    /// <inheritdoc />
    public int DetectionPriority => 30;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("post_quant_conv.weight") &&
               probe.HasTensor("decoder.conv_in.weight") &&
               probe.HasTensor("decoder.conv_out.weight") &&
               probe.FileName.Contains("sdxl", StringComparison.OrdinalIgnoreCase);
    }

    /// <inheritdoc />
    public IVaeHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("SdxlVaeProvider requires IGpuComputeService from host.");
        return new SdxlAutoencoderKlHandle(gpu, context.FilePath);
    }
}

/// <summary>Loads an SDXL 4-channel 8x AutoencoderKL VAE.</summary>
public sealed class SdxlVaeLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sdxl.vae_loader";
    /// <inheritdoc />
    public override string DisplayName => "SDXL VAE Loader (External Plugin)";
    /// <inheritdoc />
    public override string Category => "SDXL (External Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("vae_path", PortTypes.Text, DefaultValue: "sdxl_vae.safetensors", AssetRoot: "vae"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("vae", PortTypes.Vae)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["vae"] = new SdxlAutoencoderKlHandle(gpu, context.GetInput<string>("vae_path")),
        };
    }
}

/// <summary>Creates an empty 4-channel SDXL latent canvas (default 1024x1024, scale=0.13025).</summary>
public sealed class SdxlEmptyLatentNode : NodeBase
{
    private static readonly LatentFormatInfo s_format = new("sdxl_autoencoder_kl", 4, 8, false, SdxlAutoencoderKlHandle.ScalingFactor, 0.0f);

    /// <inheritdoc />
    public override string TypeId => "sdxl.empty_latent";
    /// <inheritdoc />
    public override string DisplayName => "SDXL Empty Latent (External Plugin)";
    /// <inheritdoc />
    public override string Category => "SDXL (External Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("width", PortTypes.WholeNumber, DefaultValue: 1024),
        new("height", PortTypes.WholeNumber, DefaultValue: 1024),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        int width = Math.Max(64, (context.GetInput<int>("width") / 32) * 32);
        int height = Math.Max(64, (context.GetInput<int>("height") / 32) * 32);
        int batch = Math.Max(1, context.GetInput<int>("batch_size"));
        int latH = height / 8, latW = width / 8;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["latent"] = new LatentPayload(s_format, batch, latH, latW, new float[batch * 4 * latH * latW]),
        };
    }
}

/// <summary>Declarative MxGraph SDXL AutoencoderKL Decoder (scale=0.13025) executed on GPU via CUDA Graph.</summary>
public sealed class SdxlAutoencoderKlHandle : IVaeHandle, IDisposable
{
    /// <summary>Official SDXL AutoencoderKL latent scaling factor.</summary>
    public const float ScalingFactor = 0.13025f;

    private static readonly Lazy<MxGraphDocument> s_decGraph = new(() =>
        MxGraphDocument.Parse(MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(SdxlAutoencoderKlHandle).Assembly, "MxEngine.Plugins.Sdxl.graphs.sdxl_vae_decoder.mxgraph.json")));

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _weights;
    private readonly BoundedLruGpuCache<(int H, int W), IGpuCompiledMxGraph> _cache = new(capacity: 2);
    private bool _disposed;

    /// <summary>Creates an SDXL AutoencoderKL handle.</summary>
    public SdxlAutoencoderKlHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"sdxl_vae:{Path.GetFileName(_filePath)}";

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        _weights ??= _gpu.LoadSafeTensors(_filePath);

        int c = (int)_weights.GetTensorInfo("decoder.conv_in.weight").Shape[0];
        int ng = Math.Min(32, Math.Max(1, c / 4));
        while (ng > 1 && (c % ng) != 0) ng /= 2;

        IGpuCompiledMxGraph graph = _cache.GetOrAdd((latent.Height, latent.Width), key =>
        {
            int h0 = key.H, w0 = key.W;
            int h1 = h0 * 2, w1 = w0 * 2, h2 = h1 * 2, w2 = w1 * 2, h3 = h2 * 2, w3 = w2 * 2;
            return MxGraphPlanCompiler.Compile(_gpu, s_decGraph.Value, weights: _weights, symbolicDimOverrides: new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["h0"] = h0, ["w0"] = w0, ["hw0"] = h0 * w0,
                ["h1"] = h1, ["w1"] = w1, ["hw1"] = h1 * w1,
                ["h2"] = h2, ["w2"] = w2, ["hw2"] = h2 * w2,
                ["h3"] = h3, ["w3"] = w3, ["hw3"] = h3 * w3,
                ["c"] = c, ["ng"] = ng,
            }, enableCudaGraph: true);
        });

        int imgH = latent.Height * 8, imgW = latent.Width * 8, hw = imgH * imgW;
        int latElems = 4 * latent.Height * latent.Width;
        float[] scaled = new float[latElems];
        float[] nchw = new float[3 * hw];
        float[] allNhwc = new float[latent.BatchSize * hw * 3];

        for (int b = 0; b < latent.BatchSize; b++)
        {
            int srcBase = b * latElems;
            for (int i = 0; i < latElems; i++) scaled[i] = latent.Data[srcBase + i] / ScalingFactor;
            _gpu.CopyH2D<float>(graph.GetBuffer("lat_in"), scaled);
            graph.Run();
            _gpu.CopyD2H<float>(nchw, graph.GetBuffer("rgb_out"));
            int dstBase = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                allNhwc[dstBase + 3 * p + 0] = Math.Clamp((nchw[0 * hw + p] + 1f) * 0.5f, 0f, 1f);
                allNhwc[dstBase + 3 * p + 1] = Math.Clamp((nchw[1 * hw + p] + 1f) * 0.5f, 0f, 1f);
                allNhwc[dstBase + 3 * p + 2] = Math.Clamp((nchw[2 * hw + p] + 1f) * 0.5f, 0f, 1f);
            }
        }
        return new ImagePayload(latent.BatchSize, imgH, imgW, allNhwc);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _cache.Dispose();
        _weights?.Dispose();
        _weights = null;
    }
}
