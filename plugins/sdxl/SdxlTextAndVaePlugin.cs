using System.Linq;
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
        bool canonical = probe.HasTensor("clip_l.token_embedding.weight") &&
                         probe.HasTensor("clip_g.token_embedding.weight") &&
                         probe.HasTensor("clip_g.text_projection.weight");
        bool diffusersPrefixed =
            probe.HasTensor("text_encoder.text_model.embeddings.token_embedding.weight") &&
            probe.HasTensor("text_encoder_2.text_model.embeddings.token_embedding.weight") &&
            probe.HasTensor("text_encoder_2.text_projection.weight");
        return canonical || diffusersPrefixed;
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
/// Runs the FULL CLIP-L (12-layer ViT-L/14, QuickGELU) and OpenCLIP-bigG (32-layer, GELU) Transformer stacks as
/// declarative CUDA Graphs (<c>sdxl_clip_l.mxgraph.json</c> / <c>sdxl_clip_g.mxgraph.json</c>) with causal
/// self-attention, LayerNorm, position embeddings and EOS-pooled <c>text_projection</c>. Uses the host
/// <see cref="IClipTokenizerService"/> (real CLIP byte-level BPE, <c>&lt;/w&gt;</c> merges, BOS/EOS padding) and
/// fails fast when transformer weights or CLIP tokenizer files are missing (Audit P0-1, C-18: zero pseudo-forward).
/// </summary>
public sealed class SdxlDualClipEncoderHandle : ITextEncoderHandle, IDisposable
{
    /// <summary>Concatenated Dual CLIP hidden dimension (768 CLIP-L + 1280 OpenCLIP-bigG).</summary>
    public const int ContextDim = 2048;
    /// <summary>Pooled ADM text embedding dimension from OpenCLIP-bigG.</summary>
    public const int PooledDim = 1280;
    /// <summary>Standard CLIP sequence length.</summary>
    public const int SeqLen = 77;

    private const string ClipLGraphResource = "MxEngine.Plugins.Sdxl.graphs.sdxl_clip_l.mxgraph.json";
    private const string ClipGGraphResource = "MxEngine.Plugins.Sdxl.graphs.sdxl_clip_g.mxgraph.json";

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly IClipTokenizerService _tokenizer;
    private IGpuWeightStore? _weights;
    private readonly Dictionary<string, IGpuBuffer> _bf16Weights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, long[]> _weightShapes = new(StringComparer.Ordinal);
    private IGpuCompiledMxGraph? _graphL;
    private IGpuCompiledMxGraph? _graphG;
    private int _layersL;
    private int _layersG;
    private int _vocabL;
    private int _vocabG;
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

    /// <summary>Gets the number of CLIP-L transformer layers compiled into the graph (0 before first encode).</summary>
    public int ClipLLayers => _layersL;
    /// <summary>Gets the number of OpenCLIP-bigG transformer layers compiled into the graph (0 before first encode).</summary>
    public int ClipGLayers => _layersG;

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnsureCompiled();

        int[] ids = _tokenizer.EncodeClip(prompt ?? string.Empty, SeqLen).ToArray();
        if (ids.Length != SeqLen)
        {
            throw new InvalidOperationException(
                $"CLIP tokenizer returned {ids.Length} tokens, expected fixed sequence length {SeqLen}.");
        }
        ValidateTokenIds(ids, _vocabL, "clip_l.token_embedding.weight");
        ValidateTokenIds(ids, _vocabG, "clip_g.token_embedding.weight");

        IGpuCompiledMxGraph graphL = _graphL!;
        IGpuCompiledMxGraph graphG = _graphG!;
        _gpu.CopyH2D<int>(graphL.GetBuffer("token_ids"), ids);
        _gpu.CopyH2D<int>(graphG.GetBuffer("token_ids"), ids);
        graphL.Run();
        graphG.Run();
        _gpu.Sync();

        ushort[] hL = new ushort[SeqLen * 768];
        ushort[] hG = new ushort[SeqLen * 1280];
        ushort[] hPooledAll = new ushort[SeqLen * PooledDim];
        _gpu.CopyD2H<ushort>(hL, graphL.GetBuffer("out"));
        _gpu.CopyD2H<ushort>(hG, graphG.GetBuffer("out"));
        _gpu.CopyD2H<ushort>(hPooledAll, graphG.GetBuffer("pooled_proj"));

        ushort[] concat = new ushort[SeqLen * ContextDim];
        for (int s = 0; s < SeqLen; s++)
        {
            Array.Copy(hL, s * 768, concat, s * ContextDim, 768);
            Array.Copy(hG, s * 1280, concat, s * ContextDim + 768, 1280);
        }

        // CLIP pooled embedding = text_projection(final_layer_norm(h)) at the first EOS token position.
        int eosPos = Array.IndexOf(ids, _tokenizer.EosTokenId);
        if (eosPos < 0 || eosPos >= SeqLen) eosPos = SeqLen - 1;
        float[] pooledF32 = new float[PooledDim];
        for (int i = 0; i < PooledDim; i++) pooledF32[i] = DiffusionMath.Bf16ToFloat(hPooledAll[eosPos * PooledDim + i]);

        byte[] mask = new byte[SeqLen];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(SeqLen, ContextDim, concat, mask, new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["pooled_embeds"] = pooledF32,
            ["encoder_family"] = "sdxl_dual_clip",
            ["encoder_mode"] = "dual_clip_transformer",
            ["clip_l_layers"] = _layersL,
            ["clip_g_layers"] = _layersG,
            ["tokenizer_id"] = _tokenizer.Id,
            ["token_ids"] = ids,
            ["bos_token_id"] = _tokenizer.BosTokenId,
            ["eos_token_id"] = _tokenizer.EosTokenId,
        });
    }

    private void EnsureCompiled()
    {
        if (_graphL is not null && _graphG is not null) return;

        _gpu.RequestVramHeadroom(2048UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(_filePath, static k => SdxlCheckpointKeyMapper.MapClipKey(k) is not null);
        foreach (string rawName in _weights.TensorNames)
        {
            string? canonical = SdxlCheckpointKeyMapper.MapClipKey(rawName);
            if (canonical is null) continue;
            GpuTensorInfo info = _weights.GetTensorInfo(rawName);
            IGpuBuffer raw = _weights.GetWeight(rawName);
            _weightShapes[canonical] = info.Shape.ToArray();
            if (info.DType == GpuDType.Bf16)
            {
                _bf16Weights[canonical] = raw;
            }
            else
            {
                int count = checked((int)(info.ByteLength / (info.DType == GpuDType.F32 ? 4UL : 2UL)));
                ushort[] bf = new ushort[count];
                if (info.DType == GpuDType.F32)
                {
                    float[] f = new float[count];
                    _gpu.CopyD2H<float>(f, raw);
                    for (int i = 0; i < count; i++) bf[i] = DiffusionMath.FloatToBf16(f[i]);
                }
                else if (info.DType == GpuDType.F16)
                {
                    Half[] h = new Half[count];
                    _gpu.CopyD2H<Half>(h, raw);
                    for (int i = 0; i < count; i++) bf[i] = DiffusionMath.FloatToBf16((float)h[i]);
                }
                else
                {
                    throw new InvalidDataException(
                        $"Unsupported CLIP weight dtype {info.DType} for '{rawName}' ({canonical}); expected BF16/F16/F32.");
                }
                IGpuBuffer dBf = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * 2UL);
                _gpu.CopyH2D<ushort>(dBf, bf);
                _bf16Weights[canonical] = dBf;
            }
        }

        _vocabL = ValidateClipTower("clip_l", 768, 3072, 12, expectedLayers: 12, requireProjection: false);
        _vocabG = ValidateClipTower("clip_g", 1280, 5120, 20, expectedLayers: 32, requireProjection: true);
        _layersL = CountAndValidateLayers("clip_l");
        _layersG = CountAndValidateLayers("clip_g");

        var dimsL = new Dictionary<string, int>(StringComparer.Ordinal) { ["num_layers"] = _layersL, ["vocab"] = _vocabL };
        var dimsG = new Dictionary<string, int>(StringComparer.Ordinal) { ["num_layers"] = _layersG, ["vocab"] = _vocabG };
        _graphL = MxGraphPlanCompiler.Compile(
            _gpu, LoadGraph(ClipLGraphResource), weights: _weights, weightOverrides: _bf16Weights, symbolicDimOverrides: dimsL, enableCudaGraph: true);
        _graphG = MxGraphPlanCompiler.Compile(
            _gpu, LoadGraph(ClipGGraphResource), weights: _weights, weightOverrides: _bf16Weights, symbolicDimOverrides: dimsG, enableCudaGraph: true);

        int[] posHost = new int[SeqLen];
        for (int i = 0; i < SeqLen; i++) posHost[i] = i;
        _gpu.CopyH2D<int>(_graphL.GetBuffer("pos_ids"), posHost);
        _gpu.CopyH2D<int>(_graphG.GetBuffer("pos_ids"), posHost);
    }

    private int ValidateClipTower(string prefix, int hidden, int mlp, int heads, int expectedLayers, bool requireProjection)
    {
        string[] required =
        [
            $"{prefix}.token_embedding.weight",
            $"{prefix}.position_embedding.weight",
            $"{prefix}.final_layer_norm.weight",
            $"{prefix}.final_layer_norm.bias",
        ];
        foreach (string key in required)
        {
            if (!_weightShapes.TryGetValue(key, out long[]? shape))
            {
                throw new InvalidDataException(
                    $"SDXL Dual CLIP checkpoint '{_filePath}' is missing required transformer weight '{key}'. " +
                    "Complete CLIP-L and OpenCLIP-bigG transformer weights are required; embedding-only pseudo-forward is not supported (C-18).");
            }
            if (key.EndsWith("token_embedding.weight", StringComparison.Ordinal) && shape.Length != 2)
                throw new InvalidDataException($"Weight '{key}' must be rank-2 [vocab, {hidden}], got rank {shape.Length}.");
            if (key.EndsWith("position_embedding.weight", StringComparison.Ordinal) &&
                (shape.Length != 2 || shape[0] < SeqLen || shape[1] != hidden))
                throw new InvalidDataException($"Weight '{key}' must be [{SeqLen}, {hidden}] with >= {SeqLen} rows, got [{string.Join(",", shape)}].");
            if (key.EndsWith("final_layer_norm.weight", StringComparison.Ordinal) && shape.Length != 1)
                throw new InvalidDataException($"Weight '{key}' must be rank-1 [{hidden}].");
        }
        if (_weightShapes[$"{prefix}.token_embedding.weight"][1] != hidden)
        {
            throw new InvalidDataException(
                $"Weight '{prefix}.token_embedding.weight' has hidden dim {_weightShapes[$"{prefix}.token_embedding.weight"][1]}, expected {hidden}.");
        }
        if (requireProjection)
        {
            if (!_weightShapes.TryGetValue($"{prefix}.text_projection.weight", out long[]? pshape))
            {
                throw new InvalidDataException(
                    $"SDXL Dual CLIP checkpoint '{_filePath}' is missing '{prefix}.text_projection.weight' required for the pooled ADM embedding.");
            }
            if (pshape.Length != 2 || pshape[0] != PooledDim || pshape[1] != hidden)
            {
                throw new InvalidDataException(
                    $"Weight '{prefix}.text_projection.weight' must be [{PooledDim}, {hidden}], got [{string.Join(",", pshape)}].");
            }
        }
        // Validate declared stack geometry against the first complete layer if present.
        string fc1 = $"{prefix}.encoder.layers.0.mlp.fc1.weight";
        string qw = $"{prefix}.encoder.layers.0.self_attn.q_proj.weight";
        if (_weightShapes.TryGetValue(fc1, out long[]? fshape) && (fshape.Length != 2 || fshape[0] != mlp || fshape[1] != hidden))
        {
            throw new InvalidDataException(
                $"Weight '{fc1}' must be [{mlp}, {hidden}] for SDXL {prefix}, got [{string.Join(",", fshape)}].");
        }
        if (_weightShapes.TryGetValue(qw, out long[]? qshape) && (qshape.Length != 2 || qshape[0] != heads * 64 || qshape[1] != hidden))
        {
            throw new InvalidDataException(
                $"Weight '{qw}' must be [{heads * 64}, {hidden}] for SDXL {prefix}, got [{string.Join(",", qshape)}].");
        }
        return (int)_weightShapes[$"{prefix}.token_embedding.weight"][0];
    }

    private int CountAndValidateLayers(string prefix)
    {
        int count = 0;
        while (_weightShapes.ContainsKey($"{prefix}.encoder.layers.{count}.layer_norm1.weight")) count++;
        if (count == 0)
        {
            throw new InvalidDataException(
                $"SDXL Dual CLIP checkpoint '{_filePath}' contains no '{prefix}.encoder.layers.*' transformer weights. " +
                "Embedding-only pseudo-forward is forbidden (Audit P0-1 / C-18).");
        }
        var missing = new List<string>();
        for (int i = 0; i < count; i++)
        {
            string lp = $"{prefix}.encoder.layers.{i}";
            foreach (string suffix in new[]
                     {
                         "layer_norm1.weight", "layer_norm1.bias",
                         "self_attn.q_proj.weight", "self_attn.q_proj.bias",
                         "self_attn.k_proj.weight", "self_attn.k_proj.bias",
                         "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                         "self_attn.out_proj.weight", "self_attn.out_proj.bias",
                         "layer_norm2.weight", "layer_norm2.bias",
                         "mlp.fc1.weight", "mlp.fc1.bias",
                         "mlp.fc2.weight", "mlp.fc2.bias",
                     })
            {
                if (!_weightShapes.ContainsKey($"{lp}.{suffix}")) missing.Add($"{lp}.{suffix}");
            }
        }
        if (missing.Count > 0)
        {
            throw new InvalidDataException(
                $"SDXL Dual CLIP checkpoint '{_filePath}' has incomplete '{prefix}' transformer layers. Missing: {string.Join(", ", missing.Take(8))}" +
                (missing.Count > 8 ? $" (+{missing.Count - 8} more)" : string.Empty));
        }
        return count;
    }

    private static MxGraphDocument LoadGraph(string resourceName)
    {
        string json = MxDeclarativeDiffusionHandle.ReadEmbeddedText(typeof(SdxlDualClipEncoderHandle).Assembly, resourceName);
        return MxGraphDocument.Parse(json);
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
        _graphL?.Dispose();
        _graphG?.Dispose();
        _graphL = null;
        _graphG = null;
        foreach (KeyValuePair<string, IGpuBuffer> kv in _bf16Weights)
        {
            if (_weights is null || !_weights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _weights.GetWeight(kv.Key)))
            {
                kv.Value.Dispose();
            }
        }
        _bf16Weights.Clear();
        _weightShapes.Clear();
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
        bool hasDecoder = probe.HasTensor("post_quant_conv.weight") &&
                          probe.HasTensor("decoder.conv_in.weight") &&
                          probe.HasTensor("decoder.conv_out.weight");
        bool singleFile = probe.HasTensor("first_stage_model.post_quant_conv.weight") &&
                          probe.HasTensor("first_stage_model.decoder.conv_in.weight") &&
                          probe.HasTensor("first_stage_model.decoder.conv_out.weight");
        return (hasDecoder || singleFile) && probe.FileName.Contains("sdxl", StringComparison.OrdinalIgnoreCase);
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
        new("encryption_key_hex", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("vae", PortTypes.Vae)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string keyHex = context.TryGetInput("encryption_key_hex", out string? kh) && !string.IsNullOrWhiteSpace(kh) ? kh.Trim() : string.Empty;
        byte[]? key32 = keyHex.Length > 0 ? Convert.FromHexString(keyHex) : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["vae"] = new SdxlAutoencoderKlHandle(gpu, context.GetInput<string>("vae_path"), key32),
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

/// <summary>
/// Full GPU CUDA Graph SDXL AutoencoderKL Decoder (scale=0.13025) built exclusively on <see cref="IGpuComputeService"/>:
/// <c>post_quant_conv</c> → <c>conv_in</c> (4→512) → MidBlock (2 ResBlocks + 512ch Self-Attention) → 4 UpBlocks
/// (512→512→512→256→128, 14 ResBlocks + 3 Upsamplers) → <c>conv_norm_out</c> (32-group GN + SiLU, eps=1e-6) → <c>conv_out</c> (128→3).
/// </summary>
public sealed class SdxlAutoencoderKlHandle : IVaeHandle, IDisposable
{
    /// <summary>Official SDXL AutoencoderKL latent scaling factor.</summary>
    public const float ScalingFactor = 0.13025f;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly byte[]? _encryptionKey32;
    private IGpuWeightStore? _weights;
    private readonly Dictionary<string, IGpuBuffer> _f32Weights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, long[]> _weightShapes = new(StringComparer.Ordinal);
    private readonly BoundedLruGpuCache<(int H, int W), CompiledPlan> _decodeCache = new(capacity: 2);
    private bool _disposed;

    /// <summary>Creates an SDXL AutoencoderKL handle (optionally decrypting an <c>.mxenc</c> container).</summary>
    public SdxlAutoencoderKlHandle(IGpuComputeService gpu, string filePath, byte[]? encryptionKey32 = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _encryptionKey32 = encryptionKey32;
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"sdxl_vae:{Path.GetFileName(_filePath)}";

    private Dictionary<string, IGpuBuffer> EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_weights is not null) return _f32Weights;
        _gpu.RequestVramHeadroom(768UL * 1024UL * 1024UL);
        Func<string, bool> filter = static k => SdxlCheckpointKeyMapper.MapVaeKey(k) is not null;
        _weights = _encryptionKey32 is not null
            ? _gpu.LoadEncryptedSafeTensors(_filePath, _encryptionKey32, filter)
            : _gpu.LoadSafeTensors(_filePath, filter);
        foreach (string rawName in _weights.TensorNames)
        {
            string? canonical = SdxlCheckpointKeyMapper.MapVaeKey(rawName);
            if (canonical is null) continue;
            GpuTensorInfo info = _weights.GetTensorInfo(rawName);
            IGpuBuffer raw = _weights.GetWeight(rawName);
            _weightShapes[canonical] = info.Shape.ToArray();
            if (info.DType == GpuDType.F32)
            {
                _f32Weights[canonical] = raw;
            }
            else if (info.DType == GpuDType.F16)
            {
                int count = checked((int)(info.ByteLength / 2));
                Half[] h = new Half[count];
                _gpu.CopyD2H<Half>(h, raw);
                float[] f = new float[count];
                for (int i = 0; i < count; i++) f[i] = (float)h[i];
                IGpuBuffer dF = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * sizeof(float));
                _gpu.CopyH2D<float>(dF, f);
                _f32Weights[canonical] = dF;
            }
            else if (info.DType == GpuDType.Bf16)
            {
                int count = checked((int)(info.ByteLength / 2));
                ushort[] b = new ushort[count];
                _gpu.CopyD2H<ushort>(b, raw);
                float[] f = new float[count];
                for (int i = 0; i < count; i++) f[i] = DiffusionMath.Bf16ToFloat(b[i]);
                IGpuBuffer dF = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * sizeof(float));
                _gpu.CopyH2D<float>(dF, f);
                _f32Weights[canonical] = dF;
            }
            else
            {
                throw new InvalidDataException(
                    $"Unsupported SDXL VAE weight dtype {info.DType} for '{rawName}' ({canonical}); expected BF16/F16/F32.");
            }
        }
        ValidateArchitecture();
        return _f32Weights;
    }

    private void ValidateArchitecture()
    {
        if (!_weightShapes.TryGetValue("decoder.conv_in.weight", out long[]? convIn) || convIn.Length != 4 || convIn[1] != 4)
        {
            throw new InvalidDataException(
                $"SDXL AutoencoderKL checkpoint '{_filePath}' is not a 4-channel Diffusers/CompVis decoder (decoder.conv_in.weight missing or malformed).");
        }
        if (convIn[0] != 512)
        {
            throw new InvalidDataException(
                $"SDXL AutoencoderKL decoder expects 512 base channels (512/512/512/256/128), got {convIn[0]} in '{_filePath}'.");
        }
        string[] required =
        [
            "post_quant_conv.weight", "post_quant_conv.bias",
            "decoder.conv_in.bias",
            "decoder.mid_block.resnets.0.conv1.weight", "decoder.mid_block.resnets.0.conv2.weight",
            "decoder.mid_block.attentions.0.group_norm.weight", "decoder.mid_block.attentions.0.query.weight",
            "decoder.mid_block.attentions.0.key.weight", "decoder.mid_block.attentions.0.value.weight",
            "decoder.mid_block.attentions.0.proj_attn.weight",
            "decoder.mid_block.resnets.1.conv1.weight", "decoder.mid_block.resnets.1.conv2.weight",
            "decoder.up_blocks.0.resnets.0.conv1.weight", "decoder.up_blocks.0.resnets.1.conv1.weight", "decoder.up_blocks.0.resnets.2.conv1.weight",
            "decoder.up_blocks.0.upsamplers.0.conv.weight",
            "decoder.up_blocks.1.resnets.0.conv1.weight", "decoder.up_blocks.1.resnets.1.conv1.weight", "decoder.up_blocks.1.resnets.2.conv1.weight",
            "decoder.up_blocks.1.upsamplers.0.conv.weight",
            "decoder.up_blocks.2.resnets.0.conv1.weight", "decoder.up_blocks.2.resnets.1.conv1.weight", "decoder.up_blocks.2.resnets.2.conv1.weight",
            "decoder.up_blocks.2.upsamplers.0.conv.weight",
            "decoder.up_blocks.3.resnets.0.conv1.weight", "decoder.up_blocks.3.resnets.1.conv1.weight", "decoder.up_blocks.3.resnets.2.conv1.weight",
            "decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias",
            "decoder.conv_out.weight", "decoder.conv_out.bias",
        ];
        var missing = required.Where(k => !_weightShapes.ContainsKey(k)).ToList();
        if (missing.Count > 0)
        {
            throw new InvalidDataException(
                $"SDXL AutoencoderKL decoder in '{_filePath}' is incomplete (requires 14 ResBlocks + MidBlock Self-Attention). " +
                $"Missing: {string.Join(", ", missing.Take(8))}" + (missing.Count > 8 ? $" (+{missing.Count - 8} more)" : string.Empty));
        }
    }

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.Format.Channels != 4)
        {
            throw new ArgumentException($"SDXL AutoencoderKL expects 4-channel latents, got {latent.Format.Channels}.", nameof(latent));
        }

        Dictionary<string, IGpuBuffer> w = EnsureWeights();
        CompiledPlan plan = _decodeCache.GetOrAdd((latent.Height, latent.Width), key => CompileDecoder(_gpu, w, key.H, key.W));
        int imgH = latent.Height * 8, imgW = latent.Width * 8;
        int hw = imgH * imgW;
        int latElems = 4 * latent.Height * latent.Width;
        float[] unscaled = new float[latElems];
        float[] rgbNchw = new float[3 * hw];
        float[] allNhwc = new float[latent.BatchSize * hw * 3];

        for (int b = 0; b < latent.BatchSize; b++)
        {
            int srcOff = b * latElems;
            for (int i = 0; i < latElems; i++) unscaled[i] = latent.Data[srcOff + i] / ScalingFactor;
            _gpu.CopyH2D<float>(plan.DIn, unscaled);
            plan.Plan.Run();
            _gpu.CopyD2H<float>(rgbNchw, plan.DOut);
            int dstOff = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                allNhwc[dstOff + 3 * p + 0] = Math.Clamp((rgbNchw[0 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allNhwc[dstOff + 3 * p + 1] = Math.Clamp((rgbNchw[1 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allNhwc[dstOff + 3 * p + 2] = Math.Clamp((rgbNchw[2 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
            }
        }
        return new ImagePayload(latent.BatchSize, imgH, imgW, allNhwc);
    }

    private static CompiledPlan CompileDecoder(IGpuComputeService gpu, Dictionary<string, IGpuBuffer> w, int h0, int w0)
    {
        IGpuBuffer W(string key) => w.TryGetValue(key, out IGpuBuffer? buf)
            ? buf
            : throw new InvalidDataException($"SDXL AutoencoderKL decoder is missing weight '{key}'.");

        int h1 = h0 * 2, w1 = w0 * 2;
        int h2 = h1 * 2, w2 = w1 * 2;
        int h3 = h2 * 2, w3 = w2 * 2;
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dIn = AllocF32(4L * h0 * w0);
            IGpuBuffer dOut = AllocF32(3L * h3 * w3);
            long maxElems = Math.Max(Math.Max(512L * h1 * w1, 256L * h2 * w2), 256L * h3 * w3);
            IGpuBuffer dCur = AllocF32(maxElems), dT1 = AllocF32(maxElems), dT2 = AllocF32(maxElems), dShort = AllocF32(maxElems);
            IGpuBuffer dQ = AllocF32(512L * h0 * w0), dK = AllocF32(512L * h0 * w0), dV = AllocF32(512L * h0 * w0), dAttn = AllocF32(512L * h0 * w0);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void ResBlock(int seg, int ci, int co, int h, int ww, string p)
            {
                pb.AddGroupNorm(dCur, W($"{p}.norm1.weight"), W($"{p}.norm1.bias"), dT1, ci, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, W($"{p}.conv1.weight"), W($"{p}.conv1.bias"), dT2, ci, co, h, ww, 3, 1, seg);
                pb.AddGroupNorm(dT2, W($"{p}.norm2.weight"), W($"{p}.norm2.bias"), dT1, co, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, W($"{p}.conv2.weight"), W($"{p}.conv2.bias"), dT2, co, co, h, ww, 3, 1, seg);
                if (ci != co)
                {
                    pb.AddConv2d(dCur, W($"{p}.conv_shortcut.weight"), W($"{p}.conv_shortcut.bias"), dShort, ci, co, h, ww, 1, 0, seg);
                    pb.AddResidual(dShort, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
                else pb.AddResidual(dCur, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
            }
            void MidAttn(int seg, string p)
            {
                pb.AddGroupNorm(dCur, W($"{p}.group_norm.weight"), W($"{p}.group_norm.bias"), dT1, 512, h0, w0, 32, applySilu: false, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, W($"{p}.query.weight"), W($"{p}.query.bias"), dQ, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, W($"{p}.key.weight"), W($"{p}.key.bias"), dK, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, W($"{p}.value.weight"), W($"{p}.value.bias"), dV, 512, 512, h0, w0, 1, 0, seg);
                pb.AddVaeAttn(dQ, dK, dV, dAttn, 512, h0 * w0, seg);
                pb.AddConv2d(dAttn, W($"{p}.proj_attn.weight"), W($"{p}.proj_attn.bias"), dT2, 512, 512, h0, w0, 1, 0, seg);
                pb.AddResidual(dCur, dT2, dCur, 512L * h0 * w0, seg, GpuDType.F32);
            }
            void Up(int seg, int c, int h, int ww, string p)
            {
                pb.AddUpsample2x(dCur, dT1, c, h, ww, seg);
                pb.AddConv2d(dT1, W($"{p}.weight"), W($"{p}.bias"), dCur, c, c, h * 2, ww * 2, 3, 1, seg);
            }

            pb.AddConv2d(dIn, W("post_quant_conv.weight"), W("post_quant_conv.bias"), dT1, 4, 4, h0, w0, 1, 0, 0);
            pb.AddConv2d(dT1, W("decoder.conv_in.weight"), W("decoder.conv_in.bias"), dCur, 4, 512, h0, w0, 3, 1, 0);
            ResBlock(0, 512, 512, h0, w0, "decoder.mid_block.resnets.0");
            MidAttn(0, "decoder.mid_block.attentions.0");
            ResBlock(0, 512, 512, h0, w0, "decoder.mid_block.resnets.1");

            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.0");
            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.1");
            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.2");
            Up(1, 512, h0, w0, "decoder.up_blocks.0.upsamplers.0.conv");

            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.0");
            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.1");
            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.2");
            Up(2, 512, h1, w1, "decoder.up_blocks.1.upsamplers.0.conv");

            ResBlock(3, 512, 256, h2, w2, "decoder.up_blocks.2.resnets.0");
            ResBlock(3, 256, 256, h2, w2, "decoder.up_blocks.2.resnets.1");
            ResBlock(3, 256, 256, h2, w2, "decoder.up_blocks.2.resnets.2");
            Up(3, 256, h2, w2, "decoder.up_blocks.2.upsamplers.0.conv");

            ResBlock(4, 256, 128, h3, w3, "decoder.up_blocks.3.resnets.0");
            ResBlock(4, 128, 128, h3, w3, "decoder.up_blocks.3.resnets.1");
            ResBlock(4, 128, 128, h3, w3, "decoder.up_blocks.3.resnets.2");
            pb.AddGroupNorm(dCur, W("decoder.conv_norm_out.weight"), W("decoder.conv_norm_out.bias"), dT1, 128, h3, w3, 32, applySilu: true, eps: 1e-6f, segmentId: 4);
            pb.AddConv2d(dT1, W("decoder.conv_out.weight"), W("decoder.conv_out.bias"), dOut, 128, 3, h3, w3, 3, 1, 4);

            return new CompiledPlan(pb.Compile(enableCudaGraph: true), owned, dIn, dOut);
        }
        catch
        {
            foreach (IGpuBuffer b in owned) b.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decodeCache.Dispose();
        foreach (KeyValuePair<string, IGpuBuffer> kv in _f32Weights)
        {
            if (_weights is null || !_weights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _weights.GetWeight(kv.Key)))
            {
                kv.Value.Dispose();
            }
        }
        _f32Weights.Clear();
        _weightShapes.Clear();
        _weights?.Dispose();
        _weights = null;
    }

    private sealed class CompiledPlan(IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dIn, IGpuBuffer dOut) : IDisposable
    {
        public IGpuPlan Plan => plan;
        public IGpuBuffer DIn => dIn;
        public IGpuBuffer DOut => dOut;
        public void Dispose() { plan.Dispose(); foreach (IGpuBuffer b in owned) b.Dispose(); }
    }
}
