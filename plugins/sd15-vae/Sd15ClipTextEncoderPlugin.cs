using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Standalone zero-core-code Stable Diffusion 1.5 CLIP ViT-L/14 Text Encoder (<c>text_encoder/model.fp16.safetensors</c>)
/// implemented 100% through <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO references to
/// <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Models.*</c> (AGENTS.md A-03, Audit H01).
/// </summary>
public sealed class Sd15ClipTextEncoderProvider : ITextEncoderFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sd15_clip_vit_l14_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "diffusers_sd15_clip_vit_l14_v1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Standalone zero-core-code SD 1.5 CLIP ViT-L/14 12-layer causal text encoder running 100% via MxEngine.Nodes.Sdk.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("text_model.embeddings.token_embedding.weight") &&
               probe.HasTensor("text_model.embeddings.position_embedding.weight") &&
               probe.HasTensor("text_model.encoder.layers.11.mlp.fc2.weight") &&
               probe.HasTensor("text_model.final_layer_norm.weight");
    }

    /// <inheritdoc />
    public ITextEncoderHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("Sd15ClipTextEncoderProvider requires IGpuComputeService from host.");
        return new Sd15ClipTextEncoderHandle(gpu, context.FilePath);
    }
}

/// <summary>Node allowing explicit loading of an SD 1.5 CLIP ViT-L/14 text encoder checkpoint via the plugin SDK.</summary>
public sealed class Sd15ClipLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sd15.clip_loader";
    /// <inheritdoc />
    public override string DisplayName => "SD 1.5 CLIP Text Encoder Loader (Plugin)";
    /// <inheritdoc />
    public override string Category => "SD 1.5 (Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("clip_path", PortTypes.Text, DefaultValue: "model.fp16.safetensors", AssetRoot: "text_encoders"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("clip", PortTypes.TextEncoder)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("clip_path");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["clip"] = new Sd15ClipTextEncoderHandle(gpu, path) };
    }
}

/// <summary>
/// Full GPU CUDA Graph Stable Diffusion 1.5 CLIP ViT-L/14 Text Encoder (12 layers, hidden=768, 12 heads,
/// headDim=64, MLP=3072, causal attention, seqLen=77) running 100% through <see cref="IGpuComputeService"/> (Audit H01).
/// </summary>
public sealed class Sd15ClipTextEncoderHandle : ITextEncoderHandle, IDisposable
{
    /// <summary>Fixed CLIP prompt sequence length (77 tokens).</summary>
    public const int SeqLen = 77;
    /// <summary>CLIP ViT-L/14 hidden size (768).</summary>
    public const int HiddenDim = 768;
    /// <summary>CLIP ViT-L/14 attention heads (12).</summary>
    public const int NumHeads = 12;
    /// <summary>Per-head dimension (64).</summary>
    public const int HeadDim = 64;
    /// <summary>CLIP ViT-L/14 MLP intermediate size (3072).</summary>
    public const int MlpDim = 3072;
    /// <summary>Number of Transformer encoder layers (12).</summary>
    public const int NumLayers = 12;
    /// <summary>CLIP vocabulary size (49408).</summary>
    public const int VocabSize = 49408;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly ClipBpeTokenizer _tokenizer;
    private IGpuWeightStore? _rawWeights;
    private readonly Dictionary<string, IGpuBuffer> _bf16Weights = new(StringComparer.Ordinal);
    private CompiledClipPlan? _compiled;
    private bool _disposed;

    /// <summary>Creates a standalone SD 1.5 CLIP ViT-L/14 text encoder handle.</summary>
    public Sd15ClipTextEncoderHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _tokenizer = ClipBpeTokenizer.TryLoadAdjacent(filePath);
    }

    /// <inheritdoc />
    public string Fingerprint => _rawWeights?.Fingerprint ?? $"sd15_clip_plugin:{Path.GetFileName(_filePath)}";

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int[] tokenIds = _tokenizer.Encode(prompt ?? string.Empty, SeqLen);
        CompiledClipPlan plan = EnsureCompiled();
        _gpu.CopyH2D<int>(plan.DTokenIds, tokenIds);
        plan.Plan.Run();

        ushort[] hidden = new ushort[SeqLen * HiddenDim];
        _gpu.CopyD2H<ushort>(hidden, plan.DOut);
        byte[] mask = new byte[SeqLen];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(SeqLen, HiddenDim, hidden, mask);
    }

    private CompiledClipPlan EnsureCompiled()
    {
        if (_compiled is not null) return _compiled;

        _gpu.RequestVramHeadroom(512UL * 1024UL * 1024UL);
        _rawWeights = _gpu.LoadSafeTensors(_filePath);
        foreach (string name in _rawWeights.TensorNames)
        {
            if (!name.StartsWith("text_model.", StringComparison.Ordinal)) continue;
            GpuTensorInfo info = _rawWeights.GetTensorInfo(name);
            IGpuBuffer raw = _rawWeights.GetWeight(name);
            if (info.DType == GpuDType.Bf16)
            {
                _bf16Weights[name] = raw;
            }
            else if (info.DType == GpuDType.F16)
            {
                int count = checked((int)(info.ByteLength / 2));
                Half[] h = new Half[count];
                _gpu.CopyD2H<Half>(h, raw);
                ushort[] bf = new ushort[count];
                for (int i = 0; i < count; i++) bf[i] = DiffusionMath.FloatToBf16((float)h[i]);
                IGpuBuffer dBf = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * 2UL);
                _gpu.CopyH2D<ushort>(dBf, bf);
                _bf16Weights[name] = dBf;
            }
            else if (info.DType == GpuDType.F32)
            {
                int count = checked((int)(info.ByteLength / 4));
                float[] f = new float[count];
                _gpu.CopyD2H<float>(f, raw);
                ushort[] bf = new ushort[count];
                for (int i = 0; i < count; i++) bf[i] = DiffusionMath.FloatToBf16(f[i]);
                IGpuBuffer dBf = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * 2UL);
                _gpu.CopyH2D<ushort>(dBf, bf);
                _bf16Weights[name] = dBf;
            }
        }

        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocAct(ulong bytes) { IGpuBuffer b = _gpu.Alloc(GpuMemoryPool.Activation, bytes); owned.Add(b); return b; }

        try
        {
            const ulong bf = 2UL;
            IGpuBuffer dTokenIds = AllocAct((ulong)SeqLen * sizeof(int));
            IGpuBuffer dPosIds = AllocAct((ulong)SeqLen * sizeof(int));
            int[] posHost = new int[SeqLen];
            for (int i = 0; i < SeqLen; i++) posHost[i] = i;
            _gpu.CopyH2D<int>(dPosIds, posHost);

            IGpuBuffer dX = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dPos = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dNorm = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dQ = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dK = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dV = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dAttn = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dProj = AllocAct((ulong)SeqLen * HiddenDim * bf);
            IGpuBuffer dMlp = AllocAct((ulong)SeqLen * MlpDim * bf);
            IGpuBuffer dOut = AllocAct((ulong)SeqLen * HiddenDim * bf);

            using IGpuPlanBuilder pb = _gpu.CreatePlanBuilder();
            pb.AddEmbedBf16(dTokenIds, _bf16Weights["text_model.embeddings.token_embedding.weight"], dX, SeqLen, HiddenDim, VocabSize, segmentId: 0);
            pb.AddEmbedBf16(dPosIds, _bf16Weights["text_model.embeddings.position_embedding.weight"], dPos, SeqLen, HiddenDim, SeqLen, segmentId: 0);
            pb.AddResidual(dX, dPos, dX, (long)SeqLen * HiddenDim, segmentId: 0);

            for (int l = 0; l < NumLayers; l++)
            {
                string lp = $"text_model.encoder.layers.{l}";
                int seg = l + 1;
                pb.AddLayerNorm(dX, dNorm, SeqLen, HiddenDim, eps: 1e-5f,
                    weight: _bf16Weights[$"{lp}.layer_norm1.weight"],
                    bias: _bf16Weights[$"{lp}.layer_norm1.bias"], segmentId: seg);

                pb.AddGemm(dNorm, _bf16Weights[$"{lp}.self_attn.q_proj.weight"], dQ, SeqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddAddBias(dQ, _bf16Weights[$"{lp}.self_attn.q_proj.bias"], dQ, SeqLen, HiddenDim, seg);
                pb.AddGemm(dNorm, _bf16Weights[$"{lp}.self_attn.k_proj.weight"], dK, SeqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddAddBias(dK, _bf16Weights[$"{lp}.self_attn.k_proj.bias"], dK, SeqLen, HiddenDim, seg);
                pb.AddGemm(dNorm, _bf16Weights[$"{lp}.self_attn.v_proj.weight"], dV, SeqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddAddBias(dV, _bf16Weights[$"{lp}.self_attn.v_proj.bias"], dV, SeqLen, HiddenDim, seg);

                pb.AddGqaSdpa(dQ, dK, dV, dAttn, SeqLen, NumHeads, NumHeads, HeadDim, isCausal: true, segmentId: seg);

                pb.AddGemm(dAttn, _bf16Weights[$"{lp}.self_attn.out_proj.weight"], dProj, SeqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddAddBias(dProj, _bf16Weights[$"{lp}.self_attn.out_proj.bias"], dProj, SeqLen, HiddenDim, seg);
                pb.AddResidual(dX, dProj, dX, (long)SeqLen * HiddenDim, seg);

                pb.AddLayerNorm(dX, dNorm, SeqLen, HiddenDim, eps: 1e-5f,
                    weight: _bf16Weights[$"{lp}.layer_norm2.weight"],
                    bias: _bf16Weights[$"{lp}.layer_norm2.bias"], segmentId: seg);

                pb.AddGemm(dNorm, _bf16Weights[$"{lp}.mlp.fc1.weight"], dMlp, SeqLen, MlpDim, HiddenDim, segmentId: seg);
                pb.AddAddBias(dMlp, _bf16Weights[$"{lp}.mlp.fc1.bias"], dMlp, SeqLen, MlpDim, seg);
                pb.AddGelu(dMlp, dMlp, (long)SeqLen * MlpDim, seg);
                pb.AddGemm(dMlp, _bf16Weights[$"{lp}.mlp.fc2.weight"], dProj, SeqLen, HiddenDim, MlpDim, segmentId: seg);
                pb.AddAddBias(dProj, _bf16Weights[$"{lp}.mlp.fc2.bias"], dProj, SeqLen, HiddenDim, seg);
                pb.AddResidual(dX, dProj, dX, (long)SeqLen * HiddenDim, seg);
            }

            pb.AddLayerNorm(dX, dOut, SeqLen, HiddenDim, eps: 1e-5f,
                weight: _bf16Weights["text_model.final_layer_norm.weight"],
                bias: _bf16Weights["text_model.final_layer_norm.bias"], segmentId: NumLayers + 1);

            _compiled = new CompiledClipPlan(pb.Compile(enableCudaGraph: true), owned, dTokenIds, dOut);
            return _compiled;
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
        _compiled?.Dispose();
        _compiled = null;
        foreach (KeyValuePair<string, IGpuBuffer> kv in _bf16Weights)
        {
            if (_rawWeights is null || !_rawWeights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _rawWeights.GetWeight(kv.Key)))
            {
                kv.Value.Dispose();
            }
        }
        _bf16Weights.Clear();
        _rawWeights?.Dispose();
        _rawWeights = null;
    }

    private sealed class CompiledClipPlan(IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dTokenIds, IGpuBuffer dOut) : IDisposable
    {
        public IGpuPlan Plan => plan;
        public IGpuBuffer DTokenIds => dTokenIds;
        public IGpuBuffer DOut => dOut;
        public void Dispose() { plan.Dispose(); foreach (IGpuBuffer b in owned) b.Dispose(); }
    }

    /// <summary>Pure-.NET OpenAI CLIP byte-level BPE tokenizer reading standard HuggingFace <c>vocab.json</c> + <c>merges.txt</c>.</summary>
    private sealed class ClipBpeTokenizer
    {
        private const int BosId = 49406;
        private const int EosId = 49407;
        private static readonly Regex s_pat = new(
            @"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            RegexOptions.Compiled | RegexOptions.IgnoreCase);

        private readonly Dictionary<string, int> _vocab;
        private readonly Dictionary<(string, string), int> _bpeRanks;
        private readonly Dictionary<byte, char> _byteEncoder;

        private ClipBpeTokenizer(Dictionary<string, int> vocab, Dictionary<(string, string), int> bpeRanks)
        {
            _vocab = vocab;
            _bpeRanks = bpeRanks;
            _byteEncoder = BuildBytesToUnicode();
        }

        public static ClipBpeTokenizer TryLoadAdjacent(string modelPath)
        {
            string? dir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
            string[] candidates =
            [
                dir ?? string.Empty,
                dir is not null ? Path.Combine(Directory.GetParent(dir)?.FullName ?? dir, "tokenizer") : string.Empty,
            ];
            foreach (string cand in candidates)
            {
                if (string.IsNullOrEmpty(cand)) continue;
                string vocabPath = Path.Combine(cand, "vocab.json");
                string mergesPath = Path.Combine(cand, "merges.txt");
                if (File.Exists(vocabPath) && File.Exists(mergesPath))
                {
                    Dictionary<string, int> vocab = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath, Encoding.UTF8))
                        ?? new Dictionary<string, int>(StringComparer.Ordinal);
                    var ranks = new Dictionary<(string, string), int>();
                    int rank = 0;
                    foreach (string raw in File.ReadLines(mergesPath, Encoding.UTF8))
                    {
                        if (string.IsNullOrWhiteSpace(raw) || raw.StartsWith('#')) continue;
                        int sp = raw.IndexOf(' ');
                        if (sp <= 0) continue;
                        ranks[(raw[..sp], raw[(sp + 1)..])] = rank++;
                    }
                    return new ClipBpeTokenizer(vocab, ranks);
                }
            }
            return new ClipBpeTokenizer(new Dictionary<string, int>(StringComparer.Ordinal), new Dictionary<(string, string), int>());
        }

        public int[] Encode(string text, int maxLen)
        {
            int[] ids = new int[maxLen];
            Array.Fill(ids, EosId);
            ids[0] = BosId;
            if (string.IsNullOrWhiteSpace(text) || _vocab.Count == 0) return ids;

            string cleaned = Regex.Replace(text.Trim(), @"\s+", " ").ToLowerInvariant();
            int pos = 1;
            foreach (Match m in s_pat.Matches(cleaned))
            {
                if (pos >= maxLen - 1) break;
                byte[] utf8 = Encoding.UTF8.GetBytes(m.Value);
                var sb = new StringBuilder(utf8.Length);
                foreach (byte b in utf8) sb.Append(_byteEncoder[b]);
                foreach (string tok in Bpe(sb.ToString()))
                {
                    if (pos >= maxLen - 1) break;
                    if (_vocab.TryGetValue(tok, out int id)) ids[pos++] = id;
                }
            }
            if (pos < maxLen) ids[pos] = EosId;
            return ids;
        }

        private List<string> Bpe(string token)
        {
            if (token.Length == 0) return [];
            var word = new List<string>(token.Length);
            for (int i = 0; i < token.Length - 1; i++) word.Add(token[i].ToString());
            word.Add(token[^1] + "</w>");

            while (word.Count > 1)
            {
                int bestRank = int.MaxValue;
                (string First, string Second) bestPair = default;
                for (int i = 0; i < word.Count - 1; i++)
                {
                    var pair = (word[i], word[i + 1]);
                    if (_bpeRanks.TryGetValue(pair, out int r) && r < bestRank)
                    {
                        bestRank = r;
                        bestPair = pair;
                    }
                }
                if (bestRank == int.MaxValue) break;

                var next = new List<string>(word.Count);
                int idx = 0;
                while (idx < word.Count)
                {
                    if (idx < word.Count - 1 && word[idx] == bestPair.First && word[idx + 1] == bestPair.Second)
                    {
                        next.Add(bestPair.First + bestPair.Second);
                        idx += 2;
                    }
                    else
                    {
                        next.Add(word[idx]);
                        idx++;
                    }
                }
                word = next;
            }
            return word;
        }

        private static Dictionary<byte, char> BuildBytesToUnicode()
        {
            var bs = new List<int>();
            for (int i = '!'; i <= '~'; i++) bs.Add(i);
            for (int i = 0xA1; i <= 0xAC; i++) bs.Add(i);
            for (int i = 0xAE; i <= 0xFF; i++) bs.Add(i);
            var cs = new List<int>(bs);
            int n = 0;
            for (int b = 0; b < 256; b++)
            {
                if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n++); }
            }
            var map = new Dictionary<byte, char>(256);
            for (int i = 0; i < bs.Count; i++) map[(byte)bs[i]] = (char)cs[i];
            return map;
        }
    }
}
