using System.Globalization;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Standalone zero-core-code Stable Diffusion 1.5 CLIP ViT-L/14 Text Encoder supporting both Diffusers
/// (<c>text_encoder/model.fp16.safetensors</c>) and single-file Civitai/A1111 checkpoints
/// (<c>cond_stage_model.transformer.text_model.*</c>), compiled declaratively from
/// <c>graphs/sd15_clip_vit_l14.mxgraph.json</c> via <see cref="MxGraphPlanCompiler"/> with strict vocabulary
/// validation, <c>(word:weight)</c> emphasis weighting, and <c>&gt;77</c>-token multi-chunk encoding (Audit H01, I02).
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
    public string StatusNote => "Standalone zero-core-code SD 1.5 CLIP ViT-L/14 executed via Declarative MxGraph v1 with strict vocab, prompt weighting & multi-chunk support.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        bool diffusers = probe.HasTensor("text_model.embeddings.token_embedding.weight") &&
                         probe.HasTensor("text_model.embeddings.position_embedding.weight") &&
                         probe.HasTensor("text_model.encoder.layers.11.mlp.fc2.weight") &&
                         probe.HasTensor("text_model.final_layer_norm.weight");
        bool singleFile = probe.HasTensor("cond_stage_model.transformer.text_model.embeddings.token_embedding.weight") &&
                          probe.HasTensor("cond_stage_model.transformer.text_model.encoder.layers.11.mlp.fc2.weight");
        return diffusers || singleFile;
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
        new("tokenizer_dir", PortTypes.Text, Optional: true, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("clip", PortTypes.TextEncoder)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("clip_path");
        string? tokDir = context.TryGetInput<string>("tokenizer_dir", out string? td) && !string.IsNullOrWhiteSpace(td) ? td : null;
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["clip"] = new Sd15ClipTextEncoderHandle(gpu, path, tokDir) };
    }
}

/// <summary>
/// Full GPU CUDA Graph Stable Diffusion 1.5 CLIP ViT-L/14 Text Encoder (12 layers, hidden=768, 12 heads,
/// headDim=64, MLP=3072, causal attention) compiled declaratively from <c>sd15_clip_vit_l14.mxgraph.json</c>
/// (Audit H01, I02). Supports strict vocabulary loading (throws <see cref="FileNotFoundException"/> if missing),
/// <c>(word:1.2)</c> / <c>((word))</c> / <c>[word]</c> prompt weighting, and multi-chunk prompts (&gt;77 tokens).
/// </summary>
public sealed class Sd15ClipTextEncoderHandle : ITextEncoderHandle, IDisposable
{
    /// <summary>Fixed per-chunk CLIP prompt sequence length (77 tokens).</summary>
    public const int SeqLen = 77;
    /// <summary>CLIP ViT-L/14 hidden size (768).</summary>
    public const int HiddenDim = 768;

    private const string EmbeddedGraphResource = "MxEngine.Plugins.Sd15Vae.graphs.sd15_clip_vit_l14.mxgraph.json";

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private readonly ClipBpeTokenizer _tokenizer;
    private IGpuWeightStore? _rawWeights;
    private readonly Dictionary<string, IGpuBuffer> _bf16Weights = new(StringComparer.Ordinal);
    private IGpuCompiledMxGraph? _compiledGraph;
    private ushort[]? _cachedEmptyChunkBf16;
    private bool _disposed;

    /// <summary>Creates a standalone SD 1.5 CLIP ViT-L/14 text encoder handle.</summary>
    /// <exception cref="FileNotFoundException">Thrown if <c>vocab.json</c> / <c>merges.txt</c> cannot be located (Audit I02: zero silent fallback!).</exception>
    public Sd15ClipTextEncoderHandle(IGpuComputeService gpu, string filePath, string? tokenizerDirectory = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        _tokenizer = ClipBpeTokenizer.LoadStrict(filePath, tokenizerDirectory);
    }

    /// <inheritdoc />
    public string Fingerprint => _rawWeights?.Fingerprint ?? $"sd15_clip_plugin:{Path.GetFileName(_filePath)}";

    /// <summary>Gets whether the active CLIP encoder graph was compiled declaratively via <see cref="MxGraphPlanCompiler"/>.</summary>
    public bool CompiledFromDeclarativeMxGraph => _compiledGraph is not null;

    /// <inheritdoc />
    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        List<(int[] TokenIds, float[] TokenWeights)> chunks = _tokenizer.EncodeWeightedChunks(prompt ?? string.Empty, SeqLen);
        IGpuCompiledMxGraph graph = EnsureCompiled();
        IGpuBuffer dTokenIds = graph.GetBuffer("token_ids");
        IGpuBuffer dOut = graph.GetBuffer("out");

        int totalSeq = chunks.Count * SeqLen;
        ushort[] allHidden = new ushort[totalSeq * HiddenDim];
        ushort[] chunkHidden = new ushort[SeqLen * HiddenDim];

        for (int c = 0; c < chunks.Count; c++)
        {
            (int[] ids, float[] weights) = chunks[c];
            _gpu.CopyH2D<int>(dTokenIds, ids);
            graph.Run();
            _gpu.CopyD2H<ushort>(chunkHidden, dOut);

            // Apply A1111/ComfyUI per-token emphasis weights with mean-norm preservation when any weight != 1.0
            bool hasEmphasis = false;
            for (int t = 0; t < SeqLen; t++)
            {
                if (MathF.Abs(weights[t] - 1.0f) > 1e-4f) { hasEmphasis = true; break; }
            }
            if (hasEmphasis)
            {
                ApplyMeanPreservingWeights(chunkHidden, weights);
            }

            Array.Copy(chunkHidden, 0, allHidden, c * SeqLen * HiddenDim, SeqLen * HiddenDim);
        }

        // P0-4: cache canonical empty-prompt 77-token chunk so unequal positive/negative prompts can pad with
        // real CLIP empty-chunk embeddings rather than zero vectors or truncated/corrupted buffers.
        if (string.IsNullOrEmpty(prompt) && chunks.Count == 1)
        {
            _cachedEmptyChunkBf16 ??= (ushort[])allHidden.Clone();
        }
        else if (_cachedEmptyChunkBf16 is null)
        {
            List<(int[] TokenIds, float[] TokenWeights)> emptyChunks = _tokenizer.EncodeWeightedChunks(string.Empty, SeqLen);
            _gpu.CopyH2D<int>(dTokenIds, emptyChunks[0].TokenIds);
            graph.Run();
            ushort[] emptyBuf = new ushort[SeqLen * HiddenDim];
            _gpu.CopyD2H<ushort>(emptyBuf, dOut);
            _cachedEmptyChunkBf16 = emptyBuf;
        }

        byte[] mask = new byte[totalSeq];
        Array.Fill(mask, (byte)1);
        return new ConditioningPayload(totalSeq, HiddenDim, allHidden, mask, new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["empty_chunk_bf16"] = _cachedEmptyChunkBf16,
            ["chunk_tokens"] = SeqLen,
        });
    }

    private static void ApplyMeanPreservingWeights(ushort[] hiddenBf16, float[] weights)
    {
        double origSum = 0.0;
        double newSum = 0.0;
        float[] tmp = new float[hiddenBf16.Length];
        for (int t = 0; t < SeqLen; t++)
        {
            float w = weights[t];
            int row = t * HiddenDim;
            for (int d = 0; d < HiddenDim; d++)
            {
                float v = DiffusionMath.Bf16ToFloat(hiddenBf16[row + d]);
                origSum += Math.Abs(v);
                float scaled = v * w;
                tmp[row + d] = scaled;
                newSum += Math.Abs(scaled);
            }
        }
        float normFactor = newSum > 1e-6 ? (float)(origSum / newSum) : 1.0f;
        for (int i = 0; i < tmp.Length; i++)
        {
            hiddenBf16[i] = DiffusionMath.FloatToBf16(tmp[i] * normFactor);
        }
    }

    private IGpuCompiledMxGraph EnsureCompiled()
    {
        if (_compiledGraph is not null) return _compiledGraph;

        _gpu.RequestVramHeadroom(512UL * 1024UL * 1024UL);
        _rawWeights = _gpu.LoadSafeTensors(_filePath, static k => Sd15CheckpointKeyMapper.MapClipKey(k) is not null);
        foreach (string rawName in _rawWeights.TensorNames)
        {
            string? canonical = Sd15CheckpointKeyMapper.MapClipKey(rawName);
            if (canonical is null) continue;
            GpuTensorInfo info = _rawWeights.GetTensorInfo(rawName);
            IGpuBuffer raw = _rawWeights.GetWeight(rawName);
            if (info.DType == GpuDType.Bf16)
            {
                _bf16Weights[canonical] = raw;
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
                _bf16Weights[canonical] = dBf;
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
                _bf16Weights[canonical] = dBf;
            }
        }

        // Audit I02: load declarative MxGraph v1 topology from embedded JSON and compile straight into a CUDA Graph!
        MxGraphDocument doc = LoadEmbeddedClipGraph();
        IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(
            _gpu,
            doc,
            weights: _rawWeights,
            weightOverrides: _bf16Weights,
            enableCudaGraph: true);

        int[] posHost = new int[SeqLen];
        for (int i = 0; i < SeqLen; i++) posHost[i] = i;
        _gpu.CopyH2D<int>(compiled.GetBuffer("pos_ids"), posHost);

        _compiledGraph = compiled;
        return _compiledGraph;
    }

    /// <summary>Loads the declarative <c>sd15_clip_vit_l14.mxgraph.json</c> IR document embedded in this plugin.</summary>
    public static MxGraphDocument LoadEmbeddedClipGraph()
    {
        Assembly asm = typeof(Sd15ClipTextEncoderHandle).Assembly;
        using Stream stream = asm.GetManifestResourceStream(EmbeddedGraphResource)
            ?? throw new FileNotFoundException($"Embedded MxGraph resource '{EmbeddedGraphResource}' not found.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return MxGraphDocument.Parse(reader.ReadToEnd());
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _compiledGraph?.Dispose();
        _compiledGraph = null;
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

    /// <summary>
    /// Strict pure-.NET OpenAI CLIP byte-level BPE tokenizer reading HuggingFace <c>vocab.json</c> + <c>merges.txt</c>,
    /// supporting A1111/ComfyUI <c>(word:1.2)</c> / <c>((word))</c> / <c>[word]</c> emphasis and multi-chunk prompts (Audit I02).
    /// </summary>
    internal sealed class ClipBpeTokenizer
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

        public static ClipBpeTokenizer LoadStrict(string modelPath, string? explicitTokenizerDir = null)
        {
            string? dir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
            string? envTokDir = Environment.GetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR");
            var candidates = new List<string>();
            if (!string.IsNullOrWhiteSpace(explicitTokenizerDir)) candidates.Add(explicitTokenizerDir);
            if (!string.IsNullOrWhiteSpace(dir))
            {
                candidates.Add(dir);
                candidates.Add(Path.Combine(dir, "tokenizer"));
                string? parent = Directory.GetParent(dir)?.FullName;
                if (!string.IsNullOrWhiteSpace(parent)) candidates.Add(Path.Combine(parent, "tokenizer"));
            }
            if (!string.IsNullOrWhiteSpace(envTokDir)) candidates.Add(envTokDir);

            foreach (string cand in candidates)
            {
                string vocabPath = Path.Combine(cand, "vocab.json");
                string mergesPath = Path.Combine(cand, "merges.txt");
                if (File.Exists(vocabPath) && File.Exists(mergesPath))
                {
                    Dictionary<string, int> vocab = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath, Encoding.UTF8))
                        ?? throw new InvalidDataException($"CLIP vocab.json at '{vocabPath}' is empty or invalid.");
                    if (vocab.Count == 0)
                    {
                        throw new InvalidDataException($"CLIP vocab.json at '{vocabPath}' contains 0 tokens.");
                    }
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

            // Audit I02: NEVER silently fall back to an empty vocabulary! Fail loudly with actionable diagnostics.
            throw new FileNotFoundException(
                $"CLIP tokenizer files (vocab.json + merges.txt) not found for '{modelPath}'. " +
                $"Searched: [{string.Join(", ", candidates)}]. Pass tokenizer_dir or set MXENGINE_CLIP_TOKENIZER_DIR.",
                Path.Combine(dir ?? string.Empty, "vocab.json"));
        }

        /// <summary>Parses <c>(word:1.2)</c>, <c>((word))</c>, and <c>[word]</c> emphasis spans into weighted segments.</summary>
        internal static List<(string Text, float Weight)> ParsePromptWeights(string prompt)
        {
            var result = new List<(string Text, float Weight)>();
            if (string.IsNullOrWhiteSpace(prompt)) return result;

            var weightStack = new Stack<float>();
            var startIndexStack = new Stack<int>();
            var cur = new StringBuilder();

            float CurrentWeight()
            {
                float w = 1.0f;
                foreach (float f in weightStack) w *= f;
                return w;
            }

            void FlushCurrent()
            {
                if (cur.Length > 0)
                {
                    result.Add((cur.ToString(), CurrentWeight()));
                    cur.Clear();
                }
            }

            for (int i = 0; i < prompt.Length; i++)
            {
                char ch = prompt[i];
                if (ch == '\\' && i + 1 < prompt.Length)
                {
                    cur.Append(prompt[++i]);
                }
                else if (ch == '(')
                {
                    FlushCurrent();
                    startIndexStack.Push(result.Count);
                    weightStack.Push(1.1f);
                }
                else if (ch == '[')
                {
                    FlushCurrent();
                    startIndexStack.Push(result.Count);
                    weightStack.Push(1.0f / 1.1f);
                }
                else if (ch == ')' && weightStack.Count > 0)
                {
                    string segText = cur.ToString();
                    cur.Clear();
                    float explicitWeight = 1.1f;
                    int colonIdx = segText.LastIndexOf(':');
                    if (colonIdx > 0 &&
                        float.TryParse(segText[(colonIdx + 1)..].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float parsedW))
                    {
                        segText = segText[..colonIdx];
                        explicitWeight = Math.Clamp(parsedW, 0.05f, 5.0f);
                        float prevMul = weightStack.Pop();
                        int groupStart = startIndexStack.Pop();
                        float ratio = explicitWeight / prevMul;
                        for (int k = groupStart; k < result.Count; k++)
                        {
                            result[k] = (result[k].Text, result[k].Weight * ratio);
                        }
                        if (segText.Length > 0) result.Add((segText, CurrentWeight() * explicitWeight));
                        continue;
                    }
                    if (segText.Length > 0) result.Add((segText, CurrentWeight()));
                    weightStack.Pop();
                    startIndexStack.Pop();
                }
                else if (ch == ']' && weightStack.Count > 0)
                {
                    FlushCurrent();
                    weightStack.Pop();
                    startIndexStack.Pop();
                }
                else
                {
                    cur.Append(ch);
                }
            }
            FlushCurrent();
            return result;
        }

        public List<(int[] TokenIds, float[] TokenWeights)> EncodeWeightedChunks(string text, int chunkSize)
        {
            int contentLimit = chunkSize - 2; // 75 content tokens + BOS + EOS
            var flatTokens = new List<(int Id, float Weight)>();

            foreach ((string segText, float segWeight) in ParsePromptWeights(text))
            {
                string cleaned = Regex.Replace(segText.Trim(), @"\s+", " ").ToLowerInvariant();
                if (cleaned.Length == 0) continue;
                foreach (Match m in s_pat.Matches(cleaned))
                {
                    byte[] utf8 = Encoding.UTF8.GetBytes(m.Value);
                    var sb = new StringBuilder(utf8.Length);
                    foreach (byte b in utf8) sb.Append(_byteEncoder[b]);
                    foreach (string tok in Bpe(sb.ToString()))
                    {
                        if (_vocab.TryGetValue(tok, out int id))
                        {
                            flatTokens.Add((id, segWeight));
                        }
                    }
                }
            }

            int numChunks = Math.Max(1, (flatTokens.Count + contentLimit - 1) / contentLimit);
            var chunks = new List<(int[] TokenIds, float[] TokenWeights)>(numChunks);
            for (int c = 0; c < numChunks; c++)
            {
                int[] ids = new int[chunkSize];
                float[] ws = new float[chunkSize];
                Array.Fill(ids, EosId);
                Array.Fill(ws, 1.0f);
                ids[0] = BosId;

                int start = c * contentLimit;
                int take = Math.Min(contentLimit, Math.Max(0, flatTokens.Count - start));
                for (int i = 0; i < take; i++)
                {
                    ids[1 + i] = flatTokens[start + i].Id;
                    ws[1 + i] = flatTokens[start + i].Weight;
                }
                ids[1 + take] = EosId;
                chunks.Add((ids, ws));
            }
            return chunks;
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

                var merged = new List<string>(word.Count);
                int idx = 0;
                while (idx < word.Count)
                {
                    if (idx < word.Count - 1 && word[idx] == bestPair.First && word[idx + 1] == bestPair.Second)
                    {
                        merged.Add(bestPair.First + bestPair.Second);
                        idx += 2;
                    }
                    else
                    {
                        merged.Add(word[idx]);
                        idx++;
                    }
                }
                word = merged;
            }
            return word;
        }

        private static Dictionary<byte, char> BuildBytesToUnicode()
        {
            var bs = new List<int>();
            for (int b = '!'; b <= '~'; b++) bs.Add(b);
            for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);
            for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);
            var cs = new List<int>(bs);
            int n = 0;
            for (int b = 0; b < 256; b++)
            {
                if (!bs.Contains(b))
                {
                    bs.Add(b);
                    cs.Add(256 + n++);
                }
            }
            var map = new Dictionary<byte, char>(256);
            for (int i = 0; i < bs.Count; i++) map[(byte)bs[i]] = (char)cs[i];
            return map;
        }
    }
}
