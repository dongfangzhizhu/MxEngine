using System.Text;
using System.Text.Json;

namespace MxEngine.Tokenizers;

/// <summary>
/// Pure-managed, zero-dependency Byte-Level BPE Tokenizer compatible with HuggingFace <c>tokenizer.json</c>
/// (Qwen3.5, Qwen2, Llama, CLIP, etc. — AGENTS.md A-41, D-03, C-06).
/// </summary>
public sealed class BpeTokenizer
{
    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _idToToken;
    private readonly Dictionary<(string Left, string Right), int> _mergeRanks;
    private readonly Dictionary<string, int> _specialTokens;
    private readonly string[] _orderedSpecialTokens;
    private static readonly char[] s_byteToUnicode = BuildByteToUnicodeTable();
    private static readonly Dictionary<char, byte> s_unicodeToByte = BuildUnicodeToByteTable(s_byteToUnicode);

    /// <summary>Gets the total vocabulary size.</summary>
    public int VocabSize => _vocab.Count;

    /// <summary>Initializes a BPE tokenizer from vocabulary, merges, and special tokens.</summary>
    public BpeTokenizer(
        IReadOnlyDictionary<string, int> vocab,
        IEnumerable<(string Left, string Right)> merges,
        IReadOnlyDictionary<string, int>? specialTokens = null)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        ArgumentNullException.ThrowIfNull(merges);

        _vocab = new Dictionary<string, int>(vocab, StringComparer.Ordinal);
        _idToToken = new Dictionary<int, string>(_vocab.Count);
        foreach (KeyValuePair<string, int> kv in _vocab)
        {
            _idToToken[kv.Value] = kv.Key;
        }

        _specialTokens = specialTokens is not null
            ? new Dictionary<string, int>(specialTokens, StringComparer.Ordinal)
            : new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, int> kv in _specialTokens)
        {
            _vocab[kv.Key] = kv.Value;
            _idToToken[kv.Value] = kv.Key;
        }

        // Longest special tokens first for greedy matching
        _orderedSpecialTokens = _specialTokens.Keys.OrderByDescending(static s => s.Length).ToArray();

        _mergeRanks = new Dictionary<(string, string), int>();
        int rank = 0;
        foreach ((string left, string right) in merges)
        {
            _mergeRanks[(left, right)] = rank++;
        }
    }

    /// <summary>Loads a tokenizer from a HuggingFace <c>tokenizer.json</c> file.</summary>
    public static BpeTokenizer LoadFromHuggingFaceJson(string jsonPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(jsonPath);
        using FileStream fs = File.OpenRead(jsonPath);
        using JsonDocument doc = JsonDocument.Parse(fs);
        JsonElement root = doc.RootElement;

        JsonElement model = root.GetProperty("model");
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (JsonProperty p in model.GetProperty("vocab").EnumerateObject())
        {
            vocab[p.Name] = p.Value.GetInt32();
        }

        var merges = new List<(string, string)>();
        foreach (JsonElement m in model.GetProperty("merges").EnumerateArray())
        {
            if (m.ValueKind == JsonValueKind.String)
            {
                string s = m.GetString()!;
                int sp = s.IndexOf(' ');
                if (sp > 0) merges.Add((s[..sp], s[(sp + 1)..]));
            }
            else if (m.ValueKind == JsonValueKind.Array && m.GetArrayLength() == 2)
            {
                merges.Add((m[0].GetString()!, m[1].GetString()!));
            }
        }

        var specials = new Dictionary<string, int>(StringComparer.Ordinal);
        if (root.TryGetProperty("added_tokens", out JsonElement added) && added.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement tok in added.EnumerateArray())
            {
                string content = tok.GetProperty("content").GetString()!;
                int id = tok.GetProperty("id").GetInt32();
                specials[content] = id;
            }
        }

        return new BpeTokenizer(vocab, merges, specials);
    }

    /// <summary>
    /// Loads a BPE tokenizer from separate HuggingFace <c>vocab.json</c>, <c>merges.txt</c>,
    /// and optional <c>tokenizer_config.json</c> (which provides <c>added_tokens_decoder</c>).
    /// </summary>
    public static BpeTokenizer LoadFromVocabAndMerges(
        string vocabJsonPath,
        string mergesTxtPath,
        string? tokenizerConfigJsonPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(vocabJsonPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(mergesTxtPath);

        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        using (FileStream vfs = File.OpenRead(vocabJsonPath))
        using (JsonDocument vdoc = JsonDocument.Parse(vfs))
        {
            foreach (JsonProperty p in vdoc.RootElement.EnumerateObject())
            {
                vocab[p.Name] = p.Value.GetInt32();
            }
        }

        var merges = new List<(string, string)>();
        foreach (string line in File.ReadLines(mergesTxtPath, Encoding.UTF8))
        {
            if (string.IsNullOrWhiteSpace(line) || line.StartsWith('#')) continue;
            int sp = line.IndexOf(' ');
            if (sp > 0) merges.Add((line[..sp], line[(sp + 1)..]));
        }

        var specials = new Dictionary<string, int>(StringComparer.Ordinal);
        if (!string.IsNullOrWhiteSpace(tokenizerConfigJsonPath) && File.Exists(tokenizerConfigJsonPath))
        {
            using FileStream cfs = File.OpenRead(tokenizerConfigJsonPath);
            using JsonDocument cdoc = JsonDocument.Parse(cfs);
            if (cdoc.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement atd) &&
                atd.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty prop in atd.EnumerateObject())
                {
                    if (int.TryParse(prop.Name, out int id) &&
                        prop.Value.TryGetProperty("content", out JsonElement contentEl) &&
                        contentEl.GetString() is string content)
                    {
                        specials[content] = id;
                    }
                }
            }
        }

        return new BpeTokenizer(vocab, merges, specials);
    }

    /// <summary>
    /// Loads a BPE tokenizer from a directory containing either <c>tokenizer.json</c> or
    /// <c>vocab.json</c> + <c>merges.txt</c> (+ optional <c>tokenizer_config.json</c>).
    /// </summary>
    public static BpeTokenizer LoadFromDirectory(string directoryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directoryPath);
        string tokJson = Path.Combine(directoryPath, "tokenizer.json");
        if (File.Exists(tokJson))
        {
            return LoadFromHuggingFaceJson(tokJson);
        }

        string vocabJson = Path.Combine(directoryPath, "vocab.json");
        string mergesTxt = Path.Combine(directoryPath, "merges.txt");
        string configJson = Path.Combine(directoryPath, "tokenizer_config.json");
        if (File.Exists(vocabJson) && File.Exists(mergesTxt))
        {
            return LoadFromVocabAndMerges(vocabJson, mergesTxt, File.Exists(configJson) ? configJson : null);
        }

        throw new FileNotFoundException($"No tokenizer.json or vocab.json+merges.txt found in '{directoryPath}'.");
    }

    /// <summary>Encodes UTF-8 text into token IDs, honoring special tokens and optional max length truncation.</summary>
    public int[] Encode(string text, int maxLength = 4096)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxLength);

        var ids = new List<int>(Math.Min(text.Length + 8, maxLength));
        int pos = 0;

        while (pos < text.Length && ids.Count < maxLength)
        {
            // Check for special token match at current position
            string? matchedSpecial = null;
            foreach (string sp in _orderedSpecialTokens)
            {
                if (sp.Length <= text.Length - pos &&
                    text.AsSpan(pos, sp.Length).SequenceEqual(sp.AsSpan()))
                {
                    matchedSpecial = sp;
                    break;
                }
            }

            if (matchedSpecial is not null)
            {
                ids.Add(_specialTokens[matchedSpecial]);
                pos += matchedSpecial.Length;
                continue;
            }

            // Find next special token boundary
            int nextSpecial = text.Length;
            foreach (string sp in _orderedSpecialTokens)
            {
                int idx = text.IndexOf(sp, pos, StringComparison.Ordinal);
                if (idx >= 0 && idx < nextSpecial) nextSpecial = idx;
            }

            string chunk = text[pos..nextSpecial];
            EncodePlainChunk(chunk, ids, maxLength);
            pos = nextSpecial;
        }

        return ids.ToArray();
    }

    /// <summary>Decodes token IDs back to UTF-8 text.</summary>
    public string Decode(ReadOnlySpan<int> tokenIds)
    {
        var bytes = new List<byte>(tokenIds.Length * 4);
        var sb = new StringBuilder();

        void FlushBytes()
        {
            if (bytes.Count > 0)
            {
                sb.Append(Encoding.UTF8.GetString(bytes.ToArray()));
                bytes.Clear();
            }
        }

        foreach (int id in tokenIds)
        {
            if (!_idToToken.TryGetValue(id, out string? tok)) continue;
            if (_specialTokens.ContainsKey(tok))
            {
                FlushBytes();
                sb.Append(tok);
                continue;
            }

            foreach (char ch in tok)
            {
                if (s_unicodeToByte.TryGetValue(ch, out byte b))
                {
                    bytes.Add(b);
                }
            }
        }

        FlushBytes();
        return sb.ToString();
    }

    private void EncodePlainChunk(string chunk, List<int> ids, int maxLength)
    {
        if (chunk.Length == 0) return;

        // Pre-tokenize into whitespace/punctuation/word pieces (simplified byte-level split)
        int i = 0;
        while (i < chunk.Length && ids.Count < maxLength)
        {
            int start = i;
            if (chunk[i] == '\n' || chunk[i] == '\r')
            {
                i++;
            }
            else if (chunk[i] == ' ')
            {
                i++;
                while (i < chunk.Length && !char.IsWhiteSpace(chunk[i])) i++;
            }
            else
            {
                while (i < chunk.Length && !char.IsWhiteSpace(chunk[i])) i++;
            }

            string piece = chunk[start..i];
            byte[] utf8 = Encoding.UTF8.GetBytes(piece);
            var symbols = new List<string>(utf8.Length);
            foreach (byte b in utf8)
            {
                symbols.Add(s_byteToUnicode[b].ToString());
            }

            ApplyBpeMerges(symbols);

            foreach (string sym in symbols)
            {
                if (ids.Count >= maxLength) break;
                if (_vocab.TryGetValue(sym, out int id))
                {
                    ids.Add(id);
                }
            }
        }
    }

    private void ApplyBpeMerges(List<string> symbols)
    {
        while (symbols.Count > 1)
        {
            int bestRank = int.MaxValue;
            int bestIdx = -1;

            for (int i = 0; i < symbols.Count - 1; i++)
            {
                if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0) break;

            string merged = symbols[bestIdx] + symbols[bestIdx + 1];
            symbols[bestIdx] = merged;
            symbols.RemoveAt(bestIdx + 1);
        }
    }

    private static char[] BuildByteToUnicodeTable()
    {
        var table = new char[256];
        var used = new bool[256];
        for (int b = '!'; b <= '~'; b++) { table[b] = (char)b; used[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { table[b] = (char)b; used[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { table[b] = (char)b; used[b] = true; }

        int extra = 256;
        for (int b = 0; b < 256; b++)
        {
            if (!used[b]) table[b] = (char)extra++;
        }
        return table;
    }

    private static Dictionary<char, byte> BuildUnicodeToByteTable(char[] b2u)
    {
        var map = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++) map[b2u[b]] = (byte)b;
        return map;
    }
}

/// <summary>
/// MOSS-Image official Qwen3.5 chat template formatter (AGENTS.md V-03).
/// Reference: OpenMOSS/MOSS-Image <c>comfyui/moss-image/text_encoder.py:17-23</c>.
/// </summary>
public static class MossImagePromptFormatter
{
    /// <summary>Official Qwen3.5 pad token ID (V-02, V-03).</summary>
    public const int PadTokenId = 248044;

    /// <summary>Maximum prompt token length (V-03).</summary>
    public const int MaxTokenLength = 4096;

    /// <summary>Wraps a user prompt in the exact MOSS-Image Qwen3.5 chat template.</summary>
    public static string FormatPrompt(string userPrompt)
    {
        ArgumentNullException.ThrowIfNull(userPrompt);
        return $"<|im_start|>user\n{userPrompt}<|im_end|>\n<|im_start|>assistant\n<think>\n";
    }
}
