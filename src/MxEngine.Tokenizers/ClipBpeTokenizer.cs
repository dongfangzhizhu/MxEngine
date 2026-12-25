using System.Collections.Concurrent;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MxEngine.Tokenizers;

/// <summary>
/// Faithful OpenAI CLIP / OpenCLIP byte-level BPE tokenizer (AGENTS.md C-01, C-06, C-18; Audit P0-1).
/// Implements the exact CLIP pipeline: HTML unescape + whitespace clean + lowercase, CLIP pre-tokenization regex,
/// byte-to-unicode mapping, and BPE with the <c>&lt;/w&gt;</c> end-of-word suffix, plus fixed-length
/// <c>[BOS] content [EOS] [EOS/PAD ...]</c> sequences used by SD1.5 / SDXL text encoders.
/// </summary>
/// <remarks>
/// Supports both the legacy HuggingFace CLIP layout (<c>vocab.json</c> + <c>merges.txt</c>) and the unified
/// <c>tokenizer.json</c> layout (BPE model with <c>end_of_word_suffix="&lt;/w&gt;"</c> and ByteLevel pre-tokenization).
/// Missing files, missing vocabulary entries or missing BOS/EOS tokens fail loudly; there is no silent fallback (C-18).
/// </remarks>
public sealed class ClipBpeTokenizer
{
    /// <summary>Official CLIP start-of-text token content.</summary>
    public const string BosToken = "<|startoftext|>";
    /// <summary>Official CLIP end-of-text token content.</summary>
    public const string EosToken = "<|endoftext|>";
    /// <summary>Official CLIP BOS token id.</summary>
    public const int DefaultBosTokenId = 49406;
    /// <summary>Official CLIP EOS/pad token id.</summary>
    public const int DefaultEosTokenId = 49407;
    /// <summary>Official CLIP sequence length (77 tokens).</summary>
    public const int DefaultSequenceLength = 77;
    /// <summary>Official CLIP BPE end-of-word suffix.</summary>
    public const string DefaultEndOfWordSuffix = "</w>";

    private static readonly Regex s_pattern = new(
        @"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
        RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static readonly Regex s_whitespace = new(@"\s+", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly char[] s_byteToUnicode = BuildByteToUnicodeTable();
    private static readonly Dictionary<char, byte> s_unicodeToByte = BuildUnicodeToByteTable(s_byteToUnicode);

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _idToToken;
    private readonly Dictionary<(string Left, string Right), int> _ranks;
    private readonly ConcurrentDictionary<string, int[]> _bpeCache = new(StringComparer.Ordinal);
    private readonly string _endOfWordSuffix;
    private readonly int _vocabularySize;
    private readonly int _maxTokenId;

    /// <summary>Gets the vocabulary size including special tokens (highest id + 1).</summary>
    public int VocabularySize => _vocabularySize;

    /// <summary>Gets the highest token id present in the vocabulary.</summary>
    public int MaxTokenId => _maxTokenId;

    /// <summary>Gets the start-of-text token id.</summary>
    public int BosTokenId { get; }

    /// <summary>Gets the end-of-text token id.</summary>
    public int EosTokenId { get; }

    /// <summary>Gets the padding token id (EOS by default for CLIP).</summary>
    public int PadTokenId { get; }

    /// <summary>Gets the end-of-word suffix used by the BPE model (normally <c>&lt;/w&gt;</c>).</summary>
    public string EndOfWordSuffix => _endOfWordSuffix;

    /// <summary>Gets a stable identifier for diagnostics (vocabulary size + BOS/EOS ids).</summary>
    public string Id => $"clip_bpe_v{VocabularySize}_bos{BosTokenId}_eos{EosTokenId}_pad{PadTokenId}";

    private ClipBpeTokenizer(
        Dictionary<string, int> vocab,
        Dictionary<(string Left, string Right), int> ranks,
        IReadOnlyList<(string Content, int Id)> addedTokens,
        string endOfWordSuffix,
        int bosTokenId,
        int eosTokenId,
        int padTokenId)
    {
        _vocab = vocab;
        _ranks = ranks;
        _endOfWordSuffix = endOfWordSuffix;
        BosTokenId = bosTokenId;
        EosTokenId = eosTokenId;
        PadTokenId = padTokenId;

        _idToToken = new Dictionary<int, string>(vocab.Count + addedTokens.Count);
        int maxId = -1;
        foreach (KeyValuePair<string, int> kv in vocab)
        {
            _idToToken[kv.Value] = kv.Key;
            if (kv.Value > maxId) maxId = kv.Value;
        }
        foreach ((string content, int id) in addedTokens)
        {
            _vocab[content] = id;
            _idToToken[id] = content;
            if (id > maxId) maxId = id;
        }
        _maxTokenId = maxId;
        _vocabularySize = maxId + 1;
    }

    /// <summary>Loads a CLIP tokenizer from a directory containing <c>tokenizer.json</c> or <c>vocab.json</c> + <c>merges.txt</c>.</summary>
    public static ClipBpeTokenizer LoadFromDirectory(string directoryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directoryPath);
        if (!Directory.Exists(directoryPath))
        {
            throw new DirectoryNotFoundException($"CLIP tokenizer directory not found: '{directoryPath}'.");
        }

        string tokenizerJson = Path.Combine(directoryPath, "tokenizer.json");
        if (File.Exists(tokenizerJson))
        {
            if (TryLoadFromTokenizerJson(tokenizerJson, out ClipBpeTokenizer? fromJson) && fromJson is not null)
            {
                return fromJson;
            }
            throw new InvalidDataException(
                $"'{tokenizerJson}' is not a CLIP BPE tokenizer (missing </w> end-of-word suffix / CLIP special tokens).");
        }

        string vocabJson = Path.Combine(directoryPath, "vocab.json");
        string mergesTxt = Path.Combine(directoryPath, "merges.txt");
        if (File.Exists(vocabJson) && File.Exists(mergesTxt))
        {
            string configJson = Path.Combine(directoryPath, "tokenizer_config.json");
            return LoadFromVocabAndMerges(vocabJson, mergesTxt, File.Exists(configJson) ? configJson : null);
        }

        throw new FileNotFoundException(
            $"No CLIP tokenizer files (tokenizer.json or vocab.json + merges.txt) found in '{directoryPath}'.");
    }

    /// <summary>Attempts to load a CLIP tokenizer from a directory; returns false for non-CLIP tokenizer layouts.</summary>
    public static bool TryLoadFromDirectory(string directoryPath, out ClipBpeTokenizer? tokenizer)
    {
        tokenizer = null;
        if (string.IsNullOrWhiteSpace(directoryPath) || !Directory.Exists(directoryPath))
        {
            return false;
        }

        string tokenizerJson = Path.Combine(directoryPath, "tokenizer.json");
        if (File.Exists(tokenizerJson))
        {
            return TryLoadFromTokenizerJson(tokenizerJson, out tokenizer);
        }

        string vocabJson = Path.Combine(directoryPath, "vocab.json");
        string mergesTxt = Path.Combine(directoryPath, "merges.txt");
        if (File.Exists(vocabJson) && File.Exists(mergesTxt) && LooksLikeClipVocabFile(vocabJson))
        {
            string configJson = Path.Combine(directoryPath, "tokenizer_config.json");
            tokenizer = LoadFromVocabAndMerges(vocabJson, mergesTxt, File.Exists(configJson) ? configJson : null);
            return true;
        }

        return false;
    }

    /// <summary>Attempts to load a CLIP tokenizer from a HuggingFace <c>tokenizer.json</c> file.</summary>
    public static bool TryLoadFromTokenizerJson(string path, out ClipBpeTokenizer? tokenizer)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        tokenizer = null;
        using FileStream fs = File.OpenRead(path);
        using JsonDocument doc = JsonDocument.Parse(fs);
        JsonElement root = doc.RootElement;

        if (!root.TryGetProperty("model", out JsonElement model) || model.ValueKind != JsonValueKind.Object)
        {
            return false;
        }
        string modelType = model.TryGetProperty("type", out JsonElement typeEl) ? typeEl.GetString() ?? string.Empty : string.Empty;
        if (!string.Equals(modelType, "BPE", StringComparison.Ordinal))
        {
            return false;
        }

        string? suffix = null;
        if (model.TryGetProperty("end_of_word_suffix", out JsonElement suffixEl) && suffixEl.ValueKind == JsonValueKind.String)
        {
            suffix = suffixEl.GetString() ?? string.Empty;
        }
        var addedTokens = ReadAddedTokens(root);
        bool hasClipBos = addedTokens.Any(static t => t.Content == BosToken);
        bool hasEndOfWordKeys = false;
        if (model.TryGetProperty("vocab", out JsonElement vocabProbe) && vocabProbe.ValueKind == JsonValueKind.Object)
        {
            if (vocabProbe.TryGetProperty(BosToken, out _))
            {
                hasClipBos = true;
            }
            if (!string.Equals(suffix, DefaultEndOfWordSuffix, StringComparison.Ordinal))
            {
                foreach (JsonProperty p in vocabProbe.EnumerateObject())
                {
                    if (p.Name.EndsWith(DefaultEndOfWordSuffix, StringComparison.Ordinal))
                    {
                        hasEndOfWordKeys = true;
                        break;
                    }
                }
            }
        }
        // CLIP is uniquely identified by the </w> end-of-word BPE suffix and/or its <|startoftext|> token.
        // Generic byte-level BPE tokenizers (Qwen etc.) also contain <|endoftext|>, so that token alone must NOT match.
        if (!string.Equals(suffix, DefaultEndOfWordSuffix, StringComparison.Ordinal) && !hasClipBos && !hasEndOfWordKeys)
        {
            return false;
        }
        if (string.IsNullOrEmpty(suffix) && (hasClipBos || hasEndOfWordKeys))
        {
            suffix = DefaultEndOfWordSuffix;
        }
        string effectiveSuffix = suffix ?? DefaultEndOfWordSuffix;
        if (effectiveSuffix.Length == 0)
        {
            effectiveSuffix = DefaultEndOfWordSuffix;
        }
        var vocab = ReadVocab(model);
        if (vocab.Count == 0)
        {
            throw new InvalidDataException($"CLIP tokenizer.json '{path}' contains an empty BPE vocabulary.");
        }
        var merges = ReadMerges(model);

        ResolveSpecialIds(vocab, addedTokens, null, out int bos, out int eos, out int pad);
        var ranks = BuildRankTable(vocab, merges);
        tokenizer = new ClipBpeTokenizer(vocab, ranks, addedTokens, effectiveSuffix, bos, eos, pad);
        return true;
    }

    /// <summary>Loads a CLIP tokenizer from HuggingFace <c>vocab.json</c> + <c>merges.txt</c> (+ optional <c>tokenizer_config.json</c>).</summary>
    public static ClipBpeTokenizer LoadFromVocabAndMerges(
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
            if (vdoc.RootElement.ValueKind != JsonValueKind.Object)
            {
                throw new InvalidDataException($"CLIP vocab.json '{vocabJsonPath}' is not a JSON object.");
            }
            foreach (JsonProperty p in vdoc.RootElement.EnumerateObject())
            {
                if (p.Value.ValueKind != JsonValueKind.Number || !p.Value.TryGetInt32(out int id))
                {
                    throw new InvalidDataException($"CLIP vocab.json '{vocabJsonPath}' has a non-integer id for token '{p.Name}'.");
                }
                vocab[p.Name] = id;
            }
        }
        if (vocab.Count == 0)
        {
            throw new InvalidDataException($"CLIP vocab.json '{vocabJsonPath}' contains 0 tokens.");
        }

        var merges = new List<(string Left, string Right)>();
        foreach (string raw in File.ReadLines(mergesTxtPath, Encoding.UTF8))
        {
            if (string.IsNullOrWhiteSpace(raw) || raw.StartsWith('#'))
            {
                continue;
            }
            int sp = raw.IndexOf(' ');
            if (sp <= 0 || sp + 1 >= raw.Length)
            {
                continue;
            }
            merges.Add((raw[..sp], raw[(sp + 1)..]));
        }

        var addedTokens = new List<(string Content, int Id)>();
        Dictionary<string, int>? configAdded = null;
        string? configPadToken = null;
        if (!string.IsNullOrWhiteSpace(tokenizerConfigJsonPath) && File.Exists(tokenizerConfigJsonPath))
        {
            using FileStream cfs = File.OpenRead(tokenizerConfigJsonPath);
            using JsonDocument cdoc = JsonDocument.Parse(cfs);
            JsonElement config = cdoc.RootElement;
            configAdded = new Dictionary<string, int>(StringComparer.Ordinal);
            if (config.TryGetProperty("added_tokens_decoder", out JsonElement atd) && atd.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty prop in atd.EnumerateObject())
                {
                    if (int.TryParse(prop.Name, out int id) &&
                        prop.Value.TryGetProperty("content", out JsonElement contentEl) &&
                        contentEl.GetString() is string content)
                    {
                        configAdded[content] = id;
                        addedTokens.Add((content, id));
                    }
                }
            }
            if (config.TryGetProperty("pad_token", out JsonElement padEl))
            {
                if (padEl.ValueKind == JsonValueKind.String)
                {
                    configPadToken = padEl.GetString();
                }
                else if (padEl.ValueKind == JsonValueKind.Object &&
                         padEl.TryGetProperty("content", out JsonElement padContent))
                {
                    configPadToken = padContent.GetString();
                }
            }
        }

        ResolveSpecialIds(vocab, addedTokens, configAdded, out int bos, out int eos, out int pad, configPadToken);
        var ranks = BuildRankTable(vocab, merges);
        return new ClipBpeTokenizer(vocab, ranks, addedTokens, DefaultEndOfWordSuffix, bos, eos, pad);
    }

    /// <summary>Encodes <paramref name="text"/> into raw CLIP BPE content tokens (no BOS/EOS/padding).</summary>
    public int[] EncodeContent(string text, int maxTokens = -1)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (maxTokens == 0)
        {
            return [];
        }
        var ids = new List<int>(Math.Min(text.Length + 4, maxTokens > 0 ? maxTokens : 4096));
        string normalized = NormalizeText(text);
        foreach (Match match in s_pattern.Matches(normalized))
        {
            string token = match.Value;
            string encoded = EncodeBytes(token);
            foreach (int id in BpeToIds(encoded))
            {
                ids.Add(id);
                if (maxTokens > 0 && ids.Count >= maxTokens)
                {
                    return ids.ToArray();
                }
            }
        }
        return ids.ToArray();
    }

    /// <summary>
    /// Encodes text as a CLIP token sequence. With <paramref name="maxLength"/> &gt; 0 the result is exactly
    /// <paramref name="maxLength"/> tokens: <c>[BOS] + content[..maxLength-2] + [EOS] + [PAD...]</c>.
    /// With <paramref name="maxLength"/> &lt;= 0 the result is <c>[BOS] + content + [EOS]</c>.
    /// </summary>
    public int[] Encode(string text, int maxLength = DefaultSequenceLength, bool addSpecialTokens = true, bool pad = true)
    {
        int[] content = EncodeContent(text);
        if (!addSpecialTokens)
        {
            if (maxLength > 0 && content.Length > maxLength)
            {
                Array.Resize(ref content, maxLength);
            }
            return content;
        }

        if (maxLength <= 0)
        {
            var unbounded = new int[content.Length + 2];
            unbounded[0] = BosTokenId;
            content.CopyTo(unbounded, 1);
            unbounded[^1] = EosTokenId;
            return unbounded;
        }
        if (maxLength < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(maxLength), "CLIP sequence length must be at least 2 (BOS + EOS).");
        }

        int limit = maxLength - 2;
        int take = Math.Min(content.Length, limit);
        var ids = new int[maxLength];
        ids[0] = BosTokenId;
        Array.Copy(content, 0, ids, 1, take);
        ids[1 + take] = EosTokenId;
        if (pad)
        {
            for (int i = 2 + take; i < maxLength; i++)
            {
                ids[i] = PadTokenId;
            }
        }
        return ids;
    }

    /// <summary>Encodes a prompt into a fixed-length CLIP sequence (BOS + content + EOS/EOS-padding).</summary>
    public int[] EncodeClip(string text, int sequenceLength = DefaultSequenceLength) =>
        Encode(text, sequenceLength, addSpecialTokens: true, pad: true);

    /// <summary>Decodes CLIP token ids back to UTF-8 text (special tokens skipped by default).</summary>
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecialTokens = true)
    {
        var bytes = new List<byte>(ids.Length * 4);
        foreach (int id in ids)
        {
            if (id == BosTokenId || id == EosTokenId || id == PadTokenId)
            {
                if (skipSpecialTokens)
                {
                    continue;
                }
            }

            if (!_idToToken.TryGetValue(id, out string? token))
            {
                continue;
            }
            if (skipSpecialTokens && (token == BosToken || token == EosToken))
            {
                continue;
            }

            ReadOnlySpan<char> span = token;
            bool endOfWord = false;
            if (_endOfWordSuffix.Length > 0 && span.EndsWith(_endOfWordSuffix, StringComparison.Ordinal))
            {
                span = span[..^_endOfWordSuffix.Length];
                endOfWord = true;
            }
            foreach (char ch in span)
            {
                if (s_unicodeToByte.TryGetValue(ch, out byte b))
                {
                    bytes.Add(b);
                }
            }
            if (endOfWord)
            {
                bytes.Add((byte)' ');
            }
        }
        return Encoding.UTF8.GetString(bytes.ToArray()).Trim();
    }

    private static string NormalizeText(string text)
    {
        if (text.Length == 0)
        {
            return string.Empty;
        }
        string cleaned = WebUtility.HtmlDecode(WebUtility.HtmlDecode(text));
        cleaned = s_whitespace.Replace(cleaned, " ").Trim();
        return cleaned.ToLowerInvariant();
    }

    private static string EncodeBytes(string token)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(token);
        var sb = new StringBuilder(utf8.Length);
        foreach (byte b in utf8)
        {
            sb.Append(s_byteToUnicode[b]);
        }
        return sb.ToString();
    }

    private int[] BpeToIds(string token)
    {
        if (token.Length == 0)
        {
            return [];
        }
        return _bpeCache.GetOrAdd(token, static (t, self) => self.ComputeBpe(t), this);
    }

    private int[] ComputeBpe(string token)
    {
        var word = new List<string>(token.Length);
        for (int i = 0; i < token.Length - 1; i++)
        {
            word.Add(token[i].ToString());
        }
        word.Add(token[^1] + _endOfWordSuffix);

        while (word.Count > 1)
        {
            int bestRank = int.MaxValue;
            int bestIdx = -1;
            for (int i = 0; i < word.Count - 1; i++)
            {
                if (_ranks.TryGetValue((word[i], word[i + 1]), out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0)
            {
                break;
            }

            string first = word[bestIdx];
            string second = word[bestIdx + 1];
            var merged = new List<string>(word.Count);
            for (int i = 0; i < word.Count;)
            {
                if (i + 1 < word.Count && word[i] == first && word[i + 1] == second)
                {
                    merged.Add(first + second);
                    i += 2;
                }
                else
                {
                    merged.Add(word[i]);
                    i++;
                }
            }
            word = merged;
        }

        var ids = new int[word.Count];
        for (int i = 0; i < word.Count; i++)
        {
            if (!_vocab.TryGetValue(word[i], out ids[i]))
            {
                throw new InvalidDataException(
                    $"CLIP BPE produced token '{word[i]}' which is missing from the vocabulary. " +
                    "The tokenizer files may be incomplete or from an incompatible model.");
            }
        }
        return ids;
    }

    private static bool LooksLikeClipVocabFile(string vocabJsonPath)
    {
        using FileStream fs = File.OpenRead(vocabJsonPath);
        using JsonDocument doc = JsonDocument.Parse(fs);
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
        {
            return false;
        }
        bool hasBos = false, hasEos = false;
        foreach (JsonProperty p in doc.RootElement.EnumerateObject())
        {
            if (p.Name == BosToken) hasBos = true;
            else if (p.Name == EosToken) hasEos = true;
            if (hasBos && hasEos) return true;
        }
        return false;
    }

    private static Dictionary<string, int> ReadVocab(JsonElement model)
    {
        if (!model.TryGetProperty("vocab", out JsonElement vocabEl) || vocabEl.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException("CLIP tokenizer.json model.vocab is missing or not an object.");
        }
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (JsonProperty p in vocabEl.EnumerateObject())
        {
            vocab[p.Name] = p.Value.GetInt32();
        }
        return vocab;
    }

    private static List<(string Left, string Right)> ReadMerges(JsonElement model)
    {
        var merges = new List<(string Left, string Right)>();
        if (!model.TryGetProperty("merges", out JsonElement mergesEl) || mergesEl.ValueKind != JsonValueKind.Array)
        {
            return merges;
        }
        foreach (JsonElement m in mergesEl.EnumerateArray())
        {
            if (m.ValueKind == JsonValueKind.String)
            {
                string s = m.GetString() ?? string.Empty;
                int sp = s.IndexOf(' ');
                if (sp > 0 && sp + 1 < s.Length)
                {
                    merges.Add((s[..sp], s[(sp + 1)..]));
                }
            }
            else if (m.ValueKind == JsonValueKind.Array && m.GetArrayLength() == 2)
            {
                string? left = m[0].GetString();
                string? right = m[1].GetString();
                if (!string.IsNullOrEmpty(left) && !string.IsNullOrEmpty(right))
                {
                    merges.Add((left, right));
                }
            }
            else
            {
                throw new InvalidDataException("Unsupported CLIP merge entry format.");
            }
        }
        return merges;
    }

    private static List<(string Content, int Id)> ReadAddedTokens(JsonElement root)
    {
        var added = new List<(string Content, int Id)>();
        if (!root.TryGetProperty("added_tokens", out JsonElement at) || at.ValueKind != JsonValueKind.Array)
        {
            return added;
        }
        foreach (JsonElement tok in at.EnumerateArray())
        {
            if (tok.TryGetProperty("content", out JsonElement contentEl) &&
                contentEl.GetString() is string content &&
                tok.TryGetProperty("id", out JsonElement idEl))
            {
                added.Add((content, idEl.GetInt32()));
            }
        }
        return added;
    }

    private static Dictionary<(string Left, string Right), int> BuildRankTable(
        Dictionary<string, int> vocab,
        List<(string Left, string Right)> merges)
    {
        var ranks = new Dictionary<(string, string), int>(merges.Count);
        for (int rank = 0; rank < merges.Count; rank++)
        {
            (string left, string right) = merges[rank];
            if (left.Length == 0 || right.Length == 0)
            {
                continue;
            }
            if (!vocab.ContainsKey(left + right))
            {
                continue;
            }
            ranks.TryAdd((left, right), rank);
        }
        return ranks;
    }

    private static void ResolveSpecialIds(
        Dictionary<string, int> vocab,
        IReadOnlyList<(string Content, int Id)> addedTokens,
        Dictionary<string, int>? configAdded,
        out int bos,
        out int eos,
        out int pad,
        string? configPadToken = null)
    {
        int? Find(string token)
        {
            if (vocab.TryGetValue(token, out int id))
            {
                return id;
            }
            foreach ((string content, int tid) in addedTokens)
            {
                if (content == token)
                {
                    return tid;
                }
            }
            if (configAdded is not null && configAdded.TryGetValue(token, out int cid))
            {
                return cid;
            }
            return null;
        }

        int? bosOpt = Find(BosToken);
        int? eosOpt = Find(EosToken);
        if (bosOpt is null || eosOpt is null)
        {
            throw new InvalidDataException(
                $"CLIP tokenizer is missing required special tokens '{BosToken}' / '{EosToken}'. " +
                "Refusing to guess BOS/EOS ids (AGENTS.md C-18).");
        }
        bos = bosOpt.Value;
        eos = eosOpt.Value;
        pad = eos;
        if (!string.IsNullOrEmpty(configPadToken))
        {
            int? padOpt = Find(configPadToken);
            if (padOpt is null)
            {
                throw new InvalidDataException(
                    $"tokenizer_config.json pad_token '{configPadToken}' is not present in the CLIP vocabulary.");
            }
            pad = padOpt.Value;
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
        for (int b = 0; b < 256; b++)
        {
            map[b2u[b]] = (byte)b;
        }
        return map;
    }
}
