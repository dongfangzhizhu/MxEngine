using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MxEngine.Tokenizers;

/// <summary>
/// Faithful HuggingFace <c>tokenizer.json</c> byte-level BPE tokenizer (AGENTS.md C-06, C-18).
/// </summary>
/// <remarks>
/// <para>
/// Unlike <see cref="BpeTokenizer"/> (a simplified whitespace splitter kept for legacy MOSS-Image callers),
/// this class implements the exact pipeline declared by the JSON file:
/// </para>
/// <list type="number">
///   <item>added tokens are extracted first (leftmost-longest, non-overlapping) on the raw text;</item>
///   <item>the remaining chunks go through the declared normalizer (only NFC is supported);</item>
///   <item>the declared pre-tokenizer is applied: a <c>Sequence</c> of <c>Split(Regex, Isolated)</c> and
///         <c>ByteLevel(add_prefix_space:false, use_regex:false)</c>;</item>
///   <item>each piece is merged by BPE ranks;</item>
///   <item>decode applies the ByteLevel decoder (byte-level unicode back to bytes, then UTF-8) and keeps
///         added tokens as their literal content.</item>
/// </list>
/// <para>
/// Any feature that is not implemented (e.g. a different normalizer, Metaspace pre-tokenizer, BPE dropout,
/// <c>ignore_merges</c>, <c>byte_fallback</c>, added-token <c>single_word</c>/<c>lstrip</c>/<c>rstrip</c>)
/// throws <see cref="NotSupportedException"/> instead of silently producing wrong ids (C-18).
/// </para>
/// </remarks>
public sealed class HuggingFaceTokenizer
{
    private sealed record AddedToken(string Content, int Id, bool Special);

    private readonly Dictionary<int, string> _idToToken;
    private readonly Dictionary<long, int> _mergeRank;
    private readonly Dictionary<long, int> _mergeResult;
    private readonly Dictionary<char, int> _byteCharToId;
    private readonly List<AddedToken> _addedTokens;
    private readonly Dictionary<int, AddedToken> _addedById;
    private readonly Dictionary<char, AddedToken[]> _addedByFirstChar;
    private readonly Regex? _splitRegex;
    private readonly bool _byteLevel;
    private readonly bool _nfcNormalize;
    private readonly int _vocabularySize;
    private readonly int _maxId;

    private static readonly char[] s_byteToUnicode = BuildByteToUnicodeTable();
    private static readonly Dictionary<char, byte> s_unicodeToByte = BuildUnicodeToByteTable(s_byteToUnicode);

    /// <summary>Gets the vocabulary size including added tokens (matches <c>Tokenizer.get_vocab_size()</c>).</summary>
    public int VocabularySize => _vocabularySize;

    /// <summary>Gets the highest token id plus one.</summary>
    public int MaxIdPlusOne => _maxId + 1;

    /// <summary>Gets the number of added tokens (special or not).</summary>
    public int AddedTokenCount => _addedTokens.Count;

    private HuggingFaceTokenizer(
        Dictionary<string, int> vocab,
        Dictionary<long, int> mergeRank,
        Dictionary<long, int> mergeResult,
        List<AddedToken> addedTokens,
        Regex? splitRegex,
        bool byteLevel,
        bool nfcNormalize,
        int vocabularySize)
    {
        _idToToken = new Dictionary<int, string>(vocab.Count + addedTokens.Count);
        foreach (KeyValuePair<string, int> kv in vocab)
        {
            _idToToken[kv.Value] = kv.Key;
        }

        _mergeRank = mergeRank;
        _mergeResult = mergeResult;
        _addedTokens = addedTokens;
        _addedById = new Dictionary<int, AddedToken>(addedTokens.Count);
        foreach (AddedToken t in addedTokens)
        {
            _addedById[t.Id] = t;
            _idToToken[t.Id] = t.Content;
        }

        _addedByFirstChar = addedTokens
            .GroupBy(static t => t.Content[0])
            .ToDictionary(
                static g => g.Key,
                static g => g.OrderByDescending(static t => t.Content.Length).ToArray());
        _splitRegex = splitRegex;
        _byteLevel = byteLevel;
        _nfcNormalize = nfcNormalize;
        _vocabularySize = vocabularySize;
        _maxId = _idToToken.Count == 0 ? -1 : _idToToken.Keys.Max();

        _byteCharToId = new Dictionary<char, int>(256);
        for (int b = 0; b < 256; b++)
        {
            char c = s_byteToUnicode[b];
            if (vocab.TryGetValue(c.ToString(), out int id))
            {
                _byteCharToId[c] = id;
            }
        }
    }

    /// <summary>Loads a tokenizer from the UTF-8 bytes of a HuggingFace <c>tokenizer.json</c>.</summary>
    public static HuggingFaceTokenizer FromJsonBytes(ReadOnlySpan<byte> utf8Json)
    {
        if (utf8Json.IsEmpty)
        {
            throw new InvalidDataException("Tokenizer JSON is empty.");
        }

        using JsonDocument doc = JsonDocument.Parse(utf8Json.ToArray());
        return FromJsonElement(doc.RootElement);
    }

    /// <summary>Loads a tokenizer from a HuggingFace <c>tokenizer.json</c> file.</summary>
    public static HuggingFaceTokenizer FromJsonFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        return FromJsonBytes(File.ReadAllBytes(path));
    }

    private static HuggingFaceTokenizer FromJsonElement(JsonElement root)
    {
        // ---- normalizer ----
        bool nfc = false;
        if (root.TryGetProperty("normalizer", out JsonElement normalizer) && normalizer.ValueKind != JsonValueKind.Null)
        {
            string type = normalizer.GetProperty("type").GetString() ?? "";
            if (type != "NFC")
            {
                throw new NotSupportedException($"Tokenizer normalizer '{type}' is not supported (only NFC).");
            }
            nfc = true;
        }

        // ---- pre_tokenizer ----
        Regex? splitRegex = null;
        bool byteLevel = false;
        if (root.TryGetProperty("pre_tokenizer", out JsonElement pre) && pre.ValueKind != JsonValueKind.Null)
        {
            var items = new List<JsonElement>();
            string preType = pre.GetProperty("type").GetString() ?? "";
            if (preType == "Sequence")
            {
                foreach (JsonElement el in pre.GetProperty("pretokenizers").EnumerateArray())
                {
                    items.Add(el);
                }
            }
            else
            {
                items.Add(pre);
            }

            foreach (JsonElement item in items)
            {
                string t = item.GetProperty("type").GetString() ?? "";
                if (t == "Split")
                {
                    if (splitRegex is not null)
                    {
                        throw new NotSupportedException("Multiple Split pre-tokenizers are not supported.");
                    }
                    string behavior = item.TryGetProperty("behavior", out JsonElement b) ? b.GetString() ?? "Isolated" : "Isolated";
                    if (behavior != "Isolated")
                    {
                        throw new NotSupportedException($"Split behavior '{behavior}' is not supported (only Isolated).");
                    }
                    if (item.TryGetProperty("invert", out JsonElement inv) && inv.GetBoolean())
                    {
                        throw new NotSupportedException("Inverted Split pre-tokenizer is not supported.");
                    }
                    JsonElement pattern = item.GetProperty("pattern");
                    string regex;
                    if (pattern.TryGetProperty("Regex", out JsonElement regexEl))
                    {
                        regex = regexEl.GetString() ?? throw new InvalidDataException("Split regex is null.");
                    }
                    else
                    {
                        string ptype = pattern.TryGetProperty("type", out JsonElement ptEl) ? ptEl.GetString() ?? "" : "";
                        throw new NotSupportedException($"Split pattern '{ptype}' is not supported (only Regex).");
                    }
                    splitRegex = new Regex(regex, RegexOptions.CultureInvariant | RegexOptions.Compiled);
                }
                else if (t == "ByteLevel")
                {
                    if (item.TryGetProperty("add_prefix_space", out JsonElement aps) && aps.GetBoolean())
                    {
                        throw new NotSupportedException("ByteLevel add_prefix_space=true is not supported.");
                    }
                    if (item.TryGetProperty("use_regex", out JsonElement ur) && ur.GetBoolean())
                    {
                        throw new NotSupportedException("ByteLevel use_regex=true is not supported.");
                    }
                    byteLevel = true;
                }
                else
                {
                    throw new NotSupportedException($"Pre-tokenizer '{t}' is not supported.");
                }
            }
        }

        // ---- post_processor (only validated: ByteLevel adds nothing without a template) ----
        if (root.TryGetProperty("post_processor", out JsonElement post) && post.ValueKind != JsonValueKind.Null)
        {
            string pt = post.GetProperty("type").GetString() ?? "";
            if (pt != "ByteLevel")
            {
                throw new NotSupportedException($"Post-processor '{pt}' is not supported (only ByteLevel).");
            }
        }

        // ---- decoder ----
        if (root.TryGetProperty("decoder", out JsonElement dec) && dec.ValueKind != JsonValueKind.Null)
        {
            string dt = dec.GetProperty("type").GetString() ?? "";
            if (dt != "ByteLevel")
            {
                throw new NotSupportedException($"Decoder '{dt}' is not supported (only ByteLevel).");
            }
        }

        // ---- model ----
        JsonElement model = root.GetProperty("model");
        string modelType = model.GetProperty("type").GetString() ?? "";
        if (modelType != "BPE")
        {
            throw new NotSupportedException($"Tokenizer model '{modelType}' is not supported (only BPE).");
        }
        if (model.TryGetProperty("ignore_merges", out JsonElement im) && im.GetBoolean())
        {
            throw new NotSupportedException("BPE ignore_merges=true is not supported.");
        }
        if (model.TryGetProperty("byte_fallback", out JsonElement bf) && bf.GetBoolean())
        {
            throw new NotSupportedException("BPE byte_fallback=true is not supported.");
        }
        if (model.TryGetProperty("dropout", out JsonElement dr) && dr.ValueKind != JsonValueKind.Null)
        {
            throw new NotSupportedException("BPE dropout is not supported.");
        }

        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (JsonProperty p in model.GetProperty("vocab").EnumerateObject())
        {
            vocab[p.Name] = p.Value.GetInt32();
        }

        var merges = new List<(string Left, string Right)>();
        foreach (JsonElement m in model.GetProperty("merges").EnumerateArray())
        {
            if (m.ValueKind == JsonValueKind.String)
            {
                string s = m.GetString()!;
                int sp = s.IndexOf(' ');
                if (sp > 0)
                {
                    merges.Add((s[..sp], s[(sp + 1)..]));
                }
            }
            else if (m.ValueKind == JsonValueKind.Array && m.GetArrayLength() == 2)
            {
                merges.Add((m[0].GetString()!, m[1].GetString()!));
            }
            else
            {
                throw new InvalidDataException("Unsupported merge entry format.");
            }
        }

        // ---- added tokens ----
        var added = new List<AddedToken>();
        if (root.TryGetProperty("added_tokens", out JsonElement at) && at.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement tok in at.EnumerateArray())
            {
                if (tok.TryGetProperty("single_word", out JsonElement sw) && sw.GetBoolean())
                {
                    throw new NotSupportedException("Added token single_word=true is not supported.");
                }
                if (tok.TryGetProperty("lstrip", out JsonElement ls) && ls.GetBoolean())
                {
                    throw new NotSupportedException("Added token lstrip=true is not supported.");
                }
                if (tok.TryGetProperty("rstrip", out JsonElement rs) && rs.GetBoolean())
                {
                    throw new NotSupportedException("Added token rstrip=true is not supported.");
                }
                string content = tok.GetProperty("content").GetString() ?? throw new InvalidDataException("Added token content is null.");
                int id = tok.GetProperty("id").GetInt32();
                bool special = tok.TryGetProperty("special", out JsonElement sp) && sp.GetBoolean();
                added.Add(new AddedToken(content, id, special));
            }
        }

        // Pair -> (rank, merged id) tables.
        var mergeRank = new Dictionary<long, int>(merges.Count);
        var mergeResult = new Dictionary<long, int>(merges.Count);
        for (int rank = 0; rank < merges.Count; rank++)
        {
            (string left, string right) = merges[rank];
            if (left.Length == 0 || right.Length == 0)
            {
                continue;
            }
            if (!vocab.TryGetValue(left, out int leftId) || !vocab.TryGetValue(right, out int rightId))
            {
                continue;
            }
            long key = PairKey(leftId, rightId);
            if (mergeRank.ContainsKey(key))
            {
                continue;
            }
            if (!vocab.TryGetValue(left + right, out int mergedId))
            {
                continue;
            }
            mergeRank[key] = rank;
            mergeResult[key] = mergedId;
        }

        int vocabSize = 0;
        foreach (int id in vocab.Values)
        {
            if (id + 1 > vocabSize) vocabSize = id + 1;
        }
        foreach (AddedToken t in added)
        {
            if (t.Id + 1 > vocabSize) vocabSize = t.Id + 1;
        }

        return new HuggingFaceTokenizer(vocab, mergeRank, mergeResult, added, splitRegex, byteLevel, nfc, vocabSize);
    }

    private static long PairKey(int left, int right) => ((long)left << 32) | (uint)right;

    /// <summary>Encodes text into token ids (equivalent to <c>tokenizer.encode(text, add_special_tokens=False).ids</c>).</summary>
    public int[] Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var ids = new List<int>(text.Length / 2 + 8);
        EncodeInto(text, ids);
        return ids.ToArray();
    }

    /// <summary>Encodes text into <paramref name="destination"/>.</summary>
    public void EncodeInto(string text, List<int> destination)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(destination);

        int pos = 0;
        while (pos < text.Length)
        {
            AddedToken? match = MatchAddedTokenAt(text, pos);
            if (match is not null)
            {
                destination.Add(match.Id);
                pos += match.Content.Length;
                continue;
            }

            // No added token starts here: take the chunk up to the next added token occurrence.
            int next = FindNextAddedToken(text, pos + 1);
            string chunk = text[pos..next];
            EncodePlainChunk(chunk, destination);
            pos = next;
        }
    }

    private AddedToken? MatchAddedTokenAt(string text, int pos)
    {
        if (!_addedByFirstChar.TryGetValue(text[pos], out AddedToken[]? candidates))
        {
            return null;
        }
        foreach (AddedToken t in candidates)
        {
            if (t.Content.Length <= text.Length - pos &&
                text.AsSpan(pos, t.Content.Length).SequenceEqual(t.Content.AsSpan()))
            {
                return t;
            }
        }
        return null;
    }

    private int FindNextAddedToken(string text, int start)
    {
        for (int i = start; i < text.Length; i++)
        {
            if (_addedByFirstChar.TryGetValue(text[i], out AddedToken[]? candidates))
            {
                foreach (AddedToken t in candidates)
                {
                    if (t.Content.Length <= text.Length - i &&
                        text.AsSpan(i, t.Content.Length).SequenceEqual(t.Content.AsSpan()))
                    {
                        return i;
                    }
                }
            }
        }
        return text.Length;
    }

    private void EncodePlainChunk(string chunk, List<int> ids)
    {
        if (chunk.Length == 0)
        {
            return;
        }

        string normalized = _nfcNormalize ? chunk.Normalize(NormalizationForm.FormC) : chunk;
        if (_splitRegex is null)
        {
            EncodePiece(normalized, ids);
            return;
        }

        int pos = 0;
        foreach (Match m in _splitRegex.Matches(normalized))
        {
            if (m.Index > pos)
            {
                EncodePiece(normalized[pos..m.Index], ids);
            }
            if (m.Length > 0)
            {
                EncodePiece(normalized.Substring(m.Index, m.Length), ids);
            }
            pos = m.Index + m.Length;
        }
        if (pos < normalized.Length)
        {
            EncodePiece(normalized[pos..], ids);
        }
    }

    private void EncodePiece(string piece, List<int> ids)
    {
        if (piece.Length == 0)
        {
            return;
        }

        // Byte-level pre-tokenizer: UTF-8 bytes -> byte-level unicode chars -> single-char tokens.
        byte[] utf8 = Encoding.UTF8.GetBytes(piece);
        var symbols = new List<int>(utf8.Length);
        foreach (byte b in utf8)
        {
            char c = _byteLevel ? s_byteToUnicode[b] : (char)b;
            if (!_byteCharToId.TryGetValue(c, out int id))
            {
                throw new InvalidDataException($"Byte-level symbol U+{(int)c:X4} is missing from the BPE vocabulary.");
            }
            symbols.Add(id);
        }

        if (_byteLevel)
        {
            ApplyMerges(symbols);
        }

        foreach (int id in symbols)
        {
            ids.Add(id);
        }
    }

    private void ApplyMerges(List<int> symbols)
    {
        int n = symbols.Count;
        if (n < 2)
        {
            return;
        }

        int[] prev = new int[n];
        int[] next = new int[n];
        bool[] alive = new bool[n];
        for (int i = 0; i < n; i++)
        {
            prev[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : -1;
            alive[i] = true;
        }

        // Min-heap ordered by (rank, left index) reproduces the sequential leftmost-lowest-rank merge order.
        var heap = new PriorityQueue<(int Rank, int Pos), (int Rank, int Pos)>();
        for (int i = 0; i < n - 1; i++)
        {
            long key = PairKey(symbols[i], symbols[i + 1]);
            if (_mergeRank.TryGetValue(key, out int rank))
            {
                heap.Enqueue((rank, i), (rank, i));
            }
        }

        while (heap.TryDequeue(out (int Rank, int Pos) item, out _))
        {
            int pos = item.Pos;
            if (!alive[pos])
            {
                continue;
            }
            int nxt = next[pos];
            if (nxt < 0 || !alive[nxt])
            {
                continue;
            }

            long key = PairKey(symbols[pos], symbols[nxt]);
            if (!_mergeRank.TryGetValue(key, out int currentRank) || currentRank != item.Rank)
            {
                continue;
            }

            symbols[pos] = _mergeResult[key];
            alive[nxt] = false;
            int after = next[nxt];
            next[pos] = after;
            if (after >= 0)
            {
                prev[after] = pos;
            }

            int before = prev[pos];
            if (before >= 0)
            {
                long k2 = PairKey(symbols[before], symbols[pos]);
                if (_mergeRank.TryGetValue(k2, out int r2))
                {
                    heap.Enqueue((r2, before), (r2, before));
                }
            }
            if (after >= 0)
            {
                long k3 = PairKey(symbols[pos], symbols[after]);
                if (_mergeRank.TryGetValue(k3, out int r3))
                {
                    heap.Enqueue((r3, pos), (r3, pos));
                }
            }
        }

        int write = 0;
        for (int i = 0; i < n; i++)
        {
            if (alive[i])
            {
                symbols[write++] = symbols[i];
            }
        }
        symbols.RemoveRange(write, n - write);
    }

    /// <summary>Decodes token ids to text (equivalent to <c>tokenizer.decode(ids, skip_special_tokens=...)</c>).</summary>
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecialTokens = true)
    {
        var bytes = new List<byte>(ids.Length * 4);
        foreach (int id in ids)
        {
            if (_addedById.TryGetValue(id, out AddedToken? added))
            {
                if (skipSpecialTokens && added.Special)
                {
                    continue;
                }
                AppendLiteral(added.Content, bytes);
                continue;
            }

            if (!_idToToken.TryGetValue(id, out string? tok))
            {
                continue;
            }

            foreach (char ch in tok)
            {
                if (s_unicodeToByte.TryGetValue(ch, out byte b))
                {
                    bytes.Add(b);
                }
                else
                {
                    AppendLiteral(ch.ToString(), bytes);
                }
            }
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    private static void AppendLiteral(string content, List<byte> bytes)
    {
        foreach (char ch in content)
        {
            if (s_unicodeToByte.TryGetValue(ch, out byte b))
            {
                bytes.Add(b);
            }
            else
            {
                bytes.AddRange(Encoding.UTF8.GetBytes(ch.ToString()));
            }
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
