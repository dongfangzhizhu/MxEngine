using System.Text;
using System.Text.Json;
using MxEngine.Tokenizers;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Audit P0-1: verification of the engine-level CLIP byte-level BPE tokenizer (replacing SDXL's SHA256 pseudo-tokenizer).
/// </summary>
public sealed class ClipTokenizerTests
{
    private const int Bos = ClipBpeTokenizer.DefaultBosTokenId;
    private const int Eos = ClipBpeTokenizer.DefaultEosTokenId;

    [Fact]
    public void ClipTokenizer_LoadsVocabAndMerges_AppliesEndOfWordBpeAndFixedSequencePadding()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_clip_tok_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            (Dictionary<string, int> vocab, List<(string Left, string Right)> merges) = BuildSyntheticClipTokenizer();
            WriteClipFiles(dir, vocab, merges);

            var tok = ClipBpeTokenizer.LoadFromDirectory(dir);
            Assert.Equal(49408, tok.VocabularySize);
            Assert.Equal(Bos, tok.BosTokenId);
            Assert.Equal(Eos, tok.EosTokenId);
            Assert.Equal(Eos, tok.PadTokenId);
            Assert.Equal("</w>", tok.EndOfWordSuffix);

            // "hi" -> merge h + i</w> -> hi</w> (512); "test" -> t e / te s / tes t</w> (515)
            int[] content = tok.EncodeContent("hi test");
            Assert.Equal([512, 515], content);

            int[] sequence = tok.EncodeClip("hi test", 77);
            Assert.Equal(77, sequence.Length);
            Assert.Equal([Bos, 512, 515, Eos], sequence[..4]);
            Assert.All(sequence[4..], id => Assert.Equal(Eos, id));

            // Empty prompt still yields a fixed 77-token sequence: BOS + EOS padding.
            int[] empty = tok.EncodeClip(string.Empty, 77);
            Assert.Equal(77, empty.Length);
            Assert.Equal(Bos, empty[0]);
            Assert.All(empty[1..], id => Assert.Equal(Eos, id));

            // Truncation keeps BOS + 75 content tokens + EOS (no content overflow).
            string longPrompt = string.Join(" ", Enumerable.Repeat("test", 100));
            int[] truncated = tok.EncodeClip(longPrompt, 77);
            Assert.Equal(77, truncated.Length);
            Assert.Equal(Bos, truncated[0]);
            Assert.All(truncated[1..76], id => Assert.Equal(515, id));
            Assert.Equal(Eos, truncated[76]);

            // Plain generic ITokenizerService semantics: addSpecialTokens=false returns raw content tokens.
            Assert.Equal([512, 515], tok.Encode("hi test", maxLength: 77, addSpecialTokens: false));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ClipTokenizer_ByteLevelUnicode_Punctuation_Contractions_AndLegendaryCleaning()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_clip_tok_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            (Dictionary<string, int> vocab, List<(string Left, string Right)> merges) = BuildSyntheticClipTokenizer();
            WriteClipFiles(dir, vocab, merges);
            var tok = ClipBpeTokenizer.LoadFromDirectory(dir);

            // UTF-8 bytes of 'é' = C3 A9 -> byte-unicode base token C3 (id 0xC3) + end token A9 (id 256 + 0xA9).
            Assert.Equal([0xC3, 256 + 0xA9], tok.EncodeContent("é"));

            // CLIP regex isolates punctuation and contractions ("'t" is a single pre-token).
            // "hi, test!" -> hi(512), "," end(256+44), test(515), "!" end(256+33)
            Assert.Equal([512, 256 + ',', 515, 256 + '!'], tok.EncodeContent("hi, test!"));

            // "don't" -> "don" (d, o, n</w>) + "'t" (' base id 0x27, t</w> id 256+'t')
            Assert.Equal(['d', 'o', 256 + 'n', '\'', 256 + 't'], tok.EncodeContent("don't"));

            // Whitespace collapsing + lowercase + HTML unescape (twice, like CLIP basic_clean).
            Assert.Equal([512, 515], tok.EncodeContent("  HI   TEST  "));
            Assert.Equal([512, 256 + '&', 515], tok.EncodeContent("hi &amp;amp; test"));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ClipTokenizer_LoadsUnifiedTokenizerJson_AndRejectsGenericByteLevelBpe()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_clip_tokjson_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            (Dictionary<string, int> vocab, List<(string Left, string Right)> merges) = BuildSyntheticClipTokenizer();
            var added = new object[]
            {
                new { id = Bos, content = "<|startoftext|>", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true },
                new { id = Eos, content = "<|endoftext|>", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true },
            };
            var clipJson = new Dictionary<string, object?>
            {
                ["version"] = "1.0",
                ["added_tokens"] = added,
                ["normalizer"] = null,
                ["pre_tokenizer"] = new Dictionary<string, object?>
                {
                    ["type"] = "Sequence",
                    ["pretokenizers"] = new object[]
                    {
                        new Dictionary<string, object?>
                        {
                            ["type"] = "Split",
                            ["pattern"] = new Dictionary<string, object?>
                            {
                                ["Regex"] = @"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
                            },
                            ["behavior"] = "Isolated",
                            ["invert"] = false,
                        },
                        new Dictionary<string, object?>
                        {
                            ["type"] = "ByteLevel",
                            ["add_prefix_space"] = false,
                            ["trim_offsets"] = true,
                            ["use_regex"] = false,
                        },
                    },
                },
                ["decoder"] = new Dictionary<string, object?> { ["type"] = "ByteLevel" },
                ["model"] = new Dictionary<string, object?>
                {
                    ["type"] = "BPE",
                    ["dropout"] = null,
                    ["unk_token"] = null,
                    ["continuing_subword_prefix"] = null,
                    ["end_of_word_suffix"] = "</w>",
                    ["fuse_unk"] = false,
                    ["byte_fallback"] = false,
                    ["vocab"] = vocab,
                    ["merges"] = merges.Select(static m => $"{m.Left} {m.Right}").ToArray(),
                },
            };
            string clipPath = Path.Combine(dir, "tokenizer.json");
            File.WriteAllText(clipPath, JsonSerializer.Serialize(clipJson), new UTF8Encoding(false));

            Assert.True(ClipBpeTokenizer.TryLoadFromTokenizerJson(clipPath, out ClipBpeTokenizer? tok));
            Assert.NotNull(tok);
            Assert.Equal(Bos, tok!.BosTokenId);
            Assert.Equal(Eos, tok.EosTokenId);
            Assert.Equal([512, 515], tok.EncodeContent("hi test"));
            Assert.Equal([Bos, 512, 515, Eos], tok.EncodeClip("hi test", 77)[..4]);

            // Generic byte-level BPE tokenizer.json (Qwen-style: no </w> suffix, no <|startoftext|>, only <|endoftext|>)
            // MUST NOT be misdetected as CLIP.
            string genericDir = Path.Combine(dir, "generic");
            Directory.CreateDirectory(genericDir);
            var genericJson = new Dictionary<string, object?>
            {
                ["version"] = "1.0",
                ["added_tokens"] = new object[]
                {
                    new { id = 151643, content = "<|endoftext|>", single_word = false, lstrip = false, rstrip = false, normalized = false, special = true },
                },
                ["normalizer"] = null,
                ["pre_tokenizer"] = new Dictionary<string, object?>
                {
                    ["type"] = "Sequence",
                    ["pretokenizers"] = new object[]
                    {
                        new Dictionary<string, object?> { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["use_regex"] = false },
                    },
                },
                ["model"] = new Dictionary<string, object?>
                {
                    ["type"] = "BPE",
                    ["vocab"] = new Dictionary<string, int> { ["h"] = 0, ["e"] = 1, ["l"] = 2, ["o"] = 3, ["<|endoftext|>"] = 151643 },
                    ["merges"] = Array.Empty<string>(),
                },
            };
            string genericPath = Path.Combine(genericDir, "tokenizer.json");
            File.WriteAllText(genericPath, JsonSerializer.Serialize(genericJson), new UTF8Encoding(false));
            Assert.False(ClipBpeTokenizer.TryLoadFromTokenizerJson(genericPath, out _));
            Assert.False(ClipBpeTokenizer.TryLoadFromDirectory(genericDir, out _));

            string emptyDir = Path.Combine(dir, "empty");
            Directory.CreateDirectory(emptyDir);
            Assert.Throws<FileNotFoundException>(() => ClipBpeTokenizer.LoadFromDirectory(emptyDir));
            Assert.Throws<DirectoryNotFoundException>(() => ClipBpeTokenizer.LoadFromDirectory(Path.Combine(dir, "missing")));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ClipTokenizer_OptionalOfficialCliptVocabGolden_WhenEnvPointsToReferenceTokenizer()
    {
        // Optional local validation against official CLIP vocab.json + merges.txt (point MXENGINE_CLIP_TOKENIZER_DIR at it).
        string? realDir = Environment.GetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR");
        if (string.IsNullOrWhiteSpace(realDir) || !Directory.Exists(realDir))
        {
            return;
        }

        var tok = ClipBpeTokenizer.LoadFromDirectory(realDir);
        Assert.Equal(Bos, tok.BosTokenId);
        Assert.Equal(Eos, tok.EosTokenId);
        Assert.Equal(49408, tok.VocabularySize);
        Assert.Equal([320, 1125, 539, 320, 2368], tok.EncodeContent("a photo of a cat"));
        int[] full = tok.EncodeClip("a photo of a cat", 77);
        Assert.Equal(77, full.Length);
        Assert.Equal(Bos, full[0]);
        Assert.Equal([320, 1125, 539, 320, 2368, Eos], full[1..7]);
        Assert.All(full[7..], id => Assert.Equal(Eos, id));
        Assert.StartsWith("a photo of a cat", tok.Decode(full), StringComparison.Ordinal);
    }

    private static (Dictionary<string, int> Vocab, List<(string Left, string Right)> Merges) BuildSyntheticClipTokenizer()
    {
        var b2u = BuildByteToUnicode();
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int b = 0; b < 256; b++)
        {
            vocab[b2u[b].ToString()] = b;
            vocab[b2u[b] + "</w>"] = 256 + b;
        }
        vocab["hi</w>"] = 512;
        vocab["te"] = 513;
        vocab["tes"] = 514;
        vocab["test</w>"] = 515;
        vocab["<|startoftext|>"] = Bos;
        vocab["<|endoftext|>"] = Eos;
        var merges = new List<(string Left, string Right)>
        {
            ("h", "i</w>"),
            ("t", "e"),
            ("te", "s"),
            ("tes", "t</w>"),
        };
        return (vocab, merges);
    }

    private static void WriteClipFiles(string dir, Dictionary<string, int> vocab, List<(string Left, string Right)> merges)
    {
        File.WriteAllText(Path.Combine(dir, "vocab.json"), JsonSerializer.Serialize(vocab), new UTF8Encoding(false));
        var sb = new StringBuilder();
        sb.Append("#version: 0.2\n");
        foreach ((string left, string right) in merges)
        {
            sb.Append(left).Append(' ').Append(right).Append('\n');
        }
        File.WriteAllText(Path.Combine(dir, "merges.txt"), sb.ToString(), new UTF8Encoding(false));
    }

    private static char[] BuildByteToUnicode()
    {
        var table = new char[256];
        var used = new bool[256];
        for (int b = '!'; b <= '~'; b++) { table[b] = (char)b; used[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { table[b] = (char)b; used[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { table[b] = (char)b; used[b] = true; }
        int extra = 256;
        for (int b = 0; b < 256; b++) if (!used[b]) table[b] = (char)extra++;
        return table;
    }
}
