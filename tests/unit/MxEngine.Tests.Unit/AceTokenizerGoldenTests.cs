using System.Text.Json;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the two ACE-Music embedded tokenizers against fixtures exported from the
/// official ComfyUI implementation (ADR-0005, <c>tools/golden/ace/tokenizer.json</c>).
/// </summary>
public sealed class AceTokenizerGoldenTests
{
    private readonly ITestOutputHelper _output;

    public AceTokenizerGoldenTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static string GoldenDir()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string dir = Path.Combine(repo!, "tools", "golden", "ace");
        Assert.True(Directory.Exists(dir), $"Golden fixture directory missing: {dir}");
        return dir;
    }

    [Fact]
    public void AceTokenizers_MatchComfyGoldenIdsAndDecode()
    {
        string dir = GoldenDir();
        string tokPath = Path.Combine(dir, "tokenizer.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(tokPath));
        JsonElement root = doc.RootElement;

        // The embedded tokenizer bytes live inside the checkpoint; extract them the same way the
        // runtime will (text_encoders.ace_lm_tokenizer_json / text_encoders.ace_dit_tokenizer_json).
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available (set MXENGINE_ACE_CHECKPOINT or place the model under the models root).");
            if (GpuTestSupport.RequireWeights)
            {
                Assert.Fail("ACE checkpoint is required (MXENGINE_REQUIRE_GPU_WEIGHTS=1).");
            }
            return;
        }

        HuggingFaceTokenizer lmTok = HuggingFaceTokenizer.FromJsonBytes(
            MxEngine.Formats.SafeTensorsReader.ReadTensorBytes(checkpoint, "text_encoders.ace_lm_tokenizer_json"));
        HuggingFaceTokenizer ditTok = HuggingFaceTokenizer.FromJsonBytes(
            MxEngine.Formats.SafeTensorsReader.ReadTensorBytes(checkpoint, "text_encoders.ace_dit_tokenizer_json"));

        Assert.Equal(root.GetProperty("lm").GetProperty("vocab_size").GetInt32(), lmTok.VocabularySize);
        Assert.Equal(root.GetProperty("dit").GetProperty("vocab_size").GetInt32(), ditTok.VocabularySize);

        int cases = 0;
        foreach (JsonElement c in root.GetProperty("lm").GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            int[] expectedChat = ReadIds(c.GetProperty("lm_chat_ids"));
            int[] expectedPrefix = ReadIds(c.GetProperty("lm_prefix_ids"));
            string chat = c.GetProperty("chat").GetString()!;

            int[] gotChat = lmTok.Encode(chat);
            AssertIdsEqual(expectedChat, gotChat, $"lm/{name}/chat");

            // lm_prefix = encode(chat + plan + "\n<abc>\n")
            string plan = c.GetProperty("plan").GetString()!;
            int[] gotPrefix = lmTok.Encode(chat + plan + "\n<abc>\n");
            AssertIdsEqual(expectedPrefix, gotPrefix, $"lm/{name}/prefix");
            cases++;
        }

        foreach (JsonElement c in root.GetProperty("dit").GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            int[] expected = ReadIds(c.GetProperty("ids"));
            int[] got = ditTok.Encode(c.GetProperty("text").GetString()!);
            AssertIdsEqual(expected, got, $"dit/{name}");
            cases++;
        }

        int decodeCases = 0;
        foreach (JsonElement c in root.GetProperty("decode_cases").EnumerateArray())
        {
            int[] ids = ReadIds(c.GetProperty("ids"));
            bool skip = c.GetProperty("skip_special_tokens").GetBoolean();
            string expected = c.GetProperty("text").GetString()!;
            string got = lmTok.Decode(ids, skip);
            Assert.Equal(expected, got);
            decodeCases++;
        }

        _output.WriteLine($"ACE tokenizer golden: {cases} encode cases, {decodeCases} decode cases matched.");
        Assert.True(cases >= 8);
        Assert.True(decodeCases >= 5);
    }

    private static int[] ReadIds(JsonElement el)
    {
        var ids = new int[el.GetArrayLength()];
        int i = 0;
        foreach (JsonElement v in el.EnumerateArray())
        {
            ids[i++] = v.GetInt32();
        }
        return ids;
    }

    private static void AssertIdsEqual(int[] expected, int[] actual, string label)
    {
        if (expected.AsSpan().SequenceEqual(actual))
        {
            return;
        }
        int firstDiff = 0;
        int min = Math.Min(expected.Length, actual.Length);
        while (firstDiff < min && expected[firstDiff] == actual[firstDiff])
        {
            firstDiff++;
        }
        string expSlice = string.Join(",", expected.Skip(Math.Max(0, firstDiff - 3)).Take(8));
        string actSlice = string.Join(",", actual.Skip(Math.Max(0, firstDiff - 3)).Take(8));
        Assert.Fail(
            $"{label}: token id mismatch at index {firstDiff} (expected len {expected.Length}, got {actual.Length}). " +
            $"expected[{firstDiff - 3}..]={expSlice} actual={actSlice}");
    }
}
