using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the ACE-Music FlashLM against the official ComfyUI implementation
/// (ADR-0005, <c>tools/golden/ace/lm.json</c> + <c>lm.npz</c>): step-0 prefill, step-1 decode and
/// the full greedy token sequence for the plan / abc / music stages.
/// </summary>
[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceFlashLmGoldenTests
{
    private readonly ITestOutputHelper _output;

    public AceFlashLmGoldenTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void FlashLm_GreedyStages_MatchComfyGolden()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required (MXENGINE_REQUIRE_GPU_WEIGHTS=1).");
            return;
        }

        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "manifest.json")));
        JsonElement inputs = manifest.RootElement.GetProperty("inputs");
        string caption = inputs.GetProperty("caption").GetString()!;
        string lyrics = inputs.GetProperty("lyrics").GetString()!;
        string fixedPlan = inputs.GetProperty("plan").GetString()!;
        int seed = inputs.GetProperty("seed").GetInt32();

        using JsonDocument tokDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "tokenizer.json")));
        string goldenChat = tokDoc.RootElement.GetProperty("lm").GetProperty("cases")[1].GetProperty("chat").GetString()!;
        string chat = AceChatTemplate.BuildChat(caption, lyrics, useAbc: true);
        Assert.Equal(goldenChat, chat);

        HuggingFaceTokenizer lmTok = HuggingFaceTokenizer.FromJsonBytes(
            MxEngine.Formats.SafeTensorsReader.ReadTensorBytes(checkpoint, "text_encoders.ace_lm_tokenizer_json"));

        using JsonDocument lmDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "lm.json")));
        using var npz = new NpzReader(Path.Combine(goldenDir, "lm.npz"));

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 12UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            Stopwatch loadSw = Stopwatch.StartNew();
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint, tensorFilter: AceMusicFlashLm.WeightFilter);
            loadSw.Stop();
            _output.WriteLine(
                $"Loaded ACE LM weights {weights.TotalUploadedBytes / (1024.0 * 1024.0 * 1024.0):F2} GiB in {loadSw.Elapsed.TotalSeconds:F1}s");

            var lm = new AceMusicFlashLm(ctx, weights, lmTok);

            foreach (JsonElement c in lmDoc.RootElement.GetProperty("cases").EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!;
                string stage = c.GetProperty("stage").GetString()!;
                int limit = c.GetProperty("limit").GetInt32();
                int prefixLen = c.GetProperty("prefix_len").GetInt32();
                int[] expectedTokens = ReadIntArray(c.GetProperty("tokens"));
                JsonElement s = c.GetProperty("sampling");
                var sampling = new AceStageSampling(
                    s[0].GetInt32(), s[1].GetSingle(), s[2].GetSingle(), s[3].GetInt32(), s[4].GetSingle());

                string prefixText = stage switch
                {
                    "plan" => chat,
                    "abc" => chat + fixedPlan + "\n<abc>\n",
                    "music" => chat + fixedPlan + "\n\n",
                    _ => throw new InvalidOperationException($"Unknown stage {stage}"),
                };
                int[] prefixIds = lmTok.Encode(prefixText);
                Assert.Equal(prefixLen, prefixIds.Length);

                using FlashLmSession session = lm.CreateSession(prefixIds, limit, stage, enableCudaGraph: true);
                Assert.Equal(AceStageSampler.LogitCountForStage(stage), session.LogitCount);

                // Step 0: prefill of the full prefix.
                FlashLmStepResult step0 = session.Prefill(prefixIds);
                CompareStep(name, 0, npz, step0, stage, expectedTokens[0]);

                // Step 1: decode of the first generated token at position prefixLen.
                int raw0 = stage == "music" ? AceStageSampler.MusicRowToToken(ArgMax(step0.Logits)) : ArgMax(step0.Logits);
                FlashLmStepResult step1 = session.Decode(raw0, prefixLen);
                CompareStep(name, 1, npz, step1, stage, expectedTokens[1]);

                // Full greedy generation.
                Stopwatch genSw = Stopwatch.StartNew();
                int[] gotTokens = lm.GenerateStage(prefixIds, limit, stage, (ulong)seed, sampling);
                genSw.Stop();
                _output.WriteLine($"[{name}] GenerateStage: {gotTokens.Length} tokens in {genSw.Elapsed.TotalSeconds:F2}s");
                Assert.Equal(expectedTokens, gotTokens);
            }
        }
    }

    private void CompareStep(string name, int step, NpzReader npz, FlashLmStepResult result, string stage, int expectedToken)
    {
        float[] expHead = npz.GetFloat32($"{name}_head_input_{step}");
        float[] expLogits = npz.GetFloat32($"{name}_logits_{step}");
        Assert.Equal(expHead.Length, result.HeadInput.Length);
        Assert.Equal(expLogits.Length, result.Logits.Length);

        (double headMax, double headMean) = Diff(expHead, result.HeadInput);
        (double logitMax, double logitMean) = Diff(expLogits, result.Logits);
        int argmax = ArgMax(result.Logits);
        int rawToken = stage == "music" ? AceStageSampler.MusicRowToToken(argmax) : argmax;
        int normalized = stage == "music" ? rawToken - AceMusicConstants.MusicStart : rawToken;
        _output.WriteLine(
            $"[{name}] step {step}: head max|d|={headMax:E3} mean|d|={headMean:E3}; " +
            $"logits max|d|={logitMax:E3} mean|d|={logitMean:E3}; argmax={argmax} -> token {normalized} (expected {expectedToken})");
        Assert.Equal(expectedToken, normalized);
        Assert.True(headMax < 1.5 && headMean < 0.15, $"{name} step {step}: head_input max abs diff {headMax} too large");
        Assert.True(logitMax < 1.5 && logitMean < 0.3, $"{name} step {step}: logits max abs diff {logitMax} too large");
    }

    private static (double MaxAbs, double MeanAbs) Diff(float[] expected, float[] actual)
    {
        double max = 0.0;
        double sum = 0.0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs((double)expected[i] - actual[i]);
            if (double.IsNaN(d)) return (double.PositiveInfinity, double.PositiveInfinity);
            if (d > max) max = d;
            sum += d;
        }
        return (max, sum / Math.Max(1, expected.Length));
    }

    private static int ArgMax(float[] logits)
    {
        int best = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    private static int[] ReadIntArray(JsonElement el)
    {
        var ids = new int[el.GetArrayLength()];
        int i = 0;
        foreach (JsonElement v in el.EnumerateArray()) ids[i++] = v.GetInt32();
        return ids;
    }
}
