using System.Runtime.InteropServices;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceLmTraceDebugTests
{
    private readonly ITestOutputHelper _output;
    public AceLmTraceDebugTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void TraceVisits_CompareWithOfficial()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string tracePath = Path.Combine(repo!, ".tmp", "trace", "official_lm_trace.npz");
        if (!File.Exists(tracePath)) { _output.WriteLine("no trace"); return; }
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        Assert.NotNull(checkpoint);
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "manifest.json")));
        JsonElement inputs = manifest.RootElement.GetProperty("inputs");
        using JsonDocument tokDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "tokenizer.json")));
        string chat = tokDoc.RootElement.GetProperty("lm").GetProperty("cases")[1].GetProperty("chat").GetString()!;
        HuggingFaceTokenizer lmTok = HuggingFaceTokenizer.FromJsonBytes(
            MxEngine.Formats.SafeTensorsReader.ReadTensorBytes(checkpoint!, "text_encoders.ace_lm_tokenizer_json"));
        int[] prefixIds = lmTok.Encode(chat);
        using var npz = new NpzReader(tracePath);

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
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint!, tensorFilter: AceMusicFlashLm.WeightFilter);
            var lm = new AceMusicFlashLm(ctx, weights, lmTok);
            using var session = new FlashLmSession(ctx, weights, prefixIds.Length, 2, "plan", enableCudaGraph: false, traceVisits: true);
            FlashLmStepResult step0 = session.Prefill(prefixIds);

            float[] expEmbed = npz.GetFloat32("embed_out");
            // Read trace: [32, 91, 2048] bf16
            int rows = prefixIds.Length;
            var trace = new ushort[32 * rows * 2048];
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync(ctx, trace.AsSpan(), session.VisitTraceBuffer));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));

            for (int v = 0; v < 32; v++)
            {
                // Official trace hooks record x after the layer call, and Qwen35TransformerBlock
                // mutates x in place, so visit_{v}_out is the post-layer hidden state of visit v.
                float[] exp = npz.GetFloat32($"visit_{v}_out");
                double max = 0, sum = 0; int cnt = 0;
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < 2048; c++)
                    {
                        float got = FlashLmSession.Bf16ToFloat(trace[(v * rows + r) * 2048 + c]);
                        int idx = r * 2048 + c;
                        double d = Math.Abs(exp[idx] - got);
                        if (d > max) max = d;
                        sum += d; cnt++;
                    }
                }
                _output.WriteLine($"visit {v,2}: max|d|={max:E3} mean|d|={sum / cnt:E3}");
                if (v == 0) { _output.WriteLine($"embed check: exp[0]={expEmbed[0]:F5}"); }
            }
            using var lmNpz = new NpzReader(Path.Combine(goldenDir, "lm.npz"));
            float[] expHead = lmNpz.GetFloat32("plan_head_input_0");
            double hmax = 0, hsum = 0;
            for (int c = 0; c < 2048; c++) { double d = Math.Abs(expHead[c] - step0.HeadInput[c]); hmax = Math.Max(hmax, d); hsum += d; }
            _output.WriteLine($"head_input: max={hmax:E3} mean={hsum / 2048:E3}");
        }
    }
}
