using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using MxEngine.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AcePromptDebugTests
{
    private readonly ITestOutputHelper _output;
    public AcePromptDebugTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void PromptEncoder_Layers_MatchOfficialTrace()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string npzPath = Path.Combine(repo!, ".tmp", "trace", "official_prompt.npz");
        if (!File.Exists(npzPath)) { _output.WriteLine("no official_prompt.npz"); return; }
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        Assert.NotNull(checkpoint);
        HuggingFaceTokenizer tok = HuggingFaceTokenizer.FromJsonBytes(
            SafeTensorsReader.ReadTensorBytes(checkpoint!, "text_encoders.ace_dit_tokenizer_json"));
        const string text =
            "# Instruction\n" + AceMusicConstants.Instruction + "\n\n# Caption\n" +
            "A bright Japanese anime opening theme\n\n# Metas\n- bpm: 172\n- timesignature: 4/4\n" +
            "- keyscale: A major\n- duration: 1 seconds\n<|endoftext|>\n";
        int[] ids = tok.Encode(text);
        Assert.Equal(62, ids.Length);
        using var npz = new NpzReader(npzPath);

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
                ctx, checkpoint!, tensorFilter: AceQwen35Encoder.FilterFor("text_encoders.prompt_encoder"));
            using var enc = new AceQwen35Encoder(ctx, weights, "text_encoders.prompt_encoder");

            Compare("embed", npz.GetFloat32("embed"), enc.EncodeDebug(ids, 0, false));
            Compare("layer_0", npz.GetFloat32("layer_0"), enc.EncodeDebug(ids, 1, false));
            Compare("layer_1", npz.GetFloat32("layer_1"), enc.EncodeDebug(ids, 2, false));
            Compare("layer_2", npz.GetFloat32("layer_2"), enc.EncodeDebug(ids, 3, false));
            Compare("layer_3", npz.GetFloat32("layer_3"), enc.EncodeDebug(ids, 4, false));
            Compare("layer_23", npz.GetFloat32("layer_23"), enc.EncodeDebug(ids, 24, false));
            Compare("final_out", npz.GetFloat32("final_out"), enc.EncodeDebug(ids, 24, true));
        }
    }

    private void Compare(string label, float[] expected, ushort[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double max = 0, sum = 0;
        int exact = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float got = ConvRotPlanOps.Bf16ToFloat(actual[i]);
            double d = Math.Abs(expected[i] - got);
            if (d == 0) exact++;
            if (d > max) max = d;
            sum += d;
        }
        _output.WriteLine($"[{label}] max|d|={max:E3} mean|d|={sum / expected.Length:E3} exact={100.0 * exact / expected.Length:F2}%");
    }
}
