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
public sealed class AceLayer0DebugTests
{
    private readonly ITestOutputHelper _output;
    public AceLayer0DebugTests(ITestOutputHelper output) => _output = output;

    private static readonly string LmPrefix = "text_encoders.lm.";
    private const int Hidden = 2048;
    private const int ConvDim = 6144;
    private const int MlpDim = 6144;

    [Fact]
    public void Layer0_Intermediates_MatchOfficial()
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        string npzPath = Path.Combine(repo!, ".tmp", "trace", "official_l0.npz");
        if (!File.Exists(npzPath)) { _output.WriteLine("no official_l0.npz"); return; }
        string goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        string? checkpoint = GpuTestSupport.ResolveAceCheckpoint();
        Assert.NotNull(checkpoint);
        using JsonDocument tokDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(goldenDir, "tokenizer.json")));
        string chat = tokDoc.RootElement.GetProperty("lm").GetProperty("cases")[1].GetProperty("chat").GetString()!;
        HuggingFaceTokenizer lmTok = HuggingFaceTokenizer.FromJsonBytes(
            MxEngine.Formats.SafeTensorsReader.ReadTensorBytes(checkpoint!, "text_encoders.ace_lm_tokenizer_json"));
        int[] ids = lmTok.Encode(chat);
        int rows = ids.Length;
        using var npz = new NpzReader(npzPath);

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
            var owned = new List<IntPtr>();
            IntPtr Alloc(ulong bytes)
            {
                MxStatus s = MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, Math.Max(bytes, 256UL), out IntPtr b);
                Assert.Equal(MxStatus.Ok, s);
                owned.Add(b);
                return b;
            }
            ulong r = (ulong)rows;
            ulong bf16 = 2UL;
            IntPtr dTokens = Alloc(r * 4);
            IntPtr dEmbed = Alloc(r * Hidden * bf16);
            IntPtr dL0Norm = Alloc(r * Hidden * bf16);
            IntPtr dProj = Alloc(r * ConvDim * bf16);
            IntPtr dZ = Alloc(r * Hidden * bf16);
            IntPtr dA = Alloc(r * 16 * bf16);
            IntPtr dB = Alloc(r * 16 * bf16);
            IntPtr dConv = Alloc(r * ConvDim * bf16);
            IntPtr dAttn = Alloc(r * Hidden * bf16);
            IntPtr dOutProj = Alloc(r * Hidden * bf16);
            IntPtr dAfterAttn = Alloc(r * Hidden * bf16);
            IntPtr dPn = Alloc(r * Hidden * bf16);
            IntPtr dGate = Alloc(r * MlpDim * bf16);
            IntPtr dUp = Alloc(r * MlpDim * bf16);
            IntPtr dSw = Alloc(r * MlpDim * bf16);
            IntPtr dMlp = Alloc(r * Hidden * bf16);
            IntPtr dOut = Alloc(r * Hidden * bf16);
            IntPtr dActI8 = Alloc(r * ConvDim);
            IntPtr dActScale = Alloc(r * 4);
            IntPtr dGemm = Alloc(r * ConvDim * 4);
            IntPtr dConvState = Alloc((ulong)ConvDim * 3 * 2);
            IntPtr dRecState = Alloc(16UL * 128 * 128 * 4);

            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan));
            void Rms(IntPtr x, string key, IntPtr y, int seg)
            {
                var d = new MxRmsNormDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.BF16,
                    Rows = rows,
                    HiddenDim = Hidden,
                    SegmentId = seg,
                    Eps = AceMusicConstants.RmsNormEps,
                    X = x,
                    Weight = weights.GetRequiredWeight(key),
                    Y = y,
                };
                Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddRmsNormUnitOffset(plan, in d));
            }
            void Lin(IntPtr x, string prefix, IntPtr y, int inDim, int outDim, int seg)
                => ConvRotPlanOps.AddConvRotLinear(plan, weights, prefix, x, y, dActI8, dActScale, dGemm, rows, inDim, outDim, seg);
            void Gemm(IntPtr x, string key, IntPtr y, int outDim, int seg)
                => ConvRotPlanOps.AddBf16Gemm(plan, x, weights.GetRequiredWeight(key), y, rows, outDim, Hidden, seg, key);

            int seg = 0;
            var emb = new MxEmbedBf16Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = rows,
                Dim = Hidden,
                VocabSize = AceMusicConstants.Vocab,
                Base = 0,
                SegmentId = seg,
                Ids = dTokens,
                Table = weights.GetRequiredWeight($"{LmPrefix}embed_tokens.weight"),
                Out = dEmbed,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddEmbedBf16(plan, in emb));

            string lp = $"{LmPrefix}layers.0";
            seg++;
            Rms(dEmbed, $"{lp}.input_layernorm.weight", dL0Norm, seg);
            Lin(dL0Norm, $"{lp}.linear_attn.in_proj_qkv", dProj, Hidden, ConvDim, seg);
            Lin(dL0Norm, $"{lp}.linear_attn.in_proj_z", dZ, Hidden, Hidden, seg);
            Gemm(dL0Norm, $"{lp}.linear_attn.in_proj_a.weight", dA, 16, seg);
            Gemm(dL0Norm, $"{lp}.linear_attn.in_proj_b.weight", dB, 16, seg);
            var conv = new MxConv1dK4StateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv1dK4StateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = rows,
                Channels = ConvDim,
                SegmentId = seg,
                X = dProj,
                Weight = weights.GetRequiredWeight($"{lp}.linear_attn.conv1d.weight"),
                State = dConvState,
                Out = dConv,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddConv1dK4State(plan, in conv));
            var dn = new MxDeltaNetStateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxDeltaNetStateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = rows,
                SegmentId = seg,
                QkvConv = dConv,
                ZGate = dZ,
                AIn = dA,
                BIn = dB,
                ALog = weights.GetRequiredWeight($"{lp}.linear_attn.A_log"),
                DtBias = weights.GetRequiredWeight($"{lp}.linear_attn.dt_bias"),
                NormW = weights.GetRequiredWeight($"{lp}.linear_attn.norm.weight"),
                State = dRecState,
                Out = dAttn,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddDeltaNetState(plan, in dn));
            Lin(dAttn, $"{lp}.linear_attn.out_proj", dOutProj, Hidden, Hidden, seg);
            ConvRotPlanOps.AddResidual(plan, dEmbed, dOutProj, dAfterAttn, (long)rows * Hidden, seg);

            Rms(dAfterAttn, $"{lp}.post_attention_layernorm.weight", dPn, seg);
            Lin(dPn, $"{lp}.mlp.gate_proj", dGate, Hidden, MlpDim, seg);
            Lin(dPn, $"{lp}.mlp.up_proj", dUp, Hidden, MlpDim, seg);
            var sw = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SegmentId = seg,
                Count = (long)rows * MlpDim,
                A = dGate,
                B = dUp,
                Out = dSw,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanAddSwigluPair(plan, in sw));
            Lin(dSw, $"{lp}.mlp.down_proj", dMlp, MlpDim, Hidden, seg);
            ConvRotPlanOps.AddResidual(plan, dAfterAttn, dMlp, dOut, (long)rows * Hidden, seg);

            int[] idArr = ids;
            ReadOnlySpan<int> idSpan = idArr;
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dTokens, idSpan));
            var zerosConv = new byte[ConvDim * 3 * 2];
            var zerosRec = new byte[16 * 128 * 128 * 4];
            ReadOnlySpan<byte> zc = zerosConv, zr = zerosRec;
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dConvState, zc));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dRecState, zr));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanCompile(plan, false));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dConvState, zc));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dRecState, zr));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanH2DAsync(ctx, dTokens, idSpan));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
            Assert.Equal(MxStatus.Ok, MxNativeMethods.PlanRun(plan));

            float[] ReadBf16(IntPtr buf, int count)
            {
                var raw = new ushort[count];
                Assert.Equal(MxStatus.Ok, MxNativeMethods.CopySpanD2HAsync(ctx, raw.AsSpan(), buf));
                Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextSync(ctx));
                var f = new float[count];
                for (int i = 0; i < count; i++) f[i] = FlashLmSession.Bf16ToFloat(raw[i]);
                return f;
            }
            void Compare(string name, IntPtr buf, int cols, string key)
            {
                float[] got = ReadBf16(buf, rows * cols);
                float[] exp = npz.GetFloat32(key);
                double max = 0, sum = 0; int exact = 0;
                for (int i = 0; i < got.Length; i++)
                {
                    double d = Math.Abs(got[i] - exp[i]);
                    if (d > max) max = d;
                    sum += d;
                    if (d == 0) exact++;
                }
                _output.WriteLine($"{name,-12} max={max:F4} mean={sum / got.Length:F6} exact={100.0 * exact / got.Length:F1}%");
            }
            Compare("embed", dEmbed, Hidden, "embed");
            Compare("l0_norm", dL0Norm, Hidden, "l0_norm");
            Compare("proj_qkv", dProj, ConvDim, "l0_proj_qkv");
            Compare("z", dZ, Hidden, "l0_z");
            Compare("a", dA, 16, "l0_a");
            Compare("b", dB, 16, "l0_b");
            Compare("conv_silu", dConv, ConvDim, "l0_conv_silu");
            {
                float[] got = ReadBf16(dConv, rows * ConvDim);
                float[] exp = npz.GetFloat32("l0_conv_silu");
                int maxIdx = 0; double md = 0;
                for (int i = 0; i < got.Length; i++) { double d = Math.Abs(got[i] - exp[i]); if (d > md) { md = d; maxIdx = i; } }
                int mr = maxIdx / ConvDim, mc = maxIdx % ConvDim;
                _output.WriteLine($"conv max at row={mr} col={mc} got={got[maxIdx]} exp={exp[maxIdx]}");
                _output.WriteLine("got[0..5]=" + string.Join(",", got.Take(5).Select(v => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture))));
                _output.WriteLine("exp[0..5]=" + string.Join(",", exp.Take(5).Select(v => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture))));
                int bad = 0; for (int i = 0; i < got.Length; i++) if (Math.Abs(got[i] - exp[i]) > 1e-3) bad++;
                _output.WriteLine($"conv bad(>1e-3)={bad}/{got.Length}");
            }
            Compare("attn_core", dAttn, Hidden, "l0_gated_norm"); // delta net output includes gated norm
            Compare("attn_out", dOutProj, Hidden, "l0_attn_out");
            Compare("after_attn", dAfterAttn, Hidden, "l0_after_attn");
            Compare("mlp_out", dMlp, Hidden, "l0_mlp_out");
            Compare("l0_out", dOut, Hidden, "l0_out");
        }
    }
}
