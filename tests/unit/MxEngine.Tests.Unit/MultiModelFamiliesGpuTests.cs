using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.QwenImage;
using MxEngine.Models.YuE2;
using MxEngine.Models.ZImage;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.YuE2;
using MxEngine.Nodes.ZImage;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class MultiModelFamiliesGpuTests
{
    private readonly ITestOutputHelper _output;

    public MultiModelFamiliesGpuTests(ITestOutputHelper output) => _output = output;

    private sealed class DummyModel : IModelHandle
    {
        public string ArchitectureId => "dummy";
        public string Fingerprint => "dummy-fp";
    }

    private sealed class DummyMusicModel : IModelHandle, IAbcNotationGenerator, IMusicConditioningEncoder
    {
        public string ArchitectureId => "dummy-music";
        public string Fingerprint => "dummy-music-fp";

        public string GenerateAbc(string tags, string lyrics) => $"X:1\nT:{tags}\n% lyric_chars:{lyrics.Length}";

        public (ConditioningPayload Positive, ConditioningPayload Negative) EncodeMusicConditioning(
            string tags, string lyrics, string? abcNotation)
        {
            var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["tags"] = tags,
                ["lyrics"] = lyrics,
                ["abc_notation"] = abcNotation,
            };
            ushort[] hidden = new ushort[64 * 2048];
            Array.Fill(hidden, (ushort)0x3C00);
            return (
                new ConditioningPayload(64, 2048, hidden, new byte[64], meta),
                new ConditioningPayload(64, 2048, new ushort[64 * 2048], new byte[64], meta));
        }
    }

    private sealed class DummyTextEnc : ITextEncoderHandle
    {
        public string Fingerprint => "dummy-te";
        public ConditioningPayload Encode(string prompt) => new(64, 4096, new ushort[64 * 4096], new byte[64]);
    }

    private sealed class DummyAudioEnc : IAudioEncoderHandle, IMusicNotationEncoder
    {
        public string Fingerprint => "dummy-ae";
        public AudioConditioningPayload Encode(AudioPayload audio) => new(64, 512, new float[64 * 512]);
        public string AudioToAbc(AudioPayload audio) => $"X:1\n% samples:{audio.SamplesInterleaved.Length}";
    }

    private sealed class PlainAudioEnc : IAudioEncoderHandle
    {
        public string Fingerprint => "plain-ae";
        public AudioConditioningPayload Encode(AudioPayload audio) => new(64, 512, new float[64 * 512]);
    }

    private sealed class DummyVae : IVaeHandle
    {
        public string Fingerprint => "dummy-vae";
        public ImagePayload Decode(LatentPayload latent) => new(1, 16, 16, new float[16 * 16 * 3]);
    }

    [Fact]
    public void ZImage_QwenImage_YuE2_Nodes_AllInheritNodeBaseAndExecuteCleanly()
    {
        var m = new DummyModel();
        var te = new DummyTextEnc();
        var ae = new DummyAudioEnc();
        var vae = new DummyVae();
        var img = new ImagePayload(1, 64, 64, new float[64 * 64 * 3]);
        var cond = new ConditioningPayload(64, 4096, new ushort[64 * 4096], new byte[64]);
        var aud = new AudioPayload(16000, 1, new float[16000]);

        // Z-Image family nodes (V6 + ControlNet + Nunchaku)
        var aura = new ModelSamplingAuraFlowNode();
        Assert.IsAssignableFrom<NodeBase>(aura);
        Assert.IsType<ConfiguredModelHandle>(aura.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m }))["model"]);

        var zero = new ConditioningZeroOutNode();
        var zc = Assert.IsType<ConditioningPayload>(zero.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["conditioning"] = cond }))["conditioning"]);
        Assert.All(zc.HiddenStatesBf16, v => Assert.Equal((ushort)0, v));

        var cn = new ZImageControlNetApplyNode();
        Assert.IsType<ConfiguredModelHandle>(cn.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["vae"] = vae, ["control_image"] = img }))["model"]);

        // Qwen-Image 2.1 nodes
        var qTe = new TextEncodeQwenImage21Node();
        Assert.IsAssignableFrom<NodeBase>(qTe);
        Assert.IsType<ConditioningPayload>(qTe.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["text_encoder"] = te, ["prompt"] = "studio portrait" }))["conditioning"]);
        var qCache = new QwenImage21CacheNode();
        Assert.IsType<ConfiguredModelHandle>(qCache.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m }))["model"]);

        // YuE2 nodes
        var yLat = Assert.IsType<LatentPayload>(new EmptyYuE2LatentAudioNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["duration_sec"] = 10.0f }))["latent"]);
        Assert.Equal("yue2-audio-64", yLat.Format.ModelFamilyId);
        Assert.Equal(250, yLat.BatchSize);

        string abcFromAudio = Assert.IsType<string>(new SheetSage2AudioToAbcNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["audio_encoder"] = ae, ["audio"] = aud }))["abc_notation"]);
        Assert.Contains("samples:16000", abcFromAudio, StringComparison.Ordinal);

        var musicModel = new DummyMusicModel();
        string generatedAbc = Assert.IsType<string>(new YuE2GenerateAbcNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = musicModel, ["tags"] = "pop", ["lyrics"] = "hello" }))["abc_notation"]);
        Assert.Contains("T:pop", generatedAbc, StringComparison.Ordinal);

        var yMus = new YuE2GenerateMusicNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = musicModel, ["tags"] = "pop", ["lyrics"] = "hello" }));
        var yPos = Assert.IsType<ConditioningPayload>(yMus["positive"]);
        Assert.Equal("pop", yPos.Metadata!["tags"]);
        Assert.Contains(yPos.HiddenStatesBf16, v => v != 0);

        // Audit P0-02: handles without real music capabilities must fail explicitly (no hardcoded ABC / zero conditioning).
        Assert.Throws<NotSupportedException>(() => new YuE2GenerateAbcNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["tags"] = "pop", ["lyrics"] = "hello" })));
        Assert.Throws<NotSupportedException>(() => new YuE2GenerateMusicNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["tags"] = "pop", ["lyrics"] = "hello" })));
        Assert.Throws<NotSupportedException>(() => new SheetSage2AudioToAbcNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["audio_encoder"] = new PlainAudioEnc(), ["audio"] = aud })));
    }

    [GpuWeightsFact(Required =
        "ComfyUI_Z-Image-V6/ComfyUI/models|diffusion_models/nitrofusion2_int8_convrot_gptq.safetensors && " +
        "ComfyUI_Qwen-Image-2.1/ComfyUI/models|diffusion_models/qwen_image_2.1_int8_convrot.safetensors && " +
        "ComfyUI_YuE2/ComfyUI/models|checkpoints/yue2_3b_int8_convrot.safetensors")]
    public void ZImage_QwenImage21_YuE2_RealWeights_KernelSmoke_GpuVerified()
    {
        string zRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Z-Image-V6/ComfyUI/models",
            "diffusion_models/nitrofusion2_int8_convrot_gptq.safetensors")
            ?? throw new FileNotFoundException("Z-Image weights not found.");
        string qRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Qwen-Image-2.1/ComfyUI/models",
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors")
            ?? throw new FileNotFoundException("Qwen-Image 2.1 weights not found.");
        string yRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_YuE2/ComfyUI/models",
            "checkpoints/yue2_3b_int8_convrot.safetensors")
            ?? throw new FileNotFoundException("YuE2 weights not found.");

        string zImgDit = Path.Combine(zRoot, "diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string zImgGguf = Path.Combine(zRoot, "unet", "nf2-Q4_K_M.gguf");
        string qwen21Dit = Path.Combine(qRoot, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors");
        string yue2Dit = Path.Combine(yRoot, "checkpoints", "yue2_3b_int8_convrot.safetensors");
        string sheetSage = Path.Combine(yRoot, "audio_encoders", "sheetsage2_bf16.safetensors");

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        Assert.Equal(MxNativeMethods.ExpectedAbiVersion, MxNativeMethods.GetAbiVersion());

        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 22UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        using (var stageMgr = new StageResidencyManager(22L * 1024 * 1024 * 1024, ResidencyPolicy.StageOnDemand))
        {
            const long GiB = 1024L * 1024 * 1024;
            var sw = Stopwatch.StartNew();

            // 1. Z-Image (V6 + ControlNet + GGUF + RoPE + Timestep AdaLN + FlashAttention-2 SDPA!)
            var zDit = stageMgr.AcquireStage("zimage_dit", 6 * GiB, () => ZImageDitPlan.Create(ctx, zImgDit, seqLen: 64, maxLayers: 30, enableControlNetResidual: true, enableCudaGraph: false));
            ushort[] zIn = new ushort[64 * ZImageDitPlan.HiddenDim];
            Array.Fill(zIn, (ushort)0x3C00);
            sw.Restart();
            float[] zOut100 = zDit.Forward(zIn, timestep: 100.0f);
            double zMs = sw.Elapsed.TotalMilliseconds;
            float[] zOut900 = zDit.Forward(zIn, timestep: 900.0f);
            float tDiff = 0f;
            for (int i = 0; i < zOut100.Length; i++) tDiff = MathF.Max(tDiff, MathF.Abs(zOut100[i] - zOut900[i]));
            _output.WriteLine($"[Z-Image] NitroFusion2 Int8-ConvRot (ALL 30L + RoPE + AdaLN + FlashSDPA, seq=64): {zMs:F1} ms, tDiff(100 vs 900)={tDiff:F4}, finite={zOut100.All(float.IsFinite)}");
            Assert.All(zOut100, v => Assert.True(float.IsFinite(v)));
            Assert.True(tDiff > 1e-4f, "ZImageDitPlan must respond to diffusion timestep conditioning (Audit S0-04)!");
            stageMgr.EvictStage("zimage_dit", "done");

            if (File.Exists(zImgGguf))
            {
                sw.Restart();
                (GgufHeader zHdr, string zTensor, float[] zQ4) = ZImageDitPlan.ProbeGgufOnGpu(ctx, zImgGguf, maxBlocks: 64);
                _output.WriteLine($"[Z-Image GGUF] nf2-Q4_K_M ({zHdr.Tensors.Count} tensors) GPU Q4_K_M '{zTensor}': {sw.Elapsed.TotalMilliseconds:F1} ms, finite={zQ4.All(float.IsFinite)}");
                Assert.All(zQ4, v => Assert.True(float.IsFinite(v)));
            }

            // 2. Qwen-Image 2.1 / 2.1-V4 (ALL 32 layers Int8-ConvRot!)
            var qDit = stageMgr.AcquireStage("qwen21_dit", 7 * GiB, () => QwenImage21DitPlan.Create(ctx, qwen21Dit, seqLen: 64, maxBlocks: 32, enableCudaGraph: false));
            ushort[] qIn = new ushort[64 * 64];
            Array.Fill(qIn, (ushort)0x3C00);
            sw.Restart();
            float[] qOut = qDit.Forward(qIn);
            _output.WriteLine($"[Qwen-Image 2.1] Int8-ConvRot DiT (ALL 32 blocks, FFN=12288, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={qOut.All(float.IsFinite)}");
            Assert.Equal(64 * 64, qOut.Length);
            Assert.All(qOut, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("qwen21_dit", "done");

            // 3. YuE2 (ALL 28 layers Int8-ConvRot Music DiT + SheetSage2 BF16)
            var yDit = stageMgr.AcquireStage("yue2_dit", 4 * GiB, () => YuE2MusicDitPlan.Create(ctx, yue2Dit, seqLen: 64, maxLayers: 28, enableCudaGraph: false));
            ushort[] yIn = new ushort[64 * YuE2MusicDitPlan.HiddenDim];
            Array.Fill(yIn, (ushort)0x3C00);
            sw.Restart();
            float[] yOut = yDit.Forward(yIn);
            _output.WriteLine($"[YuE2] 3B Int8-ConvRot Music DiT (ALL 28 layers, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={yOut.All(float.IsFinite)}");
            Assert.Equal(64 * YuE2MusicDitPlan.LatentDim, yOut.Length);
            Assert.All(yOut, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("yue2_dit", "done");

            if (File.Exists(sheetSage))
            {
                var ss = stageMgr.AcquireStage("sheetsage2", 2 * GiB, () => SheetSage2Plan.Create(ctx, sheetSage, seqLen: 64, enableCudaGraph: false));
                ushort[] ssIn = new ushort[64 * SheetSage2Plan.HiddenDim];
                Array.Fill(ssIn, (ushort)0x3C00);
                sw.Restart();
                float[] ssOut = ss.Forward(ssIn);
                _output.WriteLine($"[YuE2 SheetSage2] BF16 Audio-to-ABC (seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={ssOut.All(float.IsFinite)}");
                Assert.All(ssOut, v => Assert.True(float.IsFinite(v)));
                stageMgr.EvictStage("sheetsage2", "done");
            }
        }
    }
}
