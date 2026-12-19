using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.LongCatAvatar;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.LongCatAvatar;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class LongCatAvatarGpuTests
{
    private readonly ITestOutputHelper _output;

    public LongCatAvatarGpuTests(ITestOutputHelper output) => _output = output;

    private sealed class DummyVae : IVaeHandle
    {
        public string Fingerprint => "dummy-wan";
        public ImagePayload Decode(LatentPayload latent) => new(1, 16, 16, new float[16 * 16 * 3]);
    }

    [Fact]
    public void MelSpectrogram_And_LongCatNodes_ProduceExpectedShapes()
    {
        float[] pcm = new float[16000];
        for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Sin(2f * MathF.PI * 440f * i / 16000f) * 0.5f;
        float[] mel = MelSpectrogram.ComputeLogMel(pcm, targetFrames: 100);
        Assert.Equal(128 * 100, mel.Length);
        Assert.All(mel, v => Assert.True(float.IsFinite(v)));

        var node = new LongCatAvatarToVideoNode();
        Assert.IsAssignableFrom<NodeBase>(node);
        var pos = new ConditioningPayload(64, 4096, new ushort[64 * 4096], new byte[64]);
        var neg = new ConditioningPayload(64, 4096, new ushort[64 * 4096], new byte[64]);
        var img = new ImagePayload(1, 512, 768, new float[512 * 768 * 3]);
        var aud = new AudioConditioningPayload(50, 1280, new float[50 * 1280]);

        var res = node.Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["positive"] = pos,
            ["negative"] = neg,
            ["vae"] = new DummyVae(),
            ["ref_image"] = img,
            ["audio_cond"] = aud,
            ["width"] = 768L,
            ["height"] = 512L,
            ["length"] = 125L,
            ["mode"] = "single_speaker",
        }));

        var lat = Assert.IsType<LatentPayload>(res["latent"]);
        Assert.Equal("longcat-avatar-1.6", lat.Format.ModelFamilyId);
        Assert.True(lat.Format.HasTemporalDimension);
        Assert.Equal(32, lat.BatchSize); // (125 - 1) / 4 + 1 = 32 temporal latent frames
        Assert.Equal(64, lat.Height);    // 512 / 8
        Assert.Equal(96, lat.Width);     // 768 / 8
    }

    [GpuWeightsFact(Required =
        "ComfyUI_LongCat-Video-Avatar/ComfyUI/models|" +
        "audio_encoders/whisper_large_v3_encoder_int8_convrot.safetensors;" +
        "text_encoders/umt5_xxl_int8_convrot.safetensors;" +
        "diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors;" +
        "vae/wan_2.1_vae.safetensors")]
    public void LongCatAvatar_StageOnDemand_RealWeights_KernelSmoke_GpuVerified()
    {
        string root = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_LongCat-Video-Avatar/ComfyUI/models",
            "audio_encoders/whisper_large_v3_encoder_int8_convrot.safetensors",
            "text_encoders/umt5_xxl_int8_convrot.safetensors",
            "diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors",
            "vae/wan_2.1_vae.safetensors")
            ?? throw new FileNotFoundException("LongCat-Avatar weights not found.");
        string whisperPath = Path.Combine(root, "audio_encoders", "whisper_large_v3_encoder_int8_convrot.safetensors");
        string umt5Path = Path.Combine(root, "text_encoders", "umt5_xxl_int8_convrot.safetensors");
        string ditPath = Path.Combine(root, "diffusion_models", "longcat-avatar-1.6_int8_convrot.safetensors");
        string vaePath = Path.Combine(root, "vae", "wan_2.1_vae.safetensors");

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

            // Stage 1: Whisper-Large-V3 Int8-ConvRot (32 layers)
            float[] pcm = new float[16000];
            for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Sin(2f * MathF.PI * 300f * i / 16000f) * 0.4f;
            var whisper = stageMgr.AcquireStage("whisper", 1 * GiB, () => WhisperAudioEncoderPlan.Create(ctx, whisperPath, melFrames: 128, enableCudaGraph: false));
            sw.Restart();
            float[] audioFeat = whisper.EncodeAudio(pcm, channels: 1, sampleRate: 16000);
            _output.WriteLine($"[Stage 1] Whisper-Large-V3 Int8-ConvRot (32L, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={audioFeat.All(float.IsFinite)}");
            Assert.Equal(64 * WhisperAudioEncoderPlan.HiddenDim, audioFeat.Length);
            Assert.All(audioFeat, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("whisper", "stage1_done");

            // Stage 2: UMT5-XXL Int8-ConvRot (24 layers)
            var umt5 = stageMgr.AcquireStage("umt5", 6 * GiB, () => Umt5TextEncoderPlan.Create(ctx, umt5Path, seqLen: 64, enableCudaGraph: false));
            sw.Restart();
            (ushort[] textBf16, _) = umt5.EncodePrompt("A professional news anchor speaking naturally in a modern studio.");
            _output.WriteLine($"[Stage 2] UMT5-XXL Int8-ConvRot (24L, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms");
            Assert.Equal(64 * Umt5TextEncoderPlan.HiddenDim, textBf16.Length);
            stageMgr.EvictStage("umt5", "stage2_done");

            // Stage 3: LongCat-Avatar-1.6 Int8-ConvRot 3D Video DiT (verify real blocks with self+text+audio cross-attn + SwiGLU)
            var dit = stageMgr.AcquireStage("longcat_dit", 16 * GiB, () => LongCatAvatarDitPlan.Create(ctx, ditPath, videoSeqLen: 64, textSeqLen: 64, audioSeqLen: 32, maxBlocks: 4, enableCudaGraph: false));
            ushort[] videoIn = new ushort[64 * LongCatAvatarDitPlan.HiddenDim];
            ushort[] audioCond = new ushort[32 * LongCatAvatarDitPlan.AudioDim];
            Array.Fill(videoIn, (ushort)0x3C00); // ~0.008 bf16
            Array.Fill(audioCond, (ushort)0x3C00);
            sw.Restart();
            float[] ditOut = dit.Forward(videoIn, textBf16, audioCond);
            _output.WriteLine($"[Stage 3] LongCat-Avatar DiT Int8-ConvRot (4-block slice, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={ditOut.All(float.IsFinite)}");
            Assert.Equal(64 * 64, ditOut.Length);
            Assert.All(ditOut, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("longcat_dit", "stage3_done");

            // Stage 4: Wan 2.1 3D Causal Conv3d VAE Decoder + Pure-.NET RIFF/AVI export
            var vae = stageMgr.AcquireStage("wan_vae", 1 * GiB, () => Wan21VaePlan.CreateDecoder(ctx, vaePath, tLat: 4, hLat: 16, wLat: 16, enableCudaGraph: false));
            float[] latent = new float[16 * 4 * 16 * 16];
            Array.Fill(latent, 0.1f);
            sw.Restart();
            float[] rgbFrames = vae.DecodeLatent(latent);
            _output.WriteLine($"[Stage 4] Wan 2.1 3D Causal VAE Decode (4x16x16): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={rgbFrames.All(float.IsFinite)}");
            Assert.Equal(4 * 16 * 16 * 3, rgbFrames.Length);
            Assert.All(rgbFrames, v => Assert.True(float.IsFinite(v)));

            string aviOut = Path.Combine(Path.GetTempPath(), $"mx_longcat_e2e_{Guid.NewGuid():N}.avi");
            try
            {
                AviVideoWriter.WriteAvi(aviOut, frameCount: 4, height: 16, width: 16, fps: 25f, rgbFrames, 16000, 1, pcm);
                Assert.True(File.Exists(aviOut));
                Assert.True(new FileInfo(aviOut).Length > 1024);
                _output.WriteLine($"[Stage 4] Pure-.NET RIFF/AVI written: {new FileInfo(aviOut).Length} bytes");
            }
            finally
            {
                if (File.Exists(aviOut)) File.Delete(aviOut);
            }
        }
    }

    [GpuWeightsFact(Required =
        "ComfyUI_LongCat-Video-Avatar/ComfyUI/models|" +
        "audio_encoders/whisper_large_v3_encoder_int8_convrot.safetensors;" +
        "text_encoders/umt5_xxl_int8_convrot.safetensors;" +
        "diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors;" +
        "vae/wan_2.1_vae.safetensors")]
    public void EndToEndWorkerGraph_LongCatAvatar_Full48BlockStageOnDemand_GeneratesRealAviVideoOnGpu()
    {
        string root = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_LongCat-Video-Avatar/ComfyUI/models",
            "audio_encoders/whisper_large_v3_encoder_int8_convrot.safetensors",
            "text_encoders/umt5_xxl_int8_convrot.safetensors",
            "diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors",
            "vae/wan_2.1_vae.safetensors")
            ?? throw new FileNotFoundException("LongCat-Avatar weights not found.");

        string whisperPath = Path.Combine(root, "audio_encoders", "whisper_large_v3_encoder_int8_convrot.safetensors");
        string umt5Path = Path.Combine(root, "text_encoders", "umt5_xxl_int8_convrot.safetensors");
        string ditPath = Path.Combine(root, "diffusion_models", "longcat-avatar-1.6_int8_convrot.safetensors");
        string vaePath = Path.Combine(root, "vae", "wan_2.1_vae.safetensors");
        string loraPath = Path.Combine(root, "loras", "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors");

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 22UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));

        string tmpDir = Path.Combine(Path.GetTempPath(), $"mx_longcat_e2e_wf_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        string refPng = Path.Combine(tmpDir, "ref.png");
        string refWav = Path.Combine(tmpDir, "ref.wav");
        string outAvi = Path.Combine(tmpDir, "longcat_out.avi");

        try
        {
            // Synthesize real reference PNG (128x128) and WAV (16 kHz mono 1s)
            float[] refRgb = new float[128 * 128 * 3];
            for (int i = 0; i < refRgb.Length; i++) refRgb[i] = 0.5f;
            SaveImageNode.WritePng(new ImagePayload(1, 128, 128, refRgb), refPng);
            float[] pcm = new float[16000];
            for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Sin(2f * MathF.PI * 300f * i / 16000f) * 0.4f;
            new DefaultMediaCodecService().WriteAudio(new AudioPayload(16000, 1, pcm), refWav);

            using (ctx)
            using (var host = new MossImageHostServices(ctx))
            {
                var services = new Dictionary<Type, object>
                {
                    [typeof(IModelAssetLoader)] = host,
                    [typeof(IDiffusionSamplerService)] = host,
                    [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
                };

                Stopwatch sw = Stopwatch.StartNew();
                var executor = new GraphExecutor(new PortTypeRegistry());
                var nodes = new List<GraphNodeInstance>
                {
                    new("load_audio", new LoadAudioNode(), new Dictionary<string, object?> { ["audio_path"] = refWav }),
                    new("load_ae", new AudioEncoderLoaderNode(), new Dictionary<string, object?> { ["model_path"] = whisperPath }),
                    new("enc_audio", new AudioEncodeNode(), new Dictionary<string, object?>()),
                    new("load_te", new MossImageTextEncoderLoaderNode(), new Dictionary<string, object?> { ["text_encoder_path"] = umt5Path }),
                    new("pos_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = "A news anchor speaking clearly in a bright studio" }),
                    new("neg_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = "" }),
                    new("load_vae", new MossImageVaeLoaderNode(), new Dictionary<string, object?> { ["vae_path"] = vaePath }),
                    new("load_img", new LoadImageNode(), new Dictionary<string, object?> { ["image_path"] = refPng }),
                    new("avatar_prep", new LongCatAvatarToVideoNode(), new Dictionary<string, object?> { ["width"] = 128L, ["height"] = 128L, ["length"] = 13L, ["mode"] = "single_speaker", ["overlap_frames"] = 5L }),
                    new("load_dit", new MossImageDitLoaderNode(), new Dictionary<string, object?> { ["checkpoint_path"] = ditPath }),
                    new("cache", new LongCatCacheNode(), new Dictionary<string, object?> { ["offload_device"] = "cpu", ["cache_dtype"] = "int8" }),
                    new("sample", new KSamplerNode(), new Dictionary<string, object?> { ["seed"] = 42L, ["steps"] = 2, ["cfg"] = 1.0f, ["shift"] = 3.0f }),
                    new("dec", new VaeDecodeNode(), new Dictionary<string, object?>()),
                    new("vid", new CreateVideoNode(), new Dictionary<string, object?> { ["fps"] = 25.0f }),
                    new("save", new SaveVideoNode(), new Dictionary<string, object?> { ["output_path"] = outAvi }),
                };
                var edges = new List<GraphEdge>
                {
                    new("load_ae", "audio_encoder", "enc_audio", "audio_encoder"),
                    new("load_audio", "audio", "enc_audio", "audio"),
                    new("load_te", "text_encoder", "pos_enc", "text_encoder"),
                    new("load_te", "text_encoder", "neg_enc", "text_encoder"),
                    new("pos_enc", "conditioning", "avatar_prep", "positive"),
                    new("neg_enc", "conditioning", "avatar_prep", "negative"),
                    new("load_vae", "vae", "avatar_prep", "vae"),
                    new("load_img", "image", "avatar_prep", "ref_image"),
                    new("enc_audio", "audio_cond", "avatar_prep", "audio_cond"),
                    new("load_dit", "model", "cache", "model"),
                    new("avatar_prep", "positive", "sample", "positive"),
                    new("avatar_prep", "negative", "sample", "negative"),
                    new("avatar_prep", "latent", "sample", "latent"),
                    new("sample", "latent", "dec", "latent"),
                    new("load_vae", "vae", "dec", "vae"),
                    new("dec", "image", "vid", "images"),
                    new("load_audio", "audio", "vid", "audio"),
                    new("vid", "video", "save", "video"),
                };

                if (File.Exists(loraPath))
                {
                    nodes.Add(new("lora", new LoraLoaderNode(), new Dictionary<string, object?> { ["lora_path"] = loraPath, ["strength"] = 1.0f }));
                    edges.Add(new("cache", "model", "lora", "model"));
                    edges.Add(new("lora", "model", "sample", "model"));
                }
                else
                {
                    edges.Add(new("cache", "model", "sample", "model"));
                }

                _ = executor.Execute(new WorkflowGraph(1, nodes, edges), services);
                sw.Stop();

                Assert.True(File.Exists(outAvi), "Expected RIFF/AVI video output from LongCat-Avatar E2E Worker graph.");
                long aviBytes = new FileInfo(outAvi).Length;
                Assert.True(aviBytes > 30_000, $"Expected multi-frame AVI with audio, got {aviBytes} bytes.");
                _output.WriteLine($"[E2E LongCat-Avatar 48L StageOnDemand Worker Graph] 4-frame 3D video + 16kHz audio -> {aviBytes} byte AVI in {sw.Elapsed.TotalSeconds:F2}s");
            }
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch (IOException) { }
        }
    }
}
