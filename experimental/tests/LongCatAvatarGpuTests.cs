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
    [Trait("Category", "Gpu")]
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

            // Stage 4: Wan 2.1 3D Causal Conv3d VAE Decoder (Full 4× Temporal + 8× Spatial: 4×16×16 -> 13×128×128, Audit F06) + Pure-.NET RIFF/AVI export
            var vae = stageMgr.AcquireStage("wan_vae", 2 * GiB, () => Wan21VaePlan.CreateDecoder(ctx, vaePath, tLat: 4, hLat: 16, wLat: 16, enableCudaGraph: false));
            Assert.True(Wan21VaePlan.ImplementsFullSpatiotemporalUpsampling);
            Assert.True(Wan21VaePlan.SupportsSpatialTiling);
            Assert.Equal(13, vae.OutputFrames);
            Assert.Equal(128, vae.OutputHeight);
            Assert.Equal(128, vae.OutputWidth);
            float[] latent = new float[16 * 4 * 16 * 16];
            Array.Fill(latent, 0.1f);
            sw.Restart();
            float[] rgbFrames = vae.DecodeLatent(latent);
            _output.WriteLine($"[Stage 4] Wan 2.1 3D Causal VAE Decode (4x16x16 -> 13x128x128 4x-T 8x-S): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={rgbFrames.All(float.IsFinite)}");
            Assert.Equal(13 * 128 * 128 * 3, rgbFrames.Length);
            Assert.All(rgbFrames, v => Assert.True(float.IsFinite(v)));

            string aviOut = Path.Combine(Path.GetTempPath(), $"mx_longcat_e2e_{Guid.NewGuid():N}.avi");
            try
            {
                AviVideoWriter.WriteAvi(aviOut, frameCount: 13, height: 128, width: 128, fps: 25f, rgbFrames, 16000, 1, pcm);
                Assert.True(File.Exists(aviOut));
                Assert.True(new FileInfo(aviOut).Length > 1024);
                _output.WriteLine($"[Stage 4] Pure-.NET RIFF/AVI written: {new FileInfo(aviOut).Length} bytes");
            }
            finally
            {
                if (File.Exists(aviOut)) File.Delete(aviOut);
            }
            stageMgr.EvictStage("wan_vae", "stage4_done");

            // Stage 5 (Audit F06): Prove 720p (90x160 latent -> 720x1280 pixels) spatial tiled decoding runs cleanly under bounded VRAM (NO 16.98 GiB OOM!)
            Assert.True(Wan21VaePlan.EstimateTileActivationBytes(tLat: 16, tileH: 16, tileW: 16) < 2UL * 1024UL * 1024UL * 1024UL);
            using var vae720p = Wan21VaePlan.CreateDecoder(ctx, vaePath, tLat: 2, hLat: 90, wLat: 160, enableCudaGraph: false, maxTileLat: 32, overlapLat: 4);
            Assert.True(vae720p.UsesSpatialTiling);
            Assert.Equal(5, vae720p.OutputFrames);
            Assert.Equal(720, vae720p.OutputHeight);
            Assert.Equal(1280, vae720p.OutputWidth);
            float[] lat720p = new float[16 * 2 * 90 * 160];
            Array.Fill(lat720p, 0.05f);
            sw.Restart();
            float[] rgb720p = vae720p.DecodeLatent(lat720p);
            _output.WriteLine($"[Stage 5 F06] Wan 2.1 Tiled 720p Decode (2x90x160 -> 5x720x1280): {sw.Elapsed.TotalMilliseconds:F1} ms, elems={rgb720p.Length}, finite={rgb720p.All(float.IsFinite)}");
            Assert.Equal(5 * 720 * 1280 * 3, rgb720p.Length);
            Assert.All(rgb720p, v => Assert.True(float.IsFinite(v)));
        }
    }

    [Fact]
    public void LongCatAvatar_HonestMaturity_RejectsFakeEndToEndSamplingAndDocumentsWanVaeLimitation()
    {
        // Audit P0-01 & F06: LongCat-Avatar DiT remains KernelVerifiedOnly (E2E sampling honestly throws
        // NotSupportedException), while Wan21VaePlan now implements full 4x temporal + 8x spatial + tiled 720p decoding.
        Assert.True(Wan21VaePlan.ImplementsFullSpatiotemporalUpsampling);
        Assert.True(Wan21VaePlan.SupportsSpatialTiling);
        Assert.False(ModelFamilyCapabilities.All[ModelFamilyKind.LongCatAvatar].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.KernelVerifiedOnly, ModelFamilyCapabilities.All[ModelFamilyKind.LongCatAvatar].Maturity);

        string tempDir = Path.Combine(Path.GetTempPath(), $"mx_lc_honest_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string synthPath = Path.Combine(tempDir, "longcat-avatar-1.6_int8_convrot.safetensors");
            File.WriteAllBytes(synthPath, [0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, (byte)'{', (byte)'}']);

            using var host = new MossImageHostServices(new MxContextHandle());
            IModelHandle handle = host.LoadDiffusionModel(synthPath);
            Assert.Equal("longcat_avatar_1_6", handle.ArchitectureId);

            var lat = new LatentPayload(new LatentFormatInfo("longcat-avatar-1.6", 16, 8, true), 4, 16, 16, new float[4 * 16 * 16 * 16]);
            var cond = new ConditioningPayload(8, 4096, new ushort[8 * 4096], new byte[8]);
            var ex = Assert.Throws<NotSupportedException>(() =>
                host.Sample(handle, cond, cond, lat, seed: 42, steps: 4, cfgScale: 1.0f, shift: 3.0f, CancellationToken.None));
            Assert.Contains("longcat_avatar", ex.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch (IOException) { }
        }
    }
}
