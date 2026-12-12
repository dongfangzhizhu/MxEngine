using MxEngine.Formats;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class MediaAndStageTests
{
    private sealed class TestMediaCodec : IMediaCodecService
    {
        public AudioPayload ReadAudio(string filePath)
        {
            (int sr, int ch, float[] s) = WavCodec.Read(filePath);
            return new AudioPayload(sr, ch, s);
        }

        public string WriteWav(AudioPayload audio, string outputPath)
        {
            WavCodec.WritePcm16(outputPath, audio.SampleRate, audio.Channels, audio.SamplesInterleaved);
            return outputPath;
        }

        public string WriteVideo(VideoPayload video, string outputPath, bool preferMp4 = true)
        {
            string path = outputPath.EndsWith(".avi", StringComparison.OrdinalIgnoreCase)
                ? outputPath
                : Path.ChangeExtension(outputPath, ".avi");
            AviVideoWriter.WriteAvi(
                path,
                video.FrameCount,
                video.Height,
                video.Width,
                video.Fps,
                video.FramesNhwc,
                video.Audio?.SampleRate ?? 0,
                video.Audio?.Channels ?? 0,
                video.Audio is not null ? video.Audio.SamplesInterleaved : ReadOnlySpan<float>.Empty);
            return path;
        }
    }

    private sealed class DummyGpuStage : IDisposable
    {
        public bool Disposed { get; private set; }
        public void Dispose() => Disposed = true;
    }

    [Fact]
    public void WavCodec_RoundTripAndResample16k_PreservesWaveform()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_test_{Guid.NewGuid():N}.wav");
        try
        {
            int sr = 48000;
            int frames = 4800; // 0.1s
            float[] stereo = new float[frames * 2];
            for (int i = 0; i < frames; i++)
            {
                float s = MathF.Sin(2f * MathF.PI * 440f * i / sr) * 0.5f;
                stereo[i * 2] = s;
                stereo[i * 2 + 1] = s;
            }

            WavCodec.WritePcm16(tmp, sr, 2, stereo);
            (int loadedSr, int loadedCh, float[] loadedSamples) = WavCodec.Read(tmp);
            Assert.Equal(48000, loadedSr);
            Assert.Equal(2, loadedCh);
            Assert.Equal(stereo.Length, loadedSamples.Length);
            Assert.InRange(Math.Abs(loadedSamples[100] - stereo[100]), 0f, 1e-3f);

            float[] mono16k = WavCodec.ToMonoResampled(loadedSamples, loadedCh, loadedSr, 16000);
            Assert.Equal(1600, mono16k.Length);
            Assert.InRange(mono16k.Max(), 0.45f, 0.55f);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void AviVideoWriter_And_MediaNodes_EndToEnd_ProducesValidRiffAvi()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_vid_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var codec = new TestMediaCodec();
            var services = new Dictionary<Type, object> { [typeof(IMediaCodecService)] = codec };

            // 1. Save & Load WAV via nodes
            float[] pcm = new float[16000];
            for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Sin(2f * MathF.PI * 220f * i / 16000f) * 0.25f;
            var audioIn = new AudioPayload(16000, 1, pcm);
            string wavPath = Path.Combine(dir, "tone.wav");

            var saveAudio = new SaveAudioNode();
            saveAudio.Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["audio"] = audioIn, ["output_path"] = wavPath }, services));

            var loadAudio = new LoadAudioNode();
            var loadedAudio = (AudioPayload)loadAudio.Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["audio_path"] = wavPath }, services))["audio"]!;
            Assert.Equal(16000, loadedAudio.SampleRate);

            // 2. Duration & frame count
            var durOut = new GetAudioDurationNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["audio"] = loadedAudio, ["fps"] = 25.0f }));
            Assert.InRange((float)durOut["duration_sec"]!, 0.99f, 1.01f);
            Assert.Equal(25L, (long)durOut["frame_count"]!);

            // 3. Create & Concatenate Video
            int w = 16, h = 16, f = 3;
            float[] frames = new float[f * h * w * 3];
            Array.Fill(frames, 0.5f);
            var imgBatch = new ImagePayload(f, h, w, frames);

            var v1 = (VideoPayload)new CreateVideoNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["images"] = imgBatch, ["fps"] = 25.0f, ["audio"] = loadedAudio }))["video"]!;
            var v2 = (VideoPayload)new CreateVideoNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["images"] = imgBatch, ["fps"] = 25.0f }))["video"]!;

            var merged = (VideoPayload)new ConcatenateVideoNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["video_a"] = v1, ["video_b"] = v2 }))["video"]!;
            Assert.Equal(6, merged.FrameCount);

            // 4. Save pure-.NET RIFF/AVI
            string aviPath = Path.Combine(dir, "clip.avi");
            string saved = (string)new SaveVideoNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["video"] = merged, ["output_path"] = aviPath, ["prefer_mp4"] = false },
                services))["saved_path"]!;
            Assert.True(File.Exists(saved));
            byte[] header = File.ReadAllBytes(saved);
            Assert.Equal("RIFF", System.Text.Encoding.ASCII.GetString(header, 0, 4));
            Assert.Equal("AVI ", System.Text.Encoding.ASCII.GetString(header, 8, 4));

            // 5. SplitSigmas
            var sigmas = new SigmasPayload([1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.0f]);
            var split = new SplitSigmasNode().Execute(new NodeExecutionContext(
                new Dictionary<string, object?> { ["sigmas"] = sigmas, ["step"] = 3L }));
            Assert.Equal(4, ((SigmasPayload)split["high_sigmas"]!).Values.Length);
            Assert.Equal(3, ((SigmasPayload)split["low_sigmas"]!).Values.Length);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void StageResidencyManager_StageOnDemand_EvictsLruWithin24GiBBudget()
    {
        const long GiB = 1024L * 1024L * 1024L;
        using var mgr = new StageResidencyManager(vramBudgetBytes: 22 * GiB, ResidencyPolicy.StageOnDemand);

        var textEnc = mgr.AcquireStage("umt5", 6 * GiB, () => new DummyGpuStage());
        var audioEnc = mgr.AcquireStage("whisper", 1 * GiB, () => new DummyGpuStage());
        Assert.Equal(7 * GiB, mgr.ResidentBytes);
        Assert.False(textEnc.Disposed);

        // Acquiring 16 GiB DiT exceeds 22 GiB * 0.90 (19.8 GiB) => evicts umt5 (6 GiB, LRU),
        // leaving whisper (1 GiB) + dit (16 GiB) = 17 GiB <= 19.8 GiB!
        var dit = mgr.AcquireStage("dit", 16 * GiB, () => new DummyGpuStage());
        Assert.True(textEnc.Disposed);
        Assert.False(audioEnc.Disposed);
        Assert.False(dit.Disposed);
        Assert.Equal(17 * GiB, mgr.ResidentBytes);
        Assert.NotEmpty(mgr.EvictionLog);

        // Acquiring 2 GiB VAE fits within 90% of 22 GiB (19 GiB <= 19.8 GiB)
        var vae = mgr.AcquireStage("vae", 2 * GiB, () => new DummyGpuStage());
        Assert.False(dit.Disposed);
        Assert.False(vae.Disposed);
        Assert.Equal(19 * GiB, mgr.ResidentBytes);
    }
}
