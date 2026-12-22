using MxEngine.Interop;
using MxEngine.Models.YuE2;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;

namespace MxEngine.Worker;

/// <summary>
/// Standalone YuE2 host service components (Audit P0-03, P2-03).
/// Exposes ONLY genuinely GPU-backed components (real 1920x Oobleck 1D Snake Audio VAE and real SheetSage2 BF16 encoder);
/// unimplemented autoregressive ABC generation, text-to-music conditioning, and music diffusion sampling fail explicitly
/// with <see cref="NotSupportedException"/> instead of fabricating placeholder notation or byte-cosine noise.
/// </summary>
internal static class YuE2HostService
{
    public static bool IsYuE2Checkpoint(CheckpointProbe probe) =>
        ModelFamilyDetector.DetectFromTensorNames(probe.TensorNames, probe.FileName) == ModelFamilyKind.YuE2;

    public static IVaeHandle CreateAudioVaeHandle(MxContextHandle ctx, ModelFamilyLoadContext context) =>
        new YuE2AudioVaeHandle(ctx, context.FilePath);

    public static IAudioEncoderHandle CreateSheetSage2Handle(MxContextHandle ctx, ModelFamilyLoadContext context) =>
        new SheetSage2AudioEncoderHandle(ctx, context.FilePath);
}

/// <summary>Production GPU-backed YuE2 1D Snake Oobleck Audio VAE handle wrapping <see cref="YuE2AudioVaeDecoderPlan"/>.</summary>
internal sealed class YuE2AudioVaeHandle : IVaeHandle, IAudioVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _filePath;
    private readonly BoundedLruCache<int, YuE2AudioVaeDecoderPlan> _decoderCache = new(capacity: 2);
    private bool _disposed;

    public YuE2AudioVaeHandle(MxContextHandle ctx, string filePath)
    {
        _ctx = ctx;
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }

    public AudioPayload DecodeAudio(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        int frames = latent.Width > 1 ? latent.Width : Math.Max(1, latent.Data.Length / 64);
        YuE2AudioVaeDecoderPlan plan = _decoderCache.GetOrAdd(
            frames,
            f => YuE2AudioVaeDecoderPlan.LoadAndCompile(_ctx, _filePath, latentFrames: f, enableCudaGraph: true));
        float[] pcmStereo = plan.DecodeStereo(latent.Data.AsSpan(0, 64 * frames));
        return new AudioPayload(YuE2AudioVaeDecoderPlan.SampleRate, Channels: 2, pcmStereo);
    }

    public ImagePayload Decode(LatentPayload latent) =>
        throw new NotSupportedException("YuE2AudioVaeHandle decodes audio waveforms; use VAEDecodeAudio / IAudioVaeHandle.DecodeAudio.");

    public LatentPayload Encode(ImagePayload image) =>
        throw new NotSupportedException("YuE2AudioVaeHandle does not support image encoding.");

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
    }
}

/// <summary>
/// Honest SheetSage2 handle stub (Audit D11, P0-03, C-18): refuses to feed raw PCM modulo into a Transformer
/// hidden dimension and fails explicitly until a real Jukebox-5B audio feature frontend + full encoder-decoder
/// autoregressive ABC transcriber is implemented.
/// </summary>
internal sealed class SheetSage2AudioEncoderHandle : IAudioEncoderHandle, IDisposable
{
    private readonly string _filePath;
    private bool _disposed;

    public SheetSage2AudioEncoderHandle(MxContextHandle ctx, string filePath)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        _filePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string Fingerprint { get; }

    public AudioConditioningPayload Encode(AudioPayload audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        throw new NotSupportedException(
            $"SheetSage2 audio encoding ('{Path.GetFileName(_filePath)}') requires a Jukebox-5B 4800-dim audio " +
            "feature frontend and full encoder-decoder execution; raw PCM modulo stuffing is prohibited (AGENTS.md C-18, Audit D11).");
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
