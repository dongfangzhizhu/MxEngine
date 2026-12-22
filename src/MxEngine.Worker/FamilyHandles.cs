using MxEngine.Interop;
using MxEngine.Models.LongCatAvatar;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;

namespace MxEngine.Worker;

/// <summary>
/// Opaque handle for a GPU kernel-verified diffusion family whose end-to-end sampling pipeline is not yet wired.
/// Correctly reports its family architecture instead of being mis-parsed as MOSS-Image (Audit P0-01).
/// </summary>
internal sealed class KernelVerifiedModelHandle : IModelHandle
{
    private readonly string _familyId;

    public KernelVerifiedModelHandle(ModelFamilyKind kind, string filePath)
    {
        Kind = kind;
        _familyId = ModelFamilyCapabilities.GetFamilyId(kind);
        FilePath = filePath;
        ArchitectureId = ModelFamilyCapabilities.GetArchitectureId(kind);
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public ModelFamilyKind Kind { get; }
    public string FilePath { get; }
    public string ArchitectureId { get; }
    public string Fingerprint { get; }

    public string FamilyId => _familyId;

    public string BuildUnsupportedSamplingMessage()
    {
        string status = ModelFamilyCapabilities.All.TryGetValue(Kind, out ModelFamilyCapability? cap)
            ? cap.StatusNote
            : "GPU kernel-verified only.";
        return $"Model family '{_familyId}' (architecture '{ArchitectureId}') cannot run end-to-end diffusion sampling in this build: {status} " +
               "Use MOSS-Image for executable workflows; see README Model Maturity Matrix for per-family status.";
    }
}

/// <summary>Opaque handle for kernel-verified VAEs that do not expose a complete image encode/decode pipeline yet.</summary>
internal sealed class KernelVerifiedVaeHandle : IVaeHandle
{
    private readonly VaeKind _kind;

    public KernelVerifiedVaeHandle(VaeKind kind, string filePath)
    {
        _kind = kind;
        FilePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string FilePath { get; }
    public string Fingerprint { get; }

    public ImagePayload Decode(LatentPayload latent) => throw new NotSupportedException(BuildMessage("decode"));
    public LatentPayload Encode(ImagePayload image) => throw new NotSupportedException(BuildMessage("encode"));

    private string BuildMessage(string op) =>
        $"VAE kind '{_kind}' ({Path.GetFileName(FilePath)}) does not support {op} in this build: " +
        "GPU kernel-verified only; end-to-end VAE pipeline not wired (see README Model Maturity Matrix).";
}

/// <summary>Opaque handle for kernel-verified text encoders whose forward pipeline is not wired yet (e.g. Qwen3-VL).</summary>
internal sealed class KernelVerifiedTextEncoderHandle : ITextEncoderHandle
{
    private readonly TextEncoderKind _kind;

    public KernelVerifiedTextEncoderHandle(TextEncoderKind kind, string filePath)
    {
        _kind = kind;
        FilePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string FilePath { get; }
    public string Fingerprint { get; }

    public ConditioningPayload Encode(string prompt) =>
        throw new NotSupportedException(
            $"Text encoder kind '{_kind}' ({Path.GetFileName(FilePath)}) is GPU kernel-verified only; " +
            "end-to-end prompt encoding is not wired (see README Model Maturity Matrix).");
}

/// <summary>Opaque handle for kernel-verified audio encoders whose full transcription pipeline is not wired yet.</summary>
internal sealed class KernelVerifiedAudioEncoderHandle : IAudioEncoderHandle
{
    private readonly AudioEncoderKind _kind;

    public KernelVerifiedAudioEncoderHandle(AudioEncoderKind kind, string filePath)
    {
        _kind = kind;
        FilePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string FilePath { get; }
    public string Fingerprint { get; }

    public AudioConditioningPayload Encode(AudioPayload audio) =>
        throw new NotSupportedException(
            $"Audio encoder kind '{_kind}' ({Path.GetFileName(FilePath)}) is GPU kernel-verified only; " +
            "end-to-end audio encoding is not wired (see README Model Maturity Matrix).");
}

/// <summary>
/// Wan 2.1 3D causal VAE handle backed by the GPU <see cref="Wan21VaePlan"/> decoder.
/// Decode returns the first latent frame as an <see cref="ImagePayload"/> (decode-only; no encoder plan exists).
/// </summary>
internal sealed class Wan21VaeHandle : IVaeHandle, IDisposable
{
    private readonly MxContextHandle _ctx;
    private readonly string _path;
    private readonly BoundedLruCache<(int T, int H, int W), Wan21VaePlan> _decoderCache = new(capacity: 2);
    private bool _disposed;

    public Wan21VaeHandle(MxContextHandle ctx, string path)
    {
        _ctx = ctx;
        _path = path;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(path);
    }

    public string Fingerprint { get; }

    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var key = (Math.Max(1, latent.BatchSize), Math.Max(1, latent.Height), Math.Max(1, latent.Width));
        Wan21VaePlan plan = _decoderCache.GetOrAdd(key, k =>
            Wan21VaePlan.CreateDecoder(_ctx, _path, tLat: k.T, hLat: k.H, wLat: k.W, enableCudaGraph: true));

        int tFrames = Math.Max(1, latent.BatchSize);
        float[] framesNhwc = plan.DecodeLatent(latent.Data);
        int outH = plan.OutputHeight;
        int outW = plan.OutputWidth;
        int frameStride = outH * outW * 3;
        if (framesNhwc.Length < frameStride)
        {
            throw new InvalidOperationException(
                $"Wan21 VAE decoder returned {framesNhwc.Length} values, expected at least {frameStride} for one 8x-upsampled frame.");
        }

        int actualFrames = Math.Max(1, framesNhwc.Length / frameStride);
        return new ImagePayload(BatchSize: Math.Min(tFrames, actualFrames), Height: outH, Width: outW, DataNhwc: framesNhwc);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decoderCache.Dispose();
    }
}

/// <summary>UMT5-XXL text encoder handle backed by the GPU <see cref="Umt5TextEncoderPlan"/> (LongCat-Video-Avatar).</summary>
internal sealed class Umt5TextEncoderHandle : ITextEncoderHandle, IDisposable
{
    private const int DefaultSeqLen = 128;

    private readonly MxContextHandle _ctx;
    private readonly string _path;
    private readonly BoundedLruCache<int, Umt5TextEncoderPlan> _planCache = new(capacity: 2);
    private bool _disposed;

    public Umt5TextEncoderHandle(MxContextHandle ctx, string path)
    {
        _ctx = ctx;
        _path = path;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(path);
    }

    public string Fingerprint { get; }

    public ConditioningPayload Encode(string prompt)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Umt5TextEncoderPlan plan = _planCache.GetOrAdd(DefaultSeqLen, len =>
            Umt5TextEncoderPlan.Create(_ctx, _path, seqLen: len, enableCudaGraph: true));
        (ushort[] hidden, byte[] mask) = plan.EncodePrompt(prompt ?? string.Empty);
        return new ConditioningPayload(plan.SeqLen, Umt5TextEncoderPlan.HiddenDim, hidden, mask);
    }

    public void ReleaseGpuStage()
    {
        if (_disposed) return;
        _planCache.Dispose();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _planCache.Dispose();
    }
}

/// <summary>Whisper-Large-V3 audio encoder handle backed by the GPU <see cref="WhisperAudioEncoderPlan"/>.</summary>
internal sealed class WhisperAudioEncoderHandle : IAudioEncoderHandle, IDisposable
{
    private const int MelFrames = 128;

    private readonly MxContextHandle _ctx;
    private readonly string _path;
    private readonly object _gate = new();
    private WhisperAudioEncoderPlan? _plan;
    private bool _disposed;

    public WhisperAudioEncoderHandle(MxContextHandle ctx, string path)
    {
        _ctx = ctx;
        _path = path;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(path);
    }

    public string Fingerprint { get; }

    public AudioConditioningPayload Encode(AudioPayload audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);

        WhisperAudioEncoderPlan plan;
        lock (_gate)
        {
            _plan ??= WhisperAudioEncoderPlan.Create(_ctx, _path, melFrames: MelFrames, enableCudaGraph: true);
            plan = _plan;
        }

        float[] features = plan.EncodeAudio(audio.SamplesInterleaved, audio.Channels, audio.SampleRate);
        int frameCount = features.Length / WhisperAudioEncoderPlan.HiddenDim;
        return new AudioConditioningPayload(frameCount, WhisperAudioEncoderPlan.HiddenDim, features);
    }

    public void ReleaseGpuStage()
    {
        if (_disposed) return;
        lock (_gate)
        {
            _plan?.Dispose();
            _plan = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        lock (_gate)
        {
            _plan?.Dispose();
            _plan = null;
        }
    }
}
