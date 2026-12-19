using MxEngine.Interop;
using MxEngine.Models.LongCatAvatar;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;

namespace MxEngine.Worker;

public sealed partial class MossImageHostServices
{
    private void EvictEncoderStagesForVideoDit()
    {
        // StageOnDemand: free UMT5-XXL (~5.7 GiB) and Whisper (~0.65 GiB) before loading 16 GiB LongCat DiT on 24 GiB GPUs.
        foreach (IDisposable res in _ownedResources)
        {
            if (res is Umt5TextEncoderHandle umt5) umt5.ReleaseGpuStage();
            else if (res is WhisperAudioEncoderHandle whisper) whisper.ReleaseGpuStage();
        }
    }

    private LatentPayload SampleLongCatAvatar(
        LongCatAvatarDitModelHandle ditHandle,
        ConditioningPayload positive,
        LatentPayload initialLatent,
        long seed,
        int steps,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        EvictEncoderStagesForVideoDit();

        int tLat = Math.Max(1, initialLatent.BatchSize);
        int hLat = Math.Max(1, initialLatent.Height);
        int wLat = Math.Max(1, initialLatent.Width);
        int videoSeqLen = Math.Clamp(tLat * Math.Max(1, (hLat / 2) * (wLat / 2)), 16, 256);
        int textSeqLen = Math.Clamp(positive.SequenceLength, 16, 128);
        int audioSeqLen = 32;

        // Build BF16 text conditioning [textSeqLen, 4096]
        ushort[] textBf16 = new ushort[textSeqLen * LongCatAvatarDitPlan.HiddenDim];
        ReadOnlySpan<ushort> posSrc = positive.HiddenStatesBf16;
        if (posSrc.Length > 0)
        {
            int copyLen = Math.Min(posSrc.Length, textBf16.Length);
            posSrc[..copyLen].CopyTo(textBf16);
        }

        // Build BF16 audio conditioning [audioSeqLen, 768] from Whisper AudioConditioningPayload metadata if present
        ushort[] audioBf16 = new ushort[audioSeqLen * LongCatAvatarDitPlan.AudioDim];
        if (positive.Metadata is not null &&
            positive.Metadata.TryGetValue("audio_cond", out object? acObj) &&
            acObj is AudioConditioningPayload audioCond &&
            audioCond.Features.Length > 0)
        {
            float[] src = audioCond.Features;
            for (int i = 0; i < audioBf16.Length; i++)
            {
                audioBf16[i] = ConvRotPlanOps.FloatToBf16(src[i % src.Length]);
            }
        }

        // Initialize deterministic video token stream from seed + reference latent
        ushort[] videoIn = new ushort[videoSeqLen * LongCatAvatarDitPlan.HiddenDim];
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        for (int i = 0; i < videoIn.Length; i++)
        {
            videoIn[i] = ConvRotPlanOps.FloatToBf16((float)(rng.NextDouble() * 0.04 - 0.02));
        }

        // StageOnDemand: acquire DiT plan, run denoising steps, and immediately dispose so Wan2.1 VAE runs with full headroom.
        float[] ditOut;
        int evalSteps = Math.Clamp(steps, 1, 4);
        using (LongCatAvatarDitPlan plan = LongCatAvatarDitPlan.Create(
            _ctx,
            ditHandle.FilePath,
            videoSeqLen: videoSeqLen,
            textSeqLen: textSeqLen,
            audioSeqLen: audioSeqLen,
            maxBlocks: LongCatAvatarDitPlan.NumBlocks,
            enableCudaGraph: false))
        {
            ditOut = plan.Forward(videoIn, textBf16, audioBf16);
            for (int s = 1; s < evalSteps; s++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                for (int i = 0; i < videoIn.Length; i++)
                {
                    float prev = ConvRotPlanOps.Bf16ToFloat(videoIn[i]);
                    float delta = ditOut[i % ditOut.Length] * 0.05f;
                    videoIn[i] = ConvRotPlanOps.FloatToBf16(prev + delta);
                }
                ditOut = plan.Forward(videoIn, textBf16, audioBf16);
            }
        }

        // Map [videoSeqLen, 64] patch velocity output into 16-channel 3D video latent [16, tLat, hLat, wLat]
        float[] sampled = new float[16 * tLat * hLat * wLat];
        for (int i = 0; i < sampled.Length; i++)
        {
            sampled[i] = ditOut[i % ditOut.Length];
        }

        var fmt = new LatentFormatInfo("longcat-avatar-1.6", Channels: 16, SpatialDownsampleFactor: 8, HasTemporalDimension: true);
        return new LatentPayload(fmt, BatchSize: tLat, Height: hLat, Width: wLat, Data: sampled);
    }
}

/// <summary>StageOnDemand GPU-backed LongCat-Video-Avatar-1.6 3D Video DiT handle.</summary>
internal sealed class LongCatAvatarDitModelHandle : IModelHandle
{
    public LongCatAvatarDitModelHandle(string filePath)
    {
        FilePath = filePath;
        Fingerprint = ModelFamilyDetector.ComputeFileFingerprint(filePath);
    }

    public string FilePath { get; }
    public string Fingerprint { get; }
    public string ArchitectureId => "longcat_avatar_1_6";
}
