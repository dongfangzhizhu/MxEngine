using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Full L0 CUDA GPU plan for Whisper-Large-V3 Audio Encoder (<c>whisper_large_v3_encoder_int8_convrot.safetensors</c>).
/// 128-bin log-Mel -> Conv1d(128->1280, k=3, s=1, GELU) -> Conv1d(1280->1280, k=3, s=2, GELU)
/// -> +embed_positions -> 32 Int8-ConvRot Transformer encoder layers (dim=1280, 20 heads, FFN=5120) -> LayerNorm.
/// </summary>
public sealed class WhisperAudioEncoderPlan : IDisposable
{
    public const int HiddenDim = 1280;
    public const int NumHeads = 20;
    public const int HeadDim = 64;
    public const int FfnDim = 5120;
    public const int NumLayers = 32;

    private readonly MxContextHandle _ctx;
    private readonly ResidentWeightStore _weights;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _actBuffers = [];
    private readonly IntPtr _melInBuf;
    private readonly IntPtr _outBuf;
    private readonly int _melFrames;
    private readonly int _seqLen;
    private bool _disposed;

    public string Fingerprint => _weights.ModelFingerprint;
    public int OutputSeqLen => _seqLen;

    private WhisperAudioEncoderPlan(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        MxPlanHandle plan,
        List<IntPtr> actBuffers,
        IntPtr melInBuf,
        IntPtr outBuf,
        int melFrames,
        int seqLen)
    {
        _ctx = ctx;
        _weights = weights;
        _plan = plan;
        _actBuffers = actBuffers;
        _melInBuf = melInBuf;
        _outBuf = outBuf;
        _melFrames = melFrames;
        _seqLen = seqLen;
    }

    /// <summary>
    /// Loads Whisper-Large-V3 Int8-ConvRot weights and compiles the full 32-layer GPU Plan.
    /// </summary>
    public static WhisperAudioEncoderPlan Create(
        MxContextHandle ctx,
        string weightsPath,
        int melFrames = 3000,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);
        if (melFrames <= 0 || melFrames > 3000 || (melFrames & 1) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(melFrames), "melFrames must be an even integer in [2, 3000].");
        }

        var weights = ResidentWeightStore.LoadFromSafeTensors(ctx, weightsPath);
        var actBufs = new List<IntPtr>();
        int seqLen = melFrames / 2;

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(Whisper)");

        // Activation buffers
        IntPtr melIn = ConvRotPlanHelper.AllocAct(ctx, (ulong)(MelSpectrogram.NMels * melFrames * 2), actBufs);
        IntPtr conv1Out = ConvRotPlanHelper.AllocAct(ctx, (ulong)(HiddenDim * melFrames * 2), actBufs);
        IntPtr hidden = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr normBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr qBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr kBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr vBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr attnOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr projOut = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * HiddenDim * 2), actBufs);
        IntPtr ffnBuf = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim * 2), actBufs);

        // Shared W8A8 Int8-ConvRot scratch buffers (max K = 5120, max N = 5120)
        IntPtr actI8 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim), actBufs);
        IntPtr actScale = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * sizeof(float)), actBufs);
        IntPtr gemmI32 = ConvRotPlanHelper.AllocAct(ctx, (ulong)(seqLen * FfnDim * sizeof(int)), actBufs);

        // Frontend Conv1d #1: [128, melFrames] -> [1280, melFrames] + GELU
        var c1 = new MxConv1dDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            CIn = MelSpectrogram.NMels,
            COut = HiddenDim,
            LIn = melFrames,
            KSize = 3,
            Stride = 1,
            Pad = 1,
            Dilation = 1,
            ApplyGelu = 1,
            SegmentId = 0,
            X = melIn,
            Weight = weights.GetRequiredWeight("model.encoder.conv1.weight"),
            Bias = weights.GetRequiredWeight("model.encoder.conv1.bias"),
            Y = conv1Out,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddConv1d(plan, in c1), "whisper.conv1");

        // Frontend Conv1d #2: [1280, melFrames] -> [1280, seqLen] + GELU
        var c2 = new MxConv1dDesc
        {
            StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DType = MxDType.BF16,
            CIn = HiddenDim,
            COut = HiddenDim,
            LIn = melFrames,
            KSize = 3,
            Stride = 2,
            Pad = 1,
            Dilation = 1,
            ApplyGelu = 1,
            SegmentId = 0,
            X = conv1Out,
            Weight = weights.GetRequiredWeight("model.encoder.conv2.weight"),
            Bias = weights.GetRequiredWeight("model.encoder.conv2.bias"),
            Y = hidden,
        };
        ConvRotPlanHelper.Check(MxNativeMethods.PlanAddConv1d(plan, in c2), "whisper.conv2");

        // Add learned positional embedding (slice first seqLen rows of [1500, 1280])
        IntPtr posEmb = weights.GetRequiredWeight("model.encoder.embed_positions.weight");
        ConvRotPlanHelper.AddResidual(plan, hidden, posEmb, hidden, (long)seqLen * HiddenDim, segmentId: 0);

        // 32 Int8-ConvRot Transformer Encoder Layers
        float attnScale = 1.0f / MathF.Sqrt(HeadDim);
        for (int layer = 0; layer < NumLayers; layer++)
        {
            int seg = layer + 1;
            string pfx = $"model.encoder.layers.{layer}";

            // Self-attention Pre-LayerNorm
            ConvRotPlanHelper.AddLayerNorm(
                plan, hidden,
                weights.GetRequiredWeight($"{pfx}.self_attn_layer_norm.weight"),
                weights.GetRequiredWeight($"{pfx}.self_attn_layer_norm.bias"),
                IntPtr.Zero, IntPtr.Zero, normBuf,
                seqLen, HiddenDim, 1e-5f, seg);

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.q_proj", normBuf, qBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: true);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.k_proj", normBuf, kBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: false);
            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.v_proj", normBuf, vBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: true);

            var attn = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = seqLen,
                SeqKv = seqLen,
                NumHeads = NumHeads,
                HeadDim = HeadDim,
                SegmentId = seg,
                Scale = attnScale,
                Q = qBuf,
                K = kBuf,
                V = vBuf,
                AttnBias = IntPtr.Zero,
                Out = attnOut,
            };
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddCrossAttn(plan, in attn), $"{pfx}.self_attn");

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.self_attn.out_proj", attnOut, projOut, actI8, actScale, gemmI32, seqLen, HiddenDim, HiddenDim, seg, hasBias: true);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);

            // FFN Pre-LayerNorm
            ConvRotPlanHelper.AddLayerNorm(
                plan, hidden,
                weights.GetRequiredWeight($"{pfx}.final_layer_norm.weight"),
                weights.GetRequiredWeight($"{pfx}.final_layer_norm.bias"),
                IntPtr.Zero, IntPtr.Zero, normBuf,
                seqLen, HiddenDim, 1e-5f, seg);

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.fc1", normBuf, ffnBuf, actI8, actScale, gemmI32, seqLen, HiddenDim, FfnDim, seg, hasBias: true);

            var gelu = new MxElemUnaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = (long)seqLen * FfnDim,
                SegmentId = seg,
                X = ffnBuf,
                Out = ffnBuf,
            };
            ConvRotPlanHelper.Check(MxNativeMethods.PlanAddGelu(plan, in gelu), $"{pfx}.gelu");

            ConvRotPlanHelper.AddConvRotLinear(plan, weights, $"{pfx}.fc2", ffnBuf, projOut, actI8, actScale, gemmI32, seqLen, FfnDim, HiddenDim, seg, hasBias: true);
            ConvRotPlanHelper.AddResidual(plan, hidden, projOut, hidden, (long)seqLen * HiddenDim, seg);
        }

        // Final encoder LayerNorm
        ConvRotPlanHelper.AddLayerNorm(
            plan, hidden,
            weights.GetRequiredWeight("model.encoder.layer_norm.weight"),
            weights.GetRequiredWeight("model.encoder.layer_norm.bias"),
            IntPtr.Zero, IntPtr.Zero, normBuf,
            seqLen, HiddenDim, 1e-5f, NumLayers + 1);

        ConvRotPlanHelper.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(Whisper)");
        return new WhisperAudioEncoderPlan(ctx, weights, plan, actBufs, melIn, normBuf, melFrames, seqLen);
    }

    /// <summary>Encodes interleaved audio samples into FP32 [seqLen, 1280] Whisper encoder hidden states.</summary>
    public float[] EncodeAudio(ReadOnlySpan<float> interleavedPcm, int channels, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float[] mono16k = WavCodec.ToMonoResampled(interleavedPcm, channels, sampleRate, MelSpectrogram.SampleRate);
        float[] logMel = MelSpectrogram.ComputeLogMel(mono16k, _melFrames);

        ushort[] melBf16 = new ushort[logMel.Length];
        for (int i = 0; i < logMel.Length; i++) melBf16[i] = ConvRotPlanHelper.FloatToBf16(logMel[i]);

        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanH2DAsync<ushort>(_ctx, _melInBuf, melBf16), "H2D(WhisperMel)");
        ConvRotPlanHelper.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(Whisper)");

        ushort[] outBf16 = new ushort[_seqLen * HiddenDim];
        ConvRotPlanHelper.Check(MxNativeMethods.CopySpanD2HAsync<ushort>(_ctx, outBf16, _outBuf), "D2H(WhisperOut)");
        ConvRotPlanHelper.Check(MxNativeMethods.ContextSync(_ctx), "Sync(Whisper)");

        float[] result = new float[outBf16.Length];
        for (int i = 0; i < outBf16.Length; i++) result[i] = ConvRotPlanHelper.Bf16ToFloat(outBf16[i]);
        return result;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr buf in _actBuffers) MxNativeMethods.BufFree(_ctx, buf);
        _weights.Dispose();
    }
}
