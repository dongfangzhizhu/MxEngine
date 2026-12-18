using System.Runtime.InteropServices;
using System.Threading.Tasks;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music-V1-Flash audio VAE decoder (docs/model-spec/ace-music.md §7, all weights F32).
/// Decodes latent frames <c>z [128, T]</c> into 48 kHz stereo PCM at 1920 samples per latent frame.
/// The native plan implements one chunk (<c>f = min(T, 128)</c> frames) and reuses activation
/// buffers across both stereo channels to keep peak VRAM bounded; iSTFT (4096/480 Hann) runs on CPU.
/// </summary>
public sealed class AceMusicVaeDecoder : IDisposable
{
    public const int LatentChannels = 128;
    public const int SampleRate = 48000;
    public const int SamplesPerFrame = 1920;
    public const int MaxChunkFrames = 128;
    public const int ChunkHopFrames = 96;
    public const int ChunkOverlapFrames = 16;

    private const string Prefix = "vae.";
    private const int BottleneckHidden = 8192;
    private const int SplitOuter = 1024;
    private const int SplitInner = 8;
    private const int PreSplitOut = 2048;

    private readonly record struct BlockSpec(int Cin, int Cout, int Bins, int StrideH, int StrideW);

    private static readonly BlockSpec[] Blocks =
    [
        new(1024, 1024, 8, 2, 2),
        new(1024, 512, 16, 2, 2),
        new(512, 512, 32, 1, 2),
        new(512, 512, 64, 1, 2),
        new(512, 256, 128, 1, 4),
        new(256, 256, 512, 1, 2),
        new(256, 128, 1024, 1, 2),
    ];

    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _owned = [];
    private readonly IntPtr _dZ;
    private readonly IntPtr _dSpec0;
    private readonly IntPtr _dSpec1;
    private bool _disposed;

    /// <summary>Latent frames per compiled chunk (1..128).</summary>
    public int ChunkFrames { get; }

    private AceMusicVaeDecoder(
        MxContextHandle ctx,
        MxPlanHandle plan,
        List<IntPtr> owned,
        IntPtr dZ,
        IntPtr dSpec0,
        IntPtr dSpec1,
        int chunkFrames)
    {
        _ctx = ctx;
        _plan = plan;
        _owned = owned;
        _dZ = dZ;
        _dSpec0 = dSpec0;
        _dSpec1 = dSpec1;
        ChunkFrames = chunkFrames;
    }

    /// <summary>Tensor filter matching the audio VAE weights (<c>vae.*</c>).</summary>
    public static bool WeightFilter(string name) => name.StartsWith(Prefix, StringComparison.Ordinal);

    /// <summary>Compiles the decoder plan for a fixed chunk length (latent frames per chunk, 1..128).</summary>
    public static AceMusicVaeDecoder Compile(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int chunkFrames,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentNullException.ThrowIfNull(weights);
        if (chunkFrames <= 0 || chunkFrames > MaxChunkFrames)
        {
            throw new ArgumentOutOfRangeException(nameof(chunkFrames), "chunkFrames must be in 1..128.");
        }

        var owned = new List<IntPtr>();
        IntPtr AllocF32(long elems)
        {
            return ConvRotPlanOps.AllocAct(ctx, (ulong)Math.Max(elems, 1L) * sizeof(float), owned);
        }
        IntPtr Weight(string key) => weights.GetRequiredWeight(Prefix + key);

        int f = chunkFrames;
        int frames4 = f * 4;
        int seg = 0;

        // Buffers
        IntPtr dZ = AllocF32((long)LatentChannels * f);
        IntPtr dActZ = AllocF32((long)LatentChannels * f);
        IntPtr dH1 = AllocF32((long)BottleneckHidden * f);
        IntPtr dH2 = AllocF32((long)BottleneckHidden * f);
        IntPtr dH3 = AllocF32((long)BottleneckHidden * f);
        IntPtr dSplit = AllocF32((long)SplitOuter * f * SplitInner);
        IntPtr dPreAct = AllocF32((long)SplitOuter * f * SplitInner);
        IntPtr dPreConv = AllocF32((long)PreSplitOut * f * SplitInner);
        IntPtr dPreProj = AllocF32((long)PreSplitOut * f * SplitInner);
        IntPtr dPre = AllocF32((long)PreSplitOut * f * SplitInner);

        // Compute max activation sizes over the decoder blocks
        long maxOutElems = 0;
        long maxTmpElems = 0;
        long maxPhaseElems = (long)PreSplitOut * f * SplitInner;
        int hin = f;
        int win = 8;
        foreach (BlockSpec b in Blocks)
        {
            int hout = hin * b.StrideH;
            int wout = win * b.StrideW;
            maxOutElems = Math.Max(maxOutElems, (long)b.Cout * hout * wout);
            maxTmpElems = Math.Max(maxTmpElems, (long)b.Cout * hin * win);
            maxPhaseElems = Math.Max(maxPhaseElems, (long)b.Cout * hin * win);
            hin = hout;
            win = wout;
        }

        IntPtr dO0 = AllocF32(maxOutElems);
        IntPtr dO1 = AllocF32(maxOutElems);
        IntPtr dO2 = AllocF32(maxOutElems);
        IntPtr dTmpConv = AllocF32(maxTmpElems);
        IntPtr dTmpProj = AllocF32(maxTmpElems);
        IntPtr dPhase = AllocF32(maxPhaseElems);

        IntPtr dSpec0 = AllocF32(2L * frames4 * AceIstft.NetworkBins);
        IntPtr dSpec1 = AllocF32(2L * frames4 * AceIstft.NetworkBins);

        IntPtr dPreChan0, dPreChan1;
        ulong chanBytes = (ulong)SplitOuter * (ulong)f * (ulong)SplitInner * sizeof(float);
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dPre, 0, chanBytes, out dPreChan0), "BufSlice(chan0)");
        owned.Add(dPreChan0);
        ConvRotPlanOps.Check(MxNativeMethods.BufSlice(ctx, dPre, chanBytes, chanBytes, out dPreChan1), "BufSlice(chan1)");
        owned.Add(dPreChan1);

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(VAE)");
        try
        {
            var packedWeights = new Dictionary<string, IntPtr>(StringComparer.Ordinal);
            void AddConv2dRaw(IntPtr x, IntPtr weight, IntPtr bias, IntPtr y, int cIn, int cOut, int h, int w, int k, int pad, string tag)
            {
                var d = new MxConv2dDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn,
                    COut = cOut,
                    H = h,
                    W = w,
                    KSize = k,
                    Pad = pad,
                    SegmentId = seg++,
                    X = x,
                    Weight = weight,
                    Bias = bias,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv2d(plan, in d), "PlanAddConv2d(" + tag + ")");
            }

            void AddConv2d(IntPtr x, string keyPrefix, IntPtr y, int cIn, int cOut, int h, int w, int k, int pad)
            {
                AddConv2dRaw(x, Weight(keyPrefix + ".weight"), Weight(keyPrefix + ".bias"), y, cIn, cOut, h, w, k, pad, keyPrefix);
            }

            void AddFoldedSnake(IntPtr x, IntPtr alpha, IntPtr invBeta, IntPtr outBuf, int channels, int height, int width, int mode)
            {
                var d = new MxFoldedSnakeDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxFoldedSnakeDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Channels = channels,
                    Height = height,
                    Width = width,
                    Mode = mode,
                    SegmentId = seg++,
                    X = x,
                    Alpha = alpha,
                    InverseBeta = invBeta,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddFoldedSnake(plan, in d), "PlanAddFoldedSnake");
            }

            // ConvTranspose2d via phase decomposition: each output phase (oh % sH, ow % sW) is a
            // standard 3x3 Conv2d over the input (zero-padded kernel rows when taps < 3) followed by
            // a phase scatter into the strided output positions. Packed weights are cached across
            // the two stereo channel passes.
            void AddTransposedConv(
                IntPtr x, string keyPrefix, IntPtr outBuf,
                int cIn, int cOut, int hIn, int wIn,
                int kH, int kW, int sH, int sW, int padH, int padW)
            {
                string firstKey = keyPrefix + "|0|0";
                float[]? src = null;
                if (!packedWeights.ContainsKey(firstKey))
                {
                    long count = (long)cIn * cOut * kH * kW;
                    src = new float[count];
                    ConvRotPlanOps.Check(
                        MxNativeMethods.CopySpanD2HAsync<float>(ctx, src.AsSpan(), Weight(keyPrefix + ".weight")),
                        "D2H(" + keyPrefix + ".weight)");
                    ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(transposed weight)");
                }
                IntPtr bias = Weight(keyPrefix + ".bias");
                for (int rh = 0; rh < sH; rh++)
                {
                    int k0h = (rh + padH) % sH;
                    int offH = (rh + padH - k0h) / sH;
                    int tapsH = (kH - 1 - k0h) / sH + 1;
                    for (int rw = 0; rw < sW; rw++)
                    {
                        int k0w = (rw + padW) % sW;
                        int offW = (rw + padW - k0w) / sW;
                        int tapsW = (kW - 1 - k0w) / sW + 1;
                        if (tapsH > 3 || tapsW > 3)
                        {
                            throw new InvalidOperationException($"Unsupported ConvTranspose2d taps ({tapsH}x{tapsW}).");
                        }
                        string ck = keyPrefix + "|" + rh + "|" + rw;
                        if (!packedWeights.TryGetValue(ck, out IntPtr dW))
                        {
                            if (src is null)
                            {
                                throw new InvalidOperationException("Missing host weights for phase packing.");
                            }
                            var packed = new float[(long)cOut * cIn * 9];
                            Parallel.For(0, cOut, oc =>
                            {
                                for (int ic = 0; ic < cIn; ic++)
                                {
                                    long srcBase = ((long)ic * cOut + oc) * kH * kW;
                                    long dstBase = ((long)oc * cIn + ic) * 9;
                                    for (int ky = 0; ky < 3; ky++)
                                    {
                                        int mh = offH + 1 - ky;
                                        for (int kx = 0; kx < 3; kx++)
                                        {
                                            int mw = offW + 1 - kx;
                                            float v = 0f;
                                            if ((uint)mh < (uint)tapsH && (uint)mw < (uint)tapsW)
                                            {
                                                int kh = k0h + mh * sH;
                                                int kw = k0w + mw * sW;
                                                v = src[srcBase + (long)kh * kW + kw];
                                            }
                                            packed[dstBase + ky * 3 + kx] = v;
                                        }
                                    }
                                }
                            });
                            dW = AllocF32(packed.Length);
                            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, dW, packed), "H2D(packed weight)");
                            packedWeights[ck] = dW;
                        }
                        AddConv2dRaw(x, dW, bias, dPhase, cIn, cOut, hIn, wIn, 3, 1, keyPrefix + $".phase{rh}{rw}");
                        var sc = new MxPhaseScatterDesc
                        {
                            StructSize = (uint)Marshal.SizeOf<MxPhaseScatterDesc>(),
                            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                            COut = cOut,
                            HIn = hIn,
                            WIn = wIn,
                            StrideH = sH,
                            StrideW = sW,
                            PhaseH = rh,
                            PhaseW = rw,
                            SegmentId = seg++,
                            Src = dPhase,
                            Out = outBuf,
                        };
                        ConvRotPlanOps.Check(MxNativeMethods.PlanAddPhaseScatterF32(plan, in sc), "PlanAddPhaseScatterF32(" + keyPrefix + ")");
                    }
                }
            }

            void AddUpsampleNearest(IntPtr x, IntPtr outBuf, int channels, int hIn, int wIn, int scaleH, int scaleW)
            {
                var d = new MxUpsampleNearestDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxUpsampleNearestDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Channels = channels,
                    HIn = hIn,
                    WIn = wIn,
                    ScaleH = scaleH,
                    ScaleW = scaleW,
                    SegmentId = seg++,
                    X = x,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddUpsampleNearest(plan, in d), "PlanAddUpsampleNearest");
            }

            void AddResidual(IntPtr a, IntPtr b, IntPtr outBuf, long count)
            {
                var d = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32,
                    SegmentId = seg++,
                    Count = count,
                    A = a,
                    B = b,
                    Out = outBuf,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "PlanAddAddResidual(VAE)");
            }

            // ---- Bottleneck block: conv2(act2(conv1(act(z)))) + shortcut(z) ----
            AddFoldedSnake(dZ, Weight("bottleneck_block.act.alpha"), Weight("bottleneck_block.act.inverse_beta"), dActZ, LatentChannels, 1, f, 0);
            AddConv2d(dActZ, "bottleneck_block.conv1", dH1, LatentChannels, BottleneckHidden, 1, f, 1, 0);
            AddFoldedSnake(dH1, Weight("bottleneck_block.act2.alpha"), Weight("bottleneck_block.act2.inverse_beta"), dH1, BottleneckHidden, 1, f, 0);
            AddConv2d(dH1, "bottleneck_block.conv2", dH2, BottleneckHidden, BottleneckHidden, 1, f, 1, 0);
            AddConv2d(dZ, "bottleneck_block.shortcut", dH3, LatentChannels, BottleneckHidden, 1, f, 1, 0);
            AddResidual(dH2, dH3, dH2, (long)BottleneckHidden * f);

            // ---- reshape [8192, f] -> [1024, 8, f] -> transpose -> [1024, f, 8] ----
            var splitDesc = new MxSplitTransposeDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSplitTransposeDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Outer = SplitOuter,
                Inner = SplitInner,
                Frames = f,
                SegmentId = seg++,
                X = dH2,
                Out = dSplit,
            };
            ConvRotPlanOps.Check(MxNativeMethods.PlanAddSplitTransposeF32(plan, in splitDesc), "PlanAddSplitTransposeF32");

            // ---- pre_split_block: SpectralBlock(1024, 2048, 8, (1,1)) ----
            {
                IntPtr actAlpha = Weight("pre_split_block.act.alpha");
                IntPtr actInvBeta = Weight("pre_split_block.act.inverse_beta");
                AddFoldedSnake(dSplit, actAlpha, actInvBeta, dPreAct, SplitOuter, f, SplitInner, 1);
                AddConv2d(dPreAct, "pre_split_block.conv1", dPreConv, SplitOuter, PreSplitOut, f, SplitInner, 3, 1);
                AddFoldedSnake(dPreConv, actAlpha, actInvBeta, dPreConv, PreSplitOut, f, SplitInner, 1);
                AddTransposedConv(dPreConv, "pre_split_block.transposed_conv", dPre, PreSplitOut, PreSplitOut, f, SplitInner, 3, 3, 1, 1, 1, 1);
                AddConv2d(dSplit, "pre_split_block.projection", dPreProj, SplitOuter, PreSplitOut, f, SplitInner, 1, 0);
                AddResidual(dPre, dPreProj, dPre, (long)PreSplitOut * f * SplitInner);
            }

            // ---- Per-channel decoder stream + output_conv ----
            void AddDecoderPass(IntPtr inChan, IntPtr outSpec)
            {
                var pool = new Stack<IntPtr>();
                pool.Push(dO2);
                pool.Push(dO1);
                pool.Push(dO0);
                IntPtr x = inChan;
                int curH = f;
                int curW = SplitInner;
                for (int i = 0; i < Blocks.Length; i++)
                {
                    BlockSpec b = Blocks[i];
                    int hOut = curH * b.StrideH;
                    int wOut = curW * b.StrideW;
                    int kH = Math.Max(3, 2 * b.StrideH);
                    int kW = Math.Max(3, 2 * b.StrideW);
                    int padH = (kH - b.StrideH) / 2;
                    int padW = (kW - b.StrideW) / 2;
                    string bp = $"decoder_stream.{i}";
                    IntPtr actAlpha = Weight(bp + ".act.alpha");
                    IntPtr actInvBeta = Weight(bp + ".act.inverse_beta");

                    IntPtr outMain = pool.Pop();
                    IntPtr outShort = pool.Pop();

                    // shortcut = projection(x); upsample to output resolution
                    AddConv2d(x, bp + ".projection", dTmpProj, b.Cin, b.Cout, curH, curW, 1, 0);
                    AddUpsampleNearest(dTmpProj, outShort, b.Cout, curH, curW, b.StrideH, b.StrideW);

                    // main = transposed_conv(act(conv1(act(x))))
                    AddFoldedSnake(x, actAlpha, actInvBeta, x, b.Cin, curH, curW, 1);
                    AddConv2d(x, bp + ".conv1", dTmpConv, b.Cin, b.Cout, curH, curW, 3, 1);
                    AddFoldedSnake(dTmpConv, actAlpha, actInvBeta, dTmpConv, b.Cout, curH, curW, 1);
                    AddTransposedConv(dTmpConv, bp + ".transposed_conv", outMain, b.Cout, b.Cout, curH, curW, kH, kW, b.StrideH, b.StrideW, padH, padW);

                    // out = main + shortcut (in-place on outMain)
                    AddResidual(outMain, outShort, outMain, (long)b.Cout * hOut * wOut);

                    if (x != inChan)
                    {
                        pool.Push(x);
                    }
                    pool.Push(outShort);
                    x = outMain;
                    curH = hOut;
                    curW = wOut;
                }

                // output_conv: Conv2d(128 -> 2, k=7, pad=3) on [128, 4f, 2048] -> [2, 4f, 2048]
                AddConv2d(x, "output_conv", outSpec, 128, 2, curH, curW, 7, 3);
            }

            AddDecoderPass(dPreChan0, dSpec0);
            AddDecoderPass(dPreChan1, dSpec1);

            ConvRotPlanOps.Check(MxNativeMethods.ContextSync(ctx), "sync(packed weights)");
            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(VAE)");
            return new AceMusicVaeDecoder(ctx, plan, owned, dZ, dSpec0, dSpec1, f);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned)
            {
                _ = MxNativeMethods.BufFree(ctx, b);
            }
            throw;
        }
    }

    /// <summary>
    /// Decodes a full latent sequence <c>z [128, T]</c> (channel-major) into stereo PCM
    /// <c>[2, T * 1920]</c> channel-major. <see cref="ChunkFrames"/> must equal <c>min(T, 128)</c>.
    /// </summary>
    public float[] Decode(float[] z, int latentFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(z);
        if (latentFrames <= 0)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(latentFrames);
        }
        if (z.Length != LatentChannels * latentFrames)
        {
            throw new ArgumentException($"Expected {LatentChannels * latentFrames} latent elements, got {z.Length}.", nameof(z));
        }
        int expectedChunk = Math.Min(latentFrames, MaxChunkFrames);
        if (ChunkFrames != expectedChunk)
        {
            throw new InvalidOperationException($"Decoder compiled for chunkFrames={ChunkFrames}, but latentFrames={latentFrames} needs {expectedChunk}.");
        }

        int samplesPerChannel = latentFrames * SamplesPerFrame;
        var output = new float[2 * samplesPerChannel];
        int last = Math.Max(0, latentFrames - MaxChunkFrames);
        var starts = new List<int>();
        for (int s = 0; s < last; s += ChunkHopFrames)
        {
            starts.Add(s);
        }
        starts.Add(last);

        int position = 0;
        foreach (int start in starts)
        {
            int end = Math.Min(start + MaxChunkFrames, latentFrames);
            int f = end - start;
            int stable = (start == last) ? end : end - ChunkOverlapFrames;
            var chunkZ = new float[LatentChannels * f];
            for (int c = 0; c < LatentChannels; c++)
            {
                Array.Copy(z, c * latentFrames + start, chunkZ, c * f, f);
            }
            float[] audio = DecodeChunk(chunkZ, f);
            int srcStart = (position - start) * SamplesPerFrame;
            int srcEnd = (stable - start) * SamplesPerFrame;
            int count = srcEnd - srcStart;
            int dstStart = position * SamplesPerFrame;
            int chunkSamples = f * SamplesPerFrame;
            Array.Copy(audio, srcStart, output, dstStart, count);
            Array.Copy(audio, chunkSamples + srcStart, output, samplesPerChannel + dstStart, count);
            position = stable;
        }
        return output;
    }

    private float[] DecodeChunk(float[] z, int frames)
    {
        if (frames != ChunkFrames)
        {
            throw new ArgumentException($"Chunk length {frames} does not match compiled {ChunkFrames}.", nameof(frames));
        }
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _dZ, z), "H2D(VAE z)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(VAE)");

        int specElems = 2 * frames * 4 * AceIstft.NetworkBins;
        var spec0 = new float[specElems];
        var spec1 = new float[specElems];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(_ctx, spec0.AsSpan(), _dSpec0), "D2H(VAE spec0)");
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync(_ctx, spec1.AsSpan(), _dSpec1), "D2H(VAE spec1)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(VAE)");

        int outFrames = frames * 4;
        int plane = outFrames * AceIstft.NetworkBins;
        var result = new float[2 * frames * SamplesPerFrame];
        int chunkSamples = frames * SamplesPerFrame;
        for (int ch = 0; ch < 2; ch++)
        {
            float[] spec = ch == 0 ? spec0 : spec1;
            var real = new float[plane];
            var imag = new float[plane];
            Array.Copy(spec, 0, real, 0, plane);
            Array.Copy(spec, plane, imag, 0, plane);
            float[] audio = AceIstft.ProcessChannel(real, imag, outFrames);
            Array.Copy(audio, 0, result, ch * chunkSamples, chunkSamples);
        }
        return result;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _plan.Dispose();
        for (int i = _owned.Count - 1; i >= 0; i--)
        {
            _ = MxNativeMethods.BufFree(_ctx, _owned[i]);
        }
        _owned.Clear();
    }
}
