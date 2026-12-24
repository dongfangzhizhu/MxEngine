using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.YuE2;

/// <summary>
/// GPU CUDA Graph Oobleck 1D Snake Audio VAE decoder for <c>yue2_3b_int8_convrot.safetensors</c>
/// (<c>vae.decoder.layers.0..8</c>: 64ch 25 Hz latent → 48 kHz stereo PCM via strides 6×5×4×4×2×2 = 1920×).
/// Fuses weight-norm (<c>weight_g * weight_v / ||weight_v||</c>, F16→FP32) on load for zero hot-path overhead.
/// </summary>
public sealed class YuE2AudioVaeDecoderPlan : IDisposable
{
    /// <summary>Output sample rate in Hz (48 kHz stereo).</summary>
    public const int SampleRate = 48000;
    /// <summary>Total temporal upsampling factor (6 × 5 × 4 × 4 × 2 × 2 = 1920).</summary>
    public const int HopSize = 1920;

    private static readonly (int Stage, int CIn, int COut, int Kernel, int Stride)[] s_stages =
    [
        (1, 2048, 1024, 12, 6),
        (2, 1024, 512, 10, 5),
        (3, 512, 256, 8, 4),
        (4, 256, 128, 8, 4),
        (5, 128, 64, 4, 2),
        (6, 64, 64, 4, 2),
    ];

    private readonly MxContextHandle _ctx;
    private readonly MxPlanHandle _plan;
    private readonly List<IntPtr> _ownedBuffers;
    private readonly IntPtr _dLatentIn;
    private readonly IntPtr _dAudioOut;
    private bool _disposed;

    /// <summary>Gets input latent frame count.</summary>
    public int LatentFrames { get; }
    /// <summary>Gets output stereo sample frames (<c>LatentFrames * 1920</c>).</summary>
    public int OutputFrames => LatentFrames * HopSize;

    private YuE2AudioVaeDecoderPlan(
        MxContextHandle ctx, MxPlanHandle plan, List<IntPtr> ownedBuffers,
        IntPtr dLatentIn, IntPtr dAudioOut, int latentFrames)
    {
        _ctx = ctx;
        _plan = plan;
        _ownedBuffers = ownedBuffers;
        _dLatentIn = dLatentIn;
        _dAudioOut = dAudioOut;
        LatentFrames = latentFrames;
    }

    /// <summary>Loads <c>vae.decoder.*</c> from <c>yue2_3b_int8_convrot.safetensors</c> and compiles a CUDA Graph.</summary>
    public static YuE2AudioVaeDecoderPlan LoadAndCompile(
        MxContextHandle ctx,
        string checkpointPath,
        int latentFrames,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(latentFrames);

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(checkpointPath);
        var hostF32 = new Dictionary<string, (float[] Data, long[] Shape)>(StringComparer.Ordinal);
        using (FileStream fs = File.OpenRead(checkpointPath))
        {
            foreach ((string name, SafeTensorEntry info) in header.Tensors)
            {
                if (!name.StartsWith("vae.decoder.", StringComparison.Ordinal)) continue;
                byte[] raw = new byte[info.ByteLength];
                fs.Position = header.DataBaseOffset + info.DataOffsetStart;
                fs.ReadExactly(raw);

                float[] data;
                if (string.Equals(info.DType, "F16", StringComparison.OrdinalIgnoreCase))
                {
                    int n = (int)(info.ByteLength / 2);
                    data = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        ushort bits = (ushort)(raw[2 * i] | (raw[2 * i + 1] << 8));
                        data[i] = (float)BitConverter.UInt16BitsToHalf(bits);
                    }
                }
                else if (string.Equals(info.DType, "BF16", StringComparison.OrdinalIgnoreCase))
                {
                    int n = (int)(info.ByteLength / 2);
                    data = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        ushort bits = (ushort)(raw[2 * i] | (raw[2 * i + 1] << 8));
                        data[i] = ConvRotPlanOps.Bf16ToFloat(bits);
                    }
                }
                else
                {
                    data = new float[info.ByteLength / 4];
                    Buffer.BlockCopy(raw, 0, data, 0, raw.Length);
                }
                hostF32[name] = (data, info.Shape.ToArray());
            }
        }

        var owned = new List<IntPtr>();
        var devBufs = new Dictionary<string, IntPtr>(StringComparer.Ordinal);

        IntPtr UploadF32(string key, float[] data)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, (ulong)data.Length * sizeof(float), out IntPtr b), $"BufAlloc({key})");
            owned.Add(b);
            ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(ctx, b, data), $"H2D({key})");
            devBufs[key] = b;
            return b;
        }

        // Fuse weight-norm: w[o, ...] = weight_g[o] * weight_v[o, ...] / ||weight_v[o, ...]||_2
        foreach (string vKey in hostF32.Keys.Where(k => k.EndsWith(".weight_v", StringComparison.Ordinal)).ToList())
        {
            string prefix = vKey[..^9];
            (float[] vData, long[] vShape) = hostF32[vKey];
            float[] fused = new float[vData.Length];
            if (hostF32.TryGetValue(prefix + ".weight_g", out var gEntry))
            {
                int outer = (int)vShape[0];
                int inner = vData.Length / outer;
                for (int o = 0; o < outer; o++)
                {
                    double sumSq = 0;
                    int off = o * inner;
                    for (int i = 0; i < inner; i++) sumSq += (double)vData[off + i] * vData[off + i];
                    float scale = gEntry.Data[o] / MathF.Max(MathF.Sqrt((float)sumSq), 1e-12f);
                    for (int i = 0; i < inner; i++) fused[off + i] = vData[off + i] * scale;
                }
            }
            else
            {
                Array.Copy(vData, fused, vData.Length);
            }
            UploadF32(prefix + ".weight", fused);
        }

        foreach ((string name, (float[] data, _)) in hostF32)
        {
            if (name.EndsWith(".bias", StringComparison.Ordinal) ||
                name.EndsWith(".alpha", StringComparison.Ordinal) ||
                name.EndsWith(".beta", StringComparison.Ordinal))
            {
                if (name.EndsWith(".alpha", StringComparison.Ordinal))
                {
                    // Oobleck SnakeBeta stores log(alpha) & log(beta); exp() -> alpha, 1/exp(beta) -> inv_beta
                    float[] expAlpha = new float[data.Length];
                    for (int i = 0; i < data.Length; i++) expAlpha[i] = MathF.Exp(data[i]);
                    UploadF32(name, expAlpha);
                }
                else if (name.EndsWith(".beta", StringComparison.Ordinal))
                {
                    float[] invBeta = new float[data.Length];
                    for (int i = 0; i < data.Length; i++) invBeta[i] = 1.0f / (MathF.Exp(data[i]) + 1e-9f);
                    UploadF32(name + "_inv", invBeta);
                }
                else
                {
                    UploadF32(name, data);
                }
            }
        }

        IntPtr AllocAct(long elems)
        {
            ConvRotPlanOps.Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float), out IntPtr b), "BufAlloc(YuE2Vae)");
            owned.Add(b);
            return b;
        }

        ConvRotPlanOps.Check(MxNativeMethods.PlanCreate(ctx, out MxPlanHandle plan), "PlanCreate(YuE2Vae)");
        try
        {
            // Peak activation size: stage 6 output = 64 * (latentFrames * 1920)
            long maxElems = Math.Max(2048L * latentFrames * 6, 64L * latentFrames * HopSize);
            IntPtr dLatentIn = AllocAct(64L * latentFrames);
            IntPtr dCur = AllocAct(maxElems);
            IntPtr dTmp1 = AllocAct(maxElems);
            IntPtr dTmp2 = AllocAct(maxElems);
            IntPtr dAudioOut = AllocAct(2L * latentFrames * HopSize);

            void AddConv1d(int seg, int cIn, int cOut, int len, int k, int pad, int dil, IntPtr x, string prefix, IntPtr y)
            {
                var d = new MxConv1dDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32,
                    CIn = cIn,
                    COut = cOut,
                    LIn = len,
                    KSize = k,
                    Stride = 1,
                    Pad = pad,
                    Dilation = dil,
                    ApplyGelu = 0,
                    SegmentId = seg,
                    X = x,
                    Weight = devBufs[$"{prefix}.weight"],
                    Bias = devBufs.TryGetValue($"{prefix}.bias", out IntPtr b) ? b : IntPtr.Zero,
                    Y = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConv1d(plan, in d), $"yue2.conv1d({prefix})");
            }

            void AddSnake(int seg, int c, int len, IntPtr x, string prefix, IntPtr y)
            {
                var d = new MxFoldedSnakeDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxFoldedSnakeDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    Channels = c,
                    Height = 1,
                    Width = len,
                    Mode = 0,
                    SegmentId = seg,
                    X = x,
                    Alpha = devBufs[$"{prefix}.alpha"],
                    InverseBeta = devBufs[$"{prefix}.beta_inv"],
                    Out = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddFoldedSnake(plan, in d), $"yue2.snake({prefix})");
            }

            void AddConvTranspose1d(int seg, int cIn, int cOut, int lenIn, int k, int stride, IntPtr x, string prefix, IntPtr y)
            {
                int padW = (k - stride) / 2;
                var d = new MxConvTranspose2dDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxConvTranspose2dDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    CIn = cIn,
                    COut = cOut,
                    HIn = 1,
                    WIn = lenIn,
                    KH = 1,
                    KW = k,
                    StrideH = 1,
                    StrideW = stride,
                    PadH = 0,
                    PadW = padW,
                    SegmentId = seg,
                    X = x,
                    Weight = devBufs[$"{prefix}.weight"],
                    Bias = devBufs.TryGetValue($"{prefix}.bias", out IntPtr b) ? b : IntPtr.Zero,
                    Out = y,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddConvTranspose2d(plan, in d), $"yue2.convT1d({prefix})");
            }

            void AddRes(int seg, long count, IntPtr a, IntPtr b, IntPtr dst)
            {
                var d = new MxElemBinaryDesc
                {
                    StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DType = MxDType.F32,
                    SegmentId = seg,
                    Count = count,
                    A = a,
                    B = b,
                    Out = dst,
                };
                ConvRotPlanOps.Check(MxNativeMethods.PlanAddAddResidual(plan, in d), "yue2.res");
            }

            int curLen = latentFrames;
            // Layer 0: conv1d 64 -> 2048, k=7, pad=3
            AddConv1d(0, 64, 2048, curLen, 7, 3, 1, dLatentIn, "vae.decoder.layers.0", dCur);

            // Stages 1..6: Snake + ConvTranspose1d + 3 Residual Units (dilations 1, 3, 9)
            int[] dilations = [1, 3, 9];
            foreach ((int st, int cIn, int cOut, int k, int stride) in s_stages)
            {
                string sp = $"vae.decoder.layers.{st}.layers";
                AddSnake(st, cIn, curLen, dCur, $"{sp}.0", dTmp1);
                AddConvTranspose1d(st, cIn, cOut, curLen, k, stride, dTmp1, $"{sp}.1", dCur);
                curLen *= stride;

                for (int r = 0; r < 3; r++)
                {
                    string rp = $"{sp}.{2 + r}.layers";
                    int dil = dilations[r];
                    int pad = (7 - 1) * dil / 2;
                    AddSnake(st, cOut, curLen, dCur, $"{rp}.0", dTmp1);
                    AddConv1d(st, cOut, cOut, curLen, 7, pad, dil, dTmp1, $"{rp}.1", dTmp2);
                    AddSnake(st, cOut, curLen, dTmp2, $"{rp}.2", dTmp1);
                    AddConv1d(st, cOut, cOut, curLen, 1, 0, 1, dTmp1, $"{rp}.3", dTmp2);
                    AddRes(st, (long)cOut * curLen, dCur, dTmp2, dCur);
                }
            }

            // Final Snake (layer 7) + Conv1d 64 -> 2 stereo (layer 8, k=7, pad=3)
            AddSnake(7, 64, curLen, dCur, "vae.decoder.layers.7", dTmp1);
            AddConv1d(7, 64, 2, curLen, 7, 3, 1, dTmp1, "vae.decoder.layers.8", dAudioOut);

            ConvRotPlanOps.Check(MxNativeMethods.PlanCompile(plan, enableCudaGraph), "PlanCompile(YuE2Vae)");
            return new YuE2AudioVaeDecoderPlan(ctx, plan, owned, dLatentIn, dAudioOut, latentFrames);
        }
        catch
        {
            plan.Dispose();
            foreach (IntPtr b in owned) MxNativeMethods.BufFree(ctx, b);
            throw;
        }
    }

    /// <summary>Decodes <c>[64, LatentFrames]</c> FP32 latent into interleaved stereo <c>[OutputFrames * 2]</c> FP32 PCM.</summary>
    public float[] DecodeStereo(ReadOnlySpan<float> latentChFirst)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (latentChFirst.Length != 64 * LatentFrames)
        {
            throw new ArgumentException($"Expected {64 * LatentFrames} floats, got {latentChFirst.Length}.", nameof(latentChFirst));
        }

        ConvRotPlanOps.Check(MxNativeMethods.CopySpanH2DAsync<float>(_ctx, _dLatentIn, latentChFirst), "H2D(YuE2Latent)");
        ConvRotPlanOps.Check(MxNativeMethods.PlanRun(_plan), "PlanRun(YuE2Vae)");

        float[] chFirst = new float[2 * OutputFrames];
        ConvRotPlanOps.Check(MxNativeMethods.CopySpanD2HAsync<float>(_ctx, chFirst, _dAudioOut), "D2H(YuE2Audio)");
        ConvRotPlanOps.Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(YuE2Vae)");

        float[] interleaved = new float[2 * OutputFrames];
        for (int i = 0; i < OutputFrames; i++)
        {
            interleaved[2 * i] = Math.Clamp(chFirst[i], -1.0f, 1.0f);
            interleaved[2 * i + 1] = Math.Clamp(chFirst[OutputFrames + i], -1.0f, 1.0f);
        }
        return interleaved;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IntPtr b in _ownedBuffers) MxNativeMethods.BufFree(_ctx, b);
        _ownedBuffers.Clear();
    }
}
