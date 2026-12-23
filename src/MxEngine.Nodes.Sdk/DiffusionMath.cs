using System.Runtime.CompilerServices;

namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Single-Source-of-Truth stateless diffusion math primitives shared across built-in host services and
/// SDK-only model plugins (Audit H05): BF16 conversion, sequence padding, 2D patchify/unpatchify,
/// sinusoidal timestep embeddings, 3D multi-axis RoPE tables, flow-matching sigma schedules, and bilinear image resize.
/// </summary>
public static class DiffusionMath
{
    /// <summary>Converts a single-precision float to IEEE-754 BF16 bits (round-to-nearest-even).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)((bits + rounding) >> 16);
    }

    /// <summary>Converts IEEE-754 BF16 bits to single-precision float.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Bf16ToFloat(ushort bits) =>
        BitConverter.UInt32BitsToSingle((uint)bits << 16);

    /// <summary>Rounds <paramref name="value"/> up to the nearest positive multiple of <paramref name="multiple"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int PadToMultiple(int value, int multiple)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(multiple);
        if (value <= 0) return multiple;
        int rem = value % multiple;
        return rem == 0 ? value : value + (multiple - rem);
    }

    /// <summary>
    /// Computes shifted flow-matching sigma schedule of length <paramref name="steps"/> + 1
    /// from <c>t = 1.0</c> down to <c>0.0</c> with <c>sigma = shift * t / (1 + (shift - 1) * t)</c>.
    /// </summary>
    public static float[] ComputeFlowMatchSigmas(int steps, float shift = 3.0f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i <= steps; i++)
        {
            float t = 1.0f - (i / (float)steps);
            sigmas[i] = t <= 0f ? 0f : (shift * t) / (1.0f + (shift - 1.0f) * t);
        }
        return sigmas;
    }

    /// <summary>
    /// Builds a sinusoidal timestep embedding <c>[dim]</c> in BF16 matching OpenMOSS / Diffusers
    /// (<c>[cos(t * freqs), sin(t * freqs)]</c> with <c>max_period = 10000</c>).
    /// </summary>
    public static ushort[] BuildSinusoidalTimestepBf16(float t, int dim = 256, float maxPeriod = 10000.0f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        int half = dim / 2;
        ushort[] emb = new ushort[dim];
        double logMax = Math.Log(maxPeriod);
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-logMax * i / half);
            double angle = t * freq;
            emb[i] = FloatToBf16((float)Math.Cos(angle));
            emb[half + i] = FloatToBf16((float)Math.Sin(angle));
        }
        return emb;
    }

    /// <summary>
    /// Patchifies NCHW FP32 latent <c>[C, H, W]</c> into <c>[paddedTokens, C * p * p]</c> row-major tokens
    /// (zero-padded beyond <c>(H/p)*(W/p)</c>).
    /// </summary>
    public static float[] PatchifyToF32(ReadOnlySpan<float> latentNchw, int channels, int latH, int latW, int patchSize, int paddedTokens)
    {
        int hTok = latH / patchSize;
        int wTok = latW / patchSize;
        int patchDim = channels * patchSize * patchSize;
        int hw = latH * latW;
        float[] outPatches = new float[paddedTokens * patchDim];
        for (int py = 0; py < hTok; py++)
        {
            for (int px = 0; px < wTok; px++)
            {
                int tok = py * wTok + px;
                int dstBase = tok * patchDim;
                int k = 0;
                for (int c = 0; c < channels; c++)
                {
                    int cBase = c * hw;
                    for (int dy = 0; dy < patchSize; dy++)
                    {
                        int y = py * patchSize + dy;
                        for (int dx = 0; dx < patchSize; dx++)
                        {
                            outPatches[dstBase + k++] = latentNchw[cBase + y * latW + (px * patchSize + dx)];
                        }
                    }
                }
            }
        }
        return outPatches;
    }

    /// <summary>Unpatchifies row-major tokens <c>[tokens, C * p * p]</c> back into NCHW FP32 latent <c>[C, H, W]</c>.</summary>
    public static float[] UnpatchifyFromF32(ReadOnlySpan<float> patches, int channels, int latH, int latW, int patchSize)
    {
        int hTok = latH / patchSize;
        int wTok = latW / patchSize;
        int patchDim = channels * patchSize * patchSize;
        int hw = latH * latW;
        float[] latent = new float[channels * hw];
        for (int py = 0; py < hTok; py++)
        {
            for (int px = 0; px < wTok; px++)
            {
                int tok = py * wTok + px;
                int srcBase = tok * patchDim;
                int k = 0;
                for (int c = 0; c < channels; c++)
                {
                    int cBase = c * hw;
                    for (int dy = 0; dy < patchSize; dy++)
                    {
                        int y = py * patchSize + dy;
                        for (int dx = 0; dx < patchSize; dx++)
                        {
                            latent[cBase + y * latW + (px * patchSize + dx)] = patches[srcBase + k++];
                        }
                    }
                }
            }
        }
        return latent;
    }

    /// <summary>
    /// Builds 3-axis RoPE <c>(cos, sin)</c> FP32 tables of shape <c>[totalSeq, headDim / 2]</c>
    /// for 1D text + 2D spatial image grids (Z-Image / Qwen-Image / FLUX style).
    /// </summary>
    public static (float[] Cos, float[] Sin) Build3DRopeCosSin(
        int capSeq, int hTok, int wTok, int paddedImgTok,
        int axis0Dim = 32, int axis1Dim = 48, int axis2Dim = 48, double theta = 256.0)
    {
        int half0 = axis0Dim / 2, half1 = axis1Dim / 2, half2 = axis2Dim / 2;
        int halfDim = half0 + half1 + half2;
        int totalSeq = paddedImgTok + capSeq;
        float[] cos = new float[totalSeq * halfDim];
        float[] sin = new float[totalSeq * halfDim];

        double[] inv0 = BuildInvFreq(axis0Dim, theta);
        double[] inv1 = BuildInvFreq(axis1Dim, theta);
        double[] inv2 = BuildInvFreq(axis2Dim, theta);

        void WritePos(int row, int p0, int p1, int p2)
        {
            int off = row * halfDim;
            for (int i = 0; i < half0; i++) { double a = p0 * inv0[i]; cos[off + i] = (float)Math.Cos(a); sin[off + i] = (float)Math.Sin(a); }
            for (int i = 0; i < half1; i++) { double a = p1 * inv1[i]; cos[off + half0 + i] = (float)Math.Cos(a); sin[off + half0 + i] = (float)Math.Sin(a); }
            for (int i = 0; i < half2; i++) { double a = p2 * inv2[i]; cos[off + half0 + half1 + i] = (float)Math.Cos(a); sin[off + half0 + half1 + i] = (float)Math.Sin(a); }
        }

        int imgTok = hTok * wTok;
        for (int i = 0; i < paddedImgTok; i++)
        {
            int idx = Math.Min(i, Math.Max(0, imgTok - 1));
            WritePos(i, capSeq + 1, idx / Math.Max(1, wTok), idx % Math.Max(1, wTok));
        }
        for (int t = 0; t < capSeq; t++)
        {
            WritePos(paddedImgTok + t, t + 1, 0, 0);
        }
        return (cos, sin);

        static double[] BuildInvFreq(int axisDim, double th)
        {
            int h = axisDim / 2;
            double[] f = new double[h];
            for (int i = 0; i < h; i++) f[i] = 1.0 / Math.Pow(th, (2.0 * i) / axisDim);
            return f;
        }
    }

    /// <summary>
    /// Builds interleaved <c>[cos, sin, cos, sin, ...]</c> 3-axis RoPE table of shape <c>[seq, sum(axes)]</c>
    /// for arbitrary per-token coordinates <paramref name="posT"/>, <paramref name="posH"/>, <paramref name="posW"/>.
    /// </summary>
    public static float[] Build3DRopeInterleavedCosSin(
        ReadOnlySpan<int> posT,
        ReadOnlySpan<int> posH,
        ReadOnlySpan<int> posW,
        ReadOnlySpan<int> axes,
        double theta = 256.0)
    {
        if (axes.Length != 3) throw new ArgumentException("Expected 3 RoPE axis dimensions.", nameof(axes));
        int seq = posT.Length;
        int headDim = axes[0] + axes[1] + axes[2];
        double[][] invFreqs = new double[3][];
        for (int a = 0; a < 3; a++)
        {
            int half = axes[a] / 2;
            invFreqs[a] = new double[half];
            for (int i = 0; i < half; i++) invFreqs[a][i] = 1.0 / Math.Pow(theta, (2.0 * i) / axes[a]);
        }
        float[] table = new float[seq * headDim];
        for (int s = 0; s < seq; s++)
        {
            int dst = s * headDim;
            int c0 = posT[s], c1 = posH[s], c2 = posW[s];
            for (int i = 0; i < axes[0] / 2; i++) { double ang = c0 * invFreqs[0][i]; table[dst++] = (float)Math.Cos(ang); table[dst++] = (float)Math.Sin(ang); }
            for (int i = 0; i < axes[1] / 2; i++) { double ang = c1 * invFreqs[1][i]; table[dst++] = (float)Math.Cos(ang); table[dst++] = (float)Math.Sin(ang); }
            for (int i = 0; i < axes[2] / 2; i++) { double ang = c2 * invFreqs[2][i]; table[dst++] = (float)Math.Cos(ang); table[dst++] = (float)Math.Sin(ang); }
        }
        return table;
    }

    /// <summary>Bilinearly resizes an NHWC FP32 <c>[0, 1]</c> sRGB image to <c>(targetHeight, targetWidth)</c>.</summary>
    public static ImagePayload ResizeImageBilinear(ImagePayload src, int targetHeight, int targetWidth)
    {
        ArgumentNullException.ThrowIfNull(src);
        if (src.Height == targetHeight && src.Width == targetWidth) return src;
        int srcHw = src.Height * src.Width;
        int dstHw = targetHeight * targetWidth;
        float[] dst = new float[src.BatchSize * dstHw * 3];
        float scaleY = src.Height / (float)targetHeight;
        float scaleX = src.Width / (float)targetWidth;
        for (int b = 0; b < src.BatchSize; b++)
        {
            int sBase = b * srcHw * 3;
            int dBase = b * dstHw * 3;
            for (int y = 0; y < targetHeight; y++)
            {
                float sy = Math.Clamp((y + 0.5f) * scaleY - 0.5f, 0f, src.Height - 1f);
                int y0 = (int)MathF.Floor(sy), y1 = Math.Min(y0 + 1, src.Height - 1);
                float wy = sy - y0;
                for (int x = 0; x < targetWidth; x++)
                {
                    float sx = Math.Clamp((x + 0.5f) * scaleX - 0.5f, 0f, src.Width - 1f);
                    int x0 = (int)MathF.Floor(sx), x1 = Math.Min(x0 + 1, src.Width - 1);
                    float wx = sx - x0;
                    int p00 = sBase + (y0 * src.Width + x0) * 3;
                    int p01 = sBase + (y0 * src.Width + x1) * 3;
                    int p10 = sBase + (y1 * src.Width + x0) * 3;
                    int p11 = sBase + (y1 * src.Width + x1) * 3;
                    int dp = dBase + (y * targetWidth + x) * 3;
                    for (int c = 0; c < 3; c++)
                    {
                        float top = src.DataNhwc[p00 + c] * (1f - wx) + src.DataNhwc[p01 + c] * wx;
                        float bot = src.DataNhwc[p10 + c] * (1f - wx) + src.DataNhwc[p11 + c] * wx;
                        dst[dp + c] = top * (1f - wy) + bot * wy;
                    }
                }
            }
        }
        return new ImagePayload(src.BatchSize, targetHeight, targetWidth, dst);
    }
}
