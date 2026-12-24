using System.Numerics;

namespace MxEngine.Models.LongCatAvatar;

/// <summary>
/// Pure-managed 128-bin Whisper-Large-V3 log-Mel spectrogram extractor (C-01, C-04).
/// Exact OpenAI Whisper parameters: sample_rate=16000, n_fft=400, hop_length=160, n_mels=128,
/// Hann window, Slaney Mel filterbank, clamp(max-8.0), (x + 4.0) / 4.0.
/// </summary>
public static class MelSpectrogram
{
    public const int SampleRate = 16000;
    public const int NFft = 400;
    public const int HopLength = 160;
    public const int NMels = 128;
    public const int MaxFrames = 3000; // 30 seconds at 100 Hz

    private static readonly float[] s_hann = BuildHannWindow(NFft);
    private static readonly float[] s_melFilters = BuildSlaneyMelFilterbank(SampleRate, NFft, NMels);

    /// <summary>
    /// Computes [128, T] log-Mel spectrogram (row-major [mel, frame]) from 16 kHz mono FP32 samples.
    /// Pads or truncates to <paramref name="targetFrames"/> (default 3000 for Whisper-Large-V3).
    /// </summary>
    public static float[] ComputeLogMel(ReadOnlySpan<float> mono16k, int targetFrames = MaxFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetFrames);
        int targetSamples = targetFrames * HopLength;
        float[] padded = new float[targetSamples + NFft];
        int half = NFft / 2;

        // Center-pad with reflection/zero and copy available samples
        int copyLen = Math.Min(mono16k.Length, targetSamples);
        mono16k.Slice(0, copyLen).CopyTo(padded.AsSpan(half, copyLen));

        int nFreqs = NFft / 2 + 1; // 201
        float[] magSq = new float[nFreqs];
        float[] melOut = new float[NMels * targetFrames];

        // Precompute cosine/sine tables for 400-point DFT (nFreqs * NFft = 80,400 floats -> ~314 KB, L2 resident!)
        (float[] cosTab, float[] sinTab) = GetDftTables();

        float maxLog = float.NegativeInfinity;
        Span<float> frame = stackalloc float[NFft];

        for (int t = 0; t < targetFrames; t++)
        {
            int start = t * HopLength;
            // Windowed frame
            for (int n = 0; n < NFft; n++)
            {
                frame[n] = padded[start + n] * s_hann[n];
            }

            // Compute power spectrum |X[k]|^2
            for (int k = 0; k < nFreqs; k++)
            {
                float re = 0f, im = 0f;
                int row = k * NFft;
                for (int n = 0; n < NFft; n++)
                {
                    float x = frame[n];
                    re += x * cosTab[row + n];
                    im -= x * sinTab[row + n];
                }
                magSq[k] = re * re + im * im;
            }

            // Apply 128-bin Mel filterbank + log10
            for (int m = 0; m < NMels; m++)
            {
                float sum = 0f;
                int fRow = m * nFreqs;
                for (int k = 0; k < nFreqs; k++)
                {
                    float w = s_melFilters[fRow + k];
                    if (w != 0f) sum += w * magSq[k];
                }
                float logVal = MathF.Log10(MathF.Max(sum, 1e-10f));
                melOut[m * targetFrames + t] = logVal;
                if (logVal > maxLog) maxLog = logVal;
            }
        }

        // Whisper dynamic range compression & normalization: max(x, maxLog - 8.0), (x + 4.0) / 4.0
        float floorVal = maxLog - 8.0f;
        for (int i = 0; i < melOut.Length; i++)
        {
            float v = MathF.Max(melOut[i], floorVal);
            melOut[i] = (v + 4.0f) * 0.25f;
        }
        return melOut;
    }

    private static (float[] Cos, float[] Sin)? s_dftTables;

    private static (float[] Cos, float[] Sin) GetDftTables()
    {
        if (s_dftTables.HasValue) return s_dftTables.Value;
        int nFreqs = NFft / 2 + 1;
        float[] cosT = new float[nFreqs * NFft];
        float[] sinT = new float[nFreqs * NFft];
        double twoPiOverN = 2.0 * Math.PI / NFft;
        for (int k = 0; k < nFreqs; k++)
        {
            int row = k * NFft;
            for (int n = 0; n < NFft; n++)
            {
                double angle = twoPiOverN * k * n;
                cosT[row + n] = (float)Math.Cos(angle);
                sinT[row + n] = (float)Math.Sin(angle);
            }
        }
        s_dftTables = (cosT, sinT);
        return s_dftTables.Value;
    }

    private static float[] BuildHannWindow(int n)
    {
        float[] w = new float[n];
        for (int i = 0; i < n; i++)
        {
            w[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / n));
        }
        return w;
    }

    private static float[] BuildSlaneyMelFilterbank(int sr, int nFft, int nMels)
    {
        int nFreqs = nFft / 2 + 1;
        float[] filters = new float[nMels * nFreqs];
        double fMin = 0.0;
        double fMax = sr / 2.0;

        static double HzToMel(double hz)
        {
            const double fSp = 200.0 / 3.0;
            const double minLogHz = 1000.0;
            double minLogMel = minLogHz / fSp;
            double logStep = Math.Log(6.4) / 27.0;
            return hz >= minLogHz ? minLogMel + Math.Log(hz / minLogHz) / logStep : hz / fSp;
        }

        static double MelToHz(double mel)
        {
            const double fSp = 200.0 / 3.0;
            const double minLogHz = 1000.0;
            double minLogMel = minLogHz / fSp;
            double logStep = Math.Log(6.4) / 27.0;
            return mel >= minLogMel ? minLogHz * Math.Exp(logStep * (mel - minLogMel)) : fSp * mel;
        }

        double mMin = HzToMel(fMin);
        double mMax = HzToMel(fMax);
        double[] melPts = new double[nMels + 2];
        double[] hzPts = new double[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            melPts[i] = mMin + (mMax - mMin) * i / (nMels + 1);
            hzPts[i] = MelToHz(melPts[i]);
        }

        double[] fftFreqs = new double[nFreqs];
        for (int k = 0; k < nFreqs; k++) fftFreqs[k] = (double)k * sr / nFft;

        for (int m = 0; m < nMels; m++)
        {
            double fLeft = hzPts[m];
            double fCenter = hzPts[m + 1];
            double fRight = hzPts[m + 2];
            double enorm = 2.0 / Math.Max(1e-9, fRight - fLeft);

            for (int k = 0; k < nFreqs; k++)
            {
                double f = fftFreqs[k];
                double val = 0.0;
                if (f >= fLeft && f <= fCenter && fCenter > fLeft)
                {
                    val = (f - fLeft) / (fCenter - fLeft);
                }
                else if (f > fCenter && f <= fRight && fRight > fCenter)
                {
                    val = (fRight - f) / (fRight - fCenter);
                }
                filters[m * nFreqs + k] = (float)(val * enorm);
            }
        }
        return filters;
    }
}
