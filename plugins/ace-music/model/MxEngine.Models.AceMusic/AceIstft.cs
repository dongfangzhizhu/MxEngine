using System;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// CPU inverse STFT matching <c>torch.istft(n_fft=4096, hop_length=480, window=hann_window(4096, periodic=True), center=True)</c>
/// as specified in docs/model-spec/ace-music.md §7.2. The network emits 2048 frequency bins per frame
/// (real + imaginary channels); the Nyquist bin is zero-padded to 2049 before the transform.
/// </summary>
internal static class AceIstft
{
    public const int NFft = 4096;
    public const int HopLength = 480;
    public const int NetworkBins = 2048;
    public const int SamplesPerFrame = 1920;

    private const int N = NFft;
    private const int Half = N / 2;
    private const int Pad = N / 2;

    private static readonly double[] CosTable = new double[Half];
    private static readonly double[] SinTable = new double[Half];
    private static readonly int[] BitRev = new int[N];
    private static readonly float[] Window = new float[N];
    private static readonly float[] WindowSq = new float[N];

    static AceIstft()
    {
        for (int i = 0; i < Half; i++)
        {
            double angle = 2.0 * Math.PI * i / N;
            CosTable[i] = Math.Cos(angle);
            SinTable[i] = Math.Sin(angle);
        }
        int bits = 12; // log2(4096)
        for (int i = 0; i < N; i++)
        {
            int r = 0;
            for (int b = 0; b < bits; b++)
            {
                r = (r << 1) | ((i >> b) & 1);
            }
            BitRev[i] = r;
        }
        for (int n = 0; n < N; n++)
        {
            // periodic Hann window: 0.5 * (1 - cos(2*pi*n/N))
            double w = 0.5 * (1.0 - Math.Cos(2.0 * Math.PI * n / N));
            Window[n] = (float)w;
            WindowSq[n] = (float)(w * w);
        }
    }

    /// <summary>
    /// Runs iSTFT for one audio channel.
    /// <paramref name="real"/> and <paramref name="imag"/> are row-major [stftFrames, 2048]; returns
    /// <c>stftFrames * 480</c> samples (first <c>stftFrames * 480</c> samples after center trim).
    /// </summary>
    public static float[] ProcessChannel(float[] real, float[] imag, int frames)
    {
        ArgumentNullException.ThrowIfNull(real);
        ArgumentNullException.ThrowIfNull(imag);
        if (frames <= 0)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        }
        if (real.Length < frames * NetworkBins || imag.Length < frames * NetworkBins)
        {
            throw new ArgumentException("Spectrogram buffers are smaller than frames * 2048.");
        }

        int outSamples = frames * HopLength;
        int sigLen = (frames - 1) * HopLength + N;
        var num = new float[sigLen];
        var den = new float[sigLen];
        var re = new double[N];
        var im = new double[N];

        for (int t = 0; t < frames; t++)
        {
            int src = t * NetworkBins;
            double dc = real[src];
            re[0] = dc;
            im[0] = 0.0;
            for (int k = 1; k < NetworkBins; k++)
            {
                double a = real[src + k];
                double b = imag[src + k];
                re[k] = a;
                im[k] = b;
                re[N - k] = a;
                im[N - k] = -b;
            }
            // Nyquist bin (2048) is the zero-padded row: keep it zero.
            re[Half] = 0.0;
            im[Half] = 0.0;

            InverseFft(re, im);

            int baseIdx = t * HopLength;
            double invN = 1.0 / N;
            for (int n = 0; n < N; n++)
            {
                float xv = (float)(re[n] * invN);
                float w = Window[n];
                num[baseIdx + n] += xv * w;
                den[baseIdx + n] += WindowSq[n];
            }
        }

        var output = new float[outSamples];
        for (int i = 0; i < outSamples; i++)
        {
            int idx = Pad + i;
            output[i] = num[idx] / den[idx];
        }
        return output;
    }

    private static void InverseFft(double[] re, double[] im)
    {
        for (int i = 0; i < N; i++)
        {
            int j = BitRev[i];
            if (j > i)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }

        for (int len = 2; len <= N; len <<= 1)
        {
            int half = len >> 1;
            int step = N / len;
            for (int i = 0; i < N; i += len)
            {
                for (int k = 0; k < half; k++)
                {
                    int tw = k * step;
                    double wr = CosTable[tw];
                    double wi = SinTable[tw];
                    int a = i + k;
                    int b = a + half;
                    double xr = re[b] * wr - im[b] * wi;
                    double xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    }
}
