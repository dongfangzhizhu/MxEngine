namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music <c>ab3</c> sampler with the <c>simple</c> sigma schedule
/// (docs/model-spec/ace-music.md §6). Pure multi-step integrator over a model callback:
/// the callback receives the FP32 latent <c>x</c> and timestep <c>t</c> and returns the
/// <c>apply_model</c> denoised prediction <c>x - model_out * t</c>.
/// </summary>
public static class AceAb3Sampler
{
    /// <summary>
    /// Builds the ComfyUI <c>simple</c> schedule for <paramref name="steps"/> steps with shift 1:
    /// <c>sigmas[x] = base[-(1 + floor(x * 1000 / steps))]</c> with base <c>k/1000, k=1..1000</c>,
    /// followed by a trailing <c>0</c>.
    /// </summary>
    public static float[] SimpleSigmas(int steps)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        double ss = 1000.0 / steps;
        var sigmas = new float[steps + 1];
        for (int x = 0; x < steps; x++)
        {
            int m = 1 + (int)Math.Floor(x * ss);
            int k = Math.Clamp(1001 - m, 1, 1000);
            sigmas[x] = (float)(k / 1000.0);
        }
        sigmas[steps] = 0.0f;
        return sigmas;
    }

    /// <summary>
    /// Runs the ab3 sampler over <paramref name="sigmas"/> starting from FP32 <paramref name="noise"/>.
    /// </summary>
    /// <param name="noise">Initial FP32 latent (channel-first, same layout as the model callback).</param>
    /// <param name="sigmas">Descending sigma schedule ending in 0 (see <see cref="SimpleSigmas"/>).</param>
    /// <param name="evaluate">Callback returning the denoised prediction for (x, t).</param>
    public static float[] Sample(float[] noise, float[] sigmas, Func<float[], float, float[]> evaluate)
    {
        ArgumentNullException.ThrowIfNull(noise);
        ArgumentNullException.ThrowIfNull(sigmas);
        ArgumentNullException.ThrowIfNull(evaluate);
        if (sigmas.Length < 2) throw new ArgumentException("Sigmas must contain at least 2 entries.", nameof(sigmas));

        int n = noise.Length;
        var x = (float[])noise.Clone();
        var history = new List<float[]>(3);
        var nodes = new List<float>(3);

        for (int i = 0; i < sigmas.Length - 1; i++)
        {
            float t = sigmas[i];
            float end = sigmas[i + 1];
            if (t == end) continue;
            if (t == 0.0f) throw new InvalidOperationException("Encountered zero timestep before the end of the schedule.");

            float[] denoised = evaluate((float[])x.Clone(), t);
            if (denoised.Length != n) throw new InvalidOperationException("Model callback returned an unexpected latent size.");
            var d = new float[n];
            float invT = 1.0f / t;
            for (int k = 0; k < n; k++) d[k] = (x[k] - denoised[k]) * invT;

            history.Insert(0, d);
            if (history.Count > 3) history.RemoveAt(history.Count - 1);
            if (nodes.Count >= 3) nodes.RemoveAt(0);
            nodes.Add(t);

            if (nodes.Count == 1)
            {
                float mid = (t + end) * 0.5f;
                var xMid = new float[n];
                float midDt = mid - t;
                for (int k = 0; k < n; k++) xMid[k] = x[k] + midDt * d[k];
                float[] denoisedMid = evaluate((float[])xMid.Clone(), mid);
                var dMid = new float[n];
                float invMid = 1.0f / mid;
                for (int k = 0; k < n; k++) dMid[k] = (xMid[k] - denoisedMid[k]) * invMid;
                float dt = end - t;
                for (int k = 0; k < n; k++) x[k] += dt * dMid[k];
            }
            else
            {
                int order = nodes.Count;
                double[] coeffs = LagrangeIntegralCoefficients(nodes, end);
                var accum = new float[n];
                for (int k = 0; k < n; k++) accum[k] = 0.0f;
                for (int j = 0; j < order; j++)
                {
                    float c = (float)coeffs[j];
                    float[] hj = history[j];
                    for (int k = 0; k < n; k++) accum[k] += c * hj[k];
                }
                for (int k = 0; k < n; k++) x[k] += accum[k];
            }
        }
        return x;
    }

    /// <summary>
    /// Computes <c>coeffs[j] = ∫_{lastNode}^{end} L_j(τ) dτ</c> where <c>L_j</c> is the Lagrange
    /// basis polynomial over the nodes ordered newest-first (<c>a_j = nodes[order-1-j]</c>).
    /// </summary>
    private static double[] LagrangeIntegralCoefficients(List<float> nodes, float end)
    {
        int order = nodes.Count;
        var a = new double[order];
        for (int j = 0; j < order; j++) a[j] = nodes[order - 1 - j];
        double lo = a[0];
        double hi = end;
        var coeffs = new double[order];
        for (int j = 0; j < order; j++)
        {
            // Build numerator polynomial Π_{k≠j} (τ - a[k]) in ascending power order.
            var poly = new double[] { 1.0 };
            double denom = 1.0;
            for (int k = 0; k < order; k++)
            {
                if (k == j) continue;
                var next = new double[poly.Length + 1];
                for (int p = 0; p < poly.Length; p++)
                {
                    next[p] += -a[k] * poly[p];
                    next[p + 1] += poly[p];
                }
                poly = next;
                denom *= a[j] - a[k];
            }
            double integral = 0.0;
            double loPow = lo;
            double hiPow = hi;
            for (int p = 0; p < poly.Length; p++)
            {
                integral += poly[p] * (hiPow - loPow) / (p + 1);
                loPow *= lo;
                hiPow *= hi;
            }
            coeffs[j] = integral / denom;
        }
        return coeffs;
    }
}
