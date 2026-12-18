namespace MxEngine.Models.QwenImage;

/// <summary>Flow-matching Euler sampler for Qwen-Image 2.1 (64-channel 16x-downsampled latents).</summary>
public static class QwenImage21Sampling
{
    /// <summary>Computes the shifted flow-matching sigma schedule of length <c>steps + 1</c>.</summary>
    public static float[] BuildSigmas(int steps, float shift = 3.0f)
    {
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), "steps must be > 0.");
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float t = 1.0f - (float)i / steps;
            sigmas[i] = (shift * t) / (1.0f + (shift - 1.0f) * t);
        }
        sigmas[steps] = 0.0f;
        return sigmas;
    }

    /// <summary>Runs deterministic Euler flow-matching sampling on <see cref="QwenImage21FullDitPlan"/>.</summary>
    public static float[] SampleEuler(
        QwenImage21FullDitPlan dit,
        ReadOnlySpan<float> initialLatent,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posTxtBf16,
        int posTxtLen,
        ReadOnlySpan<ushort> negTxtBf16,
        int negTxtLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(dit);
        float[] sigmas = BuildSigmas(steps, shift);
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] x = new float[initialLatent.Length];
        for (int i = 0; i < x.Length; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            x[i] = (float)(mag * Math.Cos(theta));
            if (i + 1 < x.Length) x[i + 1] = (float)(mag * Math.Sin(theta));
        }

        bool useCfg = cfgScale > 1.0001f && negTxtLen > 0;
        for (int step = 0; step < steps; step++)
        {
            float sigma = sigmas[step];
            float dt = sigmas[step + 1] - sigma;
            float[] posOut = dit.Forward(x, latentH, latentW, sigma, posTxtBf16, posTxtLen, enableCudaGraph);
            if (useCfg)
            {
                float[] negOut = dit.Forward(x, latentH, latentW, sigma, negTxtBf16, negTxtLen, enableCudaGraph);
                for (int i = 0; i < x.Length; i++)
                {
                    float v = negOut[i] + cfgScale * (posOut[i] - negOut[i]);
                    x[i] += dt * v;
                }
            }
            else
            {
                for (int i = 0; i < x.Length; i++)
                {
                    x[i] += dt * posOut[i];
                }
            }
        }
        return x;
    }
}
