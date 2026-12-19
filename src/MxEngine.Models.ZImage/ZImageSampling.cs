namespace MxEngine.Models.ZImage;

/// <summary>
/// Flow-matching AuraFlow sigma schedule and Euler sampler for Z-Image / NitroFusion2
/// (<c>docs/model-spec/z-image.md §3</c>, verified against <c>diffusers.ZImagePipeline</c>).
/// </summary>
public static class ZImageSampling
{
    /// <summary>
    /// Computes the shifted AuraFlow/FlowMatch sigma schedule of length <c>steps + 1</c>
    /// ending at <c>0.0f</c>.
    /// </summary>
    public static float[] BuildAuraFlowSigmas(int steps, float shift = 3.0f)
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

    /// <summary>
    /// Generates deterministic Box-Muller Gaussian initial noise <c>N(0, 1)</c>.
    /// </summary>
    public static float[] GenerateGaussianNoise(int count, long seed)
    {
        var rng = new Random(unchecked((int)(seed ^ (seed >> 32))));
        float[] noise = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            noise[i] = (float)(mag * Math.Cos(theta));
            if (i + 1 < count)
            {
                noise[i + 1] = (float)(mag * Math.Sin(theta));
            }
        }
        return noise;
    }

    /// <summary>
    /// Executes Z-Image Euler sampling (<c>v_pred = -model_out</c>, <c>x += (sigma_next - sigma) * v_pred</c>)
    /// using an Int8-ConvRot <see cref="ZImageFullDitPlan"/>.
    /// </summary>
    public static float[] SampleEuler(
        ZImageFullDitPlan dit,
        ReadOnlySpan<float> initialLatent,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posCapBf16,
        int posCapLen,
        ReadOnlySpan<ushort> negCapBf16,
        int negCapLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool addNoise = true,
        int startStep = 0,
        int endStep = -1,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(dit);
        return SampleEulerCore(
            (x, h, w, sigma, cap, capLen, graph) => dit.Forward(x, h, w, sigma, cap, capLen, graph),
            initialLatent, latentH, latentW, posCapBf16, posCapLen, negCapBf16, negCapLen,
            steps, cfgScale, shift, seed, addNoise, startStep, endStep, enableCudaGraph);
    }

    /// <summary>
    /// Executes Z-Image Euler sampling (<c>v_pred = -model_out</c>, <c>x += (sigma_next - sigma) * v_pred</c>)
    /// using a Nunchaku SVDQuant INT4 <see cref="ZImageNunchakuSvdqPlan"/>.
    /// </summary>
    public static float[] SampleEuler(
        ZImageNunchakuSvdqPlan dit,
        ReadOnlySpan<float> initialLatent,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posCapBf16,
        int posCapLen,
        ReadOnlySpan<ushort> negCapBf16,
        int negCapLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool addNoise = true,
        int startStep = 0,
        int endStep = -1,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(dit);
        return SampleEulerCore(
            (x, h, w, sigma, cap, capLen, graph) => dit.Forward(x, h, w, sigma, cap, capLen, graph),
            initialLatent, latentH, latentW, posCapBf16, posCapLen, negCapBf16, negCapLen,
            steps, cfgScale, shift, seed, addNoise, startStep, endStep, enableCudaGraph);
    }

    private delegate float[] ZImageForwardFunc(
        ReadOnlySpan<float> latent, int latentH, int latentW, float sigma,
        ReadOnlySpan<ushort> capBf16, int capLen, bool enableCudaGraph);

    private static float[] SampleEulerCore(
        ZImageForwardFunc forward,
        ReadOnlySpan<float> initialLatent,
        int latentH,
        int latentW,
        ReadOnlySpan<ushort> posCapBf16,
        int posCapLen,
        ReadOnlySpan<ushort> negCapBf16,
        int negCapLen,
        int steps,
        float cfgScale,
        float shift,
        long seed,
        bool addNoise,
        int startStep,
        int endStep,
        bool enableCudaGraph)
    {
        int actualEnd = endStep < 0 ? steps : Math.Min(endStep, steps);
        float[] sigmas = BuildAuraFlowSigmas(steps, shift);
        float[] x = new float[initialLatent.Length];
        if (addNoise)
        {
            float[] noise = GenerateGaussianNoise(initialLatent.Length, seed);
            float s0 = sigmas[startStep];
            for (int i = 0; i < x.Length; i++)
            {
                x[i] = initialLatent[i] * (1.0f - s0) + noise[i] * s0;
            }
        }
        else
        {
            initialLatent.CopyTo(x);
        }

        bool useCfg = cfgScale > 1.0001f && negCapLen > 0;
        for (int step = startStep; step < actualEnd; step++)
        {
            float sigma = sigmas[step];
            float sigmaNext = sigmas[step + 1];
            float dt = sigmaNext - sigma;

            float[] posOut = forward(x, latentH, latentW, sigma, posCapBf16, posCapLen, enableCudaGraph);
            if (useCfg)
            {
                float[] negOut = forward(x, latentH, latentW, sigma, negCapBf16, negCapLen, enableCudaGraph);
                for (int i = 0; i < x.Length; i++)
                {
                    float pred = negOut[i] + cfgScale * (posOut[i] - negOut[i]);
                    float vPred = -pred;
                    x[i] += dt * vPred;
                }
            }
            else
            {
                for (int i = 0; i < x.Length; i++)
                {
                    float vPred = -posOut[i];
                    x[i] += dt * vPred;
                }
            }
        }
        return x;
    }
}
