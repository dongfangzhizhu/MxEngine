namespace MxEngine.Models.QwenImage;

/// <summary>Flow-matching pure-GPU Euler sampler for Qwen-Image 2.1 (64-channel 16x-downsampled latents, Audit P1-03).</summary>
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

    /// <summary>
    /// Runs deterministic pure-GPU Euler flow-matching sampling on <see cref="QwenImage21FullDitPlan"/>
    /// with zero per-step CPU/GPU latent transfers (AGENTS.md C-09, Audit P1-03).
    /// </summary>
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
        bool enableCudaGraph = true,
        Action<int, int>? onStepProgress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(dit);
        return dit.SampleEulerOnGpu(
            initialLatent, latentH, latentW, posTxtBf16, posTxtLen, negTxtBf16, negTxtLen,
            steps, cfgScale, shift, seed, enableCudaGraph, onStepProgress, cancellationToken);
    }
}
