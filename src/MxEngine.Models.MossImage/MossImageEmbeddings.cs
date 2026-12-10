namespace MxEngine.Models.MossImage;

/// <summary>
/// Deterministic CPU builders for MOSS-Image sinusoidal timestep embeddings (FP64, V-06, N-02)
/// and 4D RoPE frequency tables (CPU FP32, V-05).
/// Reference: OpenMOSS/MOSS-Image <c>comfyui/moss-image/model.py:113-134, 200-206</c>.
/// </summary>
public static class MossImageEmbeddings
{
    /// <summary>
    /// Computes the sinusoidal timestep embedding in FP64 and casts to FP32, matching <c>model.py:200-206</c>.
    /// Output layout: <c>[cos(phase_0..half-1), sin(phase_0..half-1)]</c>.
    /// </summary>
    public static float[] BuildTimestepSinusoid(float timestep, int freqDim = 256)
    {
        if (freqDim <= 0 || (freqDim & 1) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(freqDim), "freqDim must be a positive even integer.");
        }

        int half = freqDim / 2;
        float[] output = new float[freqDim];
        double t = timestep;

        for (int i = 0; i < half; i++)
        {
            double freq = Math.Pow(10000.0, -(double)i / half);
            double phase = t * freq;
            output[i] = (float)Math.Cos(phase);
            output[half + i] = (float)Math.Sin(phase);
        }

        return output;
    }

    /// <summary>
    /// Computes the 4D RoPE <c>(sin, cos)</c> table matching <c>model.py:113-134</c>.
    /// Sequence order is <c>[image_tokens (H*W), text_tokens (textLength)]</c>.
    /// Output shape: <c>[(H * W + textLength) * headDim]</c>.
    /// </summary>
    public static float[] BuildRope4DTable(
        int latentHeight,
        int latentWidth,
        int textLength,
        int headDim = 128,
        double ropeBase = 10000.0)
    {
        if (latentHeight <= 0 || latentWidth <= 0 || textLength <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(latentHeight), "latentHeight, latentWidth, and textLength must be > 0.");
        }
        if (headDim <= 0 || (headDim % 8) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(headDim), "headDim must be a positive multiple of 8.");
        }

        int numBands = headDim / 8;
        int half = headDim / 2;
        float[] bands = new float[numBands];
        for (int b = 0; b < numBands; b++)
        {
            float exponent = (float)b / numBands;
            bands[b] = (float)(1.0 / Math.Pow(ropeBase, exponent));
        }

        int imageTokens = latentHeight * latentWidth;
        int totalSeq = imageTokens + textLength;
        float[] rope = new float[totalSeq * headDim];

        float hCenter = (latentHeight - 1) * 0.5f;
        float wCenter = (latentWidth - 1) * 0.5f;

        for (int idx = 0; idx < totalSeq; idx++)
        {
            float c0 = 0f, c1, c2, c3;
            if (idx < imageTokens)
            {
                int ih = idx / latentWidth;
                int iw = idx % latentWidth;
                c1 = textLength;
                c2 = ih - hCenter;
                c3 = iw - wCenter;
            }
            else
            {
                c1 = idx - imageTokens;
                c2 = 0f;
                c3 = 0f;
            }

            int rowBase = idx * headDim;
            for (int b = 0; b < numBands; b++)
            {
                float band = bands[b];
                float p0 = c0 * band;
                float p1 = c1 * band;
                float p2 = c2 * band;
                float p3 = c3 * band;

                rope[rowBase + b] = MathF.Sin(p0);
                rope[rowBase + numBands + b] = MathF.Sin(p1);
                rope[rowBase + (2 * numBands) + b] = MathF.Sin(p2);
                rope[rowBase + (3 * numBands) + b] = MathF.Sin(p3);

                rope[rowBase + half + b] = MathF.Cos(p0);
                rope[rowBase + half + numBands + b] = MathF.Cos(p1);
                rope[rowBase + half + (2 * numBands) + b] = MathF.Cos(p2);
                rope[rowBase + half + (3 * numBands) + b] = MathF.Cos(p3);
            }
        }

        return rope;
    }
}
