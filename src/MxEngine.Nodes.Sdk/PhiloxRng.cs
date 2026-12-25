namespace MxEngine.Nodes.Sdk;

/// <summary>
/// Collision-free full 64-bit Philox-4x32-10 counter-based pseudorandom number generator (P0-7, AGENTS.md A-42).
/// Guarantees distinct sequences for all 64-bit seeds (including <c>0</c> vs <c>-1</c> and <c>1</c> vs <c>1L &lt;&lt; 32</c>)
/// and deterministic per-batch-item independence keyed by <c>(seed, batchIndex)</c>.
/// </summary>
public static class PhiloxRng
{
    private const uint Mul0 = 0xD2511F53u;
    private const uint Mul1 = 0xCD9E8D57u;
    private const uint Weyl0 = 0x9E3779B9u;
    private const uint Weyl1 = 0xBB67AE85u;

    /// <summary>
    /// Generates <paramref name="count"/> standard normal (<c>N(0, 1)</c>) FP32 values deterministically
    /// from the full 64-bit <paramref name="seed"/> and <paramref name="batchIndex"/>.
    /// </summary>
    public static float[] GenerateGaussianNoise(int count, long seed, ulong batchIndex = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        float[] output = new float[count];
        FillGaussianNoise(output, seed, batchIndex);
        return output;
    }

    /// <summary>
    /// Fills <paramref name="destination"/> with standard normal (<c>N(0, 1)</c>) FP32 values deterministically
    /// from the full 64-bit <paramref name="seed"/> and <paramref name="batchIndex"/> without heap allocation.
    /// </summary>
    public static void FillGaussianNoise(Span<float> destination, long seed, ulong batchIndex = 0)
    {
        ulong key = unchecked((ulong)seed);
        uint k0 = (uint)key;
        uint k1 = (uint)(key >> 32);
        uint b0 = (uint)batchIndex;
        uint b1 = (uint)(batchIndex >> 32);

        const double Inv2Pow32 = 1.0 / 4294967296.0;
        const double TwoPi = 2.0 * Math.PI;

        int i = 0;
        ulong counter = 0;
        while (i < destination.Length)
        {
            (uint r0, uint r1, uint r2, uint r3) = Philox4x32_10((uint)counter, (uint)(counter >> 32), b0, b1, k0, k1);
            counter++;

            // Pair 1: (r0, r1) -> Box-Muller
            double u1 = (r0 + 0.5) * Inv2Pow32;
            double u2 = (r1 + 0.5) * Inv2Pow32;
            double mag1 = Math.Sqrt(-2.0 * Math.Log(u1));
            double ang1 = TwoPi * u2;
            destination[i++] = (float)(mag1 * Math.Cos(ang1));
            if (i >= destination.Length) break;
            destination[i++] = (float)(mag1 * Math.Sin(ang1));
            if (i >= destination.Length) break;

            // Pair 2: (r2, r3) -> Box-Muller
            double u3 = (r2 + 0.5) * Inv2Pow32;
            double u4 = (r3 + 0.5) * Inv2Pow32;
            double mag2 = Math.Sqrt(-2.0 * Math.Log(u3));
            double ang2 = TwoPi * u4;
            destination[i++] = (float)(mag2 * Math.Cos(ang2));
            if (i >= destination.Length) break;
            destination[i++] = (float)(mag2 * Math.Sin(ang2));
        }
    }

    private static (uint C0, uint C1, uint C2, uint C3) Philox4x32_10(
        uint c0, uint c1, uint c2, uint c3, uint k0, uint k1)
    {
        for (int round = 0; round < 10; round++)
        {
            ulong p0 = (ulong)Mul0 * c0;
            ulong p1 = (ulong)Mul1 * c2;
            uint hi0 = (uint)(p0 >> 32);
            uint lo0 = (uint)p0;
            uint hi1 = (uint)(p1 >> 32);
            uint lo1 = (uint)p1;

            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;

            k0 = unchecked(k0 + Weyl0);
            k1 = unchecked(k1 + Weyl1);
        }
        return (c0, c1, c2, c3);
    }
}
