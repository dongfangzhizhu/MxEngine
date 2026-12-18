namespace MxEngine.Models.AceMusic;

/// <summary>
/// Bit-compatible reimplementation of PyTorch's CPU <c>torch.randn</c> for FP32 tensors
/// (<c>at::mt19937</c> engine + <c>at::uniform_real_distribution&lt;float&gt;</c> +
/// <c>normal_fill</c> 16-element block Box-Muller), used by <c>prepare_noise</c>
/// (docs/model-spec/ace-music.md §6).
/// </summary>
public sealed class AceTorchRng
{
    private const int StateN = 624;
    private const int StateM = 397;
    private const uint MatrixA = 0x9908b0df;
    private const uint Umask = 0x80000000;
    private const uint Lmask = 0x7fffffff;

    private readonly uint[] _state = new uint[StateN];
    private int _left;
    private int _next;

    /// <summary>Creates a generator seeded like <c>at::mt19937(seed)</c>.</summary>
    public AceTorchRng(ulong seed)
    {
        _state[0] = (uint)(seed & 0xffffffffUL);
        for (int j = 1; j < StateN; j++)
        {
            _state[j] = unchecked(1812433253U * (_state[j - 1] ^ (_state[j - 1] >> 30)) + (uint)j);
        }
        _left = 1;
        _next = 0;
    }

    /// <summary>Returns the next raw 32-bit MT19937 output.</summary>
    public uint NextUInt32()
    {
        if (--_left == 0)
        {
            Twist();
        }
        uint y = _state[_next++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= y >> 18;
        return y;
    }

    /// <summary>Returns the next 64-bit value (high 32 bits from the first draw, low from the second).</summary>
    public ulong NextUInt64()
    {
        ulong hi = NextUInt32();
        ulong lo = NextUInt32();
        return (hi << 32) | lo;
    }

    /// <summary>Uniform FP32 draw matching <c>at::uniform_real_distribution&lt;float&gt;(0, 1)</c>.</summary>
    public float NextUniformFloat() => (NextUInt32() & 0xFFFFFFU) * (1.0f / 16777216.0f);

    /// <summary>Uniform FP64 draw matching <c>at::uniform_real_distribution&lt;double&gt;(0, 1)</c>.</summary>
    public double NextUniformDouble() => (NextUInt64() & 0x1FFFFFFFFFFFFFUL) * (1.0 / 9007199254740992.0);

    private void Twist()
    {
        uint[] s = _state;
        _left = StateN;
        _next = 0;
        for (int j = 0; j < StateN - StateM; j++)
        {
            s[j] = s[j + StateM] ^ TwistBits(s[j], s[j + 1]);
        }
        for (int j = StateN - StateM; j < StateN - 1; j++)
        {
            s[j] = s[j + StateM - StateN] ^ TwistBits(s[j], s[j + 1]);
        }
        s[StateN - 1] = s[StateM - 1] ^ TwistBits(s[StateN - 1], s[0]);
    }

    private static uint TwistBits(uint u, uint v)
    {
        uint mixed = (u & Umask) | (v & Lmask);
        return (mixed >> 1) ^ ((v & 1U) != 0 ? MatrixA : 0U);
    }

    /// <summary>
    /// Generates <paramref name="count"/> standard-normal FP32 samples with the exact
    /// <c>torch.randn(count, dtype=float32, generator=manual_seed(seed), device="cpu")</c> sequence.
    /// </summary>
    public static float[] Randn(int count, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        var rng = new AceTorchRng(seed);
        return rng.NextStandardNormal(count);
    }

    /// <summary>Generates <paramref name="count"/> standard-normal FP32 samples from this generator state.</summary>
    public float[] NextStandardNormal(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        var result = new float[count];
        if (count == 0) return result;

        if (count < 16)
        {
            // torch normal_kernel: tensors with fewer than 16 elements use the serial
            // normal_distribution<double> path with a cached second Box-Muller sample.
            bool hasCached = false;
            double cached = 0.0;
            for (int i = 0; i < count; i++)
            {
                if (hasCached)
                {
                    hasCached = false;
                    result[i] = (float)cached;
                    continue;
                }
                double u1 = NextUniformDouble();
                double u2 = NextUniformDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(1.0 - u2));
                double theta = 2.0 * Math.PI * u1;
                double sample = r * Math.Sin(theta);
                cached = sample;
                hasCached = true;
                result[i] = (float)(r * Math.Cos(theta));
            }
            return result;
        }

        // torch normal_fill<float>: draw all uniforms into the buffer first, then apply
        // in-place 16-element block Box-Muller; if count % 16 != 0, redraw and recompute
        // the last 16 values.
        for (int i = 0; i < count; i++)
        {
            result[i] = NextUniformFloat();
        }
        for (int i = 0; i < count - 15; i += 16)
        {
            NormalFill16(result, i);
        }
        if (count % 16 != 0)
        {
            int offset = count - 16;
            for (int i = 0; i < 16; i++)
            {
                result[offset + i] = NextUniformFloat();
            }
            NormalFill16(result, offset);
        }
        return result;
    }

    private static void NormalFill16(float[] data, int offset)
    {
        const float twoPi = (float)(2.0 * Math.PI);
        for (int j = 0; j < 8; j++)
        {
            float u1 = 1.0f - data[offset + j];
            float u2 = data[offset + j + 8];
            float radius = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float theta = twoPi * u2;
            data[offset + j] = radius * MathF.Cos(theta);
            data[offset + j + 8] = radius * MathF.Sin(theta);
        }
    }
}
