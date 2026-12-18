namespace MxEngine.Models.AceMusic;

/// <summary>
/// Deterministic xoshiro256** PRNG used for stochastic ACE-Music token sampling.
/// (Exact torch CUDA Philox compatibility is a documented deviation, docs/audit §11.4.)
/// </summary>
public sealed class AceSamplingRng
{
    private ulong _s0;
    private ulong _s1;
    private ulong _s2;
    private ulong _s3;

    /// <summary>Creates a generator seeded via SplitMix64 expansion of <paramref name="seed"/>.</summary>
    public AceSamplingRng(ulong seed)
    {
        ulong z = seed;
        _s0 = SplitMix64(ref z);
        _s1 = SplitMix64(ref z);
        _s2 = SplitMix64(ref z);
        _s3 = SplitMix64(ref z);
        if ((_s0 | _s1 | _s2 | _s3) == 0) _s0 = 0x9E3779B97F4A7C15UL;
    }

    private static ulong SplitMix64(ref ulong x)
    {
        x += 0x9E3779B97F4A7C15UL;
        ulong z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    private static ulong Rotl(ulong x, int k) => (x << k) | (x >> (64 - k));

    /// <summary>Returns the next 64-bit random value.</summary>
    public ulong NextUInt64()
    {
        ulong result = Rotl(_s1 * 5UL, 7) * 9UL;
        ulong t = _s1 << 17;
        _s2 ^= _s0;
        _s3 ^= _s1;
        _s1 ^= _s2;
        _s0 ^= _s3;
        _s2 ^= t;
        _s3 = Rotl(_s3, 45);
        return result;
    }

    /// <summary>Returns a uniform double in [0, 1) with 53 bits of randomness.</summary>
    public double NextDouble() => (NextUInt64() >> 11) * (1.0 / 9007199254740992.0);
}

/// <summary>
/// Stage sampler implementing the exact ACE-Music <c>generate_stage.sample()</c> semantics
/// (repetition penalty window, top-k/top-p filtering, argmax when temperature == 0).
/// </summary>
public sealed class AceStageSampler
{
    private readonly bool _music;
    private readonly AceStageSampling _sampling;
    private readonly int _logitCount;
    private readonly int _limit;
    private readonly bool _penalize;
    private readonly int _window;
    private readonly float[] _scales;
    private readonly int[] _recent;
    private readonly int[] _counts;
    private readonly AceSamplingRng _rng;
    private readonly int[] _order;
    private readonly float[] _probs;
    private int _step;

    /// <summary>Returns the number of stage logits for <paramref name="stage"/>.</summary>
    public static int LogitCountForStage(string stage) => stage switch
    {
        "plan" => AceMusicConstants.Vocab,
        "abc" => AceMusicConstants.StopEndOfText,
        "music" => 2 + (AceMusicConstants.Vocab - AceMusicConstants.MusicStart),
        _ => throw new ArgumentOutOfRangeException(nameof(stage), $"Unknown ACE stage '{stage}'."),
    };

    /// <summary>Creates a sampler for <paramref name="stage"/> with the given output limit and seed.</summary>
    public AceStageSampler(string stage, int limit, ulong seed, AceStageSampling? sampling = null)
    {
        _music = stage == "music";
        _sampling = sampling ?? AceStageSampling.ForStage(stage);
        _logitCount = LogitCountForStage(stage);
        _limit = limit;
        _rng = new AceSamplingRng(seed);
        _penalize = _sampling.PenaltyWindow > 0 && _sampling.RepetitionPenalty != 1.0f;
        if (_penalize)
        {
            _window = Math.Min(_sampling.PenaltyWindow, limit);
            _recent = new int[_window];
            Array.Fill(_recent, _logitCount);
            _counts = new int[_logitCount + 1];
            _scales = new float[_window + 1];
            for (int c = 0; c <= _window; c++)
            {
                double log2 = Math.Log2(_sampling.RepetitionPenalty);
                _scales[c] = _sampling.RepetitionPenalty <= 1.0 || c * log2 < 128.0
                    ? (float)Math.Pow(_sampling.RepetitionPenalty, c)
                    : float.PositiveInfinity;
            }
        }
        else
        {
            _recent = Array.Empty<int>();
            _counts = Array.Empty<int>();
            _scales = Array.Empty<float>();
        }
        _order = new int[_logitCount];
        _probs = new float[_logitCount];
    }

    /// <summary>Number of logits consumed per step.</summary>
    public int LogitCount => _logitCount;

    /// <summary>Maps a music head row index to its real token id (STOPS rows 0..1, music rows 2..).</summary>
    public static int MusicRowToToken(int row) =>
        row < 2 ? AceMusicConstants.Stops[row] : AceMusicConstants.MusicStart + (row - 2);

    /// <summary>
    /// Selects the next raw token id from <paramref name="logits"/> (modified in place by the
    /// repetition penalty when active) and advances the penalty window state.
    /// </summary>
    public int SelectToken(float[] logits)
    {
        if (logits.Length != _logitCount)
        {
            throw new ArgumentException($"Expected {_logitCount} logits, got {logits.Length}.", nameof(logits));
        }
        if (_penalize)
        {
            ApplyPenalty(logits);
        }

        int token;
        if (_sampling.Temperature > 0.0f)
        {
            token = SampleTopKTopP(logits);
        }
        else
        {
            token = ArgMax(logits);
        }

        int nextToken = _music ? MusicRowToToken(token) : token;
        if (_penalize)
        {
            int slot = _step % _window;
            _counts[_recent[slot]] -= 1;
            int row;
            if (_music)
            {
                row = nextToken >= AceMusicConstants.MusicStart
                    ? nextToken - AceMusicConstants.MusicStart + 2
                    : (nextToken == AceMusicConstants.StopImEnd ? 1 : 0);
            }
            else
            {
                row = nextToken;
            }
            _recent[slot] = row;
            _counts[row] += 1;
        }
        _step++;
        return nextToken;
    }

    private void ApplyPenalty(float[] logits)
    {
        for (int i = 0; i < _logitCount; i++)
        {
            float scale = _scales[_counts[i]];
            float v = logits[i];
            logits[i] = v < 0.0f ? v * scale : v / scale;
        }
    }

    private static int ArgMax(float[] logits)
    {
        int best = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    private int SampleTopKTopP(float[] logits)
    {
        float temperature = _sampling.Temperature;
        int n = _logitCount;
        float max = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            float v = logits[i] / temperature;
            _probs[i] = v;
            if (v > max) max = v;
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            float e = MathF.Exp(_probs[i] - max);
            _probs[i] = e;
            sum += e;
        }
        float total = 0.0f;
        for (int i = 0; i < n; i++)
        {
            _probs[i] = (float)(_probs[i] / sum);
            total += _probs[i];
            _order[i] = i;
        }

        // Stable descending sort by probability (ties keep the lower row index first).
        Array.Sort(_order, (a, b) =>
        {
            int c = _probs[b].CompareTo(_probs[a]);
            return c != 0 ? c : a.CompareTo(b);
        });

        int k = _sampling.TopK > 0 ? Math.Min(_sampling.TopK, n) : n;
        float p = _sampling.TopP > 0.0f ? _sampling.TopP : 1.0f;
        float threshold = p * total;
        double prefix = 0.0;
        double keptSum = 0.0;
        Span<double> kept = k <= 1024 ? stackalloc double[k] : new double[k];
        int keptCount = 0;
        for (int j = 0; j < k; j++)
        {
            float v = _probs[_order[j]];
            bool keep = prefix < threshold;
            prefix += v;
            if (keep)
            {
                kept[keptCount++] = v;
                keptSum += v;
            }
        }
        if (keptCount == 0 || keptSum <= 0.0)
        {
            return _order[0];
        }
        double u = _rng.NextDouble() * keptSum;
        double acc = 0.0;
        int pick = keptCount - 1;
        for (int j = 0; j < keptCount; j++)
        {
            acc += kept[j];
            if (u < acc)
            {
                pick = j;
                break;
            }
        }
        return _order[pick];
    }
}
