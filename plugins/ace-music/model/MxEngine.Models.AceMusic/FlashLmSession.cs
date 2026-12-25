using MxEngine.Interop;
using MxEngine.Runtime;

namespace MxEngine.Models.AceMusic;

/// <summary>Outputs of one FlashLM step (prefill or decode).</summary>
public sealed class FlashLmStepResult
{
    /// <summary>Final RMSNorm output of the last position, FP32 values converted from BF16 [2048].</summary>
    public required float[] HeadInput { get; init; }

    /// <summary>Stage logits, FP32 values converted from the BF16 head matmul [LogitCount].</summary>
    public required float[] Logits { get; init; }
}

/// <summary>
/// Stateful FlashLM inference session: owns the KV caches / Gated DeltaNet states shared by the
/// prefill and decode plans for one generation call (docs/model-spec/ace-music.md §3.4).
/// </summary>
public sealed class FlashLmSession : IDisposable
{
    private const string LmPrefix = "text_encoders.lm.";
    private const int Hidden = AceMusicConstants.Hidden;
    private const int ConvDim = AceMusicConstants.ConvDim;
    private const int ValueHeads = AceMusicConstants.ValueHeads;
    private const int ValueHeadDim = AceMusicConstants.ValueHeadDim;

    private readonly MxContextHandle _ctx;
    private readonly List<IntPtr> _ownedStates = new();
    private readonly FlashLmPlan _prefillPlan;
    private readonly FlashLmPlan _decodePlan;
    private readonly int _prefixLength;
    private bool _disposed;

    /// <summary>Loop position table capacity (<c>min(prefix + limit, 24576)</c>).</summary>
    public int Capacity { get; }

    /// <summary>Number of prefix tokens processed by <see cref="Prefill"/>.</summary>
    public int PrefixLength => _prefixLength;

    /// <summary>Number of logits produced per step for the session stage.</summary>
    public int LogitCount => _prefillPlan.LogitCount;

    /// <summary>Device buffer holding the per-visit hidden-state trace (null unless tracing was enabled).</summary>
    internal IntPtr VisitTraceBuffer { get; private set; }

    /// <summary>Allocates a zeroed per-visit trace buffer [VisitCount, prefixLength, Hidden] BF16.</summary>
    internal void EnableVisitTrace()
    {
        ulong bytes = (ulong)AceMusicConstants.VisitCount * (ulong)_prefixLength * Hidden * 2;
        VisitTraceBuffer = AllocState(bytes);
        var zeros = new byte[bytes];
        ReadOnlySpan<byte> span = zeros;
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, VisitTraceBuffer, span), "zero trace");
    }

    internal FlashLmSession(
        MxContextHandle ctx,
        ResidentWeightStore weights,
        int prefixLength,
        int limit,
        string stage,
        bool enableCudaGraph,
        bool traceVisits = false)
    {
        _ctx = ctx;
        _prefixLength = prefixLength;
        Capacity = Math.Min(prefixLength + limit, AceMusicConstants.MaxCapacity);
        if (prefixLength <= 0 || prefixLength >= Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(prefixLength),
                $"Prefix length {prefixLength} must be in (0, {Capacity}).");
        }

        try
        {
            var states = new FlashLmStateBuffers();
            var visitLayers = AceMusicConstants.BuildVisitLayers();
            for (int visit = 0; visit < visitLayers.Length; visit++)
            {
                int li = visitLayers[visit];
                if (AceMusicConstants.IsSelfAttentionLayer(li))
                {
                    ulong bytes = (ulong)Capacity * AceMusicConstants.KvHeads * AceMusicConstants.HeadDim * 2;
                    states.KCache[visit] = AllocState(bytes);
                    states.VCache[visit] = AllocState(bytes);
                }
                else
                {
                    states.ConvStates[visit] = AllocState((ulong)ConvDim * 3 * 2);
                    states.RecurrentStates[visit] = AllocState((ulong)ValueHeads * ValueHeadDim * ValueHeadDim * sizeof(float));
                }
            }

            if (traceVisits) EnableVisitTrace();
            ZeroStates(states);

            _prefillPlan = FlashLmPlan.Compile(ctx, weights, states, prefixLength, Capacity, usePosBuf: false, stage, enableCudaGraph,
                traceVisits ? VisitTraceBuffer : IntPtr.Zero);
            _decodePlan = FlashLmPlan.Compile(ctx, weights, states, 1, Capacity, usePosBuf: true, stage, enableCudaGraph);

            // PlanCompile runs the plan eagerly + captures it, which advances the state buffers;
            // reset them so the first real prefill starts from a clean state.
            ZeroStates(states);
            Check(MxNativeMethods.ContextSync(ctx), "ContextSync(reset states)");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private IntPtr AllocState(ulong bytes)
    {
        Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Activation, bytes, out IntPtr buf), $"BufAlloc(state, {bytes})");
        _ownedStates.Add(buf);
        return buf;
    }

    private void ZeroStates(FlashLmStateBuffers states)
    {
        // Recurrent states (F32 16x128x128 = 4 MiB) and conv states (6144x3 BF16) are zeroed per visit.
        const int recBytes = ValueHeads * ValueHeadDim * ValueHeadDim * sizeof(float);
        const int convBytes = ConvDim * 3 * 2;
        var recZeros = new byte[recBytes];
        var convZeros = new byte[convBytes];
        var visitLayers = AceMusicConstants.BuildVisitLayers();
        for (int visit = 0; visit < visitLayers.Length; visit++)
        {
            if (AceMusicConstants.IsSelfAttentionLayer(visitLayers[visit]))
            {
                continue;
            }
            ReadOnlySpan<byte> recZerosSpan = recZeros;
            ReadOnlySpan<byte> convZerosSpan = convZeros;
            Check(MxNativeMethods.CopySpanH2DAsync(_ctx, states.RecurrentStates[visit], recZerosSpan), "zero recurrent");
            Check(MxNativeMethods.CopySpanH2DAsync(_ctx, states.ConvStates[visit], convZerosSpan), "zero conv");
        }
    }

    /// <summary>Runs the full-prefix prefill plan and returns the last-position head input and logits.</summary>
    public FlashLmStepResult Prefill(ReadOnlySpan<int> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.Length != _prefixLength)
        {
            throw new ArgumentException($"Expected {_prefixLength} prefix tokens, got {tokens.Length}.", nameof(tokens));
        }
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _prefillPlan.TokensBuffer, tokens), "CopySpanH2D(prefix tokens)");        Check(MxNativeMethods.PlanRun(_prefillPlan.Handle), "PlanRun(prefill)");
        return ReadStepResult(_prefillPlan);
    }

    /// <summary>Runs one decode step for <paramref name="token"/> at absolute <paramref name="position"/>.</summary>
    public FlashLmStepResult Decode(int token, int position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (position < 0 || position >= Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(position), $"Position {position} out of capacity {Capacity}.");
        }
        int[] tok = { token };
        int[] pos = { position };
        ReadOnlySpan<int> tokSpan = tok;
        ReadOnlySpan<int> posSpan = pos;
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _decodePlan.TokensBuffer, tokSpan), "CopySpanH2D(token)");
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, _decodePlan.PositionBuffer, posSpan), "CopySpanH2D(position)");
        Check(MxNativeMethods.PlanRun(_decodePlan.Handle), "PlanRun(decode)");
        return ReadStepResult(_decodePlan);
    }

    private FlashLmStepResult ReadStepResult(FlashLmPlan plan)
    {
        var headBf16 = new ushort[Hidden];
        var logitsBf16 = new ushort[plan.LogitCount];
        Check(MxNativeMethods.CopySpanD2HAsync(_ctx, headBf16.AsSpan(), plan.HeadInputBuffer), "CopySpanD2H(head_input)");
        Check(MxNativeMethods.CopySpanD2HAsync(_ctx, logitsBf16.AsSpan(), plan.LogitsBuffer), "CopySpanD2H(logits)");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(step)");

        var head = new float[headBf16.Length];
        for (int i = 0; i < head.Length; i++) head[i] = Bf16ToFloat(headBf16[i]);
        var logits = new float[logitsBf16.Length];
        for (int i = 0; i < logits.Length; i++) logits[i] = Bf16ToFloat(logitsBf16[i]);
        return new FlashLmStepResult { HeadInput = head, Logits = logits };
    }

    /// <summary>Converts an IEEE BF16 bit pattern to its exact FP32 value.</summary>
    public static float Bf16ToFloat(ushort bf16) => BitConverter.UInt32BitsToSingle((uint)bf16 << 16);

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"FlashLmSession {op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _prefillPlan?.Dispose();
        _decodePlan?.Dispose();
        foreach (IntPtr b in _ownedStates)
        {
            _ = MxNativeMethods.BufFree(_ctx, b);
        }
        _ownedStates.Clear();
    }
}
