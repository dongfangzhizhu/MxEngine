namespace MxEngine.Sampling;

/// <summary>
/// Sigma schedule generator separated from sampler algorithm (AGENTS.md A-45).
/// </summary>
public interface ISigmaSchedule
{
    /// <summary>Computes <paramref name="steps"/> + 1 descending sigma values ending at 0.</summary>
    float[] ComputeSigmas(int steps);
}

/// <summary>
/// Flow-Matching SD3 shifted uniform schedule matching MOSS-Image defaults
/// (<c>shift = 5.0</c>, <c>sgm_uniform</c>, V-09).
/// Formula: <c>sigma(t) = shift * t / (1 + (shift - 1) * t)</c>.
/// </summary>
public sealed class FlowMatchingSd3Schedule : ISigmaSchedule
{
    /// <summary>Gets the SD3 flow sigma shift parameter (MOSS-Image default = 5.0).</summary>
    public float Shift { get; }

    /// <summary>Initializes a new SD3 flow-matching sigma schedule.</summary>
    public FlowMatchingSd3Schedule(float shift = 5.0f)
    {
        if (shift <= 0f || !float.IsFinite(shift))
        {
            throw new ArgumentOutOfRangeException(nameof(shift), "Shift must be positive and finite.");
        }
        Shift = shift;
    }

    /// <inheritdoc />
    public float[] ComputeSigmas(int steps)
    {
        if (steps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be > 0.");
        }

        float[] sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            // sgm_uniform: t linearly spaced from 1.0 down to 1/steps (excludes 0, appended at end)
            double t = 1.0 - ((double)i / steps);
            double shifted = (Shift * t) / (1.0 + ((Shift - 1.0) * t));
            sigmas[i] = (float)shifted;
        }
        sigmas[steps] = 0.0f;
        return sigmas;
    }
}

/// <summary>
/// Model evaluation request passed through <see cref="IModelEvaluator"/> decorators (AGENTS.md A-44).
/// </summary>
public sealed record ModelEvalRequest(
    ReadOnlyMemory<float> Latent,
    float Sigma,
    bool IsUnconditional,
    IReadOnlyList<int> SkipLayers);

/// <summary>
/// Abstraction between sampler and model forward pass (AGENTS.md A-44).
/// CFG, negative-branch layer skipping, and feature caching are implemented as decorators.
/// </summary>
public interface IModelEvaluator
{
    /// <summary>Evaluates the velocity/noise prediction for the given request.</summary>
    float[] Evaluate(ModelEvalRequest request);
}

/// <summary>
/// Classifier-Free Guidance decorator with MOSS-Image negative-branch layer skipping
/// (<c>guidance_scale = 3.0</c>, <c>uncond_skip_layers = [22]</c>, AGENTS.md A-44, V-07).
/// </summary>
public sealed class CfgEvaluatorDecorator : IModelEvaluator
{
    private readonly IModelEvaluator _inner;
    private readonly float _guidanceScale;
    private readonly IReadOnlyList<int> _uncondSkipLayers;

    /// <summary>Initializes a CFG + uncond-skip-layer decorator.</summary>
    public CfgEvaluatorDecorator(
        IModelEvaluator inner,
        float guidanceScale = 3.0f,
        IReadOnlyList<int>? uncondSkipLayers = null)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _guidanceScale = guidanceScale;
        _uncondSkipLayers = uncondSkipLayers ?? [22];
    }

    /// <inheritdoc />
    public float[] Evaluate(ModelEvalRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (MathF.Abs(_guidanceScale - 1.0f) < 1e-6f)
        {
            return _inner.Evaluate(request with { IsUnconditional = false, SkipLayers = [] });
        }

        float[] cond = _inner.Evaluate(request with { IsUnconditional = false, SkipLayers = [] });
        float[] uncond = _inner.Evaluate(request with { IsUnconditional = true, SkipLayers = _uncondSkipLayers });
        float[] guided = new float[cond.Length];
        for (int i = 0; i < cond.Length; i++)
        {
            guided[i] = uncond[i] + (_guidanceScale * (cond[i] - uncond[i]));
        }
        return guided;
    }
}

/// <summary>
/// Explicit mutable state for stateless samplers (AGENTS.md A-45).
/// </summary>
public sealed class SamplerState
{
    /// <summary>Gets or sets the current step index.</summary>
    public int StepIndex { get; set; }
}

/// <summary>
/// Stateless flow-matching Euler sampler (AGENTS.md A-45, V-09).
/// </summary>
public sealed class EulerFlowSampler
{
    /// <summary>Executes a full sampling loop over <paramref name="sigmas"/>.</summary>
    public static float[] Sample(
        float[] initialLatent,
        ReadOnlySpan<float> sigmas,
        IModelEvaluator evaluator,
        SamplerState state,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(initialLatent);
        ArgumentNullException.ThrowIfNull(evaluator);
        ArgumentNullException.ThrowIfNull(state);
        if (sigmas.Length < 2)
        {
            throw new ArgumentException("Sigmas must contain at least 2 entries.", nameof(sigmas));
        }

        float[] x = (float[])initialLatent.Clone();
        for (int i = 0; i < sigmas.Length - 1; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            state.StepIndex = i;
            float sigma = sigmas[i];
            float sigmaNext = sigmas[i + 1];
            float dt = sigmaNext - sigma; // negative for descending sigmas

            float[] velocity = evaluator.Evaluate(new ModelEvalRequest(x, sigma, IsUnconditional: false, SkipLayers: []));
            for (int j = 0; j < x.Length; j++)
            {
                x[j] += velocity[j] * dt;
            }
        }

        return x;
    }
}
