
namespace MxEngine.Models.Abstractions;

/// <summary>
/// Latent tensor format metadata carried by <c>LATENT</c> ports (AGENTS.md A-16).
/// </summary>
public sealed record LatentFormat(
    string ModelFamilyId,
    int Channels,
    int SpatialDownsampleFactor,
    bool HasTemporalDimension,
    float ScaleFactor,
    float ShiftFactor);

/// <summary>Kind of loadable model component addressed by a model family binding (AGENTS.md A-38, A-40).</summary>
public enum ModelAssetKind
{
    /// <summary>Diffusion / flow transformer (DiT, UNet, LM-hybrid generator).</summary>
    DiffusionModel = 0,
    /// <summary>Text, lyric or prompt encoder.</summary>
    TextEncoder = 1,
    /// <summary>Image or audio variational autoencoder.</summary>
    Vae = 2,
    /// <summary>Auxiliary audio encoder (for example Whisper).</summary>
    AudioEncoder = 3,
}

/// <summary>
/// Declarative weight schema of a model family (AGENTS.md A-38): where each component's tensors live inside a
/// checkpoint plus the mandatory sentinel keys and accepted storage/quantization formats. Validation fails fast
/// with <see cref="InvalidDataException"/> when a checkpoint does not match the declared schema.
/// </summary>
public sealed record ModelWeightSchema(
    string DiffusionPrefix,
    string TextEncoderPrefix,
    string VaePrefix,
    IReadOnlyList<string> RequiredSentinelKeys,
    IReadOnlyList<string> RequiredPrefixes,
    IReadOnlyList<string> SupportedDtypes,
    IReadOnlyList<string> SupportedQuantizationSchemes)
{
    /// <summary>Returns the required sentinel keys or tensor prefixes that are absent from <paramref name="tensorNames"/>.</summary>
    public IReadOnlyList<string> FindMissing(IReadOnlyCollection<string> tensorNames)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);
        var names = new HashSet<string>(tensorNames, StringComparer.Ordinal);
        var missing = new List<string>();
        foreach (string key in RequiredSentinelKeys)
        {
            if (!names.Contains(key))
            {
                missing.Add(key);
            }
        }

        foreach (string prefix in RequiredPrefixes)
        {
            if (prefix.Length == 0)
            {
                continue;
            }

            bool found = false;
            foreach (string name in names)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal))
                {
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                missing.Add(prefix + "*");
            }
        }

        return missing;
    }

    /// <summary>Returns whether the checkpoint tensor names satisfy every sentinel key and required prefix.</summary>
    public bool Matches(IReadOnlyCollection<string> tensorNames) => FindMissing(tensorNames).Count == 0;

    /// <summary>Validates the checkpoint tensor names and throws <see cref="InvalidDataException"/> on mismatch.</summary>
    public void Validate(IReadOnlyCollection<string> tensorNames)
    {
        IReadOnlyList<string> missing = FindMissing(tensorNames);
        if (missing.Count > 0)
        {
            throw new InvalidDataException(
                FormattableString.Invariant(
                    $"Checkpoint does not match the model family weight schema; missing required tensors: {string.Join(", ", missing)}."));
        }
    }

    /// <summary>Returns whether the given safetensors dtype identifier is supported by this family.</summary>
    public bool SupportsDtype(string dtype) =>
        SupportedDtypes.Any(d => string.Equals(d, dtype, StringComparison.OrdinalIgnoreCase));

    /// <summary>Returns whether the given quantization scheme identifier is supported by this family.</summary>
    public bool SupportsQuantization(string scheme) =>
        SupportedQuantizationSchemes.Any(s => string.Equals(s, scheme, StringComparison.OrdinalIgnoreCase));
}

/// <summary>Loader bindings for each independent model component of an architecture (AGENTS.md A-38, A-40).</summary>
public sealed record ModelLoaderBinding(
    string DiffusionLoaderId,
    string TextEncoderLoaderId,
    string VaeLoaderId,
    string WeightFormat)
{
    /// <summary>Gets the loader identifier bound to <paramref name="kind"/>.</summary>
    public string LoaderIdFor(ModelAssetKind kind) => kind switch
    {
        ModelAssetKind.DiffusionModel => DiffusionLoaderId,
        ModelAssetKind.TextEncoder => TextEncoderLoaderId,
        ModelAssetKind.Vae => VaeLoaderId,
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Model asset kind has no loader binding."),
    };
}

/// <summary>Plan builder bindings for each independent model component of an architecture (AGENTS.md A-38, A-40).</summary>
public sealed record ModelPlanBuilderBinding(
    string DiffusionPlanBuilderId,
    string TextEncoderPlanBuilderId,
    string VaePlanBuilderId,
    string PlanFormat)
{
    /// <summary>Gets the plan builder identifier bound to <paramref name="kind"/>.</summary>
    public string PlanBuilderIdFor(ModelAssetKind kind) => kind switch
    {
        ModelAssetKind.DiffusionModel => DiffusionPlanBuilderId,
        ModelAssetKind.TextEncoder => TextEncoderPlanBuilderId,
        ModelAssetKind.Vae => VaePlanBuilderId,
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Model asset kind has no plan builder binding."),
    };
}

/// <summary>Conditioning construction contract of a model family (AGENTS.md A-38).</summary>
public sealed record ModelConditioningBinding(
    string StrategyId,
    string PromptEncoding,
    string NegativeBranch,
    int? DefaultSequenceLength = null);

/// <summary>
/// Default sampling parameters of a model family (AGENTS.md A-38). Host samplers and the WebUI use these values
/// as initial widget defaults so model-specific tuning never leaks into node or UI code (A-39).
/// </summary>
public sealed record ModelSamplingDefaults(
    string Sampler,
    string Scheduler,
    int Steps,
    float CfgScale,
    float Shift,
    float Denoise,
    int? DefaultSeed = null,
    string? UncondSkipLayers = null)
{
    /// <summary>Validates that the sampling defaults are internally consistent.</summary>
    public void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(Sampler);
        ArgumentException.ThrowIfNullOrWhiteSpace(Scheduler);
        if (Steps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(Steps), Steps, "Sampling steps must be positive.");
        }

        if (CfgScale < 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(CfgScale), CfgScale, "CFG scale must be non-negative.");
        }

        if (Denoise is <= 0f or > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(Denoise), Denoise, "Denoise factor must be in (0, 1].");
        }
    }
}

/// <summary>
/// One symbolic axis of a <see cref="DynamicShapeContract"/> (AGENTS.md A-38). The axis may be fixed, optional
/// with a default, or supplied per request; every value is validated against range and divisibility constraints.
/// </summary>
public sealed record DynamicShapeAxis(
    string Name,
    int Minimum,
    int Maximum,
    int MultipleOf = 1,
    int? Default = null,
    int? Fixed = null)
{
    /// <summary>Resolves and validates a requested value for this axis, applying defaults and fixed values.</summary>
    public int Resolve(int? requested)
    {
        int value = requested ?? Fixed ?? Default
            ?? throw new ArgumentException(
                FormattableString.Invariant($"Dynamic shape axis '{Name}' requires an explicit value."),
                nameof(requested));

        if (Fixed is int fixedValue && value != fixedValue)
        {
            throw new ArgumentOutOfRangeException(
                nameof(requested),
                value,
                FormattableString.Invariant($"Dynamic shape axis '{Name}' is fixed at {fixedValue}."));
        }

        if (value < Minimum || value > Maximum)
        {
            throw new ArgumentOutOfRangeException(
                nameof(requested),
                value,
                FormattableString.Invariant($"Dynamic shape axis '{Name}' must be within [{Minimum}, {Maximum}]."));
        }

        if (MultipleOf > 1 && value % MultipleOf != 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(requested),
                value,
                FormattableString.Invariant($"Dynamic shape axis '{Name}' must be a multiple of {MultipleOf}."));
        }

        return value;
    }
}

/// <summary>
/// Dynamic shape contract of a model family (AGENTS.md A-38): the set of request-time dimensions accepted by the
/// family, their constraints, defaults, and how they map to the latent tensor layout. Resolution rejects unknown
/// axes and out-of-contract dimensions instead of letting invalid shapes propagate to the GPU plan.
/// </summary>
public sealed record DynamicShapeContract(
    string ArchitectureId,
    IReadOnlyList<DynamicShapeAxis> Axes,
    string LatentLayout)
{
    /// <summary>Resolves every declared axis from optional request overrides, filling defaults and validating constraints.</summary>
    public IReadOnlyDictionary<string, int> Resolve(IReadOnlyDictionary<string, int>? requested = null)
    {
        if (requested is not null)
        {
            foreach (string name in requested.Keys)
            {
                if (!Axes.Any(a => string.Equals(a.Name, name, StringComparison.Ordinal)))
                {
                    throw new ArgumentException(
                        FormattableString.Invariant($"Unknown dynamic shape axis '{name}' for architecture '{ArchitectureId}'."),
                        nameof(requested));
                }
            }
        }

        var resolved = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (DynamicShapeAxis axis in Axes)
        {
            int? value = requested is not null && requested.TryGetValue(axis.Name, out int v) ? v : null;
            resolved[axis.Name] = axis.Resolve(value);
        }

        return resolved;
    }

    /// <summary>Resolves and validates a single axis by name.</summary>
    public int ResolveAxis(string name, int? requested = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        DynamicShapeAxis? axis = Axes.FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.Ordinal));
        if (axis is null)
        {
            throw new ArgumentException(
                FormattableString.Invariant($"Unknown dynamic shape axis '{name}' for architecture '{ArchitectureId}'."),
                nameof(name));
        }

        return axis.Resolve(requested);
    }
}

/// <summary>Lifecycle state of a loaded model instance managed by <see cref="ModelStateMachine"/> (AGENTS.md A-38, A-40).</summary>
public enum ModelRuntimeState
{
    /// <summary>State machine created but no weights requested yet.</summary>
    Created = 0,
    /// <summary>Weights are being loaded / plans compiled.</summary>
    Loading = 1,
    /// <summary>Weights and plans are ready for execution.</summary>
    Ready = 2,
    /// <summary>One execution is in flight.</summary>
    Executing = 3,
    /// <summary>Resources are being released.</summary>
    Unloading = 4,
    /// <summary>Loading or execution failed; inspect <see cref="ModelStateMachine.FaultMessage"/>.</summary>
    Faulted = 5,
    /// <summary>State machine disposed; resources released.</summary>
    Disposed = 6,
}

/// <summary>
/// Thread-safe lifecycle state machine implementing the model runtime state contract (AGENTS.md A-38).
/// Illegal transitions throw <see cref="InvalidOperationException"/> instead of corrupting handle state;
/// each successful transition increments <see cref="Generation"/> so hosts can invalidate caches.
/// </summary>
public sealed class ModelStateMachine
{
    private readonly object _gate = new();
    private readonly string _architectureId;
    private ModelRuntimeState _state = ModelRuntimeState.Created;
    private int _generation;
    private string? _faultMessage;

    /// <summary>Initializes a state machine for the given architecture identifier.</summary>
    public ModelStateMachine(string architectureId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(architectureId);
        _architectureId = architectureId;
    }

    /// <summary>Gets the architecture identifier this state machine tracks.</summary>
    public string ArchitectureId => _architectureId;

    /// <summary>Gets the current lifecycle state.</summary>
    public ModelRuntimeState State
    {
        get
        {
            lock (_gate)
            {
                return _state;
            }
        }
    }

    /// <summary>Gets the number of completed state transitions.</summary>
    public int Generation
    {
        get
        {
            lock (_gate)
            {
                return _generation;
            }
        }
    }

    /// <summary>Gets the fault message recorded by the last <see cref="Fault"/> transition, if any.</summary>
    public string? FaultMessage
    {
        get
        {
            lock (_gate)
            {
                return _faultMessage;
            }
        }
    }

    /// <summary>Raised after every successful state transition with the previous and new states.</summary>
    public event Action<ModelRuntimeState, ModelRuntimeState>? StateChanged;

    /// <summary>Returns whether a transition from <paramref name="from"/> to <paramref name="to"/> is legal.</summary>
    public static bool IsTransitionAllowed(ModelRuntimeState from, ModelRuntimeState to) => (from, to) switch
    {
        (ModelRuntimeState.Created, ModelRuntimeState.Loading or ModelRuntimeState.Disposed) => true,
        (ModelRuntimeState.Loading, ModelRuntimeState.Ready or ModelRuntimeState.Faulted or ModelRuntimeState.Disposed) => true,
        (ModelRuntimeState.Ready, ModelRuntimeState.Executing or ModelRuntimeState.Unloading or ModelRuntimeState.Faulted or ModelRuntimeState.Disposed) => true,
        (ModelRuntimeState.Executing, ModelRuntimeState.Ready or ModelRuntimeState.Faulted or ModelRuntimeState.Disposed) => true,
        (ModelRuntimeState.Unloading, ModelRuntimeState.Disposed) => true,
        (ModelRuntimeState.Faulted, ModelRuntimeState.Loading or ModelRuntimeState.Disposed) => true,
        _ => false,
    };

    /// <summary>Attempts a state transition, returning <c>false</c> without side effects when the transition is illegal.</summary>
    public bool TryTransition(ModelRuntimeState next)
    {
        ModelRuntimeState previous;
        lock (_gate)
        {
            if (!IsTransitionAllowed(_state, next))
            {
                return false;
            }

            previous = _state;
            _state = next;
            _generation++;
            if (next == ModelRuntimeState.Ready)
            {
                _faultMessage = null;
            }
        }

        StateChanged?.Invoke(previous, next);
        return true;
    }

    /// <summary>Transitions to <paramref name="next"/> or throws <see cref="InvalidOperationException"/> when illegal.</summary>
    public void Transition(ModelRuntimeState next)
    {
        if (!TryTransition(next))
        {
            throw new InvalidOperationException(
                FormattableString.Invariant(
                    $"Invalid model runtime transition for '{_architectureId}': {State} -> {next}."));
        }
    }

    /// <summary>Records a fault, moving to <see cref="ModelRuntimeState.Faulted"/> from an active state.</summary>
    public void Fault(string message)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(message);
        ModelRuntimeState previous;
        lock (_gate)
        {
            if (!IsTransitionAllowed(_state, ModelRuntimeState.Faulted))
            {
                throw new InvalidOperationException(
                    FormattableString.Invariant(
                        $"Invalid model runtime transition for '{_architectureId}': {_state} -> {ModelRuntimeState.Faulted}."));
            }

            previous = _state;
            _state = ModelRuntimeState.Faulted;
            _generation++;
            _faultMessage = message;
        }

        StateChanged?.Invoke(previous, ModelRuntimeState.Faulted);
    }

    /// <summary>Begins an execution (Ready -> Executing); disposing the returned scope returns to Ready.</summary>
    public IDisposable BeginExecution()
    {
        Transition(ModelRuntimeState.Executing);
        return new ExecutionScope(this);
    }

    /// <summary>Moves to <see cref="ModelRuntimeState.Unloading"/> when currently ready.</summary>
    public void BeginUnload() => Transition(ModelRuntimeState.Unloading);

    /// <summary>Transitions to <see cref="ModelRuntimeState.Disposed"/>; calling more than once is a no-op.</summary>
    public void Dispose()
    {
        ModelRuntimeState previous;
        lock (_gate)
        {
            if (_state == ModelRuntimeState.Disposed)
            {
                return;
            }

            previous = _state;
            _state = ModelRuntimeState.Disposed;
            _generation++;
        }

        StateChanged?.Invoke(previous, ModelRuntimeState.Disposed);
    }

    private sealed class ExecutionScope(ModelStateMachine owner) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }

            if (owner.State == ModelRuntimeState.Executing)
            {
                owner.Transition(ModelRuntimeState.Ready);
            }
        }
    }
}

/// <summary>
/// Model family registration contract (AGENTS.md A-38, A-39): maps an architecture id to its weight schema,
/// loader / plan builder / conditioning bindings, default sampling parameters, dynamic shape contract and
/// lifecycle state factory. Architecture-specific behavior lives in the implementation; hosts and nodes only
/// dispatch through this contract.
/// </summary>
public interface IModelFamily
{
    /// <summary>Gets the unique architecture identifier inferred from checkpoint metadata or configuration.</summary>
    string ArchitectureId { get; }

    /// <summary>Gets the checkpoint weight schema (sections, sentinel keys, accepted formats).</summary>
    ModelWeightSchema Weights { get; }

    /// <summary>Gets the loader bindings for diffusion model, text encoder and VAE components.</summary>
    ModelLoaderBinding Loaders { get; }

    /// <summary>Gets the plan builder bindings for diffusion model, text encoder and VAE components.</summary>
    ModelPlanBuilderBinding PlanBuilders { get; }

    /// <summary>Gets the conditioning construction contract.</summary>
    ModelConditioningBinding Conditioning { get; }

    /// <summary>Gets the default sampling parameters.</summary>
    ModelSamplingDefaults SamplingDefaults { get; }

    /// <summary>Gets the dynamic shape contract accepted by this family.</summary>
    DynamicShapeContract Shapes { get; }

    /// <summary>Gets the canonical latent tensor format produced and consumed by this family.</summary>
    LatentFormat LatentFormat { get; }

    /// <summary>
    /// Returns whether checkpoint tensor names (and optional metadata) match this family. The default
    /// implementation validates the declared <see cref="Weights"/> schema.
    /// </summary>
    bool MatchesArchitecture(IReadOnlyCollection<string> tensorNames, IReadOnlyDictionary<string, string>? metadata = null) =>
        Weights.Matches(tensorNames);

    /// <summary>Validates the checkpoint tensor names against <see cref="Weights"/>; throws <see cref="InvalidDataException"/> on mismatch.</summary>
    void ValidateWeights(IReadOnlyCollection<string> tensorNames) => Weights.Validate(tensorNames);

    /// <summary>Creates a fresh lifecycle state machine for a model instance of this family.</summary>
    ModelStateMachine CreateRuntimeState() => new(ArchitectureId);
}

/// <summary>
/// Registry and architecture-id inference entry point for <see cref="IModelFamily"/> implementations
/// (AGENTS.md A-38). Architecture detection reads only checkpoint metadata/tensor names; failure to infer a
/// family (unknown id, no match or ambiguous match) throws <see cref="InvalidDataException"/>.
/// </summary>
public sealed class ModelFamilyCatalog
{
    /// <summary>Metadata key carrying an explicit architecture id when a checkpoint declares one.</summary>
    public const string ArchitectureMetadataKey = "architecture_id";

    private readonly Dictionary<string, IModelFamily> _byArchitectureId = new(StringComparer.Ordinal);
    private readonly List<IModelFamily> _families = [];

    /// <summary>Gets the registered families in registration order.</summary>
    public IReadOnlyList<IModelFamily> Families => _families;

    /// <summary>Registers a model family; duplicate architecture identifiers are rejected.</summary>
    public void Register(IModelFamily family)
    {
        ArgumentNullException.ThrowIfNull(family);
        ArgumentException.ThrowIfNullOrWhiteSpace(family.ArchitectureId);
        if (_byArchitectureId.ContainsKey(family.ArchitectureId))
        {
            throw new InvalidOperationException(
                FormattableString.Invariant($"Model family architecture '{family.ArchitectureId}' is already registered."));
        }

        _byArchitectureId.Add(family.ArchitectureId, family);
        _families.Add(family);
    }

    /// <summary>Resolves a family by its architecture identifier, or throws <see cref="InvalidDataException"/> when unknown.</summary>
    public IModelFamily ResolveArchitecture(string architectureId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(architectureId);
        if (!_byArchitectureId.TryGetValue(architectureId, out IModelFamily? family))
        {
            throw new InvalidDataException(
                FormattableString.Invariant($"Unknown model family architecture '{architectureId}'."));
        }

        return family;
    }

    /// <summary>
    /// Infers the model family from checkpoint metadata or configuration. An explicit
    /// <see cref="ArchitectureMetadataKey"/> metadata entry takes precedence and is validated against the weights;
    /// otherwise every registered family is matched by tensor names. Failure throws <see cref="InvalidDataException"/>.
    /// </summary>
    public IModelFamily InferFamily(IReadOnlyCollection<string> tensorNames, IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(tensorNames);

        if (metadata is not null &&
            metadata.TryGetValue(ArchitectureMetadataKey, out string? declaredId) &&
            !string.IsNullOrWhiteSpace(declaredId))
        {
            IModelFamily declared = ResolveArchitecture(declaredId);
            declared.ValidateWeights(tensorNames);
            return declared;
        }

        var matches = new List<IModelFamily>();
        foreach (IModelFamily family in _families)
        {
            if (family.MatchesArchitecture(tensorNames, metadata))
            {
                matches.Add(family);
            }
        }

        if (matches.Count == 0)
        {
            throw new InvalidDataException(
                "Unable to infer model family architecture: no registered family matched the checkpoint metadata.");
        }

        if (matches.Count > 1)
        {
            string ids = string.Join(", ", matches.Select(m => m.ArchitectureId));
            throw new InvalidDataException(
                FormattableString.Invariant($"Ambiguous model family architecture: multiple families matched ({ids})."));
        }

        matches[0].ValidateWeights(tensorNames);
        return matches[0];
    }

    /// <summary>Infers and returns the architecture identifier for the given checkpoint metadata.</summary>
    public string InferArchitecture(IReadOnlyCollection<string> tensorNames, IReadOnlyDictionary<string, string>? metadata = null) =>
        InferFamily(tensorNames, metadata).ArchitectureId;
}
