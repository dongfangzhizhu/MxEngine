using MxEngine.Models.Abstractions;
using MxEngine.Models.AceMusic;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

/// <summary>
/// Host composition of the AGENTS.md A-38 <see cref="IModelFamily"/> contract. Registers the built-in model families
/// into a process-wide <see cref="ModelFamilyCatalog"/> and exposes architecture inference, weight-schema validation,
/// dynamic-shape resolution and lifecycle state factories to the Worker host paths
/// (<see cref="ModelFamilyDetector"/>, <see cref="BuiltInModelFamilies"/>, <see cref="MossImageHostServices"/>).
/// </summary>
public static class ModelFamilyHostCatalog
{
    /// <summary>Architecture identifier of the built-in MOSS-Image DiT family.</summary>
    public const string MossImageArchitectureId = "moss-image-dit";

    /// <summary>Architecture identifier of the built-in ACE-Music-V1-Flash family.</summary>
    public const string AceMusicArchitectureId = "ace_music_v1_flash";

    private static readonly ModelFamilyCatalog s_catalog = CreateCatalog();

    /// <summary>Gets the process-wide catalog populated with every built-in host <see cref="IModelFamily"/>.</summary>
    public static ModelFamilyCatalog Catalog => s_catalog;

    private static ModelFamilyCatalog CreateCatalog()
    {
        var catalog = new ModelFamilyCatalog();
        catalog.Register(new MossImageModelFamily());
        catalog.Register(new AceMusicModelFamily());
        return catalog;
    }

    /// <summary>
    /// Infers the registered model family whose weight schema matches <paramref name="tensorNames"/> (or the explicit
    /// <c>architecture_id</c> metadata entry), returning <see langword="null"/> when nothing matches.
    /// </summary>
    public static IModelFamily? TryInferFamily(IReadOnlyCollection<string>? tensorNames, IReadOnlyDictionary<string, string>? metadata = null)
    {
        if (tensorNames is null || tensorNames.Count == 0)
        {
            return null;
        }

        try
        {
            return s_catalog.InferFamily(tensorNames, metadata);
        }
        catch (InvalidDataException)
        {
            return null;
        }
    }

    /// <summary>Infers the registered model family for a header-only checkpoint probe, or <see langword="null"/> when none matches.</summary>
    public static IModelFamily? TryInferFamily(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return TryInferFamily(probe.TensorNames, probe.Metadata);
    }

    /// <summary>Infers the architecture identifier for header tensor names, or <see langword="null"/> when no registered family matches.</summary>
    public static string? TryInferArchitecture(IReadOnlyCollection<string>? tensorNames, IReadOnlyDictionary<string, string>? metadata = null) =>
        TryInferFamily(tensorNames, metadata)?.ArchitectureId;

    /// <summary>Resolves a registered family by architecture identifier, or <see langword="null"/> when the identifier is unknown.</summary>
    public static IModelFamily? TryResolveArchitecture(string? architectureId)
    {
        if (string.IsNullOrWhiteSpace(architectureId))
        {
            return null;
        }

        try
        {
            return s_catalog.ResolveArchitecture(architectureId);
        }
        catch (InvalidDataException)
        {
            return null;
        }
    }

    /// <summary>Maps an architecture identifier to the Worker routing kind that declares it, or <see cref="ModelFamilyKind.Unknown"/>.</summary>
    public static ModelFamilyKind ToModelFamilyKind(string? architectureId) =>
        ModelFamilyCapabilities.FindByArchitectureId(architectureId);

    /// <summary>Resolves the registered <see cref="IModelFamily"/> for a Worker routing kind, or <see langword="null"/> when that kind has no in-catalog implementation.</summary>
    public static IModelFamily? FindByKind(ModelFamilyKind kind) =>
        TryResolveArchitecture(ModelFamilyCapabilities.GetArchitectureId(kind));

    /// <summary>Creates a fresh lifecycle state machine for a registered architecture; throws <see cref="InvalidDataException"/> when unknown.</summary>
    public static ModelStateMachine CreateRuntimeState(string architectureId) =>
        s_catalog.ResolveArchitecture(architectureId).CreateRuntimeState();

    /// <summary>
    /// Resolves and validates every dynamic-shape axis declared by <paramref name="architectureId"/> against its
    /// <see cref="DynamicShapeContract"/>, applying defaults and rejecting out-of-contract request values.
    /// </summary>
    public static IReadOnlyDictionary<string, int> ResolveShapes(string architectureId, IReadOnlyDictionary<string, int>? requested = null) =>
        s_catalog.ResolveArchitecture(architectureId).Shapes.Resolve(requested);
}
