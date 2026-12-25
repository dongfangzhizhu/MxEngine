using MxEngine.Interop;
using MxEngine.Models.Abstractions;
using MxEngine.Models.AceMusic;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Regression tests for AGENTS.md A-38 host integration: <see cref="ModelFamilyHostCatalog"/> wires the
/// <see cref="IModelFamily"/> contracts into Worker detection, dynamic-shape resolution and runtime lifecycle.
/// </summary>
public sealed class ModelFamilyHostIntegrationTests
{
    [Fact]
    public void HostCatalog_RegistersBuiltInFamilies_AndMapsArchitectureIdsToRoutingKinds()
    {
        Assert.Contains(ModelFamilyHostCatalog.Catalog.Families, f => f.ArchitectureId == ModelFamilyHostCatalog.MossImageArchitectureId);
        Assert.Contains(ModelFamilyHostCatalog.Catalog.Families, f => f.ArchitectureId == ModelFamilyHostCatalog.AceMusicArchitectureId);

        var mossKeys = new List<string>(MossImageModelFamily.RequiredSentinelKeys);
        Assert.Equal(ModelFamilyHostCatalog.MossImageArchitectureId, ModelFamilyHostCatalog.TryInferArchitecture(mossKeys));
        Assert.Equal(ModelFamilyKind.MossImage, ModelFamilyHostCatalog.ToModelFamilyKind(ModelFamilyHostCatalog.MossImageArchitectureId));

        IModelFamily? mossFamily = ModelFamilyHostCatalog.FindByKind(ModelFamilyKind.MossImage);
        Assert.NotNull(mossFamily);
        Assert.Equal(ModelFamilyCapabilities.GetArchitectureId(ModelFamilyKind.MossImage), mossFamily!.ArchitectureId);
        Assert.Equal(mossFamily.ArchitectureId, ModelFamilyCapabilities.GetArchitectureId(ModelFamilyHostCatalog.ToModelFamilyKind(mossFamily.ArchitectureId)));

        var aceKeys = new List<string>(AceMusicModelFamily.RequiredSentinelKeys);
        Assert.Equal(ModelFamilyHostCatalog.AceMusicArchitectureId, ModelFamilyHostCatalog.TryInferArchitecture(aceKeys));
        Assert.Equal(ModelFamilyKind.Unknown, ModelFamilyHostCatalog.ToModelFamilyKind(ModelFamilyHostCatalog.AceMusicArchitectureId));

        // Worker routing kinds owned by official plugins have no in-catalog IModelFamily implementation (A-38/A-40).
        Assert.Null(ModelFamilyHostCatalog.FindByKind(ModelFamilyKind.ZImage));
        Assert.Null(ModelFamilyHostCatalog.FindByKind(ModelFamilyKind.QwenImage21));
        Assert.Null(ModelFamilyHostCatalog.FindByKind(ModelFamilyKind.Unknown));

        // Unknown checkpoints never infer a family and never throw.
        Assert.Null(ModelFamilyHostCatalog.TryInferFamily(["foo.bar"]));
        Assert.Null(ModelFamilyHostCatalog.TryInferArchitecture(["foo.bar"]));
        Assert.Null(ModelFamilyHostCatalog.TryInferFamily(Array.Empty<string>()));
        Assert.Null(ModelFamilyHostCatalog.TryInferFamily((IReadOnlyCollection<string>?)null));
        Assert.Null(ModelFamilyHostCatalog.TryResolveArchitecture("missing-arch"));
        Assert.Null(ModelFamilyHostCatalog.TryResolveArchitecture(null));
        Assert.Equal(ModelFamilyKind.Unknown, ModelFamilyHostCatalog.ToModelFamilyKind("missing-arch"));
    }

    [Fact]
    public void HostCatalog_HonorsExplicitArchitectureMetadata_AndRejectsMismatchedWeights()
    {
        var mossKeys = new List<string>(MossImageModelFamily.RequiredSentinelKeys);
        var explicitMoss = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = ModelFamilyHostCatalog.MossImageArchitectureId,
        };
        Assert.Equal(ModelFamilyHostCatalog.MossImageArchitectureId, ModelFamilyHostCatalog.TryInferArchitecture(mossKeys, explicitMoss));

        var mismatched = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = ModelFamilyHostCatalog.AceMusicArchitectureId,
        };
        Assert.Null(ModelFamilyHostCatalog.TryInferArchitecture(mossKeys, mismatched));

        var unknownArch = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = "no_such_arch",
        };
        Assert.Null(ModelFamilyHostCatalog.TryInferArchitecture(mossKeys, unknownArch));
    }

    [Fact]
    public void Detector_UsesHostCatalogButKeepsLooseHeuristicsAsFallback()
    {
        // Full sentinel schema resolves through the catalog.
        Assert.Equal(ModelFamilyKind.MossImage,
            ModelFamilyDetector.DetectFromTensorNames(MossImageModelFamily.RequiredSentinelKeys));

        // Partial synthetic headers still classify via the loose sentinel heuristic (existing behavior preserved).
        Assert.Equal(ModelFamilyKind.MossImage,
            ModelFamilyDetector.DetectFromTensorNames(["video_embedder.bias"]));

        // Explicit architecture_id metadata is forwarded from safetensors headers.
        var explicitMoss = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = ModelFamilyHostCatalog.MossImageArchitectureId,
        };
        Assert.Equal(ModelFamilyKind.MossImage,
            ModelFamilyDetector.DetectFromTensorNames(MossImageModelFamily.RequiredSentinelKeys, "unrelated.safetensors", explicitMoss));

        // Other families keep their plugin-side routing heuristics untouched.
        Assert.Equal(ModelFamilyKind.ZImage, ModelFamilyDetector.DetectFromTensorNames(["x_embedder.weight"]));
        Assert.Equal(ModelFamilyKind.QwenImage21, ModelFamilyDetector.DetectFromTensorNames(["transformer_blocks.0.attn.qkv.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown, ModelFamilyDetector.DetectFromTensorNames(["foo.bar"], "mystery.safetensors"));
    }

    [Fact]
    public void HostCatalog_ResolvesDynamicShapeContracts_WithValidation()
    {
        IReadOnlyDictionary<string, int> defaults = ModelFamilyHostCatalog.ResolveShapes(ModelFamilyHostCatalog.MossImageArchitectureId);
        Assert.Equal(1024, defaults["width"]);
        Assert.Equal(1024, defaults["height"]);
        Assert.Equal(1, defaults["batch_size"]);

        IReadOnlyDictionary<string, int> requested = ModelFamilyHostCatalog.ResolveShapes(
            ModelFamilyHostCatalog.MossImageArchitectureId,
            new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["width"] = 512,
                ["height"] = 768,
                ["batch_size"] = 2,
            });
        Assert.Equal(512, requested["width"]);
        Assert.Equal(768, requested["height"]);
        Assert.Equal(2, requested["batch_size"]);

        Assert.Throws<ArgumentOutOfRangeException>(() => ModelFamilyHostCatalog.ResolveShapes(
            ModelFamilyHostCatalog.MossImageArchitectureId,
            new Dictionary<string, int>(StringComparer.Ordinal) { ["width"] = 1000 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => ModelFamilyHostCatalog.ResolveShapes(
            ModelFamilyHostCatalog.MossImageArchitectureId,
            new Dictionary<string, int>(StringComparer.Ordinal) { ["batch_size"] = 0 }));
        Assert.Throws<InvalidDataException>(() => ModelFamilyHostCatalog.ResolveShapes("missing-arch"));

        IReadOnlyDictionary<string, int> aceFrames = ModelFamilyHostCatalog.ResolveShapes(
            ModelFamilyHostCatalog.AceMusicArchitectureId,
            new Dictionary<string, int>(StringComparer.Ordinal) { ["frames"] = 50 });
        Assert.Equal(50, aceFrames["frames"]);
        Assert.Equal(1, aceFrames["batch_size"]);

        using var host = new MossImageHostServices(new MxContextHandle());
        IReadOnlyDictionary<string, int> hostShape = host.ResolveRequestShape(
            ModelFamilyKind.MossImage,
            new Dictionary<string, int>(StringComparer.Ordinal) { ["width"] = 512, ["height"] = 512 });
        Assert.Equal(512, hostShape["width"]);
        Assert.Throws<ArgumentOutOfRangeException>(() => host.ResolveRequestShape(ModelFamilyKind.MossImage, new Dictionary<string, int>(StringComparer.Ordinal) { ["width"] = 32 }));
        Assert.Throws<InvalidDataException>(() => host.ResolveRequestShape(ModelFamilyKind.Unknown));
    }

    [Fact]
    public void HostCatalog_CreatesRuntimeStateMachines_ForRegisteredArchitectures()
    {
        ModelStateMachine state = ModelFamilyHostCatalog.CreateRuntimeState(ModelFamilyHostCatalog.MossImageArchitectureId);
        Assert.Equal(ModelFamilyHostCatalog.MossImageArchitectureId, state.ArchitectureId);
        Assert.Equal(ModelRuntimeState.Created, state.State);

        state.Transition(ModelRuntimeState.Loading);
        state.Transition(ModelRuntimeState.Ready);
        using (state.BeginExecution())
        {
            Assert.Equal(ModelRuntimeState.Executing, state.State);
        }

        Assert.Equal(ModelRuntimeState.Ready, state.State);
        state.BeginUnload();
        state.Dispose();
        Assert.Equal(ModelRuntimeState.Disposed, state.State);

        ModelStateMachine aceState = ModelFamilyHostCatalog.CreateRuntimeState(ModelFamilyHostCatalog.AceMusicArchitectureId);
        Assert.Equal(ModelFamilyHostCatalog.AceMusicArchitectureId, aceState.ArchitectureId);
        aceState.Transition(ModelRuntimeState.Loading);
        aceState.Fault("synthetic load failure");
        Assert.Equal(ModelRuntimeState.Faulted, aceState.State);
        Assert.Equal("synthetic load failure", aceState.FaultMessage);

        Assert.Throws<InvalidDataException>(() => ModelFamilyHostCatalog.CreateRuntimeState("missing-arch"));
    }

    [Fact]
    public void RoutingHeuristics_DeriveFromFamilySchema_AndStayConsistent()
    {
        // Every MOSS sentinel declared by the A-38 family schema classifies as MOSS-Image even for partial headers
        // (the loose routing heuristic is derived from the same schema list rather than duplicated literals).
        foreach (string key in MossImageModelFamily.RequiredSentinelKeys)
        {
            Assert.Equal(ModelFamilyKind.MossImage, ModelFamilyDetector.DetectFromTensorNames([key]));
        }

        // ACE-Music combined-checkpoint detection requires every schema-required prefix plus the prompt/lyrics encoders.
        var aceProbe = new CheckpointProbe("ace.safetensors", "ace.safetensors",
        [
            "model.diffusion_model.x", "text_encoders.lm.x", "vae.x",
            "text_encoders.prompt_encoder.x", "text_encoders.lyrics_encoder.x",
        ]);
        Assert.True(AceMusicHostService.IsAceMusicCheckpoint(aceProbe));

        var missingLyrics = new CheckpointProbe("ace.safetensors", "ace.safetensors",
        [
            "model.diffusion_model.x", "text_encoders.lm.x", "vae.x", "text_encoders.prompt_encoder.x",
        ]);
        Assert.False(AceMusicHostService.IsAceMusicCheckpoint(missingLyrics));
    }
}
