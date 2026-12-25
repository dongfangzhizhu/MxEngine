using MxEngine.Models.Abstractions;
using MxEngine.Models.AceMusic;
using MxEngine.Models.MossImage;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Unit tests for A-47 generated node schemas / typed input bindings and A-38 model family contracts.
/// </summary>
public sealed class NodeSchemaAndModelFamilyTests
{
    [Fact]
    public void GeneratedNodeSchema_MatchesDeclaredDefaultsTypesAndFlags()
    {
        var sampler = new KSamplerNode();
        Assert.Equal("core.ksampler", sampler.TypeId);
        Assert.Equal("KSampler", sampler.DisplayName);
        Assert.Equal("Sampling", sampler.Category);
        Assert.True(sampler.IsDeterministic);
        Assert.False(sampler.HasSideEffects);

        PortDescriptor seed = Assert.Single(sampler.Inputs, p => p.Name == "seed");
        Assert.Equal(PortTypes.WholeNumber, seed.PortType);
        Assert.False(seed.Optional);
        Assert.Equal(42L, seed.DefaultValue);
        Assert.IsType<long>(seed.DefaultValue);

        PortDescriptor steps = Assert.Single(sampler.Inputs, p => p.Name == "steps");
        Assert.Equal(8, Assert.IsType<int>(steps.DefaultValue));

        PortDescriptor cfg = Assert.Single(sampler.Inputs, p => p.Name == "cfg");
        Assert.Equal(1.0f, Assert.IsType<float>(cfg.DefaultValue));

        PortDescriptor denoise = Assert.Single(sampler.Inputs, p => p.Name == "denoise");
        Assert.True(denoise.Optional);
        Assert.Equal(1.0f, Assert.IsType<float>(denoise.DefaultValue));

        PortDescriptor samplerName = Assert.Single(sampler.Inputs, p => p.Name == "sampler_name");
        Assert.Equal("euler", Assert.IsType<string>(samplerName.DefaultValue));
        Assert.Equal("simple", Assert.Single(sampler.Inputs, p => p.Name == "scheduler").DefaultValue);

        PortDescriptor latentOut = Assert.Single(sampler.Outputs);
        Assert.Equal("latent", latentOut.Name);
        Assert.Equal(PortTypes.Latent, latentOut.PortType);

        var saveImage = new SaveImageNode();
        Assert.True(saveImage.HasSideEffects);
        Assert.Equal("output/moss_preview.png", Assert.Single(saveImage.Inputs, p => p.Name == "output_path").DefaultValue);

        var loadImage = new LoadImageNode();
        Assert.False(loadImage.IsDeterministic);

        var emptyLatent = new EmptyLatentNode();
        Assert.Equal("moss_image_r4", Assert.Single(emptyLatent.Inputs, p => p.Name == "model_family").DefaultValue);
        Assert.Equal(128, Assert.Single(emptyLatent.Inputs, p => p.Name == "channels").DefaultValue);

        NodeWidgetSpec widget = Assert.Single(new PrimitiveStringNode().Widgets);
        Assert.Equal("value", widget.Name);
        Assert.Equal("textarea", widget.ControlType);
        Assert.Equal("", widget.DefaultValue);
        Assert.Equal(0, new PrimitiveIntNode().Widgets[0].DefaultValue);
        Assert.Equal(42L, new SeedNode().Widgets[0].DefaultValue);

        var lora = new LoraLoaderNode();
        PortDescriptor loraPath = Assert.Single(lora.Inputs, p => p.Name == "lora_path");
        Assert.Equal("loras", loraPath.AssetRoot);
    }

    [Fact]
    public void GeneratedTypedInputBinding_ReadsRequiredAndOptionalInputs()
    {
        var inputs = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["seed"] = 7L,
            ["steps"] = 4,
            ["cfg"] = 2.5f,
            ["sampler_name"] = "euler",
        };
        var context = new NodeExecutionContext(inputs);
        KSamplerNodeInputs bound = KSamplerNodeInputs.Bind(context);

        Assert.Equal(7L, bound.Seed);
        Assert.Equal(4L, bound.Steps);
        Assert.Equal(2.5f, bound.Cfg);
        Assert.Equal("euler", bound.SamplerName);
        // Optional inputs that are absent fall back to default.
        Assert.Equal(0f, bound.Denoise);
        Assert.Null(bound.SkipLayers);

        var requiredMissing = new NodeExecutionContext(new Dictionary<string, object?>(StringComparer.Ordinal));
        KSamplerNodeInputs missing = KSamplerNodeInputs.Bind(requiredMissing);
        Assert.Throws<InvalidOperationException>(() => { _ = missing.Seed; });

        var emptyLatentCtx = new NodeExecutionContext(new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["width"] = 512,
            ["height"] = 512,
            ["model_family"] = "moss_image_r4",
        });
        EmptyLatentNodeInputs empty = EmptyLatentNodeInputs.Bind(emptyLatentCtx);
        Assert.Equal(512L, empty.Width);
        Assert.Equal("moss_image_r4", empty.ModelFamily);
    }

    [Fact]
    public void MossImageFamily_ExposesWeightSchemaShapesSamplingAndLoaders()
    {
        var family = new MossImageModelFamily();
        Assert.Equal("moss-image-dit", family.ArchitectureId);
        Assert.Equal("moss-image-dit", family.LatentFormat.ModelFamilyId);
        Assert.Equal(128, family.LatentFormat.Channels);
        Assert.Equal(16, family.LatentFormat.SpatialDownsampleFactor);
        Assert.False(family.LatentFormat.HasTemporalDimension);

        ModelWeightSchema weights = family.Weights;
        Assert.True(weights.SupportsDtype("BF16"));
        Assert.True(weights.SupportsDtype("I8"));
        Assert.False(weights.SupportsDtype("FP8"));
        Assert.True(weights.SupportsQuantization("int8_convrot"));
        Assert.Equal("model.language_model.", weights.TextEncoderPrefix);

        var validNames = new List<string>(MossImageModelFamily.RequiredSentinelKeys) { "layers.0.proj.q.weight" };
        family.ValidateWeights(validNames);
        Assert.True(family.MatchesArchitecture(validNames));

        var missing = validNames.Where(n => n != "video_embedder.bias").ToList();
        Assert.False(family.MatchesArchitecture(missing));
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => family.ValidateWeights(missing));
        Assert.Contains("video_embedder.bias", ex.Message, StringComparison.Ordinal);

        IReadOnlyDictionary<string, int> defaults = family.Shapes.Resolve();
        Assert.Equal(1024, defaults["width"]);
        Assert.Equal(1024, defaults["height"]);
        Assert.Equal(1, defaults["batch_size"]);

        IReadOnlyDictionary<string, int> overridden = family.Shapes.Resolve(new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["width"] = 512,
            ["height"] = 768,
            ["batch_size"] = 2,
        });
        Assert.Equal(512, overridden["width"]);
        Assert.Equal(768, overridden["height"]);
        Assert.Equal(2, overridden["batch_size"]);

        Assert.Throws<ArgumentOutOfRangeException>(() => family.Shapes.ResolveAxis("width", 1000));
        Assert.Throws<ArgumentOutOfRangeException>(() => family.Shapes.ResolveAxis("width", 32));
        Assert.Throws<ArgumentOutOfRangeException>(() => family.Shapes.ResolveAxis("batch_size", 0));
        Assert.Throws<ArgumentException>(() => family.Shapes.ResolveAxis("depth", 64));

        Assert.Equal("moss_image.dit_loader", family.Loaders.LoaderIdFor(ModelAssetKind.DiffusionModel));
        Assert.Equal("moss_image.text_encoder_loader", family.Loaders.LoaderIdFor(ModelAssetKind.TextEncoder));
        Assert.Equal("moss_image.vae_loader", family.Loaders.LoaderIdFor(ModelAssetKind.Vae));
        Assert.Equal("moss-image-dit-plan", family.PlanBuilders.PlanBuilderIdFor(ModelAssetKind.DiffusionModel));
        Assert.Equal(512, family.Conditioning.DefaultSequenceLength);

        family.SamplingDefaults.Validate();
        Assert.Equal("euler", family.SamplingDefaults.Sampler);
        Assert.Equal("simple", family.SamplingDefaults.Scheduler);
        Assert.Equal(8, family.SamplingDefaults.Steps);
        Assert.Equal(5.0f, family.SamplingDefaults.Shift);
        Assert.Equal("22", family.SamplingDefaults.UncondSkipLayers);
    }

    [Fact]
    public void AceMusicFamily_ExposesWeightSchemaShapesSamplingAndLoaders()
    {
        var family = new AceMusicModelFamily();
        Assert.Equal("ace_music_v1_flash", family.ArchitectureId);
        Assert.Equal("ace_music_v1_flash", family.LatentFormat.ModelFamilyId);
        Assert.Equal(128, family.LatentFormat.Channels);
        Assert.True(family.LatentFormat.HasTemporalDimension);
        Assert.Equal(1, family.LatentFormat.SpatialDownsampleFactor);

        ModelWeightSchema weights = family.Weights;
        Assert.Equal("model.diffusion_model.", weights.DiffusionPrefix);
        Assert.Equal("text_encoders.", weights.TextEncoderPrefix);
        Assert.Equal("vae.", weights.VaePrefix);
        Assert.True(weights.SupportsQuantization("int8_convrot"));

        var validNames = new List<string>(AceMusicModelFamily.RequiredSentinelKeys) { "vae.decoder.weight", "text_encoders.lm.layers.0.weight" };
        family.ValidateWeights(validNames);
        Assert.True(family.MatchesArchitecture(validNames));

        var missingVae = validNames.Where(n => !n.StartsWith("vae.", StringComparison.Ordinal) && n != "vae.bottleneck_block.act.alpha").ToList();
        Assert.False(family.MatchesArchitecture(missingVae));
        Assert.Throws<InvalidDataException>(() => family.ValidateWeights(missingVae));

        IReadOnlyDictionary<string, int> defaults = family.Shapes.Resolve();
        Assert.Equal(775, defaults["frames"]);
        Assert.Equal(1, defaults["batch_size"]);
        Assert.Equal(50, family.Shapes.ResolveAxis("frames", 50));
        Assert.Throws<ArgumentOutOfRangeException>(() => family.Shapes.ResolveAxis("batch_size", 0));
        Assert.Throws<ArgumentException>(() => family.Shapes.ResolveAxis("width", 64));

        Assert.Equal("ace_music.checkpoint_loader", family.Loaders.LoaderIdFor(ModelAssetKind.DiffusionModel));
        Assert.Equal("ace_music.checkpoint_loader", family.Loaders.LoaderIdFor(ModelAssetKind.Vae));
        Assert.Equal("ace-music-flash-lm-plan", family.PlanBuilders.PlanBuilderIdFor(ModelAssetKind.TextEncoder));
        Assert.Null(family.Conditioning.DefaultSequenceLength);

        family.SamplingDefaults.Validate();
        Assert.Equal("ab3", family.SamplingDefaults.Sampler);
        Assert.Equal("simple", family.SamplingDefaults.Scheduler);
        Assert.Equal(15, family.SamplingDefaults.Steps);
        Assert.Equal(1.0f, family.SamplingDefaults.CfgScale);
        Assert.Equal(7, family.SamplingDefaults.DefaultSeed);
    }

    [Fact]
    public void ModelFamilyCatalog_InfersArchitectureOrThrowsOnFailure()
    {
        var catalog = new ModelFamilyCatalog();
        catalog.Register(new MossImageModelFamily());
        catalog.Register(new AceMusicModelFamily());

        Assert.Throws<InvalidOperationException>(() => catalog.Register(new MossImageModelFamily()));

        var mossNames = new List<string>(MossImageModelFamily.RequiredSentinelKeys);
        var aceNames = new List<string>(AceMusicModelFamily.RequiredSentinelKeys);

        Assert.Equal("moss-image-dit", catalog.InferArchitecture(mossNames));
        Assert.Equal("ace_music_v1_flash", catalog.InferArchitecture(aceNames));
        Assert.Throws<InvalidDataException>(() => catalog.InferArchitecture(["unknown.tensor.weight"]));
        Assert.Throws<InvalidDataException>(() => catalog.ResolveArchitecture("missing-arch"));

        // Explicit metadata takes precedence and is still weight-validated.
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = "ace_music_v1_flash",
        };
        Assert.Equal("ace_music_v1_flash", catalog.InferArchitecture(aceNames, metadata));
        Assert.Throws<InvalidDataException>(() => catalog.InferArchitecture(mossNames, metadata));

        var unknownMetadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ModelFamilyCatalog.ArchitectureMetadataKey] = "no_such_arch",
        };
        Assert.Throws<InvalidDataException>(() => catalog.InferArchitecture(mossNames, unknownMetadata));
    }

    [Fact]
    public void ModelStateMachine_EnforcesLifecycleAndFaultTransitions()
    {
        var family = new MossImageModelFamily();
        ModelStateMachine state = family.CreateRuntimeState();
        Assert.Equal("moss-image-dit", state.ArchitectureId);
        Assert.Equal(ModelRuntimeState.Created, state.State);
        Assert.Equal(0, state.Generation);

        var events = new List<(ModelRuntimeState From, ModelRuntimeState To)>();
        state.StateChanged += (from, to) => events.Add((from, to));

        Assert.False(state.TryTransition(ModelRuntimeState.Ready));
        Assert.Throws<InvalidOperationException>(() => state.Transition(ModelRuntimeState.Executing));
        Assert.Throws<InvalidOperationException>(() => state.BeginExecution());

        state.Transition(ModelRuntimeState.Loading);
        state.Transition(ModelRuntimeState.Ready);
        using (state.BeginExecution())
        {
            Assert.Equal(ModelRuntimeState.Executing, state.State);
            Assert.Throws<InvalidOperationException>(() => state.BeginExecution());
        }

        Assert.Equal(ModelRuntimeState.Ready, state.State);

        state.Fault("synthetic load failure");
        Assert.Equal(ModelRuntimeState.Faulted, state.State);
        Assert.Equal("synthetic load failure", state.FaultMessage);

        state.Transition(ModelRuntimeState.Loading);
        state.Transition(ModelRuntimeState.Ready);
        Assert.Null(state.FaultMessage);

        state.BeginUnload();
        state.Dispose();
        Assert.Equal(ModelRuntimeState.Disposed, state.State);
        int generationAfterDispose = state.Generation;
        state.Dispose();
        Assert.Equal(generationAfterDispose, state.Generation);
        Assert.False(state.TryTransition(ModelRuntimeState.Ready));

        (ModelRuntimeState From, ModelRuntimeState To)[] expected =
        [
            (ModelRuntimeState.Created, ModelRuntimeState.Loading),
            (ModelRuntimeState.Loading, ModelRuntimeState.Ready),
            (ModelRuntimeState.Ready, ModelRuntimeState.Executing),
            (ModelRuntimeState.Executing, ModelRuntimeState.Ready),
            (ModelRuntimeState.Ready, ModelRuntimeState.Faulted),
            (ModelRuntimeState.Faulted, ModelRuntimeState.Loading),
            (ModelRuntimeState.Loading, ModelRuntimeState.Ready),
            (ModelRuntimeState.Ready, ModelRuntimeState.Unloading),
            (ModelRuntimeState.Unloading, ModelRuntimeState.Disposed),
        ];
        Assert.Equal(expected, events);
    }
}
