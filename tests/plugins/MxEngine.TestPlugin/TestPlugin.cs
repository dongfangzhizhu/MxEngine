using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;

namespace MxEngine.TestPlugin;

/// <summary>Custom plugin service contract used to verify host service injection (E-04).</summary>
public interface ITestEchoService
{
    /// <summary>Echoes the supplied text with a prefix.</summary>
    string Echo(string text);
}

/// <summary>Default test implementation of <see cref="ITestEchoService"/>.</summary>
public sealed class TestEchoService : ITestEchoService
{
    /// <inheritdoc />
    public string Echo(string text) => $"[echo]{text}";
}

/// <summary>Test plugin producer node emitting a custom port type.</summary>
public sealed class TestProducerNode : NodeBase
{
    /// <summary>Custom port type declared only by the plugin.</summary>
    public const string CustomPortType = "TEST_CUSTOM";

    /// <inheritdoc />
    public override string TypeId => "test.producer";
    /// <inheritdoc />
    public override string DisplayName => "Test Producer";
    /// <inheritdoc />
    public override string Category => "Test Plugin";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("value", PortTypes.Text, DefaultValue: "hello")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("out", CustomPortType)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context) =>
        new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["out"] = "custom:" + context.GetInput<string>("value"),
        };
}

/// <summary>Test plugin consumer node requiring a custom port, an int widget and a plugin service.</summary>
public sealed class TestConsumerNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "test.consumer";
    /// <inheritdoc />
    public override string DisplayName => "Test Consumer";
    /// <inheritdoc />
    public override string Category => "Test Plugin";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("token", TestProducerNode.CustomPortType),
        new("count", PortTypes.WholeNumber, DefaultValue: 1),
        new("text", PortTypes.Text, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("result", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string token = context.GetInput<string>("token");
        int count = context.GetInput<int>("count");
        string text = context.GetInput<string>("text");
        ITestEchoService service = context.GetRequiredService<ITestEchoService>();
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["result"] = service.Echo($"{token}|{count}|{text}"),
        };
    }
}

/// <summary>Opaque diffusion model handle produced by <see cref="TestDiffusionFamilyProvider"/>.</summary>
public sealed class TestModelHandle : IModelHandle
{
    /// <summary>Initializes the handle for a checkpoint path.</summary>
    public TestModelHandle(string filePath) => FilePath = filePath;

    /// <summary>Gets the checkpoint path the handle was created from.</summary>
    public string FilePath { get; }

    /// <inheritdoc />
    public string ArchitectureId => TestDiffusionFamilyProvider.ArchitectureIdValue;

    /// <inheritdoc />
    public string Fingerprint => $"test-model:{Path.GetFileName(FilePath)}";
}

/// <summary>
/// Test-only diffusion family provider proving plugins can register new model families without touching core dispatch (E-06).
/// Detects checkpoints whose header carries the synthetic <see cref="SignatureTensor"/> tensor.
/// </summary>
public sealed class TestDiffusionFamilyProvider : IDiffusionModelFamilyProvider
{
    /// <summary>Stable family identifier registered by the test plugin.</summary>
    public const string FamilyIdValue = "test_diffusion";
    /// <summary>Architecture identifier reported by created handles.</summary>
    public const string ArchitectureIdValue = "test_diffusion_arch";
    /// <summary>Synthetic tensor name used as the detection signature.</summary>
    public const string SignatureTensor = "test.model.signature";

    /// <inheritdoc />
    public string FamilyId => FamilyIdValue;
    /// <inheritdoc />
    public string ArchitectureId => ArchitectureIdValue;
    /// <inheritdoc />
    public bool EndToEndExecutable => true;
    /// <inheritdoc />
    public string StatusNote => "Test-only model family (E-06 plugin registration verification).";
    /// <inheritdoc />
    public int DetectionPriority => 100;
    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe) => probe.HasTensor(SignatureTensor);
    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context) => new TestModelHandle(context.FilePath);
}

/// <summary>Plugin entry registering custom port types, services and a model family provider.</summary>
public sealed class TestPluginEntry : IPluginEntry
{
    /// <inheritdoc />
    public void Configure(IPluginContext context)
    {
        context.RegisterPortType(TestProducerNode.CustomPortType);
        context.RegisterService(typeof(ITestEchoService), _ => new TestEchoService());
        context.RegisterModelFamily(new TestDiffusionFamilyProvider());
    }
}
