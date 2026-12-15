using MxEngine.Models.Abstractions;

namespace MxEngine.Models.MiniMaxH3;

/// <summary>Model family descriptor for MiniMax-H3-V8 HyperFlow Flash (AGENTS.md A-38, Audit P2-01).</summary>
public sealed class MiniMaxH3ModelFamily : IModelFamily
{
    /// <inheritdoc />
    public string ArchitectureId => "minimax_h3_hyperflow_v8";
}
