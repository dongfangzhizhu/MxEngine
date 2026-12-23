using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.AceMusic;

/// <summary>
/// Official ACE-Music plugin GPU Audio VAE helper executing 1D Conv1d + Snake activation blocks directly
/// through <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO references to
/// host internals (AGENTS.md A-03, Audit G03).
/// </summary>
public sealed class AceMusicPluginAudioVaeGpuRunner : IDisposable
{
    private readonly IGpuComputeService _gpu;
    private readonly IGpuWeightStore _weights;
    private bool _disposed;

    /// <summary>Creates a plugin-owned GPU runner bound to an ACE-Music SafeTensors audio VAE checkpoint.</summary>
    public AceMusicPluginAudioVaeGpuRunner(IGpuComputeService gpu, string checkpointPath, Func<string, bool>? filter = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        _gpu.RequestVramHeadroom(1024UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(checkpointPath, filter);
    }

    /// <summary>Gets the loaded checkpoint fingerprint.</summary>
    public string Fingerprint => _weights.Fingerprint;

    /// <summary>Executes a GPU Conv1d + periodic Snake activation block inside a compiled CUDA Graph via <see cref="IGpuComputeService"/>.</summary>
    public float[] RunSnakeConv1dBlock(
        ReadOnlySpan<float> inputNcl,
        int cIn, int cOut, int length, int ksize,
        string weightKey, string? biasKey, string? snakeAlphaKey)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using IGpuBuffer dIn = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)(cIn * length) * sizeof(float));
        using IGpuBuffer dOut = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)(cOut * length) * sizeof(float));
        _gpu.CopyH2D<float>(dIn, inputNcl);

        using IGpuPlanBuilder pb = _gpu.CreatePlanBuilder();
        IGpuBuffer? dBias = (biasKey is not null && _weights.HasWeight(biasKey)) ? _weights.GetWeight(biasKey) : null;
        pb.AddConv1d(dIn, _weights.GetWeight(weightKey), dBias, dOut, cIn, cOut, length, ksize, stride: 1, pad: ksize / 2, dtype: GpuDType.F32);
        if (snakeAlphaKey is not null && _weights.HasWeight(snakeAlphaKey))
        {
            pb.AddSnake(dOut, _weights.GetWeight(snakeAlphaKey), dOut, cOut, length);
        }
        using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
        plan.Run();

        float[] output = new float[cOut * length];
        _gpu.CopyD2H<float>(output, dOut);
        return output;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
    }
}
