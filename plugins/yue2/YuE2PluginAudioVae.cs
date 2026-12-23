using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.YuE2;

/// <summary>
/// Official YuE2 plugin GPU Oobleck 1D Snake Audio VAE runner executing Conv1d + Snake activations
/// strictly through <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO references
/// to <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Models.*</c> (AGENTS.md A-03, Audit G03).
/// </summary>
public sealed class YuE2PluginAudioVaeGpuRunner : IDisposable
{
    private readonly IGpuComputeService _gpu;
    private readonly IGpuWeightStore _weights;
    private bool _disposed;

    /// <summary>Creates a YuE2 plugin GPU audio VAE runner bound to a SafeTensors checkpoint.</summary>
    public YuE2PluginAudioVaeGpuRunner(IGpuComputeService gpu, string checkpointPath, Func<string, bool>? filter = null)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        _gpu.RequestVramHeadroom(1024UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(checkpointPath, filter);
    }

    /// <summary>Gets the loaded checkpoint fingerprint.</summary>
    public string Fingerprint => _weights.Fingerprint;

    /// <summary>Executes a GPU Oobleck Conv1d + Snake residual block inside a compiled CUDA Graph via <see cref="IGpuComputeService"/>.</summary>
    public float[] RunOobleckBlock(
        ReadOnlySpan<float> inputNcl,
        int channels, int length, int ksize,
        string weightKey, string? biasKey, string? snakeAlphaKey)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using IGpuBuffer dIn = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)(channels * length) * sizeof(float));
        using IGpuBuffer dMid = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)(channels * length) * sizeof(float));
        using IGpuBuffer dOut = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)(channels * length) * sizeof(float));
        _gpu.CopyH2D<float>(dIn, inputNcl);

        using IGpuPlanBuilder pb = _gpu.CreatePlanBuilder();
        IGpuBuffer? dBias = (biasKey is not null && _weights.HasWeight(biasKey)) ? _weights.GetWeight(biasKey) : null;
        if (snakeAlphaKey is not null && _weights.HasWeight(snakeAlphaKey))
        {
            pb.AddSnake(dIn, _weights.GetWeight(snakeAlphaKey), dMid, channels, length);
            pb.AddConv1d(dMid, _weights.GetWeight(weightKey), dBias, dOut, channels, channels, length, ksize, stride: 1, pad: ksize / 2, dtype: GpuDType.F32);
        }
        else
        {
            pb.AddConv1d(dIn, _weights.GetWeight(weightKey), dBias, dOut, channels, channels, length, ksize, stride: 1, pad: ksize / 2, dtype: GpuDType.F32);
        }
        pb.AddResidual(dIn, dOut, dOut, (long)channels * length, dtype: GpuDType.F32);
        using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
        plan.Run();

        float[] output = new float[channels * length];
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
