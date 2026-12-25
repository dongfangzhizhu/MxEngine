namespace MxEngine.Nodes.Sdk;

/// <summary>Device location of a <see cref="Tensor"/> buffer (AGENTS.md A-14, Guide P2-1).</summary>
public enum TensorDeviceKind
{
    /// <summary>Host CPU memory.</summary>
    Cpu = 0,
    /// <summary>NVIDIA CUDA device memory.</summary>
    Cuda = 1,
}

/// <summary>Identifies a compute device (<see cref="Kind"/> + ordinal <see cref="Index"/>).</summary>
public readonly record struct DeviceId(TensorDeviceKind Kind, int Index = 0)
{
    /// <summary>Host CPU device identifier.</summary>
    public static DeviceId Cpu { get; } = new(TensorDeviceKind.Cpu, 0);

    /// <summary>Creates a CUDA device identifier for <paramref name="deviceIndex"/>.</summary>
    public static DeviceId Cuda(int deviceIndex = 0) => new(TensorDeviceKind.Cuda, deviceIndex);
}

/// <summary>
/// Arbitrary-rank tensor view supporting both host and GPU residency with reference-counted shared storage
/// for zero-copy <see cref="View"/> / <see cref="Reshape"/> operations (AGENTS.md A-12, Guide P2-1).
/// </summary>
public sealed class Tensor : IDisposable
{
    private sealed class StorageLease(IGpuBuffer? gpuBuffer, float[]? hostF32, ushort[]? hostBf16, bool ownsGpuBuffer)
    {
        private int _refCount = 1;
        public IGpuBuffer? GpuBuffer { get; } = gpuBuffer;
        public float[]? HostF32 { get; } = hostF32;
        public ushort[]? HostBf16 { get; } = hostBf16;

        public void AddRef() => Interlocked.Increment(ref _refCount);

        public void Release()
        {
            if (Interlocked.Decrement(ref _refCount) == 0 && ownsGpuBuffer)
            {
                GpuBuffer?.Dispose();
            }
        }
    }

    private readonly StorageLease _storage;
    private readonly long[] _shape;
    private readonly long[] _strides;
    private int _disposed;

    private Tensor(StorageLease storage, GpuDType dtype, long[] shape, long[] strides, DeviceId device, long elementOffset)
    {
        _storage = storage;
        DType = dtype;
        _shape = shape;
        _strides = strides;
        Device = device;
        ElementOffset = elementOffset;
    }

    /// <summary>Gets the element data type.</summary>
    public GpuDType DType { get; }

    /// <summary>Gets the arbitrary-rank tensor shape.</summary>
    public ReadOnlyMemory<long> Shape => _shape;

    /// <summary>Gets the element strides along each dimension.</summary>
    public ReadOnlyMemory<long> Strides => _strides;

    /// <summary>Gets the device on which this tensor resides.</summary>
    public DeviceId Device { get; }

    /// <summary>Gets the starting element offset into the shared backing storage.</summary>
    public long ElementOffset { get; }

    /// <summary>Gets the total number of elements.</summary>
    public long ElementCount => ComputeElementCount(_shape);

    /// <summary>Gets the underlying GPU buffer when <see cref="Device"/> is CUDA.</summary>
    public IGpuBuffer? GpuBuffer => _storage.GpuBuffer;

    /// <summary>Gets the underlying host FP32 data when stored on CPU as F32.</summary>
    public float[]? HostF32 => _storage.HostF32;

    /// <summary>Gets the underlying host BF16 data when stored on CPU as BF16.</summary>
    public ushort[]? HostBf16 => _storage.HostBf16;

    /// <summary>Wraps a GPU buffer as a contiguous arbitrary-rank tensor.</summary>
    public static Tensor FromGpu(IGpuBuffer buffer, GpuDType dtype, ReadOnlySpan<long> shape, int deviceIndex = 0, bool ownsBuffer = true)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        long[] sh = ValidateAndCopyShape(shape);
        long[] st = ComputeContiguousStrides(sh);
        return new Tensor(new StorageLease(buffer, null, null, ownsBuffer), dtype, sh, st, DeviceId.Cuda(deviceIndex), 0);
    }

    /// <summary>Wraps host FP32 data as a contiguous arbitrary-rank CPU tensor.</summary>
    public static Tensor FromHostF32(float[] data, ReadOnlySpan<long> shape)
    {
        ArgumentNullException.ThrowIfNull(data);
        long[] sh = ValidateAndCopyShape(shape);
        if (ComputeElementCount(sh) > data.LongLength)
            throw new ArgumentException("Shape element count exceeds backing FP32 array length.", nameof(shape));
        return new Tensor(new StorageLease(null, data, null, false), GpuDType.F32, sh, ComputeContiguousStrides(sh), DeviceId.Cpu, 0);
    }

    /// <summary>Wraps host BF16 data as a contiguous arbitrary-rank CPU tensor.</summary>
    public static Tensor FromHostBf16(ushort[] data, ReadOnlySpan<long> shape)
    {
        ArgumentNullException.ThrowIfNull(data);
        long[] sh = ValidateAndCopyShape(shape);
        if (ComputeElementCount(sh) > data.LongLength)
            throw new ArgumentException("Shape element count exceeds backing BF16 array length.", nameof(shape));
        return new Tensor(new StorageLease(null, null, data, false), GpuDType.Bf16, sh, ComputeContiguousStrides(sh), DeviceId.Cpu, 0);
    }

    /// <summary>Creates a zero-copy reshaped view sharing the same reference-counted underlying buffer.</summary>
    public Tensor Reshape(ReadOnlySpan<long> newShape)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        long[] sh = ValidateAndCopyShape(newShape);
        if (ComputeElementCount(sh) != ElementCount)
            throw new ArgumentException($"Cannot reshape tensor of {ElementCount} elements into {ComputeElementCount(sh)} elements.", nameof(newShape));
        _storage.AddRef();
        return new Tensor(_storage, DType, sh, ComputeContiguousStrides(sh), Device, ElementOffset);
    }

    /// <summary>Creates a zero-copy view with explicit shape, strides, and offset sharing the underlying buffer.</summary>
    public Tensor View(ReadOnlySpan<long> newShape, ReadOnlySpan<long> newStrides, long elementOffset = 0)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (newShape.Length != newStrides.Length)
            throw new ArgumentException("Shape and strides rank must match.");
        long[] sh = ValidateAndCopyShape(newShape);
        long[] st = newStrides.ToArray();
        _storage.AddRef();
        return new Tensor(_storage, DType, sh, st, Device, checked(ElementOffset + elementOffset));
    }

    private static long[] ValidateAndCopyShape(ReadOnlySpan<long> shape)
    {
        if (shape.Length == 0 || shape.Length > 8)
            throw new ArgumentOutOfRangeException(nameof(shape), "Tensor rank must be in [1, 8].");
        long[] copy = new long[shape.Length];
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] <= 0) throw new ArgumentOutOfRangeException(nameof(shape), "All tensor dimensions must be positive.");
            copy[i] = shape[i];
        }
        return copy;
    }

    private static long[] ComputeContiguousStrides(long[] shape)
    {
        long[] strides = new long[shape.Length];
        long acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            strides[i] = acc;
            acc = checked(acc * shape[i]);
        }
        return strides;
    }

    private static long ComputeElementCount(long[] shape)
    {
        long n = 1;
        for (int i = 0; i < shape.Length; i++) n = checked(n * shape[i]);
        return n;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _storage.Release();
        }
    }
}

/// <summary>
/// Arbitrary-rank latent shape supporting 2D image (<c>[B,C,H,W]</c>), 3D video (<c>[B,C,T,H,W]</c>),
/// and 1D audio (<c>[B,C,L]</c>) latents (AGENTS.md A-16, Guide P2-5).
/// </summary>
public sealed record LatentShape(long[] Dims)
{
    /// <summary>Creates a 4D image latent shape <c>[B, C, H, W]</c>.</summary>
    public static LatentShape Image2D(long batch, long channels, long height, long width) =>
        new([batch, channels, height, width]);

    /// <summary>Creates a 5D video latent shape <c>[B, C, T, H, W]</c>.</summary>
    public static LatentShape Video3D(long batch, long channels, long frames, long height, long width) =>
        new([batch, channels, frames, height, width]);

    /// <summary>Creates a 3D audio/sequence latent shape <c>[B, C, L]</c>.</summary>
    public static LatentShape Audio1D(long batch, long channels, long length) =>
        new([batch, channels, length]);
}

/// <summary>
/// Open, model-agnostic conditioning bundle carrying named tensors (e.g. <c>context</c>, <c>pooled</c>,
/// <c>clip_vision</c>, <c>control_residuals</c>) and scalar conditioning parameters (e.g. <c>guidance</c>,
/// <c>orig_width</c>, <c>orig_height</c>) (Guide P2-5).
/// </summary>
public sealed record ConditioningSet(
    IReadOnlyDictionary<string, Tensor> Tensors,
    IReadOnlyDictionary<string, double> Scalars)
{
    /// <summary>Empty conditioning set.</summary>
    public static ConditioningSet Empty { get; } = new(
        new Dictionary<string, Tensor>(StringComparer.Ordinal),
        new Dictionary<string, double>(StringComparer.Ordinal));
}

/// <summary>
/// Diffusion model prediction parameterization converted uniformly to denoised <c>x0</c> by host samplers (Guide P2-4).
/// </summary>
public enum PredictionType
{
    /// <summary>Noise prediction (<c>eps</c>): <c>c_in = 1/sqrt(sigma^2 + 1)</c>, <c>x0 = x - sigma * eps</c>.</summary>
    Epsilon = 0,
    /// <summary>Velocity prediction (<c>v</c>): <c>c_in = 1/sqrt(sigma^2 + 1)</c>, <c>x0 = x/(sigma^2+1) - sigma*v/sqrt(sigma^2+1)</c>.</summary>
    VPrediction = 1,
    /// <summary>Rectified flow prediction (<c>flow</c>): <c>c_in = 1</c>, <c>x0 = x - sigma * v</c>.</summary>
    Flow = 2,
}

/// <summary>
/// Host-owned parameterization math converting any <see cref="PredictionType"/> into a uniform <c>x0</c> estimate (Guide P2-4).
/// </summary>
public static class PredictionMath
{
    /// <summary>Computes the model input scaling factor <c>c_in(sigma)</c>.</summary>
    public static float ComputeInputScale(PredictionType prediction, float sigma) =>
        prediction switch
        {
            PredictionType.Epsilon or PredictionType.VPrediction => 1.0f / MathF.Sqrt(sigma * sigma + 1.0f),
            PredictionType.Flow => 1.0f,
            _ => throw new NotSupportedException($"Unsupported prediction type '{prediction}'."),
        };

    /// <summary>Converts a raw model prediction into a denoised <c>x0</c> estimate.</summary>
    public static float PredictX0(PredictionType prediction, float x, float sigma, float modelOutput) =>
        prediction switch
        {
            PredictionType.Epsilon or PredictionType.Flow => x - sigma * modelOutput,
            PredictionType.VPrediction =>
                (x / (sigma * sigma + 1.0f)) - (sigma * modelOutput / MathF.Sqrt(sigma * sigma + 1.0f)),
            _ => throw new NotSupportedException($"Unsupported prediction type '{prediction}'."),
        };
}

/// <summary>
/// Minimal plugin denoiser contract (Guide P2-4): a model plugin only describes its prediction type,
/// native sigma schedule, and compiled forward pass; the host owns scheduling, CFG, RNG, batching, and cancellation.
/// </summary>
public interface IDenoiser : IDisposable
{
    /// <summary>Gets the model's prediction parameterization.</summary>
    PredictionType Prediction { get; }

    /// <summary>Computes the model's native descending sigma schedule for <paramref name="steps"/>.</summary>
    float[] ComputeNativeSigmas(int steps);

    /// <summary>Compiles (or fetches from cache) an executable denoiser plan for the requested shapes.</summary>
    ICompiledDenoiser Compile(LatentShape latentShape, ConditioningSet sampleConditioning);
}

/// <summary>Compiled executable denoiser instance bound to concrete tensor shapes (Guide P2-4).</summary>
public interface ICompiledDenoiser : IDisposable
{
    /// <summary>Evaluates one model forward pass <c>output = f(x, sigma, cond)</c> on device.</summary>
    void Predict(Tensor x, float sigma, ConditioningSet conditioning, Tensor output);
}

/// <summary>
/// Extensible sampler step contract registered in <see cref="SamplerRegistry"/> (Guide P2-4).
/// Operates uniformly on denoised <c>x0</c> predictions so every sampler works across Epsilon, V, and Flow models.
/// </summary>
public interface IX0SamplerStep
{
    /// <summary>Stable lowercase sampler identifier (e.g. <c>euler</c>, <c>ddim</c>).</summary>
    string Name { get; }

    /// <summary>Advances <paramref name="x"/> in-place from <paramref name="sigma"/> to <paramref name="sigmaNext"/> given <paramref name="x0"/>.</summary>
    void ApplyStep(Span<float> x, ReadOnlySpan<float> x0, float sigma, float sigmaNext);
}

/// <summary>Built-in deterministic first-order Euler/DDIM(eta=0) step operating on <c>x0</c>.</summary>
public sealed class EulerX0SamplerStep : IX0SamplerStep
{
    /// <inheritdoc />
    public string Name => "euler";

    /// <inheritdoc />
    public void ApplyStep(Span<float> x, ReadOnlySpan<float> x0, float sigma, float sigmaNext)
    {
        if (sigma <= 1e-8f)
        {
            x0.CopyTo(x);
            return;
        }
        float ratio = sigmaNext / sigma;
        float oneMinus = 1.0f - ratio;
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = ratio * x[i] + oneMinus * x0[i];
        }
    }
}

/// <summary>Extensible host sampler registry allowing plugins to register new samplers without modifying core (Guide P2-4).</summary>
public sealed class SamplerRegistry
{
    private readonly Dictionary<string, IX0SamplerStep> _samplers = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates a registry pre-populated with built-in deterministic samplers.</summary>
    public SamplerRegistry()
    {
        var euler = new EulerX0SamplerStep();
        Register(euler);
        // DDIM(eta=0) is algebraically identical to deterministic Euler in x0/sigma space (P0-5)
        _samplers["ddim"] = euler;
    }

    /// <summary>Registers a sampler algorithm by name.</summary>
    public void Register(IX0SamplerStep sampler)
    {
        ArgumentNullException.ThrowIfNull(sampler);
        ArgumentException.ThrowIfNullOrWhiteSpace(sampler.Name);
        _samplers[sampler.Name] = sampler;
    }

    /// <summary>Resolves a registered sampler or throws <see cref="NotSupportedException"/> for unknown names (P0-5).</summary>
    public IX0SamplerStep Resolve(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (_samplers.TryGetValue(name, out IX0SamplerStep? sampler)) return sampler;
        throw new NotSupportedException(
            $"Unknown sampler '{name}'. Registered samplers: [{string.Join(", ", _samplers.Keys.OrderBy(static k => k, StringComparer.OrdinalIgnoreCase))}].");
    }

    /// <summary>Gets all registered sampler names.</summary>
    public IReadOnlyCollection<string> RegisteredNames => _samplers.Keys;
}

/// <summary>
/// Self-registering node package contract allowing built-in and plugin node packs to register their factories
/// without hardcoding model-specific node tables in <c>MxEngine.Worker</c> (Guide P2-6).
/// </summary>
public interface INodePackageRegistrar
{
    /// <summary>Stable package identifier (e.g. <c>core</c>, <c>moss_image</c>).</summary>
    string PackageId { get; }

    /// <summary>Registers this package's node factories into <paramref name="registry"/>.</summary>
    void RegisterNodes(IDictionary<string, Func<NodeBase>> registry);
}
