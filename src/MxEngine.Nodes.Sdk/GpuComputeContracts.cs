namespace MxEngine.Nodes.Sdk;

/// <summary>GPU tensor data types exposed safely to third-party plugins (Audit D01, zero unsafe/IntPtr leakage).</summary>
public enum GpuDType
{
    /// <summary>32-bit IEEE floating point.</summary>
    F32 = 0,
    /// <summary>16-bit IEEE floating point.</summary>
    F16 = 1,
    /// <summary>16-bit Brain floating point.</summary>
    Bf16 = 2,
    /// <summary>Signed 8-bit integer.</summary>
    I8 = 3,
    /// <summary>Unsigned 8-bit integer.</summary>
    U8 = 4,
    /// <summary>Signed 32-bit integer.</summary>
    I32 = 5,
    /// <summary>Signed 64-bit integer.</summary>
    I64 = 6,
}

/// <summary>GPU memory pool selector (AGENTS.md A-18, Audit D01).</summary>
public enum GpuMemoryPool
{
    /// <summary>Long-lived immutable model weights pool.</summary>
    Weight = 0,
    /// <summary>Transient activation &amp; Plan workspace pool.</summary>
    Activation = 1,
    /// <summary>Host-pinned H2D/D2H staging pool.</summary>
    PinnedStaging = 2,
}

/// <summary>Immutable tensor metadata returned by <see cref="IGpuWeightStore"/>.</summary>
public sealed record GpuTensorInfo(string Name, GpuDType DType, IReadOnlyList<long> Shape, ulong SizeBytes);

/// <summary>
/// Safe, opaque handle to a GPU memory allocation or zero-copy sub-buffer view owned by the host runtime
/// (Audit D01, AGENTS.md C-10: plugins never touch raw pointers or <c>unsafe</c> code).
/// </summary>
public interface IGpuBuffer : IDisposable
{
    /// <summary>Gets the buffer size in bytes.</summary>
    ulong SizeBytes { get; }

    /// <summary>Gets the memory pool this buffer belongs to.</summary>
    GpuMemoryPool Pool { get; }

    /// <summary>Creates a zero-copy sub-buffer view within this allocation.</summary>
    IGpuBuffer Slice(ulong offsetBytes, ulong lengthBytes);
}

/// <summary>
/// Immutable resident GPU weight store loaded from a <c>.safetensors</c> checkpoint (Audit D01, AGENTS.md A-32/A-33).
/// Allows third-party plugins to load and execute new model architectures without referencing <c>MxEngine.Runtime</c>.
/// </summary>
public interface IGpuWeightStore : IDisposable
{
    /// <summary>Gets the stable checkpoint fingerprint.</summary>
    string Fingerprint { get; }

    /// <summary>Gets all loaded tensor names.</summary>
    IReadOnlyCollection<string> TensorNames { get; }

    /// <summary>Returns whether a tensor with <paramref name="name"/> is loaded.</summary>
    bool HasWeight(string name);

    /// <summary>Returns the read-only GPU buffer handle for <paramref name="name"/>.</summary>
    IGpuBuffer GetWeight(string name);

    /// <summary>Returns the shape and dtype metadata for <paramref name="name"/>.</summary>
    GpuTensorInfo GetTensorInfo(string name);
}

/// <summary>Compiled executable GPU operator Plan (with optional CUDA Graph capture, Audit D01, AGENTS.md A-24).</summary>
public interface IGpuPlan : IDisposable
{
    /// <summary>Gets whether the compiled Plan is backed by an instantiated CUDA Graph.</summary>
    bool UsingCudaGraph { get; }

    /// <summary>Gets the number of operators in this Plan.</summary>
    uint OpCount { get; }

    /// <summary>Launches the compiled Plan on the active GPU stream (zero allocations on hot path).</summary>
    void Run();
}

/// <summary>
/// Safe Plan builder allowing third-party plugins to compose GEMMs, Norms, Activations, RoPE, FlashAttention-2,
/// ConvRot INT8 linear layers, custom native C++/CUDA ops, and PTX kernels into a single CUDA Graph Plan
/// (Audit D01, D03, D04).
/// </summary>
public interface IGpuPlanBuilder : IDisposable
{
    /// <summary>Appends a cuBLASLt GEMM (<c>C = alpha * op(A) @ op(B) + beta * C</c>).</summary>
    void AddGemm(
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
        int m, int n, int k,
        GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16,
        bool transA = false, bool transB = true,
        float alpha = 1.0f, float beta = 0.0f,
        int segmentId = 0);

    /// <summary>Appends an RMSNorm op with optional AdaLN shift/scale modulation.</summary>
    void AddRmsNorm(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y,
        int rows, int hiddenDim, float eps = 1e-6f,
        IGpuBuffer? shift = null, IGpuBuffer? scale = null,
        int segmentId = 0);

    /// <summary>Appends a LayerNorm op with optional weight, bias, and AdaLN shift/scale modulation.</summary>
    void AddLayerNorm(
        IGpuBuffer x, IGpuBuffer y,
        int rows, int hiddenDim, float eps = 1e-6f,
        IGpuBuffer? weight = null, IGpuBuffer? bias = null,
        IGpuBuffer? shift = null, IGpuBuffer? scale = null,
        int segmentId = 0);

    /// <summary>Appends an elementwise BF16 SiLU activation.</summary>
    void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends an elementwise BF16 GELU activation.</summary>
    void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a row-broadcast bias add (<c>y[r, c] = x[r, c] + bias[c]</c>).</summary>
    void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0);

    /// <summary>Appends an elementwise residual add (<c>y = a + b</c>).</summary>
    void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a gated residual add (<c>y = x + gate * residual</c>).</summary>
    void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0);

    /// <summary>Appends a SwiGLU pair activation (<c>y = silu(gate) * up</c>).</summary>
    void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a NeoX half-split RoPE rotation op.</summary>
    void AddRope(IGpuBuffer x, IGpuBuffer ropeSinCosF32, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0);

    /// <summary>Appends a FlashAttention-2 SDPA op.</summary>
    void AddSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0);

    /// <summary>Appends a dynamically key-padding-masked FlashAttention-2 SDPA op (Audit D13).</summary>
    void AddSdpaMasked(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer? validSeqLenI32, IGpuBuffer y,
        int seqLen, int numHeads, int headDim, int segmentId = 0);

    /// <summary>Appends a grouped-query attention (GQA) SDPA op.</summary>
    void AddGqaSdpa(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
        int seqLen, int numQHeads, int numKvHeads, int headDim,
        bool isCausal = false, int segmentId = 0);

    /// <summary>Appends a shared-memory KV-tiled multi-head cross-attention op.</summary>
    void AddCrossAttn(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
        int seqQ, int seqKv, int numHeads, int headDim, float scale,
        IGpuBuffer? attnBias = null, int segmentId = 0);

    /// <summary>Appends an Int8-ConvRot W8A8 Tensor Core linear layer (<c>FWHT-256 + INT8 GEMM + Dequant</c>).</summary>
    void AddConvRotLinear(
        IGpuWeightStore weights, string prefix,
        IGpuBuffer x, IGpuBuffer y,
        IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32,
        int rows, int inDim, int outDim,
        int segmentId = 0, bool hasBias = true);

    /// <summary>Appends a custom native C++/CUDA op previously registered by a signed plugin declaring <c>nativeOpLibraries</c> + <c>native.ops</c> permission (Audit D03, E01).</summary>
    void AddCustomOp(
        string opName,
        IReadOnlyList<IGpuBuffer> buffers,
        ReadOnlySpan<byte> userData = default,
        int segmentId = 0);

    /// <summary>Appends a PTX kernel launch previously loaded from a signed plugin's <c>ptxModules</c> with <c>native.ptx</c> permission (Audit D04, E01).</summary>
    void AddPtxKernel(
        string moduleId,
        string kernelName,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemBytes,
        IReadOnlyList<IGpuBuffer> buffers,
        ReadOnlySpan<byte> scalarArgs = default,
        ReadOnlySpan<uint> scalarArgSizes = default,
        int segmentId = 0);

    /// <summary>Compiles the accumulated operators into an executable <see cref="IGpuPlan"/>.</summary>
    IGpuPlan Compile(bool enableCudaGraph = true);
}

/// <summary>
/// Trusted host-only native extension loader invoked exclusively by <c>PluginHost.LoadNativeExtensions</c>
/// AFTER whole-directory SHA-256, ECDSA/RSA signature, and permission allow-list validation pass (Audit E01).
/// Never registered in plugin DI or exposed through <see cref="IGpuComputeService"/>.
/// </summary>
public interface IHostNativeExtensionLoader
{
    /// <summary>Loads a verified plugin's native C++/CUDA op shared library (<c>.dll</c>/<c>.so</c>) into L0.</summary>
    void LoadNativeOpLibrary(string nativeLibraryPath);

    /// <summary>Loads a verified plugin's PTX module file into the active GPU context under <paramref name="moduleId"/>.</summary>
    void LoadPtxModule(string moduleId, string ptxFilePath);

    /// <summary>Loads verified PTX source bytes into the active GPU context under <paramref name="moduleId"/>.</summary>
    void LoadPtxModuleBytes(string moduleId, ReadOnlySpan<byte> ptxBytes);
}

/// <summary>
/// Host-provided GPU compute service exposed to plugins via <c>NodeExecutionContext</c> and
/// <see cref="ModelFamilyLoadContext.GpuCompute"/> (Audit D01, E01).
/// Scoped per plugin so untrusted plugins CANNOT load arbitrary native libraries or unsigned PTX bytes at runtime.
/// </summary>
public interface IGpuComputeService
{
    /// <summary>Allocates a GPU buffer from the specified memory pool under the host's WDDM-safe VRAM budget.</summary>
    IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes);

    /// <summary>Copies host data asynchronously into a GPU buffer.</summary>
    void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged;

    /// <summary>Copies GPU data into host memory and synchronizes the stream.</summary>
    void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged;

    /// <summary>Copies data asynchronously between two GPU buffers on the active compute stream.</summary>
    void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes);

    /// <summary>Synchronizes the active GPU compute stream.</summary>
    void Sync();

    /// <summary>Loads a <c>.safetensors</c> checkpoint directly into GPU weight memory.</summary>
    IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null);

    /// <summary>Creates a new <see cref="IGpuPlanBuilder"/> bound to the active GPU context and plugin permission scope.</summary>
    IGpuPlanBuilder CreatePlanBuilder();

    /// <summary>Converts FP32 device latent values to BF16 on GPU.</summary>
    void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count);

    /// <summary>Executes a fused CFG + Euler step directly on GPU FP32 latent state.</summary>
    void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count);

    /// <summary>Scales a BF16 device tensor on GPU (zero host round-trips).</summary>
    void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count);
}
