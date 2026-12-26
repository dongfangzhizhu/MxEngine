namespace MxEngine.Nodes.Sdk;

/// <summary>Tensor element dtypes supported by <see cref="IGpuComputeService"/> (Audit D01, E04, E12).</summary>
public enum GpuDType
{
    /// <summary>32-bit IEEE floating point.</summary>
    F32 = 1,
    /// <summary>16-bit IEEE floating point.</summary>
    F16 = 2,
    /// <summary>16-bit brain floating point.</summary>
    Bf16 = 3,
    /// <summary>Signed 8-bit integer.</summary>
    I8 = 4,
    /// <summary>Unsigned 8-bit integer.</summary>
    U8 = 5,
    /// <summary>Signed 32-bit integer.</summary>
    I32 = 6,
    /// <summary>Signed 64-bit integer.</summary>
    I64 = 7,
    /// <summary>8-bit floating point E4M3 (FP8).</summary>
    Fp8E4M3 = 8,
    /// <summary>8-bit floating point E5M2 (FP8).</summary>
    Fp8E5M2 = 9,
    /// <summary>4-bit floating point E2M1 (FP4).</summary>
    Fp4E2M1 = 10,
    /// <summary>Block-scaled quantized tensor (e.g. GGUF Q4_K_M / SVDQ INT4).</summary>
    BlockQuant = 11,
}

/// <summary>Community GGUF &amp; NF4 quantization formats with native CUDA dequantization kernels (Audit F05, G02).</summary>
public enum GgufQuantType
{
    /// <summary>GGML Q4_0 (32 elements / 18 bytes).</summary>
    Q40 = 2,
    /// <summary>GGML Q8_0 (32 elements / 34 bytes).</summary>
    Q80 = 8,
    /// <summary>GGML Q2_K (256 elements / 84 bytes).</summary>
    Q2K = 10,
    /// <summary>GGML Q3_K (256 elements / 110 bytes).</summary>
    Q3K = 11,
    /// <summary>GGML Q4_K / Q4_K_M (256 elements / 144 bytes).</summary>
    Q4K = 12,
    /// <summary>GGML Q5_K / Q5_K_M (256 elements / 176 bytes).</summary>
    Q5K = 13,
    /// <summary>GGML Q6_K (256 elements / 210 bytes).</summary>
    Q6K = 14,
    /// <summary>BitsAndBytes NF4 (64 elements / 36 bytes: FP32 absmax + 32 packed nibble bytes).</summary>
    Nf4 = 100,
}

/// <summary>Physical GPU device descriptor exposed for multi-GPU / tensor-parallel plugins (Audit G05).</summary>
public sealed record GpuDeviceInfo(
    int DeviceIndex,
    string Name,
    int ComputeMajor,
    int ComputeMinor,
    ulong TotalVramBytes,
    ulong FreeVramBytes);

/// <summary>
/// Hardware capability snapshot for dynamic kernel dispatch and compiler selection (Audit A-11).
/// </summary>
public sealed record GpuDeviceCaps(
    int DeviceIndex,
    int ComputeMajor,
    int ComputeMinor,
    int SmCount,
    int MaxThreadsPerSm,
    int MaxSharedMemoryPerBlock,
    int MaxSharedMemoryPerSm,
    int L2CacheSize,
    uint CapabilityFlags,
    int MemoryClockKhz,
    int MemoryBusWidthBits,
    ulong MemoryBandwidthBytesPerSec,
    ulong TotalVramBytes,
    ulong FreeVramBytes)
{
    /// <summary>FP8 hardware support flag.</summary>
    public const uint CapFp8 = 1u << 0;
    /// <summary>BF16 hardware support flag.</summary>
    public const uint CapBf16 = 1u << 1;
    /// <summary>Tensor Core support flag.</summary>
    public const uint CapTensorCore = 1u << 2;
    /// <summary>Stream-ordered memory pool support flag.</summary>
    public const uint CapMemPool = 1u << 3;
    /// <summary>Unified virtual addressing flag.</summary>
    public const uint CapUva = 1u << 4;
    /// <summary>FP16 hardware support flag.</summary>
    public const uint CapFp16 = 1u << 5;
    /// <summary>CUDA IPC support flag.</summary>
    public const uint CapIpc = 1u << 6;
    /// <summary>TF32 hardware support flag.</summary>
    public const uint CapTf32 = 1u << 7;
    /// <summary>True when the device natively supports FP8 Tensor Core operations.</summary>
    public bool SupportsFp8 => (CapabilityFlags & CapFp8) != 0;
    /// <summary>True when the device natively supports BF16.</summary>
    public bool SupportsBf16 => (CapabilityFlags & CapBf16) != 0;
    /// <summary>True when the device provides Tensor Cores.</summary>
    public bool SupportsTensorCore => (CapabilityFlags & CapTensorCore) != 0;
    /// <summary>True when the device supports stream-ordered CUDA memory pools.</summary>
    public bool SupportsMemPool => (CapabilityFlags & CapMemPool) != 0;
    /// <summary>True when the device supports CUDA IPC.</summary>
    public bool SupportsIpc => (CapabilityFlags & CapIpc) != 0;
    /// <summary>True when the device supports TF32 Tensor Core math.</summary>
    public bool SupportsTf32 => (CapabilityFlags & CapTf32) != 0;
}

/// <summary>Optional capability-query contract implemented by the real CUDA service (Audit A-11).</summary>
public interface IGpuCapabilityQuery
{
    /// <summary>Queries detailed hardware capabilities for a physical device index.</summary>
    GpuDeviceCaps QueryDeviceCaps(int deviceIndex);
}

/// <summary>GPU memory pool selector matching the L0 3-pool allocator (AGENTS.md A-18).</summary>
public enum GpuMemoryPool
{
    /// <summary>Immutable model weights pool.</summary>
    Weight = 0,
    /// <summary>Plan activation arena pool.</summary>
    Activation = 1,
    /// <summary>Host-pinned H2D/D2H staging pool.</summary>
    PinnedStaging = 2,
}

/// <summary>Live VRAM accounting snapshot reported by <see cref="IGpuComputeService.GetVramStatus"/> (Audit E05).</summary>
public readonly record struct GpuVramStatus(
    ulong TotalBudgetBytes,
    ulong WeightPoolBytes,
    ulong ActivationPoolBytes,
    ulong PinnedPoolBytes,
    ulong AvailableBytes);

/// <summary>Metadata for a tensor stored inside an <see cref="IGpuWeightStore"/>.</summary>
public sealed record GpuTensorInfo(
    string Name,
    GpuDType DType,
    IReadOnlyList<long> Shape,
    ulong ByteLength);

/// <summary>
/// Safe, opaque handle to a GPU device buffer (or zero-copy sub-buffer view) managed by <see cref="IGpuComputeService"/>.
/// Exposes zero <c>IntPtr</c> or <c>unsafe</c> APIs to plugins (AGENTS.md A-03, C-10).
/// </summary>
public interface IGpuBuffer : IDisposable
{
    /// <summary>Gets the buffer size in bytes.</summary>
    ulong SizeBytes { get; }

    /// <summary>Gets the memory pool from which this buffer was allocated.</summary>
    GpuMemoryPool Pool { get; }
}

/// <summary>
/// Safe, immutable GPU resident weight store loaded from <c>.safetensors</c> or <c>.gguf</c> checkpoints
/// (AGENTS.md A-32, A-33, Audit D01, E12).
/// </summary>
public interface IGpuWeightStore : IDisposable
{
    /// <summary>Gets the deterministic model fingerprint.</summary>
    string Fingerprint { get; }

    /// <summary>Gets all tensor names loaded in this weight store.</summary>
    IReadOnlyCollection<string> TensorNames { get; }

    /// <summary>Returns whether a tensor with <paramref name="name"/> is present.</summary>
    bool HasWeight(string name);

    /// <summary>Returns a non-owning buffer view for tensor <paramref name="name"/>.</summary>
    IGpuBuffer GetWeight(string name);

    /// <summary>Returns shape, dtype, and byte length metadata for tensor <paramref name="name"/>.</summary>
    GpuTensorInfo GetTensorInfo(string name);
}

/// <summary>
/// Opaque, zero-host-block GPU stream synchronization event (<c>cudaEvent_t</c>, Audit J03).
/// Used to enforce strict cross-stream and cross-device ordering between compute streams and <see cref="IGpuCommGroup"/> streams.
/// </summary>
public interface IGpuEvent : IDisposable
{
    /// <summary>Gets the CUDA device ordinal where this event was created.</summary>
    int DeviceIndex { get; }
}

/// <summary>
/// Multi-GPU collective communication group (NCCL on Linux, CUDA Peer-to-Peer <c>cudaMemcpyPeerAsync</c> fallback; Audit H03, J03).
/// Enables real Pipeline Parallel, Tensor Parallel, and multi-GPU CFG parallel execution from SDK-only plugins.
/// </summary>
public interface IGpuCommGroup : IDisposable
{
    /// <summary>Gets the active collective backend (<c>nccl</c>, <c>cuda_p2p</c>, or <c>cuda_peer_staged</c>).</summary>
    string BackendName { get; }

    /// <summary>Gets the ordered CUDA device indices participating in this group.</summary>
    IReadOnlyList<int> DeviceIndices { get; }

    /// <summary>Asynchronously copies <paramref name="sizeBytes"/> from <paramref name="srcRank"/> to <paramref name="dstRank"/> via P2P DMA.</summary>
    void CopyPeerAsync(int dstRank, IGpuBuffer dstBuf, int srcRank, IGpuBuffer srcBuf, ulong sizeBytes);

    /// <summary>Performs in-place FP32 sum AllReduce across all participating rank buffers.</summary>
    void AllReduceF32(IReadOnlyList<IGpuBuffer> rankBuffers, long count);

    /// <summary>Records an event on <paramref name="rank"/>'s communication stream without blocking the host (Audit J03).</summary>
    void RecordEvent(int rank, IGpuEvent gpuEvent);

    /// <summary>Makes <paramref name="rank"/>'s communication stream wait on <paramref name="gpuEvent"/> without blocking the host (Audit J03).</summary>
    void WaitEvent(int rank, IGpuEvent gpuEvent);
}

/// <summary>
/// Layer-wise CPU↔GPU offloaded weight store (Audit G05, H03). Backed by zero-copy <c>mmap</c>
/// (zero .NET managed <c>byte[]</c> tensor copies, supports &gt;2 GB tensors) and dual-stream pinned
/// ring-buffer async prefetching with GPU-side stream events (zero host <c>ContextSync</c> stalls).
/// </summary>
public interface IGpuOffloadableWeightStore : IGpuWeightStore
{
    /// <summary>Gets total memory-mapped checkpoint bytes.</summary>
    ulong TotalHostBytes { get; }

    /// <summary>Gets currently GPU-staged VRAM bytes.</summary>
    ulong StagedVramBytes { get; }

    /// <summary>Asynchronously prefetches all tensors matching <paramref name="prefix"/> on <c>h2d_copy_stream</c> without blocking the host or compute stream (Audit H03).</summary>
    int PrefetchPrefixAsync(string prefix);

    /// <summary>Inserts a GPU-side event barrier so <c>compute_stream</c> waits for prefetched weights without host sync (Audit H03).</summary>
    void WaitPrefetchOnComputeStream();

    /// <summary>Stages all tensors whose names start with <paramref name="prefix"/> onto GPU VRAM (dual-stream prefetch + GPU wait, zero host sync).</summary>
    int StagePrefixToGpu(string prefix);

    /// <summary>Evicts all GPU-staged tensors whose names start with <paramref name="prefix"/> back to host-only storage.</summary>
    int EvictPrefix(string prefix);

    /// <summary>Evicts all currently staged GPU tensors.</summary>
    void EvictAll();
}

/// <summary>
/// Bounded true-LRU disposable resource cache provided by <c>MxEngine.Nodes.Sdk</c> so plugins can cache
/// compiled shape-bucketed CUDA Graphs and LoRA overlays without VRAM leaks or pseudo-FIFO thrashing (Audit G04, G05).
/// </summary>
public sealed class BoundedLruGpuCache<TKey, TValue> : IDisposable
    where TKey : notnull
    where TValue : IDisposable
{
    private readonly int _capacity;
    private readonly Dictionary<TKey, LinkedListNode<(TKey Key, TValue Value)>> _map = new();
    private readonly LinkedList<(TKey Key, TValue Value)> _lru = new();
    private readonly object _lock = new();
    private bool _disposed;

    /// <summary>Creates a bounded LRU cache holding at most <paramref name="capacity"/> live GPU resources.</summary>
    public BoundedLruGpuCache(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(capacity, 1);
        _capacity = capacity;
    }

    /// <summary>Gets the current number of cached items.</summary>
    public int Count { get { lock (_lock) return _map.Count; } }

    /// <summary>Gets the maximum cache capacity.</summary>
    public int Capacity => _capacity;

    /// <summary>Gets an existing entry (promoting it to MRU) or creates one via <paramref name="factory"/>, evicting LRU if full.</summary>
    public TValue GetOrAdd(TKey key, Func<TKey, TValue> factory)
    {
        ArgumentNullException.ThrowIfNull(factory);
        TValue? evicted = default;
        TValue result;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_map.TryGetValue(key, out LinkedListNode<(TKey Key, TValue Value)>? node))
            {
                _lru.Remove(node);
                _lru.AddFirst(node);
                return node.Value.Value;
            }
            if (_map.Count >= _capacity && _lru.Last is { } tail)
            {
                _lru.RemoveLast();
                _map.Remove(tail.Value.Key);
                evicted = tail.Value.Value;
            }
        }
        evicted?.Dispose();

        TValue created = factory(key);
        TValue? duplicateEvict = default;
        lock (_lock)
        {
            if (_disposed)
            {
                created.Dispose();
                throw new ObjectDisposedException(nameof(BoundedLruGpuCache<TKey, TValue>));
            }
            if (_map.TryGetValue(key, out LinkedListNode<(TKey Key, TValue Value)>? raced))
            {
                duplicateEvict = created;
                result = raced.Value.Value;
            }
            else
            {
                if (_map.Count >= _capacity && _lru.Last is { } tail)
                {
                    _lru.RemoveLast();
                    _map.Remove(tail.Value.Key);
                    duplicateEvict = tail.Value.Value;
                }
                var newNode = new LinkedListNode<(TKey, TValue)>((key, created));
                _lru.AddFirst(newNode);
                _map[key] = newNode;
                result = created;
            }
        }
        duplicateEvict?.Dispose();
        return result;
    }

    /// <summary>Evicts and disposes all cached entries.</summary>
    public void Clear()
    {
        List<TValue> toDispose;
        lock (_lock)
        {
            toDispose = new List<TValue>(_lru.Count);
            foreach ((_, TValue val) in _lru) toDispose.Add(val);
            _lru.Clear();
            _map.Clear();
        }
        foreach (TValue val in toDispose) val.Dispose();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
        }
        Clear();
    }
}

/// <summary>
/// Safe, immutable GPU LoRA overlay handle (<c>WeightPatch</c>) exposed to plugins for zero-duplication
/// LoRA loading and Plan compile-time low-rank bypass fusion (AGENTS.md A-33, Audit E04).
/// </summary>
public interface IGpuWeightPatch : IDisposable
{
    /// <summary>Gets the deterministic patch + strength fingerprint.</summary>
    string Fingerprint { get; }

    /// <summary>Gets the configured LoRA strength multiplier.</summary>
    float Strength { get; }

    /// <summary>Gets the maximum LoRA rank across adapted layers.</summary>
    int MaxRank { get; }

    /// <summary>Gets the number of adapted linear layers.</summary>
    int LayerCount { get; }

    /// <summary>Gets all adapted base linear layer keys contained in this LoRA patch (Audit J02).</summary>
    IReadOnlyCollection<string> LayerKeys { get; }

    /// <summary>Returns whether this patch adapts <paramref name="baseLinearKey"/>.</summary>
    bool HasLayer(string baseLinearKey);
}

/// <summary>Compiled, CUDA-Graph-capable GPU execution Plan built through <see cref="IGpuPlanBuilder"/>.</summary>
public interface IGpuPlan : IDisposable
{
    /// <summary>Gets whether this compiled Plan uses CUDA Graph capture.</summary>
    bool UsingCudaGraph { get; }

    /// <summary>Gets the number of fused/dispatched GPU operations in this Plan.</summary>
    int OpCount { get; }

    /// <summary>Executes the compiled Plan on the active GPU stream (zero allocations on hot path, C-09).</summary>
    void Run();
}

/// <summary>
/// Safe, comprehensive Plan builder exposed to plugins via <see cref="IGpuComputeService.CreatePlanBuilder"/>
/// (Audit D01, D03, D04, E01, E04, E12). Covers DiT/Transformer, CNN/VAE, Audio/Video, Community Quantization
/// (GGUF Q4_K_M / SVDQ INT4 / W4A8 / INT8), LoRA bypass, KV-Cache, and verified PTX/CustomOp extensions.
/// </summary>
public interface IGpuPlanBuilder : IDisposable
{
    // --- Dense Linear & Normalization ---

    /// <summary>Appends a dense GEMM op (<c>C = alpha * op(A) @ op(B) + beta * C</c>).</summary>
    void AddGemm(
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
        int m, int n, int k,
        GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16,
        bool transA = false, bool transB = true,
        float alpha = 1.0f, float beta = 0.0f,
        int segmentId = 0);

    /// <summary>Appends an RMSNorm op (with optional AdaLN shift/scale modulation).</summary>
    void AddRmsNorm(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y,
        int rows, int hiddenDim, float eps = 1e-6f,
        IGpuBuffer? shift = null, IGpuBuffer? scale = null,
        int segmentId = 0);

    /// <summary>Appends a LayerNorm op (with optional weight/bias and AdaLN shift/scale modulation).</summary>
    void AddLayerNorm(
        IGpuBuffer x, IGpuBuffer y,
        int rows, int hiddenDim, float eps = 1e-6f,
        IGpuBuffer? weight = null, IGpuBuffer? bias = null,
        IGpuBuffer? shift = null, IGpuBuffer? scale = null,
        int segmentId = 0);

    // --- Activations, Elementwise & Tensor Transforms ---

    /// <summary>Appends an elementwise SiLU activation.</summary>
    void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16);

    /// <summary>Appends an elementwise GELU activation.</summary>
    void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends an elementwise hyperbolic tangent activation (e.g. Z-Image/FLUX AdaLN gates).</summary>
    void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a SwiGLU(gate, up) op.</summary>
    void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a GeGLU(a, b) op.</summary>
    void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a row-broadcast bias addition (<c>y[r, c] = x[r, c] + bias[c]</c>).</summary>
    void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0, GpuDType dtype = GpuDType.Bf16);

    /// <summary>Appends an elementwise residual add (<c>y = a + b</c>) supporting BF16 or FP32.</summary>
    void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16);

    /// <summary>Appends a gated residual add (<c>y = x + gate * residual</c>).</summary>
    void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0);

    /// <summary>Concatenates two contiguous BF16 sequence tensors along the token axis.</summary>
    void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0, GpuDType dtype = GpuDType.Bf16);

    /// <summary>Copies a strided BF16 submatrix slice (e.g. splitting fused QKV or gate_up projections).</summary>
    void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0);

    /// <summary>Splits a fused <c>[rows, 3 * hiddenDim]</c> BF16 QKV tensor into contiguous Q, K, and V buffers.</summary>
    void AddSplitQkv(IGpuBuffer qkv, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, int rows, int hiddenDim, int segmentId = 0);

    // --- General Tensor Primitives (typed ABI v2 families; Audit P1-2) ---

    /// <summary>Appends a tiled shared-memory 2D transpose op (<c>y[cols, rows] = x[rows, cols]^T</c>).</summary>
    void AddTranspose2d(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.Bf16, GpuDType? outDtype = null, int segmentId = 0);

    /// <summary>Appends a channel-broadcast add op (<c>y[c, hw] = x[c, hw] + bias[c]</c>).</summary>
    void AddBroadcastAddCh(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int channels, int hw, GpuDType dtype = GpuDType.F32, int segmentId = 0);

    /// <summary>Appends an in-graph dtype cast op over <paramref name="count"/> elements.</summary>
    void AddCast(IGpuBuffer src, IGpuBuffer dst, long count, GpuDType inDtype, GpuDType outDtype, int segmentId = 0);

    /// <summary>Appends a 2D broadcast elementwise binary op (<paramref name="opCode"/>: 0=add, 1=sub, 2=mul, 3=div; <paramref name="bcMode"/>: 0=same, 1=row, 2=col, 3=scalar).</summary>
    void AddElemBinaryBc(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rows, int cols, int opCode, int bcMode, GpuDType dtype = GpuDType.F32, int segmentId = 0);

    /// <summary>Appends a device-to-device byte copy op captured inside the CUDA Graph.</summary>
    void AddCopy(IGpuBuffer src, IGpuBuffer dst, ulong bytes, int segmentId = 0);

    /// <summary>Appends a row-wise softmax op over a <c>[rows, cols]</c> matrix.</summary>
    void AddSoftmax(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.F32, int segmentId = 0);

    /// <summary>Appends a general N-D permute op (rank 1..8).</summary>
    void AddPermute(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> perm, GpuDType inDtype, GpuDType outDtype, int segmentId = 0);

    /// <summary>Appends a general N-D strided slice op (rank 1..8).</summary>
    void AddSlice(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> outShape, ReadOnlySpan<int> starts, ReadOnlySpan<int> steps, GpuDType dtype, int segmentId = 0);

    /// <summary>Appends a general N-D broadcast elementwise binary op (rank 1..8; <paramref name="opCode"/>: 0=add, 1=sub, 2=mul, 3=div).</summary>
    void AddElemBinaryNd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rank, ReadOnlySpan<int> aShape, ReadOnlySpan<int> bShape, ReadOnlySpan<int> outShape, int opCode, GpuDType dtype = GpuDType.F32, int segmentId = 0);

    /// <summary>Appends an FP32 sinusoidal timestep embedding op.</summary>
    void AddSincosEmbedding(IGpuBuffer positionsF32, IGpuBuffer outF32, int count, int embeddingDim, bool flipSinToCos = true, int segmentId = 0);

    /// <summary>Appends a QuickGELU activation op (<c>x * sigmoid(1.702 * x)</c>; BF16 or F32 only).</summary>
    void AddQuickGelu(IGpuBuffer x, IGpuBuffer y, long count, GpuDType dtype = GpuDType.Bf16, int segmentId = 0);

    // --- Embeddings, RoPE, Attention & KV-Cache ---

    /// <summary>Appends a BF16 token embedding table lookup.</summary>
    void AddEmbedBf16(IGpuBuffer? tokenIdsI32, IGpuBuffer tableBf16, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int baseOffset = 0, int segmentId = 0);

    /// <summary>Appends an INT8 row-scaled token embedding lookup.</summary>
    void AddEmbedI8(IGpuBuffer tokenIdsI32, IGpuBuffer tableI8, IGpuBuffer rowScalesF32, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int segmentId = 0);

    /// <summary>Appends NeoX half-split rotary position embedding (1D/3D mRoPE).</summary>
    void AddRope(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0);

    /// <summary>Appends interleaved complex-pair rotary position embedding (FLUX / Z-Image 3D mRoPE).</summary>
    void AddRopeInterleaved(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0);

    /// <summary>Appends FlashAttention-2 BF16 Tensor Core self-attention SDPA.</summary>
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

    /// <summary>Appends a KV-cached GQA attention op for autoregressive LLM/music decoding (Audit E04).</summary>
    void AddGqaAttnCache(
        IGpuBuffer qAndGate, IGpuBuffer kIn, IGpuBuffer vIn,
        IGpuBuffer qNormW, IGpuBuffer kNormW,
        IGpuBuffer kCache, IGpuBuffer vCache, IGpuBuffer y,
        int seqLen, int startPos, int capacity, bool isCausal = true,
        IGpuBuffer? posBufI32 = null, int segmentId = 0);

    /// <summary>Appends a BF16 logits GEMV op for autoregressive LM head projection.</summary>
    void AddLogitsGemvBf16(IGpuBuffer xBf16, IGpuBuffer tableBf16, IGpuBuffer outBf16, int rows, int k, int segmentId = 0);

    /// <summary>Appends a shared-memory KV-tiled cross-attention op (GQA capable: <paramref name="numKvHeads"/> 0 or equal to <paramref name="numHeads"/> means MHA).</summary>
    void AddCrossAttn(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, float scale,
        IGpuBuffer? attnBias = null, int segmentId = 0);

    // --- 2D / 3D / 1D Convolutions, VAE & Audio Ops (Audit E04) ---

    /// <summary>Appends an NCHW FP32 GroupNorm (+ optional SiLU) op for CNN/VAE blocks.</summary>
    void AddGroupNorm(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer y,
        int c, int h, int w, int numGroups = 32, bool applySilu = false, float eps = 1e-6f, int segmentId = 0);

    /// <summary>Appends an NCHW TF32 Tensor Core 2D convolution op.</summary>
    void AddConv2d(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
        int cIn, int cOut, int h, int w, int kSize, int pad, int segmentId = 0);

    /// <summary>Appends an asymmetric-padded stride-2 3×3 2D convolution op for VAE encoders.</summary>
    void AddConv2dStride2(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
        int cIn, int cOut, int h, int w, int segmentId = 0, int pad = 0);

    /// <summary>Appends an NCHW 2× nearest-neighbor spatial upsample op.</summary>
    void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0);

    /// <summary>Appends a single-head spatial self-attention op for VAE mid-blocks.</summary>
    void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0);

    /// <summary>Appends a Wan 2.2 / Qwen-Image 2.1 residual VAE stage shortcut (mode 0 = AvgDown2D, mode 1 = DupUp2D).</summary>
    void AddVaeResShortcut(IGpuBuffer x, IGpuBuffer y, int mode, int cIn, int cOut, int hIn, int wIn, int factorS, int factorT, int segmentId = 0);

    /// <summary>Converts NCHW FP32 [-1, 1] VAE output to NHWC FP32 [0, 1] sRGB image.</summary>
    void AddNchwToNhwc(IGpuBuffer xNchw, IGpuBuffer yNhwc, int h, int w, int segmentId = 0);

    /// <summary>Converts NHWC FP32 [0, 1] sRGB image to NCHW FP32 [-1, 1] VAE input.</summary>
    void AddNhwcToNchw(IGpuBuffer xNhwc, IGpuBuffer yNchw, int h, int w, int segmentId = 0);

    /// <summary>Appends a general 1D convolution (+ optional GELU) for audio/video VAEs.</summary>
    void AddConv1d(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
        int cIn, int cOut, int length, int kSize, int stride = 1, int pad = 0, int dilation = 1,
        bool applyGelu = false, GpuDType dtype = GpuDType.Bf16, int segmentId = 0);

    /// <summary>Appends a cuBLASLt BF16 Tensor Core Causal 3D convolution for video VAEs.</summary>
    void AddConv3dCausal(
        IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
        int cIn, int cOut, int tLen, int h, int w, int kt, int kh, int kw, int padH = 1, int padW = 1, int segmentId = 0);

    /// <summary>Appends a BigVGAN/Oobleck periodic Snake activation for audio VAEs.</summary>
    void AddSnake(IGpuBuffer x, IGpuBuffer alpha, IGpuBuffer y, int channels, int length, int segmentId = 0);

    // --- Quantization & LoRA (Audit E04, E12) ---

    /// <summary>Appends an Int8-ConvRot W8A8 Tensor Core linear layer (<c>FWHT-256 + INT8 GEMM + Dequant</c>).</summary>
    void AddConvRotLinear(
        IGpuWeightStore weights, string prefix,
        IGpuBuffer x, IGpuBuffer y,
        IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32,
        int rows, int inDim, int outDim,
        int segmentId = 0, bool hasBias = true);

    /// <summary>Appends a GGUF <c>Q4_K_M</c> super-block dequantization op to BF16 (Audit E12).</summary>
    void AddDequantQ4KM(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, int segmentId = 0);

    /// <summary>Appends a community GGUF (<c>Q4_0</c>/<c>Q8_0</c>/<c>Q4_K</c>/<c>Q5_K</c>/<c>Q6_K</c>) dequantization op to BF16 (Audit F05).</summary>
    void AddDequantGguf(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, GgufQuantType quantType, int segmentId = 0);

    /// <summary>Appends a native OCP FP8 E4M3 or IEEE FP8 E5M2 to BF16 dequantization op (scaleMode: 0=none, 1=scalar, 2=per-row, 3=128x128 blockwise; Audit F02, G02).</summary>
    void AddDequantFp8(
        IGpuBuffer srcFp8, IGpuBuffer? scaleF32, IGpuBuffer outBf16,
        int rows, int cols, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, int segmentId = 0);

    /// <summary>Appends a native Ada/Hopper FP8 Tensor Core GEMM (<c>CUDA_R_8F_E4M3</c>/<c>E5M2</c> via cuBLASLt, zero BF16 weight dequant; Audit G02).</summary>
    void AddFp8Gemm(
        IGpuBuffer aFp8, IGpuBuffer bFp8, IGpuBuffer cOut,
        int m, int n, int k,
        GpuDType dtypeA = GpuDType.Fp8E4M3, GpuDType dtypeB = GpuDType.Fp8E4M3, GpuDType dtypeC = GpuDType.Bf16,
        IGpuBuffer? aScaleF32 = null, IGpuBuffer? bScaleF32 = null,
        float alpha = 1.0f, float beta = 0.0f, bool fastAccum = true, int segmentId = 0);

    /// <summary>Appends dynamic BF16→OCP FP8 E4M3FN per-tensor absmax quantization writing FP8 + device F32[1] scale (Audit G02).</summary>
    void AddQuantFp8(IGpuBuffer srcBf16, IGpuBuffer outFp8, IGpuBuffer outScaleF32, int rows, int cols, int segmentId = 0);

    /// <summary>Appends a fused register-level W8A16 FP8 GEMM (zero BF16 weight scratch, supports 128x128 blockwise FP8, all SM arches; Audit H04).</summary>
    void AddFusedW8A16Fp8Gemm(
        IGpuBuffer aBf16, IGpuBuffer bFp8, IGpuBuffer? bScaleF32, IGpuBuffer cBf16,
        int m, int n, int k,
        GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, float alpha = 1.0f, float beta = 0.0f, int segmentId = 0);

    /// <summary>Appends a fused register-level W4A16 AWQ (<paramref name="format"/>=0) or GPTQ (<paramref name="format"/>=1) INT4 GEMM (zero BF16 scratch; Audit H04).</summary>
    void AddW4A16Gemm(
        IGpuBuffer aBf16, IGpuBuffer qweightU32, IGpuBuffer scalesBf16, IGpuBuffer? qzerosU32, IGpuBuffer cBf16,
        int m, int n, int k, int groupSize = 128, int format = 0, int segmentId = 0);

    /// <summary>Appends an SVDQuant INT4 group-scaled dequantization op to BF16 (Audit E12).</summary>
    void AddSvdqInt4DequantBf16(
        IGpuBuffer qweightI8, IGpuBuffer wscalesBf16, IGpuBuffer? smoothFactorBf16, IGpuBuffer outBf16,
        int rows, int cols, int groupSize = 64, int segmentId = 0);

    /// <summary>Appends a per-row INT8 dequantization op to BF16/F32.</summary>
    void AddDequantI8(IGpuBuffer weightI8, IGpuBuffer rowScalesF32, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0);

    /// <summary>Appends a GPTQ/asymmetric W4A8 codebook dequantization op to BF16/F32 (Audit E12).</summary>
    void AddDequantW4A8(
        IGpuBuffer weightPackedU8, IGpuBuffer codebookF32, IGpuBuffer sChannelF32, IGpuBuffer sRelFp8, IGpuBuffer outBuf,
        int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0);

    /// <summary>
    /// Appends a low-rank LoRA bypass (<c>y += scale * (x @ down^T) @ up^T</c>) if <paramref name="patch"/>
    /// adapts <paramref name="baseLinearKey"/> (AGENTS.md A-33, Audit E04).
    /// </summary>
    void AddLoraLinearBypass(
        IGpuWeightPatch patch, string baseLinearKey,
        IGpuBuffer xBf16, IGpuBuffer yBf16, IGpuBuffer loraMidBf16,
        int rows, int segmentId = 0);

    // --- Permission-Scoped Native & PTX Extensions (Audit D03, D04, E01) ---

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
/// <see cref="ModelFamilyLoadContext.GpuCompute"/> (Audit D01, E01, E04, E05, E12).
/// Scoped per plugin so untrusted plugins CANNOT load arbitrary native libraries or unsigned PTX bytes at runtime.
/// </summary>
public interface IGpuComputeService
{
    /// <summary>Queries real-time VRAM budget and pool occupancy (Audit E05).</summary>
    GpuVramStatus GetVramStatus();

    /// <summary>
    /// Requests at least <paramref name="requiredBytes"/> of free VRAM headroom by evicting idle host LRU model caches
    /// before a plugin allocates a large checkpoint (Audit E05). Returns post-eviction available bytes.
    /// </summary>
    ulong RequestVramHeadroom(ulong requiredBytes);

    /// <summary>Allocates a GPU buffer from the specified memory pool under the host's WDDM-safe VRAM budget.</summary>
    IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes);

    /// <summary>Creates a zero-copy sub-buffer view at <paramref name="offsetBytes"/> within <paramref name="parent"/>.</summary>
    IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes);

    /// <summary>Copies host data asynchronously into a GPU buffer.</summary>
    void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged;

    /// <summary>Copies GPU data into host memory and synchronizes the stream.</summary>
    void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged;

    /// <summary>Copies data asynchronously between two GPU buffers on the active compute stream.</summary>
    void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes);

    /// <summary>Synchronizes the active GPU compute stream.</summary>
    void Sync();

    /// <summary>Creates an unrecorded reusable GPU stream synchronization event (<c>cudaEvent_t</c>, Audit P0-3, J03).</summary>
    IGpuEvent CreateEvent() => throw new NotSupportedException("GPU stream events are not supported by this compute host.");

    /// <summary>Records an existing <paramref name="gpuEvent"/> on this compute service's active stream without allocating a new event (Audit P0-3).</summary>
    void RecordEvent(IGpuEvent gpuEvent) => throw new NotSupportedException("GPU stream events are not supported by this compute host.");

    /// <summary>Creates and records a zero-host-block GPU event on this compute service's active stream (Audit J03).</summary>
    IGpuEvent RecordEvent()
    {
        IGpuEvent ev = CreateEvent();
        try
        {
            RecordEvent(ev);
            return ev;
        }
        catch
        {
            ev.Dispose();
            throw;
        }
    }

    /// <summary>Makes this compute service's active stream wait on <paramref name="gpuEvent"/> without blocking the host (Audit J03).</summary>
    void WaitEvent(IGpuEvent gpuEvent) => throw new NotSupportedException("GPU stream events are not supported by this compute host.");

    /// <summary>Loads a <c>.safetensors</c> checkpoint directly into GPU weight memory.</summary>
    IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null);

    /// <summary>Loads a community <c>.gguf</c> v2/v3 checkpoint directly into GPU weight memory (Audit E12).</summary>
    IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null);

    /// <summary>Loads an immutable LoRA <c>.safetensors</c> overlay without mutating base weights (AGENTS.md A-33, Audit E04).</summary>
    IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f);

    /// <summary>Loads a pure-.NET HuggingFace <c>tokenizer.json</c> or BPE tokenizer directory (Audit E04).</summary>
    ITokenizerService LoadTokenizer(string pathOrDir);

    /// <summary>Creates a new <see cref="IGpuPlanBuilder"/> bound to the active GPU context and plugin permission scope.</summary>
    IGpuPlanBuilder CreatePlanBuilder();

    /// <summary>Converts FP32 device latent values to BF16 on GPU.</summary>
    void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count);

    /// <summary>Executes a fused CFG + Euler step directly on GPU FP32 latent state.</summary>
    void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count);

    /// <summary>Scales a BF16 device tensor on GPU (zero host round-trips).</summary>
    void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count);

    /// <summary>Zero-fills a GPU device buffer asynchronously with zero host allocation (Audit G04).</summary>
    void ZeroBuffer(IGpuBuffer dst, ulong sizeBytes);

    /// <summary>Computes deterministic FP32 linear combination <c>dst = wa*a + wb*b + wc*c</c> on GPU for general ODE/SDE samplers (Audit G05).</summary>
    void SamplerLinearCombineF32(
        IGpuBuffer dstF32, IGpuBuffer aF32, float wa,
        IGpuBuffer? bF32, float wb, IGpuBuffer? cF32, float wc, long count);

    /// <summary>Gets the active CUDA device ordinal bound to this compute service (Audit G05).</summary>
    int DeviceIndex => 0;

    /// <summary>Enumerates all visible physical CUDA devices for multi-GPU / tensor-parallel plugins (Audit G05).</summary>
    IReadOnlyList<GpuDeviceInfo> GetAvailableDevices() => [];

    /// <summary>Creates a scoped <see cref="IGpuComputeService"/> targeting physical GPU <paramref name="deviceIndex"/> (Audit G05).</summary>
    IGpuComputeService CreateForDevice(int deviceIndex) =>
        deviceIndex == DeviceIndex ? this : throw new NotSupportedException($"Multi-GPU device {deviceIndex} is not available in this host.");

    /// <summary>Loads a SafeTensors checkpoint via zero-copy <c>mmap</c> with dual-stream async layer-wise GPU VRAM staging/eviction (Audit G05, H03).</summary>
    IGpuOffloadableWeightStore LoadSafeTensorsOffloaded(string filePath, Func<string, bool>? tensorFilter = null) =>
        throw new NotSupportedException("Layer-wise CPU offload is not supported by this compute host.");

    /// <summary>Creates a Multi-GPU collective communication group (NCCL / CUDA P2P) across <paramref name="deviceIndices"/> (Audit H03).</summary>
    IGpuCommGroup CreateCommGroup(IReadOnlyList<int> deviceIndices) =>
        throw new NotSupportedException("Multi-GPU collective communication is not supported by this compute host.");

    /// <summary>Exports a 64-byte CUDA IPC handle for zero-copy cross-process GPU sharing (Audit H02).</summary>
    byte[] ExportIpcHandle(IGpuBuffer buffer) =>
        throw new NotSupportedException("CUDA IPC handle export is not supported by this compute host.");

    /// <summary>Imports a 64-byte CUDA IPC handle as a GPU buffer view in this context (Audit H02).</summary>
    IGpuBuffer ImportIpcHandle(ReadOnlySpan<byte> handle64, ulong sizeBytes) =>
        throw new NotSupportedException("CUDA IPC handle import is not supported by this compute host.");

    /// <summary>
    /// Loads a commercial encrypted <c>.mxenc</c> (<c>MXENC001</c>) weight container straight into GPU VRAM via audited
    /// OS AEAD decryption (Windows CNG AES-256-GCM / OpenSSL 3) with instant plaintext wipe (Audit I03).
    /// </summary>
    IGpuWeightStore LoadEncryptedSafeTensors(string filePath, ReadOnlySpan<byte> key32, Func<string, bool>? tensorFilter = null) =>
        throw new NotSupportedException("Encrypted commercial weight container loading is not supported by this compute host.");

    /// <summary>
    /// Decrypts an authenticated AEAD commercial weight payload (<paramref name="algorithm"/>: 0=AES-256-GCM via Windows CNG/OpenSSL 3,
    /// 1=ChaCha20-Poly1305 via OpenSSL 3) inside native non-pageable memory straight to VRAM and immediately wipes plaintext (Audit H08, I03).
    /// </summary>
    void UploadEncryptedWeightAead(
        IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16, int algorithm = 0) =>
        throw new NotSupportedException("Encrypted commercial weight streaming is not supported by this compute host.");

    /// <summary>
    /// Decrypts an authenticated ChaCha20-Poly1305 commercial weight payload via OS OpenSSL 3 directly into GPU VRAM
    /// and immediately wipes plaintext (Audit H08, I03).
    /// </summary>
    void UploadEncryptedWeightChaCha20(
        IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16) =>
        UploadEncryptedWeightAead(dst, ciphertext, key32, nonce12, tag16, algorithm: 1);
}

/// <summary>
/// Generic SDK contract for per-node plugin GPU compute permission scoping inside <c>GraphExecutor</c> (Audit F04).
/// Ensures each plugin's <see cref="NodeBase"/> receives its own granted <c>native.ptx</c>/<c>native.ops</c> scope
/// without leaking privileges to sibling plugins.
/// </summary>
public interface INodeGpuComputeScopeResolver
{
    /// <summary>Resolves the permission-scoped <see cref="IGpuComputeService"/> for the plugin owning <paramref name="nodeTypeId"/>.</summary>
    IGpuComputeService ResolveForNodeType(string nodeTypeId);
}

/// <summary>
/// Generic SDK contract for ControlNet / structural hint provider plugins operating purely via
/// <see cref="IGpuComputeService"/> (AGENTS.md A-02, A-03, Audit F01).
/// </summary>
public interface IControlNetHintProvider : IDisposable
{
    /// <summary>Gets the model patch file path.</summary>
    string PatchPath { get; }

    /// <summary>Computes scaled BF16 control hints for a diffusion step at noise level <paramref name="sigma"/>.</summary>
    ushort[] ComputeHints(
        LatentPayload controlLatent,
        int paddedSeqLen,
        float sigma,
        float strength);

    /// <summary>
    /// Computes scaled BF16 control hints directly into GPU buffer <paramref name="dstHintBf16"/>
    /// with ZERO D2H/H2D round-trips and ZERO per-step host stream sync (Audit G04, AGENTS.md C-09).
    /// </summary>
    void ComputeHintsOnDevice(
        IGpuComputeService gpu,
        LatentPayload controlLatent,
        IGpuBuffer dstHintBf16,
        int paddedSeqLen,
        float sigma,
        float strength)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        ushort[] hostHints = ComputeHints(controlLatent, paddedSeqLen, sigma, strength);
        gpu.CopyH2D<ushort>(dstHintBf16, hostHints);
    }
}
