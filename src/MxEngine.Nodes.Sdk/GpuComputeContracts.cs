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

/// <summary>Community GGUF quantization formats with native CUDA dequantization kernels (Audit F05).</summary>
public enum GgufQuantType
{
    /// <summary>GGML Q4_0 (32 elements / 18 bytes).</summary>
    Q40 = 2,
    /// <summary>GGML Q8_0 (32 elements / 34 bytes).</summary>
    Q80 = 8,
    /// <summary>GGML Q4_K / Q4_K_M (256 elements / 144 bytes).</summary>
    Q4K = 12,
    /// <summary>GGML Q5_K / Q5_K_M (256 elements / 176 bytes).</summary>
    Q5K = 13,
    /// <summary>GGML Q6_K (256 elements / 210 bytes).</summary>
    Q6K = 14,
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
    void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends an elementwise GELU activation.</summary>
    void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends an elementwise hyperbolic tangent activation (e.g. Z-Image/FLUX AdaLN gates).</summary>
    void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a SwiGLU(gate, up) op.</summary>
    void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a GeGLU(a, b) op.</summary>
    void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0);

    /// <summary>Appends a row-broadcast bias addition (<c>y[r, c] = x[r, c] + bias[c]</c>).</summary>
    void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0);

    /// <summary>Appends an elementwise residual add (<c>y = a + b</c>) supporting BF16 or FP32.</summary>
    void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16);

    /// <summary>Appends a gated residual add (<c>y = x + gate * residual</c>).</summary>
    void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0);

    /// <summary>Concatenates two contiguous BF16 sequence tensors along the token axis.</summary>
    void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0);

    /// <summary>Copies a strided BF16 submatrix slice (e.g. splitting fused QKV or gate_up projections).</summary>
    void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0);

    /// <summary>Splits a fused <c>[rows, 3 * hiddenDim]</c> BF16 QKV tensor into contiguous Q, K, and V buffers.</summary>
    void AddSplitQkv(IGpuBuffer qkv, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, int rows, int hiddenDim, int segmentId = 0);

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

    /// <summary>Appends a shared-memory KV-tiled multi-head cross-attention op.</summary>
    void AddCrossAttn(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
        int seqQ, int seqKv, int numHeads, int headDim, float scale,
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
        int cIn, int cOut, int h, int w, int segmentId = 0);

    /// <summary>Appends an NCHW 2× nearest-neighbor spatial upsample op.</summary>
    void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0);

    /// <summary>Appends a single-head spatial self-attention op for VAE mid-blocks.</summary>
    void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0);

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

    /// <summary>Appends a native OCP FP8 E4M3 or IEEE FP8 E5M2 to BF16 dequantization op with optional scalar/per-row FP32 scale (Audit F02).</summary>
    void AddDequantFp8(
        IGpuBuffer srcFp8, IGpuBuffer? scaleF32, IGpuBuffer outBf16,
        int rows, int cols, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, int segmentId = 0);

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
}
