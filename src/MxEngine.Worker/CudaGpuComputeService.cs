using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Composition-root CUDA implementation of <see cref="IGpuComputeService"/> and <see cref="IHostNativeExtensionLoader"/>
/// bridging the safe public plugin SDK (<c>MxEngine.Nodes.Sdk</c>) to L0 (<c>mxengine_native</c>) with zero <c>unsafe</c>
/// or raw pointers exposed to plugins, per-plugin permission scoping, full operator coverage, community GGUF/LoRA/Tokenizer
/// support, and host LRU VRAM eviction coordination (Audit D01..D04, E01, E04, E05, E12).
/// </summary>
public sealed class CudaGpuComputeService : IGpuComputeService, IHostNativeExtensionLoader
{
    private readonly MxContextHandle _ctx;
    private readonly Func<ulong, ulong>? _headroomEvictor;

    /// <summary>Creates a GPU compute service bound to an active <see cref="MxContextHandle"/> and optional host LRU evictor.</summary>
    public CudaGpuComputeService(MxContextHandle ctx, Func<ulong, ulong>? headroomEvictor = null)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _headroomEvictor = headroomEvictor;
    }

    /// <summary>
    /// Creates a strictly sandboxed <see cref="IGpuComputeService"/> wrapper for a plugin (Audit E01).
    /// The returned wrapper does NOT implement <see cref="IHostNativeExtensionLoader"/> and enforces
    /// per-plugin <c>native.ptx</c>/<c>native.ops</c> permissions and signed PTX module allow-lists.
    /// </summary>
    public IGpuComputeService CreateScoped(
        string scopeId,
        IReadOnlySet<string>? grantedPermissions,
        IReadOnlySet<string>? allowedPtxModules) =>
        new ScopedPluginGpuComputeService(this, scopeId, grantedPermissions, allowedPtxModules);

    /// <inheritdoc />
    public GpuVramStatus GetVramStatus()
    {
        var stats = new MxMemStats
        {
            StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        Check(MxNativeMethods.ContextMemStats(_ctx, ref stats), "ContextMemStats");
        ulong used = stats.WeightCurrentBytes + stats.ActivationCurrentBytes;
        ulong avail = stats.VramBudgetBytes > used ? stats.VramBudgetBytes - used : 0UL;
        return new GpuVramStatus(
            stats.VramBudgetBytes,
            stats.WeightCurrentBytes,
            stats.ActivationCurrentBytes,
            stats.PinnedCurrentBytes,
            avail);
    }

    /// <inheritdoc />
    public ulong RequestVramHeadroom(ulong requiredBytes)
    {
        GpuVramStatus before = GetVramStatus();
        if (before.AvailableBytes >= requiredBytes) return before.AvailableBytes;
        if (_headroomEvictor is not null)
        {
            return _headroomEvictor(requiredBytes);
        }
        return GetVramStatus().AvailableBytes;
    }

    /// <inheritdoc />
    public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes)
    {
        ArgumentOutOfRangeException.ThrowIfZero(sizeBytes);
        MxMemPool nativePool = MapPool(pool);
        Check(MxNativeMethods.BufAlloc(_ctx, nativePool, sizeBytes, out IntPtr handle), $"BufAlloc({pool}, {sizeBytes})");
        return new CudaGpuBuffer(_ctx, handle, sizeBytes, pool, ownsHandle: true);
    }

    /// <inheritdoc />
    public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes)
    {
        CudaGpuBuffer p = Unwrap(parent);
        Check(MxNativeMethods.BufSlice(_ctx, p.NativeHandle, offsetBytes, sizeBytes, out IntPtr view), $"BufSlice({offsetBytes}, {sizeBytes})");
        return new CudaGpuBuffer(_ctx, view, sizeBytes, p.Pool, ownsHandle: true);
    }

    /// <inheritdoc />
    public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged
    {
        CudaGpuBuffer b = Unwrap(dst);
        Check(MxNativeMethods.CopySpanH2DAsync(_ctx, b.NativeHandle, src, dstOffsetBytes), "CopyH2D");
    }

    /// <inheritdoc />
    public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged
    {
        CudaGpuBuffer b = Unwrap(src);
        Check(MxNativeMethods.CopySpanD2HAsync(_ctx, dst, b.NativeHandle, srcOffsetBytes), "CopyD2H");
        Check(MxNativeMethods.ContextSync(_ctx), "ContextSync(CopyD2H)");
    }

    /// <inheritdoc />
    public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes)
    {
        CudaGpuBuffer d = Unwrap(dst);
        CudaGpuBuffer s = Unwrap(src);
        Check(MxNativeMethods.BufCopyD2DAsync(_ctx, d.NativeHandle, s.NativeHandle, sizeBytes), "CopyD2D");
    }

    /// <inheritdoc />
    public void Sync() => Check(MxNativeMethods.ContextSync(_ctx), "ContextSync");

    /// <inheritdoc />
    public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        ResidentWeightStore store = ResidentWeightStore.LoadFromSafeTensors(_ctx, filePath, tensorFilter: tensorFilter);
        return new CudaGpuWeightStore(_ctx, store);
    }

    /// <inheritdoc />
    public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        return CudaGgufWeightStore.LoadFromGguf(_ctx, filePath, tensorFilter);
    }

    /// <inheritdoc />
    public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(loraPath);
        WeightPatch patch = WeightPatch.LoadFromSafeTensors(_ctx, loraPath, strength);
        return new CudaGpuWeightPatch(patch);
    }

    /// <inheritdoc />
    public ITokenizerService LoadTokenizer(string pathOrDir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pathOrDir);
        if (File.Exists(pathOrDir) && pathOrDir.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            return new HuggingFaceTokenizerAdapter(HuggingFaceTokenizer.FromJsonFile(pathOrDir), Path.GetFileName(pathOrDir));
        }
        if (Directory.Exists(pathOrDir))
        {
            string hfPath = Path.Combine(pathOrDir, "tokenizer.json");
            if (File.Exists(hfPath))
            {
                return new HuggingFaceTokenizerAdapter(HuggingFaceTokenizer.FromJsonFile(hfPath), Path.GetFileName(pathOrDir));
            }
            return new BpeTokenizerAdapter(BpeTokenizer.LoadFromDirectory(pathOrDir), Path.GetFileName(pathOrDir));
        }
        throw new FileNotFoundException($"Tokenizer file or directory not found: '{pathOrDir}'.", pathOrDir);
    }

    /// <summary>Creates a new plan builder with optional plugin permission/PTX-module enforcement (Audit E01).</summary>
    internal IGpuPlanBuilder CreateScopedPlanBuilder(
        string scopeId,
        bool allowNativeOps,
        bool allowNativePtx,
        IReadOnlySet<string>? allowedPtxModules)
    {
        Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate");
        return new CudaGpuPlanBuilder(plan, scopeId, allowNativeOps, allowNativePtx, allowedPtxModules);
    }

    /// <inheritdoc />
    public IGpuPlanBuilder CreatePlanBuilder()
    {
        Check(MxNativeMethods.PlanCreate(_ctx, out MxPlanHandle plan), "PlanCreate");
        return new CudaGpuPlanBuilder(plan, scopeId: "host", allowNativeOps: true, allowNativePtx: true, allowedPtxModules: null);
    }

    /// <inheritdoc />
    public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) =>
        Check(MxNativeMethods.SamplerF32ToBf16(_ctx, Unwrap(srcF32).NativeHandle, Unwrap(dstBf16).NativeHandle, count), "SamplerF32ToBf16");

    /// <inheritdoc />
    public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
        Check(MxNativeMethods.SamplerEulerStep(
            _ctx,
            Unwrap(xF32).NativeHandle,
            Unwrap(vCondBf16).NativeHandle,
            vUncondBf16 is not null ? Unwrap(vUncondBf16).NativeHandle : IntPtr.Zero,
            cfgScale, dt, count), "SamplerEulerStep");

    /// <inheritdoc />
    public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) =>
        Check(MxNativeMethods.SamplerScaleBf16(_ctx, Unwrap(srcBf16).NativeHandle, Unwrap(dstBf16).NativeHandle, scale, count), "SamplerScaleBf16");

    /// <inheritdoc />
    void IHostNativeExtensionLoader.LoadNativeOpLibrary(string nativeLibraryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nativeLibraryPath);
        if (!File.Exists(nativeLibraryPath))
        {
            throw new FileNotFoundException($"Plugin native op library not found: '{nativeLibraryPath}'.", nativeLibraryPath);
        }
        Check(MxNativeMethods.LoadNativeOpLibrary(nativeLibraryPath), $"LoadNativeOpLibrary({Path.GetFileName(nativeLibraryPath)})");
    }

    /// <inheritdoc />
    void IHostNativeExtensionLoader.LoadPtxModule(string moduleId, string ptxFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(moduleId);
        ArgumentException.ThrowIfNullOrWhiteSpace(ptxFilePath);
        if (!File.Exists(ptxFilePath))
        {
            throw new FileNotFoundException($"PTX module file not found: '{ptxFilePath}'.", ptxFilePath);
        }
        byte[] bytes = File.ReadAllBytes(ptxFilePath);
        ((IHostNativeExtensionLoader)this).LoadPtxModuleBytes(moduleId, bytes);
    }

    /// <inheritdoc />
    void IHostNativeExtensionLoader.LoadPtxModuleBytes(string moduleId, ReadOnlySpan<byte> ptxBytes) =>
        Check(MxNativeMethods.PtxModuleLoad(_ctx, moduleId, ptxBytes), $"PtxModuleLoad({moduleId})");

    internal static CudaGpuBuffer Unwrap(IGpuBuffer buffer)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        if (buffer is not CudaGpuBuffer cb)
        {
            throw new ArgumentException($"Unsupported IGpuBuffer implementation: {buffer.GetType().Name}.", nameof(buffer));
        }
        cb.ThrowIfDisposed();
        return cb;
    }

    private static MxMemPool MapPool(GpuMemoryPool pool) => pool switch
    {
        GpuMemoryPool.Weight => MxMemPool.Weight,
        GpuMemoryPool.Activation => MxMemPool.Activation,
        GpuMemoryPool.PinnedStaging => MxMemPool.PinnedStaging,
        _ => throw new ArgumentOutOfRangeException(nameof(pool)),
    };

    internal static MxDType MapDType(GpuDType dt) => dt switch
    {
        GpuDType.F32 => MxDType.F32,
        GpuDType.F16 => MxDType.F16,
        GpuDType.Bf16 => MxDType.BF16,
        GpuDType.I8 => MxDType.I8,
        GpuDType.U8 => MxDType.U8,
        GpuDType.I32 => MxDType.I32,
        GpuDType.I64 => MxDType.I64,
        GpuDType.Fp8E4M3 => MxDType.Fp8E4M3,
        GpuDType.Fp8E5M2 => MxDType.Fp8E5M2,
        GpuDType.Fp4E2M1 => MxDType.Fp4E2M1,
        GpuDType.BlockQuant => MxDType.BlockQuant,
        _ => throw new ArgumentOutOfRangeException(nameof(dt)),
    };

    private static GpuDType MapDTypeBack(string stDtype) => stDtype.ToUpperInvariant() switch
    {
        "F32" => GpuDType.F32,
        "F16" => GpuDType.F16,
        "BF16" => GpuDType.Bf16,
        "I8" => GpuDType.I8,
        "U8" => GpuDType.U8,
        "I32" => GpuDType.I32,
        "I64" => GpuDType.I64,
        "F8_E4M3" => GpuDType.Fp8E4M3,
        "F8_E5M2" => GpuDType.Fp8E5M2,
        _ => GpuDType.Bf16,
    };

    private static GpuDType MapGgmlDType(GgmlType t) => t switch
    {
        GgmlType.F32 => GpuDType.F32,
        GgmlType.F16 => GpuDType.F16,
        GgmlType.BF16 => GpuDType.Bf16,
        _ => GpuDType.BlockQuant,
    };

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"CudaGpuComputeService.{op} failed: {status} ({MxNativeMethods.GetLastError()})");
        }
    }

    private sealed class ScopedPluginGpuComputeService : IGpuComputeService
    {
        private readonly CudaGpuComputeService _inner;
        private readonly string _scopeId;
        private readonly bool _allowNativeOps;
        private readonly bool _allowNativePtx;
        private readonly HashSet<string> _allowedPtxModules;

        public ScopedPluginGpuComputeService(
            CudaGpuComputeService inner,
            string scopeId,
            IReadOnlySet<string>? grantedPermissions,
            IReadOnlySet<string>? allowedPtxModules)
        {
            _inner = inner;
            _scopeId = string.IsNullOrWhiteSpace(scopeId) ? "plugin" : scopeId;
            _allowNativeOps = grantedPermissions is not null && grantedPermissions.Contains("native.ops");
            _allowNativePtx = grantedPermissions is not null && grantedPermissions.Contains("native.ptx");
            _allowedPtxModules = allowedPtxModules is not null
                ? new HashSet<string>(allowedPtxModules, StringComparer.Ordinal)
                : new HashSet<string>(StringComparer.Ordinal);
        }

        public GpuVramStatus GetVramStatus() => _inner.GetVramStatus();
        public ulong RequestVramHeadroom(ulong requiredBytes) => _inner.RequestVramHeadroom(requiredBytes);
        public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes) => _inner.Alloc(pool, sizeBytes);
        public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes) => _inner.Slice(parent, offsetBytes, sizeBytes);
        public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged => _inner.CopyH2D(dst, src, dstOffsetBytes);
        public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged => _inner.CopyD2H(dst, src, srcOffsetBytes);
        public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) => _inner.CopyD2D(dst, src, sizeBytes);
        public void Sync() => _inner.Sync();
        public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) => _inner.LoadSafeTensors(filePath, tensorFilter);
        public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null) => _inner.LoadGguf(filePath, tensorFilter);
        public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f) => _inner.LoadLoraPatch(loraPath, strength);
        public ITokenizerService LoadTokenizer(string pathOrDir) => _inner.LoadTokenizer(pathOrDir);
        public IGpuPlanBuilder CreatePlanBuilder() => _inner.CreateScopedPlanBuilder(_scopeId, _allowNativeOps, _allowNativePtx, _allowedPtxModules);
        public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) => _inner.SamplerF32ToBf16(srcF32, dstBf16, count);
        public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
            _inner.SamplerEulerStep(xF32, vCondBf16, vUncondBf16, cfgScale, dt, count);
        public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) => _inner.SamplerScaleBf16(srcBf16, dstBf16, scale, count);
    }

    internal sealed class CudaGpuBuffer : IGpuBuffer
    {
        private readonly MxContextHandle _ctx;
        private readonly bool _ownsHandle;
        private bool _disposed;

        public CudaGpuBuffer(MxContextHandle ctx, IntPtr nativeHandle, ulong sizeBytes, GpuMemoryPool pool, bool ownsHandle)
        {
            _ctx = ctx;
            NativeHandle = nativeHandle;
            SizeBytes = sizeBytes;
            Pool = pool;
            _ownsHandle = ownsHandle;
        }

        internal IntPtr NativeHandle { get; }
        public ulong SizeBytes { get; }
        public GpuMemoryPool Pool { get; }

        public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_ownsHandle && NativeHandle != IntPtr.Zero)
            {
                _ = MxNativeMethods.BufFree(_ctx, NativeHandle);
            }
        }
    }

    private sealed class CudaGpuWeightStore : IGpuWeightStore
    {
        private readonly MxContextHandle _ctx;
        private readonly ResidentWeightStore _inner;
        private readonly Dictionary<string, CudaGpuBuffer> _views = new(StringComparer.Ordinal);
        private bool _disposed;

        public CudaGpuWeightStore(MxContextHandle ctx, ResidentWeightStore inner)
        {
            _ctx = ctx;
            _inner = inner;
        }

        internal ResidentWeightStore Inner => _inner;
        public string Fingerprint => _inner.ModelFingerprint;
        public IReadOnlyCollection<string> TensorNames => _inner.Header.Tensors.Keys.ToList();
        public bool HasWeight(string name) => _inner.HasWeight(name);

        public IGpuBuffer GetWeight(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_views.TryGetValue(name, out CudaGpuBuffer? existing)) return existing;
            IntPtr ptr = _inner.GetRequiredWeight(name);
            SafeTensorEntry entry = _inner.Header.Tensors[name];
            var view = new CudaGpuBuffer(_ctx, ptr, (ulong)entry.ByteLength, GpuMemoryPool.Weight, ownsHandle: false);
            _views[name] = view;
            return view;
        }

        public GpuTensorInfo GetTensorInfo(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            SafeTensorEntry entry = _inner.Header.Tensors[name];
            return new GpuTensorInfo(name, MapDTypeBack(entry.DType), entry.Shape, (ulong)entry.ByteLength);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _views.Clear();
            _inner.Dispose();
        }
    }

    private sealed class CudaGgufWeightStore : IGpuWeightStore
    {
        private readonly MxContextHandle _ctx;
        private readonly Dictionary<string, (CudaGpuBuffer Buf, GpuTensorInfo Info)> _tensors;
        private bool _disposed;

        public string Fingerprint { get; }
        public IReadOnlyCollection<string> TensorNames => _tensors.Keys;

        private CudaGgufWeightStore(MxContextHandle ctx, string fingerprint, Dictionary<string, (CudaGpuBuffer, GpuTensorInfo)> tensors)
        {
            _ctx = ctx;
            Fingerprint = fingerprint;
            _tensors = tensors;
        }

        public static CudaGgufWeightStore LoadFromGguf(MxContextHandle ctx, string filePath, Func<string, bool>? tensorFilter)
        {
            GgufHeader header = GgufReader.ReadHeader(filePath);
            var loaded = new Dictionary<string, (CudaGpuBuffer, GpuTensorInfo)>(StringComparer.Ordinal);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            sha.AppendData(Encoding.UTF8.GetBytes($"gguf:{Path.GetFileName(filePath)}:v{header.Version};"));

            try
            {
                using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.SequentialScan);
                byte[] chunk = new byte[4 * 1024 * 1024];

                foreach (GgufTensorEntry entry in header.Tensors.Values.OrderBy(static e => e.Name, StringComparer.Ordinal))
                {
                    if (tensorFilter is not null && !tensorFilter(entry.Name)) continue;
                    ulong byteLen = (ulong)Math.Max(1L, entry.ByteLength);
                    Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, byteLen, out IntPtr devBuf), $"GgufAlloc({entry.Name})");
                    var gpuBuf = new CudaGpuBuffer(ctx, devBuf, byteLen, GpuMemoryPool.Weight, ownsHandle: true);
                    long[] shape = Array.ConvertAll(entry.Dimensions, static d => checked((long)d));
                    var info = new GpuTensorInfo(entry.Name, MapGgmlDType(entry.Type), shape, byteLen);
                    loaded[entry.Name] = (gpuBuf, info);
                    sha.AppendData(Encoding.UTF8.GetBytes($"{entry.Name}:{entry.Type}:{string.Join(',', shape)};"));

                    fs.Seek(header.DataBaseOffset + (long)entry.OffsetBytes, SeekOrigin.Begin);
                    ulong remaining = (ulong)entry.ByteLength;
                    ulong dstOff = 0;
                    while (remaining > 0)
                    {
                        int toRead = (int)Math.Min((ulong)chunk.Length, remaining);
                        fs.ReadExactly(chunk.AsSpan(0, toRead));
                        Check(MxNativeMethods.CopySpanH2DAsync<byte>(ctx, devBuf, chunk.AsSpan(0, toRead), dstOff), $"GgufH2D({entry.Name})");
                        dstOff += (ulong)toRead;
                        remaining -= (ulong)toRead;
                    }
                }
                Check(MxNativeMethods.ContextSync(ctx), "GgufSync");
                return new CudaGgufWeightStore(ctx, Convert.ToHexString(sha.GetHashAndReset()), loaded);
            }
            catch
            {
                foreach ((CudaGpuBuffer b, _) in loaded.Values) b.Dispose();
                throw;
            }
        }

        public bool HasWeight(string name) => _tensors.ContainsKey(name);

        public IGpuBuffer GetWeight(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _tensors.TryGetValue(name, out (CudaGpuBuffer Buf, GpuTensorInfo Info) entry)
                ? entry.Buf
                : throw new KeyNotFoundException($"GGUF tensor '{name}' not found.");
        }

        public GpuTensorInfo GetTensorInfo(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _tensors.TryGetValue(name, out (CudaGpuBuffer Buf, GpuTensorInfo Info) entry)
                ? entry.Info
                : throw new KeyNotFoundException($"GGUF tensor '{name}' not found.");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach ((CudaGpuBuffer b, _) in _tensors.Values) b.Dispose();
            _tensors.Clear();
        }
    }

    private sealed class CudaGpuWeightPatch : IGpuWeightPatch
    {
        public CudaGpuWeightPatch(WeightPatch inner) => Inner = inner;
        internal WeightPatch Inner { get; }
        public string Fingerprint => Inner.PatchFingerprint;
        public float Strength => Inner.Strength;
        public int MaxRank => Inner.MaxRank;
        public int LayerCount => Inner.LayerCount;
        public bool HasLayer(string baseLinearKey) => Inner.TryGetLayer(baseLinearKey, out _);
        public void Dispose() => Inner.Dispose();
    }

    private sealed class HuggingFaceTokenizerAdapter(HuggingFaceTokenizer tok, string id) : ITokenizerService
    {
        public string Id => id;
        public int VocabularySize => tok.VocabularySize;
        public IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true)
        {
            int[] ids = tok.Encode(text);
            return maxLength > 0 && ids.Length > maxLength ? ids[..maxLength] : ids;
        }
        public string Decode(IReadOnlyList<int> tokenIds) => tok.Decode(tokenIds.ToArray());
    }

    private sealed class BpeTokenizerAdapter(BpeTokenizer tok, string id) : ITokenizerService
    {
        public string Id => id;
        public int VocabularySize => tok.VocabSize;
        public IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true) =>
            tok.Encode(text, maxLength > 0 ? maxLength : 4096);
        public string Decode(IReadOnlyList<int> tokenIds) => tok.Decode(tokenIds.ToArray());
    }

    private sealed class CudaGpuPlan : IGpuPlan
    {
        private readonly MxPlanHandle _plan;
        private bool _disposed;

        public CudaGpuPlan(MxPlanHandle plan, bool usingCudaGraph, int opCount)
        {
            _plan = plan;
            UsingCudaGraph = usingCudaGraph;
            OpCount = opCount;
        }

        public bool UsingCudaGraph { get; }
        public int OpCount { get; }

        public void Run()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Check(MxNativeMethods.PlanRun(_plan), "PlanRun");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _plan.Dispose();
        }
    }

    private sealed class CudaGpuPlanBuilder : IGpuPlanBuilder
    {
        private MxPlanHandle? _plan;
        private readonly string _scopeId;
        private readonly bool _allowNativeOps;
        private readonly bool _allowNativePtx;
        private readonly IReadOnlySet<string>? _allowedPtxModules;

        public CudaGpuPlanBuilder(
            MxPlanHandle plan,
            string scopeId,
            bool allowNativeOps,
            bool allowNativePtx,
            IReadOnlySet<string>? allowedPtxModules)
        {
            _plan = plan;
            _scopeId = scopeId;
            _allowNativeOps = allowNativeOps;
            _allowNativePtx = allowNativePtx;
            _allowedPtxModules = allowedPtxModules;
        }

        private MxPlanHandle Plan => _plan ?? throw new ObjectDisposedException(nameof(CudaGpuPlanBuilder));

        public void AddGemm(
            IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
            int m, int n, int k,
            GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16,
            bool transA = false, bool transB = true,
            float alpha = 1.0f, float beta = 0.0f,
            int segmentId = 0)
        {
            var desc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = m,
                N = n,
                K = k,
                DTypeA = MapDType(dtA),
                DTypeB = MapDType(dtB),
                DTypeC = MapDType(dtC),
                TransA = transA ? 1 : 0,
                TransB = transB ? 1 : 0,
                SegmentId = segmentId,
                Alpha = alpha,
                Beta = beta,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                C = Unwrap(c).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in desc), "PlanAddGemm");
        }

        public void AddRmsNorm(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y,
            int rows, int hiddenDim, float eps = 1e-6f,
            IGpuBuffer? shift = null, IGpuBuffer? scale = null,
            int segmentId = 0)
        {
            ConvRotPlanOps.AddRmsNorm(
                Plan,
                Unwrap(x).NativeHandle,
                Unwrap(weight).NativeHandle,
                Unwrap(y).NativeHandle,
                rows,
                hiddenDim,
                segmentId,
                eps,
                shift is not null ? Unwrap(shift).NativeHandle : IntPtr.Zero,
                scale is not null ? Unwrap(scale).NativeHandle : IntPtr.Zero);
        }

        public void AddLayerNorm(
            IGpuBuffer x, IGpuBuffer y,
            int rows, int hiddenDim, float eps = 1e-6f,
            IGpuBuffer? weight = null, IGpuBuffer? bias = null,
            IGpuBuffer? shift = null, IGpuBuffer? scale = null,
            int segmentId = 0)
        {
            ConvRotPlanOps.AddLayerNorm(
                Plan,
                Unwrap(x).NativeHandle,
                Unwrap(y).NativeHandle,
                rows,
                hiddenDim,
                segmentId,
                eps,
                weight is not null ? Unwrap(weight).NativeHandle : IntPtr.Zero,
                bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                shift is not null ? Unwrap(shift).NativeHandle : IntPtr.Zero,
                scale is not null ? Unwrap(scale).NativeHandle : IntPtr.Zero);
        }

        public void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddSilu(Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0)
        {
            var desc = new MxElemUnaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemUnaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = count,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGelu(Plan, in desc), "PlanAddGelu");
        }

        public void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddTanh(Plan, Unwrap(x).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddSwigluPair(Plan, Unwrap(gate).NativeHandle, Unwrap(up).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0)
        {
            var desc = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Count = count,
                SegmentId = segmentId,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGegluPair(Plan, in desc), "PlanAddGegluPair");
        }

        public void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0)
        {
            var desc = new MxAddBiasDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxAddBiasDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Bias = Unwrap(bias).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddAddBias(Plan, in desc), "PlanAddAddBias");
        }

        public void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16)
        {
            var desc = new MxElemBinaryDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxElemBinaryDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                Count = count,
                SegmentId = segmentId,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddAddResidual(Plan, in desc), "PlanAddAddResidual");
        }

        public void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0)
        {
            var desc = new MxResidualGateDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxResidualGateDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                HiddenDim = hiddenDim,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Residual = Unwrap(residual).NativeHandle,
                Gate = Unwrap(gate).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddResidualGate(Plan, in desc), "PlanAddResidualGate");
        }

        public void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0)
        {
            var desc = new MxConcatSeqDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConcatSeqDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SegmentId = segmentId,
                CountA = countA,
                CountB = countB,
                A = Unwrap(a).NativeHandle,
                B = Unwrap(b).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConcatSeq(Plan, in desc), "PlanAddConcatSeq");
        }

        public void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0)
        {
            var desc = new MxCopySubmatrixDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCopySubmatrixDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                Cols = cols,
                SrcStrideCols = srcStrideCols,
                SrcRowOffset = srcRowOffset,
                SrcColOffset = srcColOffset,
                SegmentId = segmentId,
                Src = Unwrap(src).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddCopySubmatrix(Plan, in desc), "PlanAddCopySubmatrix");
        }

        public void AddEmbedBf16(IGpuBuffer? tokenIdsI32, IGpuBuffer tableBf16, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int baseOffset = 0, int segmentId = 0)
        {
            var desc = new MxEmbedBf16Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxEmbedBf16Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                Dim = hiddenDim,
                VocabSize = vocabSize,
                Base = baseOffset,
                SegmentId = segmentId,
                Ids = tokenIdsI32 is not null ? Unwrap(tokenIdsI32).NativeHandle : IntPtr.Zero,
                Table = Unwrap(tableBf16).NativeHandle,
                Out = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddEmbedBf16(Plan, in desc), "PlanAddEmbedBf16");
        }

        public void AddEmbedI8(IGpuBuffer tokenIdsI32, IGpuBuffer tableI8, IGpuBuffer rowScalesF32, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int segmentId = 0)
        {
            var desc = new MxEmbedI8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxEmbedI8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                HiddenDim = hiddenDim,
                VocabSize = vocabSize,
                SegmentId = segmentId,
                TokenIds = Unwrap(tokenIdsI32).NativeHandle,
                WeightI8 = Unwrap(tableI8).NativeHandle,
                WeightScale = Unwrap(rowScalesF32).NativeHandle,
                Out = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddEmbedI8(Plan, in desc), "PlanAddEmbedI8");
        }

        public void AddRope(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddRope(Plan, Unwrap(x).NativeHandle, Unwrap(cosSinTable).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddRopeInterleaved(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddRopeInterleaved(Plan, Unwrap(x).NativeHandle, Unwrap(cosSinTable).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddFlashSdpa(Plan, Unwrap(q).NativeHandle, Unwrap(k).NativeHandle, Unwrap(v).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

        public void AddSdpaMasked(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer? validSeqLenI32, IGpuBuffer y,
            int seqLen, int numHeads, int headDim, int segmentId = 0)
        {
            var desc = new MxSdpaMaskedDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSdpaMaskedDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqLen = seqLen,
                NumHeads = numHeads,
                HeadDim = headDim,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                ValidSeqLenI32 = validSeqLenI32 is not null ? Unwrap(validSeqLenI32).NativeHandle : IntPtr.Zero,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSdpaMasked(Plan, in desc), "PlanAddSdpaMasked");
        }

        public void AddGqaSdpa(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
            int seqLen, int numQHeads, int numKvHeads, int headDim,
            bool isCausal = false, int segmentId = 0)
        {
            var desc = new MxGqaSdpaDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGqaSdpaDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqLen = seqLen,
                NumQHeads = numQHeads,
                NumKvHeads = numKvHeads,
                HeadDim = headDim,
                IsCausal = isCausal ? 1 : 0,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGqaSdpa(Plan, in desc), "PlanAddGqaSdpa");
        }

        public void AddGqaAttnCache(
            IGpuBuffer qAndGate, IGpuBuffer kIn, IGpuBuffer vIn,
            IGpuBuffer qNormW, IGpuBuffer kNormW,
            IGpuBuffer kCache, IGpuBuffer vCache, IGpuBuffer y,
            int seqLen, int startPos, int capacity, bool isCausal = true,
            IGpuBuffer? posBufI32 = null, int segmentId = 0)
        {
            var desc = new MxGqaAttnCacheDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGqaAttnCacheDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                SeqLen = seqLen,
                StartPos = startPos,
                Capacity = capacity,
                Causal = isCausal ? 1 : 0,
                SegmentId = segmentId,
                QAndGate = Unwrap(qAndGate).NativeHandle,
                KIn = Unwrap(kIn).NativeHandle,
                VIn = Unwrap(vIn).NativeHandle,
                QNormW = Unwrap(qNormW).NativeHandle,
                KNormW = Unwrap(kNormW).NativeHandle,
                KCache = Unwrap(kCache).NativeHandle,
                VCache = Unwrap(vCache).NativeHandle,
                Out = Unwrap(y).NativeHandle,
                PosBuf = posBufI32 is not null ? Unwrap(posBufI32).NativeHandle : IntPtr.Zero,
            };
            Check(MxNativeMethods.PlanAddGqaAttnCache(Plan, in desc), "PlanAddGqaAttnCache");
        }

        public void AddLogitsGemvBf16(IGpuBuffer xBf16, IGpuBuffer tableBf16, IGpuBuffer outBf16, int rows, int k, int segmentId = 0)
        {
            var desc = new MxLogitsGemvBf16Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxLogitsGemvBf16Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                K = k,
                SegmentId = segmentId,
                X = Unwrap(xBf16).NativeHandle,
                Table = Unwrap(tableBf16).NativeHandle,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddLogitsGemvBf16(Plan, in desc), "PlanAddLogitsGemvBf16");
        }

        public void AddCrossAttn(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y,
            int seqQ, int seqKv, int numHeads, int headDim, float scale,
            IGpuBuffer? attnBias = null, int segmentId = 0)
        {
            var desc = new MxCrossAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxCrossAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                SeqQ = seqQ,
                SeqKv = seqKv,
                NumHeads = numHeads,
                HeadDim = headDim,
                Scale = scale,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                AttnBias = attnBias is not null ? Unwrap(attnBias).NativeHandle : IntPtr.Zero,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddCrossAttn(Plan, in desc), "PlanAddCrossAttn");
        }

        public void AddGroupNorm(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer y,
            int c, int h, int w, int numGroups = 32, bool applySilu = false, float eps = 1e-6f, int segmentId = 0)
        {
            var desc = new MxGroupNormDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGroupNormDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                H = h,
                W = w,
                NumGroups = numGroups,
                ApplySilu = applySilu ? 1 : 0,
                SegmentId = segmentId,
                Eps = eps,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = Unwrap(bias).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGroupNorm(Plan, in desc), "PlanAddGroupNorm");
        }

        public void AddConv2d(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int h, int w, int kSize, int pad, int segmentId = 0)
        {
            var desc = new MxConv2dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                H = h,
                W = w,
                KSize = kSize,
                Pad = pad,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv2d(Plan, in desc), "PlanAddConv2d");
        }

        public void AddConv2dStride2(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int h, int w, int segmentId = 0)
        {
            var desc = new MxConv2dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv2dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                H = h,
                W = w,
                KSize = 3,
                Pad = 0,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv2dS2(Plan, in desc), "PlanAddConv2dS2");
        }

        public void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0)
        {
            var desc = new MxUpsample2xDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxUpsample2xDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                H = h,
                W = w,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddUpsample2x(Plan, in desc), "PlanAddUpsample2x");
        }

        public void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0)
        {
            var desc = new MxVaeAttnDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxVaeAttnDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                C = c,
                SpatialLen = spatialLen,
                SegmentId = segmentId,
                Q = Unwrap(q).NativeHandle,
                K = Unwrap(k).NativeHandle,
                V = Unwrap(v).NativeHandle,
                Out = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddVaeAttn(Plan, in desc), "PlanAddVaeAttn");
        }

        public void AddNchwToNhwc(IGpuBuffer xNchw, IGpuBuffer yNhwc, int h, int w, int segmentId = 0)
        {
            var desc = new MxNchwToNhwcDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h,
                W = w,
                SegmentId = segmentId,
                XNchw = Unwrap(xNchw).NativeHandle,
                YNhwc = Unwrap(yNhwc).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddNchwToNhwc(Plan, in desc), "PlanAddNchwToNhwc");
        }

        public void AddNhwcToNchw(IGpuBuffer xNhwc, IGpuBuffer yNchw, int h, int w, int segmentId = 0)
        {
            var desc = new MxNchwToNhwcDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxNchwToNhwcDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                H = h,
                W = w,
                SegmentId = segmentId,
                XNchw = Unwrap(xNhwc).NativeHandle,
                YNhwc = Unwrap(yNchw).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddNhwcToNchw(Plan, in desc), "PlanAddNhwcToNchw");
        }

        public void AddConv1d(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int length, int kSize, int stride = 1, int pad = 0, int dilation = 1,
            bool applyGelu = false, GpuDType dtype = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxConv1dDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv1dDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MapDType(dtype),
                CIn = cIn,
                COut = cOut,
                LIn = length,
                KSize = kSize,
                Stride = stride,
                Pad = pad,
                Dilation = dilation,
                ApplyGelu = applyGelu ? 1 : 0,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv1d(Plan, in desc), "PlanAddConv1d");
        }

        public void AddConv3dCausal(
            IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y,
            int cIn, int cOut, int tLen, int h, int w, int kt, int kh, int kw, int padH = 1, int padW = 1, int segmentId = 0)
        {
            var desc = new MxConv3dCausalDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxConv3dCausalDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                CIn = cIn,
                COut = cOut,
                TLen = tLen,
                H = h,
                W = w,
                Kt = kt,
                Kh = kh,
                Kw = kw,
                PadH = padH,
                PadW = padW,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Bias = bias is not null ? Unwrap(bias).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddConv3dCausal(Plan, in desc), "PlanAddConv3dCausal");
        }

        public void AddSnake(IGpuBuffer x, IGpuBuffer alpha, IGpuBuffer y, int channels, int length, int segmentId = 0)
        {
            var desc = new MxSnakeDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSnakeDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Channels = channels,
                Length = length,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Alpha = Unwrap(alpha).NativeHandle,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSnake(Plan, in desc), "PlanAddSnake");
        }

        public void AddConvRotLinear(
            IGpuWeightStore weights, string prefix,
            IGpuBuffer x, IGpuBuffer y,
            IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32,
            int rows, int inDim, int outDim,
            int segmentId = 0, bool hasBias = true)
        {
            if (weights is not CudaGpuWeightStore ws)
            {
                throw new ArgumentException($"ConvRot linear requires a SafeTensors IGpuWeightStore (got {weights.GetType().Name}).", nameof(weights));
            }
            ConvRotPlanOps.AddConvRotLinear(
                Plan, ws.Inner, prefix,
                Unwrap(x).NativeHandle, Unwrap(y).NativeHandle,
                Unwrap(actI8).NativeHandle, Unwrap(actScale).NativeHandle, Unwrap(gemmI32).NativeHandle,
                rows, inDim, outDim, segmentId, hasBias);
        }

        public void AddDequantQ4KM(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, int segmentId = 0)
        {
            var desc = new MxDequantQ4KMDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantQ4KMDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                NumBlocks = numBlocks,
                SegmentId = segmentId,
                Blocks = Unwrap(blocksU8).NativeHandle,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantQ4KM(Plan, in desc), "PlanAddDequantQ4KM");
        }

        public void AddSvdqInt4DequantBf16(
            IGpuBuffer qweightI8, IGpuBuffer wscalesBf16, IGpuBuffer? smoothFactorBf16, IGpuBuffer outBf16,
            int rows, int cols, int groupSize = 64, int segmentId = 0)
        {
            var desc = new MxSvdqInt4DequantDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxSvdqInt4DequantDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                Rows = rows,
                Cols = cols,
                GroupSize = groupSize,
                SegmentId = segmentId,
                QWeight = Unwrap(qweightI8).NativeHandle,
                WScales = Unwrap(wscalesBf16).NativeHandle,
                SmoothFactor = smoothFactorBf16 is not null ? Unwrap(smoothFactorBf16).NativeHandle : IntPtr.Zero,
                Out = Unwrap(outBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddSvdqInt4DequantBf16(Plan, in desc), "PlanAddSvdqInt4DequantBf16");
        }

        public void AddDequantI8(IGpuBuffer weightI8, IGpuBuffer rowScalesF32, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxDequantI8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantI8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                OutDType = MapDType(outDType),
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                WeightI8 = Unwrap(weightI8).NativeHandle,
                WeightScale = Unwrap(rowScalesF32).NativeHandle,
                Out = Unwrap(outBuf).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantI8(Plan, in desc), "PlanAddDequantI8");
        }

        public void AddDequantW4A8(
            IGpuBuffer weightPackedU8, IGpuBuffer codebookF32, IGpuBuffer sChannelF32, IGpuBuffer sRelFp8, IGpuBuffer outBuf,
            int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0)
        {
            var desc = new MxDequantW4A8Desc
            {
                StructSize = (uint)Marshal.SizeOf<MxDequantW4A8Desc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                OutDType = MapDType(outDType),
                Rows = rows,
                Cols = cols,
                SegmentId = segmentId,
                WeightPacked = Unwrap(weightPackedU8).NativeHandle,
                Codebook = Unwrap(codebookF32).NativeHandle,
                SChannel = Unwrap(sChannelF32).NativeHandle,
                SRelFp8 = Unwrap(sRelFp8).NativeHandle,
                Out = Unwrap(outBuf).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddDequantW4A8(Plan, in desc), "PlanAddDequantW4A8");
        }

        public void AddLoraLinearBypass(
            IGpuWeightPatch patch, string baseLinearKey,
            IGpuBuffer xBf16, IGpuBuffer yBf16, IGpuBuffer loraMidBf16,
            int rows, int segmentId = 0)
        {
            if (patch is not CudaGpuWeightPatch wp)
            {
                throw new ArgumentException($"Unsupported IGpuWeightPatch implementation: {patch.GetType().Name}.", nameof(patch));
            }
            if (!wp.Inner.TryGetLayer(baseLinearKey, out LoraLayerEntry entry)) return;

            var downDesc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = rows,
                N = entry.Rank,
                K = entry.InDim,
                DTypeA = MxDType.BF16,
                DTypeB = MxDType.BF16,
                DTypeC = MxDType.BF16,
                TransA = 0,
                TransB = 1,
                SegmentId = segmentId,
                Alpha = 1.0f,
                Beta = 0.0f,
                A = Unwrap(xBf16).NativeHandle,
                B = entry.DownBufferBf16,
                C = Unwrap(loraMidBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in downDesc), $"LoraDown({baseLinearKey})");

            var upDesc = new MxGemmDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxGemmDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                M = rows,
                N = entry.OutDim,
                K = entry.Rank,
                DTypeA = MxDType.BF16,
                DTypeB = MxDType.BF16,
                DTypeC = MxDType.BF16,
                TransA = 0,
                TransB = 1,
                SegmentId = segmentId,
                Alpha = entry.Scale,
                Beta = 1.0f,
                A = Unwrap(loraMidBf16).NativeHandle,
                B = entry.UpBufferBf16,
                C = Unwrap(yBf16).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddGemm(Plan, in upDesc), $"LoraUp({baseLinearKey})");
        }

        public void AddCustomOp(
            string opName,
            IReadOnlyList<IGpuBuffer> buffers,
            ReadOnlySpan<byte> userData = default,
            int segmentId = 0)
        {
            if (!_allowNativeOps)
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not permitted to invoke native custom op '{opName}' (requires 'native.ops' permission, Audit E01).");
            }
            ArgumentNullException.ThrowIfNull(buffers);
            Span<IntPtr> ptrs = stackalloc IntPtr[buffers.Count];
            for (int i = 0; i < buffers.Count; i++) ptrs[i] = Unwrap(buffers[i]).NativeHandle;
            Check(MxNativeMethods.PlanAddCustomOp(Plan, opName, ptrs, userData, segmentId), $"PlanAddCustomOp({opName})");
        }

        public void AddPtxKernel(
            string moduleId,
            string kernelName,
            uint gridX, uint gridY, uint gridZ,
            uint blockX, uint blockY, uint blockZ,
            uint sharedMemBytes,
            IReadOnlyList<IGpuBuffer> buffers,
            ReadOnlySpan<byte> scalarArgs = default,
            ReadOnlySpan<uint> scalarArgSizes = default,
            int segmentId = 0)
        {
            if (!_allowNativePtx)
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not permitted to launch PTX kernel '{moduleId}:{kernelName}' (requires 'native.ptx' permission, Audit E01).");
            }
            if (_allowedPtxModules is not null && !_allowedPtxModules.Contains(moduleId))
            {
                throw new UnauthorizedAccessException(
                    $"Scope '{_scopeId}' is not authorized to launch undeclared PTX module '{moduleId}' (Audit E01).");
            }
            ArgumentNullException.ThrowIfNull(buffers);
            Span<IntPtr> ptrs = stackalloc IntPtr[buffers.Count];
            for (int i = 0; i < buffers.Count; i++) ptrs[i] = Unwrap(buffers[i]).NativeHandle;
            Check(MxNativeMethods.PlanAddPtxKernel(
                Plan, moduleId, kernelName,
                gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes,
                ptrs, scalarArgs, scalarArgSizes, segmentId), $"PlanAddPtxKernel({moduleId}:{kernelName})");
        }

        public IGpuPlan Compile(bool enableCudaGraph = true)
        {
            MxPlanHandle handle = Plan;
            Check(MxNativeMethods.PlanCompile(handle, enableCudaGraph), "PlanCompile");
            var info = new MxPlanInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxPlanInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            _ = MxNativeMethods.PlanGetInfo(handle, ref info);
            _plan = null;
            return new CudaGpuPlan(handle, info.UsingCudaGraph != 0, (int)info.OpCount);
        }

        public void Dispose()
        {
            _plan?.Dispose();
            _plan = null;
        }
    }
}
