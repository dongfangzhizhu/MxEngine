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
public sealed partial class CudaGpuComputeService : IGpuComputeService, IHostNativeExtensionLoader, IGpuCapabilityQuery
{
    private readonly MxContextHandle _ctx;
    private readonly Func<ulong, ulong>? _headroomEvictor;
    private readonly int _deviceIndex;
    private readonly Dictionary<int, (MxContextHandle Ctx, CudaGpuComputeService Service)> _peerDevices = new();
    private readonly object _peerLock = new();

    /// <summary>Creates a GPU compute service bound to an active <see cref="MxContextHandle"/> and optional host LRU evictor.</summary>
    public CudaGpuComputeService(MxContextHandle ctx, Func<ulong, ulong>? headroomEvictor = null, int deviceIndex = 0)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _headroomEvictor = headroomEvictor;
        _deviceIndex = deviceIndex;
    }

    /// <inheritdoc />
    public int DeviceIndex => _deviceIndex;

    /// <inheritdoc />
    public IReadOnlyList<GpuDeviceInfo> GetAvailableDevices()
    {
        var list = new List<GpuDeviceInfo>();
        for (int idx = 0; idx < 16; idx++)
        {
            var info = new MxDeviceInfo
            {
                StructSize = (uint)Marshal.SizeOf<MxDeviceInfo>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            if (MxNativeMethods.DeviceQuery(idx, ref info) != MxStatus.Ok) break;
            list.Add(new GpuDeviceInfo(
                info.DeviceIndex,
                info.ReadDeviceName(),
                info.ComputeMajor,
                info.ComputeMinor,
                info.TotalVramBytes,
                info.FreeVramBytes));
        }
        return list;
    }

    /// <inheritdoc />
    public GpuDeviceCaps QueryDeviceCaps(int deviceIndex)
    {
        var caps = new MxDeviceCaps
        {
            StructSize = (uint)Marshal.SizeOf<MxDeviceCaps>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        Check(MxNativeMethods.QueryDeviceCaps(deviceIndex, ref caps), "QueryDeviceCaps");
        return new GpuDeviceCaps(
            caps.DeviceIndex, caps.ComputeMajor, caps.ComputeMinor,
            caps.SmCount, caps.MaxThreadsPerSm, caps.MaxSharedMemoryPerBlock,
            caps.MaxSharedMemoryPerSm, caps.L2CacheSize, caps.CapabilityFlags,
            caps.MemoryClockKhz, caps.MemoryBusWidthBits, caps.MemoryBandwidthBytesPerSec,
            caps.TotalVramBytes, caps.FreeVramBytes);
    }

    /// <inheritdoc />
    public IGpuComputeService CreateForDevice(int deviceIndex)
    {
        if (deviceIndex == _deviceIndex) return this;
        lock (_peerLock)
        {
            if (_peerDevices.TryGetValue(deviceIndex, out (MxContextHandle Ctx, CudaGpuComputeService Service) existing))
            {
                return existing.Service;
            }
            var opts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = deviceIndex,
                VramBudgetBytes = 0,
            };
            Check(MxNativeMethods.ContextCreate(in opts, out MxContextHandle peerCtx), $"CreateForDevice({deviceIndex})");
            var svc = new CudaGpuComputeService(peerCtx, _headroomEvictor, deviceIndex);
            _peerDevices[deviceIndex] = (peerCtx, svc);
            return svc;
        }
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
    public IGpuEvent CreateEvent()
    {
        Check(MxNativeMethods.EventCreate(_ctx, out IntPtr handle), "EventCreate");
        return new CudaGpuEvent(_ctx, handle, _deviceIndex);
    }

    /// <inheritdoc />
    public void RecordEvent(IGpuEvent gpuEvent)
    {
        CudaGpuEvent ev = UnwrapEvent(gpuEvent);
        Check(MxNativeMethods.CtxRecordEvent(_ctx, ev.NativeHandle), "CtxRecordEvent");
    }

    /// <inheritdoc />
    public IGpuEvent RecordEvent()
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

    /// <inheritdoc />
    public void WaitEvent(IGpuEvent gpuEvent)
    {
        CudaGpuEvent ev = UnwrapEvent(gpuEvent);
        Check(MxNativeMethods.CtxWaitEvent(_ctx, ev.NativeHandle), "CtxWaitEvent");
    }

    internal static CudaGpuEvent UnwrapEvent(IGpuEvent gpuEvent)
    {
        ArgumentNullException.ThrowIfNull(gpuEvent);
        if (gpuEvent is not CudaGpuEvent ce)
            throw new ArgumentException($"Unsupported IGpuEvent implementation: {gpuEvent.GetType().Name}.", nameof(gpuEvent));
        ce.ThrowIfDisposed();
        return ce;
    }

    internal sealed class CudaGpuEvent(MxContextHandle ctx, IntPtr nativeHandle, int deviceIndex) : IGpuEvent
    {
        private bool _disposed;
        internal IntPtr NativeHandle { get; } = nativeHandle;
        public int DeviceIndex => deviceIndex;
        public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (NativeHandle != IntPtr.Zero) _ = MxNativeMethods.EventDestroy(ctx, NativeHandle);
        }
    }

    /// <inheritdoc />
    public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        // Audit I03: automatically detect and stream-decrypt versioned .mxenc (MXENC001) commercial weight containers!
        if (EncryptedWeightContainer.IsEncryptedContainer(filePath))
        {
            string? keyHex = Environment.GetEnvironmentVariable("MXENGINE_WEIGHT_KEY_HEX");
            if (string.IsNullOrWhiteSpace(keyHex))
            {
                throw new UnauthorizedAccessException(
                    $"Encrypted weight container '{Path.GetFileName(filePath)}' requires a 32-byte key via LoadEncryptedSafeTensors(...) or MXENGINE_WEIGHT_KEY_HEX.");
            }
            byte[] key32 = Convert.FromHexString(keyHex.Trim());
            return LoadEncryptedSafeTensors(filePath, key32, tensorFilter);
        }
        ResidentWeightStore store = ResidentWeightStore.LoadFromSafeTensors(_ctx, filePath, tensorFilter: tensorFilter);
        return new CudaGpuWeightStore(_ctx, store);
    }

    /// <inheritdoc />
    public IGpuWeightStore LoadEncryptedSafeTensors(string filePath, ReadOnlySpan<byte> key32, Func<string, bool>? tensorFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        return CudaEncryptedWeightStore.LoadFromMxEnc(_ctx, filePath, key32, tensorFilter);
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
            if (ClipBpeTokenizer.TryLoadFromTokenizerJson(pathOrDir, out ClipBpeTokenizer? clipJson) && clipJson is not null)
            {
                return new ClipTokenizerAdapter(clipJson, Path.GetFileName(pathOrDir));
            }
            return new HuggingFaceTokenizerAdapter(HuggingFaceTokenizer.FromJsonFile(pathOrDir), Path.GetFileName(pathOrDir));
        }
        if (Directory.Exists(pathOrDir))
        {
            if (ClipBpeTokenizer.TryLoadFromDirectory(pathOrDir, out ClipBpeTokenizer? clipDir) && clipDir is not null)
            {
                return new ClipTokenizerAdapter(clipDir, Path.GetFileName(pathOrDir));
            }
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
    public void ZeroBuffer(IGpuBuffer dst, ulong sizeBytes) =>
        Check(MxNativeMethods.BufMemsetZeroAsync(_ctx, Unwrap(dst).NativeHandle, sizeBytes), "ZeroBuffer");

    /// <inheritdoc />
    public void SamplerLinearCombineF32(
        IGpuBuffer dstF32, IGpuBuffer aF32, float wa,
        IGpuBuffer? bF32, float wb, IGpuBuffer? cF32, float wc, long count) =>
        Check(MxNativeMethods.SamplerLinearCombineF32(
            _ctx,
            Unwrap(dstF32).NativeHandle,
            Unwrap(aF32).NativeHandle, wa,
            bF32 is not null ? Unwrap(bF32).NativeHandle : IntPtr.Zero, wb,
            cF32 is not null ? Unwrap(cF32).NativeHandle : IntPtr.Zero, wc,
            count), "SamplerLinearCombineF32");

    /// <inheritdoc />
    public IGpuOffloadableWeightStore LoadSafeTensorsOffloaded(string filePath, Func<string, bool>? tensorFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        return CudaOffloadedSafeTensorsStore.LoadFromSafeTensors(_ctx, filePath, tensorFilter);
    }

    /// <inheritdoc />
    public IGpuCommGroup CreateCommGroup(IReadOnlyList<int> deviceIndices)
    {
        ArgumentNullException.ThrowIfNull(deviceIndices);
        int[] devs = [.. deviceIndices];
        Check(MxNativeMethods.CommCreate(devs, out MxCommHandle comm), "CommCreate");
        return new CudaGpuCommGroup(comm, devs);
    }

    /// <inheritdoc />
    public byte[] ExportIpcHandle(IGpuBuffer buffer)
    {
        Check(MxNativeMethods.BufExportIpcHandle(_ctx, Unwrap(buffer).NativeHandle, out byte[] handle64), "BufExportIpcHandle");
        return handle64;
    }

    /// <inheritdoc />
    public IGpuBuffer ImportIpcHandle(ReadOnlySpan<byte> handle64, ulong sizeBytes)
    {
        Check(MxNativeMethods.BufImportIpcHandle(_ctx, handle64, sizeBytes, out IntPtr view), "BufImportIpcHandle");
        return new CudaGpuBuffer(_ctx, view, sizeBytes, GpuMemoryPool.Activation, ownsHandle: true);
    }

    /// <inheritdoc />
    public void UploadEncryptedWeightAead(
        IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16, int algorithm = 0) =>
        Check(MxNativeMethods.BufUploadEncryptedAead(_ctx, Unwrap(dst).NativeHandle, algorithm, ciphertext, key32, nonce12, tag16), "BufUploadEncryptedAead");

    /// <inheritdoc />
    public void UploadEncryptedWeightChaCha20(
        IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16) =>
        UploadEncryptedWeightAead(dst, ciphertext, key32, nonce12, tag16, algorithm: 1);

    private sealed class CudaGpuCommGroup : IGpuCommGroup
    {
        private readonly MxCommHandle _comm;
        private readonly int[] _devices;
        private bool _disposed;

        public CudaGpuCommGroup(MxCommHandle comm, int[] devices)
        {
            _comm = comm;
            _devices = devices;
            BackendName = MxNativeMethods.CommGetBackend(comm);
        }

        public string BackendName { get; }
        public IReadOnlyList<int> DeviceIndices => _devices;

        public void CopyPeerAsync(int dstRank, IGpuBuffer dstBuf, int srcRank, IGpuBuffer srcBuf, ulong sizeBytes)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Check(MxNativeMethods.CommCopyPeerAsync(
                _comm, dstRank, Unwrap(dstBuf).NativeHandle, srcRank, Unwrap(srcBuf).NativeHandle, sizeBytes), "CommCopyPeerAsync");
        }

        public void AllReduceF32(IReadOnlyList<IGpuBuffer> rankBuffers, long count)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ArgumentNullException.ThrowIfNull(rankBuffers);
            IntPtr[] handles = new IntPtr[rankBuffers.Count];
            for (int i = 0; i < rankBuffers.Count; i++) handles[i] = Unwrap(rankBuffers[i]).NativeHandle;
            Check(MxNativeMethods.CommAllReduceF32(_comm, handles, count), "CommAllReduceF32");
        }

        public void RecordEvent(int rank, IGpuEvent gpuEvent)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Check(MxNativeMethods.CommRecordEvent(_comm, rank, UnwrapEvent(gpuEvent).NativeHandle), "CommRecordEvent");
        }

        public void WaitEvent(int rank, IGpuEvent gpuEvent)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Check(MxNativeMethods.CommWaitEvent(_comm, rank, UnwrapEvent(gpuEvent).NativeHandle), "CommWaitEvent");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _comm.Dispose();
        }
    }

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

}
