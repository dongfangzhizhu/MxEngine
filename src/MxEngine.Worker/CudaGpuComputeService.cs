using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;

namespace MxEngine.Worker;

/// <summary>
/// Composition-root CUDA implementation of <see cref="IGpuComputeService"/> bridging the safe public plugin SDK
/// (<c>MxEngine.Nodes.Sdk</c>) to the L0 C ABI (<c>mxengine_native</c>) without exposing <c>unsafe</c> code
/// or raw pointers to plugins (Audit D01, D03, D04, AGENTS.md A-01, C-10).
/// </summary>
public sealed class CudaGpuComputeService : IGpuComputeService, IHostNativeExtensionLoader
{
    private readonly MxContextHandle _ctx;

    /// <summary>Creates a GPU compute service bound to an active <see cref="MxContextHandle"/>.</summary>
    public CudaGpuComputeService(MxContextHandle ctx) =>
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));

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
    public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes)
    {
        ArgumentOutOfRangeException.ThrowIfZero(sizeBytes);
        MxMemPool nativePool = MapPool(pool);
        Check(MxNativeMethods.BufAlloc(_ctx, nativePool, sizeBytes, out IntPtr handle), $"BufAlloc({pool}, {sizeBytes})");
        return new CudaGpuBuffer(_ctx, handle, sizeBytes, pool, ownsHandle: true);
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

        public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes) => _inner.Alloc(pool, sizeBytes);
        public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged => _inner.CopyH2D(dst, src, dstOffsetBytes);
        public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged => _inner.CopyD2H(dst, src, srcOffsetBytes);
        public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) => _inner.CopyD2D(dst, src, sizeBytes);
        public void Sync() => _inner.Sync();
        public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) => _inner.LoadSafeTensors(filePath, tensorFilter);
        public IGpuPlanBuilder CreatePlanBuilder() => _inner.CreateScopedPlanBuilder(_scopeId, _allowNativeOps, _allowNativePtx, _allowedPtxModules);
        public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) => _inner.SamplerF32ToBf16(srcF32, dstBf16, count);
        public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
            _inner.SamplerEulerStep(xF32, vCondBf16, vUncondBf16, cfgScale, dt, count);
        public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) => _inner.SamplerScaleBf16(srcBf16, dstBf16, scale, count);
    }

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
        _ => GpuDType.Bf16,
    };

    private static void Check(MxStatus status, string op)
    {
        if (status != MxStatus.Ok)
        {
            throw new InvalidOperationException($"GPU op '{op}' failed: {status} ({MxNativeMethods.GetLastError()})");
        }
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

        public IntPtr NativeHandle { get; }
        public ulong SizeBytes { get; }
        public GpuMemoryPool Pool { get; }

        public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

        public IGpuBuffer Slice(ulong offsetBytes, ulong lengthBytes)
        {
            ThrowIfDisposed();
            Check(MxNativeMethods.BufSlice(_ctx, NativeHandle, offsetBytes, lengthBytes, out IntPtr view), "BufSlice");
            return new CudaGpuBuffer(_ctx, view, lengthBytes, Pool, ownsHandle: true);
        }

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

    private sealed class CudaGpuPlan : IGpuPlan
    {
        private readonly MxPlanHandle _plan;
        private bool _disposed;

        public CudaGpuPlan(MxPlanHandle plan, bool usingCudaGraph, uint opCount)
        {
            _plan = plan;
            UsingCudaGraph = usingCudaGraph;
            OpCount = opCount;
        }

        public bool UsingCudaGraph { get; }
        public uint OpCount { get; }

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
                QuantScheme = MxQuantScheme.None,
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
            var desc = new MxRmsNormDesc
            {
                StructSize = (uint)Marshal.SizeOf<MxRmsNormDesc>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DType = MxDType.BF16,
                Rows = rows,
                HiddenDim = hiddenDim,
                Eps = eps,
                SegmentId = segmentId,
                X = Unwrap(x).NativeHandle,
                Weight = Unwrap(weight).NativeHandle,
                Shift = shift is not null ? Unwrap(shift).NativeHandle : IntPtr.Zero,
                Scale = scale is not null ? Unwrap(scale).NativeHandle : IntPtr.Zero,
                Y = Unwrap(y).NativeHandle,
            };
            Check(MxNativeMethods.PlanAddRmsNorm(Plan, in desc), "PlanAddRmsNorm");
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

        public void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddResidual(Plan, Unwrap(a).NativeHandle, Unwrap(b).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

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

        public void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0) =>
            ConvRotPlanOps.AddSwigluPair(Plan, Unwrap(gate).NativeHandle, Unwrap(up).NativeHandle, Unwrap(y).NativeHandle, count, segmentId);

        public void AddRope(IGpuBuffer x, IGpuBuffer ropeSinCosF32, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            ConvRotPlanOps.AddRope(Plan, Unwrap(x).NativeHandle, Unwrap(ropeSinCosF32).NativeHandle, Unwrap(y).NativeHandle, seqLen, numHeads, headDim, segmentId);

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

        public void AddConvRotLinear(
            IGpuWeightStore weights, string prefix,
            IGpuBuffer x, IGpuBuffer y,
            IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32,
            int rows, int inDim, int outDim,
            int segmentId = 0, bool hasBias = true)
        {
            if (weights is not CudaGpuWeightStore ws)
            {
                throw new ArgumentException($"Unsupported IGpuWeightStore implementation: {weights.GetType().Name}.", nameof(weights));
            }
            ConvRotPlanOps.AddConvRotLinear(
                Plan, ws.Inner, prefix,
                Unwrap(x).NativeHandle, Unwrap(y).NativeHandle,
                Unwrap(actI8).NativeHandle, Unwrap(actScale).NativeHandle, Unwrap(gemmI32).NativeHandle,
                rows, inDim, outDim, segmentId, hasBias);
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
            _plan = null; // transfer ownership to CudaGpuPlan
            return new CudaGpuPlan(handle, info.UsingCudaGraph != 0, info.OpCount);
        }

        public void Dispose()
        {
            _plan?.Dispose();
            _plan = null;
        }
    }
}
