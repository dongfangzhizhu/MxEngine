using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

public sealed partial class CudaGpuComputeService
{
    /// <summary>
    /// Cooperative in-process least-privilege GPU compute scope for verified plugins (Audit E01, F03, F04).
    /// Does not retain a direct reference to the host's <see cref="IHostNativeExtensionLoader"/>; untrusted
    /// third-party plugins should additionally run under <c>IsolatedPluginProcess</c> for OS process isolation.
    /// </summary>
    private sealed class ScopedPluginGpuComputeService : IGpuComputeService
    {
        private readonly Func<GpuVramStatus> _getVram;
        private readonly Func<ulong, ulong> _requestHeadroom;
        private readonly Func<GpuMemoryPool, ulong, IGpuBuffer> _alloc;
        private readonly Func<IGpuBuffer, ulong, ulong, IGpuBuffer> _slice;
        private readonly Action<IGpuBuffer, IGpuBuffer, ulong> _copyD2D;
        private readonly Action _sync;
        private readonly Func<string, Func<string, bool>?, IGpuWeightStore> _loadSafeTensors;
        private readonly Func<string, Func<string, bool>?, IGpuWeightStore> _loadGguf;
        private readonly Func<string, float, IGpuWeightPatch> _loadLora;
        private readonly Func<string, ITokenizerService> _loadTok;
        private readonly Func<IGpuPlanBuilder> _createPlanBuilder;
        private readonly Action<IGpuBuffer, IGpuBuffer, long> _f32ToBf16;
        private readonly Action<IGpuBuffer, IGpuBuffer, IGpuBuffer?, float, float, long> _euler;
        private readonly Action<IGpuBuffer, IGpuBuffer, float, long> _scaleBf16;
        private readonly Action<IGpuBuffer, ulong> _zeroBuffer;
        private readonly Action<IGpuBuffer, IGpuBuffer, float, IGpuBuffer?, float, IGpuBuffer?, float, long> _linearCombineF32;
        private readonly Func<string, Func<string, bool>?, IGpuOffloadableWeightStore> _loadOffloaded;
        private readonly Func<IReadOnlyList<GpuDeviceInfo>> _getDevices;
        private readonly Func<int, IGpuComputeService> _createForDevice;
        private readonly Func<IReadOnlyList<int>, IGpuCommGroup> _createCommGroup;
        private readonly Func<IGpuBuffer, byte[]> _exportIpc;
        private readonly int _deviceIndex;
        private readonly MxContextHandle _ctx;

        public ScopedPluginGpuComputeService(
            CudaGpuComputeService host,
            string scopeId,
            IReadOnlySet<string>? grantedPermissions,
            IReadOnlySet<string>? allowedPtxModules)
        {
            string resolvedScope = string.IsNullOrWhiteSpace(scopeId) ? "plugin" : scopeId;
            bool allowOps = grantedPermissions is not null && grantedPermissions.Contains("native.ops");
            bool allowPtx = grantedPermissions is not null && grantedPermissions.Contains("native.ptx");
            HashSet<string> ptxSet = allowedPtxModules is not null
                ? new HashSet<string>(allowedPtxModules, StringComparer.Ordinal)
                : new HashSet<string>(StringComparer.Ordinal);

            _ctx = host._ctx;
            _deviceIndex = host.DeviceIndex;
            _getVram = host.GetVramStatus;
            _requestHeadroom = host.RequestVramHeadroom;
            _alloc = host.Alloc;
            _slice = host.Slice;
            _copyD2D = host.CopyD2D;
            _sync = host.Sync;
            _loadSafeTensors = host.LoadSafeTensors;
            _loadGguf = host.LoadGguf;
            _loadOffloaded = host.LoadSafeTensorsOffloaded;
            _loadLora = host.LoadLoraPatch;
            _loadTok = host.LoadTokenizer;
            _createPlanBuilder = () => host.CreateScopedPlanBuilder(resolvedScope, allowOps, allowPtx, ptxSet);
            _f32ToBf16 = host.SamplerF32ToBf16;
            _euler = host.SamplerEulerStep;
            _scaleBf16 = host.SamplerScaleBf16;
            _zeroBuffer = host.ZeroBuffer;
            _linearCombineF32 = host.SamplerLinearCombineF32;
            _getDevices = host.GetAvailableDevices;
            _createCommGroup = host.CreateCommGroup;
            _exportIpc = host.ExportIpcHandle;
            _createForDevice = idx =>
            {
                IGpuComputeService peer = host.CreateForDevice(idx);
                return peer is CudaGpuComputeService c ? c.CreateScoped(resolvedScope, grantedPermissions, ptxSet) : peer;
            };
        }

        public int DeviceIndex => _deviceIndex;
        public IReadOnlyList<GpuDeviceInfo> GetAvailableDevices() => _getDevices();
        public IGpuComputeService CreateForDevice(int deviceIndex) => _createForDevice(deviceIndex);
        public IGpuCommGroup CreateCommGroup(IReadOnlyList<int> deviceIndices) => _createCommGroup(deviceIndices);
        public byte[] ExportIpcHandle(IGpuBuffer buffer) => _exportIpc(buffer);
        public IGpuBuffer ImportIpcHandle(ReadOnlySpan<byte> handle64, ulong sizeBytes)
        {
            Check(MxNativeMethods.BufImportIpcHandle(_ctx, handle64, sizeBytes, out IntPtr view), "BufImportIpcHandle");
            return new CudaGpuBuffer(_ctx, view, sizeBytes, GpuMemoryPool.Activation, ownsHandle: true);
        }
        public IGpuWeightStore LoadEncryptedSafeTensors(string filePath, ReadOnlySpan<byte> key32, Func<string, bool>? tensorFilter = null) =>
            CudaEncryptedWeightStore.LoadFromMxEnc(_ctx, filePath, key32, tensorFilter);
        public void UploadEncryptedWeightAead(
            IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16, int algorithm = 0) =>
            Check(MxNativeMethods.BufUploadEncryptedAead(_ctx, Unwrap(dst).NativeHandle, algorithm, ciphertext, key32, nonce12, tag16), "BufUploadEncryptedAead");
        public void UploadEncryptedWeightChaCha20(
            IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16) =>
            UploadEncryptedWeightAead(dst, ciphertext, key32, nonce12, tag16, algorithm: 1);
        public GpuVramStatus GetVramStatus() => _getVram();
        public ulong RequestVramHeadroom(ulong requiredBytes) => _requestHeadroom(requiredBytes);
        public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes) => _alloc(pool, sizeBytes);
        public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes) => _slice(parent, offsetBytes, sizeBytes);

        public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged
        {
            CudaGpuBuffer b = Unwrap(dst);
            Check(MxNativeMethods.CopySpanH2DAsync(_ctx, b.NativeHandle, src, dstOffsetBytes), "CopyH2D");
        }

        public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged
        {
            CudaGpuBuffer b = Unwrap(src);
            Check(MxNativeMethods.CopySpanD2HAsync(_ctx, dst, b.NativeHandle, srcOffsetBytes), "CopyD2H");
            Check(MxNativeMethods.ContextSync(_ctx), "CopyD2HSync");
        }

        public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) => _copyD2D(dst, src, sizeBytes);
        public void Sync() => _sync();
        public IGpuEvent CreateEvent()
        {
            Check(MxNativeMethods.EventCreate(_ctx, out IntPtr h), "EventCreate");
            return new CudaGpuEvent(_ctx, h, _deviceIndex);
        }
        public void RecordEvent(IGpuEvent gpuEvent) =>
            Check(MxNativeMethods.CtxRecordEvent(_ctx, UnwrapEvent(gpuEvent).NativeHandle), "CtxRecordEvent");
        public IGpuEvent RecordEvent()
        {
            IGpuEvent ev = CreateEvent();
            try { RecordEvent(ev); return ev; }
            catch { ev.Dispose(); throw; }
        }
        public void WaitEvent(IGpuEvent gpuEvent) =>
            Check(MxNativeMethods.CtxWaitEvent(_ctx, UnwrapEvent(gpuEvent).NativeHandle), "CtxWaitEvent");
        public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) => _loadSafeTensors(filePath, tensorFilter);
        public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null) => _loadGguf(filePath, tensorFilter);
        public IGpuOffloadableWeightStore LoadSafeTensorsOffloaded(string filePath, Func<string, bool>? tensorFilter = null) => _loadOffloaded(filePath, tensorFilter);
        public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f) => _loadLora(loraPath, strength);
        public ITokenizerService LoadTokenizer(string pathOrDir) => _loadTok(pathOrDir);
        public IGpuPlanBuilder CreatePlanBuilder() => _createPlanBuilder();
        public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) => _f32ToBf16(srcF32, dstBf16, count);
        public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
            _euler(xF32, vCondBf16, vUncondBf16, cfgScale, dt, count);
        public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) => _scaleBf16(srcBf16, dstBf16, scale, count);
        public void ZeroBuffer(IGpuBuffer dst, ulong sizeBytes) => _zeroBuffer(dst, sizeBytes);
        public void SamplerLinearCombineF32(
            IGpuBuffer dstF32, IGpuBuffer aF32, float wa,
            IGpuBuffer? bF32, float wb, IGpuBuffer? cF32, float wc, long count) =>
            _linearCombineF32(dstF32, aF32, wa, bF32, wb, cF32, wc, count);
    }
}
