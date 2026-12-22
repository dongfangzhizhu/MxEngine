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
            _getVram = host.GetVramStatus;
            _requestHeadroom = host.RequestVramHeadroom;
            _alloc = host.Alloc;
            _slice = host.Slice;
            _copyD2D = host.CopyD2D;
            _sync = host.Sync;
            _loadSafeTensors = host.LoadSafeTensors;
            _loadGguf = host.LoadGguf;
            _loadLora = host.LoadLoraPatch;
            _loadTok = host.LoadTokenizer;
            _createPlanBuilder = () => host.CreateScopedPlanBuilder(resolvedScope, allowOps, allowPtx, ptxSet);
            _f32ToBf16 = host.SamplerF32ToBf16;
            _euler = host.SamplerEulerStep;
            _scaleBf16 = host.SamplerScaleBf16;
        }

        public GpuVramStatus GetVramStatus() => _getVram();
        public ulong RequestVramHeadroom(ulong requiredBytes) => _requestHeadroom(requiredBytes);
        public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes) => _alloc(pool, sizeBytes);
        public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes) => _slice(parent, offsetBytes, sizeBytes);

        public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged
        {
            CudaGpuBuffer b = Unwrap(dst);
            Check(MxNativeMethods.CopySpanH2DAsync(_ctx, b.NativeHandle, src, dstOffsetBytes), "CopyH2D");
            Check(MxNativeMethods.ContextSync(_ctx), "CopyH2DSync");
        }

        public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged
        {
            CudaGpuBuffer b = Unwrap(src);
            Check(MxNativeMethods.CopySpanD2HAsync(_ctx, dst, b.NativeHandle, srcOffsetBytes), "CopyD2H");
            Check(MxNativeMethods.ContextSync(_ctx), "CopyD2HSync");
        }

        public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) => _copyD2D(dst, src, sizeBytes);
        public void Sync() => _sync();
        public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) => _loadSafeTensors(filePath, tensorFilter);
        public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null) => _loadGguf(filePath, tensorFilter);
        public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f) => _loadLora(loraPath, strength);
        public ITokenizerService LoadTokenizer(string pathOrDir) => _loadTok(pathOrDir);
        public IGpuPlanBuilder CreatePlanBuilder() => _createPlanBuilder();
        public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) => _f32ToBf16(srcF32, dstBf16, count);
        public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
            _euler(xF32, vCondBf16, vUncondBf16, cfgScale, dt, count);
        public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) => _scaleBf16(srcBf16, dstBf16, scale, count);
    }
}
