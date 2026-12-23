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
        public IReadOnlyCollection<string> TensorNames =>
            _inner.Header.Tensors.Keys.Where(_inner.HasWeight).ToList();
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
                        // Audit F05: synchronize stream before overwriting the shared 4 MiB chunk buffer on the next iteration!
                        Check(MxNativeMethods.ContextSync(ctx), $"GgufChunkSync({entry.Name})");
                        dstOff += (ulong)toRead;
                        remaining -= (ulong)toRead;
                    }
                }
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

    /// <summary>
    /// Host-RAM backed SafeTensors store with layer-wise on-demand GPU VRAM staging &amp; eviction (Audit G05).
    /// Keeps full weights in host memory and streams only requested layer prefixes onto GPU VRAM.
    /// </summary>
    private sealed class CudaOffloadedSafeTensorsStore : IGpuOffloadableWeightStore
    {
        private readonly MxContextHandle _ctx;
        private readonly Dictionary<string, (byte[] HostBytes, GpuTensorInfo Info)> _hostTensors;
        private readonly Dictionary<string, CudaGpuBuffer> _stagedGpu = new(StringComparer.Ordinal);
        private ulong _stagedVramBytes;
        private bool _disposed;

        public string Fingerprint { get; }
        public ulong TotalHostBytes { get; }
        public ulong StagedVramBytes => _stagedVramBytes;
        public IReadOnlyCollection<string> TensorNames => _hostTensors.Keys;

        private CudaOffloadedSafeTensorsStore(
            MxContextHandle ctx,
            string fingerprint,
            ulong totalHostBytes,
            Dictionary<string, (byte[] HostBytes, GpuTensorInfo Info)> hostTensors)
        {
            _ctx = ctx;
            Fingerprint = fingerprint;
            TotalHostBytes = totalHostBytes;
            _hostTensors = hostTensors;
        }

        public static CudaOffloadedSafeTensorsStore LoadFromSafeTensors(
            MxContextHandle ctx, string filePath, Func<string, bool>? tensorFilter)
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            var map = new Dictionary<string, (byte[], GpuTensorInfo)>(StringComparer.Ordinal);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            sha.AppendData(Encoding.UTF8.GetBytes($"offload:{Path.GetFileName(filePath)};"));
            ulong totalBytes = 0;

            using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.SequentialScan);
            foreach (KeyValuePair<string, SafeTensorEntry> kv in header.Tensors.OrderBy(static p => p.Key, StringComparer.Ordinal))
            {
                if (tensorFilter is not null && !tensorFilter(kv.Key)) continue;
                SafeTensorEntry entry = kv.Value;
                byte[] bytes = new byte[checked((int)entry.ByteLength)];
                fs.Seek(header.DataBaseOffset + entry.DataOffsetStart, SeekOrigin.Begin);
                fs.ReadExactly(bytes);
                var info = new GpuTensorInfo(kv.Key, MapDTypeBack(entry.DType), entry.Shape, (ulong)bytes.Length);
                map[kv.Key] = (bytes, info);
                totalBytes += (ulong)bytes.Length;
                sha.AppendData(Encoding.UTF8.GetBytes($"{kv.Key}:{entry.DType}:{bytes.Length};"));
            }
            return new CudaOffloadedSafeTensorsStore(ctx, Convert.ToHexString(sha.GetHashAndReset()), totalBytes, map);
        }

        public bool HasWeight(string name) => _hostTensors.ContainsKey(name);

        public GpuTensorInfo GetTensorInfo(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _hostTensors.TryGetValue(name, out (byte[] HostBytes, GpuTensorInfo Info) entry)
                ? entry.Info
                : throw new KeyNotFoundException($"Offloaded tensor '{name}' not found.");
        }

        public IGpuBuffer GetWeight(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_stagedGpu.TryGetValue(name, out CudaGpuBuffer? existing)) return existing;
            if (!_hostTensors.TryGetValue(name, out (byte[] HostBytes, GpuTensorInfo Info) entry))
            {
                throw new KeyNotFoundException($"Offloaded tensor '{name}' not found.");
            }
            ulong len = (ulong)Math.Max(1, entry.HostBytes.Length);
            Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Weight, len, out IntPtr devBuf), $"OffloadStageAlloc({name})");
            var gpuBuf = new CudaGpuBuffer(_ctx, devBuf, len, GpuMemoryPool.Weight, ownsHandle: true);
            try
            {
                if (entry.HostBytes.Length > 0)
                {
                    Check(MxNativeMethods.CopySpanH2DAsync<byte>(_ctx, devBuf, entry.HostBytes), $"OffloadStageH2D({name})");
                }
            }
            catch
            {
                gpuBuf.Dispose();
                throw;
            }
            _stagedGpu[name] = gpuBuf;
            _stagedVramBytes += len;
            return gpuBuf;
        }

        public int StagePrefixToGpu(string prefix)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int count = 0;
            foreach (string name in _hostTensors.Keys)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal))
                {
                    _ = GetWeight(name);
                    count++;
                }
            }
            if (count > 0) Check(MxNativeMethods.ContextSync(_ctx), $"OffloadStageSync({prefix})");
            return count;
        }

        public int EvictPrefix(string prefix)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            List<string> toEvict = [];
            foreach (string name in _stagedGpu.Keys)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal)) toEvict.Add(name);
            }
            if (toEvict.Count > 0) Check(MxNativeMethods.ContextSync(_ctx), $"OffloadEvictSync({prefix})");
            foreach (string name in toEvict)
            {
                CudaGpuBuffer buf = _stagedGpu[name];
                _stagedVramBytes = _stagedVramBytes >= buf.SizeBytes ? _stagedVramBytes - buf.SizeBytes : 0UL;
                buf.Dispose();
                _stagedGpu.Remove(name);
            }
            return toEvict.Count;
        }

        public void EvictAll()
        {
            if (_stagedGpu.Count == 0) return;
            Check(MxNativeMethods.ContextSync(_ctx), "OffloadEvictAllSync");
            foreach (CudaGpuBuffer buf in _stagedGpu.Values) buf.Dispose();
            _stagedGpu.Clear();
            _stagedVramBytes = 0;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            EvictAll();
            _hostTensors.Clear();
        }
    }

}
