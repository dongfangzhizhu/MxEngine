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

}
