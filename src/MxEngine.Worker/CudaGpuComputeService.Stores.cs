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
        public IReadOnlyCollection<string> LayerKeys => Inner.LayerKeys;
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

    private sealed class ClipTokenizerAdapter(ClipBpeTokenizer tok, string id) : ITokenizerService, IClipTokenizerService
    {
        public string Id => $"{id}:{tok.Id}";
        public int VocabularySize => tok.VocabularySize;
        public int BosTokenId => tok.BosTokenId;
        public int EosTokenId => tok.EosTokenId;
        public int PadTokenId => tok.PadTokenId;

        public IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true)
        {
            if (!addSpecialTokens)
            {
                return tok.EncodeContent(text, maxLength > 0 ? maxLength : -1);
            }
            return maxLength > 0
                ? tok.EncodeClip(text, maxLength)
                : tok.Encode(text, maxLength: 0, addSpecialTokens: true);
        }

        public IReadOnlyList<int> EncodeClip(string text, int sequenceLength = ClipBpeTokenizer.DefaultSequenceLength) =>
            tok.EncodeClip(text, sequenceLength);

        public IReadOnlyList<int> EncodeClipContent(string text) => tok.EncodeContent(text);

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
    /// Keeps full weights memory-mapped via <c>mmap</c> (zero managed <c>byte[]</c> copies, supports &gt;2 GB tensors)
    /// and asynchronously prefetches layer prefixes via dual-stream pinned ring buffer + GPU events (Audit H03).
    /// </summary>
    private sealed class CudaOffloadedSafeTensorsStore : IGpuOffloadableWeightStore
    {
        private readonly MxContextHandle _ctx;
        private readonly System.IO.MemoryMappedFiles.MemoryMappedFile _mmf;
        private readonly System.IO.MemoryMappedFiles.MemoryMappedViewAccessor _view;
        private readonly Dictionary<string, (long FileOffset, ulong ByteLength, GpuTensorInfo Info)> _mappedTensors;
        private readonly Dictionary<string, CudaGpuBuffer> _stagedGpu = new(StringComparer.Ordinal);
        private ulong _stagedVramBytes;
        private bool _disposed;

        public string Fingerprint { get; }
        public ulong TotalHostBytes { get; }
        public ulong StagedVramBytes => _stagedVramBytes;
        public IReadOnlyCollection<string> TensorNames => _mappedTensors.Keys;

        private CudaOffloadedSafeTensorsStore(
            MxContextHandle ctx,
            System.IO.MemoryMappedFiles.MemoryMappedFile mmf,
            System.IO.MemoryMappedFiles.MemoryMappedViewAccessor view,
            string fingerprint,
            ulong totalHostBytes,
            Dictionary<string, (long FileOffset, ulong ByteLength, GpuTensorInfo Info)> mappedTensors)
        {
            _ctx = ctx;
            _mmf = mmf;
            _view = view;
            Fingerprint = fingerprint;
            TotalHostBytes = totalHostBytes;
            _mappedTensors = mappedTensors;
        }

        public static CudaOffloadedSafeTensorsStore LoadFromSafeTensors(
            MxContextHandle ctx, string filePath, Func<string, bool>? tensorFilter)
        {
            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(filePath);
            var map = new Dictionary<string, (long, ulong, GpuTensorInfo)>(StringComparer.Ordinal);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            sha.AppendData(Encoding.UTF8.GetBytes($"mmap_offload:{Path.GetFileName(filePath)};"));
            ulong totalBytes = 0;

            foreach (KeyValuePair<string, SafeTensorEntry> kv in header.Tensors.OrderBy(static p => p.Key, StringComparer.Ordinal))
            {
                if (tensorFilter is not null && !tensorFilter(kv.Key)) continue;
                SafeTensorEntry entry = kv.Value;
                long absOffset = checked(header.DataBaseOffset + entry.DataOffsetStart);
                ulong len = checked((ulong)entry.ByteLength);
                var info = new GpuTensorInfo(kv.Key, MapDTypeBack(entry.DType), entry.Shape, len);
                map[kv.Key] = (absOffset, len, info);
                totalBytes += len;
                sha.AppendData(Encoding.UTF8.GetBytes($"{kv.Key}:{entry.DType}:{len};"));
            }

            long fileLength = new FileInfo(filePath).Length;
            var mmf = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(
                filePath, FileMode.Open, mapName: null, capacity: fileLength, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            try
            {
                var view = mmf.CreateViewAccessor(0, fileLength, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
                return new CudaOffloadedSafeTensorsStore(ctx, mmf, view, Convert.ToHexString(sha.GetHashAndReset()), totalBytes, map);
            }
            catch
            {
                mmf.Dispose();
                throw;
            }
        }

        public bool HasWeight(string name) => _mappedTensors.ContainsKey(name);

        public GpuTensorInfo GetTensorInfo(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _mappedTensors.TryGetValue(name, out (long FileOffset, ulong ByteLength, GpuTensorInfo Info) entry)
                ? entry.Info
                : throw new KeyNotFoundException($"Offloaded tensor '{name}' not found.");
        }

        private CudaGpuBuffer PrefetchTensorAsyncInternal(string name)
        {
            if (_stagedGpu.TryGetValue(name, out CudaGpuBuffer? existing)) return existing;
            if (!_mappedTensors.TryGetValue(name, out (long FileOffset, ulong ByteLength, GpuTensorInfo Info) entry))
            {
                throw new KeyNotFoundException($"Offloaded tensor '{name}' not found.");
            }
            ulong len = Math.Max(1UL, entry.ByteLength);
            Check(MxNativeMethods.BufAlloc(_ctx, MxMemPool.Weight, len, out IntPtr devBuf), $"OffloadStageAlloc({name})");
            var gpuBuf = new CudaGpuBuffer(_ctx, devBuf, len, GpuMemoryPool.Weight, ownsHandle: true);
            try
            {
                if (entry.ByteLength > 0)
                {
                    Check(MxNativeMethods.CtxPrefetchFromMappedViewAsync(
                        _ctx, devBuf, _view.SafeMemoryMappedViewHandle, entry.FileOffset, entry.ByteLength), $"OffloadPrefetchH2D({name})");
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

        public IGpuBuffer GetWeight(string name)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            bool alreadyStaged = _stagedGpu.ContainsKey(name);
            CudaGpuBuffer buf = PrefetchTensorAsyncInternal(name);
            if (!alreadyStaged)
            {
                Check(MxNativeMethods.CtxComputeWaitH2D(_ctx), $"OffloadComputeWait({name})");
            }
            return buf;
        }

        public int PrefetchPrefixAsync(string prefix)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int count = 0;
            foreach (string name in _mappedTensors.Keys)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal))
                {
                    _ = PrefetchTensorAsyncInternal(name);
                    count++;
                }
            }
            return count;
        }

        public void WaitPrefetchOnComputeStream()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Check(MxNativeMethods.CtxComputeWaitH2D(_ctx), "OffloadComputeWaitH2D");
        }

        public int StagePrefixToGpu(string prefix)
        {
            int count = PrefetchPrefixAsync(prefix);
            if (count > 0) WaitPrefetchOnComputeStream();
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
            if (toEvict.Count > 0)
            {
                Check(MxNativeMethods.CtxH2DWaitCompute(_ctx), $"OffloadEvictWait({prefix})");
                Check(MxNativeMethods.ContextSync(_ctx), $"OffloadEvictDrain({prefix})");
            }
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
            _view.Dispose();
            _mmf.Dispose();
        }
    }

    /// <summary>
    /// Production encrypted weight store (<c>.mxenc</c> / <c>MXENC001</c>) that streams ciphertext from disk directly into
    /// native OS AEAD decryption (Windows CNG AES-256-GCM / Linux OpenSSL 3) → GPU VRAM → instant plaintext wipe,
    /// ensuring decrypted weights NEVER touch disk or the .NET managed heap (Audit I03).
    /// </summary>
    private sealed class CudaEncryptedWeightStore : IGpuWeightStore
    {
        private readonly Dictionary<string, CudaGpuBuffer> _buffers;
        private readonly Dictionary<string, GpuTensorInfo> _infos;
        private bool _disposed;

        private CudaEncryptedWeightStore(string fingerprint, Dictionary<string, CudaGpuBuffer> buffers, Dictionary<string, GpuTensorInfo> infos, ulong totalVram)
        {
            Fingerprint = fingerprint;
            _buffers = buffers;
            _infos = infos;
            TotalVramBytes = totalVram;
        }

        public static CudaEncryptedWeightStore LoadFromMxEnc(
            MxContextHandle ctx,
            string filePath,
            ReadOnlySpan<byte> key32,
            Func<string, bool>? tensorFilter)
        {
            if (key32.Length != 32) throw new ArgumentException("Encrypted weight container requires a 32-byte key.", nameof(key32));
            EncryptedWeightHeader header = EncryptedWeightContainer.ReadHeader(filePath);
            int alg = string.Equals(header.Algorithm, "chacha20-poly1305", StringComparison.OrdinalIgnoreCase) ? 1 : 0;

            var buffers = new Dictionary<string, CudaGpuBuffer>(StringComparer.Ordinal);
            var infos = new Dictionary<string, GpuTensorInfo>(StringComparer.Ordinal);
            ulong totalVram = 0;

            try
            {
                using FileStream fs = File.OpenRead(filePath);
                foreach (EncryptedTensorEntry entry in header.Tensors)
                {
                    if (tensorFilter is not null && !tensorFilter(entry.Name)) continue;
                    ulong sizeBytes = checked((ulong)entry.ByteLength);
                    Check(MxNativeMethods.BufAlloc(ctx, MxMemPool.Weight, sizeBytes, out IntPtr dPtr), $"BufAlloc(MxEnc:{entry.Name})");
                    var gpuBuf = new CudaGpuBuffer(ctx, dPtr, sizeBytes, GpuMemoryPool.Weight, ownsHandle: true);
                    buffers[entry.Name] = gpuBuf;

                    byte[] cipher = new byte[checked((int)sizeBytes)];
                    fs.Seek(header.DataBaseOffset + entry.CipherOffset, SeekOrigin.Begin);
                    fs.ReadExactly(cipher);
                    byte[] nonce = Convert.FromBase64String(entry.NonceBase64);
                    byte[] tag = Convert.FromBase64String(entry.TagBase64);

                    // Stream ciphertext straight into audited OS native AEAD decrypt -> VRAM -> SecureZeroMemory wipe!
                    Check(MxNativeMethods.BufUploadEncryptedAead(ctx, dPtr, alg, cipher, key32, nonce, tag), $"BufUploadEncryptedAead({entry.Name})");

                    infos[entry.Name] = new GpuTensorInfo(entry.Name, ParseDType(entry.DType), entry.Shape, sizeBytes);
                    totalVram += sizeBytes;
                }
                return new CudaEncryptedWeightStore(header.Fingerprint, buffers, infos, totalVram);
            }
            catch
            {
                foreach (CudaGpuBuffer b in buffers.Values) b.Dispose();
                throw;
            }
        }

        private static GpuDType ParseDType(string dt) => dt.ToUpperInvariant() switch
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
            _ => GpuDType.U8,
        };

        public string Fingerprint { get; }
        public ulong TotalVramBytes { get; }
        public IReadOnlyCollection<string> TensorNames => _buffers.Keys;
        public bool HasWeight(string name) => _buffers.ContainsKey(name);
        public IGpuBuffer GetWeight(string name) =>
            _buffers.TryGetValue(name, out CudaGpuBuffer? b) ? b : throw new KeyNotFoundException($"Encrypted weight '{name}' not found.");
        public GpuTensorInfo GetTensorInfo(string name) =>
            _infos.TryGetValue(name, out GpuTensorInfo? info) ? info : throw new KeyNotFoundException($"Encrypted weight info '{name}' not found.");

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (CudaGpuBuffer b in _buffers.Values) b.Dispose();
            _buffers.Clear();
            _infos.Clear();
        }
    }

}
