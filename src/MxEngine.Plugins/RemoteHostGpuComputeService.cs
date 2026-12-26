using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins;

/// <summary>
/// Control-plane <see cref="IGpuComputeService"/> client running inside an out-of-process plugin sandbox child
/// (Audit I04). Initializes <b>ZERO</b> local CUDA Contexts in the child process; instead, weight loads,
/// buffer allocations, and batched <see cref="IGpuPlanBuilder"/> compilations are forwarded over stdio reverse-RPC
/// (with OS shared-memory binary transfer via <see cref="SandboxPayloadCodec"/>) to the Host's SINGLE CUDA Context
/// and global VRAM arbiter.
/// </summary>
public sealed class RemoteHostGpuComputeService : IGpuComputeService
{
    private readonly Func<JsonObject, JsonObject> _rpc;
    private readonly int _deviceIndex;

    /// <summary>Creates a remote control-plane GPU client bound to <paramref name="sendHostGpuCall"/>.</summary>
    public RemoteHostGpuComputeService(Func<JsonObject, JsonObject> sendHostGpuCall, int deviceIndex = 0)
    {
        _rpc = sendHostGpuCall ?? throw new ArgumentNullException(nameof(sendHostGpuCall));
        _deviceIndex = deviceIndex;
    }

    /// <inheritdoc />
    public int DeviceIndex => _deviceIndex;

    private JsonObject Call(string op, JsonObject? args = null)
    {
        JsonObject req = args ?? new JsonObject();
        req["op"] = op;
        if (_deviceIndex != 0) req["device_index"] = _deviceIndex;
        JsonObject resp = _rpc(req);
        if (resp["ok"]?.GetValue<bool>() != true)
        {
            string err = resp["error"]?.GetValue<string>() ?? "unknown error";
            string? errType = resp["error_type"]?.GetValue<string>();
            if (string.Equals(errType, nameof(UnauthorizedAccessException), StringComparison.Ordinal))
            {
                throw new UnauthorizedAccessException($"Host GPU RPC '{op}' denied: {err}");
            }
            throw new InvalidOperationException($"Host GPU RPC '{op}' failed: {err}");
        }
        return resp;
    }

    internal void TryDisposeRemote(string kind, string id)
    {
        if (string.IsNullOrEmpty(id)) return;
        try
        {
            var req = new JsonObject { ["op"] = "dispose", ["kind"] = kind, ["id"] = id };
            if (_deviceIndex != 0) req["device_index"] = _deviceIndex;
            _ = _rpc(req);
        }
        catch
        {
            // Ignore errors during teardown/process exit; host dispatcher cleans up all owned handles on dispose.
        }
    }

    /// <inheritdoc />
    public GpuVramStatus GetVramStatus()
    {
        JsonObject r = Call("vram_status");
        return new GpuVramStatus(
            r["total_budget"]?.GetValue<ulong>() ?? 0UL,
            r["weight_bytes"]?.GetValue<ulong>() ?? 0UL,
            r["act_bytes"]?.GetValue<ulong>() ?? 0UL,
            r["pinned_bytes"]?.GetValue<ulong>() ?? 0UL,
            r["avail_bytes"]?.GetValue<ulong>() ?? 0UL);
    }

    /// <inheritdoc />
    public ulong RequestVramHeadroom(ulong requiredBytes)
    {
        JsonObject r = Call("request_headroom", new JsonObject { ["required_bytes"] = requiredBytes });
        return r["avail_bytes"]?.GetValue<ulong>() ?? 0UL;
    }

    /// <inheritdoc />
    public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes)
    {
        JsonObject r = Call("alloc", new JsonObject { ["pool"] = (int)pool, ["size"] = sizeBytes });
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing buffer id.");
        return new RemoteGpuBuffer(this, id, sizeBytes, pool, ownsHandle: true);
    }

    /// <inheritdoc />
    public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes)
    {
        string pid = RequireBufId(parent);
        JsonObject r = Call("slice", new JsonObject { ["parent"] = pid, ["offset"] = offsetBytes, ["size"] = sizeBytes });
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing sliced buffer id.");
        return new RemoteGpuBuffer(this, id, sizeBytes, parent.Pool, ownsHandle: true);
    }

    /// <inheritdoc />
    public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged
    {
        string id = RequireBufId(dst);
        ReadOnlySpan<byte> raw = MemoryMarshal.AsBytes(src);
        _ = Call("copy_h2d", new JsonObject
        {
            ["dst"] = id,
            ["offset"] = dstOffsetBytes,
            ["data"] = SandboxPayloadCodec.EncodeBytes(raw),
        });
    }

    /// <inheritdoc />
    public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged
    {
        string id = RequireBufId(src);
        Span<byte> rawDst = MemoryMarshal.AsBytes(dst);
        JsonObject r = Call("copy_d2h", new JsonObject
        {
            ["src"] = id,
            ["offset"] = srcOffsetBytes,
            ["length"] = (ulong)rawDst.Length,
        });
        byte[] bytes = SandboxPayloadCodec.DecodeBytes(r["data"] as JsonObject);
        if (bytes.Length < rawDst.Length)
        {
            throw new InvalidDataException($"Host GPU copy_d2h returned {bytes.Length} bytes, expected {rawDst.Length}.");
        }
        bytes.AsSpan(0, rawDst.Length).CopyTo(rawDst);
    }

    /// <inheritdoc />
    public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) =>
        _ = Call("copy_d2d", new JsonObject
        {
            ["dst"] = RequireBufId(dst),
            ["src"] = RequireBufId(src),
            ["size"] = sizeBytes,
        });

    /// <inheritdoc />
    public void Sync() => _ = Call("sync");

    /// <inheritdoc />
    public IGpuEvent CreateEvent()
    {
        JsonObject r = Call("create_event");
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing event id.");
        return new RemoteGpuEvent(this, id, _deviceIndex);
    }

    /// <inheritdoc />
    public void RecordEvent(IGpuEvent gpuEvent)
    {
        if (gpuEvent is not RemoteGpuEvent re) throw new ArgumentException("Event does not belong to RemoteHostGpuComputeService.", nameof(gpuEvent));
        _ = Call("record_event_into", new JsonObject { ["id"] = re.RemoteId });
    }

    /// <inheritdoc />
    public IGpuEvent RecordEvent()
    {
        JsonObject r = Call("record_event");
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing event id.");
        return new RemoteGpuEvent(this, id, _deviceIndex);
    }

    /// <inheritdoc />
    public void WaitEvent(IGpuEvent gpuEvent)
    {
        if (gpuEvent is not RemoteGpuEvent re) throw new ArgumentException("Event does not belong to RemoteHostGpuComputeService.", nameof(gpuEvent));
        _ = Call("wait_event", new JsonObject { ["id"] = re.RemoteId });
    }

    /// <inheritdoc />
    public void ZeroBuffer(IGpuBuffer dst, ulong sizeBytes) =>
        _ = Call("zero", new JsonObject { ["dst"] = RequireBufId(dst), ["size"] = sizeBytes });

    /// <inheritdoc />
    public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) =>
        LoadWeightStoreInternal("load_safetensors", filePath, key32: default, tensorFilter);

    /// <inheritdoc />
    public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null) =>
        LoadWeightStoreInternal("load_gguf", filePath, key32: default, tensorFilter);

    /// <inheritdoc />
    public IGpuWeightStore LoadEncryptedSafeTensors(string filePath, ReadOnlySpan<byte> key32, Func<string, bool>? tensorFilter = null) =>
        LoadWeightStoreInternal("load_encrypted_safetensors", filePath, key32, tensorFilter);

    private RemoteGpuWeightStore LoadWeightStoreInternal(
        string op,
        string filePath,
        ReadOnlySpan<byte> key32,
        Func<string, bool>? tensorFilter)
    {
        var req = new JsonObject { ["file_path"] = filePath };
        if (!key32.IsEmpty) req["key_b64"] = Convert.ToBase64String(key32);
        // NOTE: tensorFilter delegates cannot cross processes; host loads the store and we filter exposed view if provided.
        JsonObject r = Call(op, req);
        return ParseWeightStore(r, tensorFilter);
    }

    private RemoteGpuWeightStore ParseWeightStore(JsonObject r, Func<string, bool>? tensorFilter)
    {
        string storeId = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing store id.");
        string fp = r["fingerprint"]?.GetValue<string>() ?? storeId;
        var infos = new Dictionary<string, GpuTensorInfo>(StringComparer.Ordinal);
        var bufIds = new Dictionary<string, string>(StringComparer.Ordinal);
        if (r["tensors"] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                if (n is not JsonObject to) continue;
                string name = to["name"]?.GetValue<string>() ?? string.Empty;
                if (name.Length == 0 || (tensorFilter is not null && !tensorFilter(name))) continue;
                var dtype = (GpuDType)(to["dtype"]?.GetValue<int>() ?? (int)GpuDType.F32);
                ulong byteLen = to["bytes"]?.GetValue<ulong>() ?? 0UL;
                string bid = to["buf_id"]?.GetValue<string>() ?? string.Empty;
                var shape = new List<long>();
                if (to["shape"] is JsonArray sa)
                {
                    foreach (JsonNode? dn in sa) shape.Add(dn?.GetValue<long>() ?? 0L);
                }
                infos[name] = new GpuTensorInfo(name, dtype, shape, byteLen);
                bufIds[name] = bid;
            }
        }
        return new RemoteGpuWeightStore(this, storeId, fp, infos, bufIds);
    }

    /// <inheritdoc />
    public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f)
    {
        JsonObject r = Call("load_lora", new JsonObject { ["path"] = loraPath, ["strength"] = strength });
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing lora patch id.");
        string fp = r["fingerprint"]?.GetValue<string>() ?? id;
        int maxRank = r["max_rank"]?.GetValue<int>() ?? 0;
        var layers = new HashSet<string>(StringComparer.Ordinal);
        if (r["layers"] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                if (n?.GetValue<string>() is { Length: > 0 } k) layers.Add(k);
            }
        }
        return new RemoteGpuWeightPatch(this, id, fp, strength, maxRank, layers);
    }

    /// <inheritdoc />
    public ITokenizerService LoadTokenizer(string pathOrDir)
    {
        JsonObject r = Call("load_tokenizer", new JsonObject { ["path"] = pathOrDir });
        string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing tokenizer id.");
        string tokId = r["tok_id"]?.GetValue<string>() ?? id;
        int vocabSize = r["vocab_size"]?.GetValue<int>() ?? 0;
        if (string.Equals(r["kind"]?.GetValue<string>(), "clip", StringComparison.Ordinal))
        {
            return new RemoteClipTokenizerService(
                this,
                id,
                tokId,
                vocabSize,
                r["bos"]?.GetValue<int>() ?? 0,
                r["eos"]?.GetValue<int>() ?? 0,
                r["pad"]?.GetValue<int>() ?? 0);
        }
        return new RemoteTokenizerService(this, id, tokId, vocabSize);
    }

    /// <inheritdoc />
    public IGpuPlanBuilder CreatePlanBuilder() => new RemoteGpuPlanBuilder(this);

    /// <inheritdoc />
    public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) =>
        _ = Call("sampler_f32_to_bf16", new JsonObject
        {
            ["src"] = RequireBufId(srcF32),
            ["dst"] = RequireBufId(dstBf16),
            ["count"] = count,
        });

    /// <inheritdoc />
    public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) =>
        _ = Call("sampler_euler_step", new JsonObject
        {
            ["x"] = RequireBufId(xF32),
            ["v_cond"] = RequireBufId(vCondBf16),
            ["v_uncond"] = OptionalBufId(vUncondBf16),
            ["cfg"] = cfgScale,
            ["dt"] = dt,
            ["count"] = count,
        });

    /// <inheritdoc />
    public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) =>
        _ = Call("sampler_scale_bf16", new JsonObject
        {
            ["src"] = RequireBufId(srcBf16),
            ["dst"] = RequireBufId(dstBf16),
            ["scale"] = scale,
            ["count"] = count,
        });

    /// <inheritdoc />
    public void SamplerLinearCombineF32(
        IGpuBuffer dstF32, IGpuBuffer aF32, float wa,
        IGpuBuffer? bF32, float wb, IGpuBuffer? cF32, float wc, long count) =>
        _ = Call("sampler_linear_combine", new JsonObject
        {
            ["dst"] = RequireBufId(dstF32),
            ["a"] = RequireBufId(aF32),
            ["wa"] = wa,
            ["b"] = OptionalBufId(bF32),
            ["wb"] = wb,
            ["c"] = OptionalBufId(cF32),
            ["wc"] = wc,
            ["count"] = count,
        });

    /// <inheritdoc />
    public IReadOnlyList<GpuDeviceInfo> GetAvailableDevices()
    {
        JsonObject r = Call("get_devices");
        var list = new List<GpuDeviceInfo>();
        if (r["devices"] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                if (n is not JsonObject d) continue;
                list.Add(new GpuDeviceInfo(
                    d["index"]?.GetValue<int>() ?? 0,
                    d["name"]?.GetValue<string>() ?? string.Empty,
                    d["major"]?.GetValue<int>() ?? 0,
                    d["minor"]?.GetValue<int>() ?? 0,
                    d["total"]?.GetValue<ulong>() ?? 0UL,
                    d["free"]?.GetValue<ulong>() ?? 0UL));
            }
        }
        return list;
    }

    /// <inheritdoc />
    public IGpuComputeService CreateForDevice(int deviceIndex) =>
        deviceIndex == _deviceIndex ? this : new RemoteHostGpuComputeService(_rpc, deviceIndex);

    /// <inheritdoc />
    public void UploadEncryptedWeightAead(
        IGpuBuffer dst, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key32, ReadOnlySpan<byte> nonce12, ReadOnlySpan<byte> tag16, int algorithm = 0)
    {
        _ = Call("upload_encrypted_aead", new JsonObject
        {
            ["dst"] = RequireBufId(dst),
            ["alg"] = algorithm,
            ["cipher"] = SandboxPayloadCodec.EncodeBytes(ciphertext),
            ["key"] = Convert.ToBase64String(key32),
            ["nonce"] = Convert.ToBase64String(nonce12),
            ["tag"] = Convert.ToBase64String(tag16),
        });
    }

    internal static string RequireBufId(IGpuBuffer buf) =>
        buf is RemoteGpuBuffer rb ? rb.RemoteId : throw new ArgumentException("Buffer does not belong to RemoteHostGpuComputeService.", nameof(buf));

    internal static string? OptionalBufId(IGpuBuffer? buf) => buf is null ? null : RequireBufId(buf);

    internal static string RequireStoreId(IGpuWeightStore store) =>
        store is RemoteGpuWeightStore rs ? rs.RemoteId : throw new ArgumentException("WeightStore does not belong to RemoteHostGpuComputeService.", nameof(store));

    internal static string RequirePatchId(IGpuWeightPatch patch) =>
        patch is RemoteGpuWeightPatch rp ? rp.RemoteId : throw new ArgumentException("WeightPatch does not belong to RemoteHostGpuComputeService.", nameof(patch));

    private sealed class RemoteGpuEvent(RemoteHostGpuComputeService owner, string id, int deviceIndex) : IGpuEvent
    {
        private bool _disposed;
        public string RemoteId => id;
        public int DeviceIndex => deviceIndex;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            owner.TryDisposeRemote("ev", id);
        }
    }

    private sealed class RemoteGpuBuffer(RemoteHostGpuComputeService owner, string id, ulong sizeBytes, GpuMemoryPool pool, bool ownsHandle) : IGpuBuffer
    {
        private bool _disposed;
        public string RemoteId => id;
        public ulong SizeBytes => sizeBytes;
        public GpuMemoryPool Pool => pool;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (ownsHandle) owner.TryDisposeRemote("buf", id);
        }
    }

    private sealed class RemoteGpuWeightStore(
        RemoteHostGpuComputeService owner,
        string id,
        string fingerprint,
        Dictionary<string, GpuTensorInfo> infos,
        Dictionary<string, string> bufIds) : IGpuWeightStore
    {
        private readonly Dictionary<string, RemoteGpuBuffer> _views = new(StringComparer.Ordinal);
        private bool _disposed;
        public string RemoteId => id;
        public string Fingerprint => fingerprint;
        public IReadOnlyCollection<string> TensorNames => infos.Keys;
        public bool HasWeight(string name) => infos.ContainsKey(name);
        public GpuTensorInfo GetTensorInfo(string name) => infos[name];
        public IGpuBuffer GetWeight(string name)
        {
            if (_views.TryGetValue(name, out RemoteGpuBuffer? cached)) return cached;
            GpuTensorInfo info = infos[name];
            var view = new RemoteGpuBuffer(owner, bufIds[name], info.ByteLength, GpuMemoryPool.Weight, ownsHandle: false);
            _views[name] = view;
            return view;
        }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            owner.TryDisposeRemote("store", id);
        }
    }

    private sealed class RemoteGpuWeightPatch(
        RemoteHostGpuComputeService owner,
        string id,
        string fingerprint,
        float strength,
        int maxRank,
        HashSet<string> layers) : IGpuWeightPatch
    {
        private bool _disposed;
        public string RemoteId => id;
        public string Fingerprint => fingerprint;
        public float Strength => strength;
        public int MaxRank => maxRank;
        public int LayerCount => layers.Count;
        public IReadOnlyCollection<string> LayerKeys => layers;
        public bool HasLayer(string baseLinearKey) => layers.Contains(baseLinearKey);
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            owner.TryDisposeRemote("patch", id);
        }
    }

    private sealed class RemoteTokenizerService(RemoteHostGpuComputeService owner, string id, string tokId, int vocabSize) : ITokenizerService
    {
        public string Id => tokId;
        public int VocabularySize => vocabSize;
        public IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true)
        {
            JsonObject r = owner.Call("tok_encode", new JsonObject { ["id"] = id, ["text"] = text, ["max_len"] = maxLength, ["special"] = addSpecialTokens });
            var arr = r["ids"] as JsonArray;
            if (arr is null) return [];
            int[] res = new int[arr.Count];
            for (int i = 0; i < arr.Count; i++) res[i] = arr[i]?.GetValue<int>() ?? 0;
            return res;
        }
        public string Decode(IReadOnlyList<int> tokenIds)
        {
            var arr = new JsonArray();
            foreach (int t in tokenIds) arr.Add(t);
            JsonObject r = owner.Call("tok_decode", new JsonObject { ["id"] = id, ["ids"] = arr });
            return r["text"]?.GetValue<string>() ?? string.Empty;
        }
    }

    private sealed class RemoteClipTokenizerService(
        RemoteHostGpuComputeService owner,
        string id,
        string tokId,
        int vocabSize,
        int bosTokenId,
        int eosTokenId,
        int padTokenId) : ITokenizerService, IClipTokenizerService
    {
        public string Id => tokId;
        public int VocabularySize => vocabSize;
        public int BosTokenId => bosTokenId;
        public int EosTokenId => eosTokenId;
        public int PadTokenId => padTokenId;

        public IReadOnlyList<int> Encode(string text, int maxLength = -1, bool addSpecialTokens = true)
        {
            JsonObject r = owner.Call("tok_encode", new JsonObject
            {
                ["id"] = id,
                ["text"] = text,
                ["max_len"] = maxLength,
                ["special"] = addSpecialTokens,
            });
            var arr = r["ids"] as JsonArray;
            if (arr is null) return [];
            int[] res = new int[arr.Count];
            for (int i = 0; i < arr.Count; i++) res[i] = arr[i]?.GetValue<int>() ?? 0;
            return res;
        }

        public IReadOnlyList<int> EncodeClip(string text, int sequenceLength = 77) =>
            Encode(text, sequenceLength, addSpecialTokens: true);

        public IReadOnlyList<int> EncodeClipContent(string text) =>
            Encode(text, maxLength: -1, addSpecialTokens: false);

        public string Decode(IReadOnlyList<int> tokenIds)
        {
            var arr = new JsonArray();
            foreach (int t in tokenIds) arr.Add(t);
            JsonObject r = owner.Call("tok_decode", new JsonObject { ["id"] = id, ["ids"] = arr });
            return r["text"]?.GetValue<string>() ?? string.Empty;
        }
    }

    private sealed class RemoteGpuPlan(RemoteHostGpuComputeService owner, string id, bool usingCudaGraph, int opCount) : IGpuPlan
    {
        private bool _disposed;
        public bool UsingCudaGraph => usingCudaGraph;
        public int OpCount => opCount;
        public void Run()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _ = owner.Call("plan_run", new JsonObject { ["id"] = id });
        }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            owner.TryDisposeRemote("plan", id);
        }
    }

    /// <summary>
    /// Batched control-plane Plan builder: records all <c>Add*</c> ops locally in the sandbox child with ZERO IPC
    /// overhead and sends ONE single <c>plan_compile</c> RPC to the Host's SINGLE CUDA Context on <see cref="Compile"/>.
    /// </summary>
    private sealed class RemoteGpuPlanBuilder(RemoteHostGpuComputeService owner) : IGpuPlanBuilder
    {
        private readonly JsonArray _ops = new();

        private void Add(string op, JsonObject args)
        {
            args["op"] = op;
            _ops.Add(args);
        }

        private static JsonArray BufArray(IReadOnlyList<IGpuBuffer> bufs)
        {
            var arr = new JsonArray();
            foreach (IGpuBuffer b in bufs) arr.Add(RequireBufId(b));
            return arr;
        }

        private static JsonArray IntArray(ReadOnlySpan<int> values)
        {
            var arr = new JsonArray();
            foreach (int v in values) arr.Add(v);
            return arr;
        }

        public void AddGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k, GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16, bool transA = false, bool transB = true, float alpha = 1f, float beta = 0f, int segmentId = 0) =>
            Add("gemm", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["c"] = RequireBufId(c), ["m"] = m, ["n"] = n, ["k"] = k, ["dtA"] = (int)dtA, ["dtB"] = (int)dtB, ["dtC"] = (int)dtC, ["tA"] = transA, ["tB"] = transB, ["alpha"] = alpha, ["beta"] = beta, ["seg"] = segmentId });

        public void AddRmsNorm(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y, int rows, int hiddenDim, float eps = 1e-6f, IGpuBuffer? shift = null, IGpuBuffer? scale = null, int segmentId = 0) =>
            Add("rmsnorm", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["y"] = RequireBufId(y), ["rows"] = rows, ["dim"] = hiddenDim, ["eps"] = eps, ["shift"] = OptionalBufId(shift), ["scale"] = OptionalBufId(scale), ["seg"] = segmentId });

        public void AddLayerNorm(IGpuBuffer x, IGpuBuffer y, int rows, int hiddenDim, float eps = 1e-6f, IGpuBuffer? weight = null, IGpuBuffer? bias = null, IGpuBuffer? shift = null, IGpuBuffer? scale = null, int segmentId = 0) =>
            Add("layernorm", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["rows"] = rows, ["dim"] = hiddenDim, ["eps"] = eps, ["w"] = OptionalBufId(weight), ["b"] = OptionalBufId(bias), ["shift"] = OptionalBufId(shift), ["scale"] = OptionalBufId(scale), ["seg"] = segmentId });

        public void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) =>
            Add("silu", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["n"] = count, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) =>
            Add("gelu", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["n"] = count, ["seg"] = segmentId });

        public void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) =>
            Add("tanh", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["n"] = count, ["seg"] = segmentId });

        public void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0) =>
            Add("swiglu", new JsonObject { ["g"] = RequireBufId(gate), ["u"] = RequireBufId(up), ["y"] = RequireBufId(y), ["n"] = count, ["seg"] = segmentId });

        public void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0) =>
            Add("geglu", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["y"] = RequireBufId(y), ["n"] = count, ["seg"] = segmentId });

        public void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) =>
            Add("add_bias", new JsonObject { ["x"] = RequireBufId(x), ["b"] = RequireBufId(bias), ["y"] = RequireBufId(y), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) =>
            Add("residual", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["y"] = RequireBufId(y), ["n"] = count, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0) =>
            Add("residual_gate", new JsonObject { ["x"] = RequireBufId(x), ["r"] = RequireBufId(residual), ["g"] = RequireBufId(gate), ["y"] = RequireBufId(y), ["rows"] = rows, ["dim"] = hiddenDim, ["seg"] = segmentId });

        public void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) =>
            Add("concat_seq", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["y"] = RequireBufId(y), ["na"] = countA, ["nb"] = countB, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0) =>
            Add("copy_submatrix", new JsonObject { ["src"] = RequireBufId(src), ["y"] = RequireBufId(y), ["rows"] = rows, ["cols"] = cols, ["stride"] = srcStrideCols, ["ro"] = srcRowOffset, ["co"] = srcColOffset, ["seg"] = segmentId });

        public void AddSplitQkv(IGpuBuffer qkv, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, int rows, int hiddenDim, int segmentId = 0) =>
            Add("split_qkv", new JsonObject { ["qkv"] = RequireBufId(qkv), ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["rows"] = rows, ["dim"] = hiddenDim, ["seg"] = segmentId });

        public void AddEmbedBf16(IGpuBuffer? tokenIdsI32, IGpuBuffer tableBf16, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int baseOffset = 0, int segmentId = 0) =>
            Add("embed_bf16", new JsonObject { ["ids"] = OptionalBufId(tokenIdsI32), ["tbl"] = RequireBufId(tableBf16), ["y"] = RequireBufId(yBf16), ["seq"] = seqLen, ["dim"] = hiddenDim, ["vocab"] = vocabSize, ["base"] = baseOffset, ["seg"] = segmentId });

        public void AddEmbedI8(IGpuBuffer tokenIdsI32, IGpuBuffer tableI8, IGpuBuffer rowScalesF32, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int segmentId = 0) =>
            Add("embed_i8", new JsonObject { ["ids"] = RequireBufId(tokenIdsI32), ["tbl"] = RequireBufId(tableI8), ["sc"] = RequireBufId(rowScalesF32), ["y"] = RequireBufId(yBf16), ["seq"] = seqLen, ["dim"] = hiddenDim, ["vocab"] = vocabSize, ["seg"] = segmentId });

        public void AddRope(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            Add("rope", new JsonObject { ["x"] = RequireBufId(x), ["cs"] = RequireBufId(cosSinTable), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["nh"] = numHeads, ["hd"] = headDim, ["seg"] = segmentId });

        public void AddRopeInterleaved(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            Add("rope_interleaved", new JsonObject { ["x"] = RequireBufId(x), ["cs"] = RequireBufId(cosSinTable), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["nh"] = numHeads, ["hd"] = headDim, ["seg"] = segmentId });

        public void AddSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            Add("sdpa", new JsonObject { ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["nh"] = numHeads, ["hd"] = headDim, ["seg"] = segmentId });

        public void AddSdpaMasked(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer? validSeqLenI32, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) =>
            Add("sdpa_masked", new JsonObject { ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["vl"] = OptionalBufId(validSeqLenI32), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["nh"] = numHeads, ["hd"] = headDim, ["seg"] = segmentId });

        public void AddGqaSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numQHeads, int numKvHeads, int headDim, bool isCausal = false, int segmentId = 0) =>
            Add("gqa_sdpa", new JsonObject { ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["nq"] = numQHeads, ["nkv"] = numKvHeads, ["hd"] = headDim, ["causal"] = isCausal, ["seg"] = segmentId });

        public void AddGqaAttnCache(IGpuBuffer qAndGate, IGpuBuffer kIn, IGpuBuffer vIn, IGpuBuffer qNormW, IGpuBuffer kNormW, IGpuBuffer kCache, IGpuBuffer vCache, IGpuBuffer y, int seqLen, int startPos, int capacity, bool isCausal = true, IGpuBuffer? posBufI32 = null, int segmentId = 0) =>
            Add("gqa_cache", new JsonObject { ["qg"] = RequireBufId(qAndGate), ["k"] = RequireBufId(kIn), ["v"] = RequireBufId(vIn), ["qn"] = RequireBufId(qNormW), ["kn"] = RequireBufId(kNormW), ["kc"] = RequireBufId(kCache), ["vc"] = RequireBufId(vCache), ["y"] = RequireBufId(y), ["seq"] = seqLen, ["sp"] = startPos, ["cap"] = capacity, ["causal"] = isCausal, ["pos"] = OptionalBufId(posBufI32), ["seg"] = segmentId });

        public void AddLogitsGemvBf16(IGpuBuffer xBf16, IGpuBuffer tableBf16, IGpuBuffer outBf16, int rows, int k, int segmentId = 0) =>
            Add("logits_gemv", new JsonObject { ["x"] = RequireBufId(xBf16), ["tbl"] = RequireBufId(tableBf16), ["y"] = RequireBufId(outBf16), ["rows"] = rows, ["k"] = k, ["seg"] = segmentId });

        public void AddCrossAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, float scale, IGpuBuffer? attnBias = null, int segmentId = 0) =>
            Add("cross_attn", new JsonObject { ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["y"] = RequireBufId(y), ["sq"] = seqQ, ["skv"] = seqKv, ["nh"] = numHeads, ["nkv"] = numKvHeads, ["hd"] = headDim, ["scale"] = scale, ["bias"] = OptionalBufId(attnBias), ["seg"] = segmentId });

        public void AddGroupNorm(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer y, int c, int h, int w, int numGroups = 32, bool applySilu = false, float eps = 1e-6f, int segmentId = 0) =>
            Add("groupnorm", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["b"] = RequireBufId(bias), ["y"] = RequireBufId(y), ["c"] = c, ["h"] = h, ["w_dim"] = w, ["g"] = numGroups, ["silu"] = applySilu, ["eps"] = eps, ["seg"] = segmentId });

        public void AddConv2d(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int h, int w, int kSize, int pad, int segmentId = 0) =>
            Add("conv2d", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["b"] = OptionalBufId(bias), ["y"] = RequireBufId(y), ["ci"] = cIn, ["co"] = cOut, ["h"] = h, ["w_dim"] = w, ["ks"] = kSize, ["pad"] = pad, ["seg"] = segmentId });

        public void AddConv2dStride2(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int h, int w, int segmentId = 0, int pad = 0) =>
            Add("conv2d_s2", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["b"] = OptionalBufId(bias), ["y"] = RequireBufId(y), ["ci"] = cIn, ["co"] = cOut, ["h"] = h, ["w_dim"] = w, ["pad"] = pad, ["seg"] = segmentId });

        public void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0) =>
            Add("upsample2x", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["c"] = c, ["h"] = h, ["w_dim"] = w, ["seg"] = segmentId });

        public void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0) =>
            Add("vae_attn", new JsonObject { ["q"] = RequireBufId(q), ["k"] = RequireBufId(k), ["v"] = RequireBufId(v), ["y"] = RequireBufId(y), ["c"] = c, ["sl"] = spatialLen, ["seg"] = segmentId });

        public void AddVaeResShortcut(IGpuBuffer x, IGpuBuffer y, int mode, int cIn, int cOut, int hIn, int wIn, int factorS, int factorT, int segmentId = 0) =>
            Add("vae_res_shortcut", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["mode"] = mode, ["ci"] = cIn, ["co"] = cOut, ["h"] = hIn, ["w_dim"] = wIn, ["fs"] = factorS, ["ft"] = factorT, ["seg"] = segmentId });

        public void AddNchwToNhwc(IGpuBuffer xNchw, IGpuBuffer yNhwc, int h, int w, int segmentId = 0) =>
            Add("nchw_to_nhwc", new JsonObject { ["x"] = RequireBufId(xNchw), ["y"] = RequireBufId(yNhwc), ["h"] = h, ["w_dim"] = w, ["seg"] = segmentId });

        public void AddNhwcToNchw(IGpuBuffer xNhwc, IGpuBuffer yNchw, int h, int w, int segmentId = 0) =>
            Add("nhwc_to_nchw", new JsonObject { ["x"] = RequireBufId(xNhwc), ["y"] = RequireBufId(yNchw), ["h"] = h, ["w_dim"] = w, ["seg"] = segmentId });

        public void AddConv1d(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int length, int kSize, int stride = 1, int pad = 0, int dilation = 1, bool applyGelu = false, GpuDType dtype = GpuDType.Bf16, int segmentId = 0) =>
            Add("conv1d", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["b"] = OptionalBufId(bias), ["y"] = RequireBufId(y), ["ci"] = cIn, ["co"] = cOut, ["len"] = length, ["ks"] = kSize, ["st"] = stride, ["pad"] = pad, ["dil"] = dilation, ["gelu"] = applyGelu, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddConv3dCausal(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int tLen, int h, int w, int kt, int kh, int kw, int padH = 1, int padW = 1, int segmentId = 0) =>
            Add("conv3d_causal", new JsonObject { ["x"] = RequireBufId(x), ["w"] = RequireBufId(weight), ["b"] = OptionalBufId(bias), ["y"] = RequireBufId(y), ["ci"] = cIn, ["co"] = cOut, ["t"] = tLen, ["h"] = h, ["w_dim"] = w, ["kt"] = kt, ["kh"] = kh, ["kw"] = kw, ["ph"] = padH, ["pw"] = padW, ["seg"] = segmentId });

        public void AddSnake(IGpuBuffer x, IGpuBuffer alpha, IGpuBuffer y, int channels, int length, int segmentId = 0) =>
            Add("snake", new JsonObject { ["x"] = RequireBufId(x), ["a"] = RequireBufId(alpha), ["y"] = RequireBufId(y), ["c"] = channels, ["len"] = length, ["seg"] = segmentId });

        public void AddConvRotLinear(IGpuWeightStore weights, string prefix, IGpuBuffer x, IGpuBuffer y, IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32, int rows, int inDim, int outDim, int segmentId = 0, bool hasBias = true) =>
            Add("convrot_linear", new JsonObject { ["st"] = RequireStoreId(weights), ["pfx"] = prefix, ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["ai8"] = RequireBufId(actI8), ["asc"] = RequireBufId(actScale), ["g32"] = RequireBufId(gemmI32), ["rows"] = rows, ["idim"] = inDim, ["odim"] = outDim, ["bias"] = hasBias, ["seg"] = segmentId });

        public void AddDequantQ4KM(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, int segmentId = 0) =>
            Add("dequant_q4km", new JsonObject { ["src"] = RequireBufId(blocksU8), ["y"] = RequireBufId(outBf16), ["nb"] = numBlocks, ["seg"] = segmentId });

        public void AddDequantGguf(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, GgufQuantType quantType, int segmentId = 0) =>
            Add("dequant_gguf", new JsonObject { ["src"] = RequireBufId(blocksU8), ["y"] = RequireBufId(outBf16), ["nb"] = numBlocks, ["qt"] = (int)quantType, ["seg"] = segmentId });

        public void AddDequantFp8(IGpuBuffer srcFp8, IGpuBuffer? scaleF32, IGpuBuffer outBf16, int rows, int cols, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, int segmentId = 0) =>
            Add("dequant_fp8", new JsonObject { ["src"] = RequireBufId(srcFp8), ["sc"] = OptionalBufId(scaleF32), ["y"] = RequireBufId(outBf16), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)fp8DType, ["sm"] = scaleMode, ["seg"] = segmentId });

        public void AddFp8Gemm(IGpuBuffer aFp8, IGpuBuffer bFp8, IGpuBuffer cOut, int m, int n, int k, GpuDType dtypeA = GpuDType.Fp8E4M3, GpuDType dtypeB = GpuDType.Fp8E4M3, GpuDType dtypeC = GpuDType.Bf16, IGpuBuffer? aScaleF32 = null, IGpuBuffer? bScaleF32 = null, float alpha = 1f, float beta = 0f, bool fastAccum = true, int segmentId = 0) =>
            Add("fp8_gemm", new JsonObject { ["a"] = RequireBufId(aFp8), ["b"] = RequireBufId(bFp8), ["c"] = RequireBufId(cOut), ["m"] = m, ["n"] = n, ["k"] = k, ["dtA"] = (int)dtypeA, ["dtB"] = (int)dtypeB, ["dtC"] = (int)dtypeC, ["as"] = OptionalBufId(aScaleF32), ["bs"] = OptionalBufId(bScaleF32), ["alpha"] = alpha, ["beta"] = beta, ["fa"] = fastAccum, ["seg"] = segmentId });

        public void AddQuantFp8(IGpuBuffer srcBf16, IGpuBuffer outFp8, IGpuBuffer outScaleF32, int rows, int cols, int segmentId = 0) =>
            Add("quant_fp8", new JsonObject { ["src"] = RequireBufId(srcBf16), ["y"] = RequireBufId(outFp8), ["sc"] = RequireBufId(outScaleF32), ["rows"] = rows, ["cols"] = cols, ["seg"] = segmentId });

        public void AddFusedW8A16Fp8Gemm(IGpuBuffer aBf16, IGpuBuffer bFp8, IGpuBuffer? bScaleF32, IGpuBuffer cBf16, int m, int n, int k, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, float alpha = 1f, float beta = 0f, int segmentId = 0) =>
            Add("fused_w8a16_fp8", new JsonObject { ["a"] = RequireBufId(aBf16), ["b"] = RequireBufId(bFp8), ["bs"] = OptionalBufId(bScaleF32), ["c"] = RequireBufId(cBf16), ["m"] = m, ["n"] = n, ["k"] = k, ["dt"] = (int)fp8DType, ["sm"] = scaleMode, ["alpha"] = alpha, ["beta"] = beta, ["seg"] = segmentId });

        public void AddW4A16Gemm(IGpuBuffer aBf16, IGpuBuffer qweightU32, IGpuBuffer scalesBf16, IGpuBuffer? qzerosU32, IGpuBuffer cBf16, int m, int n, int k, int groupSize = 128, int format = 0, int segmentId = 0) =>
            Add("w4a16_gemm", new JsonObject { ["a"] = RequireBufId(aBf16), ["qw"] = RequireBufId(qweightU32), ["sc"] = RequireBufId(scalesBf16), ["qz"] = OptionalBufId(qzerosU32), ["c"] = RequireBufId(cBf16), ["m"] = m, ["n"] = n, ["k"] = k, ["gs"] = groupSize, ["fmt"] = format, ["seg"] = segmentId });

        public void AddSvdqInt4DequantBf16(IGpuBuffer qweightI8, IGpuBuffer wscalesBf16, IGpuBuffer? smoothFactorBf16, IGpuBuffer outBf16, int rows, int cols, int groupSize = 64, int segmentId = 0) =>
            Add("svdq_int4", new JsonObject { ["qw"] = RequireBufId(qweightI8), ["sc"] = RequireBufId(wscalesBf16), ["sm"] = OptionalBufId(smoothFactorBf16), ["y"] = RequireBufId(outBf16), ["rows"] = rows, ["cols"] = cols, ["gs"] = groupSize, ["seg"] = segmentId });

        public void AddDequantI8(IGpuBuffer weightI8, IGpuBuffer rowScalesF32, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0) =>
            Add("dequant_i8", new JsonObject { ["w"] = RequireBufId(weightI8), ["sc"] = RequireBufId(rowScalesF32), ["y"] = RequireBufId(outBuf), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)outDType, ["seg"] = segmentId });

        public void AddDequantW4A8(IGpuBuffer weightPackedU8, IGpuBuffer codebookF32, IGpuBuffer sChannelF32, IGpuBuffer sRelFp8, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0) =>
            Add("dequant_w4a8", new JsonObject { ["w"] = RequireBufId(weightPackedU8), ["cb"] = RequireBufId(codebookF32), ["sc"] = RequireBufId(sChannelF32), ["sr"] = RequireBufId(sRelFp8), ["y"] = RequireBufId(outBuf), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)outDType, ["seg"] = segmentId });

        public void AddLoraLinearBypass(IGpuWeightPatch patch, string baseLinearKey, IGpuBuffer xBf16, IGpuBuffer yBf16, IGpuBuffer loraMidBf16, int rows, int segmentId = 0) =>
            Add("lora_bypass", new JsonObject { ["p"] = RequirePatchId(patch), ["key"] = baseLinearKey, ["x"] = RequireBufId(xBf16), ["y"] = RequireBufId(yBf16), ["mid"] = RequireBufId(loraMidBf16), ["rows"] = rows, ["seg"] = segmentId });


        public void AddTranspose2d(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.Bf16, GpuDType? outDtype = null, int segmentId = 0) =>
            Add("transpose_2d", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)dtype, ["odt"] = (int)(outDtype ?? dtype), ["seg"] = segmentId });

        public void AddBroadcastAddCh(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int channels, int hw, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Add("broadcast_add_ch", new JsonObject { ["x"] = RequireBufId(x), ["bias"] = RequireBufId(bias), ["y"] = RequireBufId(y), ["ch"] = channels, ["hw"] = hw, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddCast(IGpuBuffer src, IGpuBuffer dst, long count, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) =>
            Add("cast", new JsonObject { ["src"] = RequireBufId(src), ["dst"] = RequireBufId(dst), ["n"] = count, ["in_dt"] = (int)inDtype, ["out_dt"] = (int)outDtype, ["seg"] = segmentId });

        public void AddElemBinaryBc(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rows, int cols, int opCode, int bcMode, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Add("elem_binary_bc", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["y"] = RequireBufId(y), ["rows"] = rows, ["cols"] = cols, ["op"] = opCode, ["bc"] = bcMode, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddCopy(IGpuBuffer src, IGpuBuffer dst, ulong bytes, int segmentId = 0) =>
            Add("copy", new JsonObject { ["src"] = RequireBufId(src), ["dst"] = RequireBufId(dst), ["bytes"] = bytes, ["seg"] = segmentId });

        public void AddSoftmax(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Add("softmax", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["rows"] = rows, ["cols"] = cols, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddPermute(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> perm, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) =>
            Add("permute", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["rank"] = rank, ["in_shape"] = IntArray(inShape), ["perm"] = IntArray(perm), ["in_dt"] = (int)inDtype, ["out_dt"] = (int)outDtype, ["seg"] = segmentId });

        public void AddSlice(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> outShape, ReadOnlySpan<int> starts, ReadOnlySpan<int> steps, GpuDType dtype, int segmentId = 0) =>
            Add("slice", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["rank"] = rank, ["in_shape"] = IntArray(inShape), ["out_shape"] = IntArray(outShape), ["starts"] = IntArray(starts), ["steps"] = IntArray(steps), ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddElemBinaryNd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rank, ReadOnlySpan<int> aShape, ReadOnlySpan<int> bShape, ReadOnlySpan<int> outShape, int opCode, GpuDType dtype = GpuDType.F32, int segmentId = 0) =>
            Add("elem_binary_nd", new JsonObject { ["a"] = RequireBufId(a), ["b"] = RequireBufId(b), ["y"] = RequireBufId(y), ["rank"] = rank, ["a_shape"] = IntArray(aShape), ["b_shape"] = IntArray(bShape), ["out_shape"] = IntArray(outShape), ["op"] = opCode, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddSincosEmbedding(IGpuBuffer positionsF32, IGpuBuffer outF32, int count, int embeddingDim, bool flipSinToCos = true, int segmentId = 0) =>
            Add("sincos_embedding", new JsonObject { ["x"] = RequireBufId(positionsF32), ["y"] = RequireBufId(outF32), ["count"] = count, ["dim"] = embeddingDim, ["flip"] = flipSinToCos, ["seg"] = segmentId });

        public void AddQuickGelu(IGpuBuffer x, IGpuBuffer y, long count, GpuDType dtype = GpuDType.Bf16, int segmentId = 0) =>
            Add("quick_gelu", new JsonObject { ["x"] = RequireBufId(x), ["y"] = RequireBufId(y), ["n"] = count, ["dt"] = (int)dtype, ["seg"] = segmentId });

        public void AddCustomOp(string opName, IReadOnlyList<IGpuBuffer> buffers, ReadOnlySpan<byte> userData = default, int segmentId = 0) =>
            Add("custom_op", new JsonObject { ["name"] = opName, ["bufs"] = BufArray(buffers), ["ud"] = userData.IsEmpty ? null : Convert.ToBase64String(userData), ["seg"] = segmentId });

        public void AddPtxKernel(string moduleId, string kernelName, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint sharedMemBytes, IReadOnlyList<IGpuBuffer> buffers, ReadOnlySpan<byte> scalarArgs = default, ReadOnlySpan<uint> scalarArgSizes = default, int segmentId = 0)
        {
            var sizesArr = new JsonArray();
            foreach (uint sz in scalarArgSizes) sizesArr.Add(sz);
            Add("ptx_kernel", new JsonObject { ["mid"] = moduleId, ["kname"] = kernelName, ["gx"] = gridX, ["gy"] = gridY, ["gz"] = gridZ, ["bx"] = blockX, ["by"] = blockY, ["bz"] = blockZ, ["smem"] = sharedMemBytes, ["bufs"] = BufArray(buffers), ["sargs"] = scalarArgs.IsEmpty ? null : Convert.ToBase64String(scalarArgs), ["ssizes"] = sizesArr, ["seg"] = segmentId });
        }

        public IGpuPlan Compile(bool enableCudaGraph = true)
        {
            JsonObject r = owner.Call("plan_compile", new JsonObject
            {
                ["enable_cuda_graph"] = enableCudaGraph,
                ["ops"] = _ops.DeepClone(),
            });
            string id = r["id"]?.GetValue<string>() ?? throw new InvalidDataException("Missing compiled plan id.");
            bool usingGraph = r["using_cuda_graph"]?.GetValue<bool>() == true;
            int opCount = r["op_count"]?.GetValue<int>() ?? _ops.Count;
            return new RemoteGpuPlan(owner, id, usingGraph, opCount);
        }

        public void Dispose() { }
    }
}
