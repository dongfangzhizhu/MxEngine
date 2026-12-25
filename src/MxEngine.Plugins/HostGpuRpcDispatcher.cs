using System.Text.Json.Nodes;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;

namespace MxEngine.Plugins;

/// <summary>
/// Host-side Data-Plane executor handling reverse-RPC calls from an out-of-process <see cref="RemoteHostGpuComputeService"/>
/// on the Host's <b>SINGLE</b> <see cref="IGpuComputeService"/> / CUDA Context and global VRAM arbiter (Audit I04).
/// Automatically tracks and releases every GPU buffer, weight store, LoRA patch, and compiled CUDA Graph Plan
/// allocated by that child process on <see cref="Dispose"/> (guaranteeing zero VRAM leaks even if a child plugin crashes).
/// </summary>
internal sealed class HostGpuRpcDispatcher : IDisposable
{
    private static readonly StringComparison PathComparison = PlatformServices.PathComparison;

    private readonly IGpuComputeService _hostGpu;
    private readonly string _pluginId;
    private readonly SandboxResourceQuota _quota;
    private readonly string[] _normalizedAllowedRoots;
    private readonly int[] _allowedPhysicalDevices;
    private readonly Dictionary<int, IGpuComputeService> _deviceServices = new();
    private readonly Dictionary<string, IGpuBuffer> _buffers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ulong> _ownedBufferSizes = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IGpuWeightStore> _stores = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ulong> _storeSizes = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IGpuWeightPatch> _patches = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ulong> _patchSizes = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IGpuPlan> _plans = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ITokenizerService> _tokenizers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IGpuEvent> _events = new(StringComparer.Ordinal);
    private ulong _trackedVramBytes;
    private int _seq;
    private long _callsExecuted;
    private bool _disposed;

    public HostGpuRpcDispatcher(IGpuComputeService hostGpu, string pluginId = "plugin", SandboxResourceQuota? quota = null)
    {
        _hostGpu = hostGpu ?? throw new ArgumentNullException(nameof(hostGpu));
        _pluginId = string.IsNullOrWhiteSpace(pluginId) ? "plugin" : pluginId;
        _quota = quota ?? SandboxResourceQuota.Default;
        _normalizedAllowedRoots = NormalizeRoots(_quota.AllowedAssetRoots);
        _allowedPhysicalDevices = NormalizeAllowedDevices(_quota.AllowedDeviceIndices, _hostGpu.DeviceIndex);
        _deviceServices[_hostGpu.DeviceIndex] = _hostGpu;
    }

    private static int[] NormalizeAllowedDevices(IReadOnlyList<int>? allowed, int defaultDevice)
    {
        if (allowed is null || allowed.Count == 0) return [defaultDevice];
        var list = new List<int>(allowed.Count);
        foreach (int dev in allowed)
        {
            if (dev >= 0 && !list.Contains(dev)) list.Add(dev);
        }
        return list.Count > 0 ? list.ToArray() : [defaultDevice];
    }

    public long CallsExecuted => Volatile.Read(ref _callsExecuted);
    public ulong TrackedVramBytes => Volatile.Read(ref _trackedVramBytes);

    private static string[] NormalizeRoots(IReadOnlyList<string>? rawRoots)
    {
        if (rawRoots is null || rawRoots.Count == 0) return [];
        var list = new List<string>(rawRoots.Count);
        foreach (string raw in rawRoots)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;
            string full = PlatformServices.ResolveRealPath(raw.Trim());
            if (!full.EndsWith(Path.DirectorySeparatorChar)) full += Path.DirectorySeparatorChar;
            list.Add(full);
        }
        return list.ToArray();
    }

    /// <summary>
    /// Zero-trust filesystem boundary check (Audit P0-1, J02): rejects NUL bytes, resolves ALL parent-directory
    /// symlinks and NTFS junction points via <see cref="PlatformServices.ResolveRealPath"/>, and enforces strict
    /// containment inside <see cref="SandboxResourceQuota.AllowedAssetRoots"/> whenever enabled (default: enabled).
    /// </summary>
    private string ValidateAssetPath(string rawPath, string op)
    {
        if (string.IsNullOrWhiteSpace(rawPath) || rawPath.Contains('\0', StringComparison.Ordinal))
        {
            throw new UnauthorizedAccessException($"[{_pluginId}] Rejected invalid asset path in '{op}'.");
        }
        string full = Path.GetFullPath(rawPath);
        string resolved = PlatformServices.ResolveRealPath(full);

        bool enforce = _quota.EnforceAssetRootWhitelist || _normalizedAllowedRoots.Length > 0;
        if (!enforce) return resolved;

        if (_normalizedAllowedRoots.Length == 0)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] Asset access denied in '{op}': AllowedAssetRoots whitelist is empty.");
        }

        foreach (string root in _normalizedAllowedRoots)
        {
            string rootTrimmed = root.TrimEnd(Path.DirectorySeparatorChar);
            if (string.Equals(resolved, rootTrimmed, PathComparison) ||
                resolved.StartsWith(root, PathComparison))
            {
                return resolved;
            }
        }
        throw new UnauthorizedAccessException(
            $"[{_pluginId}] Path traversal blocked in '{op}': '{rawPath}' (resolved '{resolved}') is outside AllowedAssetRoots.");
    }

    private void ReserveVramQuota(ulong addBytes, string op)
    {
        if (_quota.MaxVramBytes == 0) return;
        ulong next = checked(_trackedVramBytes + addBytes);
        if (next > _quota.MaxVramBytes)
        {
            throw new InvalidOperationException(
                $"[{_pluginId}] ResourceExhausted in '{op}': requested {addBytes:N0} bytes would exceed plugin VRAM quota " +
                $"({next:N0} > {_quota.MaxVramBytes:N0} bytes).");
        }
    }

    private void EnforceBufferCountQuota(string op)
    {
        if (_quota.MaxLiveBuffers > 0 && _ownedBufferSizes.Count >= _quota.MaxLiveBuffers)
        {
            throw new InvalidOperationException(
                $"[{_pluginId}] ResourceExhausted in '{op}': live buffer limit ({_quota.MaxLiveBuffers}) exceeded.");
        }
    }

    private void EnforcePlanCountQuota(string op)
    {
        if (_quota.MaxCompiledPlans > 0 && _plans.Count >= _quota.MaxCompiledPlans)
        {
            throw new InvalidOperationException(
                $"[{_pluginId}] ResourceExhausted in '{op}': compiled plan limit ({_quota.MaxCompiledPlans}) exceeded.");
        }
    }

    private void EnforceStoreCountQuota(string op)
    {
        if (_quota.MaxWeightStores > 0 && _stores.Count >= _quota.MaxWeightStores)
        {
            throw new InvalidOperationException(
                $"[{_pluginId}] ResourceExhausted in '{op}': weight store limit ({_quota.MaxWeightStores}) exceeded.");
        }
    }

    private string NextId(string prefix) => $"{prefix}_{++_seq}";

    private IGpuComputeService ResolveGpu(JsonObject req)
    {
        // Audit P0-2: Capability-based virtual-to-physical device remapping & whitelist enforcement.
        // Never blindly trust untrusted child RPC device_index or allow cross-GPU privilege escalation!
        int virtualDev = req["device_index"]?.GetValue<int>() ?? 0;
        if (virtualDev < 0 || virtualDev >= _allowedPhysicalDevices.Length)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: device_index {virtualDev} is outside allowed sandbox devices [0..{_allowedPhysicalDevices.Length - 1}].");
        }
        int physicalDev = _allowedPhysicalDevices[virtualDev];
        if (!_deviceServices.TryGetValue(physicalDev, out IGpuComputeService? svc))
        {
            svc = _hostGpu.CreateForDevice(physicalDev);
            _deviceServices[physicalDev] = svc;
        }
        return svc;
    }

    private IGpuBuffer GetBuf(JsonObject req, string field)
    {
        string id = req[field]?.GetValue<string>() ?? throw new InvalidDataException($"Missing buffer field '{field}'.");
        return _buffers.TryGetValue(id, out IGpuBuffer? b) ? b : throw new KeyNotFoundException($"Unknown remote GPU buffer '{id}'.");
    }

    private IGpuBuffer? GetOptBuf(JsonObject req, string field)
    {
        string? id = req[field]?.GetValue<string>();
        if (string.IsNullOrEmpty(id)) return null;
        return _buffers.TryGetValue(id, out IGpuBuffer? b) ? b : throw new KeyNotFoundException($"Unknown remote GPU buffer '{id}'.");
    }

    private List<IGpuBuffer> GetBufList(JsonObject req, string field)
    {
        var list = new List<IGpuBuffer>();
        if (req[field] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                string id = n?.GetValue<string>() ?? string.Empty;
                list.Add(_buffers[id]);
            }
        }
        return list;
    }

    public JsonObject Dispatch(JsonObject req)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Interlocked.Increment(ref _callsExecuted);
        var resp = new JsonObject();
        try
        {
            string op = req["op"]?.GetValue<string>() ?? string.Empty;
            IGpuComputeService gpu = ResolveGpu(req);

            switch (op)
            {
                case "vram_status":
                {
                    GpuVramStatus st = gpu.GetVramStatus();
                    resp["total_budget"] = st.TotalBudgetBytes;
                    resp["weight_bytes"] = st.WeightPoolBytes;
                    resp["act_bytes"] = st.ActivationPoolBytes;
                    resp["pinned_bytes"] = st.PinnedPoolBytes;
                    resp["avail_bytes"] = st.AvailableBytes;
                    break;
                }
                case "request_headroom":
                {
                    ulong reqBytes = req["required_bytes"]?.GetValue<ulong>() ?? 0UL;
                    resp["avail_bytes"] = gpu.RequestVramHeadroom(reqBytes);
                    break;
                }
                case "alloc":
                {
                    var pool = (GpuMemoryPool)(req["pool"]?.GetValue<int>() ?? (int)GpuMemoryPool.Activation);
                    ulong size = req["size"]?.GetValue<ulong>() ?? 0UL;
                    EnforceBufferCountQuota("alloc");
                    ReserveVramQuota(size, "alloc");
                    IGpuBuffer buf = gpu.Alloc(pool, size);
                    string id = NextId("b");
                    _buffers[id] = buf;
                    _ownedBufferSizes[id] = size;
                    _trackedVramBytes += size;
                    resp["id"] = id;
                    break;
                }
                case "slice":
                {
                    EnforceBufferCountQuota("slice");
                    IGpuBuffer parent = GetBuf(req, "parent");
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    ulong size = req["size"]?.GetValue<ulong>() ?? 0UL;
                    IGpuBuffer view = gpu.Slice(parent, offset, size);
                    string id = NextId("b");
                    _buffers[id] = view;
                    _ownedBufferSizes[id] = 0UL; // zero-copy view does not consume extra VRAM
                    resp["id"] = id;
                    break;
                }
                case "copy_h2d":
                {
                    IGpuBuffer dst = GetBuf(req, "dst");
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    byte[] data = SandboxPayloadCodec.DecodeBytes(req["data"] as JsonObject);
                    gpu.CopyH2D<byte>(dst, data, offset);
                    break;
                }
                case "copy_d2h":
                {
                    IGpuBuffer src = GetBuf(req, "src");
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    int len = checked((int)(req["length"]?.GetValue<ulong>() ?? 0UL));
                    byte[] host = new byte[len];
                    gpu.CopyD2H<byte>(host, src, offset);
                    resp["data"] = SandboxPayloadCodec.EncodeBytes(host);
                    break;
                }
                case "copy_d2d":
                {
                    gpu.CopyD2D(GetBuf(req, "dst"), GetBuf(req, "src"), req["size"]?.GetValue<ulong>() ?? 0UL);
                    break;
                }
                case "sync":
                    gpu.Sync();
                    break;
                case "create_event":
                {
                    IGpuEvent ev = gpu.CreateEvent();
                    string id = NextId("ev");
                    _events[id] = ev;
                    resp["id"] = id;
                    break;
                }
                case "record_event_into":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    gpu.RecordEvent(_events[id]);
                    break;
                }
                case "record_event":
                {
                    IGpuEvent ev = gpu.RecordEvent();
                    string id = NextId("ev");
                    _events[id] = ev;
                    resp["id"] = id;
                    break;
                }
                case "wait_event":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    gpu.WaitEvent(_events[id]);
                    break;
                }
                case "zero":
                    gpu.ZeroBuffer(GetBuf(req, "dst"), req["size"]?.GetValue<ulong>() ?? 0UL);
                    break;
                case "load_safetensors":
                case "load_gguf":
                case "load_encrypted_safetensors":
                {
                    EnforceStoreCountQuota(op);
                    string filePath = ValidateAssetPath(req["file_path"]?.GetValue<string>() ?? string.Empty, op);
                    if (File.Exists(filePath))
                    {
                        ReserveVramQuota((ulong)new FileInfo(filePath).Length, op);
                    }
                    IGpuWeightStore store = op switch
                    {
                        "load_gguf" => gpu.LoadGguf(filePath),
                        "load_encrypted_safetensors" => gpu.LoadEncryptedSafeTensors(filePath, Convert.FromBase64String(req["key_b64"]?.GetValue<string>() ?? string.Empty)),
                        _ => gpu.LoadSafeTensors(filePath),
                    };
                    string storeId = NextId("st");
                    _stores[storeId] = store;
                    ulong storeBytes = 0;
                    var arr = new JsonArray();
                    foreach (string name in store.TensorNames)
                    {
                        GpuTensorInfo info = store.GetTensorInfo(name);
                        IGpuBuffer wbuf = store.GetWeight(name);
                        string bid = NextId("wb");
                        _buffers[bid] = wbuf;
                        storeBytes += info.ByteLength;
                        var shapeArr = new JsonArray();
                        foreach (long d in info.Shape) shapeArr.Add(d);
                        arr.Add(new JsonObject
                        {
                            ["name"] = name,
                            ["dtype"] = (int)info.DType,
                            ["bytes"] = info.ByteLength,
                            ["buf_id"] = bid,
                            ["shape"] = shapeArr,
                        });
                    }
                    _storeSizes[storeId] = storeBytes;
                    _trackedVramBytes += storeBytes;
                    resp["id"] = storeId;
                    resp["fingerprint"] = store.Fingerprint;
                    resp["tensors"] = arr;
                    break;
                }
                case "load_lora":
                {
                    string path = ValidateAssetPath(req["path"]?.GetValue<string>() ?? string.Empty, "load_lora");
                    ulong fileBytes = File.Exists(path) ? (ulong)new FileInfo(path).Length : 0UL;
                    if (fileBytes > 0)
                    {
                        ReserveVramQuota(fileBytes, "load_lora");
                    }
                    float strength = req["strength"]?.GetValue<float>() ?? 1.0f;
                    IGpuWeightPatch patch = gpu.LoadLoraPatch(path, strength);
                    string id = NextId("lp");
                    _patches[id] = patch;
                    _patchSizes[id] = fileBytes;
                    _trackedVramBytes += fileBytes;
                    // Audit J02: return ALL real adapted layer keys so sandboxed plugins' patch.HasLayer(...) works 100%!
                    var layersArr = new JsonArray();
                    foreach (string layerKey in patch.LayerKeys)
                    {
                        layersArr.Add(layerKey);
                    }
                    resp["id"] = id;
                    resp["fingerprint"] = patch.Fingerprint;
                    resp["max_rank"] = patch.MaxRank;
                    resp["layers"] = layersArr;
                    break;
                }
                case "load_tokenizer":
                {
                    string path = ValidateAssetPath(req["path"]?.GetValue<string>() ?? string.Empty, "load_tokenizer");
                    ITokenizerService tok = gpu.LoadTokenizer(path);
                    string id = NextId("tk");
                    _tokenizers[id] = tok;
                    resp["id"] = id;
                    resp["tok_id"] = tok.Id;
                    resp["vocab_size"] = tok.VocabularySize;
                    break;
                }
                case "tok_encode":
                {
                    ITokenizerService tok = _tokenizers[req["id"]?.GetValue<string>() ?? string.Empty];
                    IReadOnlyList<int> ids = tok.Encode(
                        req["text"]?.GetValue<string>() ?? string.Empty,
                        req["max_len"]?.GetValue<int>() ?? -1,
                        req["special"]?.GetValue<bool>() != false);
                    var arr = new JsonArray();
                    foreach (int t in ids) arr.Add(t);
                    resp["ids"] = arr;
                    break;
                }
                case "tok_decode":
                {
                    ITokenizerService tok = _tokenizers[req["id"]?.GetValue<string>() ?? string.Empty];
                    var arr = req["ids"] as JsonArray;
                    int[] ids = new int[arr?.Count ?? 0];
                    if (arr is not null)
                    {
                        for (int i = 0; i < arr.Count; i++) ids[i] = arr[i]?.GetValue<int>() ?? 0;
                    }
                    resp["text"] = tok.Decode(ids);
                    break;
                }
                case "plan_compile":
                {
                    EnforcePlanCountQuota("plan_compile");
                    bool enableGraph = req["enable_cuda_graph"]?.GetValue<bool>() != false;
                    using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
                    if (req["ops"] is JsonArray opsArr)
                    {
                        foreach (JsonNode? n in opsArr)
                        {
                            if (n is JsonObject o) ReplayOp(pb, o);
                        }
                    }
                    IGpuPlan plan = pb.Compile(enableGraph);
                    string id = NextId("pl");
                    _plans[id] = plan;
                    resp["id"] = id;
                    resp["using_cuda_graph"] = plan.UsingCudaGraph;
                    resp["op_count"] = plan.OpCount;
                    break;
                }
                case "plan_run":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    _plans[id].Run();
                    break;
                }
                case "sampler_f32_to_bf16":
                    gpu.SamplerF32ToBf16(GetBuf(req, "src"), GetBuf(req, "dst"), req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_euler_step":
                    gpu.SamplerEulerStep(GetBuf(req, "x"), GetBuf(req, "v_cond"), GetOptBuf(req, "v_uncond"), req["cfg"]?.GetValue<float>() ?? 1f, req["dt"]?.GetValue<float>() ?? 0f, req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_scale_bf16":
                    gpu.SamplerScaleBf16(GetBuf(req, "src"), GetBuf(req, "dst"), req["scale"]?.GetValue<float>() ?? 1f, req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_linear_combine":
                    gpu.SamplerLinearCombineF32(GetBuf(req, "dst"), GetBuf(req, "a"), req["wa"]?.GetValue<float>() ?? 1f, GetOptBuf(req, "b"), req["wb"]?.GetValue<float>() ?? 0f, GetOptBuf(req, "c"), req["wc"]?.GetValue<float>() ?? 0f, req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "get_devices":
                {
                    var arr = new JsonArray();
                    IReadOnlyList<GpuDeviceInfo> allDevs = _hostGpu.GetAvailableDevices();
                    for (int vIdx = 0; vIdx < _allowedPhysicalDevices.Length; vIdx++)
                    {
                        int physIdx = _allowedPhysicalDevices[vIdx];
                        GpuDeviceInfo? match = null;
                        foreach (GpuDeviceInfo d in allDevs)
                        {
                            if (d.DeviceIndex == physIdx) { match = d; break; }
                        }
                        if (match is not null)
                        {
                            arr.Add(new JsonObject
                            {
                                ["index"] = vIdx,
                                ["name"] = match.Name,
                                ["major"] = match.ComputeMajor,
                                ["minor"] = match.ComputeMinor,
                                ["total"] = match.TotalVramBytes,
                                ["free"] = match.FreeVramBytes,
                            });
                        }
                    }
                    resp["devices"] = arr;
                    break;
                }
                case "upload_encrypted_aead":
                {
                    byte[] cipher = SandboxPayloadCodec.DecodeBytes(req["cipher"] as JsonObject);
                    byte[] key = Convert.FromBase64String(req["key"]?.GetValue<string>() ?? string.Empty);
                    byte[] nonce = Convert.FromBase64String(req["nonce"]?.GetValue<string>() ?? string.Empty);
                    byte[] tag = Convert.FromBase64String(req["tag"]?.GetValue<string>() ?? string.Empty);
                    int alg = req["alg"]?.GetValue<int>() ?? 0;
                    gpu.UploadEncryptedWeightAead(GetBuf(req, "dst"), cipher, key, nonce, tag, alg);
                    break;
                }
                case "dispose":
                {
                    string kind = req["kind"]?.GetValue<string>() ?? string.Empty;
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    DisposeResource(kind, id);
                    break;
                }
                default:
                    throw new NotSupportedException($"Unsupported host GPU RPC op '{op}'.");
            }
            resp["ok"] = true;
        }
        catch (Exception ex)
        {
            resp["ok"] = false;
            resp["error"] = ex.Message;
            resp["error_type"] = ex.GetType().Name;
        }
        return resp;
    }

    private void ReplayOp(IGpuPlanBuilder pb, JsonObject o)
    {
        string op = o["op"]?.GetValue<string>() ?? string.Empty;
        int seg = o["seg"]?.GetValue<int>() ?? 0;
        switch (op)
        {
            case "gemm":
                pb.AddGemm(GetBuf(o, "a"), GetBuf(o, "b"), GetBuf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dtA"]!.GetValue<int>(), (GpuDType)o["dtB"]!.GetValue<int>(), (GpuDType)o["dtC"]!.GetValue<int>(), o["tA"]!.GetValue<bool>(), o["tB"]!.GetValue<bool>(), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), seg);
                break;
            case "rmsnorm":
                pb.AddRmsNorm(GetBuf(o, "x"), GetBuf(o, "w"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["eps"]!.GetValue<float>(), GetOptBuf(o, "shift"), GetOptBuf(o, "scale"), seg);
                break;
            case "layernorm":
                pb.AddLayerNorm(GetBuf(o, "x"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["eps"]!.GetValue<float>(), GetOptBuf(o, "w"), GetOptBuf(o, "b"), GetOptBuf(o, "shift"), GetOptBuf(o, "scale"), seg);
                break;
            case "silu": pb.AddSilu(GetBuf(o, "x"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg, o["dt"] is not null ? (GpuDType)o["dt"]!.GetValue<int>() : GpuDType.Bf16); break;
            case "gelu": pb.AddGelu(GetBuf(o, "x"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "tanh": pb.AddTanh(GetBuf(o, "x"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "swiglu": pb.AddSwigluPair(GetBuf(o, "g"), GetBuf(o, "u"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "geglu": pb.AddGegluPair(GetBuf(o, "a"), GetBuf(o, "b"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "add_bias": pb.AddAddBias(GetBuf(o, "x"), GetBuf(o, "b"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), seg, o["dt"] is not null ? (GpuDType)o["dt"]!.GetValue<int>() : GpuDType.Bf16); break;
            case "residual": pb.AddResidual(GetBuf(o, "a"), GetBuf(o, "b"), GetBuf(o, "y"), o["n"]!.GetValue<long>(), seg, (GpuDType)o["dt"]!.GetValue<int>()); break;
            case "residual_gate": pb.AddResidualGate(GetBuf(o, "x"), GetBuf(o, "r"), GetBuf(o, "g"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), seg); break;
            case "concat_seq": pb.AddConcatSeq(GetBuf(o, "a"), GetBuf(o, "b"), GetBuf(o, "y"), o["na"]!.GetValue<long>(), o["nb"]!.GetValue<long>(), seg); break;
            case "copy_submatrix": pb.AddCopySubmatrix(GetBuf(o, "src"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), o["stride"]!.GetValue<int>(), o["ro"]!.GetValue<int>(), o["co"]!.GetValue<int>(), seg); break;
            case "split_qkv": pb.AddSplitQkv(GetBuf(o, "qkv"), GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), seg); break;
            case "embed_bf16": pb.AddEmbedBf16(GetOptBuf(o, "ids"), GetBuf(o, "tbl"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["vocab"]!.GetValue<int>(), o["base"]!.GetValue<int>(), seg); break;
            case "embed_i8": pb.AddEmbedI8(GetBuf(o, "ids"), GetBuf(o, "tbl"), GetBuf(o, "sc"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["vocab"]!.GetValue<int>(), seg); break;
            case "rope": pb.AddRope(GetBuf(o, "x"), GetBuf(o, "cs"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "rope_interleaved": pb.AddRopeInterleaved(GetBuf(o, "x"), GetBuf(o, "cs"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "sdpa": pb.AddSdpa(GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "sdpa_masked": pb.AddSdpaMasked(GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), GetOptBuf(o, "vl"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "gqa_sdpa": pb.AddGqaSdpa(GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["nq"]!.GetValue<int>(), o["nkv"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), o["causal"]!.GetValue<bool>(), seg); break;
            case "gqa_cache": pb.AddGqaAttnCache(GetBuf(o, "qg"), GetBuf(o, "k"), GetBuf(o, "v"), GetBuf(o, "qn"), GetBuf(o, "kn"), GetBuf(o, "kc"), GetBuf(o, "vc"), GetBuf(o, "y"), o["seq"]!.GetValue<int>(), o["sp"]!.GetValue<int>(), o["cap"]!.GetValue<int>(), o["causal"]!.GetValue<bool>(), GetOptBuf(o, "pos"), seg); break;
            case "logits_gemv": pb.AddLogitsGemvBf16(GetBuf(o, "x"), GetBuf(o, "tbl"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["k"]!.GetValue<int>(), seg); break;
            case "cross_attn": pb.AddCrossAttn(GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), GetBuf(o, "y"), o["sq"]!.GetValue<int>(), o["skv"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), o["scale"]!.GetValue<float>(), GetOptBuf(o, "bias"), seg); break;
            case "groupnorm": pb.AddGroupNorm(GetBuf(o, "x"), GetBuf(o, "w"), GetBuf(o, "b"), GetBuf(o, "y"), o["c"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["g"]!.GetValue<int>(), o["silu"]!.GetValue<bool>(), o["eps"]!.GetValue<float>(), seg); break;
            case "conv2d": pb.AddConv2d(GetBuf(o, "x"), GetBuf(o, "w"), GetOptBuf(o, "b"), GetBuf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["ks"]!.GetValue<int>(), o["pad"]!.GetValue<int>(), seg); break;
            case "conv2d_s2": pb.AddConv2dStride2(GetBuf(o, "x"), GetBuf(o, "w"), GetOptBuf(o, "b"), GetBuf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg, o["pad"] is not null ? o["pad"]!.GetValue<int>() : 0); break;
            case "upsample2x": pb.AddUpsample2x(GetBuf(o, "x"), GetBuf(o, "y"), o["c"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "vae_attn": pb.AddVaeAttn(GetBuf(o, "q"), GetBuf(o, "k"), GetBuf(o, "v"), GetBuf(o, "y"), o["c"]!.GetValue<int>(), o["sl"]!.GetValue<int>(), seg); break;
            case "vae_res_shortcut": pb.AddVaeResShortcut(GetBuf(o, "x"), GetBuf(o, "y"), o["mode"]!.GetValue<int>(), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["fs"]!.GetValue<int>(), o["ft"]!.GetValue<int>(), seg); break;
            case "nchw_to_nhwc": pb.AddNchwToNhwc(GetBuf(o, "x"), GetBuf(o, "y"), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "nhwc_to_nchw": pb.AddNhwcToNchw(GetBuf(o, "x"), GetBuf(o, "y"), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "conv1d": pb.AddConv1d(GetBuf(o, "x"), GetBuf(o, "w"), GetOptBuf(o, "b"), GetBuf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["len"]!.GetValue<int>(), o["ks"]!.GetValue<int>(), o["st"]!.GetValue<int>(), o["pad"]!.GetValue<int>(), o["dil"]!.GetValue<int>(), o["gelu"]!.GetValue<bool>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "conv3d_causal": pb.AddConv3dCausal(GetBuf(o, "x"), GetBuf(o, "w"), GetOptBuf(o, "b"), GetBuf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["t"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["kt"]!.GetValue<int>(), o["kh"]!.GetValue<int>(), o["kw"]!.GetValue<int>(), o["ph"]!.GetValue<int>(), o["pw"]!.GetValue<int>(), seg); break;
            case "snake": pb.AddSnake(GetBuf(o, "x"), GetBuf(o, "a"), GetBuf(o, "y"), o["c"]!.GetValue<int>(), o["len"]!.GetValue<int>(), seg); break;
            case "convrot_linear": pb.AddConvRotLinear(_stores[o["st"]!.GetValue<string>()], o["pfx"]!.GetValue<string>(), GetBuf(o, "x"), GetBuf(o, "y"), GetBuf(o, "ai8"), GetBuf(o, "asc"), GetBuf(o, "g32"), o["rows"]!.GetValue<int>(), o["idim"]!.GetValue<int>(), o["odim"]!.GetValue<int>(), seg, o["bias"]!.GetValue<bool>()); break;
            case "dequant_q4km": pb.AddDequantQ4KM(GetBuf(o, "src"), GetBuf(o, "y"), o["nb"]!.GetValue<long>(), seg); break;
            case "dequant_gguf": pb.AddDequantGguf(GetBuf(o, "src"), GetBuf(o, "y"), o["nb"]!.GetValue<long>(), (GgufQuantType)o["qt"]!.GetValue<int>(), seg); break;
            case "dequant_fp8": pb.AddDequantFp8(GetBuf(o, "src"), GetOptBuf(o, "sc"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), o["sm"]!.GetValue<int>(), seg); break;
            case "fp8_gemm": pb.AddFp8Gemm(GetBuf(o, "a"), GetBuf(o, "b"), GetBuf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dtA"]!.GetValue<int>(), (GpuDType)o["dtB"]!.GetValue<int>(), (GpuDType)o["dtC"]!.GetValue<int>(), GetOptBuf(o, "as"), GetOptBuf(o, "bs"), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), o["fa"]!.GetValue<bool>(), seg); break;
            case "quant_fp8": pb.AddQuantFp8(GetBuf(o, "src"), GetBuf(o, "y"), GetBuf(o, "sc"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), seg); break;
            case "fused_w8a16_fp8": pb.AddFusedW8A16Fp8Gemm(GetBuf(o, "a"), GetBuf(o, "b"), GetOptBuf(o, "bs"), GetBuf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), o["sm"]!.GetValue<int>(), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), seg); break;
            case "w4a16_gemm": pb.AddW4A16Gemm(GetBuf(o, "a"), GetBuf(o, "qw"), GetBuf(o, "sc"), GetOptBuf(o, "qz"), GetBuf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), o["gs"]!.GetValue<int>(), o["fmt"]!.GetValue<int>(), seg); break;
            case "svdq_int4": pb.AddSvdqInt4DequantBf16(GetBuf(o, "qw"), GetBuf(o, "sc"), GetOptBuf(o, "sm"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), o["gs"]!.GetValue<int>(), seg); break;
            case "dequant_i8": pb.AddDequantI8(GetBuf(o, "w"), GetBuf(o, "sc"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "dequant_w4a8": pb.AddDequantW4A8(GetBuf(o, "w"), GetBuf(o, "cb"), GetBuf(o, "sc"), GetBuf(o, "sr"), GetBuf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "lora_bypass": pb.AddLoraLinearBypass(_patches[o["p"]!.GetValue<string>()], o["key"]!.GetValue<string>(), GetBuf(o, "x"), GetBuf(o, "y"), GetBuf(o, "mid"), o["rows"]!.GetValue<int>(), seg); break;
            case "custom_op":
            {
                string? udB64 = o["ud"]?.GetValue<string>();
                byte[] ud = string.IsNullOrEmpty(udB64) ? [] : Convert.FromBase64String(udB64);
                pb.AddCustomOp(o["name"]!.GetValue<string>(), GetBufList(o, "bufs"), ud, seg);
                break;
            }
            case "ptx_kernel":
            {
                string? saB64 = o["sargs"]?.GetValue<string>();
                byte[] sa = string.IsNullOrEmpty(saB64) ? [] : Convert.FromBase64String(saB64);
                var szList = new List<uint>();
                if (o["ssizes"] is JsonArray saArr) foreach (JsonNode? sn in saArr) szList.Add(sn?.GetValue<uint>() ?? 0u);
                pb.AddPtxKernel(o["mid"]!.GetValue<string>(), o["kname"]!.GetValue<string>(), o["gx"]!.GetValue<uint>(), o["gy"]!.GetValue<uint>(), o["gz"]!.GetValue<uint>(), o["bx"]!.GetValue<uint>(), o["by"]!.GetValue<uint>(), o["bz"]!.GetValue<uint>(), o["smem"]!.GetValue<uint>(), GetBufList(o, "bufs"), sa, szList.ToArray(), seg);
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported remote plan op '{op}'.");
        }
    }

    private void DisposeResource(string kind, string id)
    {
        switch (kind)
        {
            case "buf":
                if (_buffers.Remove(id, out IGpuBuffer? b) && _ownedBufferSizes.Remove(id, out ulong sz))
                {
                    _trackedVramBytes = _trackedVramBytes >= sz ? _trackedVramBytes - sz : 0UL;
                    b.Dispose();
                }
                break;
            case "plan":
                if (_plans.Remove(id, out IGpuPlan? p)) p.Dispose();
                break;
            case "store":
                if (_stores.Remove(id, out IGpuWeightStore? s))
                {
                    if (_storeSizes.Remove(id, out ulong ssz))
                    {
                        _trackedVramBytes = _trackedVramBytes >= ssz ? _trackedVramBytes - ssz : 0UL;
                    }
                    s.Dispose();
                }
                break;
            case "patch":
                if (_patches.Remove(id, out IGpuWeightPatch? lp))
                {
                    if (_patchSizes.Remove(id, out ulong psz))
                    {
                        _trackedVramBytes = _trackedVramBytes >= psz ? _trackedVramBytes - psz : 0UL;
                    }
                    lp.Dispose();
                }
                break;
            case "tok":
                if (_tokenizers.Remove(id, out ITokenizerService? tk) && tk is IDisposable td) td.Dispose();
                break;
            case "ev":
                if (_events.Remove(id, out IGpuEvent? ev)) ev.Dispose();
                break;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IGpuEvent ev in _events.Values) { try { ev.Dispose(); } catch { } }
        _events.Clear();
        foreach (IGpuPlan p in _plans.Values) { try { p.Dispose(); } catch { } }
        _plans.Clear();
        foreach (string bid in _ownedBufferSizes.Keys)
        {
            if (_buffers.TryGetValue(bid, out IGpuBuffer? b)) { try { b.Dispose(); } catch { } }
        }
        _ownedBufferSizes.Clear();
        _buffers.Clear();
        foreach (IGpuWeightPatch lp in _patches.Values) { try { lp.Dispose(); } catch { } }
        _patches.Clear();
        _patchSizes.Clear();
        foreach (IGpuWeightStore st in _stores.Values) { try { st.Dispose(); } catch { } }
        _stores.Clear();
        _storeSizes.Clear();
        foreach (ITokenizerService tk in _tokenizers.Values) { if (tk is IDisposable td) { try { td.Dispose(); } catch { } } }
        _tokenizers.Clear();
        foreach (KeyValuePair<int, IGpuComputeService> kv in _deviceServices)
        {
            if (!ReferenceEquals(kv.Value, _hostGpu) && kv.Value is IDisposable dispGpu)
            {
                try { dispGpu.Dispose(); } catch { }
            }
        }
        _deviceServices.Clear();
        _trackedVramBytes = 0;
    }
}
