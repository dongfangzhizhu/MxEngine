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
    // Audit P1-3: Per-physical-device quota ledger & resource ownership tables. A plugin authorized
    // for multiple GPUs cannot concentrate its entire quota on one card or pass a GPU-0 handle to a GPU-1 op.
    private readonly Dictionary<int, DeviceQuotaState> _deviceQuotas = new();
    private readonly Dictionary<string, int> _bufferDevices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _storeDevices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _patchDevices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _planDevices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _eventDevices = new(StringComparer.Ordinal);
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
        foreach (int phys in _allowedPhysicalDevices) _deviceQuotas[phys] = new DeviceQuotaState();
    }

    private sealed class DeviceQuotaState
    {
        public ulong TrackedVramBytes;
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
    public ulong TrackedVramBytes
    {
        get
        {
            ulong total = 0;
            foreach (DeviceQuotaState state in _deviceQuotas.Values) total += state.TrackedVramBytes;
            return total;
        }
    }
    public ulong TrackedVramBytesOnDevice(int physicalDevice) =>
        _deviceQuotas.TryGetValue(physicalDevice, out DeviceQuotaState? s) ? s.TrackedVramBytes : 0UL;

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

    private void ReserveVramQuota(int physicalDevice, ulong addBytes, string op)
    {
        if (_quota.MaxVramBytes == 0) return;
        DeviceQuotaState state = _deviceQuotas.TryGetValue(physicalDevice, out DeviceQuotaState? found)
            ? found
            : (_deviceQuotas[physicalDevice] = new DeviceQuotaState());
        ulong next = checked(state.TrackedVramBytes + addBytes);
        if (next > _quota.MaxVramBytes)
        {
            throw new InvalidOperationException(
                $"[{_pluginId}] ResourceExhausted in '{op}': requested {addBytes:N0} bytes on physical GPU {physicalDevice} " +
                $"would exceed per-device plugin VRAM quota ({next:N0} > {_quota.MaxVramBytes:N0} bytes).");
        }
    }

    private void AddVram(int physicalDevice, ulong addBytes)
    {
        if (addBytes == 0) return;
        DeviceQuotaState state = _deviceQuotas.TryGetValue(physicalDevice, out DeviceQuotaState? found)
            ? found
            : (_deviceQuotas[physicalDevice] = new DeviceQuotaState());
        state.TrackedVramBytes += addBytes;
    }

    private void ReleaseVram(int physicalDevice, ulong bytes)
    {
        if (bytes == 0 || !_deviceQuotas.TryGetValue(physicalDevice, out DeviceQuotaState? state)) return;
        state.TrackedVramBytes = state.TrackedVramBytes >= bytes ? state.TrackedVramBytes - bytes : 0UL;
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

    private IGpuBuffer GetBuf(JsonObject req, string field, int expectedPhysicalDevice)
    {
        string id = req[field]?.GetValue<string>() ?? throw new InvalidDataException($"Missing buffer field '{field}'.");
        if (!_buffers.TryGetValue(id, out IGpuBuffer? b))
            throw new KeyNotFoundException($"Unknown remote GPU buffer '{id}'.");
        if (_bufferDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: buffer '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
        return b;
    }

    private IGpuBuffer? GetOptBuf(JsonObject req, string field, int expectedPhysicalDevice)
    {
        string? id = req[field]?.GetValue<string>();
        if (string.IsNullOrEmpty(id)) return null;
        return GetBuf(req, field, expectedPhysicalDevice);
    }

    private List<IGpuBuffer> GetBufList(JsonObject req, string field, int expectedPhysicalDevice)
    {
        var list = new List<IGpuBuffer>();
        if (req[field] is JsonArray arr)
        {
            foreach (JsonNode? n in arr)
            {
                string id = n?.GetValue<string>() ?? string.Empty;
                if (!_buffers.TryGetValue(id, out IGpuBuffer? b))
                    throw new KeyNotFoundException($"Unknown remote GPU buffer '{id}'.");
                if (_bufferDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
                {
                    throw new UnauthorizedAccessException(
                        $"[{_pluginId}] PermissionDenied: buffer '{id}' belongs to physical GPU {ownerDev}, " +
                        $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
                }
                list.Add(b);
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
                    ReserveVramQuota(gpu.DeviceIndex, size, "alloc");
                    IGpuBuffer buf = gpu.Alloc(pool, size);
                    string id = NextId("b");
                    _buffers[id] = buf;
                    _ownedBufferSizes[id] = size;
                    _bufferDevices[id] = gpu.DeviceIndex;
                    AddVram(gpu.DeviceIndex, size);
                    resp["id"] = id;
                    break;
                }
                case "slice":
                {
                    EnforceBufferCountQuota("slice");
                    IGpuBuffer parent = GetBuf(req, "parent", gpu.DeviceIndex);
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    ulong size = req["size"]?.GetValue<ulong>() ?? 0UL;
                    IGpuBuffer view = gpu.Slice(parent, offset, size);
                    string id = NextId("b");
                    _buffers[id] = view;
                    _ownedBufferSizes[id] = 0UL; // zero-copy view does not consume extra VRAM
                    _bufferDevices[id] = gpu.DeviceIndex;
                    resp["id"] = id;
                    break;
                }
                case "copy_h2d":
                {
                    IGpuBuffer dst = GetBuf(req, "dst", gpu.DeviceIndex);
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    byte[] data = SandboxPayloadCodec.DecodeBytes(req["data"] as JsonObject);
                    gpu.CopyH2D<byte>(dst, data, offset);
                    break;
                }
                case "copy_d2h":
                {
                    IGpuBuffer src = GetBuf(req, "src", gpu.DeviceIndex);
                    ulong offset = req["offset"]?.GetValue<ulong>() ?? 0UL;
                    int len = checked((int)(req["length"]?.GetValue<ulong>() ?? 0UL));
                    byte[] host = new byte[len];
                    gpu.CopyD2H<byte>(host, src, offset);
                    resp["data"] = SandboxPayloadCodec.EncodeBytes(host);
                    break;
                }
                case "copy_d2d":
                {
                    gpu.CopyD2D(GetBuf(req, "dst", gpu.DeviceIndex), GetBuf(req, "src", gpu.DeviceIndex), req["size"]?.GetValue<ulong>() ?? 0UL);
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
                    _eventDevices[id] = gpu.DeviceIndex;
                    resp["id"] = id;
                    break;
                }
                case "record_event_into":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    EnsureEventDevice(id, gpu.DeviceIndex);
                    gpu.RecordEvent(_events[id]);
                    break;
                }
                case "record_event":
                {
                    IGpuEvent ev = gpu.RecordEvent();
                    string id = NextId("ev");
                    _events[id] = ev;
                    _eventDevices[id] = gpu.DeviceIndex;
                    resp["id"] = id;
                    break;
                }
                case "wait_event":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    EnsureEventDevice(id, gpu.DeviceIndex);
                    gpu.WaitEvent(_events[id]);
                    break;
                }
                case "zero":
                    gpu.ZeroBuffer(GetBuf(req, "dst", gpu.DeviceIndex), req["size"]?.GetValue<ulong>() ?? 0UL);
                    break;
                case "load_safetensors":
                case "load_gguf":
                case "load_encrypted_safetensors":
                {
                    EnforceStoreCountQuota(op);
                    string filePath = ValidateAssetPath(req["file_path"]?.GetValue<string>() ?? string.Empty, op);
                    if (File.Exists(filePath))
                    {
                        ReserveVramQuota(gpu.DeviceIndex, (ulong)new FileInfo(filePath).Length, op);
                    }
                    IGpuWeightStore store = op switch
                    {
                        "load_gguf" => gpu.LoadGguf(filePath),
                        "load_encrypted_safetensors" => gpu.LoadEncryptedSafeTensors(filePath, Convert.FromBase64String(req["key_b64"]?.GetValue<string>() ?? string.Empty)),
                        _ => gpu.LoadSafeTensors(filePath),
                    };
                    string storeId = NextId("st");
                    _stores[storeId] = store;
                    _storeDevices[storeId] = gpu.DeviceIndex;
                    ulong storeBytes = 0;
                    var arr = new JsonArray();
                    foreach (string name in store.TensorNames)
                    {
                        GpuTensorInfo info = store.GetTensorInfo(name);
                        IGpuBuffer wbuf = store.GetWeight(name);
                        string bid = NextId("wb");
                        _buffers[bid] = wbuf;
                        _bufferDevices[bid] = gpu.DeviceIndex;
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
                    AddVram(gpu.DeviceIndex, storeBytes);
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
                        ReserveVramQuota(gpu.DeviceIndex, fileBytes, "load_lora");
                    }
                    float strength = req["strength"]?.GetValue<float>() ?? 1.0f;
                    IGpuWeightPatch patch = gpu.LoadLoraPatch(path, strength);
                    string id = NextId("lp");
                    _patches[id] = patch;
                    _patchSizes[id] = fileBytes;
                    _patchDevices[id] = gpu.DeviceIndex;
                    AddVram(gpu.DeviceIndex, fileBytes);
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
                    if (tok is IClipTokenizerService clipTok)
                    {
                        resp["kind"] = "clip";
                        resp["bos"] = clipTok.BosTokenId;
                        resp["eos"] = clipTok.EosTokenId;
                        resp["pad"] = clipTok.PadTokenId;
                    }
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
                            if (n is JsonObject o) ReplayOp(pb, o, gpu.DeviceIndex);
                        }
                    }
                    IGpuPlan plan = pb.Compile(enableGraph);
                    string id = NextId("pl");
                    _plans[id] = plan;
                    _planDevices[id] = gpu.DeviceIndex;
                    resp["id"] = id;
                    resp["using_cuda_graph"] = plan.UsingCudaGraph;
                    resp["op_count"] = plan.OpCount;
                    break;
                }
                case "plan_run":
                {
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    EnsurePlanDevice(id, gpu.DeviceIndex);
                    _plans[id].Run();
                    break;
                }
                case "sampler_f32_to_bf16":
                    gpu.SamplerF32ToBf16(GetBuf(req, "src", gpu.DeviceIndex), GetBuf(req, "dst", gpu.DeviceIndex), req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_euler_step":
                    gpu.SamplerEulerStep(GetBuf(req, "x", gpu.DeviceIndex), GetBuf(req, "v_cond", gpu.DeviceIndex), GetOptBuf(req, "v_uncond", gpu.DeviceIndex), req["cfg"]?.GetValue<float>() ?? 1f, req["dt"]?.GetValue<float>() ?? 0f, req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_scale_bf16":
                    gpu.SamplerScaleBf16(GetBuf(req, "src", gpu.DeviceIndex), GetBuf(req, "dst", gpu.DeviceIndex), req["scale"]?.GetValue<float>() ?? 1f, req["count"]?.GetValue<long>() ?? 0L);
                    break;
                case "sampler_linear_combine":
                    gpu.SamplerLinearCombineF32(GetBuf(req, "dst", gpu.DeviceIndex), GetBuf(req, "a", gpu.DeviceIndex), req["wa"]?.GetValue<float>() ?? 1f, GetOptBuf(req, "b", gpu.DeviceIndex), req["wb"]?.GetValue<float>() ?? 0f, GetOptBuf(req, "c", gpu.DeviceIndex), req["wc"]?.GetValue<float>() ?? 0f, req["count"]?.GetValue<long>() ?? 0L);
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
                    gpu.UploadEncryptedWeightAead(GetBuf(req, "dst", gpu.DeviceIndex), cipher, key, nonce, tag, alg);
                    break;
                }
                case "dispose":
                {
                    string kind = req["kind"]?.GetValue<string>() ?? string.Empty;
                    string id = req["id"]?.GetValue<string>() ?? string.Empty;
                    DisposeResource(kind, id, gpu.DeviceIndex);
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

    private void ReplayOp(IGpuPlanBuilder pb, JsonObject o, int expectedDevice)
    {
        IGpuBuffer Buf(JsonObject obj, string field) => GetBuf(obj, field, expectedDevice);
        IGpuBuffer? OptBuf(JsonObject obj, string field) => GetOptBuf(obj, field, expectedDevice);
        List<IGpuBuffer> BufList(JsonObject obj, string field) => GetBufList(obj, field, expectedDevice);

        int[] IntList(JsonObject obj, string field)
        {
            var list = new List<int>();
            if (obj[field] is JsonArray arr)
            {
                foreach (JsonNode? n in arr) list.Add(n?.GetValue<int>() ?? 0);
            }
            return list.ToArray();
        }
        string op = o["op"]?.GetValue<string>() ?? string.Empty;
        int seg = o["seg"]?.GetValue<int>() ?? 0;
        switch (op)
        {
            case "gemm":
                pb.AddGemm(Buf(o, "a"), Buf(o, "b"), Buf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dtA"]!.GetValue<int>(), (GpuDType)o["dtB"]!.GetValue<int>(), (GpuDType)o["dtC"]!.GetValue<int>(), o["tA"]!.GetValue<bool>(), o["tB"]!.GetValue<bool>(), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), seg);
                break;
            case "rmsnorm":
                pb.AddRmsNorm(Buf(o, "x"), Buf(o, "w"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["eps"]!.GetValue<float>(), OptBuf(o, "shift"), OptBuf(o, "scale"), seg);
                break;
            case "layernorm":
                pb.AddLayerNorm(Buf(o, "x"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["eps"]!.GetValue<float>(), OptBuf(o, "w"), OptBuf(o, "b"), OptBuf(o, "shift"), OptBuf(o, "scale"), seg);
                break;
            case "silu": pb.AddSilu(Buf(o, "x"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg, o["dt"] is not null ? (GpuDType)o["dt"]!.GetValue<int>() : GpuDType.Bf16); break;
            case "gelu": pb.AddGelu(Buf(o, "x"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "tanh": pb.AddTanh(Buf(o, "x"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "swiglu": pb.AddSwigluPair(Buf(o, "g"), Buf(o, "u"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "geglu": pb.AddGegluPair(Buf(o, "a"), Buf(o, "b"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg); break;
            case "add_bias": pb.AddAddBias(Buf(o, "x"), Buf(o, "b"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), seg, o["dt"] is not null ? (GpuDType)o["dt"]!.GetValue<int>() : GpuDType.Bf16); break;
            case "residual": pb.AddResidual(Buf(o, "a"), Buf(o, "b"), Buf(o, "y"), o["n"]!.GetValue<long>(), seg, (GpuDType)o["dt"]!.GetValue<int>()); break;
            case "residual_gate": pb.AddResidualGate(Buf(o, "x"), Buf(o, "r"), Buf(o, "g"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), seg); break;
            case "concat_seq": pb.AddConcatSeq(Buf(o, "a"), Buf(o, "b"), Buf(o, "y"), o["na"]!.GetValue<long>(), o["nb"]!.GetValue<long>(), seg, o["dt"] is not null ? (GpuDType)o["dt"]!.GetValue<int>() : GpuDType.Bf16); break;
            case "copy_submatrix": pb.AddCopySubmatrix(Buf(o, "src"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), o["stride"]!.GetValue<int>(), o["ro"]!.GetValue<int>(), o["co"]!.GetValue<int>(), seg); break;
            case "split_qkv": pb.AddSplitQkv(Buf(o, "qkv"), Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), o["rows"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), seg); break;
            case "embed_bf16": pb.AddEmbedBf16(OptBuf(o, "ids"), Buf(o, "tbl"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["vocab"]!.GetValue<int>(), o["base"]!.GetValue<int>(), seg); break;
            case "embed_i8": pb.AddEmbedI8(Buf(o, "ids"), Buf(o, "tbl"), Buf(o, "sc"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["vocab"]!.GetValue<int>(), seg); break;
            case "rope": pb.AddRope(Buf(o, "x"), Buf(o, "cs"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "rope_interleaved": pb.AddRopeInterleaved(Buf(o, "x"), Buf(o, "cs"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "sdpa": pb.AddSdpa(Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "sdpa_masked": pb.AddSdpaMasked(Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), OptBuf(o, "vl"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), seg); break;
            case "gqa_sdpa": pb.AddGqaSdpa(Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["nq"]!.GetValue<int>(), o["nkv"]!.GetValue<int>(), o["hd"]!.GetValue<int>(), o["causal"]!.GetValue<bool>(), seg); break;
            case "gqa_cache": pb.AddGqaAttnCache(Buf(o, "qg"), Buf(o, "k"), Buf(o, "v"), Buf(o, "qn"), Buf(o, "kn"), Buf(o, "kc"), Buf(o, "vc"), Buf(o, "y"), o["seq"]!.GetValue<int>(), o["sp"]!.GetValue<int>(), o["cap"]!.GetValue<int>(), o["causal"]!.GetValue<bool>(), OptBuf(o, "pos"), seg); break;
            case "logits_gemv": pb.AddLogitsGemvBf16(Buf(o, "x"), Buf(o, "tbl"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["k"]!.GetValue<int>(), seg); break;
            case "cross_attn": pb.AddCrossAttn(Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), Buf(o, "y"), o["sq"]!.GetValue<int>(), o["skv"]!.GetValue<int>(), o["nh"]!.GetValue<int>(), o["nkv"] is not null ? o["nkv"]!.GetValue<int>() : 0, o["hd"]!.GetValue<int>(), o["scale"]!.GetValue<float>(), OptBuf(o, "bias"), seg); break;
            case "groupnorm": pb.AddGroupNorm(Buf(o, "x"), Buf(o, "w"), Buf(o, "b"), Buf(o, "y"), o["c"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["g"]!.GetValue<int>(), o["silu"]!.GetValue<bool>(), o["eps"]!.GetValue<float>(), seg); break;
            case "conv2d": pb.AddConv2d(Buf(o, "x"), Buf(o, "w"), OptBuf(o, "b"), Buf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["ks"]!.GetValue<int>(), o["pad"]!.GetValue<int>(), seg); break;
            case "conv2d_s2": pb.AddConv2dStride2(Buf(o, "x"), Buf(o, "w"), OptBuf(o, "b"), Buf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg, o["pad"] is not null ? o["pad"]!.GetValue<int>() : 0); break;
            case "upsample2x": pb.AddUpsample2x(Buf(o, "x"), Buf(o, "y"), o["c"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "vae_attn": pb.AddVaeAttn(Buf(o, "q"), Buf(o, "k"), Buf(o, "v"), Buf(o, "y"), o["c"]!.GetValue<int>(), o["sl"]!.GetValue<int>(), seg); break;
            case "vae_res_shortcut": pb.AddVaeResShortcut(Buf(o, "x"), Buf(o, "y"), o["mode"]!.GetValue<int>(), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["fs"]!.GetValue<int>(), o["ft"]!.GetValue<int>(), seg); break;
            case "nchw_to_nhwc": pb.AddNchwToNhwc(Buf(o, "x"), Buf(o, "y"), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "nhwc_to_nchw": pb.AddNhwcToNchw(Buf(o, "x"), Buf(o, "y"), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), seg); break;
            case "conv1d": pb.AddConv1d(Buf(o, "x"), Buf(o, "w"), OptBuf(o, "b"), Buf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["len"]!.GetValue<int>(), o["ks"]!.GetValue<int>(), o["st"]!.GetValue<int>(), o["pad"]!.GetValue<int>(), o["dil"]!.GetValue<int>(), o["gelu"]!.GetValue<bool>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "conv3d_causal": pb.AddConv3dCausal(Buf(o, "x"), Buf(o, "w"), OptBuf(o, "b"), Buf(o, "y"), o["ci"]!.GetValue<int>(), o["co"]!.GetValue<int>(), o["t"]!.GetValue<int>(), o["h"]!.GetValue<int>(), o["w_dim"]!.GetValue<int>(), o["kt"]!.GetValue<int>(), o["kh"]!.GetValue<int>(), o["kw"]!.GetValue<int>(), o["ph"]!.GetValue<int>(), o["pw"]!.GetValue<int>(), seg); break;
            case "snake": pb.AddSnake(Buf(o, "x"), Buf(o, "a"), Buf(o, "y"), o["c"]!.GetValue<int>(), o["len"]!.GetValue<int>(), seg); break;
            case "convrot_linear":
            {
                string storeId = o["st"]!.GetValue<string>();
                EnsureStoreDevice(storeId, expectedDevice);
                pb.AddConvRotLinear(_stores[storeId], o["pfx"]!.GetValue<string>(), Buf(o, "x"), Buf(o, "y"), Buf(o, "ai8"), Buf(o, "asc"), Buf(o, "g32"), o["rows"]!.GetValue<int>(), o["idim"]!.GetValue<int>(), o["odim"]!.GetValue<int>(), seg, o["bias"]!.GetValue<bool>());
                break;
            }
            case "dequant_q4km": pb.AddDequantQ4KM(Buf(o, "src"), Buf(o, "y"), o["nb"]!.GetValue<long>(), seg); break;
            case "dequant_gguf": pb.AddDequantGguf(Buf(o, "src"), Buf(o, "y"), o["nb"]!.GetValue<long>(), (GgufQuantType)o["qt"]!.GetValue<int>(), seg); break;
            case "dequant_fp8": pb.AddDequantFp8(Buf(o, "src"), OptBuf(o, "sc"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), o["sm"]!.GetValue<int>(), seg); break;
            case "fp8_gemm": pb.AddFp8Gemm(Buf(o, "a"), Buf(o, "b"), Buf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dtA"]!.GetValue<int>(), (GpuDType)o["dtB"]!.GetValue<int>(), (GpuDType)o["dtC"]!.GetValue<int>(), OptBuf(o, "as"), OptBuf(o, "bs"), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), o["fa"]!.GetValue<bool>(), seg); break;
            case "quant_fp8": pb.AddQuantFp8(Buf(o, "src"), Buf(o, "y"), Buf(o, "sc"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), seg); break;
            case "fused_w8a16_fp8": pb.AddFusedW8A16Fp8Gemm(Buf(o, "a"), Buf(o, "b"), OptBuf(o, "bs"), Buf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), o["sm"]!.GetValue<int>(), o["alpha"]!.GetValue<float>(), o["beta"]!.GetValue<float>(), seg); break;
            case "w4a16_gemm": pb.AddW4A16Gemm(Buf(o, "a"), Buf(o, "qw"), Buf(o, "sc"), OptBuf(o, "qz"), Buf(o, "c"), o["m"]!.GetValue<int>(), o["n"]!.GetValue<int>(), o["k"]!.GetValue<int>(), o["gs"]!.GetValue<int>(), o["fmt"]!.GetValue<int>(), seg); break;
            case "svdq_int4": pb.AddSvdqInt4DequantBf16(Buf(o, "qw"), Buf(o, "sc"), OptBuf(o, "sm"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), o["gs"]!.GetValue<int>(), seg); break;
            case "dequant_i8": pb.AddDequantI8(Buf(o, "w"), Buf(o, "sc"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "dequant_w4a8": pb.AddDequantW4A8(Buf(o, "w"), Buf(o, "cb"), Buf(o, "sc"), Buf(o, "sr"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "lora_bypass":
            {
                string patchId = o["p"]!.GetValue<string>();
                EnsurePatchDevice(patchId, expectedDevice);
                pb.AddLoraLinearBypass(_patches[patchId], o["key"]!.GetValue<string>(), Buf(o, "x"), Buf(o, "y"), Buf(o, "mid"), o["rows"]!.GetValue<int>(), seg);
                break;
            }
            case "transpose_2d": pb.AddTranspose2d(Buf(o, "x"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), o["odt"] is not null ? (GpuDType)o["odt"]!.GetValue<int>() : null, seg); break;
            case "broadcast_add_ch": pb.AddBroadcastAddCh(Buf(o, "x"), Buf(o, "bias"), Buf(o, "y"), o["ch"]!.GetValue<int>(), o["hw"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "cast": pb.AddCast(Buf(o, "src"), Buf(o, "dst"), o["n"]!.GetValue<long>(), (GpuDType)o["in_dt"]!.GetValue<int>(), (GpuDType)o["out_dt"]!.GetValue<int>(), seg); break;
            case "elem_binary_bc": pb.AddElemBinaryBc(Buf(o, "a"), Buf(o, "b"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), o["op"]!.GetValue<int>(), o["bc"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "copy": pb.AddCopy(Buf(o, "src"), Buf(o, "dst"), o["bytes"]!.GetValue<ulong>(), seg); break;
            case "softmax": pb.AddSoftmax(Buf(o, "x"), Buf(o, "y"), o["rows"]!.GetValue<int>(), o["cols"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "permute": pb.AddPermute(Buf(o, "x"), Buf(o, "y"), o["rank"]!.GetValue<int>(), IntList(o, "in_shape"), IntList(o, "perm"), (GpuDType)o["in_dt"]!.GetValue<int>(), (GpuDType)o["out_dt"]!.GetValue<int>(), seg); break;
            case "slice": pb.AddSlice(Buf(o, "x"), Buf(o, "y"), o["rank"]!.GetValue<int>(), IntList(o, "in_shape"), IntList(o, "out_shape"), IntList(o, "starts"), IntList(o, "steps"), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "elem_binary_nd": pb.AddElemBinaryNd(Buf(o, "a"), Buf(o, "b"), Buf(o, "y"), o["rank"]!.GetValue<int>(), IntList(o, "a_shape"), IntList(o, "b_shape"), IntList(o, "out_shape"), o["op"]!.GetValue<int>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "sincos_embedding": pb.AddSincosEmbedding(Buf(o, "x"), Buf(o, "y"), o["count"]!.GetValue<int>(), o["dim"]!.GetValue<int>(), o["flip"]!.GetValue<bool>(), seg); break;
            case "quick_gelu": pb.AddQuickGelu(Buf(o, "x"), Buf(o, "y"), o["n"]!.GetValue<long>(), (GpuDType)o["dt"]!.GetValue<int>(), seg); break;
            case "custom_op":
            {
                string? udB64 = o["ud"]?.GetValue<string>();
                byte[] ud = string.IsNullOrEmpty(udB64) ? [] : Convert.FromBase64String(udB64);
                pb.AddCustomOp(o["name"]!.GetValue<string>(), BufList(o,"bufs"), ud, seg);
                break;
            }
            case "ptx_kernel":
            {
                string? saB64 = o["sargs"]?.GetValue<string>();
                byte[] sa = string.IsNullOrEmpty(saB64) ? [] : Convert.FromBase64String(saB64);
                var szList = new List<uint>();
                if (o["ssizes"] is JsonArray saArr) foreach (JsonNode? sn in saArr) szList.Add(sn?.GetValue<uint>() ?? 0u);
                pb.AddPtxKernel(o["mid"]!.GetValue<string>(), o["kname"]!.GetValue<string>(), o["gx"]!.GetValue<uint>(), o["gy"]!.GetValue<uint>(), o["gz"]!.GetValue<uint>(), o["bx"]!.GetValue<uint>(), o["by"]!.GetValue<uint>(), o["bz"]!.GetValue<uint>(), o["smem"]!.GetValue<uint>(), BufList(o,"bufs"), sa, szList.ToArray(), seg);
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported remote plan op '{op}'.");
        }
    }

    private void EnsurePlanDevice(string id, int expectedPhysicalDevice)
    {
        if (_planDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: compiled plan '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
    }

    private void EnsureEventDevice(string id, int expectedPhysicalDevice)
    {
        if (_eventDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: event '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
    }

    private void EnsureStoreDevice(string id, int expectedPhysicalDevice)
    {
        if (_storeDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: weight store '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
    }

    private void EnsurePatchDevice(string id, int expectedPhysicalDevice)
    {
        if (_patchDevices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: LoRA patch '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
    }

    private void EnsureDisposeDevice(Dictionary<string, int> devices, string kind, string id, int expectedPhysicalDevice)
    {
        if (devices.TryGetValue(id, out int ownerDev) && ownerDev != expectedPhysicalDevice)
        {
            throw new UnauthorizedAccessException(
                $"[{_pluginId}] PermissionDenied: resource kind '{kind}' id '{id}' belongs to physical GPU {ownerDev}, " +
                $"but the current RPC targets physical GPU {expectedPhysicalDevice}.");
        }
    }

    private void DisposeResource(string kind, string id, int expectedPhysicalDevice)
    {
        switch (kind)
        {
            case "buf":
                EnsureDisposeDevice(_bufferDevices, kind, id, expectedPhysicalDevice);
                if (_buffers.Remove(id, out IGpuBuffer? b) && _ownedBufferSizes.Remove(id, out ulong sz))
                {
                    int dev = _bufferDevices.Remove(id, out int d) ? d : _hostGpu.DeviceIndex;
                    ReleaseVram(dev, sz);
                    b.Dispose();
                }
                break;
            case "plan":
                EnsureDisposeDevice(_planDevices, kind, id, expectedPhysicalDevice);
                if (_plans.Remove(id, out IGpuPlan? p))
                {
                    _planDevices.Remove(id);
                    p.Dispose();
                }
                break;
            case "store":
                EnsureDisposeDevice(_storeDevices, kind, id, expectedPhysicalDevice);
                if (_stores.Remove(id, out IGpuWeightStore? s))
                {
                    int dev = _storeDevices.Remove(id, out int d) ? d : _hostGpu.DeviceIndex;
                    if (_storeSizes.Remove(id, out ulong ssz)) ReleaseVram(dev, ssz);
                    s.Dispose();
                }
                break;
            case "patch":
                EnsureDisposeDevice(_patchDevices, kind, id, expectedPhysicalDevice);
                if (_patches.Remove(id, out IGpuWeightPatch? lp))
                {
                    int dev = _patchDevices.Remove(id, out int d) ? d : _hostGpu.DeviceIndex;
                    if (_patchSizes.Remove(id, out ulong psz)) ReleaseVram(dev, psz);
                    lp.Dispose();
                }
                break;
            case "tok":
                // Tokenizers are CPU-only resources with no GPU device ownership.
                if (_tokenizers.Remove(id, out ITokenizerService? tk) && tk is IDisposable td) td.Dispose();
                break;
            case "ev":
                EnsureDisposeDevice(_eventDevices, kind, id, expectedPhysicalDevice);
                if (_events.Remove(id, out IGpuEvent? ev))
                {
                    _eventDevices.Remove(id);
                    ev.Dispose();
                }
                break;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IGpuEvent ev in _events.Values) { try { ev.Dispose(); } catch { } }
        _events.Clear();
        _eventDevices.Clear();
        foreach (IGpuPlan p in _plans.Values) { try { p.Dispose(); } catch { } }
        _plans.Clear();
        _planDevices.Clear();
        foreach (string bid in _ownedBufferSizes.Keys)
        {
            if (_buffers.TryGetValue(bid, out IGpuBuffer? b)) { try { b.Dispose(); } catch { } }
        }
        _ownedBufferSizes.Clear();
        _buffers.Clear();
        _bufferDevices.Clear();
        foreach (IGpuWeightPatch lp in _patches.Values) { try { lp.Dispose(); } catch { } }
        _patches.Clear();
        _patchSizes.Clear();
        _patchDevices.Clear();
        foreach (IGpuWeightStore st in _stores.Values) { try { st.Dispose(); } catch { } }
        _stores.Clear();
        _storeSizes.Clear();
        _storeDevices.Clear();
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
        foreach (DeviceQuotaState state in _deviceQuotas.Values) state.TrackedVramBytes = 0;
    }
}
