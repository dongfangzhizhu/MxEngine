using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.LongCatAvatar;
using MxEngine.Nodes.MiniMaxH3;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.YuE2;
using MxEngine.Nodes.ZImage;
using MxEngine.Platform;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Isolated GPU inference Worker process (AGENTS.md C-17, C-20, A-60..A-65).
/// Runs startup self-check before accepting jobs; handles versioned NDJSON IPC commands on stdin/stdout.
/// </summary>
public static class Program
{
    private const int SelfCheckFailedExitCode = 71;

    /// <summary>Worker entry point supporting <c>--ipc</c> and <c>--self-check</c>.</summary>
    public static int Main(string[] args)
    {
        bool ipcMode = args.Contains("--ipc", StringComparer.OrdinalIgnoreCase);
        bool skipGpuInit = args.Contains("--no-gpu", StringComparer.OrdinalIgnoreCase);

        if (!ipcMode)
        {
            Console.WriteLine("MxEngine.Worker: use --ipc to run as supervised worker process.");
            return 0;
        }

        MxContextHandle? ctx = null;
        MossImageHostServices? host = null;

        try
        {
            if (!skipGpuInit)
            {
                string? nativeLib = FindArgValue(args, "--native-lib");
                if (!string.IsNullOrWhiteSpace(nativeLib))
                {
                    MxNativeMethods.SetNativeLibrarySearchPath(nativeLib);
                }

                SelfCheckReport check = StartupSelfCheck.Run(deviceIndex: 0);
                if (!check.Passed)
                {
                    Console.Error.WriteLine(check.ToJson());
                    return SelfCheckFailedExitCode;
                }

                // Audit P1-05: dynamic VRAM budget from DeviceQuery (88% of total) with --vram-budget-gb override
                ulong vramBudgetBytes = ComputeVramBudgetBytes(args, deviceIndex: 0);
                MxCtxOptions opts = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DeviceIndex = 0,
                    VramBudgetBytes = vramBudgetBytes,
                };
                MxStatus st = MxNativeMethods.ContextCreate(in opts, out ctx);
                if (st != MxStatus.Ok)
                {
                    Console.Error.WriteLine($"Failed to create CUDA context: {st} ({MxNativeMethods.GetLastError()})");
                    return SelfCheckFailedExitCode;
                }
            }

            // Signal readiness to supervisor
            Console.Out.WriteLine(WorkerIpcProtocol.Serialize(new WorkerIpcResponse(
                WorkerIpcProtocol.CurrentVersion,
                RequestId: "ready",
                Success: true,
                WorkerPid: Environment.ProcessId)));
            Console.Out.Flush();

            var executor = new GraphExecutor();
            string? line;
            while ((line = Console.In.ReadLine()) is not null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;

                WorkerIpcResponse resp;
                string currentRequestId = "error";
                try
                {
                    WorkerIpcRequest req = WorkerIpcProtocol.DeserializeRequest(line);
                    currentRequestId = string.IsNullOrWhiteSpace(req.RequestId) ? "error" : req.RequestId;
                    if (req.Command == "shutdown")
                    {
                        Console.Out.WriteLine(WorkerIpcProtocol.Serialize(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: true, WorkerPid: Environment.ProcessId)));
                        Console.Out.Flush();
                        break;
                    }

                    if (req.Command == "ping")
                    {
                        resp = new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: true, WorkerPid: Environment.ProcessId);
                    }
                    else if (req.Command == "t2i")
                    {
                        if (ctx is null || req.T2I is null)
                        {
                            resp = new WorkerIpcResponse(
                                WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: false,
                                ErrorCode: "INVALID_STATE", ErrorMessage: "GPU context or T2I payload missing.",
                                WorkerPid: Environment.ProcessId);
                        }
                        else
                        {
                            BpeTokenizer? tok = !string.IsNullOrWhiteSpace(req.T2I.TokenizerDir) && Directory.Exists(req.T2I.TokenizerDir)
                                ? BpeTokenizer.LoadFromDirectory(req.T2I.TokenizerDir)
                                : null;
                            host ??= new MossImageHostServices(ctx, tok);
                            resp = ExecuteT2I(ctx, host, executor, req.RequestId, req.T2I);
                        }
                    }
                    else if (req.Command == "workflow")
                    {
                        if (ctx is null || string.IsNullOrWhiteSpace(req.WorkflowJson))
                        {
                            resp = new WorkerIpcResponse(
                                WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: false,
                                ErrorCode: "INVALID_STATE", ErrorMessage: "GPU context or workflow_json missing.",
                                WorkerPid: Environment.ProcessId);
                        }
                        else
                        {
                            string? modelsDir = FindArgValue(args, "--models-dir");
                            string? tokDir = FindArgValue(args, "--tokenizer-dir");
                            BpeTokenizer? tok = !string.IsNullOrWhiteSpace(tokDir) && Directory.Exists(tokDir)
                                ? BpeTokenizer.LoadFromDirectory(tokDir)
                                : null;
                            host ??= new MossImageHostServices(ctx, tok);
                            resp = ExecuteDynamicWorkflow(ctx, host, executor, req.RequestId, req.WorkflowJson, modelsDir);
                        }
                    }
                    else
                    {
                        resp = new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: false,
                            ErrorCode: "UNKNOWN_COMMAND", ErrorMessage: $"Unknown command '{req.Command}'.",
                            WorkerPid: Environment.ProcessId);
                    }
                }
                catch (Exception ex)
                {
                    // Audit P1-01: preserve original RequestId so caller correlates error responses accurately
                    resp = new WorkerIpcResponse(
                        WorkerIpcProtocol.CurrentVersion, RequestId: currentRequestId, Success: false,
                        ErrorCode: ex.GetType().Name, ErrorMessage: ex.Message,
                        WorkerPid: Environment.ProcessId);
                }

                Console.Out.WriteLine(WorkerIpcProtocol.Serialize(resp));
                Console.Out.Flush();
            }

            return 0;
        }
        finally
        {
            host?.Dispose();
            ctx?.Dispose();
        }
    }

    private static WorkerIpcResponse ExecuteT2I(
        MxContextHandle ctx,
        MossImageHostServices host,
        GraphExecutor executor,
        string requestId,
        T2IJobPayload job)
    {
        Stopwatch sw = Stopwatch.StartNew();
        bool useLora = !string.IsNullOrWhiteSpace(job.LoraPath);

        var nodes = new List<GraphNodeInstance>
        {
            new("load_te", new MossImageTextEncoderLoaderNode(), new Dictionary<string, object?> { ["text_encoder_path"] = job.TextEncoderPath }),
            new("load_dit", new MossImageDitLoaderNode(), new Dictionary<string, object?> { ["checkpoint_path"] = job.DitPath }),
            new("load_vae", new MossImageVaeLoaderNode(), new Dictionary<string, object?> { ["vae_path"] = job.VaePath }),
            new("pos_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = job.Prompt }),
            new("neg_enc", new TextEncodeNode(), new Dictionary<string, object?> { ["text"] = job.NegativePrompt }),
            new("empty_lat", new EmptyLatentNode(), new Dictionary<string, object?>
            {
                ["width"] = job.Width,
                ["height"] = job.Height,
                ["batch_size"] = 1,
                ["channels"] = 128,
                ["downsample"] = 16,
                ["model_family"] = "moss_image_r4",
            }),
            new("sample", new KSamplerNode(), new Dictionary<string, object?>
            {
                ["seed"] = job.Seed,
                ["steps"] = job.Steps,
                ["cfg"] = job.Cfg,
                ["shift"] = job.Shift,
            }),
            new("decode", new VaeDecodeNode(), new Dictionary<string, object?>()),
            new("save", new SaveImageNode(), new Dictionary<string, object?> { ["output_path"] = job.OutputPath }),
        };

        var edges = new List<GraphEdge>
        {
            new("load_te", "text_encoder", "pos_enc", "text_encoder"),
            new("load_te", "text_encoder", "neg_enc", "text_encoder"),
            new("pos_enc", "conditioning", "sample", "positive"),
            new("neg_enc", "conditioning", "sample", "negative"),
            new("empty_lat", "latent", "sample", "latent"),
            new("sample", "latent", "decode", "latent"),
            new("load_vae", "vae", "decode", "vae"),
            new("decode", "image", "save", "image"),
        };

        if (useLora)
        {
            nodes.Add(new("apply_lora", new LoraLoaderNode(), new Dictionary<string, object?>
            {
                ["lora_path"] = job.LoraPath,
                ["strength"] = job.LoraStrength,
            }));
            edges.Add(new("load_dit", "model", "apply_lora", "model"));
            edges.Add(new("apply_lora", "model", "sample", "model"));
        }
        else
        {
            edges.Add(new("load_dit", "model", "sample", "model"));
        }

        var services = new Dictionary<Type, object>
        {
            [typeof(IModelAssetLoader)] = host,
            [typeof(IDiffusionSamplerService)] = host,
            [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
        };

        _ = executor.Execute(new WorkflowGraph(FormatVersion: 1, nodes, edges), services);
        sw.Stop();

        MxMemStats mem = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        _ = MxNativeMethods.ContextMemStats(ctx, ref mem);

        return new WorkerIpcResponse(
            WorkerIpcProtocol.CurrentVersion,
            requestId,
            Success: true,
            OutputPath: job.OutputPath,
            ElapsedMs: sw.Elapsed.TotalMilliseconds,
            WeightVramBytes: mem.WeightCurrentBytes,
            ActPeakVramBytes: mem.ActivationPeakBytes,
            WorkerPid: Environment.ProcessId);
    }

    /// <summary>Exposes the complete Worker node factory table for WebUI-to-Worker parity verification (Audit S0-01).</summary>
    public static IReadOnlyDictionary<string, Func<NodeBase>> RegisteredNodeFactories => s_nodeFactory;

    private static readonly Dictionary<string, Func<NodeBase>> s_nodeFactory = new(StringComparer.Ordinal)
    {
        // MOSS-Image & Core Image
        ["moss_image.text_encoder_loader"] = static () => new MossImageTextEncoderLoaderNode(),
        ["moss_image.dit_loader"] = static () => new MossImageDitLoaderNode(),
        ["moss_image.vae_loader"] = static () => new MossImageVaeLoaderNode(),
        ["moss_image.layout_prompt"] = static () => new MossImageLayoutPromptNode(),
        ["core.lora_loader"] = static () => new LoraLoaderNode(),
        ["core.text_encode"] = static () => new TextEncodeNode(),
        ["core.empty_latent"] = static () => new EmptyLatentNode(),
        ["core.load_image"] = static () => new LoadImageNode(),
        ["core.vae_encode"] = static () => new VaeEncodeNode(),
        ["core.ksampler"] = static () => new KSamplerNode(),
        ["core.vae_decode"] = static () => new VaeDecodeNode(),
        ["core.save_image"] = static () => new SaveImageNode(),
        // Shared Video / Audio / Schedule Core Nodes
        ["core.load_audio"] = static () => new LoadAudioNode(),
        ["core.save_audio"] = static () => new SaveAudioNode(),
        ["core.get_audio_duration"] = static () => new GetAudioDurationNode(),
        ["core.audio_encoder_loader"] = static () => new AudioEncoderLoaderNode(),
        ["core.audio_encode"] = static () => new AudioEncodeNode(),
        ["core.create_video"] = static () => new CreateVideoNode(),
        ["core.concatenate_video"] = static () => new ConcatenateVideoNode(),
        ["core.save_video"] = static () => new SaveVideoNode(),
        ["core.split_sigmas"] = static () => new SplitSigmasNode(),
        // LongCat-Video-Avatar
        ["longcat.avatar_to_video"] = static () => new LongCatAvatarToVideoNode(),
        ["longcat.cache"] = static () => new LongCatCacheNode(),
        // MiniMax-H3-V8
        ["minimax.hyperflow_sigmas"] = static () => new HyperFlowSigmasNode(),
        ["minimax.image_to_video"] = static () => new MiniMaxH3ImageToVideoNode(),
        ["minimax.reference_to_video"] = static () => new MiniMaxH3ReferenceToVideoNode(),
        // Z-Image (V6 / ControlNet / Nunchaku)
        ["zimage.sampling_auraflow"] = static () => new ModelSamplingAuraFlowNode(),
        ["zimage.conditioning_zero_out"] = static () => new ConditioningZeroOutNode(),
        ["zimage.controlnet_apply"] = static () => new ZImageControlNetApplyNode(),
        ["zimage.nunchaku_dit_loader"] = static () => new NunchakuZImageDiTLoaderNode(),
        ["zimage.nunchaku_lora_loader"] = static () => new NunchakuZImageLoraLoaderNode(),
        // Qwen-Image 2.1 / 2.1-V4
        ["qwen_image.text_encode_21"] = static () => new TextEncodeQwenImage21Node(),
        ["qwen_image.cache_21"] = static () => new QwenImage21CacheNode(),
        // YuE2 Music
        ["yue2.empty_latent_audio"] = static () => new EmptyYuE2LatentAudioNode(),
        ["yue2.sheetsage2_audio_to_abc"] = static () => new SheetSage2AudioToAbcNode(),
        ["yue2.generate_abc"] = static () => new YuE2GenerateAbcNode(),
        ["yue2.generate_music"] = static () => new YuE2GenerateMusicNode(),
    };

    private static WorkerIpcResponse ExecuteDynamicWorkflow(
        MxContextHandle ctx,
        MossImageHostServices host,
        GraphExecutor executor,
        string requestId,
        string workflowJson,
        string? modelsDir)
    {
        Stopwatch sw = Stopwatch.StartNew();
        JsonObject root = JsonNode.Parse(workflowJson)?.AsObject()
            ?? throw new InvalidDataException("Workflow JSON must be an object.");

        int schemaVer = root["schema_version"]?.GetValue<int>() ?? 0;
        if (schemaVer != 1)
        {
            throw new InvalidDataException($"Unsupported workflow schema_version={schemaVer} (expected 1).");
        }

        JsonArray nodesArr = root["nodes"]?.AsArray() ?? throw new InvalidDataException("Missing 'nodes' array.");
        JsonArray edgesArr = root["edges"]?.AsArray() ?? new JsonArray();

        var nodes = new List<GraphNodeInstance>(nodesArr.Count);
        foreach (JsonNode? nNode in nodesArr)
        {
            JsonObject nObj = nNode?.AsObject() ?? throw new InvalidDataException("Invalid node entry.");
            string id = nObj["id"]?.GetValue<string>() ?? throw new InvalidDataException("Node missing 'id'.");
            string typeId = nObj["type_id"]?.GetValue<string>() ?? throw new InvalidDataException("Node missing 'type_id'.");
            if (!s_nodeFactory.TryGetValue(typeId, out Func<NodeBase>? factory))
            {
                throw new InvalidDataException($"Unknown node type_id '{typeId}'.");
            }

            NodeBase nodeInst = factory();
            var literals = new Dictionary<string, object?>(StringComparer.Ordinal);
            if (nObj["widgets"] is JsonObject wObj)
            {
                foreach (KeyValuePair<string, JsonNode?> kv in wObj)
                {
                    literals[kv.Key] = ConvertWidgetValue(typeId, kv.Key, kv.Value, modelsDir);
                }
            }

            // Fill standard defaults for EmptyLatentNode if omitted by WebUI
            if (typeId == "core.empty_latent")
            {
                literals.TryAdd("batch_size", 1);
                literals.TryAdd("channels", 128);
                literals.TryAdd("downsample", 16);
                literals.TryAdd("model_family", "moss_image_r4");
            }

            nodes.Add(new GraphNodeInstance(id, nodeInst, literals));
        }

        var edges = new List<GraphEdge>(edgesArr.Count);
        foreach (JsonNode? eNode in edgesArr)
        {
            JsonObject eObj = eNode?.AsObject() ?? throw new InvalidDataException("Invalid edge entry.");
            edges.Add(new GraphEdge(
                eObj["from_node"]!.GetValue<string>(),
                eObj["from_port"]!.GetValue<string>(),
                eObj["to_node"]!.GetValue<string>(),
                eObj["to_port"]!.GetValue<string>()));
        }

        var services = new Dictionary<Type, object>
        {
            [typeof(IModelAssetLoader)] = host,
            [typeof(IDiffusionSamplerService)] = host,
            [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
        };

        GraphExecutionResult result = executor.Execute(new WorkflowGraph(FormatVersion: 1, nodes, edges), services);
        sw.Stop();

        string? savedPath = null;
        foreach (IReadOnlyDictionary<string, object?> outMap in result.Outputs.Values)
        {
            if (outMap.TryGetValue("saved_path", out object? sp) && sp is string s)
            {
                savedPath = s;
            }
        }

        MxMemStats mem = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        _ = MxNativeMethods.ContextMemStats(ctx, ref mem);

        return new WorkerIpcResponse(
            WorkerIpcProtocol.CurrentVersion,
            requestId,
            Success: true,
            OutputPath: savedPath,
            ElapsedMs: sw.Elapsed.TotalMilliseconds,
            WeightVramBytes: mem.WeightCurrentBytes,
            ActPeakVramBytes: mem.ActivationPeakBytes,
            WorkerPid: Environment.ProcessId);
    }

    private static object? ConvertWidgetValue(string typeId, string key, JsonNode? val, string? modelsDir)
    {
        if (val is null) return null;
        if (val is JsonValue jv)
        {
            if (jv.TryGetValue(out string? s))
            {
                if (!string.IsNullOrWhiteSpace(modelsDir) && !Path.IsPathRooted(s))
                {
                    string? sub = (typeId, key) switch
                    {
                        ("moss_image.text_encoder_loader", "text_encoder_path") => "text_encoders",
                        ("moss_image.dit_loader", "checkpoint_path") => "diffusion_models",
                        ("moss_image.vae_loader", "vae_path") => "vae",
                        ("core.lora_loader", "lora_path") => "loras",
                        _ => null,
                    };
                    if (sub is not null)
                    {
                        string candidate = Path.Combine(modelsDir, sub, s);
                        if (File.Exists(candidate)) return candidate;
                    }
                }
                return s;
            }
            if (key == "seed" && jv.TryGetValue(out long l)) return l;
            if ((key is "width" or "height" or "steps" or "batch_size" or "channels" or "downsample") && jv.TryGetValue(out int i)) return i;
            if (jv.TryGetValue(out double d)) return (float)d;
            if (jv.TryGetValue(out bool b)) return b;
        }
        return val.ToJsonString();
    }

    private static ulong ComputeVramBudgetBytes(string[] args, int deviceIndex)
    {
        string? overrideGb = FindArgValue(args, "--vram-budget-gb");
        if (!string.IsNullOrWhiteSpace(overrideGb) &&
            double.TryParse(overrideGb, System.Globalization.CultureInfo.InvariantCulture, out double gb) && gb > 0.5)
        {
            return (ulong)(gb * 1024.0 * 1024.0 * 1024.0);
        }

        var info = new MxDeviceInfo
        {
            StructSize = (uint)Marshal.SizeOf<MxDeviceInfo>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
        };
        if (MxNativeMethods.DeviceQuery(deviceIndex, ref info) == MxStatus.Ok && info.TotalVramBytes > 0)
        {
            // Reserve 12% safety margin for CUDA driver, WDDM display compositor, and cuBLASLt workspaces
            return (ulong)(info.TotalVramBytes * 0.88);
        }

        return 20UL * 1024UL * 1024UL * 1024UL;
    }

    private static string? FindArgValue(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
            {
                return args[i + 1];
            }
        }
        return null;
    }
}
