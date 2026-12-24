using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using MxEngine.Engine;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.ZImage;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Runtime;
using MxEngine.Tokenizers;

namespace MxEngine.Worker;

/// <summary>
/// Isolated GPU inference Worker process (AGENTS.md C-17, C-20, A-60..A-65).
/// Runs startup self-check before accepting jobs; handles versioned NDJSON IPC commands on stdin/stdout.
/// Supports <c>--plugins-dir</c> to load isolated plugins (AGENTS.md A-56..A-59).
/// </summary>
public static class Program
{
    private const int SelfCheckFailedExitCode = 71;
    private const int PluginLoadFailedExitCode = 72;

    /// <summary>
    /// Offline CLI packaging tool converting a <c>.safetensors</c> checkpoint into a versioned <c>.mxenc</c>
    /// (MXENC001, AES-256-GCM per-tensor AEAD) encrypted weight container (Audit C-5, C-21).
    /// Usage: <c>MxEngine.Worker --encrypt-weights &lt;in.safetensors&gt; &lt;out.mxenc&gt; (--key-hex &lt;64-hex&gt; | --key-file &lt;path&gt;)</c>
    /// </summary>
    public static int RunEncryptWeightsCli(string[] args)
    {
        int flagIdx = Array.FindIndex(args, static a => a.Equals("--encrypt-weights", StringComparison.OrdinalIgnoreCase));
        if (flagIdx < 0 || flagIdx + 2 >= args.Length)
        {
            Console.Error.WriteLine("Usage: MxEngine.Worker --encrypt-weights <input.safetensors> <output.mxenc> (--key-hex <64-hex> | --key-file <path>)");
            return 2;
        }
        string inputPath = args[flagIdx + 1];
        string outputPath = args[flagIdx + 2];
        string? keyHex = FindArgValue(args, "--key-hex");
        string? keyFile = FindArgValue(args, "--key-file");
        if (string.IsNullOrWhiteSpace(keyHex) && !string.IsNullOrWhiteSpace(keyFile))
        {
            keyHex = File.ReadAllText(keyFile).Trim();
        }
        if (string.IsNullOrWhiteSpace(keyHex))
        {
            Console.Error.WriteLine("Error: specify --key-hex <64-hex-chars> or --key-file <path>.");
            return 2;
        }

        byte[] key32;
        try
        {
            key32 = Convert.FromHexString(keyHex.Trim());
        }
        catch (FormatException ex)
        {
            Console.Error.WriteLine($"Error: invalid --key-hex format: {ex.Message}");
            return 2;
        }
        if (key32.Length != 32)
        {
            CryptographicOperations.ZeroMemory(key32);
            Console.Error.WriteLine($"Error: AES-256-GCM key must be exactly 32 bytes (64 hex chars), got {key32.Length} bytes.");
            return 2;
        }

        try
        {
            EncryptedWeightContainer.EncryptSafeTensors(inputPath, outputPath, key32);
            EncryptedWeightHeader hdr = EncryptedWeightContainer.ReadHeader(outputPath);
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                status = "ok",
                input = Path.GetFullPath(inputPath),
                output = Path.GetFullPath(outputPath),
                container_version = hdr.ContainerVersion,
                algorithm = hdr.Algorithm,
                fingerprint = hdr.Fingerprint,
                tensors = hdr.Tensors.Count,
            }));
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error encrypting weights: {ex.Message}");
            return 1;
        }
        finally
        {
            CryptographicOperations.ZeroMemory(key32);
        }
    }

    /// <summary>Worker entry point supporting <c>--ipc</c>, <c>--self-check</c>, and <c>--plugins-dir</c>.</summary>
    public static int Main(string[] args)
    {
        // Audit C-5: Offline CLI packaging tool for AES-256-GCM encrypted .mxenc commercial weights
        if (args.Contains("--encrypt-weights", StringComparer.OrdinalIgnoreCase))
        {
            return RunEncryptWeightsCli(args);
        }

        // Audit F03: Out-of-process OS sandbox mode for untrusted third-party plugins!
        string? sandboxPluginDir = FindArgValue(args, "--plugin-sandbox");
        if (!string.IsNullOrWhiteSpace(sandboxPluginDir))
        {
            return RunPluginSandboxMode(sandboxPluginDir, args);
        }

        bool ipcMode = args.Contains("--ipc", StringComparer.OrdinalIgnoreCase);
        bool skipGpuInit = args.Contains("--no-gpu", StringComparer.OrdinalIgnoreCase);

        if (!ipcMode)
        {
            Console.WriteLine("MxEngine.Worker: use --ipc to run as supervised worker process.");
            return 0;
        }

        MxContextHandle? ctx = null;
        MossImageHostServices? host = null;
        PluginHost? pluginHost = null;

        try
        {
            // A-56..A-59, Audit P0-06: load plugins with optional integrity/signature/permission enforcement; failures refuse startup (C-20).
            string? pluginsDirArg = FindArgValue(args, "--plugins-dir");
            if (!string.IsNullOrWhiteSpace(pluginsDirArg))
            {
                try
                {
                    PluginLoadOptions pluginOptions = BuildPluginLoadOptions(args);
                    pluginHost = PluginHost.LoadFromDirectories(SplitPluginDirs(pluginsDirArg), pluginOptions);
                    s_nodeFactory = MergeNodeFactories(pluginHost);
                    if (pluginHost.ModelFamilyProviders.Count > 0)
                    {
                        // E-06: validate plugin model family providers against built-ins before serving (C-20).
                        ModelFamilyRegistry probeRegistry = BuiltInModelFamilies.CreateRegistry(host: null);
                        probeRegistry.RegisterRange(pluginHost.ModelFamilyProviders);
                    }
                    foreach (LoadedPlugin plugin in pluginHost.Plugins)
                    {
                        Console.Error.WriteLine(
                            $"[MxEngine.Worker] Loaded plugin {plugin.Manifest.PluginId} v{plugin.Manifest.Version} " +
                            $"({plugin.NodeFactories.Count} nodes, {plugin.ModelFamilyProviders.Count} model families): " +
                            $"{string.Join(", ", plugin.NodeFactories.Keys.OrderBy(static k => k, StringComparer.Ordinal))}");
                    }
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine(JsonSerializer.Serialize(new
                    {
                        error = "plugin_load_failed",
                        error_type = ex.GetType().Name,
                        message = ex.Message,
                        plugins_dir = pluginsDirArg,
                    }));
                    return PluginLoadFailedExitCode;
                }
            }
            else
            {
                s_nodeFactory = s_builtInNodeFactory;
            }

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
            object stdoutLock = new();
            void WriteResponse(WorkerIpcResponse response)
            {
                lock (stdoutLock)
                {
                    Console.Out.WriteLine(WorkerIpcProtocol.Serialize(response));
                    Console.Out.Flush();
                }
            }

            WriteResponse(new WorkerIpcResponse(
                WorkerIpcProtocol.CurrentVersion,
                RequestId: "ready",
                Success: true,
                WorkerPid: Environment.ProcessId));

            // A-48: executor gets a port registry containing built-in + plugin-declared port types.
            var portRegistry = new PortTypeRegistry();
            if (pluginHost is not null)
            {
                foreach (string portType in pluginHost.PortTypes) portRegistry.Register(portType);
            }
            var executor = new GraphExecutor(portRegistry);

            // Audit P1-01 & P3-01: multiplexed IPC loop — control commands (ping, nodes, cancel, shutdown) are
            // answered immediately even while a heavy GPU job is executing; GPU jobs run on a dedicated serialized
            // consumer with per-request CancellationTokenSource for cooperative cancellation without killing Worker!
            var activeJobs = new ConcurrentDictionary<string, CancellationTokenSource>(StringComparer.Ordinal);
            var jobChannel = Channel.CreateUnbounded<(WorkerIpcRequest Request, CancellationTokenSource Cts)>(
                new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });

            Task jobConsumer = Task.Run(() =>
            {
                foreach ((WorkerIpcRequest jobReq, CancellationTokenSource jobCts) in jobChannel.Reader.ReadAllAsync().ToBlockingEnumerable())
                {
                    WorkerIpcResponse jobResp;
                    try
                    {
                        jobCts.Token.ThrowIfCancellationRequested();
                        Action<string, int, int, bool> progressCallback = (nodeId, step, total, cached) =>
                        {
                            WriteResponse(new WorkerIpcResponse(
                                WorkerIpcProtocol.CurrentVersion,
                                jobReq.RequestId,
                                Success: true,
                                WorkerPid: Environment.ProcessId,
                                EventType: "progress",
                                NodeId: nodeId,
                                Step: step,
                                TotalSteps: total,
                                Message: cached ? "cached" : "executing"));
                        };

                        if (jobReq.Command == "t2i")
                        {
                            if (ctx is null || jobReq.T2I is null)
                            {
                                jobResp = new WorkerIpcResponse(
                                    WorkerIpcProtocol.CurrentVersion, jobReq.RequestId, Success: false,
                                    ErrorCode: "INVALID_STATE", ErrorMessage: "GPU context or T2I payload missing.",
                                    WorkerPid: Environment.ProcessId);
                            }
                            else
                            {
                                BpeTokenizer? tok = !string.IsNullOrWhiteSpace(jobReq.T2I.TokenizerDir) && Directory.Exists(jobReq.T2I.TokenizerDir)
                                    ? BpeTokenizer.LoadFromDirectory(jobReq.T2I.TokenizerDir)
                                    : null;
                                if (host is null)
                                {
                                    host = new MossImageHostServices(ctx, tok, pluginHost: pluginHost);
                                    pluginHost?.LoadNativeExtensions(host.NativeExtensionLoader);
                                }
                                jobResp = ExecuteT2I(ctx, host, executor, pluginHost, jobReq.RequestId, jobReq.T2I, progressCallback, jobCts.Token);
                            }
                        }
                        else if (jobReq.Command == "workflow")
                        {
                            if (string.IsNullOrWhiteSpace(jobReq.WorkflowJson))
                            {
                                jobResp = new WorkerIpcResponse(
                                    WorkerIpcProtocol.CurrentVersion, jobReq.RequestId, Success: false,
                                    ErrorCode: "INVALID_STATE", ErrorMessage: "workflow_json missing.",
                                    WorkerPid: Environment.ProcessId);
                            }
                            else
                            {
                                string? modelsDir = FindArgValue(args, "--models-dir");
                                string? tokDir = FindArgValue(args, "--tokenizer-dir");
                                BpeTokenizer? tok = ctx is not null && !string.IsNullOrWhiteSpace(tokDir) && Directory.Exists(tokDir)
                                    ? BpeTokenizer.LoadFromDirectory(tokDir)
                                    : null;
                                if (ctx is not null && host is null)
                                {
                                    host = new MossImageHostServices(ctx, tok, pluginHost: pluginHost);
                                    pluginHost?.LoadNativeExtensions(host.NativeExtensionLoader);
                                }
                                jobResp = ExecuteDynamicWorkflow(ctx, host, executor, pluginHost, jobReq.RequestId, jobReq.WorkflowJson, modelsDir, progressCallback, jobCts.Token);
                            }
                        }
                        else
                        {
                            jobResp = new WorkerIpcResponse(
                                WorkerIpcProtocol.CurrentVersion, jobReq.RequestId, Success: false,
                                ErrorCode: "UNKNOWN_COMMAND", ErrorMessage: $"Unknown job command '{jobReq.Command}'.",
                                WorkerPid: Environment.ProcessId);
                        }
                    }
                    catch (OperationCanceledException)
                    {
                        jobResp = new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, jobReq.RequestId, Success: false,
                            ErrorCode: "CANCELLED", ErrorMessage: "Job cancelled cooperatively; GPU context preserved.",
                            WorkerPid: Environment.ProcessId);
                    }
                    catch (Exception ex)
                    {
                        jobResp = new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, jobReq.RequestId, Success: false,
                            ErrorCode: ex.GetType().Name, ErrorMessage: ex.Message,
                            WorkerPid: Environment.ProcessId);
                    }
                    finally
                    {
                        activeJobs.TryRemove(jobReq.RequestId, out _);
                        jobCts.Dispose();
                    }

                    WriteResponse(jobResp);
                }
            });

            string? line;
            while ((line = Console.In.ReadLine()) is not null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;

                string currentRequestId = "error";
                try
                {
                    WorkerIpcRequest req = WorkerIpcProtocol.DeserializeRequest(line);
                    currentRequestId = string.IsNullOrWhiteSpace(req.RequestId) ? "error" : req.RequestId;
                    if (req.Command == "shutdown")
                    {
                        foreach (CancellationTokenSource active in activeJobs.Values)
                        {
                            try { active.Cancel(); } catch (ObjectDisposedException) { }
                        }
                        WriteResponse(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: true, WorkerPid: Environment.ProcessId));
                        break;
                    }

                    if (req.Command == "ping")
                    {
                        WriteResponse(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: true, WorkerPid: Environment.ProcessId));
                    }
                    else if (req.Command == "nodes")
                    {
                        WriteResponse(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion,
                            req.RequestId,
                            Success: true,
                            WorkerPid: Environment.ProcessId,
                            Nodes: BuildNodeCatalog(pluginHost),
                            ComfyMappings: BuildComfyMappings(pluginHost)));
                    }
                    else if (req.Command == "cancel")
                    {
                        string targetId = req.CancelRequestId ?? string.Empty;
                        bool found = false;
                        if (!string.IsNullOrWhiteSpace(targetId) &&
                            activeJobs.TryGetValue(targetId, out CancellationTokenSource? targetCts))
                        {
                            try { targetCts.Cancel(); found = true; } catch (ObjectDisposedException) { }
                        }
                        WriteResponse(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion,
                            req.RequestId,
                            Success: true,
                            WorkerPid: Environment.ProcessId,
                            Message: found ? "cancellation_requested" : "not_found"));
                    }
                    else if (req.Command is "t2i" or "workflow")
                    {
                        var jobCts = new CancellationTokenSource();
                        activeJobs[req.RequestId] = jobCts;
                        if (!jobChannel.Writer.TryWrite((req, jobCts)))
                        {
                            activeJobs.TryRemove(req.RequestId, out _);
                            jobCts.Dispose();
                            WriteResponse(new WorkerIpcResponse(
                                WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: false,
                                ErrorCode: "SHUTTING_DOWN", ErrorMessage: "Worker job queue is closed.",
                                WorkerPid: Environment.ProcessId));
                        }
                    }
                    else
                    {
                        WriteResponse(new WorkerIpcResponse(
                            WorkerIpcProtocol.CurrentVersion, req.RequestId, Success: false,
                            ErrorCode: "UNKNOWN_COMMAND", ErrorMessage: $"Unknown command '{req.Command}'.",
                            WorkerPid: Environment.ProcessId));
                    }
                }
                catch (Exception ex)
                {
                    // Audit P1-01: preserve original RequestId so caller correlates error responses accurately
                    WriteResponse(new WorkerIpcResponse(
                        WorkerIpcProtocol.CurrentVersion, RequestId: currentRequestId, Success: false,
                        ErrorCode: ex.GetType().Name, ErrorMessage: ex.Message,
                        WorkerPid: Environment.ProcessId));
                }
            }

            jobChannel.Writer.TryComplete();
            jobConsumer.Wait(TimeSpan.FromSeconds(5));
            return 0;
        }
        finally
        {
            pluginHost?.Dispose();
            host?.Dispose();
            ctx?.Dispose();
        }
    }

    private static WorkerIpcResponse ExecuteT2I(
        MxContextHandle ctx,
        MossImageHostServices host,
        GraphExecutor executor,
        PluginHost? pluginHost,
        string requestId,
        T2IJobPayload job,
        Action<string, int, int, bool>? onNodeProgress = null,
        CancellationToken cancellationToken = default)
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

        _ = executor.Execute(new WorkflowGraph(FormatVersion: 1, nodes, edges), BuildServices(host, pluginHost), onNodeProgress, cancellationToken);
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
            WorkerPid: Environment.ProcessId,
            Artifacts: [new ArtifactInfo(job.OutputPath, InferArtifactKind(job.OutputPath))]);
    }

    /// <summary>Exposes the active Worker node factory table for WebUI-to-Worker parity verification (Audit S0-01).</summary>
    public static IReadOnlyDictionary<string, Func<NodeBase>> RegisteredNodeFactories => s_nodeFactory;

    private static readonly Dictionary<string, Func<NodeBase>> s_builtInNodeFactory = new(StringComparer.Ordinal)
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
        // Generic primitives (E-14)
        ["core.primitive_string"] = static () => new PrimitiveStringNode(),
        ["core.primitive_int"] = static () => new PrimitiveIntNode(),
        ["core.primitive_float"] = static () => new PrimitiveFloatNode(),
        ["core.primitive_bool"] = static () => new PrimitiveBooleanNode(),
        ["core.seed"] = static () => new SeedNode(),
        ["core.conditioning_zero_out"] = static () => new MxEngine.Nodes.Core.ConditioningZeroOutNode(),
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
        // Z-Image (V6 / ControlNet / Nunchaku)
        ["zimage.sampling_auraflow"] = static () => new ModelSamplingAuraFlowNode(),
        ["zimage.conditioning_zero_out"] = static () => new MxEngine.Nodes.ZImage.ConditioningZeroOutNode(),
        ["zimage.controlnet_apply"] = static () => new ZImageControlNetApplyNode(),
        ["zimage.nunchaku_dit_loader"] = static () => new NunchakuZImageDiTLoaderNode(),
        ["zimage.nunchaku_lora_loader"] = static () => new NunchakuZImageLoraLoaderNode(),
        // Qwen-Image 2.1 / 2.1-V4
        ["qwen_image.text_encode_21"] = static () => new TextEncodeQwenImage21Node(),
        ["qwen_image.cache_21"] = static () => new QwenImage21CacheNode(),
    };

    private static Dictionary<string, Func<NodeBase>> s_nodeFactory = s_builtInNodeFactory;

    private static Dictionary<string, Func<NodeBase>> MergeNodeFactories(PluginHost pluginHost)
    {
        var merged = new Dictionary<string, Func<NodeBase>>(s_builtInNodeFactory, StringComparer.Ordinal);
        foreach ((string typeId, Func<NodeBase> factory) in pluginHost.NodeFactories)
        {
            if (!merged.TryAdd(typeId, factory))
            {
                throw new InvalidDataException($"Plugin node type_id '{typeId}' collides with a built-in node.");
            }
        }
        return merged;
    }

    private static string[] SplitPluginDirs(string raw) =>
        raw.Split([Path.PathSeparator, ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    private static Dictionary<Type, object> BuildServices(MossImageHostServices? host, PluginHost? pluginHost)
    {
        var services = new Dictionary<Type, object>
        {
            [typeof(IMediaCodecService)] = new DefaultMediaCodecService(),
        };
        if (host is not null)
        {
            services[typeof(IGpuComputeService)] = host.GpuCompute;
            services[typeof(INodeGpuComputeScopeResolver)] = host;
            services[typeof(IModelAssetLoader)] = host;
            services[typeof(IDiffusionSamplerService)] = host;
            services[typeof(IMusicPlanLlmService)] = host;
            services[typeof(IMusicConditioningService)] = host;
            services[typeof(IMusicAudioSamplerService)] = host;
        }
        if (pluginHost is not null)
        {
            foreach ((Type serviceType, object instance) in pluginHost.ResolveServices(services))
            {
                services[serviceType] = instance;
            }
        }
        return services;
    }

    private static WorkerIpcResponse ExecuteDynamicWorkflow(
        MxContextHandle? ctx,
        MossImageHostServices? host,
        GraphExecutor executor,
        PluginHost? pluginHost,
        string requestId,
        string workflowJson,
        string? modelsDir,
        Action<string, int, int, bool>? onNodeProgress = null,
        CancellationToken cancellationToken = default)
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
                    if (kv.Value is null) continue; // treat explicit null as omitted so descriptor defaults apply
                    literals[kv.Key] = ConvertWidgetValue(nodeInst, kv.Key, kv.Value, modelsDir);
                }
            }

            // Audit P1-02: apply server-side defaults declared on each node's PortDescriptor so API/imported
            // workflows behave identically to WebUI submissions (single source of truth lives with the node).
            ApplyNodeDefaults(nodeInst, literals);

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

        GraphExecutionResult result = executor.Execute(new WorkflowGraph(FormatVersion: 1, nodes, edges), BuildServices(host, pluginHost), onNodeProgress, cancellationToken);
        sw.Stop();

        var artifacts = new List<ArtifactInfo>();
        var seenPaths = new HashSet<string>(StringComparer.Ordinal);
        foreach (IReadOnlyDictionary<string, object?> outMap in result.Outputs.Values)
        {
            if (outMap.TryGetValue("saved_path", out object? sp) && sp is string s &&
                !string.IsNullOrWhiteSpace(s) && seenPaths.Add(s))
            {
                artifacts.Add(new ArtifactInfo(s, InferArtifactKind(s)));
            }
        }
        string? savedPath = artifacts.Count > 0 ? artifacts[^1].Path : null;

        MxMemStats mem = new();
        if (ctx is not null)
        {
            mem = new MxMemStats
            {
                StructSize = (uint)Marshal.SizeOf<MxMemStats>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            };
            _ = MxNativeMethods.ContextMemStats(ctx, ref mem);
        }

        return new WorkerIpcResponse(
            WorkerIpcProtocol.CurrentVersion,
            requestId,
            Success: true,
            OutputPath: savedPath,
            ElapsedMs: sw.Elapsed.TotalMilliseconds,
            WeightVramBytes: mem.WeightCurrentBytes,
            ActPeakVramBytes: mem.ActivationPeakBytes,
            WorkerPid: Environment.ProcessId,
            Artifacts: artifacts.Count > 0 ? artifacts : null);
    }

    /// <summary>
    /// Fills omitted literal inputs from <see cref="PortDescriptor.DefaultValue"/> declarations (Audit P1-02).
    /// Exposed for unit verification that direct Worker submissions match WebUI defaults.
    /// </summary>
    public static void ApplyNodeDefaults(NodeBase node, IDictionary<string, object?> literals)
    {
        ArgumentNullException.ThrowIfNull(node);
        ArgumentNullException.ThrowIfNull(literals);
        foreach (PortDescriptor input in node.Inputs)
        {
            if (input.DefaultValue is not null && !literals.ContainsKey(input.Name))
            {
                literals[input.Name] = input.DefaultValue;
            }
        }
    }

    /// <summary>
    /// Descriptor-driven widget coercion (E-05): uses each input's <see cref="PortDescriptor.ResolveValueKind"/>
    /// and <see cref="PortDescriptor.AssetRoot"/> instead of hardcoded key-name or typeId tables.
    /// Exposed for unit and plugin verification.
    /// </summary>
    public static object? ConvertWidgetValue(NodeBase node, string key, JsonNode? val, string? modelsDir = null)
    {
        ArgumentNullException.ThrowIfNull(node);
        if (val is null) return null;
        PortDescriptor? port = node.Inputs.FirstOrDefault(p => string.Equals(p.Name, key, StringComparison.Ordinal));
        if (val is not JsonValue jv)
        {
            return val.ToJsonString();
        }

        if (port is null)
        {
            // Undeclared extra widget: preserve JSON primitive shape without key-name hardcoding.
            if (jv.TryGetValue(out string? extraString)) return extraString;
            if (jv.TryGetValue(out bool extraBool)) return extraBool;
            if (jv.TryGetValue(out long extraLong)) return extraLong;
            if (jv.TryGetValue(out double extraDouble)) return (float)extraDouble;
            return val.ToJsonString();
        }

        string kind = port.ResolveValueKind();
        switch (kind)
        {
            case PortValueKinds.Path:
            {
                if (!jv.TryGetValue(out string? s))
                {
                    throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a string path.");
                }
                if (!string.IsNullOrWhiteSpace(modelsDir) && !string.IsNullOrWhiteSpace(port.AssetRoot) && !Path.IsPathRooted(s))
                {
                    string candidate = Path.Combine(modelsDir, port.AssetRoot, s);
                    if (File.Exists(candidate)) return candidate;
                    string flat = Path.Combine(modelsDir, s);
                    if (File.Exists(flat)) return flat;
                }
                return s;
            }
            case PortValueKinds.Whole:
            {
                if (jv.TryGetValue(out int i)) return i;
                if (jv.TryGetValue(out long l) && l is >= int.MinValue and <= int.MaxValue) return (int)l;
                if (jv.TryGetValue(out double d) && d == Math.Truncate(d) && d is >= int.MinValue and <= int.MaxValue) return (int)d;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects an int value.");
            }
            case PortValueKinds.WideInteger:
            {
                if (jv.TryGetValue(out long l)) return l;
                if (jv.TryGetValue(out int i)) return (long)i;
                if (jv.TryGetValue(out double d) && d == Math.Truncate(d)) return (long)d;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects an int64 value.");
            }
            case PortValueKinds.RealNumber:
            {
                if (jv.TryGetValue(out double d)) return (float)d;
                if (jv.TryGetValue(out long l)) return (float)l;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a float value.");
            }
            case PortValueKinds.Bool:
            {
                if (jv.TryGetValue(out bool b)) return b;
                throw new InvalidDataException($"Widget '{key}' on '{node.TypeId}' expects a bool value.");
            }
            default:
            {
                if (jv.TryGetValue(out string? s)) return s;
                return val.ToJsonString();
            }
        }
    }

    private static List<NodeCatalogEntry> BuildNodeCatalog(PluginHost? pluginHost)
    {
        var entries = new List<NodeCatalogEntry>(s_nodeFactory.Count);
        foreach ((string typeId, Func<NodeBase> factory) in s_nodeFactory.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            NodeBase node = factory();
            var inputs = node.Inputs.Select(ToCatalogPort).ToList();
            var outputs = node.Outputs.Select(ToCatalogPort).ToList();
            List<NodeCatalogWidget> widgets = BuildWidgets(node);
            string source = pluginHost?.GetPluginIdForNodeType(typeId) ?? "builtin";
            entries.Add(new NodeCatalogEntry(
                node.TypeId,
                node.DisplayName,
                node.Category,
                node.Version,
                node.IsDeterministic,
                node.HasSideEffects,
                inputs,
                outputs,
                widgets,
                source));
        }
        return entries;
    }

    private static NodeCatalogPort ToCatalogPort(PortDescriptor port) =>
        new(port.Name, port.PortType, port.Optional, port.DefaultValue, port.ResolveValueKind(), port.AssetRoot);

    private static List<NodeCatalogWidget> BuildWidgets(NodeBase node)
    {
        if (node.Widgets.Count > 0)
        {
            return node.Widgets
                .Select(static w => new NodeCatalogWidget(w.Name, w.ControlType, w.DefaultValue, w.Min, w.Max, w.Step))
                .ToList();
        }

        var widgets = new List<NodeCatalogWidget>();
        foreach (PortDescriptor input in node.Inputs)
        {
            string control = input.PortType switch
            {
                PortTypes.Text => "text",
                PortTypes.WholeNumber => "int",
                PortTypes.Number => "number",
                PortTypes.Boolean => "bool",
                _ => string.Empty,
            };
            if (control.Length == 0) continue;
            widgets.Add(new NodeCatalogWidget(input.Name, control, input.DefaultValue));
        }
        return widgets;
    }

    private static Dictionary<string, ComfyNodeMappingDto>? BuildComfyMappings(PluginHost? pluginHost)
    {
        if (pluginHost is null || pluginHost.ComfyMappings.Count == 0) return null;
        var result = new Dictionary<string, ComfyNodeMappingDto>(StringComparer.Ordinal);
        foreach ((string classType, ComfyNodeMapping mapping) in pluginHost.ComfyMappings)
        {
            result[classType] = new ComfyNodeMappingDto(
                mapping.TypeId,
                mapping.WidgetMap,
                mapping.PortMap,
                mapping.Outputs,
                mapping.When,
                mapping.ClassType ?? classType);
        }
        return result;
    }

    private static string InferArtifactKind(string path)
    {
        string ext = Path.GetExtension(path).ToLowerInvariant();
        return ext switch
        {
            ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp" => "image",
            ".wav" or ".mp3" or ".flac" or ".opus" or ".ogg" => "audio",
            ".mp4" or ".webm" or ".avi" or ".mov" or ".mkv" => "video",
            _ => "file",
        };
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

    /// <summary>
    /// Builds <see cref="PluginLoadOptions"/> from CLI flags and environment variables (Audit P0-1, P0-06, C-4).
    /// Production mode defaults to fail-closed security: out-of-process plugin isolation, mandatory plugin integrity
    /// hash verification, and strict <c>AllowedAssetRoots</c> whitelist (locked to <c>--models-dir</c> + <c>--plugins-dir</c>
    /// unless overridden by <c>--allowed-asset-roots</c>). Downgrading requires explicit <c>--dev-unsafe</c> or
    /// <c>--dev-unsafe-disable-sandbox</c>, which logs a prominent security degradation warning.
    /// </summary>
    public static PluginLoadOptions BuildPluginLoadOptions(string[] args)
    {
        bool isSandboxChild = args.Contains("--plugin-sandbox", StringComparer.OrdinalIgnoreCase);
        bool devUnsafe = args.Contains("--dev-unsafe", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_DEV_UNSAFE"), "1", StringComparison.Ordinal);
        bool devUnsafeDisableSandbox = args.Contains("--dev-unsafe-disable-sandbox", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_DEV_UNSAFE_DISABLE_SANDBOX"), "1", StringComparison.Ordinal);
        bool devAllowUnhashed = devUnsafe ||
            args.Contains("--dev-unsafe-allow-unhashed", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_DEV_UNSAFE_ALLOW_UNHASHED"), "1", StringComparison.Ordinal);

        if ((devUnsafe || devUnsafeDisableSandbox || devAllowUnhashed) && !isSandboxChild)
        {
            Console.Error.WriteLine(
                "[SECURITY WARNING] MxEngine.Worker is running with degraded plugin security " +
                $"(devUnsafe={devUnsafe}, disableSandbox={devUnsafeDisableSandbox}, allowUnhashed={devAllowUnhashed}). " +
                "NEVER use --dev-unsafe* flags in production!");
        }

        bool explicitRequireHashes = args.Contains("--require-plugin-hashes", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_REQUIRE_PLUGIN_HASHES"), "1", StringComparison.Ordinal);
        bool requireHashes = explicitRequireHashes || !devAllowUnhashed;

        bool requireSigned = args.Contains("--require-signed-plugins", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_REQUIRE_SIGNED_PLUGINS"), "1", StringComparison.Ordinal);

        Dictionary<string, string>? trustedKeys = null;
        string? keysPath = FindArgValue(args, "--trusted-plugin-keys") ??
            Environment.GetEnvironmentVariable("MXENGINE_TRUSTED_PLUGIN_KEYS");
        if (!string.IsNullOrWhiteSpace(keysPath))
        {
            if (File.Exists(keysPath))
            {
                trustedKeys = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(keysPath));
            }
            else if (Directory.Exists(keysPath))
            {
                trustedKeys = new Dictionary<string, string>(StringComparer.Ordinal);
                foreach (string pemFile in Directory.EnumerateFiles(keysPath, "*.pem"))
                {
                    trustedKeys[Path.GetFileNameWithoutExtension(pemFile)] = File.ReadAllText(pemFile);
                }
            }
            else
            {
                throw new FileNotFoundException($"Trusted plugin keys path not found: '{keysPath}'.", keysPath);
            }
        }

        HashSet<string>? allowedPermissions = null;
        string? permsArg = FindArgValue(args, "--allowed-plugin-permissions") ??
            Environment.GetEnvironmentVariable("MXENGINE_ALLOWED_PLUGIN_PERMISSIONS");
        if (!string.IsNullOrWhiteSpace(permsArg))
        {
            allowedPermissions = new HashSet<string>(
                permsArg.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                StringComparer.Ordinal);
        }

        bool requireLicense = args.Contains("--require-plugin-license", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_REQUIRE_PLUGIN_LICENSE"), "1", StringComparison.Ordinal);

        Dictionary<string, string>? licenseKeys = LoadKeyMap(
            FindArgValue(args, "--trusted-license-keys") ?? Environment.GetEnvironmentVariable("MXENGINE_TRUSTED_LICENSE_KEYS"));
        HashSet<string>? revokedKeys = ParseCsvSet(
            FindArgValue(args, "--revoked-plugin-keys") ?? Environment.GetEnvironmentVariable("MXENGINE_REVOKED_PLUGIN_KEYS"));
        HashSet<string>? revokedLicenses = ParseCsvSet(
            FindArgValue(args, "--revoked-license-ids") ?? Environment.GetEnvironmentVariable("MXENGINE_REVOKED_LICENSE_IDS"));
        string? machineFp = FindArgValue(args, "--machine-fingerprint") ?? Environment.GetEnvironmentVariable("MXENGINE_MACHINE_FINGERPRINT");

        bool explicitIsolate = args.Contains("--isolated-plugins", StringComparer.OrdinalIgnoreCase) ||
            args.Contains("--isolate-plugins", StringComparer.OrdinalIgnoreCase) ||
            string.Equals(Environment.GetEnvironmentVariable("MXENGINE_ISOLATED_PLUGINS"), "1", StringComparison.Ordinal);
        bool isolatePlugins = !isSandboxChild && (explicitIsolate || !devUnsafe);

        // Audit P0-1 & C-4: Wire --allowed-asset-roots and --max-plugin-vram-gb directly into SandboxResourceQuota!
        var allowedRoots = new List<string>();
        string? explicitRootsArg = FindArgValue(args, "--allowed-asset-roots") ??
            Environment.GetEnvironmentVariable("MXENGINE_ALLOWED_ASSET_ROOTS");
        if (!string.IsNullOrWhiteSpace(explicitRootsArg))
        {
            foreach (string rawRoot in explicitRootsArg.Split([Path.PathSeparator, ','], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!string.IsNullOrWhiteSpace(rawRoot)) allowedRoots.Add(Path.GetFullPath(rawRoot));
            }
        }
        else
        {
            // Default lock-down: only the configured --models-dir and --plugins-dir directories are readable.
            string? modelsDir = FindArgValue(args, "--models-dir") ?? Environment.GetEnvironmentVariable("MXENGINE_MODELS_DIR");
            if (!string.IsNullOrWhiteSpace(modelsDir)) allowedRoots.Add(Path.GetFullPath(modelsDir));
            string? pluginsDir = FindArgValue(args, "--plugins-dir");
            if (!string.IsNullOrWhiteSpace(pluginsDir))
            {
                foreach (string pd in SplitPluginDirs(pluginsDir))
                {
                    if (!string.IsNullOrWhiteSpace(pd)) allowedRoots.Add(Path.GetFullPath(pd));
                }
            }
        }

        ulong maxPluginVramBytes = SandboxResourceQuota.Default.MaxVramBytes;
        string? maxVramGbArg = FindArgValue(args, "--max-plugin-vram-gb") ??
            Environment.GetEnvironmentVariable("MXENGINE_MAX_PLUGIN_VRAM_GB");
        if (!string.IsNullOrWhiteSpace(maxVramGbArg) &&
            double.TryParse(maxVramGbArg, System.Globalization.CultureInfo.InvariantCulture, out double maxGb) &&
            maxGb > 0.0)
        {
            maxPluginVramBytes = checked((ulong)(maxGb * 1024.0 * 1024.0 * 1024.0));
        }

        bool enforceWhitelist = !devUnsafeDisableSandbox && (!devUnsafe || explicitIsolate || !string.IsNullOrWhiteSpace(explicitRootsArg));
        var sandboxQuota = new SandboxResourceQuota(
            AllowedAssetRoots: allowedRoots,
            MaxVramBytes: maxPluginVramBytes,
            EnforceAssetRootWhitelist: enforceWhitelist,
            AllowZeroFileAccess: enforceWhitelist && allowedRoots.Count == 0);

        List<string>? sandboxForwardArgs = null;
        string? sandboxExe = null;
        string? sandboxAsm = null;
        if (isolatePlugins)
        {
            sandboxExe = Environment.ProcessPath ?? "dotnet";
            string workerDll = typeof(Program).Assembly.Location;
            if (Path.GetFileNameWithoutExtension(sandboxExe).Equals("dotnet", StringComparison.OrdinalIgnoreCase) &&
                !string.IsNullOrWhiteSpace(workerDll))
            {
                sandboxAsm = workerDll;
            }
            sandboxForwardArgs = [];
            string? nativeLib = FindArgValue(args, "--native-lib");
            if (!string.IsNullOrWhiteSpace(nativeLib) && !args.Contains("--no-gpu", StringComparer.OrdinalIgnoreCase))
            {
                sandboxForwardArgs.Add("--native-lib");
                sandboxForwardArgs.Add(nativeLib);
            }
            if (requireHashes) sandboxForwardArgs.Add("--require-plugin-hashes");
            else sandboxForwardArgs.Add("--dev-unsafe-allow-unhashed");
            if (requireSigned) sandboxForwardArgs.Add("--require-signed-plugins");
            if (requireLicense) sandboxForwardArgs.Add("--require-plugin-license");
            if (devUnsafeDisableSandbox) sandboxForwardArgs.Add("--dev-unsafe-disable-sandbox");
            foreach (string flag in new[]
            {
                "--trusted-plugin-keys", "--allowed-plugin-permissions",
                "--trusted-license-keys", "--revoked-plugin-keys",
                "--revoked-license-ids", "--machine-fingerprint", "--vram-budget-gb",
                "--allowed-asset-roots", "--max-plugin-vram-gb", "--models-dir",
            })
            {
                string? val = FindArgValue(args, flag);
                if (!string.IsNullOrWhiteSpace(val))
                {
                    sandboxForwardArgs.Add(flag);
                    sandboxForwardArgs.Add(val);
                }
            }
        }

        return new PluginLoadOptions
        {
            RequireIntegrityHash = requireHashes,
            RequireSignedPlugins = requireSigned,
            TrustedPublicKeysPem = trustedKeys,
            AllowedPermissions = allowedPermissions,
            RequireValidLicense = requireLicense,
            TrustedLicenseIssuerKeysPem = licenseKeys,
            RevokedKeyIds = revokedKeys,
            RevokedLicenseIds = revokedLicenses,
            HostMachineFingerprint = machineFp,
            IsolatePluginsOutOfProcess = isolatePlugins,
            SandboxWorkerExecutable = sandboxExe,
            SandboxWorkerAssembly = sandboxAsm,
            SandboxForwardArgs = sandboxForwardArgs,
            SandboxQuota = sandboxQuota,
        };
    }

    private static Dictionary<string, string>? LoadKeyMap(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return null;
        if (File.Exists(path)) return JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path));
        if (Directory.Exists(path))
        {
            var map = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (string pemFile in Directory.EnumerateFiles(path, "*.pem"))
            {
                map[Path.GetFileNameWithoutExtension(pemFile)] = File.ReadAllText(pemFile);
            }
            return map;
        }
        throw new FileNotFoundException($"Key store path not found: '{path}'.", path);
    }

    private static HashSet<string>? ParseCsvSet(string? raw) =>
        string.IsNullOrWhiteSpace(raw)
            ? null
            : new HashSet<string>(raw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries), StringComparer.Ordinal);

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

    /// <summary>
    /// Dedicated OS child process sandbox loop (<c>--plugin-sandbox &lt;pluginDir&gt;</c>, Audit F03, G01, G08, I04).
    /// Runs ONLY the single target plugin in its own address space with zero host secrets and <b>ZERO local CUDA Context</b>
    /// (Audit I04): all GPU allocations, weight loads, and batched CUDA Graph Plans execute remotely on the Host's
    /// SINGLE CUDA Context and global VRAM arbiter via <see cref="RemoteHostGpuComputeService"/> over stdio + OS SHM.
    /// </summary>
    private static int RunPluginSandboxMode(string pluginDir, string[] args)
    {
        PluginHost? sandboxHost = null;
        var handleTable = new Dictionary<string, object>(StringComparer.Ordinal);
        int nextHandleSeq = 0;

        try
        {
            PluginLoadOptions opts = BuildPluginLoadOptions(args);
            sandboxHost = PluginHost.LoadFromDirectories([pluginDir], opts);
            string pluginId = sandboxHost.Plugins.Count > 0
                ? sandboxHost.Plugins[0].Manifest.PluginId
                : Path.GetFileName(pluginDir);

            // Audit I04: NEVER initialize a CUDA Context inside an isolated plugin child process!
            // Control-plane / data-plane separation: forward all IGpuComputeService ops & batched Plans
            // over bidirectional stdio reverse-RPC (+ OS shared memory) to the Host's SINGLE CUDA Context.
            IGpuComputeService? remoteGpu = null;
            if (!args.Contains("--no-gpu", StringComparer.OrdinalIgnoreCase))
            {
                remoteGpu = new RemoteHostGpuComputeService(static callObj =>
                {
                    Console.WriteLine(new JsonObject { ["host_gpu_call"] = callObj }.ToJsonString());
                    Console.Out.Flush();
                    string? replyLine = Console.ReadLine()
                        ?? throw new IOException("Host closed stdin while waiting for host_gpu_reply.");
                    JsonObject replyEnv = JsonNode.Parse(replyLine)?.AsObject()
                        ?? throw new InvalidDataException("Invalid host_gpu_reply JSON from host.");
                    return replyEnv["host_gpu_reply"]?.AsObject()
                        ?? throw new InvalidDataException("Missing host_gpu_reply object from host.");
                });
            }

            var baseServices = new Dictionary<Type, object>();
            if (remoteGpu is not null) baseServices[typeof(IGpuComputeService)] = remoteGpu;
            IReadOnlyDictionary<Type, object> resolvedServices = sandboxHost.ResolveServices(baseServices);

            string RegisterHandle(object obj)
            {
                string id = $"sbx_h_{++nextHandleSeq}";
                handleTable[id] = obj;
                return id;
            }

            string? line;
            while ((line = Console.ReadLine()) is not null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                JsonObject resp = new();
                try
                {
                    JsonObject req = JsonNode.Parse(line)?.AsObject()
                        ?? throw new InvalidDataException("Invalid JSON command.");
                    string cmd = req["cmd"]?.GetValue<string>() ?? string.Empty;
                    switch (cmd)
                    {
                        case "ping":
                            resp["ok"] = true;
                            resp["pid"] = Environment.ProcessId;
                            resp["plugin_id"] = pluginId;
                            resp["has_gpu"] = remoteGpu is not null;
                            resp["has_local_cuda_context"] = false;
                            resp["gpu_mode"] = remoteGpu is not null ? "remote_host_single_context" : "none";
                            break;
                        case "list_nodes":
                        {
                            var arr = new JsonArray();
                            foreach (string id in sandboxHost.NodeFactories.Keys.OrderBy(static k => k, StringComparer.Ordinal))
                            {
                                arr.Add(id);
                            }
                            resp["ok"] = true;
                            resp["nodes"] = arr;
                            break;
                        }
                        case "list_node_descriptors":
                        {
                            var arr = new JsonArray();
                            foreach ((string id, Func<NodeBase> factory) in sandboxHost.NodeFactories.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
                            {
                                NodeBase sample = factory();
                                var inArr = new JsonArray();
                                foreach (PortDescriptor p in sample.Inputs)
                                {
                                    inArr.Add(new JsonObject
                                    {
                                        ["name"] = p.Name,
                                        ["port_type"] = p.PortType,
                                        ["optional"] = p.Optional,
                                        ["default_value"] = SandboxPayloadCodec.SerializeValue(p.DefaultValue, pluginId),
                                        ["asset_root"] = p.AssetRoot,
                                    });
                                }
                                var outArr = new JsonArray();
                                foreach (PortDescriptor p in sample.Outputs)
                                {
                                    outArr.Add(new JsonObject
                                    {
                                        ["name"] = p.Name,
                                        ["port_type"] = p.PortType,
                                        ["optional"] = p.Optional,
                                    });
                                }
                                arr.Add(new JsonObject
                                {
                                    ["type_id"] = sample.TypeId,
                                    ["display_name"] = sample.DisplayName,
                                    ["category"] = sample.Category,
                                    ["inputs"] = inArr,
                                    ["outputs"] = outArr,
                                });
                            }
                            resp["ok"] = true;
                            resp["descriptors"] = arr;
                            break;
                        }
                        case "check_env":
                        {
                            string varName = req["name"]?.GetValue<string>() ?? string.Empty;
                            resp["ok"] = true;
                            resp["present"] = !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(varName));
                            break;
                        }
                        case "stderr_burst":
                        {
                            int targetBytes = Math.Clamp(req["bytes"]?.GetValue<int>() ?? 0, 0, 2 * 1024 * 1024);
                            string chunk = new('S', 1020);
                            int written = 0;
                            while (written < targetBytes)
                            {
                                Console.Error.WriteLine(chunk);
                                written += chunk.Length + 1;
                            }
                            Console.Error.Flush();
                            resp["ok"] = true;
                            resp["written"] = written;
                            break;
                        }
                        case "execute_node":
                        {
                            string typeId = req["type_id"]?.GetValue<string>() ?? string.Empty;
                            if (!sandboxHost.NodeFactories.TryGetValue(typeId, out Func<NodeBase>? factory))
                            {
                                throw new KeyNotFoundException($"Node '{typeId}' not found in sandboxed plugin '{pluginId}'.");
                            }
                            NodeBase node = factory();
                            var portTypes = new Dictionary<string, string>(StringComparer.Ordinal);
                            foreach (PortDescriptor pd in node.Descriptor.Inputs)
                            {
                                portTypes[pd.Name] = pd.PortType;
                            }
                            var inputs = new Dictionary<string, object?>(StringComparer.Ordinal);
                            if (req["inputs"] is JsonObject inObj)
                            {
                                foreach (KeyValuePair<string, JsonNode?> kv in inObj)
                                {
                                    object? val = SandboxPayloadCodec.DeserializeValue(
                                        kv.Value,
                                        hid => handleTable.TryGetValue(hid, out object? obj) ? obj : null);
                                    if (val is not null && portTypes.TryGetValue(kv.Key, out string? pt))
                                    {
                                        if (string.Equals(pt, "FLOAT", StringComparison.OrdinalIgnoreCase) && val is IConvertible cf)
                                            val = Convert.ToSingle(cf, System.Globalization.CultureInfo.InvariantCulture);
                                        else if (string.Equals(pt, "INT", StringComparison.OrdinalIgnoreCase) && val is IConvertible ci && val is not long)
                                            val = Convert.ToInt32(ci, System.Globalization.CultureInfo.InvariantCulture);
                                        else if (string.Equals(pt, "BOOL", StringComparison.OrdinalIgnoreCase) && val is IConvertible cb)
                                            val = Convert.ToBoolean(cb, System.Globalization.CultureInfo.InvariantCulture);
                                        else if (string.Equals(pt, "STRING", StringComparison.OrdinalIgnoreCase) && val is not string)
                                            val = Convert.ToString(val, System.Globalization.CultureInfo.InvariantCulture);
                                    }
                                    inputs[kv.Key] = val;
                                }
                            }
                            IReadOnlyDictionary<string, object?> outputs = node.Execute(
                                new NodeExecutionContext(inputs, resolvedServices));
                            var outObj = new JsonObject();
                            foreach (KeyValuePair<string, object?> kv in outputs)
                            {
                                outObj[kv.Key] = SandboxPayloadCodec.SerializeValue(kv.Value, pluginId, RegisterHandle);
                            }
                            resp["ok"] = true;
                            resp["outputs"] = outObj;
                            break;
                        }
                        case "list_capabilities":
                        {
                            var descArr = new JsonArray();
                            foreach (KeyValuePair<string, Func<NodeBase>> kv in sandboxHost.NodeFactories)
                            {
                                NodeBase sample = kv.Value();
                                var inArr = new JsonArray();
                                foreach (PortDescriptor p in sample.Inputs)
                                {
                                    inArr.Add(new JsonObject
                                    {
                                        ["name"] = p.Name,
                                        ["port_type"] = p.PortType,
                                        ["optional"] = p.Optional,
                                        ["default_value"] = SandboxPayloadCodec.SerializeValue(p.DefaultValue, pluginId),
                                        ["asset_root"] = p.AssetRoot,
                                    });
                                }
                                var outArr = new JsonArray();
                                foreach (PortDescriptor p in sample.Outputs)
                                {
                                    outArr.Add(new JsonObject
                                    {
                                        ["name"] = p.Name,
                                        ["port_type"] = p.PortType,
                                        ["optional"] = p.Optional,
                                    });
                                }
                                descArr.Add(new JsonObject
                                {
                                    ["type_id"] = sample.TypeId,
                                    ["display_name"] = sample.DisplayName,
                                    ["category"] = sample.Category,
                                    ["inputs"] = inArr,
                                    ["outputs"] = outArr,
                                });
                            }
                            var ptArr = new JsonArray();
                            foreach (string pt in sandboxHost.PortTypes) ptArr.Add(pt);
                            var cmObj = new JsonObject();
                            foreach ((string k, ComfyNodeMapping m) in sandboxHost.ComfyMappings)
                            {
                                var mo = new JsonObject
                                {
                                    ["type_id"] = m.TypeId,
                                    ["class_type"] = m.ClassType ?? k,
                                };
                                if (m.WidgetMap is { Count: > 0 })
                                {
                                    var wm = new JsonObject();
                                    foreach ((string wk, string wv) in m.WidgetMap) wm[wk] = wv;
                                    mo["widget_map"] = wm;
                                }
                                if (m.PortMap is { Count: > 0 })
                                {
                                    var pm = new JsonObject();
                                    foreach ((string pk, string pv) in m.PortMap) pm[pk] = pv;
                                    mo["port_map"] = pm;
                                }
                                if (m.Outputs is { Count: > 0 })
                                {
                                    var oa = new JsonArray();
                                    foreach (string o in m.Outputs) oa.Add(o);
                                    mo["outputs"] = oa;
                                }
                                if (m.When is { Count: > 0 })
                                {
                                    var wo = new JsonObject();
                                    foreach ((string wk, IReadOnlyList<string> wvs) in m.When)
                                    {
                                        var wa = new JsonArray();
                                        foreach (string wv in wvs) wa.Add(wv);
                                        wo[wk] = wa;
                                    }
                                    mo["when"] = wo;
                                }
                                cmObj[k] = mo;
                            }
                            var mpArr = new JsonArray();
                            foreach (IModelFamilyProvider mp in sandboxHost.ModelFamilyProviders)
                            {
                                string kind = mp switch
                                {
                                    IVaeFamilyProvider => "vae",
                                    ITextEncoderFamilyProvider => "text_encoder",
                                    IDiffusionModelFamilyProvider => "diffusion",
                                    _ => string.Empty,
                                };
                                if (kind.Length == 0) continue;
                                mpArr.Add(new JsonObject
                                {
                                    ["kind"] = kind,
                                    ["family_id"] = mp.FamilyId,
                                    ["architecture_id"] = mp.ArchitectureId,
                                    ["end_to_end"] = mp.EndToEndExecutable,
                                    ["status_note"] = mp.StatusNote,
                                    ["priority"] = mp.DetectionPriority,
                                });
                            }
                            resp["ok"] = true;
                            resp["descriptors"] = descArr;
                            resp["port_types"] = ptArr;
                            resp["comfy_mappings"] = cmObj;
                            resp["model_providers"] = mpArr;
                            break;
                        }
                        case "detect_model_provider":
                        {
                            string kind = req["kind"]?.GetValue<string>() ?? string.Empty;
                            string famId = req["family_id"]?.GetValue<string>() ?? string.Empty;
                            string filePath = req["file_path"]?.GetValue<string>() ?? string.Empty;
                            IModelFamilyProvider? mp = sandboxHost.ModelFamilyProviders.FirstOrDefault(p =>
                                string.Equals(p.FamilyId, famId, StringComparison.Ordinal) &&
                                ((kind == "vae" && p is IVaeFamilyProvider) ||
                                 (kind == "text_encoder" && p is ITextEncoderFamilyProvider) ||
                                 (kind == "diffusion" && p is IDiffusionModelFamilyProvider)));
                            bool matched = mp is not null && !string.IsNullOrWhiteSpace(filePath) && File.Exists(filePath) &&
                                mp.TryDetect(CheckpointProbeFactory.Create(filePath));
                            resp["ok"] = true;
                            resp["matched"] = matched;
                            break;
                        }
                        case "create_model_handle":
                        {
                            string kind = req["kind"]?.GetValue<string>() ?? string.Empty;
                            string famId = req["family_id"]?.GetValue<string>() ?? string.Empty;
                            string filePath = req["file_path"]?.GetValue<string>() ?? string.Empty;
                            CheckpointProbe probe = CheckpointProbeFactory.Create(filePath);
                            IGpuComputeService? gpuSvc = resolvedServices.TryGetValue(typeof(IGpuComputeService), out object? gs) ? gs as IGpuComputeService : null;
                            var loadCtx = new ModelFamilyLoadContext(filePath, probe, gpuSvc);
                            object handle;
                            string fp;
                            string arch = famId;
                            if (kind == "vae")
                            {
                                IVaeFamilyProvider prov = sandboxHost.ModelFamilyProviders.OfType<IVaeFamilyProvider>()
                                    .First(p => string.Equals(p.FamilyId, famId, StringComparison.Ordinal));
                                IVaeHandle vh = prov.CreateHandle(loadCtx);
                                handle = vh; fp = vh.Fingerprint; arch = prov.ArchitectureId;
                            }
                            else if (kind == "text_encoder")
                            {
                                ITextEncoderFamilyProvider prov = sandboxHost.ModelFamilyProviders.OfType<ITextEncoderFamilyProvider>()
                                    .First(p => string.Equals(p.FamilyId, famId, StringComparison.Ordinal));
                                ITextEncoderHandle th = prov.CreateHandle(loadCtx);
                                handle = th; fp = th.Fingerprint; arch = prov.ArchitectureId;
                            }
                            else
                            {
                                IDiffusionModelFamilyProvider prov = sandboxHost.ModelFamilyProviders.OfType<IDiffusionModelFamilyProvider>()
                                    .First(p => string.Equals(p.FamilyId, famId, StringComparison.Ordinal));
                                IModelHandle mh = prov.CreateHandle(loadCtx);
                                handle = mh; fp = mh.Fingerprint; arch = mh.ArchitectureId;
                            }
                            string hid = RegisterHandle(handle);
                            resp["ok"] = true;
                            resp["handle_id"] = hid;
                            resp["fingerprint"] = fp;
                            resp["architecture_id"] = arch;
                            break;
                        }
                        case "invoke_vae_encode":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (!handleTable.TryGetValue(hid, out object? obj) || obj is not IVaeHandle vae)
                                throw new KeyNotFoundException($"Sandboxed VAE handle '{hid}' not found.");
                            var img = SandboxPayloadCodec.DeserializeValue(req["image"]) as ImagePayload
                                ?? throw new InvalidDataException("Missing image payload.");
                            LatentPayload lat = vae.Encode(img);
                            resp["ok"] = true;
                            resp["latent"] = SandboxPayloadCodec.SerializeValue(lat, pluginId);
                            break;
                        }
                        case "invoke_vae_decode":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (!handleTable.TryGetValue(hid, out object? obj) || obj is not IVaeHandle vae)
                                throw new KeyNotFoundException($"Sandboxed VAE handle '{hid}' not found.");
                            var lat = SandboxPayloadCodec.DeserializeValue(req["latent"]) as LatentPayload
                                ?? throw new InvalidDataException("Missing latent payload.");
                            ImagePayload img = vae.Decode(lat);
                            resp["ok"] = true;
                            resp["image"] = SandboxPayloadCodec.SerializeValue(img, pluginId);
                            break;
                        }
                        case "invoke_text_encode":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (!handleTable.TryGetValue(hid, out object? obj) || obj is not ITextEncoderHandle te)
                                throw new KeyNotFoundException($"Sandboxed TextEncoder handle '{hid}' not found.");
                            string prompt = req["prompt"]?.GetValue<string>() ?? string.Empty;
                            ConditioningPayload cond = te.Encode(prompt);
                            resp["ok"] = true;
                            resp["conditioning"] = SandboxPayloadCodec.SerializeValue(cond, pluginId);
                            break;
                        }
                        case "invoke_diffusion_sample":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (!handleTable.TryGetValue(hid, out object? obj) || obj is not ISampleableModelHandle model)
                                throw new KeyNotFoundException($"Sandboxed diffusion handle '{hid}' not found.");
                            var pos = SandboxPayloadCodec.DeserializeValue(req["positive"]) as ConditioningPayload
                                ?? throw new InvalidDataException("Missing positive conditioning.");
                            var neg = SandboxPayloadCodec.DeserializeValue(req["negative"]) as ConditioningPayload;
                            var lat = SandboxPayloadCodec.DeserializeValue(req["latent"]) as LatentPayload
                                ?? throw new InvalidDataException("Missing latent payload.");
                            long seed = req["seed"]?.GetValue<long>() ?? 0L;
                            int steps = req["steps"]?.GetValue<int>() ?? 4;
                            float cfg = req["cfg"]?.GetValue<float>() ?? 1.0f;
                            var sampleOpts = new SamplerOptions(
                                SamplerName: req["sampler_name"]?.GetValue<string>() ?? SamplerNames.Euler,
                                Scheduler: req["scheduler"]?.GetValue<string>() ?? SchedulerNames.Simple,
                                Shift: req["shift"]?.GetValue<float>() ?? 3.0f,
                                Denoise: req["denoise"]?.GetValue<float>() ?? 1.0f);
                            LatentPayload outLat = model.Sample(model, pos, neg, lat, seed, steps, cfg, sampleOpts, CancellationToken.None);
                            resp["ok"] = true;
                            resp["latent"] = SandboxPayloadCodec.SerializeValue(outLat, pluginId);
                            break;
                        }
                        case "invoke_apply_lora":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (!handleTable.TryGetValue(hid, out object? obj) || obj is not ILoraCapableModelHandle loraModel)
                                throw new NotSupportedException($"Sandboxed model handle '{hid}' does not support LoRA.");
                            string loraPath = req["lora_path"]?.GetValue<string>() ?? string.Empty;
                            float strength = req["strength"]?.GetValue<float>() ?? 1.0f;
                            IModelHandle adapted = loraModel.ApplyLora(loraPath, strength);
                            string newHid = RegisterHandle(adapted);
                            resp["ok"] = true;
                            resp["handle_id"] = newHid;
                            resp["fingerprint"] = adapted.Fingerprint;
                            resp["architecture_id"] = adapted.ArchitectureId;
                            break;
                        }
                        case "dispose_handle":
                        {
                            string hid = req["handle_id"]?.GetValue<string>() ?? string.Empty;
                            if (handleTable.Remove(hid, out object? obj) && obj is IDisposable disp) disp.Dispose();
                            resp["ok"] = true;
                            break;
                        }
                        case "shutdown":
                            resp["ok"] = true;
                            Console.WriteLine(resp.ToJsonString());
                            Console.Out.Flush();
                            return 0;
                        default:
                            resp["ok"] = false;
                            resp["error"] = $"Unknown sandbox command '{cmd}'.";
                            break;
                    }
                }
                catch (Exception ex)
                {
                    resp["ok"] = false;
                    resp["error"] = ex.Message;
                    resp["error_type"] = ex.GetType().Name;
                }
                Console.WriteLine(resp.ToJsonString());
                Console.Out.Flush();
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[PluginSandbox] Startup failed: {ex.Message}");
            return PluginLoadFailedExitCode;
        }
        finally
        {
            foreach (object obj in handleTable.Values)
            {
                if (obj is IDisposable d) d.Dispose();
            }
            handleTable.Clear();
            sandboxHost?.Dispose();
        }
    }
}
