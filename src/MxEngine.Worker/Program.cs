using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
using MxEngine.Nodes.Sdk;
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

                MxCtxOptions opts = new()
                {
                    StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                    AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                    DeviceIndex = 0,
                    VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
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
                try
                {
                    WorkerIpcRequest req = WorkerIpcProtocol.DeserializeRequest(line);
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
                    resp = new WorkerIpcResponse(
                        WorkerIpcProtocol.CurrentVersion, RequestId: "error", Success: false,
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
