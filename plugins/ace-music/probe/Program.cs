using System.Reflection;
using System.Text.Json.Nodes;
using MxEngine.Engine;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Plugins.AceMusic;
using MxEngine.Worker;

namespace MxEngine.AceMusicProbe;

/// <summary>
/// Empirical feasibility probe for migrating ACE-Music-V1-Flash as a zero-core-edit plugin.
/// Run: dotnet run --project plugins/ace-music/probe -c Release -- &lt;pluginDir&gt; &lt;checkpointPath&gt;
/// </summary>
public static class Program
{
    private static readonly string[] PluginTypeIds =
    [
        "ace_music.checkpoint_loader", "ace_music.string", "ace_music.float", "ace_music.seed",
        "ace_music.generate_abc", "ace_music.text_encode", "ace_music.empty_latent_audio",
        "ace_music.conditioning_zero_out", "ace_music.ksampler", "ace_music.vae_decode_audio",
        "ace_music.save_audio",
    ];

    public static int Main(string[] args)
    {
        string repoRoot = FindRepoRoot();
        string pluginDir = args.Length > 0 ? Path.GetFullPath(args[0]) : Path.Combine(repoRoot, "plugins", "ace-music");
        string ckptPath = args.Length > 1
            ? Path.GetFullPath(args[1])
            : Path.GetFullPath(Path.Combine(repoRoot, "..", "ComfyUI_ACE-Music-V1-Flash", "ComfyUI", "models", "checkpoints", "ace_music_v1_flash_int8_convrot.safetensors"));

        Console.WriteLine("=== 0. Environment ===");
        Console.WriteLine($"repoRoot   = {repoRoot}");
        Console.WriteLine($"pluginDir  = {pluginDir}");
        Console.WriteLine($"checkpoint = {ckptPath} (exists={File.Exists(ckptPath)})");
        Console.WriteLine();

        ProbePluginLoader(pluginDir);
        ProbeDetector(ckptPath);
        ProbeWorkerFactory();
        ProbePortRegistryAndServiceLadder();
        ProbeWidgetCoercion();

        Console.WriteLine();
        Console.WriteLine("=== Probe complete ===");
        return 0;
    }

    private static void ProbePluginLoader(string pluginDir)
    {
        Console.WriteLine("=== 1. PluginLoader.LoadFromDirectory (current host loader) ===");
        try
        {
            using LoadedPlugin plugin = PluginLoader.LoadFromDirectory(pluginDir);
            Console.WriteLine($"manifest: id={plugin.Manifest.PluginId} version={plugin.Manifest.Version} entry={plugin.Manifest.EntryAssembly}");
            Console.WriteLine($"discovered NodeBase types: {plugin.NodeTypes.Count}; registered factories: {plugin.NodeFactories.Count}");
            foreach (Type t in plugin.NodeTypes)
            {
                var inst = (NodeBase)Activator.CreateInstance(t)!;
                Console.WriteLine($"  - {inst.TypeId} ({t.FullName})");
            }
            Console.WriteLine($"manifest nodes declared: {plugin.Manifest.Nodes?.Count ?? 0}; sdkRange='{plugin.Manifest.SdkVersionRange}' hostRange='{plugin.Manifest.HostVersionRange}' caps=[{string.Join(",", plugin.Manifest.RequiredCapabilities ?? [])}] license='{plugin.Manifest.License}'");
            Console.WriteLine($"port types declared: [{string.Join(", ", plugin.PortTypes)}]; comfyMappings: {plugin.ComfyMappings.Count}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"FAILED: {ex.GetType().Name}: {ex.Message}");
        }
        Console.WriteLine();
    }

    private static void ProbeDetector(string ckptPath)
    {
        Console.WriteLine("=== 2. ModelFamilyDetector on the real ACE-Music combined checkpoint ===");
        if (!File.Exists(ckptPath))
        {
            Console.WriteLine("SKIP: checkpoint not found.");
            Console.WriteLine();
            return;
        }
        try
        {
            Console.WriteLine($"DetectDiffusionModel -> {ModelFamilyDetector.DetectDiffusionModel(ckptPath)}");
        }
        catch (Exception ex) { Console.WriteLine($"DetectDiffusionModel -> THROWS {ex.GetType().Name}: {ex.Message}"); }
        try
        {
            Console.WriteLine($"DetectVae            -> {ModelFamilyDetector.DetectVae(ckptPath)}");
        }
        catch (Exception ex) { Console.WriteLine($"DetectVae            -> THROWS {ex.GetType().Name}: {ex.Message}"); }
        try
        {
            Console.WriteLine($"DetectTextEncoder    -> {ModelFamilyDetector.DetectTextEncoder(ckptPath)}");
        }
        catch (Exception ex) { Console.WriteLine($"DetectTextEncoder    -> THROWS {ex.GetType().Name}: {ex.Message}"); }
        try
        {
            Console.WriteLine($"DetectAudioEncoder   -> {ModelFamilyDetector.DetectAudioEncoder(ckptPath)}");
        }
        catch (Exception ex) { Console.WriteLine($"DetectAudioEncoder   -> THROWS {ex.GetType().Name}: {ex.Message}"); }
        Console.WriteLine();
    }

    private static void ProbeWorkerFactory()
    {
        Console.WriteLine("=== 3. Worker node factory parity ===");
        IReadOnlyDictionary<string, Func<NodeBase>> factories = MxEngine.Worker.Program.RegisteredNodeFactories;
        int present = PluginTypeIds.Count(id => factories.ContainsKey(id));
        Console.WriteLine($"Worker built-in factory entries: {factories.Count}; plugin type ids present before --plugins-dir startup: {present}/{PluginTypeIds.Length}");
        foreach (string id in PluginTypeIds)
        {
            Console.WriteLine($"  {(factories.ContainsKey(id) ? "FOUND" : "MISSING")} {id}");
        }
        Console.WriteLine("Phase 1: Worker merges plugin factories at startup when started with --plugins-dir <dir> (see src/MxEngine.Worker/Program.cs).");
        Console.WriteLine();
    }

    private static void ProbePortRegistryAndServiceLadder()
    {
        Console.WriteLine("=== 4. GraphExecutor: port registry + progressive service ladder ===");

        // 4a. Default PortTypeRegistry rejects the plugin's custom CLIP port.
        WorkflowGraph graph = BuildAceGraph();
        var defaultExec = new GraphExecutor();
        try
        {
            defaultExec.Execute(graph, new Dictionary<Type, object>());
            Console.WriteLine("4a default registry: unexpectedly succeeded");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"4a default PortTypeRegistry: {ex.GetType().Name}: {ex.Message}");
        }

        // 4b. With CLIP registered (only possible by constructing GraphExecutor manually; Worker does not expose this).
        var registry = new PortTypeRegistry();
        registry.Register(MusicPortTypes.Clip);
        var exec = new GraphExecutor(registry);

        var services = new Dictionary<Type, object>();
        TryExecute(exec, graph, services, "4b no services");

        services[typeof(IModelAssetLoader)] = new FakeAssetLoader();
        TryExecute(exec, graph, services, "4c + IModelAssetLoader");

        services[typeof(IMusicPlanLlmService)] = new FakeLlmService();
        TryExecute(exec, graph, services, "4d + IMusicPlanLlmService");

        services[typeof(IMusicConditioningService)] = new FakeConditioningService();
        TryExecute(exec, graph, services, "4e + IMusicConditioningService");

        services[typeof(IMusicAudioSamplerService)] = new FakeSamplerService();
        TryExecute(exec, graph, services, "4f + IMusicAudioSamplerService");

        services[typeof(IModelAssetLoader)] = new FakeAssetLoader(audioVae: true);
        exec.ClearCache();
        TryExecute(exec, graph, services, "4g + audio-capable VAE, default format=mp3");

        // 4h. Switch format to wav + register fake media codec.
        WorkflowGraph wavGraph = BuildAceGraph(format: "wav");
        services[typeof(IMediaCodecService)] = new FakeMediaCodec();
        exec.ClearCache();
        TryExecute(exec, wavGraph, services, "4h + wav + IMediaCodecService");

        Console.WriteLine();
    }

    private static void TryExecute(GraphExecutor exec, WorkflowGraph graph, Dictionary<Type, object> services, string label)
    {
        try
        {
            GraphExecutionResult r = exec.Execute(graph, services);
            Console.WriteLine($"{label}: SUCCESS executed={r.ExecutedNodeCount} cached={r.CachedNodeCount}");
        }
        catch (Exception ex)
        {
            string msg = ex.Message.Replace("\r", " ").Replace("\n", " ");
            if (msg.Length > 220) msg = msg[..220] + "...";
            Console.WriteLine($"{label}: {ex.GetType().Name}: {msg}");
        }
    }

    private static void ProbeWidgetCoercion()
    {
        Console.WriteLine("=== 5. Worker ConvertWidgetValue descriptor-driven coercion for plugin integer widgets ===");
        (NodeBase Node, string Key, string RawJson)[] cases =
        [
            (new AceMusicGenerateAbcNode(), "max_abc_tokens", "8192"),
            (new AceMusicGenerateAbcNode(), "plan_top_k", "30"),
            (new AceMusicGenerateAbcNode(), "loop_depth", "2"),
            (new AceMusicKSamplerNode(), "steps", "15"),
            (new AceMusicEmptyLatentAudioNode(), "batch_size", "1"),
            (new AceMusicKSamplerNode(), "seed", "7"),
            (new AceMusicTextEncodeNode(), "duration", "31.0"),
            (new AceMusicTextEncodeNode(), "use_abc", "false"),
        ];
        foreach ((NodeBase node, string key, string raw) in cases)
        {
            JsonNode val = JsonNode.Parse(raw)!;
            object? converted = MxEngine.Worker.Program.ConvertWidgetValue(node, key, val, null);
            Console.WriteLine($"  {node.TypeId}.{key} = {raw} -> {converted?.GetType().Name ?? "null"} ({converted})");
        }
        Console.WriteLine("Phase 1: coercion is driven by PortDescriptor.ResolveValueKind() (E-05); no key-name whitelist remains.");
        Console.WriteLine();
    }

    private static WorkflowGraph BuildAceGraph(string format = "mp3")
    {
        var nodes = new List<GraphNodeInstance>
        {
            new("caption", new AceMusicStringNode(), new Dictionary<string, object?> { ["value"] = "A bright Japanese anime opening theme, J-pop meets J-rock hybrid, 172 BPM, 4/4, A major." }),
            new("lyrics", new AceMusicStringNode(), new Dictionary<string, object?> { ["value"] = "[Verse 1]\nla la la" }),
            new("duration", new AceMusicFloatNode(), new Dictionary<string, object?> { ["value"] = 60.0f }),
            new("seed", new AceMusicSeedNode(), new Dictionary<string, object?> { ["seed"] = 42L }),
            new("ckpt", new AceMusicCheckpointLoaderNode(), new Dictionary<string, object?> { ["ckpt_name"] = "ace_music_v1_flash_int8_convrot.safetensors" }),
            new("abc", new AceMusicGenerateAbcNode(), new Dictionary<string, object?>
            {
                ["caption"] = "", ["lyrics"] = "", ["duration"] = 31.0f, ["seed"] = 7L,
                ["max_abc_tokens"] = 8192, ["plan_mode"] = "generate",
                ["plan_temperature"] = 1.0f, ["plan_top_k"] = 30, ["plan_top_p"] = 0.9f,
                ["plan_repetition_penalty"] = 1.0f, ["plan_penalty_window"] = 0,
                ["abc_temperature"] = 0.7f, ["abc_top_k"] = 30, ["abc_top_p"] = 0.9f,
                ["abc_repetition_penalty"] = 1.005f, ["abc_penalty_window"] = 100, ["loop_depth"] = 2,
            }),
            new("encode", new AceMusicTextEncodeNode(), new Dictionary<string, object?>
            {
                ["caption"] = "", ["lyrics"] = "", ["duration"] = 31.0f, ["seed"] = 7L,
                ["use_abc"] = false, ["plan_mode"] = "use supplied plan", ["plan"] = "", ["abc"] = "",
                ["music_temperature"] = 1.0f, ["music_top_k"] = 100, ["music_top_p"] = 0.95f,
                ["music_repetition_penalty"] = 1.2f, ["music_penalty_window"] = 50,
                ["abc_temperature"] = 0.7f, ["abc_top_k"] = 30, ["abc_top_p"] = 0.9f,
                ["abc_repetition_penalty"] = 1.005f, ["abc_penalty_window"] = 100, ["loop_depth"] = 2,
            }),
            new("latent", new AceMusicEmptyLatentAudioNode(), new Dictionary<string, object?> { ["seconds"] = 31.0f, ["batch_size"] = 1 }),
            new("neg", new AceMusicConditioningZeroOutNode(), new Dictionary<string, object?>()),
            new("sample", new AceMusicKSamplerNode(), new Dictionary<string, object?>
            {
                ["seed"] = 7L, ["steps"] = 15, ["cfg"] = 1.0f, ["sampler_name"] = "ab3", ["scheduler"] = "simple", ["denoise"] = 1.0f,
            }),
            new("decode", new AceMusicVaeDecodeAudioNode(), new Dictionary<string, object?>()),
            new("save", new AceMusicSaveAudioAdvancedNode(), new Dictionary<string, object?>
            {
                ["filename_prefix"] = "audio/ace_music_flash", ["format"] = format, ["quality"] = "V0",
            }),
        };

        var edges = new List<GraphEdge>
        {
            new("caption", "value", "abc", "caption"),
            new("lyrics", "value", "abc", "lyrics"),
            new("duration", "value", "abc", "duration"),
            new("seed", "seed", "abc", "seed"),
            new("ckpt", "clip", "abc", "clip"),
            new("ckpt", "clip", "encode", "clip"),
            new("caption", "value", "encode", "caption"),
            new("lyrics", "value", "encode", "lyrics"),
            new("duration", "value", "encode", "duration"),
            new("seed", "seed", "encode", "seed"),
            new("abc", "plan", "encode", "plan"),
            new("abc", "abc", "encode", "abc"),
            new("encode", "conditioning", "neg", "conditioning"),
            new("encode", "conditioning", "sample", "positive"),
            new("neg", "conditioning", "sample", "negative"),
            new("encode", "seconds", "latent", "seconds"),
            new("ckpt", "model", "sample", "model"),
            new("latent", "latent", "sample", "latent"),
            new("seed", "seed", "sample", "seed"),
            new("sample", "latent", "decode", "latent"),
            new("ckpt", "vae", "decode", "vae"),
            new("decode", "audio", "save", "audio"),
        };

        return new WorkflowGraph(1, nodes, edges);
    }

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        return Directory.GetCurrentDirectory();
    }

    private sealed class FakeModelHandle : IModelHandle
    {
        public string ArchitectureId => "ace_music_v1_flash_probe";
        public string Fingerprint => "probe-fake-ckpt";
    }

    private sealed class FakeClipHandle : ITextEncoderHandle
    {
        public string Fingerprint => "probe-fake-clip";
        public ConditioningPayload Encode(string prompt) => new(1, 1, new ushort[1], new byte[] { 1 });
    }

    private sealed class FakeVaeHandle : IVaeHandle
    {
        private readonly bool _audio;
        public FakeVaeHandle(bool audio) => _audio = audio;
        public string Fingerprint => _audio ? "probe-fake-audio-vae" : "probe-fake-image-only-vae";
        public ImagePayload Decode(LatentPayload latent) => throw new NotSupportedException("image decode not used by ACE-Music");
        public LatentPayload Encode(ImagePayload image) => throw new NotSupportedException();
    }

    private sealed class FakeAudioVaeHandle : IVaeHandle, IAudioVaeHandle
    {
        public string Fingerprint => "probe-fake-audio-vae";
        public ImagePayload Decode(LatentPayload latent) => throw new NotSupportedException("image decode not used by ACE-Music");
        public LatentPayload Encode(ImagePayload image) => throw new NotSupportedException();
        public AudioPayload DecodeAudio(LatentPayload latent) => new(48000, 2, new float[48000 * 2]);
    }

    private sealed class FakeBundle(IModelHandle model, ITextEncoderHandle clip, IVaeHandle vae) : IModelBundle
    {
        public string Fingerprint => "probe-fake-ckpt";
        public IReadOnlyDictionary<string, object> Components { get; } = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [ModelBundleRoles.DiffusionModel] = model,
            [ModelBundleRoles.TextEncoder] = clip,
            [ModelBundleRoles.Vae] = vae,
        };
        public IReadOnlyDictionary<string, object?> Metadata { get; } = new Dictionary<string, object?>();
        public void Dispose() { }
    }

    private sealed class FakeAssetLoader(bool audioVae = false) : IModelAssetLoader
    {
        public IModelHandle LoadDiffusionModel(string filePath) => new FakeModelHandle();
        public IVaeHandle LoadVae(string filePath) => audioVae ? new FakeAudioVaeHandle() : new FakeVaeHandle(audio: false);
        public ITextEncoderHandle LoadTextEncoder(string filePath) => new FakeClipHandle();
        public IModelBundle LoadBundle(string filePath) =>
            new FakeBundle(new FakeModelHandle(), new FakeClipHandle(), audioVae ? new FakeAudioVaeHandle() : new FakeVaeHandle(audio: false));
    }

    private sealed class FakeLlmService : IMusicPlanLlmService
    {
        public (string Abc, string Plan) GenerateScore(ITextEncoderHandle clip, MusicScoreRequest request) =>
            ("X:1\nK:C\nCDEF|", "bpm: 172\nkey: A\nmetre: 4/4\nlanguage: ja");
    }

    private sealed class FakeConditioningService : IMusicConditioningService
    {
        public (ConditioningPayload Conditioning, float Seconds) Encode(ITextEncoderHandle clip, MusicConditioningRequest request) =>
            (new ConditioningPayload(4, 8, new ushort[32], new byte[] { 1, 1, 1, 1 }), 31.0f);
    }

    private sealed class FakeSamplerService : IMusicAudioSamplerService
    {
        public LatentPayload Sample(IModelHandle model, ConditioningPayload positive, ConditioningPayload negative, LatentPayload latent,
            long seed, int steps, float cfg, string samplerName, string scheduler, float denoise, CancellationToken cancellationToken) => latent;
    }

    private sealed class FakeMediaCodec : IMediaCodecService
    {
        public AudioPayload ReadAudio(string filePath) => throw new NotSupportedException();
        public string WriteWav(AudioPayload audio, string outputPath) => outputPath;
        public string WriteVideo(VideoPayload video, string outputPath, bool preferMp4 = true) => outputPath;
    }
}
