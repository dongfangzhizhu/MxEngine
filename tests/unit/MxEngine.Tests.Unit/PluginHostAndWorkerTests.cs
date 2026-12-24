using System.Text.Json.Nodes;
using MxEngine.Engine;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Server;
using MxEngine.TestPlugin;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class PluginHostAndWorkerTests
{
    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MxEngine.sln"))) return dir.FullName;
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Could not locate repository root containing MxEngine.sln.");
    }

    private static string CreateTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mx_plugin_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void Cleanup(string dir)
    {
        try
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        catch
        {
            // collectible ALC file handles may linger until GC on Windows; temp dirs are unique
        }
    }

    private static string CreateTestPluginDir(string? extraManifestFields = null, bool copySharedSdk = false)
    {
        string dir = CreateTempDir();
        File.Copy(
            Path.Combine(AppContext.BaseDirectory, "MxEngine.TestPlugin.dll"),
            Path.Combine(dir, "MxEngine.TestPlugin.dll"));
        if (copySharedSdk)
        {
            File.Copy(
                Path.Combine(AppContext.BaseDirectory, "MxEngine.Nodes.Sdk.dll"),
                Path.Combine(dir, "MxEngine.Nodes.Sdk.dll"));
        }
        string manifest = $$"""
        {
          "manifestVersion": 1,
          "pluginId": "com.mxengine.test",
          "version": "0.1.0",
          "entryAssembly": "MxEngine.TestPlugin.dll",
          "format_version": 1,
          "id": "com.mxengine.test",
          "sdkVersionRange": ">=0.1.0 <1.0.0",
          "nodes": ["test.producer", "test.consumer"],
          "license": "Apache-2.0"
          {{extraManifestFields}}
        }
        """;
        File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);
        return dir;
    }

    [Fact]
    public void PluginHost_LoadsNodesPortsAndServices_AndExecutesCustomPortGraph()
    {
        string dir = CreateTestPluginDir();
        try
        {
            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.test", plugin.Manifest.PluginId);
            Assert.Equal("0.1.0", plugin.Manifest.Version);
            Assert.True(host.NodeFactories.ContainsKey("test.producer"));
            Assert.True(host.NodeFactories.ContainsKey("test.consumer"));
            Assert.Contains("TEST_CUSTOM", host.PortTypes);

            IReadOnlyDictionary<Type, object> services = host.ResolveServices(new Dictionary<Type, object>());
            // Plugin-defined interface types live in the plugin ALC; match by full name rather than test-assembly identity.
            Type echoServiceType = Assert.Single(services.Keys, t => t.FullName == "MxEngine.TestPlugin.ITestEchoService");
            Assert.Equal("TestEchoService", services[echoServiceType].GetType().Name);

            var registry = new PortTypeRegistry();
            foreach (string portType in host.PortTypes) registry.Register(portType);
            var executor = new GraphExecutor(registry);
            var graph = new WorkflowGraph(
                1,
                [
                    new GraphNodeInstance("p", host.NodeFactories["test.producer"](), new Dictionary<string, object?> { ["value"] = "abc" }),
                    new GraphNodeInstance("c", host.NodeFactories["test.consumer"](), new Dictionary<string, object?> { ["count"] = 7, ["text"] = "hi" }),
                ],
                [new GraphEdge("p", "out", "c", "token")]);

            GraphExecutionResult result = executor.Execute(graph, services);
            Assert.Equal("[echo]custom:abc|7|hi", result.Outputs["c"]["result"]);
        }
        finally
        {
            Cleanup(dir);
        }
    }

    [Fact]
    public void PluginLoader_ValidatesCapabilitiesVersionsAndSharedAssemblyIsolation()
    {
        string capDir = CreateTestPluginDir("""
            ,"requiredCapabilities": ["cuda.sm_89"]
            """);
        try
        {
            Assert.Throws<InvalidDataException>(() =>
                PluginHost.LoadFromDirectories([capDir], new PluginLoadOptions { AvailableCapabilities = new HashSet<string>() }));

            using PluginHost okHost = PluginHost.LoadFromDirectories(
                [capDir], new PluginLoadOptions { AvailableCapabilities = new HashSet<string> { "cuda.sm_89" } });
            Assert.Single(okHost.Plugins);
        }
        finally
        {
            Cleanup(capDir);
        }

        string versionDir = CreateTestPluginDir("""
            ,"hostVersionRange": ">=9.0.0 <10.0.0"
            """);
        try
        {
            Assert.Throws<InvalidDataException>(() => PluginHost.LoadFromDirectories([versionDir]));
        }
        finally
        {
            Cleanup(versionDir);
        }

        string dupDir = CreateTestPluginDir(copySharedSdk: true);
        try
        {
            Assert.Throws<InvalidDataException>(() => PluginHost.LoadFromDirectories([dupDir]));
        }
        finally
        {
            Cleanup(dupDir);
        }
    }

    [Fact]
    public async Task Worker_LoadsPlugins_EnumeratesCatalog_AndExecutesCustomPortServiceWorkflowOverIpc()
    {
        string dir = CreateTestPluginDir();
        try
        {
            string workerDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Worker.dll");
            Assert.True(File.Exists(workerDll), $"Expected MxEngine.Worker.dll at {workerDll}");

            using var supervisor = new WorkerSupervisor(
                "dotnet", $"\"{workerDll}\" --ipc --no-gpu --dev-unsafe --plugins-dir \"{dir}\"");

            WorkerIpcResponse nodesResp = await supervisor.SendAsync(
                new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "nodes-1", "nodes"));
            Assert.True(nodesResp.Success, nodesResp.ErrorMessage);
            Assert.NotNull(nodesResp.Nodes);
            NodeCatalogEntry consumer = nodesResp.Nodes!.Single(n => n.TypeId == "test.consumer");
            Assert.Equal("com.mxengine.test", consumer.Source);
            Assert.Equal("int", consumer.Inputs.Single(p => p.Name == "count").ValueKind);
            Assert.Contains(nodesResp.Nodes!, n => n.TypeId == "core.ksampler" && n.Source == "builtin");

            const string workflow = """
            {
              "schema_version": 1,
              "nodes": [
                { "id": "p", "type_id": "test.producer", "widgets": { "value": "abc" } },
                { "id": "c", "type_id": "test.consumer", "widgets": { "count": 7, "text": "hi" } }
              ],
              "edges": [
                { "from_node": "p", "from_port": "out", "to_node": "c", "to_port": "token" }
              ]
            }
            """;
            WorkerIpcResponse wfResp = await supervisor.SendAsync(
                new WorkerIpcRequest(WorkerIpcProtocol.CurrentVersion, "wf-1", "workflow", WorkflowJson: workflow));
            Assert.True(wfResp.Success, $"{wfResp.ErrorCode}: {wfResp.ErrorMessage}");
            Assert.Null(wfResp.ErrorMessage);
        }
        finally
        {
            Cleanup(dir);
        }
    }

    [Fact]
    public void AceMusicPlugin_LoadsElevenNodesAndDescriptorDrivenWidgetCoercionWorks()
    {
        string repoRoot = FindRepoRoot();
        string aceDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.AceMusic.dll");
        Assert.True(File.Exists(aceDll), $"Expected built ACE plugin at {aceDll}");

        string dir = CreateTempDir();
        try
        {
            File.Copy(aceDll, Path.Combine(dir, "MxEngine.Plugins.AceMusic.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "ace-music", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.AceMusic.dll", "MxEngine.Plugins.AceMusic.dll");
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal(11, plugin.NodeFactories.Count);
            Assert.Contains("CLIP", host.PortTypes);
            Assert.Equal("ace_music.generate_abc", host.ComfyMappings["AceMusicFlashGenerateABC"].TypeId);
            Assert.Equal(["mp3", "flac", "opus"], host.ComfyMappings["SaveAudioAdvanced"].When!["format"]);

            NodeBase generate = host.NodeFactories["ace_music.generate_abc"]();
            object? maxTokens = MxEngine.Worker.Program.ConvertWidgetValue(generate, "max_abc_tokens", JsonNode.Parse("8192"));
            Assert.IsType<int>(maxTokens);
            Assert.Equal(8192, maxTokens);

            object? seed = MxEngine.Worker.Program.ConvertWidgetValue(generate, "seed", JsonNode.Parse("7"));
            Assert.IsType<long>(seed);
            Assert.Equal(7L, seed);

            object? duration = MxEngine.Worker.Program.ConvertWidgetValue(generate, "duration", JsonNode.Parse("31.0"));
            Assert.IsType<float>(duration);
            Assert.Equal(31.0f, duration);

            NodeBase encode = host.NodeFactories["ace_music.text_encode"]();
            object? useAbc = MxEngine.Worker.Program.ConvertWidgetValue(encode, "use_abc", JsonNode.Parse("false"));
            Assert.IsType<bool>(useAbc);
            Assert.Equal(false, useAbc);

            string modelsDir = Path.Combine(dir, "models");
            Directory.CreateDirectory(Path.Combine(modelsDir, "checkpoints"));
            string ckpt = Path.Combine(modelsDir, "checkpoints", "ace_music_v1_flash_int8_convrot.safetensors");
            File.WriteAllBytes(ckpt, [0]);
            NodeBase loader = host.NodeFactories["ace_music.checkpoint_loader"]();
            object? resolved = MxEngine.Worker.Program.ConvertWidgetValue(
                loader, "ckpt_name", JsonNode.Parse("\"ace_music_v1_flash_int8_convrot.safetensors\""), modelsDir);
            Assert.Equal(ckpt, resolved);
        }
        finally
        {
            Cleanup(dir);
        }
    }
}
