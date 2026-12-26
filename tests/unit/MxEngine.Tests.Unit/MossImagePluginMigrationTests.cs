using MxEngine.Models.AceMusic;
using MxEngine.Models.MossImage;
using MxEngine.Plugins;
using MxEngine.Plugins.MossImage;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Batch 15 (Audit P1-2a / ADR-0006) guards: MOSS family handles live in external model packages
/// and <c>moss_image.*</c> nodes are served by the official <c>plugins/moss-image</c> plugin.
/// </summary>
public sealed class MossImagePluginMigrationTests
{
    [Fact]
    public void MossImagePlugin_LoadsFourMossNodesWithoutBuiltInRegistration()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Plugins.MossImage.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built plugin assembly at {pluginDll}");

        string dir = Path.Combine(Path.GetTempPath(), $"mx_moss_plugin_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.Copy(pluginDll, Path.Combine(dir, "MxEngine.Plugins.MossImage.dll"));
            string manifest = File.ReadAllText(Path.Combine(repoRoot, "plugins", "moss-image", "plugin.json"))
                .Replace("bin/Release/net8.0/MxEngine.Plugins.MossImage.dll", "MxEngine.Plugins.MossImage.dll", StringComparison.Ordinal);
            File.WriteAllText(Path.Combine(dir, "plugin.json"), manifest);

            using PluginHost host = PluginHost.LoadFromDirectories([dir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.moss-image", plugin.Manifest.Id);
            Assert.Equal(4, plugin.NodeFactories.Count);
            Assert.Equal("moss_image.dit_loader", host.NodeFactories["moss_image.dit_loader"]().TypeId);
            Assert.Equal("moss_image.vae_loader", host.NodeFactories["moss_image.vae_loader"]().TypeId);
            Assert.Equal("moss_image.text_encoder_loader", host.NodeFactories["moss_image.text_encoder_loader"]().TypeId);
            Assert.Equal("moss_image.layout_prompt", host.NodeFactories["moss_image.layout_prompt"]().TypeId);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void FamilyHandles_LiveInPluginModelAssemblies_NotWorker()
    {
        Assert.Equal("MxEngine.Models.MossImage", typeof(MossImageDitModelHandle).Assembly.GetName().Name);
        Assert.Equal("MxEngine.Models.MossImage", typeof(Flux2VaeModelHandle).Assembly.GetName().Name);
        Assert.Equal("MxEngine.Models.MossImage", typeof(Qwen35TextEncoderHandle).Assembly.GetName().Name);
        Assert.Equal("MxEngine.Models.AceMusic", typeof(AceMusicDiTHandle).Assembly.GetName().Name);
        Assert.Equal("MxEngine.Models.AceMusic", typeof(AceMusicAudioVaeHandle).Assembly.GetName().Name);
        Assert.Equal("MxEngine.Models.AceMusic", typeof(AceMusicClipHandle).Assembly.GetName().Name);

        var workerAsm = typeof(Worker.MossImageHostServices).Assembly;
        Assert.Null(workerAsm.GetType("MxEngine.Worker.MossImageHostServices+MossImageDitModelHandle", throwOnError: false));
        Assert.Null(workerAsm.GetType("MxEngine.Worker.AceMusicHostService+AceMusicDiTHandle", throwOnError: false));
    }

    [Fact]
    public void MossImageLayoutPromptNode_StillCompilesOfficialCoordinateSemantics()
    {
        var node = new MossImageLayoutPromptNode();
        Assert.Equal("moss_image.layout_prompt", node.TypeId);
        string json = "{\"width\":1024,\"height\":1024,\"bbox_coord_space\":\"abs\",\"bbox_format\":\"xyxy\",\"summary\":\"s\",\"items\":[{\"bbox\":[0,0,512,256],\"desc\":\"d\"}]}";
        string compiled = MossImageLayoutPromptNode.CompileLayoutDraft(json);
        Assert.Contains("\"bbox\":[-512,-512,-256,0]", compiled, StringComparison.Ordinal);
    }
}
