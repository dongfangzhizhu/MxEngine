using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Plugins.MossImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Regression tests for the workflow-verification audit remediation:
/// P0-01 multi-family dispatch, P1-02 server-side node defaults, P1-03 latest-output image resolution.
/// </summary>
public sealed class WorkflowVerificationRegressionTests
{
    private static string WriteSyntheticSafetensors(string dir, string fileName, params string[] tensorNames)
    {
        var tensors = new Dictionary<string, object>(StringComparer.Ordinal);
        long offset = 0;
        foreach (string name in tensorNames)
        {
            tensors[name] = new { dtype = "BF16", shape = new[] { 1 }, data_offsets = new[] { offset, offset + 2 } };
            offset += 2;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(tensors);
        int padded = (json.Length + 7) & ~7;
        byte[] header = new byte[padded];
        Array.Fill(header, (byte)' ');
        Array.Copy(json, header, json.Length);

        string path = Path.Combine(dir, fileName);
        using (FileStream fs = File.Create(path))
        {
            Span<byte> lenBuf = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)header.Length);
            fs.Write(lenBuf);
            fs.Write(header);
            fs.Write(new byte[offset]);
        }
        return path;
    }

    [Fact]
    public void ModelFamilyCapabilities_OnlyAdvertiseProductionExecutableFamilies()
    {
        // Audit C-2: Unfinished KernelVerifiedOnly families (LongCatAvatar, MiniMaxH3, YuE2) are quarantined in
        // experimental/. Every family remaining in production ModelFamilyCapabilities.All must be end-to-end executable.
        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.MossImage].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.ProductionGoldenAligned, ModelFamilyCapabilities.All[ModelFamilyKind.MossImage].Maturity);

        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.ZImage].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.ProductionGoldenAligned, ModelFamilyCapabilities.All[ModelFamilyKind.ZImage].Maturity);

        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.QwenImage21].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.RealWeightEndToEnd, ModelFamilyCapabilities.All[ModelFamilyKind.QwenImage21].Maturity);

        Assert.All(ModelFamilyCapabilities.All.Values, cap =>
        {
            Assert.True(cap.EndToEndWorkflowExecutable, $"{cap.FamilyId} must be end-to-end executable in production.");
            Assert.NotEqual(ModelMaturityLevel.KernelVerifiedOnly, cap.Maturity);
        });
    }

    [Theory]
    [InlineData("1111_hina_MOSSImage_R4_int8-convrot.safetensors", ModelFamilyKind.MossImage)]
    [InlineData("nitrofusion2_int8_convrot_gptq.safetensors", ModelFamilyKind.ZImage)]
    [InlineData("qwen_image_2.1_int8_convrot.safetensors", ModelFamilyKind.QwenImage21)]
    [InlineData("longcat-avatar-1.6_int8_convrot.safetensors", ModelFamilyKind.Unknown)]
    [InlineData("minimax_h3_fl2va_hyperflow_flash_int8_convrot.safetensors", ModelFamilyKind.Unknown)]
    [InlineData("yue2_3b_int8_convrot.safetensors", ModelFamilyKind.Unknown)]
    public void ModelFamilyDetector_ClassifiesByFileName(string fileName, ModelFamilyKind expected)
    {
        Assert.Equal(expected, ModelFamilyDetector.DetectFromFileName(fileName));
    }

    [Fact]
    public void ModelFamilyDetector_ClassifiesByTensorSignatures()
    {
        Assert.Equal(ModelFamilyKind.MossImage,
            ModelFamilyDetector.DetectFromTensorNames(["video_embedder.bias"]));
        Assert.Equal(ModelFamilyKind.ZImage,
            ModelFamilyDetector.DetectFromTensorNames(["x_embedder.weight"]));
        Assert.Equal(ModelFamilyKind.QwenImage21,
            ModelFamilyDetector.DetectFromTensorNames(["transformer_blocks.0.attn.qkv.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown,
            ModelFamilyDetector.DetectFromTensorNames(["patch_embedding.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown,
            ModelFamilyDetector.DetectFromTensorNames(["video_patch_proj.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown,
            ModelFamilyDetector.DetectFromTensorNames(["model.diffusion_model.llm2vae.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown,
            ModelFamilyDetector.DetectFromTensorNames(["some.random.tensor"], "unknown.safetensors"));
    }

    [Fact]
    public void HostDispatch_RejectsExperimentalAndPluginOnlyCheckpointsWithoutPluginsLoaded()
    {
        string temp = Path.Combine(Path.GetTempPath(), $"mxengine_dispatch_{Guid.NewGuid():N}");
        Directory.CreateDirectory(temp);
        try
        {
            string miniMaxPath = WriteSyntheticSafetensors(temp, "minimax_synthetic.safetensors", "video_patch_proj.weight");
            string qwenDitPath = WriteSyntheticSafetensors(temp, "qwen_image_2.1.safetensors", "transformer_blocks.0.attn.to_q.weight");
            string zImgDitPath = WriteSyntheticSafetensors(temp, "nitrofusion2.safetensors", "x_embedder.weight");
            string unknownPath = WriteSyntheticSafetensors(temp, "mystery.safetensors", "foo.bar");

            using var host = new MossImageHostServices(new MxContextHandle());

            // Audit C-2: experimental families are not recognized in production Worker
            Assert.Throws<InvalidDataException>(() => host.LoadDiffusionModel(miniMaxPath));
            Assert.Throws<InvalidDataException>(() => host.LoadDiffusionModel(unknownPath));

            // Audit C-1, H05, & P0-6: Without explicitly loaded plugins, host MUST NOT silently auto-discover plugins from disk
            // and MUST reject plugin-owned checkpoints cleanly.
            var qNoPluginEx = Assert.Throws<InvalidOperationException>(() => host.LoadDiffusionModel(qwenDitPath));
            Assert.Contains("plugins/qwen-image", qNoPluginEx.Message, StringComparison.Ordinal);

            // When official plugins ARE explicitly loaded via PluginHost, Qwen-Image 2.1 resolves via its plugin provider.
            string repoRoot = GpuTestSupport.FindRepoRoot()!;
            using var qwenPlugins = MxEngine.Plugins.PluginHost.LoadFromDirectories([Path.Combine(repoRoot, "plugins", "qwen-image")]);
            using var hostWithPlugins = new MossImageHostServices(new MxContextHandle(), pluginHost: qwenPlugins);
            IModelHandle qHandle = hostWithPlugins.LoadDiffusionModel(qwenDitPath);
            Assert.Equal("qwen_image_2_1", qHandle.ArchitectureId);
            Assert.IsAssignableFrom<ISampleableModelHandle>(qHandle);
            Assert.IsAssignableFrom<ILoraCapableModelHandle>(qHandle);

            ModelFamilyRegistry builtInOnly = BuiltInModelFamilies.CreateRegistry(host);
            CheckpointProbe zProbe = CheckpointProbeFactory.Create(zImgDitPath);
            var zEx = Assert.Throws<InvalidOperationException>(() =>
                builtInOnly.DetectDiffusionModel(zProbe)!.CreateHandle(new ModelFamilyLoadContext(zImgDitPath, zProbe)));
            Assert.Contains("plugins/z-image", zEx.Message, StringComparison.Ordinal);

            CheckpointProbe qProbe = CheckpointProbeFactory.Create(qwenDitPath);
            var qEx = Assert.Throws<InvalidOperationException>(() =>
                builtInOnly.DetectDiffusionModel(qProbe)!.CreateHandle(new ModelFamilyLoadContext(qwenDitPath, qProbe)));
            Assert.Contains("plugins/qwen-image", qEx.Message, StringComparison.Ordinal);
        }
        finally
        {
            try { Directory.Delete(temp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ApplyNodeDefaults_FillsMissingLiteralsFromServerPortDescriptors()
    {
        var ditLoader = new MossImageDitLoaderNode();
        var ditLiterals = new Dictionary<string, object?>();
        Program.ApplyNodeDefaults(ditLoader, ditLiterals);
        Assert.Equal("1111_hina_MOSSImage_R4_int8-convrot.safetensors", ditLiterals["checkpoint_path"]);

        var sampler = new KSamplerNode();
        var samplerLiterals = new Dictionary<string, object?> { ["steps"] = 20 };
        Program.ApplyNodeDefaults(sampler, samplerLiterals);
        Assert.Equal(20, samplerLiterals["steps"]); // user override preserved
        Assert.Equal(42L, samplerLiterals["seed"]);
        Assert.Equal(1.0f, samplerLiterals["cfg"]);
        Assert.Equal(5.0f, samplerLiterals["shift"]);
        Assert.Equal("22", samplerLiterals["skip_layers"]);
    }

    [Fact]
    public void LoadImageNode_EmptyPath_ResolvesMostRecentOutputPng()
    {
        string temp = Path.Combine(Path.GetTempPath(), $"mxengine_outputs_{Guid.NewGuid():N}");
        Directory.CreateDirectory(temp);
        string? previousEnv = Environment.GetEnvironmentVariable("MXENGINE_OUTPUTS_DIR");
        try
        {
            var older = new ImagePayload(1, 4, 4, new float[4 * 4 * 3]);
            var newer = new ImagePayload(1, 4, 4, new float[4 * 4 * 3]);
            string olderPath = Path.Combine(temp, "older.png");
            string newerPath = Path.Combine(temp, "newer.png");
            SaveImageNode.WritePng(older, olderPath);
            SaveImageNode.WritePng(newer, newerPath);
            File.SetLastWriteTimeUtc(olderPath, DateTime.UtcNow.AddMinutes(-10));
            File.SetLastWriteTimeUtc(newerPath, DateTime.UtcNow.AddHours(1));

            Environment.SetEnvironmentVariable("MXENGINE_OUTPUTS_DIR", temp);
            Assert.Equal(Path.GetFullPath(newerPath), LoadImageNode.ResolveMostRecentOutputImage());

            var result = new LoadImageNode().Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["image_path"] = "" }));
            var img = Assert.IsType<ImagePayload>(result["image"]);
            Assert.Equal(4, img.Width);
            Assert.Equal(4, img.Height);
        }
        finally
        {
            Environment.SetEnvironmentVariable("MXENGINE_OUTPUTS_DIR", previousEnv);
            try { Directory.Delete(temp, recursive: true); } catch (IOException) { }
        }
    }
}
