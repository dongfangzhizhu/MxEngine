using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.MossImage;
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
    public void ModelFamilyCapabilities_ClassifyHonestThreeTierMaturity()
    {
        // Audit P0-01..P0-03 & P3-03: only genuine end-to-end families may advertise EndToEndWorkflowExecutable=true.
        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.MossImage].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.ProductionGoldenAligned, ModelFamilyCapabilities.All[ModelFamilyKind.MossImage].Maturity);

        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.ZImage].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.ProductionGoldenAligned, ModelFamilyCapabilities.All[ModelFamilyKind.ZImage].Maturity);

        Assert.True(ModelFamilyCapabilities.All[ModelFamilyKind.QwenImage21].EndToEndWorkflowExecutable);
        Assert.Equal(ModelMaturityLevel.RealWeightEndToEnd, ModelFamilyCapabilities.All[ModelFamilyKind.QwenImage21].Maturity);

        foreach (ModelFamilyKind kind in new[] { ModelFamilyKind.LongCatAvatar, ModelFamilyKind.MiniMaxH3, ModelFamilyKind.YuE2 })
        {
            Assert.True(ModelFamilyCapabilities.All.ContainsKey(kind), $"Missing capability entry for {kind}");
            Assert.False(ModelFamilyCapabilities.All[kind].EndToEndWorkflowExecutable, $"{kind} must not claim E2E executability");
            Assert.Equal(ModelMaturityLevel.KernelVerifiedOnly, ModelFamilyCapabilities.All[kind].Maturity);
            Assert.False(string.IsNullOrWhiteSpace(ModelFamilyCapabilities.GetArchitectureId(kind)));
            Assert.False(string.IsNullOrWhiteSpace(ModelFamilyCapabilities.GetFamilyId(kind)));
        }
    }

    [Theory]
    [InlineData("1111_hina_MOSSImage_R4_int8-convrot.safetensors", ModelFamilyKind.MossImage)]
    [InlineData("nitrofusion2_int8_convrot_gptq.safetensors", ModelFamilyKind.ZImage)]
    [InlineData("qwen_image_2.1_int8_convrot.safetensors", ModelFamilyKind.QwenImage21)]
    [InlineData("longcat-avatar-1.6_int8_convrot.safetensors", ModelFamilyKind.LongCatAvatar)]
    [InlineData("minimax_h3_fl2va_hyperflow_flash_int8_convrot.safetensors", ModelFamilyKind.MiniMaxH3)]
    [InlineData("yue2_3b_int8_convrot.safetensors", ModelFamilyKind.YuE2)]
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
        Assert.Equal(ModelFamilyKind.LongCatAvatar,
            ModelFamilyDetector.DetectFromTensorNames(["patch_embedding.weight"]));
        Assert.Equal(ModelFamilyKind.MiniMaxH3,
            ModelFamilyDetector.DetectFromTensorNames(["video_patch_proj.weight"]));
        Assert.Equal(ModelFamilyKind.YuE2,
            ModelFamilyDetector.DetectFromTensorNames(["model.diffusion_model.llm2vae.weight"]));
        Assert.Equal(ModelFamilyKind.Unknown,
            ModelFamilyDetector.DetectFromTensorNames(["some.random.tensor"], "unknown.safetensors"));
    }

    [Fact]
    public void HostDispatch_ReturnsHonestKernelVerifiedHandlesForNonMossFamilies()
    {
        string temp = Path.Combine(Path.GetTempPath(), $"mxengine_dispatch_{Guid.NewGuid():N}");
        Directory.CreateDirectory(temp);
        try
        {
            string miniMaxPath = WriteSyntheticSafetensors(temp, "minimax_synthetic.safetensors", "video_patch_proj.weight");
            string qwenVaePath = WriteSyntheticSafetensors(temp, "qwen_image_2.1_vae.safetensors", "decoder.mid.attn_1.weight", "decoder.conv_in.weight");
            string qwen3VlPath = WriteSyntheticSafetensors(temp, "qwen3vl_8b.safetensors", "model.layers.0.mlp.gate_proj.weight");
            string unknownAudioPath = WriteSyntheticSafetensors(temp, "minimax_audio_vae.safetensors", "dec_in_proj.weight");
            string unknownPath = WriteSyntheticSafetensors(temp, "mystery.safetensors", "foo.bar");

            using var host = new MossImageHostServices(new MxContextHandle());

            IModelHandle mmHandle = host.LoadDiffusionModel(miniMaxPath);
            Assert.Equal("minimax_h3_hyperflow_v8", mmHandle.ArchitectureId);
            Assert.NotEmpty(mmHandle.Fingerprint);

            var latent = new LatentPayload(new LatentFormatInfo("minimax", 16, 8, true), 1, 8, 8, new float[8 * 8 * 16]);
            var cond = new ConditioningPayload(8, 16, new ushort[8 * 16], new byte[8]);
            var ex = Assert.Throws<NotSupportedException>(() =>
                host.Sample(mmHandle, cond, cond, latent, seed: 1, steps: 4, cfgScale: 1.0f, shift: 3.0f, CancellationToken.None));
            Assert.Contains("minimax_h3", ex.Message, StringComparison.Ordinal);

            Assert.Throws<NotSupportedException>(() => host.ApplyLora(mmHandle, qwenVaePath, 1.0f));

            IVaeHandle vae = host.LoadVae(qwenVaePath);
            Assert.Throws<NotSupportedException>(() => vae.Decode(latent));
            Assert.Throws<NotSupportedException>(() => vae.Encode(new ImagePayload(1, 8, 8, new float[8 * 8 * 3])));

            ITextEncoderHandle te = host.LoadTextEncoder(qwen3VlPath);
            Assert.Throws<NotSupportedException>(() => te.Encode("hello"));

            IVaeHandle mmAudioVae = host.LoadVae(unknownAudioPath);
            Assert.Throws<NotSupportedException>(() => mmAudioVae.Decode(latent));

            Assert.Throws<InvalidDataException>(() => host.LoadDiffusionModel(unknownPath));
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
