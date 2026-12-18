using System.Text;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.MossImage;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class MossImageModelTests
{
    [Fact]
    public void QuantMetadataParser_ParsesInt8ConvRotAndW4A8Gptq()
    {
        byte[] ditMeta = Encoding.UTF8.GetBytes("""{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}""");
        LayerQuantMetadata dit = QuantMetadataParser.Parse(ditMeta, "layers.0.proj.qkv.comfy_quant");
        Assert.Equal(MxQuantScheme.Int8ConvRot, dit.Scheme);
        Assert.True(dit.ConvRotEnabled);
        Assert.Equal(256, dit.ConvRotGroupSize);

        byte[] qwenMeta = Encoding.UTF8.GetBytes("""{"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256}""");
        LayerQuantMetadata qwen = QuantMetadataParser.Parse(qwenMeta, "layers.0.linear_attn.in_proj_qkv.comfy_quant");
        Assert.Equal(MxQuantScheme.AsymW4A8Int8, qwen.Scheme);
        Assert.Equal(16, qwen.GroupSize);
    }

    [Fact]
    public void QuantMetadataParser_RejectsUnknownOrCorruptMetadata()
    {
        byte[] bad = Encoding.UTF8.GetBytes("""{"format": "unknown_quant"}""");
        Assert.Throws<InvalidDataException>(() => QuantMetadataParser.Parse(bad, "bad.comfy_quant"));
        Assert.Throws<InvalidDataException>(() => QuantMetadataParser.Parse(ReadOnlySpan<byte>.Empty, "empty.comfy_quant"));
    }

    [Fact]
    public void InspectDitHeader_InfersBothBf16AndInt8ConvRot()
    {
        static SafeTensorsHeader MakeHeader(string projDtype, bool fusedQkv, bool hasQuant)
        {
            var tensors = new Dictionary<string, SafeTensorEntry>(StringComparer.Ordinal)
            {
                ["video_embedder.bias"] = new("video_embedder.bias", "BF16", [3072], 0, 6144),
                ["text_embedder.proj.weight"] = new("text_embedder.proj.weight", "BF16", [3072, 4096], 0, 1),
                ["text_embedder.blocks.0.qkv.weight"] = new("text_embedder.blocks.0.qkv.weight", "BF16", [9216, 3072], 0, 1),
                ["shared_block_modulation.weight"] = new("shared_block_modulation.weight", "BF16", [18432, 3072], 0, 1),
                ["layers.0.q_norm.weight"] = new("layers.0.q_norm.weight", "BF16", [128], 0, 1),
                ["layers.0.proj.ffn_up_gate.weight"] = new("layers.0.proj.ffn_up_gate.weight", projDtype, [16384, 3072], 0, 1),
                ["layers.41.q_norm.weight"] = new("layers.41.q_norm.weight", "BF16", [128], 0, 1),
                ["final_linear_video.weight"] = new("final_linear_video.weight", "BF16", [128, 3072], 0, 1),
                ["video_head_modulation.weight"] = new("video_head_modulation.weight", "BF16", [6144, 3072], 0, 1),
                ["time_embedding.0.weight"] = new("time_embedding.0.weight", "BF16", [3072, 256], 0, 1),
                ["time_embedding.0.bias"] = new("time_embedding.0.bias", "BF16", [3072], 0, 1),
            };
            if (fusedQkv)
            {
                tensors["layers.0.proj.qkv.weight"] = new("layers.0.proj.qkv.weight", projDtype, [9216, 3072], 0, 1);
                if (hasQuant)
                {
                    tensors["layers.0.proj.qkv.comfy_quant"] = new("layers.0.proj.qkv.comfy_quant", "U8", [72], 0, 72);
                }
            }
            else
            {
                tensors["layers.0.proj.q.weight"] = new("layers.0.proj.q.weight", projDtype, [3072, 3072], 0, 1);
                tensors["layers.0.proj.k.weight"] = new("layers.0.proj.k.weight", projDtype, [3072, 3072], 0, 1);
                tensors["layers.0.proj.v.weight"] = new("layers.0.proj.v.weight", projDtype, [3072, 3072], 0, 1);
            }

            return new SafeTensorsHeader(1024, new Dictionary<string, string>(), tensors);
        }

        MossImageDitConfig bf16 = MossImageModelFamily.InspectDitHeader(MakeHeader("BF16", fusedQkv: false, hasQuant: false));
        Assert.Equal(3072, bf16.Dim);
        Assert.Equal(24, bf16.NumHeads);
        Assert.Equal(128, bf16.HeadDim);
        Assert.Equal(42, bf16.NumLayers);
        Assert.Equal(8192, bf16.FfnDim);
        Assert.Equal(MxQuantScheme.None, bf16.PrimaryQuantScheme);
        Assert.False(bf16.HasFusedQkv);

        MossImageDitConfig int8 = MossImageModelFamily.InspectDitHeader(MakeHeader("I8", fusedQkv: true, hasQuant: true));
        Assert.Equal(MxQuantScheme.Int8ConvRot, int8.PrimaryQuantScheme);
        Assert.True(int8.HasFusedQkv);
    }

    [GpuWeightsFact(Required =
        "ComfyUI_MOSS-Image-V3/ComfyUI/models|diffusion_models/1111_hina_MOSSImage_R4_int8-convrot.safetensors")]
    public void InspectDitHeader_ValidatesRealLocalInt8ConvRotCheckpointIfPresent()
    {
        string modelsRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_MOSS-Image-V3/ComfyUI/models",
            "diffusion_models/1111_hina_MOSSImage_R4_int8-convrot.safetensors")
            ?? throw new FileNotFoundException("Real MOSS-Image DiT checkpoint not found. Set MXENGINE_MODELS_ROOT.");
        string localPath = Path.Combine(modelsRoot, "diffusion_models", "1111_hina_MOSSImage_R4_int8-convrot.safetensors");

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(localPath);
        MossImageDitConfig cfg = MossImageModelFamily.InspectDitHeader(header);
        Assert.Equal(3072, cfg.Dim);
        Assert.Equal(24, cfg.NumHeads);
        Assert.Equal(128, cfg.HeadDim);
        Assert.Equal(42, cfg.NumLayers);
        Assert.Equal(8192, cfg.FfnDim);
        Assert.Equal(128, cfg.LatentChannels);
        Assert.Equal(4096, cfg.TextDim);
        Assert.Equal(256, cfg.FreqDim);
        Assert.True(cfg.HasFusedQkv);
        Assert.Equal(MxQuantScheme.Int8ConvRot, cfg.PrimaryQuantScheme);
    }
}
