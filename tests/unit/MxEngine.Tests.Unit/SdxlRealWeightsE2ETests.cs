using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Real SDXL 1.0 fp16 weight acceptance test (Audit C-3): dynamically loads the external zero-core-code SDXL plugin
/// and runs the OFFICIAL weights — CLIP-L 12L + OpenCLIP-bigG 32L (2048d / 1280d pooled ADM), SDXL UNet2D
/// (320/640/1280 channels, depth 2/10, ADM <c>add_embedding</c>) and AutoencoderKL (scale=0.13025) — end-to-end
/// on GPU: Text → Dual CLIP → UNet2D Euler CFG sampling → VAE decode → PNG.
/// <para>
/// Required weight layout (resolved through <see cref="GpuTestSupport"/> roots, skipped when absent):
/// <c>sdxl/raw/sdxl_dual_clip.safetensors</c> (canonical <c>clip_l.*</c>/<c>clip_g.*</c> keys, merged from
/// <c>te1_fp16</c>+<c>te2_fp16</c>), <c>sdxl/raw/sdxl_unet.safetensors</c> (Diffusers UNet2D keys) and
/// <c>sdxl/raw/sdxl_vae.safetensors</c> (Diffusers AutoencoderKL decoder keys), with the CLIP tokenizer
/// (<c>vocab.json</c>+<c>merges.txt</c>) at <c>sdxl/tokenizer</c>.
/// </para>
/// </summary>
public sealed class SdxlRealWeightsE2ETests
{
    private const string RequiredWeights = "sdxl/raw|sdxl_dual_clip.safetensors;sdxl_unet.safetensors;sdxl_vae.safetensors";

    [Fact]
    public void SdxlKeyMapper_MapsOfficialDiffusersVaeAttention_AndDualClipKeys_ToCanonical()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        using PluginHost host = PluginHost.LoadFromDirectories([Path.Combine(repoRoot, "plugins", "sdxl")]);
        Type mapper = host.Plugins[0].Assembly.GetType("MxEngine.Plugins.Sdxl.SdxlCheckpointKeyMapper", throwOnError: true)!;
        var mapVae = mapper.GetMethod("MapVaeKey")!;
        var mapClip = mapper.GetMethod("MapClipKey")!;

        // Official diffusers sdxl-vae checkpoints use to_q/to_k/to_v/to_out.0 inside the MidBlock Attention.
        Assert.Equal("decoder.mid_block.attentions.0.query.weight", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.to_q.weight"]));
        Assert.Equal("decoder.mid_block.attentions.0.key.bias", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.to_k.bias"]));
        Assert.Equal("decoder.mid_block.attentions.0.value.weight", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.to_v.weight"]));
        Assert.Equal("decoder.mid_block.attentions.0.proj_attn.weight", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.to_out.0.weight"]));
        Assert.Equal("decoder.mid_block.attentions.0.proj_attn.bias", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.to_out.0.bias"]));

        // Legacy LDM/CompVis naming and non-attention decoder tensors keep working.
        Assert.Equal("decoder.mid_block.attentions.0.proj_attn.weight", mapVae.Invoke(null, ["first_stage_model.decoder.mid.attn_1.proj_out.weight"]));
        Assert.Equal("decoder.mid_block.attentions.0.group_norm.weight", mapVae.Invoke(null, ["decoder.mid_block.attentions.0.group_norm.weight"]));
        Assert.Equal("decoder.up_blocks.0.resnets.0.norm1.weight", mapVae.Invoke(null, ["decoder.up_blocks.0.resnets.0.norm1.weight"]));
        Assert.Equal("decoder.conv_in.weight", mapVae.Invoke(null, ["decoder.conv_in.weight"]));
        Assert.Equal("post_quant_conv.weight", mapVae.Invoke(null, ["post_quant_conv.weight"]));
        Assert.Null(mapVae.Invoke(null, ["encoder.conv_in.weight"]));

        // Diffusers Dual CLIP keys map onto clip_l./clip_g. canonical names; canonical keys are idempotent.
        Assert.Equal("clip_l.token_embedding.weight", mapClip.Invoke(null, ["text_encoder.text_model.embeddings.token_embedding.weight"]));
        Assert.Equal("clip_g.token_embedding.weight", mapClip.Invoke(null, ["text_encoder_2.text_model.embeddings.token_embedding.weight"]));
        Assert.Equal("clip_g.text_projection.weight", mapClip.Invoke(null, ["text_encoder_2.text_projection.weight"]));
        Assert.Equal("clip_l.token_embedding.weight", mapClip.Invoke(null, ["clip_l.token_embedding.weight"]));
        Assert.Equal("clip_g.position_embedding.weight", mapClip.Invoke(null, ["clip_g.position_embedding.weight"]));
    }

    [GpuWeightsFact(Required = RequiredWeights)]
    [Trait("Category", "Gpu")]
    public void RealSdxlWeights_DualClip_Unet2D_Vae_T2I_OnGpu()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()
            ?? throw new InvalidOperationException("Repository root (AGENTS.md + src/) not found.");
        string sdxlDir = Path.Combine(repoRoot, "plugins", "sdxl");
        Assert.True(File.Exists(Path.Combine(sdxlDir, "bin", "Release", "net8.0", "MxEngine.Plugins.Sdxl.dll")),
            "Build plugins/sdxl in Release before running the real-weights SDXL test.");

        string modelsDir = GpuTestSupport.ResolveModelsDir(
            "sdxl/raw", "sdxl_dual_clip.safetensors", "sdxl_unet.safetensors", "sdxl_vae.safetensors")
            ?? throw new InvalidOperationException("Resolved SDXL real weight directory is missing sdxl_dual_clip/sdxl_unet/sdxl_vae.");
        string clipPath = Path.Combine(modelsDir, "sdxl_dual_clip.safetensors");
        string unetPath = Path.Combine(modelsDir, "sdxl_unet.safetensors");
        string vaePath = Path.Combine(modelsDir, "sdxl_vae.safetensors");

        string outDir = Path.Combine(Path.GetTempPath(), $"mx_sdxl_real_{Guid.NewGuid():N}");
        Directory.CreateDirectory(outDir);
        try
        {
            using PluginHost host = PluginHost.LoadFromDirectories([sdxlDir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.sdxl", plugin.Manifest.Id);

            var reg = new ModelFamilyRegistry();
            reg.RegisterRange(plugin.ModelFamilyProviders);

            using MxContextHandle ctx = CreateGpuContext();
            var gpu = new CudaGpuComputeService(ctx);

            // 1. Detection contracts on OFFICIAL checkpoint naming (diffusers keys).
            CheckpointProbe clipProbe = CheckpointProbeFactory.Create(clipPath);
            CheckpointProbe unetProbe = CheckpointProbeFactory.Create(unetPath);
            CheckpointProbe vaeProbe = CheckpointProbeFactory.Create(vaePath);

            ITextEncoderFamilyProvider clipProv = reg.DetectTextEncoder(clipProbe)
                ?? throw new InvalidOperationException("Real SDXL Dual CLIP weights were not detected by the SDXL plugin.");
            IDiffusionModelFamilyProvider unetProv = reg.DetectDiffusionModel(unetProbe)
                ?? throw new InvalidOperationException("Real SDXL UNet2D weights were not detected by the SDXL plugin.");
            IVaeFamilyProvider vaeProv = reg.DetectVae(vaeProbe)
                ?? throw new InvalidOperationException("Real SDXL VAE weights were not detected by the SDXL plugin.");
            Assert.Equal("sdxl_dual_clip_plugin", clipProv.FamilyId);
            Assert.Equal("sdxl_unet2d_plugin", unetProv.FamilyId);
            Assert.Equal("sdxl_vae_plugin", vaeProv.FamilyId);

            // 2. Dual CLIP (real 12-layer CLIP-L + 32-layer OpenCLIP-bigG, 49,408-token vocab).
            ConditioningPayload pos, neg;
            {
                var clip = clipProv.CreateHandle(new ModelFamilyLoadContext(clipPath, clipProbe, gpu));
                using (clip as IDisposable)
                {
                    pos = clip.Encode("a cinematic photo of a red fox walking through fresh snow at golden hour");
                    neg = clip.Encode("blurry, low quality, watermark, text");
                }
                Assert.Equal(2048, pos.HiddenDim);
                Assert.Equal(77, pos.SequenceLength);
                Assert.NotNull(pos.Metadata);
                int[] posIds = Assert.IsType<int[]>(pos.Metadata!["token_ids"]);
                int[] negIds = Assert.IsType<int[]>(neg.Metadata!["token_ids"]);
                Assert.Equal(77, posIds.Length);
                Assert.Equal(77, negIds.Length);
                Assert.Equal(12, Assert.IsType<int>(pos.Metadata!["clip_l_layers"]));
                Assert.Equal(32, Assert.IsType<int>(pos.Metadata!["clip_g_layers"]));
                Assert.Equal("dual_clip_transformer", Assert.IsType<string>(pos.Metadata!["encoder_mode"]));
                Assert.Equal(Assert.IsType<int>(pos.Metadata!["bos_token_id"]), posIds[0]);
                Assert.Equal(Assert.IsType<int>(pos.Metadata!["eos_token_id"]), posIds[^1]);
                Assert.False(posIds.SequenceEqual(negIds), "Different prompts must produce different CLIP token ids.");

                float[] pooled = Assert.IsType<float[]>(pos.Metadata!["pooled_embeds"]);
                float[] negPooled = Assert.IsType<float[]>(neg.Metadata!["pooled_embeds"]);
                Assert.Equal(1280, pooled.Length);
                Assert.All(pooled, v => Assert.True(float.IsFinite(v)));
                Assert.All(negPooled, v => Assert.True(float.IsFinite(v)));
                double pooledNorm = Math.Sqrt(pooled.Sum(static v => (double)v * v));
                Assert.True(pooledNorm > 1e-3, $"Real Dual CLIP pooled EOS embedding collapsed (norm={pooledNorm:E3}).");
                Assert.False(pooled.SequenceEqual(negPooled), "Real Dual CLIP pooled embeddings must depend on the prompt.");

                // Hidden states must be non-degenerate BF16 for every token position.
                int nonZero = 0;
                for (int i = 0; i < pos.HiddenStatesBf16.Length; i++)
                {
                    if (pos.HiddenStatesBf16[i] != 0 && (pos.HiddenStatesBf16[i] & 0x7F80) != 0x7F80) nonZero++;
                }
                Assert.True(nonZero > pos.HiddenStatesBf16.Length / 2,
                    $"Real Dual CLIP hidden states look degenerate ({nonZero}/{pos.HiddenStatesBf16.Length} finite non-zero entries).");
            }
            GC.Collect();
            GC.WaitForPendingFinalizers();

            // 3. UNet2D (real c0=320 / 640 / 1280, depth 2/10, 2048d cross-attention, ADM add_embedding).
            var unet = unetProv.CreateHandle(new ModelFamilyLoadContext(unetPath, unetProbe, gpu));
            LatentPayload denoised;
            using (unet as IDisposable)
            {
                NodeBase emptyLatNode = plugin.NodeFactories["sdxl.empty_latent"]();
                var initLat = Assert.IsType<LatentPayload>(emptyLatNode.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["width"] = 128, ["height"] = 128, ["batch_size"] = 1 }))["latent"]);
                Assert.Equal(16, initLat.Height);
                Assert.Equal(16, initLat.Width);
                Assert.Equal(0.13025f, initLat.Format.ScaleFactor, 5);

                var sampleable = Assert.IsAssignableFrom<ISampleableModelHandle>(unet);
                var opts = new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 1.0f, Denoise: 1.0f);
                denoised = sampleable.Sample(unet, pos, neg, initLat, seed: 777, steps: 2, cfgScale: 5.0f, opts, CancellationToken.None);
                Assert.Equal(initLat.Height, denoised.Height);
                Assert.Equal(initLat.Width, denoised.Width);
                Assert.All(denoised.Data, v => Assert.True(float.IsFinite(v), "Real SDXL UNet2D produced non-finite latents."));
                float mean = denoised.Data.Average();
                float var = denoised.Data.Select(v => (v - mean) * (v - mean)).Average();
                Assert.True(var > 1e-6f, $"Real SDXL UNet2D denoised latent collapsed (var={var:E3}).");

                // Same seed + inputs must be reproducible on the real UNet2D graph.
                LatentPayload denoised2 = sampleable.Sample(unet, pos, neg, initLat, seed: 777, steps: 2, cfgScale: 5.0f, opts, CancellationToken.None);
                float maxReproDelta = 0f;
                for (int i = 0; i < denoised.Data.Length; i++)
                    maxReproDelta = MathF.Max(maxReproDelta, MathF.Abs(denoised.Data[i] - denoised2.Data[i]));
                Assert.True(maxReproDelta <= 1e-3f, $"Real SDXL UNet2D sampling is not deterministic for a fixed seed (maxDelta={maxReproDelta:E3}).");
            }
            GC.Collect();
            GC.WaitForPendingFinalizers();

            // 4. VAE decode (real AutoencoderKL: 512ch MidBlock self-attention + 14 ResBlocks + 3 Upsamplers).
            IVaeHandle vae = vaeProv.CreateHandle(new ModelFamilyLoadContext(vaePath, vaeProbe, gpu));
            using (vae as IDisposable)
            {
                ImagePayload rgb = vae.Decode(denoised);
                Assert.Equal(128, rgb.Height);
                Assert.Equal(128, rgb.Width);
                Assert.All(rgb.DataNhwc, v => Assert.True(float.IsFinite(v) && v >= 0f && v <= 1f));
                float rgbMin = float.PositiveInfinity, rgbMax = float.NegativeInfinity;
                foreach (float v in rgb.DataNhwc) { rgbMin = MathF.Min(rgbMin, v); rgbMax = MathF.Max(rgbMax, v); }
                Assert.True(rgbMax - rgbMin > 1e-3f,
                    $"Real SDXL AutoencoderKL decoder output collapsed to a constant image ({rgbMin}..{rgbMax}).");

                string pngPath = Path.Combine(outDir, "sdxl_real_t2i.png");
                SaveImageNode.WritePng(rgb, pngPath);
                Assert.True(File.Exists(pngPath) && new FileInfo(pngPath).Length > 512,
                    "Expected valid non-empty PNG decoded from real SDXL weights.");
            }
        }
        finally
        {
            try { Directory.Delete(outDir, recursive: true); } catch (IOException) { }
        }
    }

    private static MxContextHandle CreateGpuContext(ulong budgetBytes = 22UL * 1024 * 1024 * 1024)
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var opts = new MxCtxOptions
        {
            StructSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = budgetBytes,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }
}
