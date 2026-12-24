using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.ZImage;
using MxEngine.Plugins.QwenImage;
using MxEngine.Plugins.ZImage;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class MultiModelFamiliesGpuTests
{
    private readonly ITestOutputHelper _output;

    public MultiModelFamiliesGpuTests(ITestOutputHelper output) => _output = output;

    private sealed class DummyModel : IModelHandle
    {
        public string ArchitectureId => "dummy";
        public string Fingerprint => "dummy-fp";
    }

    private sealed class DummyTextEnc : ITextEncoderHandle
    {
        public string Fingerprint => "dummy-te";
        public ConditioningPayload Encode(string prompt) => new(64, 4096, new ushort[64 * 4096], new byte[64]);
    }

    private sealed class DummyVae : IVaeHandle
    {
        public string Fingerprint => "dummy-vae";
        public ImagePayload Decode(LatentPayload latent) => new(1, 16, 16, new float[16 * 16 * 3]);
    }

    [Fact]
    public void ZImage_QwenImage_Nodes_AllInheritNodeBaseAndExecuteCleanly()
    {
        var m = new DummyModel();
        var te = new DummyTextEnc();
        var vae = new DummyVae();
        var img = new ImagePayload(1, 64, 64, new float[64 * 64 * 3]);
        var cond = new ConditioningPayload(64, 4096, new ushort[64 * 4096], new byte[64]);

        var aura = new ModelSamplingAuraFlowNode();
        Assert.IsAssignableFrom<NodeBase>(aura);
        Assert.IsType<ConfiguredModelHandle>(aura.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m }))["model"]);

        var zero = new ConditioningZeroOutNode();
        var zc = Assert.IsType<ConditioningPayload>(zero.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["conditioning"] = cond }))["conditioning"]);
        Assert.All(zc.HiddenStatesBf16, v => Assert.Equal((ushort)0, v));

        var cn = new ZImageControlNetApplyNode();
        Assert.IsType<ConfiguredModelHandle>(cn.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m, ["vae"] = vae, ["control_image"] = img }))["model"]);

        var qTe = new TextEncodeQwenImage21Node();
        Assert.IsAssignableFrom<NodeBase>(qTe);
        Assert.IsType<ConditioningPayload>(qTe.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["text_encoder"] = te, ["prompt"] = "studio portrait" }))["conditioning"]);
        var qCache = new QwenImage21CacheNode();
        Assert.IsType<ConfiguredModelHandle>(qCache.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["model"] = m }))["model"]);
    }

    [GpuWeightsFact(Required =
        "ComfyUI_Z-Image-V6/ComfyUI/models|diffusion_models/nitrofusion2_int8_convrot_gptq.safetensors && " +
        "ComfyUI_Qwen-Image-2.1/ComfyUI/models|diffusion_models/qwen_image_2.1_int8_convrot.safetensors")]
    [Trait("Category", "Gpu")]
    public void ZImage_QwenImage21_PluginModels_RealWeights_GpuVerified()
    {
        string zRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Z-Image-V6/ComfyUI/models",
            "diffusion_models/nitrofusion2_int8_convrot_gptq.safetensors")
            ?? throw new FileNotFoundException("Z-Image weights not found.");
        string qRoot = GpuTestSupport.ResolveModelsDir(
            "ComfyUI_Qwen-Image-2.1/ComfyUI/models",
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors")
            ?? throw new FileNotFoundException("Qwen-Image 2.1 weights not found.");

        string zImgDit = Path.Combine(zRoot, "diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string qwen21Dit = Path.Combine(qRoot, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors");

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        Assert.Equal(MxNativeMethods.ExpectedAbiVersion, MxNativeMethods.GetAbiVersion());

        var opts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 22UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        using (ctx)
        {
            var gpu = new CudaGpuComputeService(ctx);
            var sw = Stopwatch.StartNew();

            using (var zDit = new ZImagePluginDitHandle(gpu, zImgDit))
            {
                var lat = new LatentPayload(new LatentFormatInfo("z_image", 16, 8, false), 1, 16, 16, new float[16 * 16 * 16]);
                var cond = new ConditioningPayload(16, 2560, new ushort[16 * 2560], new byte[16]);
                LatentPayload zOut = zDit.Sample(zDit, cond, null, lat, seed: 42, steps: 1, cfgScale: 1.0f, new SamplerOptions(Shift: 3.0f), CancellationToken.None);
                _output.WriteLine($"[Z-Image Plugin DiT] 1-step: {sw.Elapsed.TotalMilliseconds:F1} ms, finite={zOut.Data.All(float.IsFinite)}");
                Assert.All(zOut.Data, v => Assert.True(float.IsFinite(v)));
            }

            sw.Restart();
            using (var qDit = new QwenImage21PluginDitHandle(gpu, qwen21Dit))
            {
                var lat = new LatentPayload(new LatentFormatInfo("qwen_image_2_1", 64, 16, false), 1, 8, 8, new float[64 * 8 * 8]);
                var cond = new ConditioningPayload(16, 4096, new ushort[16 * 4096], new byte[16]);
                LatentPayload qOut = qDit.Sample(qDit, cond, null, lat, seed: 42, steps: 1, cfgScale: 1.0f, new SamplerOptions(Shift: 3.0f), CancellationToken.None);
                _output.WriteLine($"[Qwen-Image 2.1 Plugin DiT] 1-step: {sw.Elapsed.TotalMilliseconds:F1} ms, finite={qOut.Data.All(float.IsFinite)}");
                Assert.All(qOut.Data, v => Assert.True(float.IsFinite(v)));
            }
        }
    }
}
