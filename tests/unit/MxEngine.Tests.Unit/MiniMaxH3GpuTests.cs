using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Models.MiniMaxH3;
using MxEngine.Nodes.MiniMaxH3;
using MxEngine.Nodes.Sdk;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

[Collection("GpuSerial")]
public sealed class MiniMaxH3GpuTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3GpuTests(ITestOutputHelper output) => _output = output;

    private static string ResolveModelsRoot()
    {
        if (OperatingSystem.IsWindows())
            return @"D:\AI\convert\ComfyUINative\ComfyUI_MiniMax-H3-V8\ComfyUI\models";
        return "/mnt/d/AI/convert/ComfyUINative/ComfyUI_MiniMax-H3-V8/ComfyUI/models";
    }

    private static string ResolveNativeLib()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            string candidate = OperatingSystem.IsWindows()
                ? Path.Combine(dir, "native", "build", "win-release", "mxengine_native.dll")
                : Path.Combine(dir, "native", "build", "linux-release", "libmxengine_native.so");
            if (File.Exists(candidate)) return candidate;
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        throw new FileNotFoundException("mxengine_native library not found.");
    }

    private sealed class DummyVae : IVaeHandle
    {
        public string Fingerprint => "dummy-solvae";
        public ImagePayload Decode(LatentPayload latent) => new(1, 16, 16, new float[16 * 16 * 3]);
    }

    [Fact]
    public void MiniMaxH3_Nodes_ProduceExpectedHyperFlowSigmasAndJointLatents()
    {
        var sigmasNode = new HyperFlowSigmasNode();
        Assert.IsAssignableFrom<NodeBase>(sigmasNode);
        var sigRes = sigmasNode.Execute(new NodeExecutionContext(new Dictionary<string, object?> { ["steps"] = 6L }));
        var sigmas = Assert.IsType<SigmasPayload>(sigRes["sigmas"]);
        Assert.Equal(7, sigmas.Values.Length);
        Assert.Equal(1.0f, sigmas.Values[0], precision: 3);
        Assert.Equal(0.0f, sigmas.Values[^1], precision: 5);

        var pos = new ConditioningPayload(64, 5120, new ushort[64 * 5120], new byte[64]);
        var img = new ImagePayload(1, 768, 1344, new float[768 * 1344 * 3]);

        var fl2va = new MiniMaxH3ImageToVideoNode();
        Assert.IsAssignableFrom<NodeBase>(fl2va);
        var res = fl2va.Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["positive"] = pos,
            ["vae"] = new DummyVae(),
            ["first_frame"] = img,
            ["width"] = 1344L,
            ["height"] = 768L,
            ["length"] = 124L,
        }));
        var vLat = Assert.IsType<LatentPayload>(res["video_latent"]);
        var aLat = Assert.IsType<LatentPayload>(res["audio_latent"]);
        Assert.Equal("minimax-h3-solvae", vLat.Format.ModelFamilyId);
        Assert.Equal(24, vLat.Format.Channels);
        Assert.Equal("minimax-h3-audiovae", aLat.Format.ModelFamilyId);
        Assert.Equal(32, aLat.Format.Channels);

        var ref2va = new MiniMaxH3ReferenceToVideoNode();
        Assert.IsAssignableFrom<NodeBase>(ref2va);
        var resRef = ref2va.Execute(new NodeExecutionContext(new Dictionary<string, object?>
        {
            ["positive"] = pos,
            ["vae"] = new DummyVae(),
            ["ref_image_1"] = img,
        }));
        Assert.IsType<LatentPayload>(resRef["video_latent"]);
    }

    [Fact]
    public void MiniMaxH3_StageOnDemand_RealWeights_KernelSmoke_GpuVerified()
    {
        string root = ResolveModelsRoot();
        string ggufPath = Path.Combine(root, "text_encoders", "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf");
        string ditPath = Path.Combine(root, "diffusion_models", "minimax_h3_fl2va_hyperflow_flash_int8_convrot.safetensors");
        string solVaePath = Path.Combine(root, "vae", "minimax_h3_sol_vae_int8_convrot.safetensors");
        string audioVaePath = Path.Combine(root, "vae", "minimax_h3_audio_vae_fp32.safetensors");

        if (!File.Exists(ggufPath) || !File.Exists(ditPath) || !File.Exists(solVaePath) || !File.Exists(audioVaePath))
        {
            _output.WriteLine("Skipping MiniMax-H3 real-weight GPU test: weights not found.");
            return;
        }

        MxNativeMethods.SetNativeLibrarySearchPath(ResolveNativeLib());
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
        using (var stageMgr = new StageResidencyManager(22L * 1024 * 1024 * 1024, ResidencyPolicy.StageOnDemand))
        {
            const long GiB = 1024L * 1024 * 1024;
            var sw = Stopwatch.StartNew();

            // Stage 1: Qwen3VL-32B GGUF Q4_K_M header parse + GPU Q4_K_M dequantization
            sw.Restart();
            (GgufHeader ggufHdr, string q4Tensor, float[] deqVals) = Qwen3VlGgufLoader.DequantizeFirstQ4KTensorOnGpu(ctx, ggufPath, maxBlocksToDequant: 128);
            _output.WriteLine($"[Stage 1] Qwen3VL-32B GGUF v{ggufHdr.Version} ({ggufHdr.Tensors.Count} tensors), GPU Q4_K_M dequant '{q4Tensor}' (128 blks): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={deqVals.All(float.IsFinite)}");
            Assert.True(ggufHdr.Tensors.Count > 100);
            Assert.Equal(128 * 256, deqVals.Length);
            Assert.All(deqVals, v => Assert.True(float.IsFinite(v)));

            // Stage 2: MiniMax-H3 FL2VA HyperFlow Flash Int8-ConvRot Joint Video+Audio DiT (dim=5376, 56H, FFN=14336!)
            var dit = stageMgr.AcquireStage("minimax_dit", 16 * GiB, () => MiniMaxH3DitPlan.Create(ctx, ditPath, seqLen: 64, maxBlocks: 4, enableCudaGraph: false));
            ushort[] ditIn = new ushort[64 * MiniMaxH3DitPlan.HiddenDim];
            Array.Fill(ditIn, (ushort)0x3C00);
            sw.Restart();
            float[] ditOut = dit.Forward(ditIn);
            _output.WriteLine($"[Stage 2] MiniMax-H3 FL2VA DiT Int8-ConvRot (dim=5376, FFN=14336, 4-block slice): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={ditOut.All(float.IsFinite)}");
            Assert.Equal(64 * MiniMaxH3DitPlan.HiddenDim, ditOut.Length);
            Assert.All(ditOut, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("minimax_dit", "stage2_done");

            // Stage 3: MiniMax-H3 SolVAE Int8-ConvRot 24-block Transformer Video Decoder
            var solVae = stageMgr.AcquireStage("minimax_solvae", 2 * GiB, () => MiniMaxSolVaePlan.CreateDecoder(ctx, solVaePath, seqLen: 64, maxBlocks: 24, enableCudaGraph: false));
            ushort[] solIn = new ushort[64 * MiniMaxSolVaePlan.HiddenDim];
            Array.Fill(solIn, (ushort)0x3C00);
            sw.Restart();
            float[] solOut = solVae.DecodeTokens(solIn);
            _output.WriteLine($"[Stage 3] MiniMax-H3 SolVAE Int8-ConvRot (all 24 blocks, seq=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={solOut.All(float.IsFinite)}");
            Assert.Equal(64 * MiniMaxSolVaePlan.HiddenDim, solOut.Length);
            Assert.All(solOut, v => Assert.True(float.IsFinite(v)));
            stageMgr.EvictStage("minimax_solvae", "stage3_done");

            // Stage 4: MiniMax-H3 FP32 BigVGAN Audio VAE (Snake + Conv1d)
            var audioVae = stageMgr.AcquireStage("minimax_audiovae", 1 * GiB, () => MiniMaxAudioVaePlan.CreateDecoder(ctx, audioVaePath, latentLen: 64, enableCudaGraph: false));
            float[] aLatIn = new float[32 * 64];
            Array.Fill(aLatIn, 0.1f);
            sw.Restart();
            float[] pcmOut = audioVae.DecodeAudioLatent(aLatIn);
            _output.WriteLine($"[Stage 4] MiniMax-H3 AudioVAE FP32 BigVGAN (Snake + Conv1d, L=64): {sw.Elapsed.TotalMilliseconds:F1} ms, finite={pcmOut.All(float.IsFinite)}");
            Assert.Equal(64, pcmOut.Length);
            Assert.All(pcmOut, v => Assert.True(float.IsFinite(v)));
        }
    }
}
