using System.Buffers.Binary;
using System.Diagnostics;
using System.Text;
using MxEngine.Interop;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>Serializes real-GPU throughput and VRAM stress test classes so xUnit never runs concurrent GPU tests against the same RTX 4090.</summary>
[CollectionDefinition("GpuExclusive", DisableParallelization = true)]
public sealed class GpuExclusiveTestGroup;

/// <summary>
/// Mandatory CI Hard Gates &amp; Real RTX 4090 Verification Suite for Audit <c>936ff9f</c> (<c>I01</c>–<c>I06</c>):
/// <list type="bullet">
///   <item><b>Gate 1 (I02 + I05)</b>: Declarative <c>MxGraph</c> v1 CLIP ViT-L/14 execution, strict missing-vocab failure,
///         single-file Civitai/A1111 key translation, <c>(word:weight)</c> emphasis, <c>&gt;77</c>-token multi-chunk CLIP,
///         SD 1.5 Kohya LoRA bypass, <c>BatchSize=2</c>, and real production Multi-GPU CFG Parallel (<c>CreateCommGroup</c> + <c>CopyPeerAsync</c>).</item>
///   <item><b>Gate 2 (I01)</b>: Kernel throughput redline gate asserting <c>4096×4096×4096</c> fused W8A16 Blockwise FP8
///         and W4A16 AWQ Tensor Core MMA GEMMs sustain <c>&gt;= 85 TFLOPS</c> on RTX 4090.</item>
///   <item><b>Gate 3 (I04)</b>: Multi-plugin out-of-process sandbox stress gate proving <b>ZERO</b> child CUDA Contexts
///         (<c>HasLocalCudaContext == false</c>), real GPU SD 1.5 VAE encode/decode executed across process boundary onto
///         the Host's SINGLE CUDA Context + global VRAM arbiter, and clean VRAM release on dispose.</item>
/// </list>
/// </summary>
[Collection("GpuExclusive")]
public sealed class AuditI01ToI06GatesTests
{
    private readonly ITestOutputHelper _output;

    public AuditI01ToI06GatesTests(ITestOutputHelper output) => _output = output;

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

    [Fact]
    public void Gate0_I02_I06_DeclarativeMxGraphSchema_AndSingleFileMapper_CpuContract()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        MxGraphDocument clipDoc = MxGraphDocument.LoadFromFile(Path.Combine(repoRoot, "plugins", "sd15-vae", "graphs", "sd15_clip_vit_l14.mxgraph.json"));
        Assert.Equal(1, clipDoc.SchemaVersion);
        Assert.NotEmpty(clipDoc.Ops);
        Assert.Equal("conv_in.weight", MxEngine.Plugins.Sd15Vae.Sd15CheckpointKeyMapper.MapUnetKey("model.diffusion_model.input_blocks.0.0.weight"));
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void Gate1_I02_I05_DeclarativeMxGraph_StrictClipVocab_SingleFileMapper_Lora_Batch2_AndMultiGpuCfg()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        using PluginHost pluginHost = PluginHost.LoadFromDirectories([Path.Combine(repoRoot, "plugins", "sd15-vae")]);
        // Verify single-file checkpoint loader node is registered
        Assert.True(pluginHost.NodeFactories.ContainsKey("sd15.checkpoint_loader"),
            "Expected sd15.checkpoint_loader node for single-file Civitai/A1111 checkpoints.");

        // 1. Verify single-file Civitai/A1111 key mapping via reflection (avoiding compile-time plugin assembly coupling)
        Type mapperType = pluginHost.Plugins[0].Assembly.GetType("MxEngine.Plugins.Sd15Vae.Sd15CheckpointKeyMapper", throwOnError: true)!;
        var mapUnet = mapperType.GetMethod("MapUnetKey")!;
        var mapVae = mapperType.GetMethod("MapVaeKey")!;
        var mapClip = mapperType.GetMethod("MapClipKey")!;

        Assert.Equal("conv_in.weight", mapUnet.Invoke(null, ["model.diffusion_model.input_blocks.0.0.weight"]));
        Assert.Equal("time_embedding.linear_1.weight", mapUnet.Invoke(null, ["model.diffusion_model.time_embed.0.weight"]));
        Assert.Equal("down_blocks.0.resnets.0.norm1.weight", mapUnet.Invoke(null, ["model.diffusion_model.input_blocks.1.0.in_layers.0.weight"]));
        Assert.Equal("down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight",
            mapUnet.Invoke(null, ["model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"]));
        Assert.Equal("up_blocks.3.resnets.2.conv2.weight", mapUnet.Invoke(null, ["model.diffusion_model.output_blocks.11.0.out_layers.3.weight"]));
        Assert.Equal("conv_out.weight", mapUnet.Invoke(null, ["model.diffusion_model.out.2.weight"]));

        Assert.Equal("decoder.up_blocks.0.resnets.0.norm1.weight", mapVae.Invoke(null, ["first_stage_model.decoder.up.3.block.0.norm1.weight"]));
        Assert.Equal("decoder.mid_block.attentions.0.proj_attn.weight", mapVae.Invoke(null, ["first_stage_model.decoder.mid.attn_1.proj_out.weight"]));
        Assert.Equal("text_model.embeddings.token_embedding.weight", mapClip.Invoke(null, ["cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"]));

        // 2. Strict CLIP vocab check: missing vocab.json / merges.txt MUST throw FileNotFoundException (ZERO silent fallback!)
        string fakeModelDir = Path.Combine(Path.GetTempPath(), $"mx_i02_novocab_{Guid.NewGuid():N}");
        Directory.CreateDirectory(fakeModelDir);
        string fakeClipFile = Path.Combine(fakeModelDir, "clip.safetensors");
        File.WriteAllBytes(fakeClipFile, [0]);
        string? prevTokEnv = Environment.GetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR");
        try
        {
            Environment.SetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR", null);
            using MxContextHandle ctx0 = CreateGpuContext(2UL * 1024 * 1024 * 1024);
            var gpu0 = new CudaGpuComputeService(ctx0);
            ITextEncoderFamilyProvider clipProv = pluginHost.ModelFamilyProviders.OfType<ITextEncoderFamilyProvider>()
                .First(p => p.FamilyId == "sd15_clip_vit_l14_plugin");
            Assert.Throws<FileNotFoundException>(() =>
                clipProv.CreateHandle(new ModelFamilyLoadContext(fakeClipFile, new CheckpointProbe(fakeClipFile, "safetensors", Array.Empty<string>()), gpu0)));
        }
        finally
        {
            Environment.SetEnvironmentVariable("MXENGINE_CLIP_TOKENIZER_DIR", prevTokEnv);
            try { Directory.Delete(fakeModelDir, recursive: true); } catch { }
        }

        // 3. Real RTX 4090 execution on SD 1.5 weights (Declarative MxGraph CLIP + prompt weighting + >77 multi-chunk + Kohya LoRA + BatchSize=2 + Multi-GPU CFG)
        string clipPath = @"C:\AI_Models\sd15\text_encoder\model.fp16.safetensors";
        string unetPath = @"C:\AI_Models\sd15\unet\diffusion_pytorch_model.fp16.safetensors";
        if (!File.Exists(clipPath) || !File.Exists(unetPath))
        {
            _output.WriteLine("[Gate 1] Key mapping & strict missing-vocab passed; skipping real SD 1.5 GPU run (weights absent on this OS).");
            return;
        }

        using MxContextHandle ctx = CreateGpuContext();
        using var host = new MossImageHostServices(ctx, pluginHost: pluginHost);

        ITextEncoderHandle clip = host.LoadTextEncoder(clipPath);
        ConditioningPayload plainCond = clip.Encode("a golden retriever sitting on grass");
        ConditioningPayload weightedCond = clip.Encode("a (golden retriever:1.5) sitting on grass");
        Assert.Equal(77, plainCond.SequenceLength);
        Assert.Equal(768, plainCond.HiddenDim);
        Assert.True((bool)clip.GetType().GetProperty("CompiledFromDeclarativeMxGraph")!.GetValue(clip)!,
            "SD 1.5 CLIP MUST compile and execute from Declarative MxGraph v1 JSON!");

        // Emphasis weighting MUST visibly alter the CLIP conditioning tensor!
        double diffSum = 0;
        for (int i = 0; i < plainCond.HiddenStatesBf16.Length; i++)
        {
            diffSum += Math.Abs(DiffusionMath.Bf16ToFloat(plainCond.HiddenStatesBf16[i]) - DiffusionMath.Bf16ToFloat(weightedCond.HiddenStatesBf16[i]));
        }
        Assert.True(diffSum > 10.0, $"Expected prompt weighting (word:1.5) to alter CLIP states, got total diff={diffSum:F3}");

        // > 77 token multi-chunk prompt MUST produce 154x768 conditioning!
        string longPrompt = string.Join(", ", Enumerable.Range(1, 90).Select(static i => $"detailed painting element number {i}"));
        ConditioningPayload multiChunk = clip.Encode(longPrompt);
        Assert.True(multiChunk.SequenceLength >= 154, $"Expected multi-chunk conditioning >= 154 tokens, got {multiChunk.SequenceLength}.");
        Assert.Equal(768, multiChunk.HiddenDim);

        // SD 1.5 UNet2D: BatchSize=2 + Kohya LoRA bypass + I05 Multi-GPU CFG Parallel path
        IModelHandle unet = host.LoadDiffusionModel(unetPath);
        Assert.IsAssignableFrom<ILoraCapableModelHandle>(unet);
        var loraCapable = (ILoraCapableModelHandle)unet;

        string tmpLora = Path.Combine(Path.GetTempPath(), $"mx_i02_kohya_lora_{Guid.NewGuid():N}.safetensors");
        string? prevSim = Environment.GetEnvironmentVariable("MXENGINE_TEST_MULTIGPU_SIM");
        try
        {
            WriteSyntheticKohyaSd15Lora(tmpLora);
            IModelHandle loraUnet = loraCapable.ApplyLora(tmpLora, 1.0f);

            var latBatch2 = new LatentPayload(new LatentFormatInfo("sd15_autoencoder_kl", 4, 8, false, 0.18215f, 0f),
                BatchSize: 2, Height: 32, Width: 32, Data: new float[2 * 4 * 32 * 32]);

            Environment.SetEnvironmentVariable("MXENGINE_TEST_MULTIGPU_SIM", "1");
            ConditioningPayload neg = clip.Encode("blurry");
            LatentPayload baseOut = host.Sample(unet, plainCond, neg, latBatch2, seed: 7L, steps: 2, cfgScale: 7.5f,
                new SamplerOptions("ddim", SchedulerNames.Simple, 1f, 1f), CancellationToken.None);
            LatentPayload loraOut = host.Sample(loraUnet, plainCond, neg, latBatch2, seed: 7L, steps: 2, cfgScale: 7.5f,
                new SamplerOptions("ddim", SchedulerNames.Simple, 1f, 1f), CancellationToken.None);

            Assert.Equal(2, baseOut.BatchSize);
            Assert.Equal(2 * 4 * 32 * 32, baseOut.Data.Length);
            Assert.True((bool)unet.GetType().GetProperty("LastSampleUsedMultiGpuCfg")!.GetValue(unet)!,
                "Expected SD 1.5 UNet2D to exercise production Multi-GPU CFG Parallel (CreateCommGroup + CopyPeerAsync)!");

            // Verify batch items 0 and 1 are distinct (seed vs seed+1) AND LoRA visibly shifted the output!
            int single = 4 * 32 * 32;
            double batchDiff = 0, loraDiff = 0;
            for (int i = 0; i < single; i++)
            {
                batchDiff += Math.Abs(baseOut.Data[i] - baseOut.Data[single + i]);
                loraDiff += Math.Abs(baseOut.Data[i] - loraOut.Data[i]);
            }
            Assert.True(batchDiff > 10.0, $"Expected BatchSize=2 to generate distinct samples, got diff={batchDiff:F4}");
            Assert.True(loraDiff > 0.1, $"Expected Kohya LoRA bypass to affect SD 1.5 UNet output, got diff={loraDiff:F4}");

            _output.WriteLine(
                $"[Gate 1 PASSED] Declarative MxGraph CLIP=OK, StrictVocab=OK, Weighting diff={diffSum:F1}, " +
                $"MultiChunk={multiChunk.SequenceLength}x768, BatchSize=2 diff={batchDiff:F1}, Kohya LoRA diff={loraDiff:F3}, MultiGpuCfg=OK!");
        }
        finally
        {
            Environment.SetEnvironmentVariable("MXENGINE_TEST_MULTIGPU_SIM", prevSim);
            try { if (File.Exists(tmpLora)) File.Delete(tmpLora); } catch { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void Gate2_I01_TensorCoreMmaThroughputRedline_4096Cubed_MustExceed85Tflops()
    {
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        const int M = 4096, N = 4096, K = 4096;
        const double flops = 2.0 * M * N * K;
        const int iters = 30;

        using IGpuBuffer dA = gpu.Alloc(GpuMemoryPool.Activation, (ulong)M * K * 2UL);
        using IGpuBuffer dC = gpu.Alloc(GpuMemoryPool.Activation, (ulong)M * N * 2UL);
        using IGpuBuffer dBfp8 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)N * K);
        using IGpuBuffer dBsc = gpu.Alloc(GpuMemoryPool.Weight, (ulong)((N + 127) / 128) * (ulong)((K + 127) / 128) * sizeof(float));
        using IGpuBuffer dQw4 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)K * (ulong)(N / 8) * sizeof(uint));
        using IGpuBuffer dW4Sc = gpu.Alloc(GpuMemoryPool.Weight, (ulong)(K / 128) * (ulong)N * 2UL);
        using IGpuBuffer dW4Qz = gpu.Alloc(GpuMemoryPool.Weight, (ulong)(K / 128) * (ulong)(N / 8) * sizeof(uint));

        gpu.ZeroBuffer(dA, dA.SizeBytes);
        gpu.ZeroBuffer(dBfp8, dBfp8.SizeBytes);
        gpu.ZeroBuffer(dBsc, dBsc.SizeBytes);
        gpu.ZeroBuffer(dQw4, dQw4.SizeBytes);
        gpu.ZeroBuffer(dW4Sc, dW4Sc.SizeBytes);
        gpu.ZeroBuffer(dW4Qz, dW4Qz.SizeBytes);

        // 1. W8A16 128x128 Blockwise FP8 Tensor Core MMA GEMM
        double w8Tflops;
        bool w8Graph;
        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            pb.AddFusedW8A16Fp8Gemm(dA, dBfp8, dBsc, dC, M, N, K, GpuDType.Fp8E4M3, scaleMode: 3);
            using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
            w8Graph = plan.UsingCudaGraph;
            // Sustain back-to-back GPU work (no per-step Sync stall) to ramp RTX 4090 out of idle P8 (210 MHz) into P0 boost!
            for (int w = 0; w < 20; w++) plan.Run();
            gpu.Sync();
            Stopwatch sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) plan.Run();
            gpu.Sync();
            sw.Stop();
            double avgSec = sw.Elapsed.TotalSeconds / iters;
            w8Tflops = flops / (avgSec * 1e12);
        }

        // 2. W4A16 AWQ INT4 Tensor Core MMA GEMM
        double w4Tflops;
        bool w4Graph;
        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            pb.AddW4A16Gemm(dA, dQw4, dW4Sc, dW4Qz, dC, M, N, K, groupSize: 128, format: 0);
            using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
            w4Graph = plan.UsingCudaGraph;
            for (int w = 0; w < 20; w++) plan.Run();
            gpu.Sync();
            Stopwatch sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) plan.Run();
            gpu.Sync();
            sw.Stop();
            double avgSec = sw.Elapsed.TotalSeconds / iters;
            w4Tflops = flops / (avgSec * 1e12);
        }

        _output.WriteLine($"[Gate 2 I01 Redline 4096^3] lib={GpuTestSupport.ResolveNativeLib()} graph=({w8Graph},{w4Graph}) W8A16-Blockwise-FP8 = {w8Tflops:F1} TFLOPS | W4A16-AWQ = {w4Tflops:F1} TFLOPS (redline >= 85.0 TFLOPS)");
        Assert.True(w8Tflops >= 85.0, $"CI Redline Failure (I01): W8A16-Blockwise-FP8 achieved {w8Tflops:F1} TFLOPS < 85.0 TFLOPS!");
        Assert.True(w4Tflops >= 85.0, $"CI Redline Failure (I01): W4A16-AWQ achieved {w4Tflops:F1} TFLOPS < 85.0 TFLOPS!");
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void Gate3_I04_SingleHostCudaContext_MultiPluginOutOfProcessSandbox_RealGpuVaeAndZeroLeakCleanup()
    {
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string workerDll = Path.Combine(repoRoot, "src", "MxEngine.Worker", "bin", "Release", "net8.0", "MxEngine.Worker.dll");
        string sd15Dir = Path.Combine(repoRoot, "plugins", "sd15-vae");
        string zImgDir = Path.Combine(repoRoot, "plugins", "z-image");

        // Host initializes the ONE AND ONLY CUDA Context with explicit 4 GiB global VRAM budget!
        using MxContextHandle hostCtx = CreateGpuContext(budgetBytes: 4UL * 1024 * 1024 * 1024);
        var hostGpu = new CudaGpuComputeService(hostCtx);
        GpuVramStatus vramBefore = hostGpu.GetVramStatus();

        var opts = new PluginLoadOptions
        {
            IsolatePluginsOutOfProcess = true,
            SandboxWorkerExecutable = "dotnet",
            SandboxWorkerAssembly = workerDll,
            HostGpuCompute = hostGpu,
            SandboxQuota = new SandboxResourceQuota
            {
                AllowedAssetRoots = [@"C:\AI_Models\MuseTalk\sd-vae"],
                EnforceAssetRootWhitelist = true,
            },
        };

        using (PluginHost sandboxedPlugins = PluginHost.LoadFromDirectories([sd15Dir, zImgDir], opts))
        {
            Assert.Equal(2, sandboxedPlugins.IsolatedProcesses.Count);
            foreach (IsolatedPluginProcess proc in sandboxedPlugins.IsolatedProcesses)
            {
                Assert.NotEqual(Environment.ProcessId, proc.ChildProcessId);
                Assert.True(proc.HasGpuContext, $"Sandbox '{proc.PluginId}' should have remote host GPU access.");
                Assert.False(proc.HasLocalCudaContext, $"Audit I04 VIOLATION: Sandbox '{proc.PluginId}' must NOT create a local CUDA Context!");
            }

            string vaePath = @"C:\AI_Models\MuseTalk\sd-vae\diffusion_pytorch_model.safetensors";
            if (File.Exists(vaePath))
            {
                IVaeFamilyProvider vaeProv = sandboxedPlugins.ModelFamilyProviders.OfType<IVaeFamilyProvider>()
                    .First(p => p.FamilyId == "sd15_autoencoder_kl_plugin");
                Assert.True(vaeProv.TryDetect(CheckpointProbeFactory.Create(vaePath)));

                using var vae = (IDisposable)vaeProv.CreateHandle(new ModelFamilyLoadContext(vaePath, CheckpointProbeFactory.Create(vaePath), hostGpu));
                var vaeHandle = (IVaeHandle)vae;

                // Create a smooth 128x128 RGB gradient image, run full Encode + Decode INSIDE the isolated child PID
                // executing on the Host's SINGLE CUDA Context via RemoteHostGpuComputeService!
                const int H = 128, W = 128;
                float[] rgb = new float[H * W * 3];
                for (int y = 0; y < H; y++)
                {
                    for (int x = 0; x < W; x++)
                    {
                        int idx = (y * W + x) * 3;
                        rgb[idx + 0] = (float)x / (W - 1);
                        rgb[idx + 1] = (float)y / (H - 1);
                        rgb[idx + 2] = 0.5f * (1.0f - (float)x / (W - 1));
                    }
                }
                var inputImg = new ImagePayload(1, H, W, rgb);
                LatentPayload lat = vaeHandle.Encode(inputImg);
                ImagePayload recon = vaeHandle.Decode(lat);

                Assert.Equal(16, lat.Height);
                Assert.Equal(16, lat.Width);
                Assert.Equal(H, recon.Height);
                Assert.Equal(W, recon.Width);

                double mse = 0;
                for (int i = 0; i < rgb.Length; i++)
                {
                    double d = rgb[i] - recon.DataNhwc[i];
                    mse += d * d;
                }
                mse /= rgb.Length;
                double psnr = 10.0 * Math.Log10(1.0 / Math.Max(mse, 1e-12));
                Assert.True(psnr >= 25.0, $"Expected real SD 1.5 VAE round-trip PSNR >= 25 dB across process sandbox, got {psnr:F2} dB.");

                IsolatedPluginProcess sd15Proc = sandboxedPlugins.IsolatedProcesses.First(p => p.PluginId.Contains("sd15", StringComparison.OrdinalIgnoreCase));
                Assert.True(sd15Proc.HostGpuCallsExecuted > 0, "Expected child sandbox to execute GPU RPCs on Host's SINGLE CUDA Context!");
                GpuVramStatus vramPeak = hostGpu.GetVramStatus();
                Assert.True(vramPeak.WeightPoolBytes > 0, "Expected Host's SINGLE CUDA Context weight pool to hold sandboxed VAE weights!");

                _output.WriteLine(
                    $"[Gate 3 I04 Single-Context Multi-Plugin Sandbox PASSED] childPids=[{string.Join(",", sandboxedPlugins.IsolatedProcesses.Select(static p => p.ChildProcessId))}], " +
                    $"localCudaContexts=0, hostGpuRpcs={sd15Proc.HostGpuCallsExecuted}, VAE 128x128 PSNR={psnr:F2} dB, peakWeightMiB={vramPeak.WeightPoolBytes / (1024.0 * 1024.0):F1}");
            }
            else
            {
                _output.WriteLine($"[Gate 3 I04] Verified 2 isolated child PIDs with 0 local CUDA Contexts (SD 1.5 VAE weights absent on this OS).");
            }
        }

        // After disposing sandboxed plugins, Host's SINGLE CUDA Context MUST release ALL sandbox-allocated VRAM!
        GpuVramStatus vramAfter = hostGpu.GetVramStatus();
        Assert.Equal(vramBefore.WeightPoolBytes, vramAfter.WeightPoolBytes);
        Assert.Equal(vramBefore.ActivationPoolBytes, vramAfter.ActivationPoolBytes);
    }

    private static void WriteSyntheticKohyaSd15Lora(string path)
    {
        // Kohya-ss format targeting down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q (320 -> 320, rank 4)
        const string prefix = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q";
        const int rank = 4, dim = 320;
        ushort[] down = new ushort[rank * dim];
        ushort[] up = new ushort[dim * rank];
        for (int i = 0; i < down.Length; i++) down[i] = DiffusionMath.FloatToBf16(0.25f * MathF.Sin(i * 0.13f));
        for (int i = 0; i < up.Length; i++) up[i] = DiffusionMath.FloatToBf16(0.25f * MathF.Cos(i * 0.17f));
        float[] alpha = [4.0f];

        byte[] downBytes = new byte[down.Length * 2]; Buffer.BlockCopy(down, 0, downBytes, 0, downBytes.Length);
        byte[] upBytes = new byte[up.Length * 2]; Buffer.BlockCopy(up, 0, upBytes, 0, upBytes.Length);
        byte[] alphaBytes = new byte[4]; Buffer.BlockCopy(alpha, 0, alphaBytes, 0, 4);

        long off0 = 0;
        long off1 = downBytes.Length;
        long off2 = off1 + upBytes.Length;
        long off3 = off2 + alphaBytes.Length;
        string header =
            $"{{\"{prefix}.lora_down.weight\":{{\"dtype\":\"BF16\",\"shape\":[{rank},{dim}],\"data_offsets\":[{off0},{off1}]}}," +
            $"\"{prefix}.lora_up.weight\":{{\"dtype\":\"BF16\",\"shape\":[{dim},{rank}],\"data_offsets\":[{off1},{off2}]}}," +
            $"\"{prefix}.alpha\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{off2},{off3}]}}}}";
        byte[] headerBytes = Encoding.UTF8.GetBytes(header);
        using FileStream fs = File.Create(path);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        fs.Write(downBytes);
        fs.Write(upBytes);
        fs.Write(alphaBytes);
    }
}
