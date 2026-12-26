using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using MxEngine.Formats;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Platform;
using MxEngine.Plugins;
using MxEngine.Plugins.Sd15Vae;
using MxEngine.Plugins.ZImage;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Hard acceptance gate tests for <c>mxengine_audit_and_acceptance_gates_f6f11c9.md</c> (P0-1, P0-3, C-4).
/// Runs 100% on CPU (included in <c>Category!=Gpu</c> CI gate) using strict resource-counting mocks and real OS filesystem symlinks/junctions.
/// </summary>
public sealed class AuditF6f11c9GatesTests
{
    [Fact]
    public void P0_1_C4_WorkerDefaultOptions_AreFailClosed_WithIsolationHashCheckAndAssetWhitelist()
    {
        // Zero CLI arguments -> MUST enable isolation, integrity hash verification, and fail-closed asset whitelist!
        PluginLoadOptions defaultOpts = MxEngine.Worker.Program.BuildPluginLoadOptions([]);
        Assert.True(defaultOpts.IsolatePluginsOutOfProcess, "C-4 violation: default Worker must isolate plugins out-of-process.");
        Assert.True(defaultOpts.RequireIntegrityHash, "C-4 violation: default Worker must require plugin integrity hashes.");
        Assert.NotNull(defaultOpts.SandboxQuota);
        Assert.True(defaultOpts.SandboxQuota!.EnforceAssetRootWhitelist, "P0-1 violation: default Worker must enforce AllowedAssetRoots whitelist.");
        Assert.True(defaultOpts.SandboxQuota.AllowedAssetRoots is null || defaultOpts.SandboxQuota.AllowedAssetRoots.Count == 0);

        // Using default fail-closed quota on HostGpuRpcDispatcher MUST throw UnauthorizedAccessException on arbitrary host paths!
        using var mockGpu = new StrictCountingMockGpuComputeService(deviceCount: 1);
        var dispatcherType = typeof(IsolatedPluginProcess).Assembly.GetType("MxEngine.Plugins.HostGpuRpcDispatcher", throwOnError: true)!;
        using var dispatcher = (IDisposable)Activator.CreateInstance(dispatcherType, mockGpu, "default.plugin", defaultOpts.SandboxQuota)!;
        var dispatchMethod = dispatcherType.GetMethod("Dispatch")!;
        var remoteGpu = new RemoteHostGpuComputeService(req => (JsonObject)dispatchMethod.Invoke(dispatcher, [req])!);

        string hostSensitive = PlatformServices.IsWindows
            ? @"C:\Windows\System32\drivers\etc\hosts"
            : "/etc/passwd";
        Assert.Throws<UnauthorizedAccessException>(() => remoteGpu.LoadSafeTensors(hostSensitive));
        Assert.Throws<UnauthorizedAccessException>(() => remoteGpu.LoadLoraPatch("../../secret.safetensors", 1.0f));
        Assert.Throws<UnauthorizedAccessException>(() => remoteGpu.LoadTokenizer(hostSensitive));

        // Passing --models-dir and --plugins-dir locks AllowedAssetRoots strictly to those directories
        string tempModels = Path.Combine(Path.GetTempPath(), $"mx_p01_models_{Guid.NewGuid():N}");
        string tempPlugins = Path.Combine(Path.GetTempPath(), $"mx_p01_plugins_{Guid.NewGuid():N}");
        PluginLoadOptions scopedOpts = MxEngine.Worker.Program.BuildPluginLoadOptions(["--models-dir", tempModels, "--plugins-dir", tempPlugins]);
        Assert.True(scopedOpts.SandboxQuota!.EnforceAssetRootWhitelist);
        Assert.Contains(Path.GetFullPath(tempModels), scopedOpts.SandboxQuota.AllowedAssetRoots!);
        Assert.Contains(Path.GetFullPath(tempPlugins), scopedOpts.SandboxQuota.AllowedAssetRoots!);

        // Explicit --dev-unsafe downgrades production posture
        PluginLoadOptions devOpts = MxEngine.Worker.Program.BuildPluginLoadOptions(["--dev-unsafe"]);
        Assert.False(devOpts.IsolatePluginsOutOfProcess);
        Assert.False(devOpts.RequireIntegrityHash);
        Assert.False(devOpts.SandboxQuota!.EnforceAssetRootWhitelist);
    }

    [Fact]
    public void P0_1_CreateHardened_ThrowsArgumentException_WhenAllowedAssetRootsEmptyWithoutZeroFileAccess()
    {
        var keys = new Dictionary<string, string>(StringComparer.Ordinal) { ["k1"] = "ed25519:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=" };

        // Null quota -> ArgumentException
        Assert.Throws<ArgumentException>(() => PluginLoadOptions.CreateHardened(keys, null!));
        Assert.Throws<ArgumentException>(() => PluginLoadOptions.DefaultProduction(keys, sandboxQuota: null));

        // Empty AllowedAssetRoots without AllowZeroFileAccess=true -> ArgumentException
        var emptyNoFlag = new SandboxResourceQuota(AllowedAssetRoots: [], EnforceAssetRootWhitelist: true, AllowZeroFileAccess: false);
        Assert.Throws<ArgumentException>(() => PluginLoadOptions.CreateHardened(keys, emptyNoFlag));

        // Whitelist explicitly disabled -> ArgumentException
        var disabledWhitelist = new SandboxResourceQuota(AllowedAssetRoots: [Path.GetTempPath()], EnforceAssetRootWhitelist: false);
        Assert.Throws<ArgumentException>(() => PluginLoadOptions.CreateHardened(keys, disabledWhitelist));

        // Explicit AllowZeroFileAccess=true -> succeeds AND still blocks all filesystem access!
        var zeroFileQuota = new SandboxResourceQuota(AllowedAssetRoots: [], EnforceAssetRootWhitelist: true, AllowZeroFileAccess: true);
        PluginLoadOptions hardenedZero = PluginLoadOptions.CreateHardened(keys, zeroFileQuota);
        Assert.True(hardenedZero.IsolatePluginsOutOfProcess);
        Assert.True(hardenedZero.RequireSignedPlugins);
        Assert.True(hardenedZero.SandboxQuota!.EnforceAssetRootWhitelist);

        // Explicit non-empty AllowedAssetRoots -> succeeds
        var validQuota = new SandboxResourceQuota(AllowedAssetRoots: [Path.GetTempPath()], EnforceAssetRootWhitelist: true);
        PluginLoadOptions hardenedValid = PluginLoadOptions.CreateHardened(keys, validQuota);
        Assert.NotNull(hardenedValid.SandboxQuota);
    }

    [Fact]
    public void P0_1_ParentDirectorySymlinkOrJunctionEscape_IsBlockedWithUnauthorizedAccessException()
    {
        string baseDir = Path.Combine(Path.GetTempPath(), $"mx_p01_link_{Guid.NewGuid():N}");
        string allowedDir = Path.Combine(baseDir, "allowed");
        string outsideDir = Path.Combine(baseDir, "outside");
        Directory.CreateDirectory(allowedDir);
        Directory.CreateDirectory(outsideDir);

        string outsideFile = Path.Combine(outsideDir, "a.safetensors");
        WriteTinySafeTensors(outsideFile);
        string linkDir = Path.Combine(allowedDir, "sublink");

        try
        {
            CreateDirectoryLinkOrJunction(linkDir, outsideDir);

            // Verify ResolveRealPath resolves BOTH existing leaf and non-existent leaf through parent link!
            string attackExisting = Path.Combine(linkDir, "a.safetensors");
            string resolvedExisting = PlatformServices.ResolveRealPath(attackExisting);
            string canonicalOutside = PlatformServices.ResolveRealPath(outsideFile);
            Assert.Equal(canonicalOutside, resolvedExisting, PlatformServices.IsWindows ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

            string attackMissing = Path.Combine(linkDir, "nonexistent.safetensors");
            string resolvedMissing = PlatformServices.ResolveRealPath(attackMissing);
            string canonicalOutsideDir = PlatformServices.ResolveRealPath(outsideDir);
            Assert.StartsWith(canonicalOutsideDir, resolvedMissing, PlatformServices.PathComparison);

            // Enforce via HostGpuRpcDispatcher + RemoteHostGpuComputeService -> MUST throw UnauthorizedAccessException!
            using var mockGpu = new StrictCountingMockGpuComputeService(deviceCount: 1);
            var quota = new SandboxResourceQuota(AllowedAssetRoots: [allowedDir], EnforceAssetRootWhitelist: true);
            var dispatcherType = typeof(IsolatedPluginProcess).Assembly.GetType("MxEngine.Plugins.HostGpuRpcDispatcher", throwOnError: true)!;
            using var dispatcher = (IDisposable)Activator.CreateInstance(dispatcherType, mockGpu, "symlink.attacker", quota)!;
            var dispatchMethod = dispatcherType.GetMethod("Dispatch")!;
            var remoteGpu = new RemoteHostGpuComputeService(req => (JsonObject)dispatchMethod.Invoke(dispatcher, [req])!);

            var ex1 = Assert.Throws<UnauthorizedAccessException>(() => remoteGpu.LoadSafeTensors(attackExisting));
            Assert.Contains("Path traversal blocked", ex1.Message, StringComparison.Ordinal);

            var ex2 = Assert.Throws<UnauthorizedAccessException>(() => remoteGpu.LoadSafeTensors(attackMissing));
            Assert.Contains("Path traversal blocked", ex2.Message, StringComparison.Ordinal);

            // Legitimate file directly inside allowedDir MUST still succeed!
            string legitFile = Path.Combine(allowedDir, "legit.safetensors");
            WriteTinySafeTensors(legitFile);
            using IGpuWeightStore okStore = remoteGpu.LoadSafeTensors(legitFile);
            Assert.NotEmpty(okStore.TensorNames);
        }
        finally
        {
            try { if (Directory.Exists(linkDir)) Directory.Delete(linkDir, recursive: false); } catch { }
            try { Directory.Delete(baseDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void P0_1_MaxPluginVramGbFlag_EnforcesQuotaAndLeavesZeroTrackedResidueAfterException()
    {
        PluginLoadOptions opts = MxEngine.Worker.Program.BuildPluginLoadOptions(["--max-plugin-vram-gb", "1"]);
        Assert.NotNull(opts.SandboxQuota);
        Assert.Equal(1UL * 1024 * 1024 * 1024, opts.SandboxQuota!.MaxVramBytes);

        using var mockGpu = new StrictCountingMockGpuComputeService(deviceCount: 1);
        var dispatcherType = typeof(IsolatedPluginProcess).Assembly.GetType("MxEngine.Plugins.HostGpuRpcDispatcher", throwOnError: true)!;
        using var dispatcher = (IDisposable)Activator.CreateInstance(dispatcherType, mockGpu, "quota.plugin", opts.SandboxQuota)!;
        var dispatchMethod = dispatcherType.GetMethod("Dispatch")!;
        var trackedProp = dispatcherType.GetProperty("TrackedVramBytes")!;
        var remoteGpu = new RemoteHostGpuComputeService(req => (JsonObject)dispatchMethod.Invoke(dispatcher, [req])!);

        // Direct allocation exceeding 1 GiB -> ResourceExhausted, TrackedVramBytes == 0!
        var ex = Assert.Throws<InvalidOperationException>(() =>
            remoteGpu.Alloc(GpuMemoryPool.Activation, 1025UL * 1024 * 1024));
        Assert.Contains("ResourceExhausted", ex.Message, StringComparison.Ordinal);
        Assert.Equal(0UL, (ulong)trackedProp.GetValue(dispatcher)!);

        // Partial allocation + overflow -> ResourceExhausted, then disposing first buffer returns TrackedVramBytes to 0!
        using (IGpuBuffer first = remoteGpu.Alloc(GpuMemoryPool.Activation, 600UL * 1024 * 1024))
        {
            Assert.Equal(600UL * 1024 * 1024, (ulong)trackedProp.GetValue(dispatcher)!);
            var ex2 = Assert.Throws<InvalidOperationException>(() =>
                remoteGpu.Alloc(GpuMemoryPool.Activation, 500UL * 1024 * 1024));
            Assert.Contains("ResourceExhausted", ex2.Message, StringComparison.Ordinal);
            Assert.Equal(600UL * 1024 * 1024, (ulong)trackedProp.GetValue(dispatcher)!);
        }
        Assert.Equal(0UL, (ulong)trackedProp.GetValue(dispatcher)!);
    }

    [Fact]
    public void P0_3_DualGpuCfg_ZImage_20ConsecutiveSamples_ZeroContextLeak_SingleStreamConsistency_ZeroActiveHandlesAfterDispose()
    {
        using var primaryGpu = new StrictCountingMockGpuComputeService(deviceCount: 2);
        var fmt = new LatentFormatInfo("z_image_flux1_ae", 16, 8, false, 0.3611f, 0.1159f);
        var initLat = new LatentPayload(fmt, 1, 4, 4, new float[16 * 4 * 4]);
        var pos = new ConditioningPayload(32, ZImagePluginDitHandle.CapFeatDim, new ushort[32 * ZImagePluginDitHandle.CapFeatDim], new byte[32]);
        var neg = new ConditioningPayload(32, ZImagePluginDitHandle.CapFeatDim, new ushort[32 * ZImagePluginDitHandle.CapFeatDim], new byte[32]);
        var opts = new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 3.0f, Denoise: 1.0f);

        using (var dit = new ZImagePluginDitHandle(primaryGpu, "fake_zimage_dit.safetensors"))
        {
            for (int i = 0; i < 20; i++)
            {
                LatentPayload outLat = dit.Sample(dit, pos, neg, initLat, seed: 100 + i, steps: 2, cfgScale: 3.5f, opts, CancellationToken.None);
                Assert.True(dit.LastSampleUsedMultiGpuCfg);
                Assert.Equal(initLat.Data.Length, outLat.Data.Length);
            }

            // Hard gate P0-3: CreateForDevice called EXACTLY ONCE across 20 consecutive Sample() calls!
            Assert.Equal(1, primaryGpu.CreateForDeviceCallCount);
            Assert.Equal(1, primaryGpu.CreateCommGroupCallCount);
            // Pooled events created ONCE (6 slots on primary+peer), ZERO per-step event churn across 20 * 2 = 40 steps!
            Assert.Equal(6, primaryGpu.TotalEventsCreatedIncludingPeers);
            Assert.Equal(0, primaryGpu.CrossContextStreamViolations);
        }

        // After Dispose(): ALL peer contexts, comm groups, and event handles strictly 0!
        Assert.Equal(0, primaryGpu.ActivePeerContexts);
        Assert.Equal(0, primaryGpu.ActiveCommGroups);
        Assert.Equal(0, primaryGpu.ActiveEventsIncludingPeers);
    }

    [Fact]
    public void P0_3_DualGpuCfg_Sd15UNet_20ConsecutiveSamples_ZeroContextLeak_SingleStreamConsistency_ZeroActiveHandlesAfterDispose()
    {
        using var primaryGpu = new StrictCountingMockGpuComputeService(deviceCount: 2, sd15Mode: true);
        var fmt = new LatentFormatInfo("sd15_autoencoder_kl", 4, 8, false, 0.18215f, 0.0f);
        var initLat = new LatentPayload(fmt, 1, 8, 8, new float[4 * 8 * 8]);
        var pos = new ConditioningPayload(8, 768, new ushort[8 * 768], new byte[8]);
        var neg = new ConditioningPayload(8, 768, new ushort[8 * 768], new byte[8]);
        var opts = new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 1.0f, Denoise: 1.0f);

        using (var unet = new Sd15UNet2DHandle(primaryGpu, "fake_sd15_unet.safetensors"))
        {
            for (int i = 0; i < 20; i++)
            {
                LatentPayload outLat = unet.Sample(unet, pos, neg, initLat, seed: 200 + i, steps: 2, cfgScale: 7.5f, opts, CancellationToken.None);
                Assert.True(unet.LastSampleUsedMultiGpuCfg);
                Assert.Equal(initLat.Data.Length, outLat.Data.Length);
            }

            Assert.Equal(1, primaryGpu.CreateForDeviceCallCount);
            Assert.Equal(1, primaryGpu.CreateCommGroupCallCount);
            Assert.Equal(2, primaryGpu.TotalEventsCreatedIncludingPeers);
            Assert.Equal(0, primaryGpu.CrossContextStreamViolations);
        }

        Assert.Equal(0, primaryGpu.ActivePeerContexts);
        Assert.Equal(0, primaryGpu.ActiveCommGroups);
        Assert.Equal(0, primaryGpu.ActiveEventsIncludingPeers);
    }

    [Fact]
    public void P0_2_ExportedGoldenGraphs_HaveValidSchemaAndStaticLivenessAliasing()
    {
        string root = FindRepoRoot();
        foreach (string sub in new[] { "dit", "diffusers_unet" })
        {
            string graphPath = Path.Combine(root, "tests", "golden", "mxgraph_parity", sub, "model.mxgraph.json");
            Assert.True(File.Exists(graphPath), $"Missing golden graph: {graphPath}");
            string json = File.ReadAllText(graphPath);
            MxGraphDocument doc = MxGraphDocument.Parse(json);
            Assert.Equal(MxGraphDocument.CurrentSchemaVersion, doc.SchemaVersion);
            Assert.True(doc.Ops.Count >= 20, $"Expected real multi-layer op graph for {sub}, got {doc.Ops.Count}.");
            Assert.True(doc.Buffers.Any(b => !string.IsNullOrWhiteSpace(b.AliasOf)),
                $"Expected Pass 2 static liveness buffer aliasing (alias_of) in {sub}.");
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void P0_2_ExportedDiffusersDiT_MxGraph_MatchesPyTorchGoldenOnGpu()
    {
        VerifyGoldenMxGraphParityOnGpu(
            Path.Combine(FindRepoRoot(), "tests", "golden", "mxgraph_parity", "dit"),
            minCosine: 0.999,
            maxAbsDiffLimit: 1e-2);
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void P0_2_ExportedDiffusersUNet2DConditionModel_MxGraph_MatchesPyTorchGoldenOnGpu()
    {
        VerifyGoldenMxGraphParityOnGpu(
            Path.Combine(FindRepoRoot(), "tests", "golden", "mxgraph_parity", "diffusers_unet"),
            minCosine: 0.999,
            maxAbsDiffLimit: 1e-2);
    }

    [Fact]
    public void C5_EncryptWeightsCli_PackagesValidMxencContainer_AndRejectsInvalidKeys()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_c5_cli_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            string srcPath = Path.Combine(tmp, "tiny.safetensors");
            string dstPath = Path.Combine(tmp, "tiny.mxenc");
            WriteTinySafeTensors(srcPath);

            byte[] key32 = RandomNumberGenerator.GetBytes(32);
            string keyHex = Convert.ToHexString(key32);

            // Invalid key length must return non-zero exit code
            Assert.NotEqual(0, MxEngine.Worker.Program.RunEncryptWeightsCli(
                ["--encrypt-weights", srcPath, dstPath, "--key-hex", "DEADBEEF"]));

            // Valid 32-byte key must package MXENC001 container cleanly
            Assert.Equal(0, MxEngine.Worker.Program.RunEncryptWeightsCli(
                ["--encrypt-weights", srcPath, dstPath, "--key-hex", keyHex]));
            Assert.True(EncryptedWeightContainer.IsEncryptedContainer(dstPath));

            EncryptedWeightHeader hdr = EncryptedWeightContainer.ReadHeader(dstPath);
            Assert.Equal(1, hdr.ContainerVersion);
            Assert.Equal("aes-256-gcm", hdr.Algorithm);
            Assert.Single(hdr.Tensors);
            Assert.Equal("w", hdr.Tensors[0].Name);

            // CheckpointProbeFactory must inspect .mxenc tensor names without decrypting payloads
            CheckpointProbe probe = CheckpointProbeFactory.Create(dstPath);
            Assert.True(probe.HasTensor("w"));
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void C5_EncryptedMxencWeights_PluginE2E_ValidKeyProducesOutput_WrongKeyAndTamperedCiphertextRejectedOnGpu()
    {
        string repoRoot = FindRepoRoot();
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_c5_e2e_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            byte[] validKey = RandomNumberGenerator.GetBytes(32);
            byte[] wrongKey = RandomNumberGenerator.GetBytes(32);
            wrongKey[0] ^= 0xFF;
            string validKeyHex = Convert.ToHexString(validKey);
            string wrongKeyHex = Convert.ToHexString(wrongKey);

            using MxContextHandle ctx = CreateGpuContext();
            var gpu = new CudaGpuComputeService(ctx);

            // 1. Always-available Diffusers UNet .mxenc E2E via CLI packager -> GPU AEAD VRAM decrypt -> MxGraph parity
            string unetDir = Path.Combine(repoRoot, "tests", "golden", "mxgraph_parity", "diffusers_unet");
            string unetSrc = Path.Combine(unetDir, "model.safetensors");
            string unetEnc = Path.Combine(tmp, "diffusers_unet.mxenc");
            Assert.Equal(0, MxEngine.Worker.Program.RunEncryptWeightsCli(
                ["--encrypt-weights", unetSrc, unetEnc, "--key-hex", validKeyHex]));

            MxGraphDocument doc = MxGraphDocument.Parse(File.ReadAllText(Path.Combine(unetDir, "model.mxgraph.json")));
            using (IGpuWeightStore encWeights = gpu.LoadEncryptedSafeTensors(unetEnc, validKey))
            using (IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, weights: encWeights, enableCudaGraph: true))
            {
                JsonNode meta = JsonNode.Parse(File.ReadAllText(Path.Combine(unetDir, "parity_meta.json")))!;
                foreach (JsonNode? inp in meta["inputs"]!.AsArray())
                {
                    gpu.CopyH2D<byte>(compiled.GetBuffer(inp!["name"]!.GetValue<string>()), File.ReadAllBytes(Path.Combine(unetDir, inp["file"]!.GetValue<string>())));
                }
                compiled.Run();
                gpu.Sync();
                JsonNode outMeta = meta["output"]!;
                byte[] expectedBytes = File.ReadAllBytes(Path.Combine(unetDir, outMeta["file"]!.GetValue<string>()));
                byte[] actualBytes = new byte[expectedBytes.Length];
                gpu.CopyD2H<byte>(actualBytes, compiled.GetBuffer(outMeta["name"]!.GetValue<string>()));
                float[] expected = DecodeFloats(expectedBytes, outMeta["dtype"]!.GetValue<string>());
                float[] actual = DecodeFloats(actualBytes, outMeta["dtype"]!.GetValue<string>());
                double dot = 0, ne = 0, na = 0;
                for (int i = 0; i < expected.Length; i++) { dot += expected[i] * actual[i]; ne += expected[i] * expected[i]; na += actual[i] * actual[i]; }
                Assert.True(dot / (Math.Sqrt(ne) * Math.Sqrt(na) + 1e-12) >= 0.9999);
            }

            // Wrong 32-byte key MUST fail AEAD tag authentication and reject loading!
            Assert.ThrowsAny<Exception>(() => gpu.LoadEncryptedSafeTensors(unetEnc, wrongKey));

            // Tampering with 1 byte of ciphertext MUST fail AEAD tag authentication and reject loading!
            string tamperedEnc = Path.Combine(tmp, "diffusers_unet_tampered.mxenc");
            byte[] encBytes = File.ReadAllBytes(unetEnc);
            encBytes[^17] ^= 0x01;
            File.WriteAllBytes(tamperedEnc, encBytes);
            Assert.ThrowsAny<Exception>(() => gpu.LoadEncryptedSafeTensors(tamperedEnc, validKey));

            // 2. Real Official Plugin (plugins/sd15-vae Sd15VaeLoaderNode + Sd15AutoencoderKlHandle) .mxenc E2E -> valid PNG!
            string realSd15Vae = @"C:\AI_Models\MuseTalk\sd-vae\diffusion_pytorch_model.safetensors";
            if (File.Exists(realSd15Vae))
            {
                string vaeEnc = Path.Combine(tmp, "sd15_vae.mxenc");
                Assert.Equal(0, MxEngine.Worker.Program.RunEncryptWeightsCli(
                    ["--encrypt-weights", realSd15Vae, vaeEnc, "--key-hex", validKeyHex]));

                // Load via official plugin node with valid key -> decode latent -> save real PNG!
                var loaderNode = new Sd15VaeLoaderNode();
                var services = new Dictionary<Type, object> { [typeof(IGpuComputeService)] = gpu };
                var nodeOut = loaderNode.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["vae_path"] = vaeEnc, ["encryption_key_hex"] = validKeyHex },
                    services));
                using var vaeHandle = Assert.IsType<Sd15AutoencoderKlHandle>(nodeOut["vae"]);

                var lat = new LatentPayload(new LatentFormatInfo("sd15_autoencoder_kl", 4, 8, false, 0.18215f, 0f), 1, 8, 8, new float[4 * 8 * 8]);
                for (int i = 0; i < lat.Data.Length; i++) lat.Data[i] = MathF.Sin(i * 0.17f) * 0.6f;

                ImagePayload imgFromEnc = vaeHandle.Decode(lat);
                Assert.Equal(64, imgFromEnc.Height);
                Assert.Equal(64, imgFromEnc.Width);
                Assert.All(imgFromEnc.DataNhwc, v => Assert.True(float.IsFinite(v) && v >= 0f && v <= 1f));

                string pngPath = Path.Combine(tmp, "sd15_from_mxenc.png");
                SaveImageNode.WritePng(imgFromEnc, pngPath);
                Assert.True(new FileInfo(pngPath).Length > 512, "Expected valid non-empty PNG decoded from .mxenc weights.");

                // Compare bit-for-bit against plaintext .safetensors decode!
                using var plainVae = new Sd15AutoencoderKlHandle(gpu, realSd15Vae);
                ImagePayload imgFromPlain = plainVae.Decode(lat);
                float maxDiff = 0f;
                for (int i = 0; i < imgFromPlain.DataNhwc.Length; i++)
                    maxDiff = MathF.Max(maxDiff, MathF.Abs(imgFromPlain.DataNhwc[i] - imgFromEnc.DataNhwc[i]));
                Assert.True(maxDiff < 1e-4f, $"Encrypted .mxenc VAE decode differed from plaintext: maxDiff={maxDiff:E3}");

                // Wrong key via plugin node MUST fail AEAD verification on Decode!
                var badNodeOut = loaderNode.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["vae_path"] = vaeEnc, ["encryption_key_hex"] = wrongKeyHex },
                    services));
                using var badVae = Assert.IsType<Sd15AutoencoderKlHandle>(badNodeOut["vae"]);
                Assert.ThrowsAny<Exception>(() => badVae.Decode(lat));

                // 1-bit tampered .mxenc ciphertext via plugin node MUST fail AEAD verification!
                string tamperedVae = Path.Combine(tmp, "sd15_vae_tampered.mxenc");
                byte[] vaeBytes = File.ReadAllBytes(vaeEnc);
                vaeBytes[^25] ^= 0x80;
                File.WriteAllBytes(tamperedVae, vaeBytes);
                using var tamperedHandle = new Sd15AutoencoderKlHandle(gpu, tamperedVae, validKey);
                Assert.ThrowsAny<Exception>(() => tamperedHandle.Decode(lat));
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void C3_GoldenExternalModel_SdxlPlugin_T2I_Plus_Lora_ZeroCoreDiff_OnGpu()
    {
        // Audit C-3: Load brand-new external SDXL plugin dynamically via PluginHost (ZERO compile-time refs, ZERO src/ or native/ changes!)
        // Execute full Text -> Dual CLIP (2048d + 1280d ADM pooled) -> SDXL UNet2D + Kohya LoRA bypass -> SDXL VAE -> valid PNG on RTX 4090!
        string repoRoot = FindRepoRoot();
        string sdxlDir = Path.Combine(repoRoot, "plugins", "sdxl");
        Assert.True(File.Exists(Path.Combine(sdxlDir, "bin", "Release", "net8.0", "MxEngine.Plugins.Sdxl.dll")),
            "Build plugins/sdxl in Release before running C-3 acceptance test.");
        Assert.True(File.ReadAllLines(Path.Combine(sdxlDir, "SdxlUNet2DPlugin.cs")).Length <= 200,
            "SDXL UNet plugin C# orchestration must stay <= 200 LOC (P0-2).");

        string tmp = Path.Combine(Path.GetTempPath(), $"mx_c3_sdxl_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            string clipPath = Path.Combine(tmp, "sdxl_dual_clip.safetensors");
            string unetPath = Path.Combine(tmp, "sdxl_base_unet.safetensors");
            string loraPath = Path.Combine(tmp, "sdxl_style_lora.safetensors");
            string vaePath = Path.Combine(tmp, "sdxl_vae.safetensors");
            string outPng = Path.Combine(tmp, "sdxl_e2e_output.png");

            WriteSdxlDualClipSafeTensors(clipPath);
            WriteSdxlClipTokenizerFixture(Path.Combine(tmp, "tokenizer"));
            WriteSdxlUnetSafeTensors(unetPath, c0: 32, d1: 1, d2: 2);
            WriteSdxlLoraSafeTensors(loraPath, c1: 64, rank: 4);
            WriteSdxlVaeSafeTensors(vaePath);

            using PluginHost host = PluginHost.LoadFromDirectories([sdxlDir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            Assert.Equal("com.mxengine.sdxl", plugin.Manifest.Id);

            // Register all 3 external SDXL providers (Diffusion + Dual CLIP + VAE) into a clean ModelFamilyRegistry
            var reg = new ModelFamilyRegistry();
            reg.RegisterRange(plugin.ModelFamilyProviders);

            using MxContextHandle ctx = CreateGpuContext();
            var gpu = new CudaGpuComputeService(ctx);

            // 1. Auto-detect & run SDXL Dual CLIP (2048d + 1280d pooled ADM embeds)
            CheckpointProbe clipProbe = CheckpointProbeFactory.Create(clipPath);
            ITextEncoderFamilyProvider? clipProv = reg.DetectTextEncoder(clipProbe);
            Assert.NotNull(clipProv);
            Assert.Equal("sdxl_dual_clip_plugin", clipProv!.FamilyId);
            ITextEncoderHandle clip = clipProv.CreateHandle(new ModelFamilyLoadContext(clipPath, clipProbe, gpu));

            // 2. Auto-detect & run SDXL UNet2D (ADM add_embedding + 2048d CrossAttn + LoRA bypass)
            CheckpointProbe unetProbe = CheckpointProbeFactory.Create(unetPath);
            IDiffusionModelFamilyProvider? unetProv = reg.DetectDiffusionModel(unetProbe);
            Assert.NotNull(unetProv);
            Assert.Equal("sdxl_unet2d_plugin", unetProv!.FamilyId);
            IModelHandle unet = unetProv.CreateHandle(new ModelFamilyLoadContext(unetPath, unetProbe, gpu));

            // 3. Auto-detect & run SDXL AutoencoderKL (scale=0.13025)
            CheckpointProbe vaeProbe = CheckpointProbeFactory.Create(vaePath);
            IVaeFamilyProvider? vaeProv = reg.DetectVae(vaeProbe);
            Assert.NotNull(vaeProv);
            Assert.Equal("sdxl_vae_plugin", vaeProv!.FamilyId);
            IVaeHandle vae = vaeProv.CreateHandle(new ModelFamilyLoadContext(vaePath, vaeProbe, gpu));

            using (clip as IDisposable)
            using (unet as IDisposable)
            using (vae as IDisposable)
            {
                ConditioningPayload pos = clip.Encode("cinematic cyberpunk cityscape at sunset, neon reflections");
                ConditioningPayload neg = clip.Encode("blurry low quality");
                Assert.Equal(2048, pos.HiddenDim);
                Assert.NotNull(pos.Metadata);
                float[] pooled = Assert.IsType<float[]>(pos.Metadata!["pooled_embeds"]);
                Assert.Equal(1280, pooled.Length);
                Assert.Equal("dual_clip_transformer", Assert.IsType<string>(pos.Metadata!["encoder_mode"]));
                Assert.Equal(1, Assert.IsType<int>(pos.Metadata!["clip_l_layers"]));
                Assert.Equal(1, Assert.IsType<int>(pos.Metadata!["clip_g_layers"]));
                float[] negPooled = Assert.IsType<float[]>(neg.Metadata!["pooled_embeds"]);
                Assert.False(pooled.SequenceEqual(negPooled), "Dual CLIP pooled EOS embeddings must depend on the prompt.");
                Assert.Contains(pos.HiddenStatesBf16, v => v != 0);
                Assert.Contains(neg.HiddenStatesBf16, v => v != 0);
                int[] posTokenIds = Assert.IsType<int[]>(pos.Metadata!["token_ids"]);
                Assert.Equal(77, posTokenIds.Length);
                Assert.Equal(1, posTokenIds[0]);
                Assert.Equal(2, posTokenIds[^1]);
                Assert.Contains("clip_bpe", Assert.IsType<string>(pos.Metadata!["tokenizer_id"]), StringComparison.Ordinal);
                int[] negTokenIds = Assert.IsType<int[]>(neg.Metadata!["token_ids"]);
                Assert.Equal(77, negTokenIds.Length);
                Assert.False(posTokenIds.SequenceEqual(negTokenIds));

                // Create 128x128 SDXL empty latent (16x16x4) via plugin node
                NodeBase emptyLatNode = plugin.NodeFactories["sdxl.empty_latent"]();
                var initLat = Assert.IsType<LatentPayload>(emptyLatNode.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["width"] = 128, ["height"] = 128, ["batch_size"] = 1 }))["latent"]);
                Assert.Equal(16, initLat.Height);
                Assert.Equal(16, initLat.Width);
                Assert.Equal(0.13025f, initLat.Format.ScaleFactor, 5);

                var sampleable = Assert.IsAssignableFrom<ISampleableModelHandle>(unet);
                var loraCapable = Assert.IsAssignableFrom<ILoraCapableModelHandle>(unet);
                var opts = new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 1.0f, Denoise: 1.0f);

                // Base SDXL T2I 2-step CFG sampling
                LatentPayload baseLatent = sampleable.Sample(unet, pos, neg, initLat, seed: 777, steps: 2, cfgScale: 5.0f, opts, CancellationToken.None);
                Assert.All(baseLatent.Data, v => Assert.True(float.IsFinite(v)));

                // Overlay Kohya SDXL LoRA and re-run with identical seed -> MUST measurably alter denoised latent!
                IModelHandle loraUnet = loraCapable.ApplyLora(loraPath, strength: 1.5f);
                var loraSampleable = Assert.IsAssignableFrom<ISampleableModelHandle>(loraUnet);
                LatentPayload loraLatent = loraSampleable.Sample(loraUnet, pos, neg, initLat, seed: 777, steps: 2, cfgScale: 5.0f, opts, CancellationToken.None);
                Assert.All(loraLatent.Data, v => Assert.True(float.IsFinite(v)));

                float maxLoraDelta = 0f;
                for (int i = 0; i < baseLatent.Data.Length; i++)
                    maxLoraDelta = MathF.Max(maxLoraDelta, MathF.Abs(baseLatent.Data[i] - loraLatent.Data[i]));
                Assert.True(maxLoraDelta > 1e-4f, $"SDXL LoRA bypass had no measurable effect: maxDelta={maxLoraDelta:E3}");

                // Decode SDXL latent to 128x128 RGB image and persist real PNG!
                ImagePayload rgb = vae.Decode(loraLatent);
                Assert.Equal(128, rgb.Height);
                Assert.Equal(128, rgb.Width);
                Assert.All(rgb.DataNhwc, v => Assert.True(float.IsFinite(v) && v >= 0f && v <= 1f));
                float rgbMin = float.PositiveInfinity, rgbMax = float.NegativeInfinity;
                foreach (float v in rgb.DataNhwc) { rgbMin = MathF.Min(rgbMin, v); rgbMax = MathF.Max(rgbMax, v); }
                Assert.True(rgbMax - rgbMin > 1e-4f, $"Full SDXL AutoencoderKL decoder output collapsed to a constant image ({rgbMin}..{rgbMax}).");

                SaveImageNode.WritePng(rgb, outPng);
                Assert.True(File.Exists(outPng) && new FileInfo(outPng).Length > 512, "Expected valid non-empty SDXL PNG.");
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void P0_1_SdxlInGraphTimeEmbedding_DependsOnTimestepAndPooledEmbeds_AndFailsFastOnMissingPooled()
    {
        // Audit P0-1: SDXL time_embedding/add_embedding MLPs + sinusoidal embedding execute INSIDE the UNet CUDA Graph.
        // Verify time_step and pooled_embeds buffers visibly drive the denoiser and that missing pooled metadata fails fast.
        string repoRoot = FindRepoRoot();
        string sdxlDir = Path.Combine(repoRoot, "plugins", "sdxl");
        Assert.True(File.Exists(Path.Combine(sdxlDir, "bin", "Release", "net8.0", "MxEngine.Plugins.Sdxl.dll")),
            "Build plugins/sdxl in Release before running P0-1 acceptance test.");

        string tmp = Path.Combine(Path.GetTempPath(), $"mx_p01_sdxl_time_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            string clipPath = Path.Combine(tmp, "sdxl_dual_clip.safetensors");
            string unetPath = Path.Combine(tmp, "sdxl_base_unet.safetensors");
            WriteSdxlDualClipSafeTensors(clipPath);
            WriteSdxlClipTokenizerFixture(Path.Combine(tmp, "tokenizer"));
            WriteSdxlUnetSafeTensors(unetPath, c0: 32, d1: 1, d2: 2);

            using PluginHost host = PluginHost.LoadFromDirectories([sdxlDir]);
            LoadedPlugin plugin = Assert.Single(host.Plugins);
            var reg = new ModelFamilyRegistry();
            reg.RegisterRange(plugin.ModelFamilyProviders);

            using MxContextHandle ctx = CreateGpuContext();
            var gpu = new CudaGpuComputeService(ctx);

            CheckpointProbe clipProbe = CheckpointProbeFactory.Create(clipPath);
            ITextEncoderFamilyProvider clipProv = reg.DetectTextEncoder(clipProbe)!;
            ITextEncoderHandle clip = clipProv.CreateHandle(new ModelFamilyLoadContext(clipPath, clipProbe, gpu));
            CheckpointProbe unetProbe = CheckpointProbeFactory.Create(unetPath);
            IDiffusionModelFamilyProvider unetProv = reg.DetectDiffusionModel(unetProbe)!;
            IModelHandle unet = unetProv.CreateHandle(new ModelFamilyLoadContext(unetPath, unetProbe, gpu));

            using (clip as IDisposable)
            using (unet as IDisposable)
            {
                ConditioningPayload pos = clip.Encode("a red fox walking through fresh snow");
                NodeBase emptyLatNode = plugin.NodeFactories["sdxl.empty_latent"]();
                var initLat = Assert.IsType<LatentPayload>(emptyLatNode.Execute(new NodeExecutionContext(
                    new Dictionary<string, object?> { ["width"] = 128, ["height"] = 128, ["batch_size"] = 1 }))["latent"]);
                var sampleable = Assert.IsAssignableFrom<ISampleableModelHandle>(unet);
                var optsFull = new SamplerOptions(SamplerNames.Euler, SchedulerNames.Simple, Shift: 1.0f, Denoise: 1.0f);
                var optsHalf = optsFull with { Denoise = 0.5f };

                LatentPayload a = sampleable.Sample(unet, pos, null, initLat, seed: 11, steps: 1, cfgScale: 1.0f, optsFull, CancellationToken.None);
                Assert.All(a.Data, v => Assert.True(float.IsFinite(v)));

                // 1. Changing only the timestep (via denoise schedule) must change the in-graph time embedding output.
                LatentPayload b = sampleable.Sample(unet, pos, null, initLat, seed: 11, steps: 1, cfgScale: 1.0f, optsHalf, CancellationToken.None);
                float maxTsDelta = 0f;
                for (int i = 0; i < a.Data.Length; i++) maxTsDelta = MathF.Max(maxTsDelta, MathF.Abs(a.Data[i] - b.Data[i]));
                Assert.True(maxTsDelta > 1e-5f, $"Graph time_step buffer appears disconnected (delta={maxTsDelta:E3}).");

                // 2. Changing only pooled_embeds (1280d ADM input) must change the denoiser output.
                float[] pooled = Assert.IsType<float[]>(pos.Metadata!["pooled_embeds"]);
                var altMeta = new Dictionary<string, object?>(pos.Metadata!, StringComparer.Ordinal) { ["pooled_embeds"] = pooled.Select(static v => -v).ToArray() };
                var posAlt = new ConditioningPayload(pos.SequenceLength, pos.HiddenDim, pos.HiddenStatesBf16, pos.AttentionMask, altMeta);
                LatentPayload c = sampleable.Sample(unet, posAlt, null, initLat, seed: 11, steps: 1, cfgScale: 1.0f, optsFull, CancellationToken.None);
                float maxPooledDelta = 0f;
                for (int i = 0; i < a.Data.Length; i++) maxPooledDelta = MathF.Max(maxPooledDelta, MathF.Abs(a.Data[i] - c.Data[i]));
                Assert.True(maxPooledDelta > 1e-5f, $"Graph pooled_embeds buffer appears disconnected (delta={maxPooledDelta:E3}).");

                // 3. C-18: missing pooled metadata must throw, never silently zero-fill.
                var missingMeta = new Dictionary<string, object?>(pos.Metadata!, StringComparer.Ordinal);
                missingMeta.Remove("pooled_embeds");
                var posMissing = new ConditioningPayload(pos.SequenceLength, pos.HiddenDim, pos.HiddenStatesBf16, pos.AttentionMask, missingMeta);
                Assert.Throws<InvalidOperationException>(() =>
                    sampleable.Sample(unet, posMissing, null, initLat, seed: 11, steps: 1, cfgScale: 1.0f, optsFull, CancellationToken.None));
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    private static void WriteMultiTensorSafeTensors(string path, Dictionary<string, (string DType, long[] Shape, byte[] Data)> tensors)
    {
        var sb = new StringBuilder();
        sb.Append('{');
        long off = 0;
        bool first = true;
        var blobs = new List<byte[]>(tensors.Count);
        foreach ((string name, (string dt, long[] sh, byte[] data)) in tensors)
        {
            if (!first) sb.Append(',');
            first = false;
            sb.Append('"').Append(name).Append("\":{\"dtype\":\"").Append(dt).Append("\",\"shape\":[")
              .Append(string.Join(',', sh)).Append("],\"data_offsets\":[").Append(off).Append(',').Append(off + data.Length).Append("]}");
            blobs.Add(data);
            off += data.Length;
        }
        sb.Append('}');
        byte[] hb = Encoding.UTF8.GetBytes(sb.ToString());
        using FileStream fs = File.Create(path);
        Span<byte> len = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(len, (ulong)hb.Length);
        fs.Write(len);
        fs.Write(hb);
        foreach (byte[] b in blobs) fs.Write(b);
    }

    private static byte[] MakeDetBytes(string dtype, long[] shape, int seed, float scale = 0.02f)
    {
        long n = 1;
        foreach (long d in shape) n *= d;
        var rng = new Random(seed);
        if (dtype == "F32")
        {
            byte[] buf = new byte[n * 4];
            for (int i = 0; i < n; i++)
                BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(i * 4, 4), (float)(rng.NextDouble() * 2.0 - 1.0) * scale);
            return buf;
        }
        byte[] bbuf = new byte[n * 2];
        for (int i = 0; i < n; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(bbuf.AsSpan(i * 2, 2), DiffusionMath.FloatToBf16((float)(rng.NextDouble() * 2.0 - 1.0) * scale));
        return bbuf;
    }

    private static void WriteSdxlDualClipSafeTensors(string path)
    {
        // Real Dual CLIP transformer layout (CLIP-L 768d + OpenCLIP-bigG 1280d) with one synthetic layer per tower
        // so the plugin runs its full declarative Transformer graph (layer count is detected from weights).
        const int vocab = 1024;
        int seed = 11;
        var t = new Dictionary<string, (string, long[], byte[])>(StringComparer.Ordinal);
        void AddBf(string k, params long[] sh) => t[k] = ("BF16", sh, MakeDetBytes("BF16", sh, seed++, 0.02f));
        void AddOnes(string k, int n) { byte[] b = new byte[n * 2]; ushort one = DiffusionMath.FloatToBf16(1f); for (int i = 0; i < n; i++) BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(i * 2, 2), one); t[k] = ("BF16", [n], b); }
        void AddTower(string p, int hidden, int mlp)
        {
            AddBf($"{p}.token_embedding.weight", vocab, hidden);
            AddBf($"{p}.position_embedding.weight", 77, hidden);
            AddOnes($"{p}.final_layer_norm.weight", hidden); AddBf($"{p}.final_layer_norm.bias", hidden);
            const string l0 = "encoder.layers.0";
            AddOnes($"{p}.{l0}.layer_norm1.weight", hidden); AddBf($"{p}.{l0}.layer_norm1.bias", hidden);
            foreach (string proj in new[] { "q_proj", "k_proj", "v_proj", "out_proj" })
            {
                AddBf($"{p}.{l0}.self_attn.{proj}.weight", hidden, hidden);
                AddBf($"{p}.{l0}.self_attn.{proj}.bias", hidden);
            }
            AddOnes($"{p}.{l0}.layer_norm2.weight", hidden); AddBf($"{p}.{l0}.layer_norm2.bias", hidden);
            AddBf($"{p}.{l0}.mlp.fc1.weight", mlp, hidden); AddBf($"{p}.{l0}.mlp.fc1.bias", mlp);
            AddBf($"{p}.{l0}.mlp.fc2.weight", hidden, mlp); AddBf($"{p}.{l0}.mlp.fc2.bias", hidden);
        }
        AddTower("clip_l", 768, 3072);
        AddTower("clip_g", 1280, 5120);
        AddBf("clip_g.text_projection.weight", 1280, 1280);
        WriteMultiTensorSafeTensors(path, t);
    }

    /// <summary>
    /// Minimal CLIP-layout tokenizer (BOS=1, EOS=2, byte-level base vocab with &lt;/w&gt; end-of-word tokens)
    /// so the external SDXL plugin exercises the real host <c>ClipBpeTokenizer</c> through <c>LoadTokenizer</c>.
    /// </summary>
    private static void WriteSdxlClipTokenizerFixture(string directory)
    {
        Directory.CreateDirectory(directory);
        var b2u = new char[256];
        var used = new bool[256];
        for (int b = '!'; b <= '~'; b++) { b2u[b] = (char)b; used[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { b2u[b] = (char)b; used[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { b2u[b] = (char)b; used[b] = true; }
        int extra = 256;
        for (int b = 0; b < 256; b++) if (!used[b]) b2u[b] = (char)extra++;

        var sb = new StringBuilder();
        sb.Append('{');
        sb.Append("\"<|startoftext|>\":1,\"<|endoftext|>\":2");
        int nextId = 10;
        for (int b = 0; b < 256; b++)
        {
            sb.Append(",\"").Append(EscapeJsonToken(b2u[b].ToString())).Append("\":").Append(nextId++);
        }
        for (int b = 0; b < 256; b++)
        {
            sb.Append(",\"").Append(EscapeJsonToken(b2u[b] + "</w>")).Append("\":").Append(nextId++);
        }
        sb.Append('}');
        File.WriteAllText(Path.Combine(directory, "vocab.json"), sb.ToString(), new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "merges.txt"), "#version: 0.2\n", new UTF8Encoding(false));
    }

    private static string EscapeJsonToken(string token)
    {
        var sb = new StringBuilder(token.Length + 4);
        foreach (char c in token)
        {
            if (c == '"' || c == '\\') sb.Append('\\').Append(c);
            else if (c < 0x20 || c > 0x7E) sb.Append("\\u").Append(((int)c).ToString("x4", System.Globalization.CultureInfo.InvariantCulture));
            else sb.Append(c);
        }
        return sb.ToString();
    }

    private static void WriteSdxlLoraSafeTensors(string path, int c1, int rank)
    {
        const string pfx = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_q";
        byte[] alpha = new byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(alpha, (float)rank);
        var t = new Dictionary<string, (string, long[], byte[])>(StringComparer.Ordinal)
        {
            [$"{pfx}.lora_down.weight"] = ("BF16", [rank, c1], MakeDetBytes("BF16", [rank, c1], 91, 0.5f)),
            [$"{pfx}.lora_up.weight"] = ("BF16", [c1, rank], MakeDetBytes("BF16", [c1, rank], 92, 0.5f)),
            [$"{pfx}.alpha"] = ("F32", [1], alpha),
        };
        WriteMultiTensorSafeTensors(path, t);
    }

    private static void WriteSdxlVaeSafeTensors(string path)
    {
        // Full SDXL AutoencoderKL decoder geometry: conv_in 4->512, 2 mid ResBlocks + 512ch MidAttn,
        // up_blocks 512/512/512/256/128 (14 ResBlocks, 3 Upsamplers), conv_norm_out 128, conv_out 128->3.
        int seed = 200;
        var t = new Dictionary<string, (string, long[], byte[])>(StringComparer.Ordinal);
        void AddW(string k, params long[] sh) => t[k] = ("BF16", sh, MakeDetBytes("BF16", sh, seed++, 0.015f));
        void AddOnes(string k, int n) { byte[] b = new byte[n * 2]; ushort one = DiffusionMath.FloatToBf16(1f); for (int i = 0; i < n; i++) BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(i * 2, 2), one); t[k] = ("BF16", [n], b); }
        void AddRes(string p, int ci, int co, bool shortcut)
        {
            AddOnes($"{p}.norm1.weight", ci); AddW($"{p}.norm1.bias", ci);
            AddW($"{p}.conv1.weight", co, ci, 3, 3); AddW($"{p}.conv1.bias", co);
            AddOnes($"{p}.norm2.weight", co); AddW($"{p}.norm2.bias", co);
            AddW($"{p}.conv2.weight", co, co, 3, 3); AddW($"{p}.conv2.bias", co);
            if (shortcut) { AddW($"{p}.conv_shortcut.weight", co, ci, 1, 1); AddW($"{p}.conv_shortcut.bias", co); }
        }
        void AddUpSample(string p, int c) { AddW($"{p}.weight", c, c, 3, 3); AddW($"{p}.bias", c); }

        AddW("post_quant_conv.weight", 4, 4, 1, 1); AddW("post_quant_conv.bias", 4);
        AddW("decoder.conv_in.weight", 512, 4, 3, 3); AddW("decoder.conv_in.bias", 512);

        AddRes("decoder.mid_block.resnets.0", 512, 512, shortcut: false);
        AddOnes("decoder.mid_block.attentions.0.group_norm.weight", 512);
        AddW("decoder.mid_block.attentions.0.group_norm.bias", 512);
        foreach (string p in new[] { "query", "key", "value", "proj_attn" })
        {
            AddW($"decoder.mid_block.attentions.0.{p}.weight", 512, 512, 1, 1);
            AddW($"decoder.mid_block.attentions.0.{p}.bias", 512);
        }
        AddRes("decoder.mid_block.resnets.1", 512, 512, shortcut: false);

        for (int i = 0; i < 3; i++) AddRes($"decoder.up_blocks.0.resnets.{i}", 512, 512, shortcut: false);
        AddUpSample("decoder.up_blocks.0.upsamplers.0.conv", 512);
        for (int i = 0; i < 3; i++) AddRes($"decoder.up_blocks.1.resnets.{i}", 512, 512, shortcut: false);
        AddUpSample("decoder.up_blocks.1.upsamplers.0.conv", 512);
        AddRes("decoder.up_blocks.2.resnets.0", 512, 256, shortcut: true);
        AddRes("decoder.up_blocks.2.resnets.1", 256, 256, shortcut: false);
        AddRes("decoder.up_blocks.2.resnets.2", 256, 256, shortcut: false);
        AddUpSample("decoder.up_blocks.2.upsamplers.0.conv", 256);
        AddRes("decoder.up_blocks.3.resnets.0", 256, 128, shortcut: true);
        AddRes("decoder.up_blocks.3.resnets.1", 128, 128, shortcut: false);
        AddRes("decoder.up_blocks.3.resnets.2", 128, 128, shortcut: false);

        AddOnes("decoder.conv_norm_out.weight", 128); AddW("decoder.conv_norm_out.bias", 128);
        AddW("decoder.conv_out.weight", 3, 128, 3, 3); AddW("decoder.conv_out.bias", 3);
        WriteMultiTensorSafeTensors(path, t);
    }

    private static void WriteSdxlUnetSafeTensors(string path, int c0, int d1, int d2)
    {
        int c1 = c0 * 2, c2 = c0 * 4, ctxDim = 2048, timeDim = 320, timeEmb = 1280, addDim = 2816;
        int seed = 500;
        var t = new Dictionary<string, (string, long[], byte[])>(StringComparer.Ordinal);
        void AddF32(string k, params long[] sh) => t[k] = ("F32", sh, MakeDetBytes("F32", sh, seed++, 0.015f));
        void AddBf16(string k, params long[] sh) => t[k] = ("BF16", sh, MakeDetBytes("BF16", sh, seed++, 0.015f));
        void AddOnesF32(string k, int n) { byte[] b = new byte[n * 4]; for (int i = 0; i < n; i++) BinaryPrimitives.WriteSingleLittleEndian(b.AsSpan(i * 4, 4), 1f); t[k] = ("F32", [n], b); }
        void AddOnesBf16(string k, int n) { byte[] b = new byte[n * 2]; ushort one = DiffusionMath.FloatToBf16(1f); for (int i = 0; i < n; i++) BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(i * 2, 2), one); t[k] = ("BF16", [n], b); }

        void AddRes(string p, int ci, int co, bool shortcut)
        {
            AddOnesF32($"{p}.norm1.weight", ci); AddF32($"{p}.norm1.bias", ci);
            AddF32($"{p}.conv1.weight", co, ci, 3, 3); AddF32($"{p}.conv1.bias", co);
            AddF32($"{p}.time_emb_proj.weight", co, timeEmb); AddF32($"{p}.time_emb_proj.bias", co);
            AddOnesF32($"{p}.norm2.weight", co); AddF32($"{p}.norm2.bias", co);
            AddF32($"{p}.conv2.weight", co, co, 3, 3); AddF32($"{p}.conv2.bias", co);
            if (shortcut) { AddF32($"{p}.conv_shortcut.weight", co, ci, 1, 1); AddF32($"{p}.conv_shortcut.bias", co); }
        }
        void AddAttn(string p, int c, int depth)
        {
            AddOnesF32($"{p}.norm.weight", c); AddF32($"{p}.norm.bias", c);
            AddBf16($"{p}.proj_in.weight", c, c); AddBf16($"{p}.proj_in.bias", c);
            for (int tb = 0; tb < depth; tb++)
            {
                string bp = $"{p}.transformer_blocks.{tb}";
                AddOnesBf16($"{bp}.norm1.weight", c); AddBf16($"{bp}.norm1.bias", c);
                AddBf16($"{bp}.attn1.to_q.weight", c, c); AddBf16($"{bp}.attn1.to_k.weight", c, c); AddBf16($"{bp}.attn1.to_v.weight", c, c);
                AddBf16($"{bp}.attn1.to_out.0.weight", c, c); AddBf16($"{bp}.attn1.to_out.0.bias", c);
                AddOnesBf16($"{bp}.norm2.weight", c); AddBf16($"{bp}.norm2.bias", c);
                AddBf16($"{bp}.attn2.to_q.weight", c, c); AddBf16($"{bp}.attn2.to_k.weight", c, ctxDim); AddBf16($"{bp}.attn2.to_v.weight", c, ctxDim);
                AddBf16($"{bp}.attn2.to_out.0.weight", c, c); AddBf16($"{bp}.attn2.to_out.0.bias", c);
                AddOnesBf16($"{bp}.norm3.weight", c); AddBf16($"{bp}.norm3.bias", c);
                AddBf16($"{bp}.ff.net.0.proj.weight", c * 8, c); AddBf16($"{bp}.ff.net.0.proj.bias", c * 8);
                AddBf16($"{bp}.ff.net.2.weight", c, c * 4); AddBf16($"{bp}.ff.net.2.bias", c);
            }
            AddBf16($"{p}.proj_out.weight", c, c); AddBf16($"{p}.proj_out.bias", c);
        }

        AddF32("conv_in.weight", c0, 4, 3, 3); AddF32("conv_in.bias", c0);
        AddF32("time_embedding.linear_1.weight", timeEmb, timeDim); AddF32("time_embedding.linear_1.bias", timeEmb);
        AddF32("time_embedding.linear_2.weight", timeEmb, timeEmb); AddF32("time_embedding.linear_2.bias", timeEmb);
        AddF32("add_embedding.linear_1.weight", timeEmb, addDim); AddF32("add_embedding.linear_1.bias", timeEmb);
        AddF32("add_embedding.linear_2.weight", timeEmb, timeEmb); AddF32("add_embedding.linear_2.bias", timeEmb);

        AddRes("down_blocks.0.resnets.0", c0, c0, false); AddRes("down_blocks.0.resnets.1", c0, c0, false);
        AddF32("down_blocks.0.downsamplers.0.conv.weight", c0, c0, 3, 3); AddF32("down_blocks.0.downsamplers.0.conv.bias", c0);
        AddRes("down_blocks.1.resnets.0", c0, c1, true); AddAttn("down_blocks.1.attentions.0", c1, d1);
        AddRes("down_blocks.1.resnets.1", c1, c1, false); AddAttn("down_blocks.1.attentions.1", c1, d1);
        AddF32("down_blocks.1.downsamplers.0.conv.weight", c1, c1, 3, 3); AddF32("down_blocks.1.downsamplers.0.conv.bias", c1);
        AddRes("down_blocks.2.resnets.0", c1, c2, true); AddAttn("down_blocks.2.attentions.0", c2, d2);
        AddRes("down_blocks.2.resnets.1", c2, c2, false); AddAttn("down_blocks.2.attentions.1", c2, d2);

        AddRes("mid_block.resnets.0", c2, c2, false); AddAttn("mid_block.attentions.0", c2, d2); AddRes("mid_block.resnets.1", c2, c2, false);

        AddRes("up_blocks.0.resnets.0", c2 * 2, c2, true); AddAttn("up_blocks.0.attentions.0", c2, d2);
        AddRes("up_blocks.0.resnets.1", c2 * 2, c2, true); AddAttn("up_blocks.0.attentions.1", c2, d2);
        AddRes("up_blocks.0.resnets.2", c2 + c1, c2, true); AddAttn("up_blocks.0.attentions.2", c2, d2);
        AddF32("up_blocks.0.upsamplers.0.conv.weight", c2, c2, 3, 3); AddF32("up_blocks.0.upsamplers.0.conv.bias", c2);

        AddRes("up_blocks.1.resnets.0", c2 + c1, c1, true); AddAttn("up_blocks.1.attentions.0", c1, d1);
        AddRes("up_blocks.1.resnets.1", c1 * 2, c1, true); AddAttn("up_blocks.1.attentions.1", c1, d1);
        AddRes("up_blocks.1.resnets.2", c1 + c0, c1, true); AddAttn("up_blocks.1.attentions.2", c1, d1);
        AddF32("up_blocks.1.upsamplers.0.conv.weight", c1, c1, 3, 3); AddF32("up_blocks.1.upsamplers.0.conv.bias", c1);

        AddRes("up_blocks.2.resnets.0", c1 + c0, c0, true);
        AddRes("up_blocks.2.resnets.1", c0 * 2, c0, true);
        AddRes("up_blocks.2.resnets.2", c0 * 2, c0, true);

        AddOnesF32("conv_norm_out.weight", c0); AddF32("conv_norm_out.bias", c0);
        AddF32("conv_out.weight", 4, c0, 3, 3); AddF32("conv_out.bias", 4);
        WriteMultiTensorSafeTensors(path, t);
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

    private static void VerifyGoldenMxGraphParityOnGpu(string fixtureDir, double minCosine, double maxAbsDiffLimit)
    {
        Assert.True(Directory.Exists(fixtureDir), $"Missing parity fixture dir: {fixtureDir}");
        using MxContextHandle ctx = CreateGpuContext();
        var gpu = new CudaGpuComputeService(ctx);

        string graphJson = File.ReadAllText(Path.Combine(fixtureDir, "model.mxgraph.json"));
        MxGraphDocument doc = MxGraphDocument.Parse(graphJson);
        using IGpuWeightStore weights = gpu.LoadSafeTensors(Path.Combine(fixtureDir, "model.safetensors"));

        using IGpuCompiledMxGraph compiled = MxGraphPlanCompiler.Compile(gpu, doc, weights: weights, enableCudaGraph: true);

        JsonNode meta = JsonNode.Parse(File.ReadAllText(Path.Combine(fixtureDir, "parity_meta.json")))!;
        foreach (JsonNode? inp in meta["inputs"]!.AsArray())
        {
            string name = inp!["name"]!.GetValue<string>();
            string file = inp["file"]!.GetValue<string>();
            byte[] bytes = File.ReadAllBytes(Path.Combine(fixtureDir, file));
            IGpuBuffer buf = compiled.GetBuffer(name);
            gpu.CopyH2D<byte>(buf, bytes);
        }

        compiled.Run();
        gpu.Sync();

        JsonNode outMeta = meta["output"]!;
        string outName = outMeta["name"]!.GetValue<string>();
        string outFile = outMeta["file"]!.GetValue<string>();
        string outDtype = outMeta["dtype"]!.GetValue<string>();
        byte[] expectedBytes = File.ReadAllBytes(Path.Combine(fixtureDir, outFile));
        byte[] actualBytes = new byte[expectedBytes.Length];
        gpu.CopyD2H<byte>(actualBytes, compiled.GetBuffer(outName));

        float[] expected = DecodeFloats(expectedBytes, outDtype);
        float[] actual = DecodeFloats(actualBytes, outDtype);
        Assert.Equal(expected.Length, actual.Length);

        double dot = 0, normE = 0, normA = 0, maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"Non-finite GPU output at index {i}.");
            double e = expected[i];
            double a = actual[i];
            dot += e * a;
            normE += e * e;
            normA += a * a;
            double diff = Math.Abs(e - a);
            if (diff > maxAbs) maxAbs = diff;
        }
        double cosine = dot / (Math.Sqrt(normE) * Math.Sqrt(normA) + 1e-12);
        Assert.True(cosine >= minCosine,
            $"MxGraph GPU parity failed for '{Path.GetFileName(fixtureDir)}': cosine={cosine:F6} < {minCosine} (maxAbsDiff={maxAbs:E3}).");
        Assert.True(maxAbs <= maxAbsDiffLimit,
            $"MxGraph GPU parity failed for '{Path.GetFileName(fixtureDir)}': maxAbsDiff={maxAbs:E3} > {maxAbsDiffLimit:E3} (cosine={cosine:F6}).");
    }

    private static float[] DecodeFloats(byte[] raw, string dtype)
    {
        if (string.Equals(dtype, "f32", StringComparison.OrdinalIgnoreCase))
        {
            float[] dst = new float[raw.Length / 4];
            Buffer.BlockCopy(raw, 0, dst, 0, raw.Length);
            return dst;
        }
        if (string.Equals(dtype, "bf16", StringComparison.OrdinalIgnoreCase))
        {
            float[] dst = new float[raw.Length / 2];
            for (int i = 0; i < dst.Length; i++)
            {
                ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2));
                dst[i] = BitConverter.Int32BitsToSingle(bits << 16);
            }
            return dst;
        }
        throw new NotSupportedException($"Unsupported parity dtype '{dtype}'.");
    }

    private static string FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AGENTS.md")) && Directory.Exists(Path.Combine(dir.FullName, "src")))
            {
                return dir.FullName;
            }
            dir = dir.Parent;
        }
        throw new InvalidOperationException("Could not locate repository root.");
    }

    private static void CreateDirectoryLinkOrJunction(string linkPath, string targetPath)
    {
        try
        {
            Directory.CreateSymbolicLink(linkPath, targetPath);
            return;
        }
        catch (IOException) when (PlatformServices.IsWindows)
        {
            // Unprivileged Windows accounts without Developer Mode can still create NTFS Junction Points (mklink /J),
            // which are an identical directory-escape vector!
        }
        catch (UnauthorizedAccessException) when (PlatformServices.IsWindows)
        {
        }

        var psi = new ProcessStartInfo("cmd.exe", $"/c mklink /J \"{linkPath}\" \"{targetPath}\"")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };
        using Process proc = Process.Start(psi)!;
        proc.WaitForExit(5000);
        Assert.True(proc.ExitCode == 0 && Directory.Exists(linkPath),
            $"Failed to create NTFS junction '{linkPath}' -> '{targetPath}': {proc.StandardError.ReadToEnd()}");
    }

    private static void WriteTinySafeTensors(string path)
    {
        byte[] data = new byte[16];
        string header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        byte[] hb = Encoding.UTF8.GetBytes(header);
        using FileStream fs = File.Create(path);
        Span<byte> len = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(len, (ulong)hb.Length);
        fs.Write(len);
        fs.Write(hb);
        fs.Write(data);
    }

    /// <summary>
    /// Strict resource-counting &amp; single-stream-consistency mock <see cref="IGpuComputeService"/>
    /// verifying P0-3 zero-leak and single-context ownership invariants on CPU.
    /// </summary>
    internal sealed class StrictCountingMockGpuComputeService : IGpuComputeService, IDisposable
    {
        private readonly int _deviceCount;
        private readonly bool _sd15Mode;
        private readonly StrictCountingMockGpuComputeService _root;
        private int _createForDeviceCalls;
        private int _createCommGroupCalls;
        private int _activePeerContexts;
        private int _activeCommGroups;
        private int _totalEventsCreated;
        private int _activeEvents;
        private int _crossContextViolations;
        private bool _disposed;

        public StrictCountingMockGpuComputeService(int deviceCount, bool sd15Mode = false, int deviceIndex = 0, StrictCountingMockGpuComputeService? root = null)
        {
            _deviceCount = deviceCount;
            _sd15Mode = sd15Mode;
            DeviceIndex = deviceIndex;
            _root = root ?? this;
        }

        public int DeviceIndex { get; }
        public int CreateForDeviceCallCount => Volatile.Read(ref _root._createForDeviceCalls);
        public int CreateCommGroupCallCount => Volatile.Read(ref _root._createCommGroupCalls);
        public int ActivePeerContexts => Volatile.Read(ref _root._activePeerContexts);
        public int ActiveCommGroups => Volatile.Read(ref _root._activeCommGroups);
        public int TotalEventsCreatedIncludingPeers => Volatile.Read(ref _root._totalEventsCreated);
        public int ActiveEventsIncludingPeers => Volatile.Read(ref _root._activeEvents);
        public int CrossContextStreamViolations => Volatile.Read(ref _root._crossContextViolations);

        private void VerifyOwned(IGpuBuffer buf)
        {
            if (buf is MockGpuBuffer mb && !ReferenceEquals(mb.Owner, this))
            {
                Interlocked.Increment(ref _root._crossContextViolations);
            }
        }

        public IReadOnlyList<GpuDeviceInfo> GetAvailableDevices()
        {
            var list = new List<GpuDeviceInfo>(_deviceCount);
            for (int i = 0; i < _deviceCount; i++)
            {
                list.Add(new GpuDeviceInfo(i, $"MockRTX4090-{i}", 8, 9, 24UL << 30, 20UL << 30));
            }
            return list;
        }

        public IGpuComputeService CreateForDevice(int deviceIndex)
        {
            if (deviceIndex == DeviceIndex) return this;
            Interlocked.Increment(ref _root._createForDeviceCalls);
            Interlocked.Increment(ref _root._activePeerContexts);
            return new StrictCountingMockGpuComputeService(_deviceCount, _sd15Mode, deviceIndex, _root);
        }

        public IGpuCommGroup CreateCommGroup(IReadOnlyList<int> deviceIndices)
        {
            Interlocked.Increment(ref _root._createCommGroupCalls);
            Interlocked.Increment(ref _root._activeCommGroups);
            return new MockCommGroup(_root, [.. deviceIndices]);
        }

        public IGpuEvent CreateEvent()
        {
            Interlocked.Increment(ref _root._totalEventsCreated);
            Interlocked.Increment(ref _root._activeEvents);
            return new MockGpuEvent(_root, this);
        }

        public void RecordEvent(IGpuEvent gpuEvent)
        {
            if (gpuEvent is MockGpuEvent me && !ReferenceEquals(me.Owner, this))
            {
                Interlocked.Increment(ref _root._crossContextViolations);
            }
        }

        public void WaitEvent(IGpuEvent gpuEvent) => ArgumentNullException.ThrowIfNull(gpuEvent);
        public GpuVramStatus GetVramStatus() => new(24UL << 30, 0, 0, 0, 20UL << 30);
        public ulong RequestVramHeadroom(ulong requiredBytes) => 20UL << 30;
        public IGpuBuffer Alloc(GpuMemoryPool pool, ulong sizeBytes) => new MockGpuBuffer(this, pool, sizeBytes);
        public IGpuBuffer Slice(IGpuBuffer parent, ulong offsetBytes, ulong sizeBytes) { VerifyOwned(parent); return new MockGpuBuffer(this, parent.Pool, sizeBytes); }
        public void CopyH2D<T>(IGpuBuffer dst, ReadOnlySpan<T> src, ulong dstOffsetBytes = 0) where T : unmanaged => VerifyOwned(dst);
        public void CopyD2H<T>(Span<T> dst, IGpuBuffer src, ulong srcOffsetBytes = 0) where T : unmanaged { VerifyOwned(src); dst.Clear(); }
        public void CopyD2D(IGpuBuffer dst, IGpuBuffer src, ulong sizeBytes) { VerifyOwned(dst); VerifyOwned(src); }
        public void Sync() { }
        public void ZeroBuffer(IGpuBuffer dst, ulong sizeBytes) => VerifyOwned(dst);
        public IGpuWeightStore LoadSafeTensors(string filePath, Func<string, bool>? tensorFilter = null) => new MockWeightStore(this, _sd15Mode);
        public IGpuWeightStore LoadGguf(string filePath, Func<string, bool>? tensorFilter = null) => new MockWeightStore(this, _sd15Mode);
        public IGpuWeightPatch LoadLoraPatch(string loraPath, float strength = 1.0f) => new MockWeightPatch();
        public ITokenizerService LoadTokenizer(string pathOrDir) => throw new NotSupportedException();
        public IGpuPlanBuilder CreatePlanBuilder() => new MockPlanBuilder(this);
        public void SamplerF32ToBf16(IGpuBuffer srcF32, IGpuBuffer dstBf16, long count) { VerifyOwned(srcF32); VerifyOwned(dstBf16); }
        public void SamplerEulerStep(IGpuBuffer xF32, IGpuBuffer vCondBf16, IGpuBuffer? vUncondBf16, float cfgScale, float dt, long count) { VerifyOwned(xF32); VerifyOwned(vCondBf16); if (vUncondBf16 is not null) VerifyOwned(vUncondBf16); }
        public void SamplerScaleBf16(IGpuBuffer srcBf16, IGpuBuffer dstBf16, float scale, long count) { VerifyOwned(srcBf16); VerifyOwned(dstBf16); }
        public void SamplerLinearCombineF32(IGpuBuffer dstF32, IGpuBuffer aF32, float wa, IGpuBuffer? bF32, float wb, IGpuBuffer? cF32, float wc, long count) => VerifyOwned(dstF32);

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!ReferenceEquals(this, _root))
            {
                Interlocked.Decrement(ref _root._activePeerContexts);
            }
        }

        private sealed class MockGpuBuffer(StrictCountingMockGpuComputeService owner, GpuMemoryPool pool, ulong size) : IGpuBuffer
        {
            public StrictCountingMockGpuComputeService Owner { get; } = owner;
            public ulong SizeBytes { get; } = size;
            public GpuMemoryPool Pool { get; } = pool;
            public void Dispose() { }
        }

        private sealed class MockGpuEvent(StrictCountingMockGpuComputeService root, StrictCountingMockGpuComputeService owner) : IGpuEvent
        {
            private int _disposed;
            public StrictCountingMockGpuComputeService Owner { get; } = owner;
            public int DeviceIndex => Owner.DeviceIndex;
            public void Dispose()
            {
                if (Interlocked.Exchange(ref _disposed, 1) == 0)
                {
                    Interlocked.Decrement(ref root._activeEvents);
                }
            }
        }

        private sealed class MockCommGroup(StrictCountingMockGpuComputeService root, int[] devices) : IGpuCommGroup
        {
            private int _disposed;
            public string BackendName => "mock_p2p";
            public IReadOnlyList<int> DeviceIndices => devices;
            public void CopyPeerAsync(int dstRank, IGpuBuffer dstBuf, int srcRank, IGpuBuffer srcBuf, ulong sizeBytes) { }
            public void AllReduceF32(IReadOnlyList<IGpuBuffer> rankBuffers, long count) { }
            public void RecordEvent(int rank, IGpuEvent gpuEvent) { }
            public void WaitEvent(int rank, IGpuEvent gpuEvent) { }
            public void Dispose()
            {
                if (Interlocked.Exchange(ref _disposed, 1) == 0)
                {
                    Interlocked.Decrement(ref root._activeCommGroups);
                }
            }
        }

        private sealed class MockWeightStore : IGpuWeightStore
        {
            private readonly StrictCountingMockGpuComputeService _owner;
            private readonly ConcurrentDictionary<string, IGpuBuffer> _weights = new(StringComparer.Ordinal);
            private readonly Dictionary<string, GpuTensorInfo> _infos = new(StringComparer.Ordinal);

            public MockWeightStore(StrictCountingMockGpuComputeService owner, bool sd15Mode)
            {
                _owner = owner;
                if (sd15Mode)
                {
                    AddF32("time_embedding.linear_1.weight", [1280, 320]);
                    AddF32("time_embedding.linear_1.bias", [1280]);
                    AddF32("time_embedding.linear_2.weight", [1280, 1280]);
                    AddF32("time_embedding.linear_2.bias", [1280]);
                    AddF32("conv_in.weight", [320, 4, 3, 3]);
                    AddF32("conv_in.bias", [320]);
                    AddF32("conv_norm_out.weight", [320]);
                    AddF32("conv_norm_out.bias", [320]);
                    AddF32("conv_out.weight", [4, 320, 3, 3]);
                    AddF32("conv_out.bias", [4]);
                    // Populate all SD 1.5 ResBlock, Downsample, Upsample, and SpatialTransformer keys
                    AddSd15Stage("down_blocks.0", 320, 320, 2, true, true, false);
                    AddSd15Stage("down_blocks.1", 320, 640, 2, true, true, false);
                    AddSd15Stage("down_blocks.2", 640, 1280, 2, true, true, false);
                    AddSd15Stage("down_blocks.3", 1280, 1280, 2, false, false, false);
                    AddResBlock("mid_block.resnets.0", 1280, 1280);
                    AddSpatialTransformer("mid_block.attentions.0", 1280);
                    AddResBlock("mid_block.resnets.1", 1280, 1280);
                    AddSd15Up("up_blocks.0", [2560, 2560, 2560], 1280, false, true);
                    AddSd15Up("up_blocks.1", [2560, 2560, 1920], 1280, true, true);
                    AddSd15Up("up_blocks.2", [1920, 1280, 960], 640, true, true);
                    AddSd15Up("up_blocks.3", [960, 640, 640], 320, true, false);
                }
                else
                {
                    AddF32("w", [4]);
                }
            }

            private void AddSd15Stage(string pfx, int cIn, int cOut, int nRes, bool hasAttn, bool hasDs, bool hasUs)
            {
                for (int i = 0; i < nRes; i++)
                {
                    AddResBlock($"{pfx}.resnets.{i}", i == 0 ? cIn : cOut, cOut);
                    if (hasAttn) AddSpatialTransformer($"{pfx}.attentions.{i}", cOut);
                }
                if (hasDs) { AddF32($"{pfx}.downsamplers.0.conv.weight", [cOut, cOut, 3, 3]); AddF32($"{pfx}.downsamplers.0.conv.bias", [cOut]); }
                if (hasUs) { AddF32($"{pfx}.upsamplers.0.conv.weight", [cOut, cOut, 3, 3]); AddF32($"{pfx}.upsamplers.0.conv.bias", [cOut]); }
            }

            private void AddSd15Up(string pfx, int[] cIns, int cOut, bool hasAttn, bool hasUs)
            {
                for (int i = 0; i < cIns.Length; i++)
                {
                    AddResBlock($"{pfx}.resnets.{i}", cIns[i], cOut);
                    if (hasAttn) AddSpatialTransformer($"{pfx}.attentions.{i}", cOut);
                }
                if (hasUs) { AddF32($"{pfx}.upsamplers.0.conv.weight", [cOut, cOut, 3, 3]); AddF32($"{pfx}.upsamplers.0.conv.bias", [cOut]); }
            }

            private void AddResBlock(string p, int ci, int co)
            {
                AddF32($"{p}.norm1.weight", [ci]); AddF32($"{p}.norm1.bias", [ci]);
                AddF32($"{p}.conv1.weight", [co, ci, 3, 3]); AddF32($"{p}.conv1.bias", [co]);
                AddF32($"{p}.time_emb_proj.weight", [co, 1280]); AddF32($"{p}.time_emb_proj.bias", [co]);
                AddF32($"{p}.norm2.weight", [co]); AddF32($"{p}.norm2.bias", [co]);
                AddF32($"{p}.conv2.weight", [co, co, 3, 3]); AddF32($"{p}.conv2.bias", [co]);
                if (ci != co) { AddF32($"{p}.conv_shortcut.weight", [co, ci, 1, 1]); AddF32($"{p}.conv_shortcut.bias", [co]); }
            }

            private void AddSpatialTransformer(string p, int c)
            {
                AddF32($"{p}.norm.weight", [c]); AddF32($"{p}.norm.bias", [c]);
                AddF32($"{p}.proj_in.weight", [c, c, 1, 1]); AddF32($"{p}.proj_in.bias", [c]);
                AddF32($"{p}.proj_out.weight", [c, c, 1, 1]); AddF32($"{p}.proj_out.bias", [c]);
                string tb = $"{p}.transformer_blocks.0";
                AddBf16($"{tb}.norm1.weight", [c]); AddBf16($"{tb}.norm1.bias", [c]);
                AddBf16($"{tb}.attn1.to_q.weight", [c, c]); AddBf16($"{tb}.attn1.to_k.weight", [c, c]); AddBf16($"{tb}.attn1.to_v.weight", [c, c]);
                AddBf16($"{tb}.attn1.to_out.0.weight", [c, c]); AddBf16($"{tb}.attn1.to_out.0.bias", [c]);
                AddBf16($"{tb}.norm2.weight", [c]); AddBf16($"{tb}.norm2.bias", [c]);
                AddBf16($"{tb}.attn2.to_q.weight", [c, c]); AddBf16($"{tb}.attn2.to_k.weight", [c, 768]); AddBf16($"{tb}.attn2.to_v.weight", [c, 768]);
                AddBf16($"{tb}.attn2.to_out.0.weight", [c, c]); AddBf16($"{tb}.attn2.to_out.0.bias", [c]);
                AddBf16($"{tb}.norm3.weight", [c]); AddBf16($"{tb}.norm3.bias", [c]);
                AddBf16($"{tb}.ff.net.0.proj.weight", [8 * c, c]); AddBf16($"{tb}.ff.net.0.proj.bias", [8 * c]);
                AddBf16($"{tb}.ff.net.2.weight", [c, 4 * c]); AddBf16($"{tb}.ff.net.2.bias", [c]);
            }

            private void AddF32(string name, long[] shape)
            {
                long n = 1; foreach (long d in shape) n *= d;
                _infos[name] = new GpuTensorInfo(name, GpuDType.F32, shape, (ulong)n * 4UL);
                _weights[name] = new MockGpuBuffer(_owner, GpuMemoryPool.Weight, (ulong)n * 4UL);
            }

            private void AddBf16(string name, long[] shape)
            {
                long n = 1; foreach (long d in shape) n *= d;
                _infos[name] = new GpuTensorInfo(name, GpuDType.Bf16, shape, (ulong)n * 2UL);
                _weights[name] = new MockGpuBuffer(_owner, GpuMemoryPool.Weight, (ulong)n * 2UL);
            }

            public string Fingerprint => "mock_fp";
            public IReadOnlyCollection<string> TensorNames => _infos.Keys;
            public bool HasWeight(string name) => !name.EndsWith(".weight_scale", StringComparison.Ordinal);
            public IGpuBuffer GetWeight(string name) => _weights.GetOrAdd(name, _ => new MockGpuBuffer(_owner, GpuMemoryPool.Weight, 64));
            public GpuTensorInfo GetTensorInfo(string name) => _infos.TryGetValue(name, out GpuTensorInfo? info) ? info : new GpuTensorInfo(name, GpuDType.F32, [16], 64);
            public void Dispose() { }
        }

        private sealed class MockWeightPatch : IGpuWeightPatch
        {
            public string Fingerprint => "mock_lora";
            public float Strength => 1.0f;
            public int MaxRank => 4;
            public int LayerCount => 0;
            public IReadOnlyCollection<string> LayerKeys => [];
            public bool HasLayer(string baseLinearKey) => false;
            public void Dispose() { }
        }

        private sealed class MockPlanBuilder(StrictCountingMockGpuComputeService owner) : IGpuPlanBuilder
        {
            private int _ops;
            public void AddGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k, GpuDType dtA = GpuDType.Bf16, GpuDType dtB = GpuDType.Bf16, GpuDType dtC = GpuDType.Bf16, bool transA = false, bool transB = true, float alpha = 1, float beta = 0, int segmentId = 0) { owner.VerifyOwned(a); owner.VerifyOwned(c); _ops++; }
            public void AddRmsNorm(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y, int rows, int hiddenDim, float eps = 1e-6f, IGpuBuffer? shift = null, IGpuBuffer? scale = null, int segmentId = 0) { owner.VerifyOwned(x); owner.VerifyOwned(y); _ops++; }
            public void AddLayerNorm(IGpuBuffer x, IGpuBuffer y, int rows, int hiddenDim, float eps = 1e-6f, IGpuBuffer? weight = null, IGpuBuffer? bias = null, IGpuBuffer? shift = null, IGpuBuffer? scale = null, int segmentId = 0) { owner.VerifyOwned(x); owner.VerifyOwned(y); _ops++; }
            public void AddSilu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) => _ops++;
            public void AddGelu(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) => _ops++;
            public void AddTanh(IGpuBuffer x, IGpuBuffer y, long count, int segmentId = 0) => _ops++;
            public void AddSwigluPair(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer y, long count, int segmentId = 0) => _ops++;
            public void AddGegluPair(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0) => _ops++;
            public void AddAddBias(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int rows, int cols, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) => _ops++;
            public void AddResidual(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long count, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) => _ops++;
            public void AddResidualGate(IGpuBuffer x, IGpuBuffer residual, IGpuBuffer gate, IGpuBuffer y, int rows, int hiddenDim, int segmentId = 0) => _ops++;
            public void AddConcatSeq(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, long countA, long countB, int segmentId = 0, GpuDType dtype = GpuDType.Bf16) => _ops++;
            public void AddCopySubmatrix(IGpuBuffer src, IGpuBuffer y, int rows, int cols, int srcStrideCols, int srcRowOffset, int srcColOffset, int segmentId = 0) => _ops++;
            public void AddSplitQkv(IGpuBuffer qkv, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, int rows, int hiddenDim, int segmentId = 0) => _ops++;
            public void AddTranspose2d(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.Bf16, GpuDType? outDtype = null, int segmentId = 0) => _ops++;
            public void AddBroadcastAddCh(IGpuBuffer x, IGpuBuffer bias, IGpuBuffer y, int channels, int hw, GpuDType dtype = GpuDType.F32, int segmentId = 0) => _ops++;
            public void AddCast(IGpuBuffer src, IGpuBuffer dst, long count, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) => _ops++;
            public void AddElemBinaryBc(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rows, int cols, int opCode, int bcMode, GpuDType dtype = GpuDType.F32, int segmentId = 0) => _ops++;
            public void AddCopy(IGpuBuffer src, IGpuBuffer dst, ulong bytes, int segmentId = 0) => _ops++;
            public void AddSoftmax(IGpuBuffer x, IGpuBuffer y, int rows, int cols, GpuDType dtype = GpuDType.F32, int segmentId = 0) => _ops++;
            public void AddPermute(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> perm, GpuDType inDtype, GpuDType outDtype, int segmentId = 0) => _ops++;
            public void AddSlice(IGpuBuffer x, IGpuBuffer y, int rank, ReadOnlySpan<int> inShape, ReadOnlySpan<int> outShape, ReadOnlySpan<int> starts, ReadOnlySpan<int> steps, GpuDType dtype, int segmentId = 0) => _ops++;
            public void AddElemBinaryNd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int rank, ReadOnlySpan<int> aShape, ReadOnlySpan<int> bShape, ReadOnlySpan<int> outShape, int opCode, GpuDType dtype = GpuDType.F32, int segmentId = 0) => _ops++;
            public void AddSincosEmbedding(IGpuBuffer positionsF32, IGpuBuffer outF32, int count, int embeddingDim, bool flipSinToCos = true, int segmentId = 0) => _ops++;
            public void AddQuickGelu(IGpuBuffer x, IGpuBuffer y, long count, GpuDType dtype = GpuDType.Bf16, int segmentId = 0) => _ops++;
            public void AddEmbedBf16(IGpuBuffer? tokenIdsI32, IGpuBuffer tableBf16, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int baseOffset = 0, int segmentId = 0) => _ops++;
            public void AddEmbedI8(IGpuBuffer tokenIdsI32, IGpuBuffer tableI8, IGpuBuffer rowScalesF32, IGpuBuffer yBf16, int seqLen, int hiddenDim, int vocabSize, int segmentId = 0) => _ops++;
            public void AddRope(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) => _ops++;
            public void AddRopeInterleaved(IGpuBuffer x, IGpuBuffer cosSinTable, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) => _ops++;
            public void AddSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) => _ops++;
            public void AddSdpaMasked(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer? validSeqLenI32, IGpuBuffer y, int seqLen, int numHeads, int headDim, int segmentId = 0) => _ops++;
            public void AddGqaSdpa(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqLen, int numQHeads, int numKvHeads, int headDim, bool isCausal = false, int segmentId = 0) => _ops++;
            public void AddGqaAttnCache(IGpuBuffer qAndGate, IGpuBuffer kIn, IGpuBuffer vIn, IGpuBuffer qNormW, IGpuBuffer kNormW, IGpuBuffer kCache, IGpuBuffer vCache, IGpuBuffer y, int seqLen, int startPos, int capacity, bool isCausal = true, IGpuBuffer? posBufI32 = null, int segmentId = 0) => _ops++;
            public void AddLogitsGemvBf16(IGpuBuffer xBf16, IGpuBuffer tableBf16, IGpuBuffer outBf16, int rows, int k, int segmentId = 0) => _ops++;
            public void AddCrossAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, float scale, IGpuBuffer? attnBias = null, int segmentId = 0) => _ops++;
            public void AddGroupNorm(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer y, int c, int h, int w, int numGroups = 32, bool applySilu = false, float eps = 1e-6f, int segmentId = 0) => _ops++;
            public void AddConv2d(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int h, int w, int kSize, int pad, int segmentId = 0) => _ops++;
            public void AddConv2dStride2(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int h, int w, int segmentId = 0, int pad = 0) => _ops++;
            public void AddUpsample2x(IGpuBuffer x, IGpuBuffer y, int c, int h, int w, int segmentId = 0) => _ops++;
            public void AddVaeAttn(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer y, int c, int spatialLen, int segmentId = 0) => _ops++;
            public void AddVaeResShortcut(IGpuBuffer x, IGpuBuffer y, int mode, int cIn, int cOut, int hIn, int wIn, int factorS, int factorT, int segmentId = 0) => _ops++;
            public void AddNchwToNhwc(IGpuBuffer xNchw, IGpuBuffer yNhwc, int h, int w, int segmentId = 0) => _ops++;
            public void AddNhwcToNchw(IGpuBuffer xNhwc, IGpuBuffer yNchw, int h, int w, int segmentId = 0) => _ops++;
            public void AddConv1d(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int length, int kSize, int stride = 1, int pad = 0, int dilation = 1, bool applyGelu = false, GpuDType dtype = GpuDType.Bf16, int segmentId = 0) => _ops++;
            public void AddConv3dCausal(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer? bias, IGpuBuffer y, int cIn, int cOut, int tLen, int h, int w, int kt, int kh, int kw, int padH = 1, int padW = 1, int segmentId = 0) => _ops++;
            public void AddSnake(IGpuBuffer x, IGpuBuffer alpha, IGpuBuffer y, int channels, int length, int segmentId = 0) => _ops++;
            public void AddConvRotLinear(IGpuWeightStore weights, string prefix, IGpuBuffer x, IGpuBuffer y, IGpuBuffer actI8, IGpuBuffer actScale, IGpuBuffer gemmI32, int rows, int inDim, int outDim, int segmentId = 0, bool hasBias = true) => _ops++;
            public void AddDequantQ4KM(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, int segmentId = 0) => _ops++;
            public void AddDequantGguf(IGpuBuffer blocksU8, IGpuBuffer outBf16, long numBlocks, GgufQuantType quantType, int segmentId = 0) => _ops++;
            public void AddDequantFp8(IGpuBuffer srcFp8, IGpuBuffer? scaleF32, IGpuBuffer outBf16, int rows, int cols, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, int segmentId = 0) => _ops++;
            public void AddFp8Gemm(IGpuBuffer aFp8, IGpuBuffer bFp8, IGpuBuffer cOut, int m, int n, int k, GpuDType dtypeA = GpuDType.Fp8E4M3, GpuDType dtypeB = GpuDType.Fp8E4M3, GpuDType dtypeC = GpuDType.Bf16, IGpuBuffer? aScaleF32 = null, IGpuBuffer? bScaleF32 = null, float alpha = 1, float beta = 0, bool fastAccum = true, int segmentId = 0) => _ops++;
            public void AddQuantFp8(IGpuBuffer srcBf16, IGpuBuffer outFp8, IGpuBuffer outScaleF32, int rows, int cols, int segmentId = 0) => _ops++;
            public void AddFusedW8A16Fp8Gemm(IGpuBuffer aBf16, IGpuBuffer bFp8, IGpuBuffer? bScaleF32, IGpuBuffer cBf16, int m, int n, int k, GpuDType fp8DType = GpuDType.Fp8E4M3, int scaleMode = 0, float alpha = 1, float beta = 0, int segmentId = 0) => _ops++;
            public void AddW4A16Gemm(IGpuBuffer aBf16, IGpuBuffer qweightU32, IGpuBuffer scalesBf16, IGpuBuffer? qzerosU32, IGpuBuffer cBf16, int m, int n, int k, int groupSize = 128, int format = 0, int segmentId = 0) => _ops++;
            public void AddSvdqInt4DequantBf16(IGpuBuffer qweightI8, IGpuBuffer wscalesBf16, IGpuBuffer? smoothFactorBf16, IGpuBuffer outBf16, int rows, int cols, int groupSize = 64, int segmentId = 0) => _ops++;
            public void AddDequantI8(IGpuBuffer weightI8, IGpuBuffer rowScalesF32, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0) => _ops++;
            public void AddDequantW4A8(IGpuBuffer weightPackedU8, IGpuBuffer codebookF32, IGpuBuffer sChannelF32, IGpuBuffer sRelFp8, IGpuBuffer outBuf, int rows, int cols, GpuDType outDType = GpuDType.Bf16, int segmentId = 0) => _ops++;
            public void AddLoraLinearBypass(IGpuWeightPatch patch, string baseLinearKey, IGpuBuffer xBf16, IGpuBuffer yBf16, IGpuBuffer loraMidBf16, int rows, int segmentId = 0) => _ops++;
            public void AddCustomOp(string opName, IReadOnlyList<IGpuBuffer> buffers, ReadOnlySpan<byte> userData = default, int segmentId = 0) => _ops++;
            public void AddPtxKernel(string moduleId, string kernelName, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint sharedMemBytes, IReadOnlyList<IGpuBuffer> buffers, ReadOnlySpan<byte> scalarArgs = default, ReadOnlySpan<uint> scalarArgSizes = default, int segmentId = 0) => _ops++;
            public IGpuPlan Compile(bool enableCudaGraph = true) => new MockPlan(_ops);
            public void Dispose() { }
        }

        private sealed class MockPlan(int opCount) : IGpuPlan
        {
            public bool UsingCudaGraph => true;
            public int OpCount => opCount;
            public void Run() { }
            public void Dispose() { }
        }
    }
}
