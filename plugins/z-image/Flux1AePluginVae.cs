using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImage;

/// <summary>
/// Official Z-Image plugin VAE provider implementing the FULL real FLUX.1 AutoencoderKL (<c>ae.safetensors</c>)
/// Encoder AND Decoder strictly through <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/>
/// with ZERO references to <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Models.*</c>
/// (AGENTS.md A-03, Audit E03, E04, E05).
/// </summary>
public sealed class Flux1AePluginVaeProvider : IVaeFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "z_image_flux1_ae_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "flux1_ae_plugin_sdk_v1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Official Z-Image plugin FLUX.1 AE Encoder+Decoder executed 100% via MxEngine.Nodes.Sdk IGpuComputeService.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("decoder.mid.block_1.conv1.weight") &&
               probe.HasTensor("encoder.conv_in.weight") &&
               !probe.HasTensor("bn.running_mean");
    }

    /// <inheritdoc />
    public IVaeHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("Flux1AePluginVaeProvider requires IGpuComputeService from host.");
        return new Flux1AePluginVaeHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Real GPU-backed FLUX.1 AE (<c>ae.safetensors</c>) Encoder + Decoder running inside CUDA Graphs built
/// exclusively via the public <see cref="IGpuComputeService"/> plugin SDK (Audit E03, E04, E05).
/// </summary>
public sealed class Flux1AePluginVaeHandle : IVaeHandle, IDisposable
{
    /// <summary>Standard FLUX.1 AE latent scaling factor.</summary>
    public const float DefaultScalingFactor = 0.3611f;
    /// <summary>Standard FLUX.1 AE latent shift factor.</summary>
    public const float DefaultShiftFactor = 0.1159f;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _weights;
    private readonly Dictionary<(int H, int W), CompiledCodecPlan> _decoders = new();
    private readonly Dictionary<(int H, int W), CompiledCodecPlan> _encoders = new();
    private bool _disposed;

    /// <summary>Creates a plugin-managed FLUX.1 AE VAE handle for <paramref name="filePath"/>.</summary>
    public Flux1AePluginVaeHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"flux1_ae_plugin:{Path.GetFileName(_filePath)}";

    private IGpuWeightStore EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_weights is not null) return _weights;
        // Audit E05: coordinate VRAM headroom with host LRU caches before loading real ~350 MB checkpoint!
        _gpu.RequestVramHeadroom(512UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(
            _filePath,
            k => k.StartsWith("decoder.", StringComparison.Ordinal) || k.StartsWith("encoder.", StringComparison.Ordinal));
        return _weights;
    }

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.BatchSize != 1 || latent.Format.Channels != 16)
        {
            throw new ArgumentException($"FLUX.1 AE plugin expects B=1, 16-channel latents (got B={latent.BatchSize}, C={latent.Format.Channels}).", nameof(latent));
        }

        IGpuWeightStore weights = EnsureWeights();
        (int H, int W) key = (latent.Height, latent.Width);
        if (!_decoders.TryGetValue(key, out CompiledCodecPlan? codec))
        {
            if (_decoders.Count >= 2)
            {
                (int H, int W) firstKey = _decoders.Keys.First();
                _decoders[firstKey].Dispose();
                _decoders.Remove(firstKey);
            }
            codec = CompileDecoder(_gpu, weights, latent.Height, latent.Width);
            _decoders[key] = codec;
        }

        float[] scaled = new float[latent.Data.Length];
        float invScale = 1.0f / DefaultScalingFactor;
        for (int i = 0; i < scaled.Length; i++) scaled[i] = latent.Data[i] * invScale + DefaultShiftFactor;

        _gpu.CopyH2D<float>(codec.InputBuf, scaled);
        codec.Plan.Run();
        int imgH = latent.Height * 8;
        int imgW = latent.Width * 8;
        float[] rgb = new float[imgH * imgW * 3];
        _gpu.CopyD2H<float>(rgb, codec.OutputBuf);
        return new ImagePayload(1, imgH, imgW, rgb);
    }

    /// <inheritdoc />
    public LatentPayload Encode(ImagePayload image)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(image);
        if (image.BatchSize != 1 || (image.Height % 8) != 0 || (image.Width % 8) != 0)
        {
            throw new ArgumentException("FLUX.1 AE plugin Encode expects B=1 and H/W multiples of 8.", nameof(image));
        }

        IGpuWeightStore weights = EnsureWeights();
        (int H, int W) key = (image.Height, image.Width);
        if (!_encoders.TryGetValue(key, out CompiledCodecPlan? codec))
        {
            if (_encoders.Count >= 2)
            {
                (int H, int W) firstKey = _encoders.Keys.First();
                _encoders[firstKey].Dispose();
                _encoders.Remove(firstKey);
            }
            codec = CompileEncoder(_gpu, weights, image.Height, image.Width);
            _encoders[key] = codec;
        }

        _gpu.CopyH2D<float>(codec.InputBuf, image.DataNhwc);
        codec.Plan.Run();
        int latH = image.Height / 8;
        int latW = image.Width / 8;
        int elems = 16 * latH * latW;
        float[] lat = new float[elems];
        _gpu.CopyD2H<float>(lat, codec.OutputBuf);
        for (int i = 0; i < elems; i++) lat[i] = (lat[i] - DefaultShiftFactor) * DefaultScalingFactor;

        var fmt = new LatentFormatInfo("z_image_flux1_ae", 16, 8, false, DefaultScalingFactor, DefaultShiftFactor);
        return new LatentPayload(fmt, 1, latH, latW, lat);
    }

    private static CompiledCodecPlan CompileDecoder(IGpuComputeService gpu, IGpuWeightStore w, int latH, int latW)
    {
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems)
        {
            IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)elems * sizeof(float));
            owned.Add(b);
            return b;
        }

        int h0 = latH, w0 = latW;
        int h1 = h0 * 2, w1 = w0 * 2;
        int h2 = h1 * 2, w2 = w1 * 2;
        int h3 = h2 * 2, w3 = w2 * 2;

        IGpuBuffer dLatIn = AllocF32(16L * h0 * w0);
        IGpuBuffer dImgOut = AllocF32(3L * h3 * w3);
        long maxElems = Math.Max(Math.Max(512L * h1 * w1, 512L * h2 * w2), 256L * h3 * w3);
        IGpuBuffer dCur = AllocF32(maxElems);
        IGpuBuffer dTmp1 = AllocF32(maxElems);
        IGpuBuffer dTmp2 = AllocF32(maxElems);
        IGpuBuffer dShort = AllocF32(maxElems);

        long midElems = 512L * h0 * w0;
        IGpuBuffer dMidQ = AllocF32(midElems);
        IGpuBuffer dMidK = AllocF32(midElems);
        IGpuBuffer dMidV = AllocF32(midElems);
        IGpuBuffer dMidAttn = AllocF32(midElems);

        using IGpuPlanBuilder b = gpu.CreatePlanBuilder();
        try
        {
            void Gn(int seg, int c, int h, int ww, IGpuBuffer x, string p, IGpuBuffer y, bool silu) =>
                b.AddGroupNorm(x, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), y, c, h, ww, 32, silu, 1e-6f, seg);

            void Conv(int seg, int ci, int co, int h, int ww, int k, int pad, IGpuBuffer x, string p, IGpuBuffer y) =>
                b.AddConv2d(x, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), y, ci, co, h, ww, k, pad, seg);

            void Resnet(int seg, int ci, int co, int h, int ww, string p)
            {
                Gn(seg, ci, h, ww, dCur, $"{p}.norm1", dTmp1, silu: true);
                Conv(seg, ci, co, h, ww, 3, 1, dTmp1, $"{p}.conv1", dTmp2);
                Gn(seg, co, h, ww, dTmp2, $"{p}.norm2", dTmp1, silu: true);
                Conv(seg, co, co, h, ww, 3, 1, dTmp1, $"{p}.conv2", dTmp2);
                if (ci != co)
                {
                    Conv(seg, ci, co, h, ww, 1, 0, dCur, $"{p}.nin_shortcut", dShort);
                    b.AddResidual(dShort, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
                else
                {
                    b.AddResidual(dCur, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
            }

            void Upsample(int seg, int c, int h, int ww, string p)
            {
                b.AddUpsample2x(dCur, dTmp1, c, h, ww, seg);
                Conv(seg, c, c, h * 2, ww * 2, 3, 1, dTmp1, p, dCur);
            }

            Conv(0, 16, 512, h0, w0, 3, 1, dLatIn, "decoder.conv_in", dCur);

            Resnet(1, 512, 512, h0, w0, "decoder.mid.block_1");
            Gn(1, 512, h0, w0, dCur, "decoder.mid.attn_1.norm", dTmp1, silu: false);
            Conv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.q", dMidQ);
            Conv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.k", dMidK);
            Conv(1, 512, 512, h0, w0, 1, 0, dTmp1, "decoder.mid.attn_1.v", dMidV);
            b.AddVaeAttn(dMidQ, dMidK, dMidV, dMidAttn, 512, h0 * w0, 1);
            Conv(1, 512, 512, h0, w0, 1, 0, dMidAttn, "decoder.mid.attn_1.proj_out", dTmp2);
            b.AddResidual(dCur, dTmp2, dCur, 512L * h0 * w0, 1, GpuDType.F32);
            Resnet(1, 512, 512, h0, w0, "decoder.mid.block_2");

            Resnet(2, 512, 512, h0, w0, "decoder.up.3.block.0");
            Resnet(2, 512, 512, h0, w0, "decoder.up.3.block.1");
            Resnet(2, 512, 512, h0, w0, "decoder.up.3.block.2");
            Upsample(2, 512, h0, w0, "decoder.up.3.upsample.conv");

            Resnet(3, 512, 512, h1, w1, "decoder.up.2.block.0");
            Resnet(3, 512, 512, h1, w1, "decoder.up.2.block.1");
            Resnet(3, 512, 512, h1, w1, "decoder.up.2.block.2");
            Upsample(3, 512, h1, w1, "decoder.up.2.upsample.conv");

            Resnet(4, 512, 256, h2, w2, "decoder.up.1.block.0");
            Resnet(4, 256, 256, h2, w2, "decoder.up.1.block.1");
            Resnet(4, 256, 256, h2, w2, "decoder.up.1.block.2");
            Upsample(4, 256, h2, w2, "decoder.up.1.upsample.conv");

            Resnet(5, 256, 128, h3, w3, "decoder.up.0.block.0");
            Resnet(5, 128, 128, h3, w3, "decoder.up.0.block.1");
            Resnet(5, 128, 128, h3, w3, "decoder.up.0.block.2");

            Gn(6, 128, h3, w3, dCur, "decoder.norm_out", dTmp1, silu: true);
            Conv(6, 128, 3, h3, w3, 3, 1, dTmp1, "decoder.conv_out", dTmp2);
            b.AddNchwToNhwc(dTmp2, dImgOut, h3, w3, 6);

            IGpuPlan plan = b.Compile(enableCudaGraph: true);
            return new CompiledCodecPlan(plan, dLatIn, dImgOut, owned);
        }
        catch
        {
            foreach (IGpuBuffer buf in owned) buf.Dispose();
            throw;
        }
    }

    private static CompiledCodecPlan CompileEncoder(IGpuComputeService gpu, IGpuWeightStore w, int imgH, int imgW)
    {
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems)
        {
            IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)elems * sizeof(float));
            owned.Add(b);
            return b;
        }

        int h0 = imgH, w0 = imgW;
        int h1 = h0 / 2, w1 = w0 / 2;
        int h2 = h1 / 2, w2 = w1 / 2;
        int h3 = h2 / 2, w3 = w2 / 2;

        IGpuBuffer dImgIn = AllocF32(3L * h0 * w0);
        IGpuBuffer dMomentsOut = AllocF32(32L * h3 * w3);
        long maxElems = Math.Max(Math.Max(128L * h0 * w0, 256L * h1 * w1), 512L * h2 * w2);
        IGpuBuffer dCur = AllocF32(maxElems);
        IGpuBuffer dTmp1 = AllocF32(maxElems);
        IGpuBuffer dTmp2 = AllocF32(maxElems);
        IGpuBuffer dShort = AllocF32(maxElems);

        long midElems = 512L * h3 * w3;
        IGpuBuffer dMidQ = AllocF32(midElems);
        IGpuBuffer dMidK = AllocF32(midElems);
        IGpuBuffer dMidV = AllocF32(midElems);
        IGpuBuffer dMidAttn = AllocF32(midElems);

        using IGpuPlanBuilder b = gpu.CreatePlanBuilder();
        try
        {
            void Gn(int seg, int c, int h, int ww, IGpuBuffer x, string p, IGpuBuffer y, bool silu) =>
                b.AddGroupNorm(x, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), y, c, h, ww, 32, silu, 1e-6f, seg);

            void Conv(int seg, int ci, int co, int h, int ww, int k, int pad, IGpuBuffer x, string p, IGpuBuffer y) =>
                b.AddConv2d(x, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), y, ci, co, h, ww, k, pad, seg);

            void Resnet(int seg, int ci, int co, int h, int ww, string p)
            {
                Gn(seg, ci, h, ww, dCur, $"{p}.norm1", dTmp1, silu: true);
                Conv(seg, ci, co, h, ww, 3, 1, dTmp1, $"{p}.conv1", dTmp2);
                Gn(seg, co, h, ww, dTmp2, $"{p}.norm2", dTmp1, silu: true);
                Conv(seg, co, co, h, ww, 3, 1, dTmp1, $"{p}.conv2", dTmp2);
                if (ci != co)
                {
                    Conv(seg, ci, co, h, ww, 1, 0, dCur, $"{p}.nin_shortcut", dShort);
                    b.AddResidual(dShort, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
                else
                {
                    b.AddResidual(dCur, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
            }

            b.AddNhwcToNchw(dImgIn, dTmp1, h0, w0, 0);
            Conv(0, 3, 128, h0, w0, 3, 1, dTmp1, "encoder.conv_in", dCur);

            Resnet(1, 128, 128, h0, w0, "encoder.down.0.block.0");
            Resnet(1, 128, 128, h0, w0, "encoder.down.0.block.1");
            b.AddConv2dStride2(dCur, w.GetWeight("encoder.down.0.downsample.conv.weight"), w.GetWeight("encoder.down.0.downsample.conv.bias"), dTmp1, 128, 128, h0, w0, 1);
            (dCur, dTmp1) = (dTmp1, dCur);

            Resnet(2, 128, 256, h1, w1, "encoder.down.1.block.0");
            Resnet(2, 256, 256, h1, w1, "encoder.down.1.block.1");
            b.AddConv2dStride2(dCur, w.GetWeight("encoder.down.1.downsample.conv.weight"), w.GetWeight("encoder.down.1.downsample.conv.bias"), dTmp1, 256, 256, h1, w1, 2);
            (dCur, dTmp1) = (dTmp1, dCur);

            Resnet(3, 256, 512, h2, w2, "encoder.down.2.block.0");
            Resnet(3, 512, 512, h2, w2, "encoder.down.2.block.1");
            b.AddConv2dStride2(dCur, w.GetWeight("encoder.down.2.downsample.conv.weight"), w.GetWeight("encoder.down.2.downsample.conv.bias"), dTmp1, 512, 512, h2, w2, 3);
            (dCur, dTmp1) = (dTmp1, dCur);

            Resnet(4, 512, 512, h3, w3, "encoder.down.3.block.0");
            Resnet(4, 512, 512, h3, w3, "encoder.down.3.block.1");

            Resnet(5, 512, 512, h3, w3, "encoder.mid.block_1");
            Gn(5, 512, h3, w3, dCur, "encoder.mid.attn_1.norm", dTmp1, silu: false);
            Conv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.q", dMidQ);
            Conv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.k", dMidK);
            Conv(5, 512, 512, h3, w3, 1, 0, dTmp1, "encoder.mid.attn_1.v", dMidV);
            b.AddVaeAttn(dMidQ, dMidK, dMidV, dMidAttn, 512, h3 * w3, 5);
            Conv(5, 512, 512, h3, w3, 1, 0, dMidAttn, "encoder.mid.attn_1.proj_out", dTmp2);
            b.AddResidual(dCur, dTmp2, dCur, 512L * h3 * w3, 5, GpuDType.F32);
            Resnet(5, 512, 512, h3, w3, "encoder.mid.block_2");

            Gn(6, 512, h3, w3, dCur, "encoder.norm_out", dTmp1, silu: true);
            Conv(6, 512, 32, h3, w3, 3, 1, dTmp1, "encoder.conv_out", dMomentsOut);

            IGpuPlan plan = b.Compile(enableCudaGraph: true);
            return new CompiledCodecPlan(plan, dImgIn, dMomentsOut, owned);
        }
        catch
        {
            foreach (IGpuBuffer buf in owned) buf.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (CompiledCodecPlan p in _decoders.Values) p.Dispose();
        foreach (CompiledCodecPlan p in _encoders.Values) p.Dispose();
        _decoders.Clear();
        _encoders.Clear();
        _weights?.Dispose();
        _weights = null;
    }

    private sealed class CompiledCodecPlan(IGpuPlan plan, IGpuBuffer inputBuf, IGpuBuffer outputBuf, List<IGpuBuffer> owned) : IDisposable
    {
        public IGpuPlan Plan { get; } = plan;
        public IGpuBuffer InputBuf { get; } = inputBuf;
        public IGpuBuffer OutputBuf { get; } = outputBuf;
        public void Dispose()
        {
            Plan.Dispose();
            foreach (IGpuBuffer b in owned) b.Dispose();
        }
    }
}
