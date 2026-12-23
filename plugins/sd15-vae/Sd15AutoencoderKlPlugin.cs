using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.Sd15Vae;

/// <summary>
/// Brand-new non-built-in model family plugin implementing the FULL HuggingFace Diffusers Stable Diffusion 1.5
/// <c>AutoencoderKL</c> (4-channel 8× spatial Encoder + Decoder with mid-block self-attention) 100% through
/// <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/> with ZERO lines of code in
/// <c>src/MxEngine.Models.*</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Interop</c> (AGENTS.md A-03, Audit G03).
/// </summary>
public sealed class Sd15AutoencoderKlProvider : IVaeFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "sd15_autoencoder_kl_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "diffusers_sd15_autoencoder_kl_v1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Standalone non-built-in SD 1.5 AutoencoderKL Encoder+Decoder running 100% via MxEngine.Nodes.Sdk IGpuComputeService.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("quant_conv.weight") &&
               probe.HasTensor("post_quant_conv.weight") &&
               probe.HasTensor("decoder.conv_norm_out.weight") &&
               !probe.HasTensor("decoder.norm_out.gamma") &&
               probe.HasTensor("decoder.up_blocks.3.resnets.2.conv2.weight") &&
               probe.HasTensor("encoder.down_blocks.3.resnets.1.conv2.weight");
    }

    /// <inheritdoc />
    public IVaeHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("Sd15AutoencoderKlProvider requires IGpuComputeService from host.");
        return new Sd15AutoencoderKlHandle(gpu, context.FilePath);
    }
}

/// <summary>Node allowing explicit loading of an SD 1.5 AutoencoderKL checkpoint via the plugin SDK.</summary>
public sealed class Sd15VaeLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "sd15.vae_loader";
    /// <inheritdoc />
    public override string DisplayName => "SD 1.5 AutoencoderKL Loader (Plugin)";
    /// <inheritdoc />
    public override string Category => "SD 1.5 (Plugin)";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("vae_path", PortTypes.Text, DefaultValue: "diffusion_pytorch_model.safetensors", AssetRoot: "vae"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("vae", PortTypes.Vae)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IGpuComputeService gpu = context.GetRequiredService<IGpuComputeService>();
        string path = context.GetInput<string>("vae_path");
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["vae"] = new Sd15AutoencoderKlHandle(gpu, path) };
    }
}

/// <summary>
/// Full GPU CUDA Graph Stable Diffusion 1.5 AutoencoderKL (Encoder + Decoder, scale=0.18215) built exclusively
/// on <see cref="IGpuComputeService"/> (Audit G03).
/// </summary>
public sealed class Sd15AutoencoderKlHandle : IVaeHandle, IDisposable
{
    /// <summary>Standard SD 1.5 AutoencoderKL latent scaling factor.</summary>
    public const float ScalingFactor = 0.18215f;
    private static readonly LatentFormatInfo s_format = new("sd15_autoencoder_kl", 4, 8, false, ScalingFactor, 0.0f);

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _weights;
    private readonly BoundedLruGpuCache<(int H, int W), CompiledPlan> _decodeCache = new(capacity: 2);
    private readonly BoundedLruGpuCache<(int H, int W), CompiledPlan> _encodeCache = new(capacity: 2);
    private bool _disposed;

    /// <summary>Creates an SD 1.5 AutoencoderKL handle.</summary>
    public Sd15AutoencoderKlHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"sd15_vae_plugin:{Path.GetFileName(_filePath)}";

    private IGpuWeightStore EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_weights is not null) return _weights;
        _gpu.RequestVramHeadroom(512UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(_filePath);
        return _weights;
    }

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.Format.Channels != 4)
        {
            throw new ArgumentException($"SD 1.5 AutoencoderKL expects 4-channel latents, got {latent.Format.Channels}.", nameof(latent));
        }

        IGpuWeightStore w = EnsureWeights();
        CompiledPlan plan = _decodeCache.GetOrAdd((latent.Height, latent.Width), key => CompileDecoder(_gpu, w, key.H, key.W));
        int imgH = latent.Height * 8, imgW = latent.Width * 8;
        int hw = imgH * imgW;
        int latElems = 4 * latent.Height * latent.Width;
        float[] unscaled = new float[latElems];
        float[] rgbNchw = new float[3 * hw];
        float[] allNhwc = new float[latent.BatchSize * hw * 3];

        for (int b = 0; b < latent.BatchSize; b++)
        {
            int srcOff = b * latElems;
            for (int i = 0; i < latElems; i++) unscaled[i] = latent.Data[srcOff + i] / ScalingFactor;
            _gpu.CopyH2D<float>(plan.DIn, unscaled);
            plan.Plan.Run();
            _gpu.CopyD2H<float>(rgbNchw, plan.DOut);
            int dstOff = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                allNhwc[dstOff + 3 * p + 0] = Math.Clamp((rgbNchw[0 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allNhwc[dstOff + 3 * p + 1] = Math.Clamp((rgbNchw[1 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allNhwc[dstOff + 3 * p + 2] = Math.Clamp((rgbNchw[2 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
            }
        }
        return new ImagePayload(latent.BatchSize, imgH, imgW, allNhwc);
    }

    /// <inheritdoc />
    public LatentPayload Encode(ImagePayload image)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(image);
        if ((image.Height % 8) != 0 || (image.Width % 8) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(image), "SD 1.5 VAE encoder requires height/width multiples of 8.");
        }

        IGpuWeightStore w = EnsureWeights();
        CompiledPlan plan = _encodeCache.GetOrAdd((image.Height, image.Width), key => CompileEncoder(_gpu, w, key.H, key.W));
        int latH = image.Height / 8, latW = image.Width / 8;
        int hw = image.Height * image.Width;
        int latHw = latH * latW;
        float[] rgbNchw = new float[3 * hw];
        float[] moments = new float[8 * latHw];
        float[] allLatents = new float[image.BatchSize * 4 * latHw];

        for (int b = 0; b < image.BatchSize; b++)
        {
            int srcOff = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                rgbNchw[0 * hw + p] = image.DataNhwc[srcOff + 3 * p + 0] * 2.0f - 1.0f;
                rgbNchw[1 * hw + p] = image.DataNhwc[srcOff + 3 * p + 1] * 2.0f - 1.0f;
                rgbNchw[2 * hw + p] = image.DataNhwc[srcOff + 3 * p + 2] * 2.0f - 1.0f;
            }
            _gpu.CopyH2D<float>(plan.DIn, rgbNchw);
            plan.Plan.Run();
            _gpu.CopyD2H<float>(moments, plan.DOut);
            int dstOff = b * 4 * latHw;
            for (int i = 0; i < 4 * latHw; i++) allLatents[dstOff + i] = moments[i] * ScalingFactor;
        }
        return new LatentPayload(s_format, image.BatchSize, latH, latW, allLatents);
    }

    private static CompiledPlan CompileDecoder(IGpuComputeService gpu, IGpuWeightStore w, int h0, int w0)
    {
        int h1 = h0 * 2, w1 = w0 * 2;
        int h2 = h1 * 2, w2 = w1 * 2;
        int h3 = h2 * 2, w3 = w2 * 2;
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dIn = AllocF32(4L * h0 * w0);
            IGpuBuffer dOut = AllocF32(3L * h3 * w3);
            long maxElems = Math.Max(Math.Max(512L * h1 * w1, 256L * h2 * w2), 256L * h3 * w3);
            IGpuBuffer dCur = AllocF32(maxElems), dT1 = AllocF32(maxElems), dT2 = AllocF32(maxElems), dShort = AllocF32(maxElems);
            IGpuBuffer dQ = AllocF32(512L * h0 * w0), dK = AllocF32(512L * h0 * w0), dV = AllocF32(512L * h0 * w0), dAttn = AllocF32(512L * h0 * w0);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void ResBlock(int seg, int ci, int co, int h, int ww, string p)
            {
                pb.AddGroupNorm(dCur, w.GetWeight($"{p}.norm1.weight"), w.GetWeight($"{p}.norm1.bias"), dT1, ci, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.conv1.weight"), w.GetWeight($"{p}.conv1.bias"), dT2, ci, co, h, ww, 3, 1, seg);
                pb.AddGroupNorm(dT2, w.GetWeight($"{p}.norm2.weight"), w.GetWeight($"{p}.norm2.bias"), dT1, co, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.conv2.weight"), w.GetWeight($"{p}.conv2.bias"), dT2, co, co, h, ww, 3, 1, seg);
                if (ci != co)
                {
                    pb.AddConv2d(dCur, w.GetWeight($"{p}.conv_shortcut.weight"), w.GetWeight($"{p}.conv_shortcut.bias"), dShort, ci, co, h, ww, 1, 0, seg);
                    pb.AddResidual(dShort, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
                else pb.AddResidual(dCur, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
            }
            void MidAttn(int seg, string p)
            {
                pb.AddGroupNorm(dCur, w.GetWeight($"{p}.group_norm.weight"), w.GetWeight($"{p}.group_norm.bias"), dT1, 512, h0, w0, 32, applySilu: false, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.query.weight"), w.GetWeight($"{p}.query.bias"), dQ, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.key.weight"), w.GetWeight($"{p}.key.bias"), dK, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.value.weight"), w.GetWeight($"{p}.value.bias"), dV, 512, 512, h0, w0, 1, 0, seg);
                pb.AddVaeAttn(dQ, dK, dV, dAttn, 512, h0 * w0, seg);
                pb.AddConv2d(dAttn, w.GetWeight($"{p}.proj_attn.weight"), w.GetWeight($"{p}.proj_attn.bias"), dT2, 512, 512, h0, w0, 1, 0, seg);
                pb.AddResidual(dCur, dT2, dCur, 512L * h0 * w0, seg, GpuDType.F32);
            }
            void Up(int seg, int c, int h, int ww, string p)
            {
                pb.AddUpsample2x(dCur, dT1, c, h, ww, seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), dCur, c, c, h * 2, ww * 2, 3, 1, seg);
            }

            pb.AddConv2d(dIn, w.GetWeight("post_quant_conv.weight"), w.GetWeight("post_quant_conv.bias"), dT1, 4, 4, h0, w0, 1, 0, 0);
            pb.AddConv2d(dT1, w.GetWeight("decoder.conv_in.weight"), w.GetWeight("decoder.conv_in.bias"), dCur, 4, 512, h0, w0, 3, 1, 0);
            ResBlock(0, 512, 512, h0, w0, "decoder.mid_block.resnets.0");
            MidAttn(0, "decoder.mid_block.attentions.0");
            ResBlock(0, 512, 512, h0, w0, "decoder.mid_block.resnets.1");

            // Up block 0: 512 -> 512, up h0->h1
            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.0");
            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.1");
            ResBlock(1, 512, 512, h0, w0, "decoder.up_blocks.0.resnets.2");
            Up(1, 512, h0, w0, "decoder.up_blocks.0.upsamplers.0.conv");

            // Up block 1: 512 -> 512, up h1->h2
            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.0");
            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.1");
            ResBlock(2, 512, 512, h1, w1, "decoder.up_blocks.1.resnets.2");
            Up(2, 512, h1, w1, "decoder.up_blocks.1.upsamplers.0.conv");

            // Up block 2: 512 -> 256, up h2->h3
            ResBlock(3, 512, 256, h2, w2, "decoder.up_blocks.2.resnets.0");
            ResBlock(3, 256, 256, h2, w2, "decoder.up_blocks.2.resnets.1");
            ResBlock(3, 256, 256, h2, w2, "decoder.up_blocks.2.resnets.2");
            Up(3, 256, h2, w2, "decoder.up_blocks.2.upsamplers.0.conv");

            // Up block 3: 256 -> 128 + conv_out (128->3 RGB)
            ResBlock(4, 256, 128, h3, w3, "decoder.up_blocks.3.resnets.0");
            ResBlock(4, 128, 128, h3, w3, "decoder.up_blocks.3.resnets.1");
            ResBlock(4, 128, 128, h3, w3, "decoder.up_blocks.3.resnets.2");
            pb.AddGroupNorm(dCur, w.GetWeight("decoder.conv_norm_out.weight"), w.GetWeight("decoder.conv_norm_out.bias"), dT1, 128, h3, w3, 32, applySilu: true, eps: 1e-6f, segmentId: 4);
            pb.AddConv2d(dT1, w.GetWeight("decoder.conv_out.weight"), w.GetWeight("decoder.conv_out.bias"), dOut, 128, 3, h3, w3, 3, 1, 4);

            return new CompiledPlan(pb.Compile(enableCudaGraph: true), owned, dIn, dOut);
        }
        catch { foreach (IGpuBuffer b in owned) b.Dispose(); throw; }
    }

    private static CompiledPlan CompileEncoder(IGpuComputeService gpu, IGpuWeightStore w, int h3, int w3)
    {
        int h2 = h3 / 2, w2 = w3 / 2;
        int h1 = h2 / 2, w1 = w2 / 2;
        int h0 = h1 / 2, w0 = w1 / 2;
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dIn = AllocF32(3L * h3 * w3);
            IGpuBuffer dOut = AllocF32(8L * h0 * w0);
            long maxElems = Math.Max(Math.Max(128L * h3 * w3, 256L * h2 * w2), 512L * h1 * w1);
            IGpuBuffer dCur = AllocF32(maxElems), dT1 = AllocF32(maxElems), dT2 = AllocF32(maxElems), dShort = AllocF32(maxElems);
            IGpuBuffer dQ = AllocF32(512L * h0 * w0), dK = AllocF32(512L * h0 * w0), dV = AllocF32(512L * h0 * w0), dAttn = AllocF32(512L * h0 * w0);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void ResBlock(int seg, int ci, int co, int h, int ww, string p)
            {
                pb.AddGroupNorm(dCur, w.GetWeight($"{p}.norm1.weight"), w.GetWeight($"{p}.norm1.bias"), dT1, ci, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.conv1.weight"), w.GetWeight($"{p}.conv1.bias"), dT2, ci, co, h, ww, 3, 1, seg);
                pb.AddGroupNorm(dT2, w.GetWeight($"{p}.norm2.weight"), w.GetWeight($"{p}.norm2.bias"), dT1, co, h, ww, 32, applySilu: true, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.conv2.weight"), w.GetWeight($"{p}.conv2.bias"), dT2, co, co, h, ww, 3, 1, seg);
                if (ci != co)
                {
                    pb.AddConv2d(dCur, w.GetWeight($"{p}.conv_shortcut.weight"), w.GetWeight($"{p}.conv_shortcut.bias"), dShort, ci, co, h, ww, 1, 0, seg);
                    pb.AddResidual(dShort, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
                }
                else pb.AddResidual(dCur, dT2, dCur, (long)co * h * ww, seg, GpuDType.F32);
            }
            void Down(int seg, int c, int h, int ww, string p)
            {
                pb.AddConv2dStride2(dCur, w.GetWeight($"{p}.weight"), w.GetWeight($"{p}.bias"), dT1, c, c, h, ww, seg);
                (dCur, dT1) = (dT1, dCur);
            }
            void MidAttn(int seg, string p)
            {
                pb.AddGroupNorm(dCur, w.GetWeight($"{p}.group_norm.weight"), w.GetWeight($"{p}.group_norm.bias"), dT1, 512, h0, w0, 32, applySilu: false, eps: 1e-6f, segmentId: seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.query.weight"), w.GetWeight($"{p}.query.bias"), dQ, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.key.weight"), w.GetWeight($"{p}.key.bias"), dK, 512, 512, h0, w0, 1, 0, seg);
                pb.AddConv2d(dT1, w.GetWeight($"{p}.value.weight"), w.GetWeight($"{p}.value.bias"), dV, 512, 512, h0, w0, 1, 0, seg);
                pb.AddVaeAttn(dQ, dK, dV, dAttn, 512, h0 * w0, seg);
                pb.AddConv2d(dAttn, w.GetWeight($"{p}.proj_attn.weight"), w.GetWeight($"{p}.proj_attn.bias"), dT2, 512, 512, h0, w0, 1, 0, seg);
                pb.AddResidual(dCur, dT2, dCur, 512L * h0 * w0, seg, GpuDType.F32);
            }

            pb.AddConv2d(dIn, w.GetWeight("encoder.conv_in.weight"), w.GetWeight("encoder.conv_in.bias"), dCur, 3, 128, h3, w3, 3, 1, 0);
            ResBlock(1, 128, 128, h3, w3, "encoder.down_blocks.0.resnets.0");
            ResBlock(1, 128, 128, h3, w3, "encoder.down_blocks.0.resnets.1");
            Down(1, 128, h3, w3, "encoder.down_blocks.0.downsamplers.0.conv");

            ResBlock(2, 128, 256, h2, w2, "encoder.down_blocks.1.resnets.0");
            ResBlock(2, 256, 256, h2, w2, "encoder.down_blocks.1.resnets.1");
            Down(2, 256, h2, w2, "encoder.down_blocks.1.downsamplers.0.conv");

            ResBlock(3, 256, 512, h1, w1, "encoder.down_blocks.2.resnets.0");
            ResBlock(3, 512, 512, h1, w1, "encoder.down_blocks.2.resnets.1");
            Down(3, 512, h1, w1, "encoder.down_blocks.2.downsamplers.0.conv");

            ResBlock(4, 512, 512, h0, w0, "encoder.down_blocks.3.resnets.0");
            ResBlock(4, 512, 512, h0, w0, "encoder.down_blocks.3.resnets.1");
            ResBlock(4, 512, 512, h0, w0, "encoder.mid_block.resnets.0");
            MidAttn(4, "encoder.mid_block.attentions.0");
            ResBlock(4, 512, 512, h0, w0, "encoder.mid_block.resnets.1");

            pb.AddGroupNorm(dCur, w.GetWeight("encoder.conv_norm_out.weight"), w.GetWeight("encoder.conv_norm_out.bias"), dT1, 512, h0, w0, 32, applySilu: true, eps: 1e-6f, segmentId: 4);
            pb.AddConv2d(dT1, w.GetWeight("encoder.conv_out.weight"), w.GetWeight("encoder.conv_out.bias"), dT2, 512, 8, h0, w0, 3, 1, 4);
            pb.AddConv2d(dT2, w.GetWeight("quant_conv.weight"), w.GetWeight("quant_conv.bias"), dOut, 8, 8, h0, w0, 1, 0, 4);

            return new CompiledPlan(pb.Compile(enableCudaGraph: true), owned, dIn, dOut);
        }
        catch { foreach (IGpuBuffer b in owned) b.Dispose(); throw; }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _decodeCache.Dispose();
        _encodeCache.Dispose();
        _weights?.Dispose();
    }

    private sealed class CompiledPlan(IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dIn, IGpuBuffer dOut) : IDisposable
    {
        public IGpuPlan Plan => plan;
        public IGpuBuffer DIn => dIn;
        public IGpuBuffer DOut => dOut;
        public void Dispose() { plan.Dispose(); foreach (IGpuBuffer b in owned) b.Dispose(); }
    }
}
