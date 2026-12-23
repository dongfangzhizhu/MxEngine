using System.Runtime.InteropServices;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.QwenImage;

/// <summary>
/// Official Qwen-Image 2.1 plugin VAE provider implementing BOTH Decoder AND Encoder for the 64-channel 16×
/// Qwen-Image 2.1 VAE (<c>qwen_image_2.1_vae_bf16.safetensors</c>) strictly through <see cref="IGpuComputeService"/>
/// + <see cref="IGpuPlanBuilder"/> with ZERO references to <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>,
/// or <c>MxEngine.Models.*</c> (AGENTS.md A-03, Audit G03, G07).
/// </summary>
public sealed class QwenImage21PluginVaeProvider : IVaeFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "qwen_image_21_vae_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "qwen_image_21_vae_plugin_sdk_v1";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Official Qwen-Image 2.1 plugin 64ch 16x VAE Encoder+Decoder executed 100% via MxEngine.Nodes.Sdk IGpuComputeService.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        bool isComfyLayout = probe.HasTensor("conv2.weight") &&
                             probe.HasTensor("decoder.upsamples.4.upsamples.2.residual.6.weight") &&
                             probe.HasTensor("encoder.conv1.weight");
        bool isDiffusersLayout = probe.HasTensor("post_quant_conv.weight") &&
                                 probe.HasTensor("decoder.norm_out.gamma") &&
                                 probe.HasTensor("decoder.up_blocks.4.resnets.2.conv2.weight") &&
                                 probe.HasTensor("encoder.down_blocks.4.resnets.1.conv2.weight");
        return isComfyLayout || isDiffusersLayout;
    }

    /// <inheritdoc />
    public IVaeHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("QwenImage21PluginVaeProvider requires IGpuComputeService from host.");
        return new QwenImage21PluginVaeHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Real GPU-backed Qwen-Image 2.1 64-channel 16× VAE Encoder + Decoder running inside CUDA Graphs compiled
/// exclusively through <see cref="IGpuComputeService"/> (Audit G03, G07).
/// </summary>
public sealed class QwenImage21PluginVaeHandle : IVaeHandle, IDisposable
{
    private static readonly LatentFormatInfo s_format = new("qwen_image_2.1", 64, 16, false, 1.0f, 0.0f);

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _rawWeights;
    private readonly Dictionary<string, IGpuBuffer> _f32Weights = new(StringComparer.Ordinal);
    private readonly BoundedLruGpuCache<(int H, int W), CompiledIoPlan> _decodeCache = new(capacity: 2);
    private readonly BoundedLruGpuCache<(int H, int W), CompiledIoPlan> _encodeCache = new(capacity: 2);
    private bool _disposed;

    /// <summary>Creates a plugin-managed Qwen-Image 2.1 VAE handle.</summary>
    public QwenImage21PluginVaeHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
    }

    /// <inheritdoc />
    public string Fingerprint => _rawWeights?.Fingerprint ?? $"qwen21_vae_plugin:{Path.GetFileName(_filePath)}";

    private Dictionary<string, IGpuBuffer> EnsureF32Weights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_f32Weights.Count > 0) return _f32Weights;

        _gpu.RequestVramHeadroom(1200UL * 1024UL * 1024UL);
        _rawWeights = _gpu.LoadSafeTensors(_filePath, name => !name.Contains("time_conv", StringComparison.Ordinal));
        foreach (string name in _rawWeights.TensorNames)
        {
            GpuTensorInfo info = _rawWeights.GetTensorInfo(name);
            IGpuBuffer rawBuf = _rawWeights.GetWeight(name);
            if (info.DType == GpuDType.F32)
            {
                _f32Weights[name] = rawBuf;
                continue;
            }
            if (info.DType == GpuDType.Bf16)
            {
                int count = checked((int)(info.ByteLength / 2));
                ushort[] bf16 = new ushort[count];
                _gpu.CopyD2H<ushort>(bf16, rawBuf);
                float[] f32 = new float[count];
                for (int i = 0; i < count; i++) f32[i] = BitConverter.UInt32BitsToSingle((uint)bf16[i] << 16);
                IGpuBuffer dF32 = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)count * sizeof(float));
                _gpu.CopyH2D<float>(dF32, f32);
                _f32Weights[name] = dF32;
            }
        }
        return _f32Weights;
    }

    /// <inheritdoc />
    public ImagePayload Decode(LatentPayload latent)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.Format.Channels != 64)
        {
            throw new ArgumentException($"Qwen-Image 2.1 VAE expects 64-channel latents, got {latent.Format.Channels}.", nameof(latent));
        }

        Dictionary<string, IGpuBuffer> w = EnsureF32Weights();
        CompiledIoPlan plan = _decodeCache.GetOrAdd((latent.Height, latent.Width), key => CompileDecoder(_gpu, w, key.H, key.W));
        int imgH = latent.Height * 16, imgW = latent.Width * 16;
        int hw = imgH * imgW;
        int latElems = 64 * latent.Height * latent.Width;
        float[] allRgb = new float[latent.BatchSize * hw * 3];
        float[] rgbaNchw = new float[4 * hw];

        for (int b = 0; b < latent.BatchSize; b++)
        {
            _gpu.CopyH2D<float>(plan.DIn, latent.Data.AsSpan(b * latElems, latElems));
            plan.Plan.Run();
            _gpu.CopyD2H<float>(rgbaNchw, plan.DOut);
            int dstBase = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                allRgb[dstBase + 3 * p + 0] = Math.Clamp((rgbaNchw[0 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allRgb[dstBase + 3 * p + 1] = Math.Clamp((rgbaNchw[1 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
                allRgb[dstBase + 3 * p + 2] = Math.Clamp((rgbaNchw[2 * hw + p] + 1.0f) * 0.5f, 0.0f, 1.0f);
            }
        }
        return new ImagePayload(latent.BatchSize, imgH, imgW, allRgb);
    }

    /// <inheritdoc />
    public LatentPayload Encode(ImagePayload image)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(image);
        if ((image.Height % 16) != 0 || (image.Width % 16) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(image), "Qwen-Image 2.1 VAE encoder requires height/width multiples of 16.");
        }

        Dictionary<string, IGpuBuffer> w = EnsureF32Weights();
        CompiledIoPlan plan = _encodeCache.GetOrAdd((image.Height, image.Width), key => CompileEncoder(_gpu, w, key.H, key.W));
        int latH = image.Height / 16, latW = image.Width / 16;
        int hw = image.Height * image.Width;
        int latHw = latH * latW;
        float[] rgbaIn = new float[4 * hw];
        float[] moments = new float[128 * latHw];
        float[] allLatents = new float[image.BatchSize * 64 * latHw];

        for (int b = 0; b < image.BatchSize; b++)
        {
            int srcBase = b * hw * 3;
            for (int p = 0; p < hw; p++)
            {
                rgbaIn[0 * hw + p] = image.DataNhwc[srcBase + 3 * p + 0] * 2.0f - 1.0f;
                rgbaIn[1 * hw + p] = image.DataNhwc[srcBase + 3 * p + 1] * 2.0f - 1.0f;
                rgbaIn[2 * hw + p] = image.DataNhwc[srcBase + 3 * p + 2] * 2.0f - 1.0f;
                rgbaIn[3 * hw + p] = 1.0f;
            }
            _gpu.CopyH2D<float>(plan.DIn, rgbaIn);
            plan.Plan.Run();
            _gpu.CopyD2H<float>(moments, plan.DOut);
            Array.Copy(moments, 0, allLatents, b * 64 * latHw, 64 * latHw);
        }
        return new LatentPayload(s_format, image.BatchSize, latH, latW, allLatents);
    }

    private static CompiledIoPlan CompileDecoder(IGpuComputeService gpu, Dictionary<string, IGpuBuffer> w, int h0, int w0)
    {
        int h1 = h0 * 2, w1 = w0 * 2;
        int h2 = h1 * 2, w2 = w1 * 2;
        int h3 = h2 * 2, w3 = w2 * 2;
        int h4 = h3 * 2, w4 = w3 * 2;
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dIn = AllocF32(64L * h0 * w0);
            IGpuBuffer dOut = AllocF32(4L * h4 * w4);
            long maxElems = Math.Max(Math.Max(1152L * h2 * w2, 576L * h3 * w3), 288L * h4 * w4);
            IGpuBuffer dCur = AllocF32(maxElems), dTmp1 = AllocF32(maxElems), dTmp2 = AllocF32(maxElems), dShort = AllocF32(maxElems), dStageSkip = AllocF32(maxElems);
            IGpuBuffer dZeroBias = AllocF32(1152);
            gpu.ZeroBuffer(dZeroBias, 1152UL * sizeof(float));

            bool diff = w.ContainsKey("decoder.norm_out.gamma");
            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void Conv(int seg, int ci, int co, int h, int ww, int k, int pad, IGpuBuffer x, string p, IGpuBuffer y) =>
                pb.AddConv2d(x, w[$"{p}.weight"], w.TryGetValue($"{p}.bias", out IGpuBuffer? b) ? b : dZeroBias, y, ci, co, h, ww, k, pad, seg);
            void Norm(int seg, int c, int h, int ww, IGpuBuffer x, string gk, IGpuBuffer y, bool silu = true) =>
                pb.AddGroupNorm(x, w[gk], dZeroBias, y, c, h, ww, numGroups: 0, applySilu: silu, eps: 1e-12f, segmentId: seg);
            void MidAttn(int seg, int c, int h, int ww, string normKey, string qkvPrefix, string projPrefix)
            {
                if (!w.ContainsKey($"{qkvPrefix}.weight")) return;
                int hw = h * ww;
                IGpuBuffer dQkv = AllocF32(3L * c * hw);
                ulong partBytes = (ulong)c * (ulong)hw * sizeof(float);
                IGpuBuffer dQ = gpu.Slice(dQkv, 0, partBytes); owned.Add(dQ);
                IGpuBuffer dK = gpu.Slice(dQkv, partBytes, partBytes); owned.Add(dK);
                IGpuBuffer dV = gpu.Slice(dQkv, 2 * partBytes, partBytes); owned.Add(dV);
                Norm(seg, c, h, ww, dCur, normKey, dTmp1, silu: false);
                Conv(seg, c, 3 * c, h, ww, 1, 0, dTmp1, qkvPrefix, dQkv);
                pb.AddVaeAttn(dQ, dK, dV, dTmp2, c, hw, seg);
                Conv(seg, c, c, h, ww, 1, 0, dTmp2, projPrefix, dTmp1);
                pb.AddResidual(dCur, dTmp1, dCur, (long)c * hw, seg, GpuDType.F32);
            }
            void ResBlock(int seg, int ci, int co, int h, int ww, string comfyP, string diffP)
            {
                string p = diff ? diffP : comfyP;
                string g0 = diff ? $"{p}.norm1.gamma" : $"{p}.residual.0.gamma";
                string c1 = diff ? $"{p}.conv1" : $"{p}.residual.2";
                string g1 = diff ? $"{p}.norm2.gamma" : $"{p}.residual.3.gamma";
                string c2 = diff ? $"{p}.conv2" : $"{p}.residual.6";
                string sc = diff ? $"{p}.conv_shortcut" : $"{p}.shortcut";
                Norm(seg, ci, h, ww, dCur, g0, dTmp1);
                Conv(seg, ci, co, h, ww, 3, 1, dTmp1, c1, dTmp2);
                Norm(seg, co, h, ww, dTmp2, g1, dTmp1);
                Conv(seg, co, co, h, ww, 3, 1, dTmp1, c2, dTmp2);
                if (ci != co) { Conv(seg, ci, co, h, ww, 1, 0, dCur, sc, dShort); pb.AddResidual(dShort, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32); }
                else pb.AddResidual(dCur, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
            }
            void Up(int seg, int c, int h, int ww, string comfyP, string diffP) { pb.AddUpsample2x(dCur, dTmp1, c, h, ww, seg); Conv(seg, c, c, h * 2, ww * 2, 3, 1, dTmp1, diff ? diffP : comfyP, dCur); }

            Conv(0, 64, 64, h0, w0, 1, 0, dIn, diff ? "post_quant_conv" : "conv2", dTmp1);
            Conv(0, 64, 1152, h0, w0, 3, 1, dTmp1, diff ? "decoder.conv_in" : "decoder.conv1", dCur);
            ResBlock(0, 1152, 1152, h0, w0, "decoder.middle.0", "decoder.mid_block.resnets.0");
            MidAttn(0, 1152, h0, w0,
                diff ? "decoder.mid_block.attentions.0.norm.gamma" : "decoder.middle.1.norm.gamma",
                diff ? "decoder.mid_block.attentions.0.to_qkv" : "decoder.middle.1.to_qkv",
                diff ? "decoder.mid_block.attentions.0.proj" : "decoder.middle.1.proj");
            ResBlock(0, 1152, 1152, h0, w0, "decoder.middle.2", "decoder.mid_block.resnets.1");

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 1, 1152, 1152, h0, w0, factorS: 2, factorT: 2, segmentId: 1);
            ResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.0", "decoder.up_blocks.0.resnets.0");
            ResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.1", "decoder.up_blocks.0.resnets.1");
            ResBlock(1, 1152, 1152, h0, w0, "decoder.upsamples.0.upsamples.2", "decoder.up_blocks.0.resnets.2");
            Up(1, 1152, h0, w0, "decoder.upsamples.0.upsamples.3.resample.1", "decoder.up_blocks.0.upsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 1152L * h1 * w1, 1, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 1, 1152, 1152, h1, w1, factorS: 2, factorT: 2, segmentId: 2);
            ResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.0", "decoder.up_blocks.1.resnets.0");
            ResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.1", "decoder.up_blocks.1.resnets.1");
            ResBlock(2, 1152, 1152, h1, w1, "decoder.upsamples.1.upsamples.2", "decoder.up_blocks.1.resnets.2");
            Up(2, 1152, h1, w1, "decoder.upsamples.1.upsamples.3.resample.1", "decoder.up_blocks.1.upsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 1152L * h2 * w2, 2, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 1, 1152, 576, h2, w2, factorS: 2, factorT: 2, segmentId: 3);
            ResBlock(3, 1152, 576, h2, w2, "decoder.upsamples.2.upsamples.0", "decoder.up_blocks.2.resnets.0");
            ResBlock(3, 576, 576, h2, w2, "decoder.upsamples.2.upsamples.1", "decoder.up_blocks.2.resnets.1");
            ResBlock(3, 576, 576, h2, w2, "decoder.upsamples.2.upsamples.2", "decoder.up_blocks.2.resnets.2");
            Up(3, 576, h2, w2, "decoder.upsamples.2.upsamples.3.resample.1", "decoder.up_blocks.2.upsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 576L * h3 * w3, 3, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 1, 576, 288, h3, w3, factorS: 2, factorT: 1, segmentId: 4);
            ResBlock(4, 576, 288, h3, w3, "decoder.upsamples.3.upsamples.0", "decoder.up_blocks.3.resnets.0");
            ResBlock(4, 288, 288, h3, w3, "decoder.upsamples.3.upsamples.1", "decoder.up_blocks.3.resnets.1");
            ResBlock(4, 288, 288, h3, w3, "decoder.upsamples.3.upsamples.2", "decoder.up_blocks.3.resnets.2");
            Up(4, 288, h3, w3, "decoder.upsamples.3.upsamples.3.resample.1", "decoder.up_blocks.3.upsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 288L * h4 * w4, 4, GpuDType.F32);

            ResBlock(5, 288, 144, h4, w4, "decoder.upsamples.4.upsamples.0", "decoder.up_blocks.4.resnets.0");
            ResBlock(5, 144, 144, h4, w4, "decoder.upsamples.4.upsamples.1", "decoder.up_blocks.4.resnets.1");
            ResBlock(5, 144, 144, h4, w4, "decoder.upsamples.4.upsamples.2", "decoder.up_blocks.4.resnets.2");
            Norm(5, 144, h4, w4, dCur, diff ? "decoder.norm_out.gamma" : "decoder.head.0.gamma", dTmp1);
            Conv(5, 144, 4, h4, w4, 3, 1, dTmp1, diff ? "decoder.conv_out" : "decoder.head.2", dOut);

            return new CompiledIoPlan(pb.Compile(enableCudaGraph: true), owned, dIn, dOut);
        }
        catch { foreach (IGpuBuffer b in owned) b.Dispose(); throw; }
    }

    private static CompiledIoPlan CompileEncoder(IGpuComputeService gpu, Dictionary<string, IGpuBuffer> w, int h4, int w4)
    {
        int h3 = h4 / 2, w3 = w4 / 2;
        int h2 = h3 / 2, w2 = w3 / 2;
        int h1 = h2 / 2, w1 = w2 / 2;
        int h0 = h1 / 2, w0 = w1 / 2;
        var owned = new List<IGpuBuffer>();
        IGpuBuffer AllocF32(long elems) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, (ulong)Math.Max(elems, 64L) * sizeof(float)); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dIn = AllocF32(4L * h4 * w4);
            IGpuBuffer dOut = AllocF32(128L * h0 * w0);
            long maxElems = Math.Max(Math.Max(96L * h4 * w4, 192L * h3 * w3), Math.Max(384L * h2 * w2, 768L * h1 * w1));
            IGpuBuffer dCur = AllocF32(maxElems), dTmp1 = AllocF32(maxElems), dTmp2 = AllocF32(maxElems), dShort = AllocF32(maxElems), dStageSkip = AllocF32(maxElems);
            IGpuBuffer dZeroBias = AllocF32(1024);
            gpu.ZeroBuffer(dZeroBias, 1024UL * sizeof(float));

            bool diff = w.ContainsKey("encoder.norm_out.gamma");
            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void Conv(int seg, int ci, int co, int h, int ww, int k, int pad, IGpuBuffer x, string p, IGpuBuffer y) =>
                pb.AddConv2d(x, w[$"{p}.weight"], w.TryGetValue($"{p}.bias", out IGpuBuffer? b) ? b : dZeroBias, y, ci, co, h, ww, k, pad, seg);
            void Norm(int seg, int c, int h, int ww, IGpuBuffer x, string gk, IGpuBuffer y, bool silu = true) =>
                pb.AddGroupNorm(x, w[gk], dZeroBias, y, c, h, ww, numGroups: 0, applySilu: silu, eps: 1e-12f, segmentId: seg);
            void MidAttn(int seg, int c, int h, int ww, string normKey, string qkvPrefix, string projPrefix)
            {
                if (!w.ContainsKey($"{qkvPrefix}.weight")) return;
                int hw = h * ww;
                IGpuBuffer dQkv = AllocF32(3L * c * hw);
                ulong partBytes = (ulong)c * (ulong)hw * sizeof(float);
                IGpuBuffer dQ = gpu.Slice(dQkv, 0, partBytes); owned.Add(dQ);
                IGpuBuffer dK = gpu.Slice(dQkv, partBytes, partBytes); owned.Add(dK);
                IGpuBuffer dV = gpu.Slice(dQkv, 2 * partBytes, partBytes); owned.Add(dV);
                Norm(seg, c, h, ww, dCur, normKey, dTmp1, silu: false);
                Conv(seg, c, 3 * c, h, ww, 1, 0, dTmp1, qkvPrefix, dQkv);
                pb.AddVaeAttn(dQ, dK, dV, dTmp2, c, hw, seg);
                Conv(seg, c, c, h, ww, 1, 0, dTmp2, projPrefix, dTmp1);
                pb.AddResidual(dCur, dTmp1, dCur, (long)c * hw, seg, GpuDType.F32);
            }
            void ResBlock(int seg, int ci, int co, int h, int ww, string comfyP, string diffP)
            {
                string p = diff ? diffP : comfyP;
                string g0 = diff ? $"{p}.norm1.gamma" : $"{p}.residual.0.gamma";
                string c1 = diff ? $"{p}.conv1" : $"{p}.residual.2";
                string g1 = diff ? $"{p}.norm2.gamma" : $"{p}.residual.3.gamma";
                string c2 = diff ? $"{p}.conv2" : $"{p}.residual.6";
                string sc = diff ? $"{p}.conv_shortcut" : $"{p}.shortcut";
                Norm(seg, ci, h, ww, dCur, g0, dTmp1);
                Conv(seg, ci, co, h, ww, 3, 1, dTmp1, c1, dTmp2);
                Norm(seg, co, h, ww, dTmp2, g1, dTmp1);
                Conv(seg, co, co, h, ww, 3, 1, dTmp1, c2, dTmp2);
                if (ci != co) { Conv(seg, ci, co, h, ww, 1, 0, dCur, sc, dShort); pb.AddResidual(dShort, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32); }
                else pb.AddResidual(dCur, dTmp2, dCur, (long)co * h * ww, seg, GpuDType.F32);
            }
            void Down(int seg, int c, int h, int ww, string comfyP, string diffP)
            {
                string p = diff ? diffP : comfyP;
                pb.AddConv2dStride2(dCur, w[$"{p}.weight"], w.TryGetValue($"{p}.bias", out IGpuBuffer? b) ? b : dZeroBias, dTmp1, c, c, h, ww, seg);
                (dCur, dTmp1) = (dTmp1, dCur);
            }

            Conv(0, 4, 96, h4, w4, 3, 1, dIn, diff ? "encoder.conv_in" : "encoder.conv1", dCur);
            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 0, 96, 96, h4, w4, factorS: 2, factorT: 1, segmentId: 1);
            ResBlock(1, 96, 96, h4, w4, "encoder.downsamples.0.downsamples.0", "encoder.down_blocks.0.resnets.0");
            ResBlock(1, 96, 96, h4, w4, "encoder.downsamples.0.downsamples.1", "encoder.down_blocks.0.resnets.1");
            Down(1, 96, h4, w4, "encoder.downsamples.0.downsamples.2.resample.1", "encoder.down_blocks.0.downsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 96L * h3 * w3, 1, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 0, 96, 192, h3, w3, factorS: 2, factorT: 2, segmentId: 2);
            ResBlock(2, 96, 192, h3, w3, "encoder.downsamples.1.downsamples.0", "encoder.down_blocks.1.resnets.0");
            ResBlock(2, 192, 192, h3, w3, "encoder.downsamples.1.downsamples.1", "encoder.down_blocks.1.resnets.1");
            Down(2, 192, h3, w3, "encoder.downsamples.1.downsamples.2.resample.1", "encoder.down_blocks.1.downsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 192L * h2 * w2, 2, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 0, 192, 384, h2, w2, factorS: 2, factorT: 2, segmentId: 3);
            ResBlock(3, 192, 384, h2, w2, "encoder.downsamples.2.downsamples.0", "encoder.down_blocks.2.resnets.0");
            ResBlock(3, 384, 384, h2, w2, "encoder.downsamples.2.downsamples.1", "encoder.down_blocks.2.resnets.1");
            Down(3, 384, h2, w2, "encoder.downsamples.2.downsamples.2.resample.1", "encoder.down_blocks.2.downsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 384L * h1 * w1, 3, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 0, 384, 768, h1, w1, factorS: 2, factorT: 2, segmentId: 4);
            ResBlock(4, 384, 768, h1, w1, "encoder.downsamples.3.downsamples.0", "encoder.down_blocks.3.resnets.0");
            ResBlock(4, 768, 768, h1, w1, "encoder.downsamples.3.downsamples.1", "encoder.down_blocks.3.resnets.1");
            Down(4, 768, h1, w1, "encoder.downsamples.3.downsamples.2.resample.1", "encoder.down_blocks.3.downsampler.resample.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 768L * h0 * w0, 4, GpuDType.F32);

            pb.AddVaeResShortcut(dCur, dStageSkip, mode: 0, 768, 768, h0, w0, factorS: 1, factorT: 1, segmentId: 5);
            ResBlock(5, 768, 768, h0, w0, "encoder.downsamples.4.downsamples.0", "encoder.down_blocks.4.resnets.0");
            ResBlock(5, 768, 768, h0, w0, "encoder.downsamples.4.downsamples.1", "encoder.down_blocks.4.resnets.1");
            pb.AddResidual(dCur, dStageSkip, dCur, 768L * h0 * w0, 5, GpuDType.F32);
            ResBlock(5, 768, 768, h0, w0, "encoder.middle.0", "encoder.mid_block.resnets.0");
            MidAttn(5, 768, h0, w0,
                diff ? "encoder.mid_block.attentions.0.norm.gamma" : "encoder.middle.1.norm.gamma",
                diff ? "encoder.mid_block.attentions.0.to_qkv" : "encoder.middle.1.to_qkv",
                diff ? "encoder.mid_block.attentions.0.proj" : "encoder.middle.1.proj");
            ResBlock(5, 768, 768, h0, w0, "encoder.middle.2", "encoder.mid_block.resnets.1");
            Norm(5, 768, h0, w0, dCur, diff ? "encoder.norm_out.gamma" : "encoder.head.0.gamma", dTmp1);
            Conv(5, 768, 128, h0, w0, 3, 1, dTmp1, diff ? "encoder.conv_out" : "encoder.head.2", dTmp2);
            Conv(5, 128, 128, h0, w0, 1, 0, dTmp2, diff ? "quant_conv" : "conv1", dOut);

            return new CompiledIoPlan(pb.Compile(enableCudaGraph: true), owned, dIn, dOut);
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
        foreach (KeyValuePair<string, IGpuBuffer> kv in _f32Weights)
        {
            if (_rawWeights is null || !_rawWeights.HasWeight(kv.Key) || !ReferenceEquals(kv.Value, _rawWeights.GetWeight(kv.Key)))
            {
                kv.Value.Dispose();
            }
        }
        _f32Weights.Clear();
        _rawWeights?.Dispose();
    }

    private sealed class CompiledIoPlan(IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dIn, IGpuBuffer dOut) : IDisposable
    {
        public IGpuPlan Plan => plan;
        public IGpuBuffer DIn => dIn;
        public IGpuBuffer DOut => dOut;
        public void Dispose() { plan.Dispose(); foreach (IGpuBuffer b in owned) b.Dispose(); }
    }
}
