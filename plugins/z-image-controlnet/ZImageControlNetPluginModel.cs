using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImageControlNet;

/// <summary>
/// Official Z-Image ControlNet Union 8-block BF16 DiT (<c>Z-Image-Turbo-Fun-Controlnet-Union.safetensors</c>,
/// 2.88 GB real weights: <c>control_all_x_embedder.2-1</c>, 2 <c>control_noise_refiner</c> + 6 <c>control_layers</c>)
/// implemented 100% inside the official plugin using ONLY <see cref="IGpuComputeService"/> + <see cref="IGpuPlanBuilder"/>
/// with ZERO references to <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or <c>MxEngine.Models.*</c>
/// (AGENTS.md A-03, Audit E03, E04, E05).
/// </summary>
public sealed class ZImageControlNetPluginModel : IDisposable
{
    /// <summary>Hidden dimension (3840).</summary>
    public const int HiddenDim = 3840;
    /// <summary>FFN intermediate dimension (10240).</summary>
    public const int FfnDim = 10240;
    /// <summary>Attention head count (30).</summary>
    public const int NumHeads = 30;
    /// <summary>Per-head dimension (128).</summary>
    public const int HeadDim = 128;
    /// <summary>Patch dimension (2×2×16 = 64).</summary>
    public const int PatchDim = 64;

    private readonly IGpuComputeService _gpu;
    private readonly IGpuWeightStore _weights;
    private readonly IGpuPlan _plan;
    private readonly List<IGpuBuffer> _owned;
    private readonly IGpuBuffer _dControlPatches;
    private readonly IGpuBuffer _dAdaIn;
    private readonly IGpuBuffer _dHintOut;
    private readonly int _seqLen;
    private bool _disposed;

    /// <summary>Gets the weight fingerprint.</summary>
    public string Fingerprint => _weights.Fingerprint;

    private ZImageControlNetPluginModel(
        IGpuComputeService gpu, IGpuWeightStore weights, IGpuPlan plan, List<IGpuBuffer> owned,
        IGpuBuffer dControlPatches, IGpuBuffer dAdaIn, IGpuBuffer dHintOut, int seqLen)
    {
        _gpu = gpu;
        _weights = weights;
        _plan = plan;
        _owned = owned;
        _dControlPatches = dControlPatches;
        _dAdaIn = dAdaIn;
        _dHintOut = dHintOut;
        _seqLen = seqLen;
    }

    /// <summary>Loads the real 2.88 GB ControlNet Union checkpoint via <see cref="IGpuComputeService"/> and compiles a CUDA Graph.</summary>
    public static ZImageControlNetPluginModel LoadAndCompile(
        IGpuComputeService gpu,
        string controlNetPath,
        int hTok,
        int wTok,
        int paddedSeqLen,
        bool enableCudaGraph = true)
    {
        ArgumentNullException.ThrowIfNull(gpu);
        ArgumentException.ThrowIfNullOrWhiteSpace(controlNetPath);

        // Audit E05: request 3.2 GiB VRAM headroom from host LRU caches before loading the 2.88 GB checkpoint!
        gpu.RequestVramHeadroom(3400UL * 1024UL * 1024UL);
        IGpuWeightStore w = gpu.LoadSafeTensors(controlNetPath);
        var owned = new List<IGpuBuffer>();
        const ulong bf16 = 2UL;

        IGpuBuffer AllocAct(ulong bytes)
        {
            IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, bytes);
            owned.Add(b);
            return b;
        }

        try
        {
            int seqLen = paddedSeqLen;
            IGpuBuffer dControlPatches = AllocAct((ulong)seqLen * PatchDim * bf16);
            IGpuBuffer dAdaIn = AllocAct(256UL * bf16);
            IGpuBuffer dAdaOut = AllocAct(15360UL * bf16);
            IGpuBuffer dZeroShift = AllocAct((ulong)HiddenDim * bf16);
            IGpuBuffer dHidden = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dNorm = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dQ = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dK = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dV = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dAttn = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dProj = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dPostNorm = AllocAct((ulong)seqLen * HiddenDim * bf16);
            IGpuBuffer dW1 = AllocAct((ulong)seqLen * FfnDim * bf16);
            IGpuBuffer dW3 = AllocAct((ulong)seqLen * FfnDim * bf16);
            IGpuBuffer dSwiglu = AllocAct((ulong)seqLen * FfnDim * bf16);
            IGpuBuffer dHintOut = AllocAct((ulong)seqLen * HiddenDim * bf16);

            gpu.CopyH2D<ushort>(dZeroShift, new ushort[HiddenDim]);
            IGpuBuffer dScaleMsa = gpu.Slice(dAdaOut, 0, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMsa = gpu.Slice(dAdaOut, (ulong)HiddenDim * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dScaleMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 2 * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 3 * bf16, (ulong)HiddenDim * bf16);
            owned.Add(dScaleMsa);
            owned.Add(dGateMsa);
            owned.Add(dScaleMlp);
            owned.Add(dGateMlp);

            float[] ropeHost = Build3DRopeCosSin(hTok, wTok, seqLen);
            IGpuBuffer dRope = AllocAct((ulong)ropeHost.Length * sizeof(float));
            gpu.CopyH2D<float>(dRope, ropeHost);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void Bias(IGpuBuffer x, string key, int rows, int cols, int seg)
            {
                if (w.HasWeight(key)) pb.AddAddBias(x, w.GetWeight(key), x, rows, cols, seg);
            }

            void AddBlock(string bp, int seg, bool hasBeforeAfter)
            {
                if (hasBeforeAfter && w.HasWeight($"{bp}.before_proj.weight"))
                {
                    pb.AddGemm(dHidden, w.GetWeight($"{bp}.before_proj.weight"), dProj, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                    Bias(dProj, $"{bp}.before_proj.bias", seqLen, HiddenDim, seg);
                    pb.AddResidual(dHidden, dProj, dHidden, (long)seqLen * HiddenDim, seg);
                }

                pb.AddGemm(dAdaIn, w.GetWeight($"{bp}.adaLN_modulation.0.weight"), dAdaOut, 1, 15360, 256, segmentId: seg);
                Bias(dAdaOut, $"{bp}.adaLN_modulation.0.bias", 1, 15360, seg);
                pb.AddTanh(dGateMsa, dGateMsa, HiddenDim, seg);
                pb.AddTanh(dGateMlp, dGateMlp, HiddenDim, seg);

                pb.AddRmsNorm(dHidden, w.GetWeight($"{bp}.attention_norm1.weight"), dNorm, seqLen, HiddenDim, 1e-5f, dZeroShift, dScaleMsa, seg);
                pb.AddGemm(dNorm, w.GetWeight($"{bp}.attention.to_q.weight"), dQ, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddGemm(dNorm, w.GetWeight($"{bp}.attention.to_k.weight"), dK, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddGemm(dNorm, w.GetWeight($"{bp}.attention.to_v.weight"), dV, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddRmsNorm(dQ, w.GetWeight($"{bp}.attention.norm_q.weight"), dQ, seqLen * NumHeads, HeadDim, 1e-5f, segmentId: seg);
                pb.AddRmsNorm(dK, w.GetWeight($"{bp}.attention.norm_k.weight"), dK, seqLen * NumHeads, HeadDim, 1e-5f, segmentId: seg);
                pb.AddRopeInterleaved(dQ, dRope, dQ, seqLen, NumHeads, HeadDim, seg);
                pb.AddRopeInterleaved(dK, dRope, dK, seqLen, NumHeads, HeadDim, seg);
                pb.AddSdpa(dQ, dK, dV, dAttn, seqLen, NumHeads, HeadDim, seg);
                pb.AddGemm(dAttn, w.GetWeight($"{bp}.attention.to_out.0.weight"), dProj, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.attention_norm2.weight"), dPostNorm, seqLen, HiddenDim, 1e-5f, segmentId: seg);
                pb.AddResidualGate(dHidden, dPostNorm, dGateMsa, dHidden, seqLen, HiddenDim, seg);

                pb.AddRmsNorm(dHidden, w.GetWeight($"{bp}.ffn_norm1.weight"), dNorm, seqLen, HiddenDim, 1e-5f, dZeroShift, dScaleMlp, seg);
                pb.AddGemm(dNorm, w.GetWeight($"{bp}.feed_forward.w1.weight"), dW1, seqLen, FfnDim, HiddenDim, segmentId: seg);
                pb.AddGemm(dNorm, w.GetWeight($"{bp}.feed_forward.w3.weight"), dW3, seqLen, FfnDim, HiddenDim, segmentId: seg);
                pb.AddSwigluPair(dW1, dW3, dSwiglu, (long)seqLen * FfnDim, seg);
                pb.AddGemm(dSwiglu, w.GetWeight($"{bp}.feed_forward.w2.weight"), dProj, seqLen, HiddenDim, FfnDim, segmentId: seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seqLen, HiddenDim, 1e-5f, segmentId: seg);
                pb.AddResidualGate(dHidden, dPostNorm, dGateMlp, dHidden, seqLen, HiddenDim, seg);

                if (hasBeforeAfter && w.HasWeight($"{bp}.after_proj.weight"))
                {
                    pb.AddGemm(dHidden, w.GetWeight($"{bp}.after_proj.weight"), dHintOut, seqLen, HiddenDim, HiddenDim, segmentId: seg);
                    Bias(dHintOut, $"{bp}.after_proj.bias", seqLen, HiddenDim, seg);
                }
            }

            pb.AddGemm(dControlPatches, w.GetWeight("control_all_x_embedder.2-1.weight"), dHidden, seqLen, HiddenDim, PatchDim, segmentId: 0);
            Bias(dHidden, "control_all_x_embedder.2-1.bias", seqLen, HiddenDim, 0);

            for (int r = 0; r < 2; r++) AddBlock($"control_noise_refiner.{r}", 1 + r, hasBeforeAfter: false);
            for (int l = 0; l < 6; l++) AddBlock($"control_layers.{l}", 3 + l, hasBeforeAfter: true);

            IGpuPlan plan = pb.Compile(enableCudaGraph);
            return new ZImageControlNetPluginModel(gpu, w, plan, owned, dControlPatches, dAdaIn, dHintOut, seqLen);
        }
        catch
        {
            foreach (IGpuBuffer b in owned) b.Dispose();
            w.Dispose();
            throw;
        }
    }

    /// <summary>Executes the compiled 8-block CUDA Graph and returns scaled BF16 control hints.</summary>
    public ushort[] ForwardHints(ushort[] controlPatchesBf16, ushort[] adalnInputBf16, float strength = 1.0f) =>
        ForwardHintsScaled(controlPatchesBf16.AsSpan(), adalnInputBf16.AsSpan(), strength);

    /// <summary>Executes the compiled 8-block CUDA Graph and writes scaled BF16 control hints directly into <paramref name="dstHintBf16"/> on GPU (ZERO D2H, ZERO ContextSync, Audit G04).</summary>
    public void ForwardHintsToDevice(
        ReadOnlySpan<ushort> controlPatchesBf16,
        ReadOnlySpan<ushort> adalnInputBf16,
        IGpuBuffer dstHintBf16,
        float strength = 1.0f,
        bool uploadPatches = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (uploadPatches) _gpu.CopyH2D(_dControlPatches, controlPatchesBf16);
        _gpu.CopyH2D(_dAdaIn, adalnInputBf16);
        _plan.Run();
        int count = _seqLen * HiddenDim;
        if (MathF.Abs(strength - 1.0f) > 1e-6f)
        {
            _gpu.SamplerScaleBf16(_dHintOut, dstHintBf16, strength, count);
        }
        else
        {
            _gpu.CopyD2D(dstHintBf16, _dHintOut, (ulong)count * 2UL);
        }
    }

    /// <summary>Executes the compiled 8-block CUDA Graph and returns scaled BF16 control hints.</summary>
    public ushort[] ForwardHintsScaled(ReadOnlySpan<ushort> controlPatchesBf16, ReadOnlySpan<ushort> adalnInputBf16, float strength = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _gpu.CopyH2D(_dControlPatches, controlPatchesBf16);
        _gpu.CopyH2D(_dAdaIn, adalnInputBf16);
        _plan.Run();
        int count = _seqLen * HiddenDim;
        if (MathF.Abs(strength - 1.0f) > 1e-6f)
        {
            _gpu.SamplerScaleBf16(_dHintOut, _dHintOut, strength, count);
        }
        ushort[] hints = new ushort[count];
        _gpu.CopyD2H<ushort>(hints, _dHintOut);
        return hints;
    }

    private static float[] Build3DRopeCosSin(int hTok, int wTok, int seqLen)
    {
        int[] axes = [32, 48, 48];
        double[][] invFreqs = new double[3][];
        for (int a = 0; a < 3; a++)
        {
            int half = axes[a] / 2;
            invFreqs[a] = new double[half];
            for (int i = 0; i < half; i++) invFreqs[a][i] = 1.0 / Math.Pow(256.0, (2.0 * i) / axes[a]);
        }

        float[] table = new float[seqLen * HeadDim];
        for (int s = 0; s < seqLen; s++)
        {
            int idx = Math.Min(s, hTok * wTok - 1);
            int[] coords = [1, idx / wTok, idx % wTok];
            int dst = s * HeadDim;
            for (int a = 0; a < 3; a++)
            {
                int half = axes[a] / 2;
                for (int i = 0; i < half; i++)
                {
                    double ang = coords[a] * invFreqs[a][i];
                    table[dst++] = (float)Math.Cos(ang);
                    table[dst++] = (float)Math.Sin(ang);
                }
            }
        }
        return table;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _plan.Dispose();
        foreach (IGpuBuffer b in _owned) b.Dispose();
        _owned.Clear();
        _weights.Dispose();
    }
}

/// <summary>
/// Production <see cref="IControlNetHintProvider"/> wired directly into <see cref="ZImageApplyDiffsynthControlNetNode"/>
/// so ControlNet Union runs end-to-end through the official plugin's <see cref="IGpuComputeService"/> (Audit F01).
/// </summary>
public sealed class ZImageControlNetPluginHintProvider : IControlNetHintProvider
{
    private readonly IGpuComputeService _gpu;
    private readonly string _patchPath;
    private ZImageControlNetPluginModel? _cachedModel;
    private (int HTok, int WTok, int PaddedSeq) _cachedShape;
    private LatentPayload? _uploadedLatentRef;
    private bool _disposed;

    /// <summary>Creates a production ControlNet Union hint provider backed by <see cref="ZImageControlNetPluginModel"/>.</summary>
    public ZImageControlNetPluginHintProvider(IGpuComputeService gpu, string patchPath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _patchPath = patchPath ?? throw new ArgumentNullException(nameof(patchPath));
    }

    /// <inheritdoc />
    public string PatchPath => _patchPath;

    private ZImageControlNetPluginModel EnsureModel(LatentPayload controlLatent, int paddedSeqLen, out bool shapeChanged)
    {
        int hTok = Math.Max(1, controlLatent.Height / 2);
        int wTok = Math.Max(1, controlLatent.Width / 2);
        var shape = (hTok, wTok, paddedSeqLen);
        shapeChanged = _cachedModel is null || _cachedShape != shape;
        if (shapeChanged)
        {
            _cachedModel?.Dispose();
            _cachedModel = ZImageControlNetPluginModel.LoadAndCompile(_gpu, _patchPath, hTok, wTok, paddedSeqLen, enableCudaGraph: true);
            _cachedShape = shape;
            _uploadedLatentRef = null;
        }
        return _cachedModel!;
    }

    /// <inheritdoc />
    public void ComputeHintsOnDevice(
        IGpuComputeService gpu,
        LatentPayload controlLatent,
        IGpuBuffer dstHintBf16,
        int paddedSeqLen,
        float sigma,
        float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(controlLatent);
        ArgumentNullException.ThrowIfNull(dstHintBf16);

        ZImageControlNetPluginModel model = EnsureModel(controlLatent, paddedSeqLen, out bool shapeChanged);
        bool needUpload = shapeChanged || !ReferenceEquals(_uploadedLatentRef, controlLatent);
        ushort[] patches = needUpload
            ? PatchifyControlLatent(controlLatent.Data, controlLatent.Height, controlLatent.Width, paddedSeqLen)
            : [];
        ushort[] adaIn = BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f);
        model.ForwardHintsToDevice(patches, adaIn, dstHintBf16, strength, uploadPatches: needUpload);
        _uploadedLatentRef = controlLatent;
    }

    /// <inheritdoc />
    public ushort[] ComputeHints(LatentPayload controlLatent, int paddedSeqLen, float sigma, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(controlLatent);

        ZImageControlNetPluginModel model = EnsureModel(controlLatent, paddedSeqLen, out _);
        ushort[] patches = PatchifyControlLatent(controlLatent.Data, controlLatent.Height, controlLatent.Width, paddedSeqLen);
        ushort[] adaIn = BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f);
        return model.ForwardHintsScaled(patches, adaIn, strength);
    }

    private static ushort[] PatchifyControlLatent(ReadOnlySpan<float> nchw, int latH, int latW, int paddedSeqLen)
    {
        int hTok = latH / 2, wTok = latW / 2;
        ushort[] patches = new ushort[paddedSeqLen * ZImageControlNetPluginModel.PatchDim];
        for (int ht = 0; ht < hTok; ht++)
            for (int wt = 0; wt < wTok; wt++)
            {
                int dstBase = (ht * wTok + wt) * ZImageControlNetPluginModel.PatchDim;
                int idx = 0;
                for (int c = 0; c < 16; c++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                        {
                            float v = nchw[(c * latH + ht * 2 + dy) * latW + wt * 2 + dx];
                            patches[dstBase + idx++] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
                        }
            }
        return patches;
    }

    private static ushort[] BuildSinusoidalTimestepBf16(float t)
    {
        const int dim = 256, half = 128;
        ushort[] dst = new ushort[dim];
        double logMax = Math.Log(10000.0);
        for (int i = 0; i < half; i++)
        {
            double arg = t * Math.Exp(-logMax * i / half);
            dst[i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Cos(arg)) >> 16);
            dst[half + i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Sin(arg)) >> 16);
        }
        return dst;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _cachedModel?.Dispose();
        _cachedModel = null;
    }
}
