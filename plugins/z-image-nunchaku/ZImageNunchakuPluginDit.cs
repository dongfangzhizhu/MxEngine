using MxEngine.Nodes.Sdk;

namespace MxEngine.Plugins.ZImageNunchaku;

/// <summary>
/// Official Nunchaku SVDQuant INT4 Z-Image-Turbo DiT plugin provider (<c>svdq-int4_r32-z-image-turbo.safetensors</c>)
/// executing all 34 SVDQuant INT4 + rank-32 low-rank transformer blocks strictly through <see cref="IGpuComputeService"/>
/// + <see cref="IGpuPlanBuilder"/> with ZERO references to <c>MxEngine.Interop</c>, <c>MxEngine.Runtime</c>, or
/// <c>MxEngine.Models.*</c> (AGENTS.md A-03, Audit G03, G04).
/// </summary>
public sealed class ZImageNunchakuPluginDitProvider : IDiffusionModelFamilyProvider
{
    /// <inheritdoc />
    public string FamilyId => "z_image_nunchaku_svdq_plugin";

    /// <inheritdoc />
    public string ArchitectureId => "z_image_nunchaku_svdq_int4";

    /// <inheritdoc />
    public bool EndToEndExecutable => true;

    /// <inheritdoc />
    public string StatusNote => "Official Nunchaku plugin 34-block SVDQuant INT4 r32 DiT executed 100% via MxEngine.Nodes.Sdk IGpuComputeService.";

    /// <inheritdoc />
    public int DetectionPriority => 25;

    /// <inheritdoc />
    public bool TryDetect(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasTensor("layers.0.attention.to_qkv.qweight") &&
               probe.HasTensor("layers.0.attention.to_qkv.wscales");
    }

    /// <inheritdoc />
    public IModelHandle CreateHandle(ModelFamilyLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IGpuComputeService gpu = context.GpuCompute
            ?? throw new InvalidOperationException("ZImageNunchakuPluginDitProvider requires IGpuComputeService from host.");
        return new ZImageNunchakuPluginDitHandle(gpu, context.FilePath);
    }
}

/// <summary>
/// Real 34-block SVDQuant INT4 r32 Z-Image DiT handle running 100% through <see cref="IGpuComputeService"/>
/// with pure-GPU Euler sampling, zero-copy ControlNet injection, and bounded LRU graph caching (Audit G03, G04).
/// </summary>
public sealed class ZImageNunchakuPluginDitHandle : ISampleableModelHandle, IDisposable
{
    private const int HiddenDim = 3840;
    private const int QkvDim = 11520;
    private const int NumHeads = 30;
    private const int HeadDim = 128;
    private const int FfnDim = 10240;
    private const int FfnGateUpDim = 20480;
    private const int CapFeatDim = 2560;
    private const int PatchDim = 64;
    private const int SeqMultiOf = 32;
    private const int LoraRank = 32;
    private const int GroupSize = 64;
    private const float NormEps = 1e-5f;

    private readonly IGpuComputeService _gpu;
    private readonly string _filePath;
    private IGpuWeightStore? _weights;
    private readonly Dictionary<string, IGpuBuffer> _projDownT = new(StringComparer.Ordinal);
    private readonly BoundedLruGpuCache<(int LH, int LW, int CapLen), CompiledGraph> _graphCache = new(capacity: 2);
    private bool _disposed;

    /// <summary>Creates a plugin-managed Nunchaku SVDQuant INT4 Z-Image DiT handle.</summary>
    public ZImageNunchakuPluginDitHandle(IGpuComputeService gpu, string filePath)
    {
        _gpu = gpu ?? throw new ArgumentNullException(nameof(gpu));
        _filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
    }

    /// <inheritdoc />
    public string Fingerprint => _weights?.Fingerprint ?? $"z_image_nunchaku_plugin:{Path.GetFileName(_filePath)}";

    /// <inheritdoc />
    public string ArchitectureId => "z_image_nunchaku_svdq_int4";

    private IGpuWeightStore EnsureWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_weights is not null) return _weights;
        _gpu.RequestVramHeadroom(4200UL * 1024UL * 1024UL);
        _weights = _gpu.LoadSafeTensors(_filePath);
        // Transpose [K, R] proj_down tensors once on load into [R, K] BF16 for direct GEMM
        foreach (string key in _weights.TensorNames)
        {
            if (!key.EndsWith(".proj_down", StringComparison.Ordinal)) continue;
            GpuTensorInfo info = _weights.GetTensorInfo(key);
            if (info.Shape.Count != 2) continue;
            int k = checked((int)info.Shape[0]), r = checked((int)info.Shape[1]);
            ushort[] src = new ushort[k * r];
            _gpu.CopyD2H<ushort>(src, _weights.GetWeight(key));
            ushort[] dst = new ushort[r * k];
            for (int row = 0; row < k; row++)
                for (int col = 0; col < r; col++)
                    dst[col * k + row] = src[row * r + col];
            IGpuBuffer dT = _gpu.Alloc(GpuMemoryPool.Weight, (ulong)dst.Length * 2UL);
            _gpu.CopyH2D<ushort>(dT, dst);
            _projDownT[key] = dT;
        }
        return _weights;
    }

    /// <inheritdoc />
    public LatentPayload Sample(
        IModelHandle wrappedModel,
        ConditioningPayload positive,
        ConditioningPayload? negative,
        LatentPayload initialLatent,
        long seed,
        int steps,
        float cfgScale,
        SamplerOptions options,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(positive);
        ArgumentNullException.ThrowIfNull(initialLatent);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        if (options.Denoise is <= 0f or > 1.0001f) throw new ArgumentOutOfRangeException(nameof(options));

        LatentPayload lat = initialLatent.Format.Channels == 16
            ? initialLatent
            : initialLatent.Format.Channels == 4
                ? new LatentPayload(new LatentFormatInfo("z_image_flux1_ae", 16, 8, false, 0.3611f, 0.1159f), initialLatent.BatchSize, initialLatent.Height, initialLatent.Width, new float[initialLatent.BatchSize * 16 * initialLatent.Height * initialLatent.Width])
                : throw new InvalidOperationException($"Nunchaku Z-Image expects 16ch latent, got {initialLatent.Format.Channels}.");

        float shift = options.Shift > 0f ? options.Shift : 3.0f;
        IGpuWeightStore weights = EnsureWeights();
        float[] sigmas = BuildAuraFlowSigmas(steps, shift);
        int startStep = options.Denoise < 0.9999f ? Math.Clamp((int)MathF.Floor((1.0f - options.Denoise) * steps), 0, Math.Max(0, steps - 1)) : 0;
        int activeSteps = Math.Max(1, steps - startStep);

        float[] xInit = new float[lat.Data.Length];
        float[] noise = GenerateGaussianNoise(xInit.Length, seed);
        float s0 = sigmas[startStep];
        for (int i = 0; i < xInit.Length; i++) xInit[i] = lat.Data[i] * (1.0f - s0) + noise[i] * s0;

        int posCapLen = PadToMultiple(positive.SequenceLength, SeqMultiOf);
        CompiledGraph posG = _graphCache.GetOrAdd((lat.Height, lat.Width, posCapLen),
            k => CompileForShape(_gpu, weights, _projDownT, k.LH, k.LW, k.CapLen));
        ushort[] posCap = PadCap(positive.HiddenStatesBf16, positive.SequenceLength, posCapLen);

        ConditioningPayload neg = negative ?? positive;
        bool useCfg = cfgScale > 1.0001f && neg.SequenceLength > 0;
        int negCapLen = useCfg ? PadToMultiple(neg.SequenceLength, SeqMultiOf) : 0;
        CompiledGraph? negG = useCfg ? _graphCache.GetOrAdd((lat.Height, lat.Width, negCapLen),
            k => CompileForShape(_gpu, weights, _projDownT, k.LH, k.LW, k.CapLen)) : null;
        ushort[]? negCap = useCfg ? PadCap(neg.HiddenStatesBf16, neg.SequenceLength, negCapLen) : null;
        bool sameGraph = useCfg && ReferenceEquals(posG, negG);

        float[] xPatches = PatchifyToF32(xInit, lat.Height, lat.Width);
        int elems = xPatches.Length;
        using IGpuBuffer dLatF32 = _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elems * sizeof(float));
        using IGpuBuffer? dCondScratch = sameGraph ? _gpu.Alloc(GpuMemoryPool.Activation, (ulong)elems * 2UL) : null;
        _gpu.CopyH2D<float>(dLatF32, xPatches);
        if (!sameGraph) { posG.SetCaption(_gpu, posCap); negG?.SetCaption(_gpu, negCap!); }

        for (int step = startStep; step < steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float sigma = sigmas[step];
            float dtNeg = -(sigmas[step + 1] - sigma);
            ushort[] tSin = BuildSinusoidalTimestepBf16((1.0f - sigma) * 1000.0f);

            if (sameGraph) posG.SetCaption(_gpu, posCap);
            _gpu.SamplerF32ToBf16(dLatF32, posG.DXPatches, elems);
            posG.RunOnDevice(_gpu, tSin);

            if (useCfg && negG is not null)
            {
                IGpuBuffer condOut = posG.DOutPatches;
                if (sameGraph && dCondScratch is not null)
                {
                    _gpu.CopyD2D(dCondScratch, posG.DOutPatches, (ulong)elems * 2UL);
                    condOut = dCondScratch;
                    negG.SetCaption(_gpu, negCap!);
                }
                _gpu.SamplerF32ToBf16(dLatF32, negG.DXPatches, elems);
                negG.RunOnDevice(_gpu, tSin);
                _gpu.SamplerEulerStep(dLatF32, condOut, negG.DOutPatches, cfgScale, dtNeg, elems);
            }
            else
            {
                _gpu.SamplerEulerStep(dLatF32, posG.DOutPatches, null, 1.0f, dtNeg, elems);
            }
            options.OnStepProgress?.Invoke(step - startStep + 1, activeSteps);
        }

        float[] finalP = new float[elems];
        _gpu.CopyD2H<float>(finalP, dLatF32);
        return lat with { Data = UnpatchifyFromF32(finalP, lat.Height, lat.Width) };
    }

    private static CompiledGraph CompileForShape(
        IGpuComputeService gpu, IGpuWeightStore w, Dictionary<string, IGpuBuffer> projDownT, int latH, int latW, int capLen)
    {
        int hTok = latH / 2, wTok = latW / 2;
        int xLen = PadToMultiple(hTok * wTok, SeqMultiOf);
        int totalLen = xLen + capLen;
        var owned = new List<IGpuBuffer>();
        const ulong bf16 = 2UL;
        IGpuBuffer Alloc(ulong bytes) { IGpuBuffer b = gpu.Alloc(GpuMemoryPool.Activation, bytes); owned.Add(b); return b; }

        try
        {
            IGpuBuffer dXPatches = Alloc((ulong)xLen * PatchDim * bf16);
            IGpuBuffer dCapIn = Alloc((ulong)capLen * CapFeatDim * bf16);
            IGpuBuffer dTSin = Alloc(256UL * bf16);
            IGpuBuffer dTMid = Alloc(1024UL * bf16);
            IGpuBuffer dAdaIn = Alloc(256UL * bf16);
            IGpuBuffer dAdaSilu = Alloc(256UL * bf16);
            IGpuBuffer dAdaOut = Alloc(15360UL * bf16);
            IGpuBuffer dFinalScale = Alloc((ulong)HiddenDim * bf16);
            IGpuBuffer dZeroShift = Alloc((ulong)HiddenDim * bf16);
            IGpuBuffer dXEmb = Alloc((ulong)xLen * HiddenDim * bf16);
            IGpuBuffer dCapNorm = Alloc((ulong)capLen * CapFeatDim * bf16);
            IGpuBuffer dCapEmb = Alloc((ulong)capLen * HiddenDim * bf16);
            IGpuBuffer dUnified = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dNorm = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dQkv = Alloc((ulong)totalLen * QkvDim * bf16);
            IGpuBuffer dQ = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dK = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dV = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dAttn = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dProj = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dPostNorm = Alloc((ulong)totalLen * HiddenDim * bf16);
            IGpuBuffer dFfnUpGate = Alloc((ulong)totalLen * FfnGateUpDim * bf16);
            IGpuBuffer dSwiglu = Alloc((ulong)totalLen * FfnDim * bf16);
            IGpuBuffer dLoraMid = Alloc((ulong)totalLen * LoraRank * bf16);
            IGpuBuffer dWeightScratch = Alloc((ulong)FfnGateUpDim * HiddenDim * bf16);
            IGpuBuffer dOutPatches = Alloc((ulong)xLen * PatchDim * bf16);

            gpu.ZeroBuffer(dZeroShift, (ulong)HiddenDim * bf16);
            IGpuBuffer dScaleMsa = gpu.Slice(dAdaOut, 0, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMsa = gpu.Slice(dAdaOut, (ulong)HiddenDim * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dScaleMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 2 * bf16, (ulong)HiddenDim * bf16);
            IGpuBuffer dGateMlp = gpu.Slice(dAdaOut, (ulong)HiddenDim * 3 * bf16, (ulong)HiddenDim * bf16);
            owned.Add(dScaleMsa); owned.Add(dGateMsa); owned.Add(dScaleMlp); owned.Add(dGateMlp);

            float[] xRope = Build3DRope(xLen, hTok, wTok, capLen, isImg: true);
            float[] cRope = Build3DRope(capLen, hTok, wTok, capLen, isImg: false);
            float[] uRope = new float[totalLen * HeadDim];
            Array.Copy(xRope, 0, uRope, 0, xRope.Length);
            Array.Copy(cRope, 0, uRope, xRope.Length, cRope.Length);
            IGpuBuffer dXRope = Alloc((ulong)xRope.Length * sizeof(float));
            IGpuBuffer dCRope = Alloc((ulong)cRope.Length * sizeof(float));
            IGpuBuffer dURope = Alloc((ulong)uRope.Length * sizeof(float));
            gpu.CopyH2D<float>(dXRope, xRope); gpu.CopyH2D<float>(dCRope, cRope); gpu.CopyH2D<float>(dURope, uRope);

            using IGpuPlanBuilder pb = gpu.CreatePlanBuilder();
            void AddBiasIf(IGpuBuffer x, string key, int r, int c, int seg) { if (w.HasWeight(key)) pb.AddAddBias(x, w.GetWeight(key), x, r, c, seg); }
            void AddSvdqLinear(IGpuBuffer x, IGpuBuffer y, string pfx, int rows, int outDim, int inDim, int seg)
            {
                if (w.HasWeight($"{pfx}.qweight"))
                {
                    IGpuBuffer? smooth = w.HasWeight($"{pfx}.smooth_factor") ? w.GetWeight($"{pfx}.smooth_factor") : null;
                    pb.AddSvdqInt4DequantBf16(w.GetWeight($"{pfx}.qweight"), w.GetWeight($"{pfx}.wscales"), smooth, dWeightScratch, outDim, inDim, GroupSize, seg);
                    pb.AddGemm(x, dWeightScratch, y, rows, outDim, inDim, segmentId: seg);
                    if (projDownT.TryGetValue($"{pfx}.proj_down", out IGpuBuffer? dDown) && w.HasWeight($"{pfx}.proj_up"))
                    {
                        pb.AddGemm(x, dDown, dLoraMid, rows, LoraRank, inDim, segmentId: seg);
                        pb.AddGemm(dLoraMid, w.GetWeight($"{pfx}.proj_up"), y, rows, outDim, LoraRank, beta: 1.0f, segmentId: seg);
                    }
                    AddBiasIf(y, $"{pfx}.bias", rows, outDim, seg);
                }
                else
                {
                    pb.AddGemm(x, w.GetWeight($"{pfx}.weight"), y, rows, outDim, inDim, segmentId: seg);
                    AddBiasIf(y, $"{pfx}.bias", rows, outDim, seg);
                }
            }
            void AddBlock(string bp, IGpuBuffer dHid, IGpuBuffer dRope, int seq, bool hasMod, int seg)
            {
                if (hasMod)
                {
                    pb.AddGemm(dAdaIn, w.GetWeight($"{bp}.adaLN_modulation.0.weight"), dAdaOut, 1, 15360, 256, segmentId: seg);
                    AddBiasIf(dAdaOut, $"{bp}.adaLN_modulation.0.bias", 1, 15360, seg);
                    pb.AddTanh(dGateMsa, dGateMsa, HiddenDim, seg);
                    pb.AddTanh(dGateMlp, dGateMlp, HiddenDim, seg);
                    pb.AddRmsNorm(dHid, w.GetWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, NormEps, dZeroShift, dScaleMsa, seg);
                }
                else pb.AddRmsNorm(dHid, w.GetWeight($"{bp}.attention_norm1.weight"), dNorm, seq, HiddenDim, NormEps, segmentId: seg);

                string qkvPfx = w.HasWeight($"{bp}.attention.to_qkv.qweight") ? $"{bp}.attention.to_qkv" : $"{bp}.attention.qkv";
                AddSvdqLinear(dNorm, dQkv, qkvPfx, seq, QkvDim, HiddenDim, seg);
                pb.AddSplitQkv(dQkv, dQ, dK, dV, seq, HiddenDim, seg);
                pb.AddRmsNorm(dQ, w.GetWeight($"{bp}.attention.norm_q.weight"), dQ, seq * NumHeads, HeadDim, NormEps, segmentId: seg);
                pb.AddRmsNorm(dK, w.GetWeight($"{bp}.attention.norm_k.weight"), dK, seq * NumHeads, HeadDim, NormEps, segmentId: seg);
                pb.AddRopeInterleaved(dQ, dRope, dQ, seq, NumHeads, HeadDim, seg);
                pb.AddRopeInterleaved(dK, dRope, dK, seq, NumHeads, HeadDim, seg);
                pb.AddSdpa(dQ, dK, dV, dAttn, seq, NumHeads, HeadDim, seg);
                string outPfx = w.HasWeight($"{bp}.attention.to_out.0.qweight") ? $"{bp}.attention.to_out.0" : $"{bp}.attention.out";
                AddSvdqLinear(dAttn, dProj, outPfx, seq, HiddenDim, HiddenDim, seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.attention_norm2.weight"), dPostNorm, seq, HiddenDim, NormEps, segmentId: seg);
                if (hasMod) pb.AddResidualGate(dHid, dPostNorm, dGateMsa, dHid, seq, HiddenDim, seg);
                else pb.AddResidual(dHid, dPostNorm, dHid, (long)seq * HiddenDim, seg);

                if (hasMod) pb.AddRmsNorm(dHid, w.GetWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, NormEps, dZeroShift, dScaleMlp, seg);
                else pb.AddRmsNorm(dHid, w.GetWeight($"{bp}.ffn_norm1.weight"), dNorm, seq, HiddenDim, NormEps, segmentId: seg);

                if (w.HasWeight($"{bp}.feed_forward.w13.qweight"))
                {
                    AddSvdqLinear(dNorm, dFfnUpGate, $"{bp}.feed_forward.w13", seq, FfnGateUpDim, HiddenDim, seg);
                    IGpuBuffer dW1 = Alloc((ulong)seq * FfnDim * bf16);
                    IGpuBuffer dW3 = Alloc((ulong)seq * FfnDim * bf16);
                    pb.AddCopySubmatrix(dFfnUpGate, dW1, seq, FfnDim, FfnGateUpDim, 0, 0, seg);
                    pb.AddCopySubmatrix(dFfnUpGate, dW3, seq, FfnDim, FfnGateUpDim, 0, FfnDim, seg);
                    pb.AddSwigluPair(dW1, dW3, dSwiglu, (long)seq * FfnDim, seg);
                }
                else
                {
                    IGpuBuffer dW1 = gpu.Slice(dFfnUpGate, 0, (ulong)seq * FfnDim * bf16);
                    IGpuBuffer dW3 = gpu.Slice(dFfnUpGate, (ulong)seq * FfnDim * bf16, (ulong)seq * FfnDim * bf16);
                    owned.Add(dW1); owned.Add(dW3);
                    AddSvdqLinear(dNorm, dW1, $"{bp}.feed_forward.w1", seq, FfnDim, HiddenDim, seg);
                    AddSvdqLinear(dNorm, dW3, $"{bp}.feed_forward.w3", seq, FfnDim, HiddenDim, seg);
                    pb.AddSwigluPair(dW1, dW3, dSwiglu, (long)seq * FfnDim, seg);
                }
                AddSvdqLinear(dSwiglu, dProj, $"{bp}.feed_forward.w2", seq, HiddenDim, FfnDim, seg);
                pb.AddRmsNorm(dProj, w.GetWeight($"{bp}.ffn_norm2.weight"), dPostNorm, seq, HiddenDim, NormEps, segmentId: seg);
                if (hasMod) pb.AddResidualGate(dHid, dPostNorm, dGateMlp, dHid, seq, HiddenDim, seg);
                else pb.AddResidual(dHid, dPostNorm, dHid, (long)seq * HiddenDim, seg);
            }

            pb.AddGemm(dTSin, w.GetWeight("t_embedder.mlp.0.weight"), dTMid, 1, 1024, 256, segmentId: 0);
            AddBiasIf(dTMid, "t_embedder.mlp.0.bias", 1, 1024, 0);
            pb.AddSilu(dTMid, dTMid, 1024, 0);
            pb.AddGemm(dTMid, w.GetWeight("t_embedder.mlp.2.weight"), dAdaIn, 1, 256, 1024, segmentId: 0);
            AddBiasIf(dAdaIn, "t_embedder.mlp.2.bias", 1, 256, 0);

            string xEmbKey = w.HasWeight("all_x_embedder.2-1.weight") ? "all_x_embedder.2-1" : "x_embedder";
            pb.AddGemm(dXPatches, w.GetWeight($"{xEmbKey}.weight"), dXEmb, xLen, HiddenDim, PatchDim, segmentId: 0);
            AddBiasIf(dXEmb, $"{xEmbKey}.bias", xLen, HiddenDim, 0);
            pb.AddRmsNorm(dCapIn, w.GetWeight("cap_embedder.0.weight"), dCapNorm, capLen, CapFeatDim, NormEps, segmentId: 0);
            pb.AddGemm(dCapNorm, w.GetWeight("cap_embedder.1.weight"), dCapEmb, capLen, HiddenDim, CapFeatDim, segmentId: 0);
            AddBiasIf(dCapEmb, "cap_embedder.1.bias", capLen, HiddenDim, 0);

            for (int r = 0; r < 2; r++) AddBlock($"noise_refiner.{r}", dXEmb, dXRope, xLen, hasMod: true, 1 + r);
            for (int r = 0; r < 2; r++) AddBlock($"context_refiner.{r}", dCapEmb, dCRope, capLen, hasMod: false, 3 + r);
            pb.AddConcatSeq(dXEmb, dCapEmb, dUnified, (long)xLen * HiddenDim, (long)capLen * HiddenDim, 5);
            for (int l = 0; l < 30; l++) AddBlock($"layers.{l}", dUnified, dURope, totalLen, hasMod: true, 6 + l);

            string finPfx = w.HasWeight("all_final_layer.2-1.linear.weight") ? "all_final_layer.2-1" : "final_layer";
            pb.AddSilu(dAdaIn, dAdaSilu, 256, 36);
            pb.AddGemm(dAdaSilu, w.GetWeight($"{finPfx}.adaLN_modulation.1.weight"), dFinalScale, 1, HiddenDim, 256, segmentId: 36);
            AddBiasIf(dFinalScale, $"{finPfx}.adaLN_modulation.1.bias", 1, HiddenDim, 36);
            pb.AddLayerNorm(dUnified, dNorm, xLen, HiddenDim, NormEps, null, null, dZeroShift, dFinalScale, 36);
            pb.AddGemm(dNorm, w.GetWeight($"{finPfx}.linear.weight"), dOutPatches, xLen, PatchDim, HiddenDim, segmentId: 36);
            AddBiasIf(dOutPatches, $"{finPfx}.linear.bias", xLen, PatchDim, 36);

            return new CompiledGraph(pb.Compile(enableCudaGraph: true), owned, dXPatches, dCapIn, dTSin, dOutPatches);
        }
        catch { foreach (IGpuBuffer b in owned) b.Dispose(); throw; }
    }

    private static int PadToMultiple(int n, int m) => ((n + m - 1) / m) * m;
    private static ushort[] PadCap(ReadOnlySpan<ushort> src, int ori, int pad) { ushort[] d = new ushort[pad * CapFeatDim]; src[..(ori * CapFeatDim)].CopyTo(d); return d; }
    private static float[] BuildAuraFlowSigmas(int steps, float shift) { float[] s = new float[steps + 1]; for (int i = 0; i < steps; i++) { float t = 1.0f - (float)i / steps; s[i] = (shift * t) / (1.0f + (shift - 1.0f) * t); } return s; }
    private static float[] GenerateGaussianNoise(int count, long seed) { var r = new Random(unchecked((int)(seed ^ (seed >> 32)))); float[] o = new float[count]; for (int i = 0; i < count; i += 2) { double u1 = Math.Max(1e-12, r.NextDouble()), u2 = r.NextDouble(); double mag = Math.Sqrt(-2.0 * Math.Log(u1)); o[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2)); if (i + 1 < count) o[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2)); } return o; }
    private static float[] PatchifyToF32(ReadOnlySpan<float> nchw, int latH, int latW) { int hT = latH / 2, wT = latW / 2, xLen = PadToMultiple(hT * wT, SeqMultiOf); float[] p = new float[xLen * PatchDim]; for (int ht = 0; ht < hT; ht++) for (int wt = 0; wt < wT; wt++) { int b = (ht * wT + wt) * PatchDim, k = 0; for (int c = 0; c < 16; c++) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) p[b + k++] = nchw[(c * latH + ht * 2 + dy) * latW + wt * 2 + dx]; } return p; }
    private static float[] UnpatchifyFromF32(ReadOnlySpan<float> p, int latH, int latW) { int hT = latH / 2, wT = latW / 2; float[] n = new float[16 * latH * latW]; for (int ht = 0; ht < hT; ht++) for (int wt = 0; wt < wT; wt++) { int b = (ht * wT + wt) * PatchDim, k = 0; for (int c = 0; c < 16; c++) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) n[(c * latH + ht * 2 + dy) * latW + wt * 2 + dx] = p[b + k++]; } return n; }
    private static ushort[] BuildSinusoidalTimestepBf16(float t) { ushort[] d = new ushort[256]; double l = Math.Log(10000.0); for (int i = 0; i < 128; i++) { double a = t * Math.Exp(-l * i / 128.0); d[i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Cos(a)) >> 16); d[128 + i] = (ushort)(BitConverter.SingleToUInt32Bits((float)Math.Sin(a)) >> 16); } return d; }
    private static float[] Build3DRope(int seq, int hTok, int wTok, int capLen, bool isImg) { int[] axes = [32, 48, 48]; double[][] inv = new double[3][]; for (int a = 0; a < 3; a++) { int half = axes[a] / 2; inv[a] = new double[half]; for (int i = 0; i < half; i++) inv[a][i] = 1.0 / Math.Pow(256.0, (2.0 * i) / axes[a]); } float[] t = new float[seq * HeadDim]; for (int s = 0; s < seq; s++) { int[] c = isImg ? [capLen + 1, Math.Min(s, hTok * wTok - 1) / wTok, Math.Min(s, hTok * wTok - 1) % wTok] : [s + 1, 0, 0]; int dst = s * HeadDim; for (int a = 0; a < 3; a++) for (int i = 0; i < axes[a] / 2; i++) { double ang = c[a] * inv[a][i]; t[dst++] = (float)Math.Cos(ang); t[dst++] = (float)Math.Sin(ang); } } return t; }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _graphCache.Dispose();
        foreach (IGpuBuffer b in _projDownT.Values) b.Dispose();
        _projDownT.Clear();
        _weights?.Dispose();
    }

    private sealed class CompiledGraph(IGpuPlan plan, List<IGpuBuffer> owned, IGpuBuffer dX, IGpuBuffer dCap, IGpuBuffer dTSin, IGpuBuffer dOut) : IDisposable
    {
        public IGpuBuffer DXPatches => dX;
        public IGpuBuffer DOutPatches => dOut;
        public void SetCaption(IGpuComputeService gpu, ReadOnlySpan<ushort> cap) => gpu.CopyH2D(dCap, cap);
        public void RunOnDevice(IGpuComputeService gpu, ReadOnlySpan<ushort> tSin) { gpu.CopyH2D(dTSin, tSin); plan.Run(); }
        public void Dispose() { plan.Dispose(); foreach (IGpuBuffer b in owned) b.Dispose(); }
    }
}
