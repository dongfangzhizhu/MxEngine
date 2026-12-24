using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.MiniMaxH3;

/// <summary>
/// Generates the HyperFlow Flash sigma schedule (default 6 steps: 4 speed, 6 balanced, 8 quality)
/// matching MiniMax-H3-V8 <c>HyperFlowSigmas</c> (AGENTS.md A-03, A-20).
/// </summary>
public sealed class HyperFlowSigmasNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "minimax.hyperflow_sigmas";
    /// <inheritdoc />
    public override string DisplayName => "HyperFlow Sigmas";
    /// <inheritdoc />
    public override string Category => "MiniMax H3";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("steps", PortTypes.WholeNumber, Optional: true, DefaultValue: 6L),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("sigmas", PortTypes.Sigmas)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        int steps = context.TryGetInput("steps", out long s) && s > 0 ? (int)Math.Clamp(s, 1, 64) : 6;
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float t = 1.0f - (float)i / steps;
            // HyperFlow Flash shifted schedule (shift ~ 3.0)
            sigmas[i] = (3.0f * t) / (1.0f + 2.0f * t);
        }
        sigmas[steps] = 0.0f;
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["sigmas"] = new SigmasPayload(sigmas),
        };
    }
}

/// <summary>
/// MiniMax-H3 First/Last-Frame to Video+Audio conditioning + empty-latent initializer (<c>MiniMaxH3ImageToVideo</c>, FL2VA).
/// Emits zero-initialized empty video/audio latents plus conditioning metadata; it does not run diffusion sampling itself.
/// </summary>
public sealed class MiniMaxH3ImageToVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "minimax.image_to_video";
    /// <inheritdoc />
    public override string DisplayName => "MiniMax H3 Image Conditioning + Empty Latents (FL2VA)";
    /// <inheritdoc />
    public override string Category => "MiniMax H3";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("vae", PortTypes.Vae),
        new("first_frame", PortTypes.Image),
        new("last_frame", PortTypes.Image, Optional: true),
        new("width", PortTypes.WholeNumber, Optional: true, DefaultValue: 1344, ValueKind: PortValueKinds.WideInteger),
        new("height", PortTypes.WholeNumber, Optional: true, DefaultValue: 768, ValueKind: PortValueKinds.WideInteger),
        new("length", PortTypes.WholeNumber, Optional: true, DefaultValue: 124, ValueKind: PortValueKinds.WideInteger),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("video_latent", PortTypes.Latent),
        new("audio_latent", PortTypes.Latent),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload firstFrame = context.GetInput<ImagePayload>("first_frame");
        ImagePayload? lastFrame = context.TryGetInput("last_frame", out ImagePayload lf) ? lf : null;

        int width = context.TryGetInput("width", out long w) && w > 0 ? (int)w : 1344;
        int height = context.TryGetInput("height", out long h) && h > 0 ? (int)h : 768;
        int frames = context.TryGetInput("length", out long l) && l > 0 ? (int)l : 124;

        int tLat = Math.Max(1, (frames + 3) / 4);
        int hLat = Math.Max(1, height / 16);
        int wLat = Math.Max(1, width / 16);

        var videoFmt = new LatentFormatInfo("minimax-h3-solvae", Channels: 24, SpatialDownsampleFactor: 16, HasTemporalDimension: true);
        var audioFmt = new LatentFormatInfo("minimax-h3-audiovae", Channels: 32, SpatialDownsampleFactor: 1, HasTemporalDimension: true);

        var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["first_frame"] = firstFrame,
            ["last_frame"] = lastFrame,
            ["vae_fingerprint"] = vae.Fingerprint,
            ["mode"] = "fl2va",
        };

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = pos with { Metadata = meta },
            ["video_latent"] = new LatentPayload(videoFmt, tLat, hLat, wLat, new float[24 * tLat * hLat * wLat]),
            ["audio_latent"] = new LatentPayload(audioFmt, tLat, 1, 1, new float[32 * tLat]),
        };
    }
}

/// <summary>
/// MiniMax-H3 Multi-Reference Images (+ optional Audio) to Video+Audio conditioning + empty-latent initializer
/// (<c>MiniMaxH3ReferenceToVideo</c>, Ref2VA). It does not run diffusion sampling itself.
/// </summary>
public sealed class MiniMaxH3ReferenceToVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "minimax.reference_to_video";
    /// <inheritdoc />
    public override string DisplayName => "MiniMax H3 Reference Conditioning + Empty Latents (Ref2VA)";
    /// <inheritdoc />
    public override string Category => "MiniMax H3";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("vae", PortTypes.Vae),
        new("ref_image_1", PortTypes.Image),
        new("ref_image_2", PortTypes.Image, Optional: true),
        new("ref_audio", PortTypes.Audio, Optional: true),
        new("width", PortTypes.WholeNumber, Optional: true, DefaultValue: 1344, ValueKind: PortValueKinds.WideInteger),
        new("height", PortTypes.WholeNumber, Optional: true, DefaultValue: 768, ValueKind: PortValueKinds.WideInteger),
        new("length", PortTypes.WholeNumber, Optional: true, DefaultValue: 124, ValueKind: PortValueKinds.WideInteger),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("video_latent", PortTypes.Latent),
        new("audio_latent", PortTypes.Latent),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload refImage1 = context.GetInput<ImagePayload>("ref_image_1");
        ImagePayload? refImage2 = context.TryGetInput("ref_image_2", out ImagePayload r2) ? r2 : null;
        AudioPayload? refAudio = context.TryGetInput("ref_audio", out AudioPayload ra) ? ra : null;

        int width = context.TryGetInput("width", out long w) && w > 0 ? (int)w : 1344;
        int height = context.TryGetInput("height", out long h) && h > 0 ? (int)h : 768;
        int frames = context.TryGetInput("length", out long l) && l > 0 ? (int)l : 124;

        int tLat = Math.Max(1, (frames + 3) / 4);
        int hLat = Math.Max(1, height / 16);
        int wLat = Math.Max(1, width / 16);

        var videoFmt = new LatentFormatInfo("minimax-h3-solvae", Channels: 24, SpatialDownsampleFactor: 16, HasTemporalDimension: true);
        var audioFmt = new LatentFormatInfo("minimax-h3-audiovae", Channels: 32, SpatialDownsampleFactor: 1, HasTemporalDimension: true);

        var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["ref_image_1"] = refImage1,
            ["ref_image_2"] = refImage2,
            ["ref_audio"] = refAudio,
            ["vae_fingerprint"] = vae.Fingerprint,
            ["mode"] = "ref2va",
        };

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = pos with { Metadata = meta },
            ["video_latent"] = new LatentPayload(videoFmt, tLat, hLat, wLat, new float[24 * tLat * hLat * wLat]),
            ["audio_latent"] = new LatentPayload(audioFmt, tLat, 1, 1, new float[32 * tLat]),
        };
    }
}
