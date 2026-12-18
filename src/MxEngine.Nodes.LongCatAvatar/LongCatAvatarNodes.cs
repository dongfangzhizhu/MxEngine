using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.LongCatAvatar;

/// <summary>
/// LongCat-Video-Avatar conditioning and empty-latent initializer node (<c>LongCatAvatarToVideo</c>).
/// Produces a zero-initialized empty latent (the standard flow-matching starting point) plus conditioning metadata
/// carrying reference image, audio conditioning, and overlap settings. It does <b>not</b> run diffusion sampling itself.
/// Supports both <c>single_speaker</c> and <c>two_speakers</c> modes (AGENTS.md A-03, A-16, A-20).
/// </summary>
public sealed class LongCatAvatarToVideoNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "longcat.avatar_to_video";
    /// <inheritdoc />
    public override string DisplayName => "LongCat Avatar Conditioning + Empty Latent";
    /// <inheritdoc />
    public override string Category => "LongCat Avatar";

    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
        new("vae", PortTypes.Vae),
        new("ref_image", PortTypes.Image),
        new("audio_cond", PortTypes.AudioCond),
        new("audio_cond_2", PortTypes.AudioCond, Optional: true),
        new("width", PortTypes.WholeNumber, Optional: true, DefaultValue: 768, ValueKind: PortValueKinds.WideInteger),
        new("height", PortTypes.WholeNumber, Optional: true, DefaultValue: 512, ValueKind: PortValueKinds.WideInteger),
        new("length", PortTypes.WholeNumber, Optional: true, DefaultValue: 125, ValueKind: PortValueKinds.WideInteger),
        new("mode", PortTypes.Text, Optional: true, DefaultValue: "single_speaker"),
        new("overlap_frames", PortTypes.WholeNumber, Optional: true, DefaultValue: 17, ValueKind: PortValueKinds.WideInteger),
    ];

    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
        new("latent", PortTypes.Latent),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        ConditioningPayload neg = context.GetInput<ConditioningPayload>("negative");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload refImage = context.GetInput<ImagePayload>("ref_image");
        AudioConditioningPayload audioCond = context.GetInput<AudioConditioningPayload>("audio_cond");
        AudioConditioningPayload? audioCond2 = context.TryGetInput("audio_cond_2", out AudioConditioningPayload ac2) ? ac2 : null;

        int width = context.TryGetInput("width", out long w) && w > 0 ? (int)w : 768;
        int height = context.TryGetInput("height", out long h) && h > 0 ? (int)h : 512;
        int frames = context.TryGetInput("length", out long l) && l > 0 ? (int)l : 125;
        string mode = context.TryGetInput("mode", out string m) && !string.IsNullOrWhiteSpace(m) ? m : "single_speaker";
        int overlap = context.TryGetInput("overlap_frames", out long ov) && ov > 0 ? (int)ov : 17;

        if (width % 16 != 0 || height % 16 != 0)
        {
            throw new ArgumentException($"LongCat-Avatar dimensions must be multiples of 16 (got {width}x{height}).");
        }

        // Wan 2.1 3D VAE latent shape: C=16, T_lat = (frames - 1) / 4 + 1, H_lat = height / 8, W_lat = width / 8
        int tLat = Math.Max(1, (frames - 1) / 4 + 1);
        int hLat = height / 8;
        int wLat = width / 8;
        var format = new LatentFormatInfo(
            ModelFamilyId: "longcat-avatar-1.6",
            Channels: 16,
            SpatialDownsampleFactor: 8,
            HasTemporalDimension: true);

        LatentPayload? refLatent = null;
        try { refLatent = vae.Encode(refImage); } catch (NotSupportedException) { /* decode-only VAE */ }

        var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["ref_image"] = refImage,
            ["ref_latent"] = refLatent,
            ["audio_cond"] = audioCond,
            ["audio_cond_2"] = audioCond2,
            ["mode"] = mode,
            ["overlap_frames"] = overlap,
            ["vae_fingerprint"] = vae.Fingerprint,
        };

        float[] data = new float[16 * tLat * hLat * wLat];
        var latent = new LatentPayload(format, BatchSize: tLat, Height: hLat, Width: wLat, Data: data);

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = pos with { Metadata = meta },
            ["negative"] = neg with { Metadata = meta },
            ["latent"] = latent,
        };
    }
}

/// <summary>
/// LongCat stage residency and activation cache configuration node (<c>LongCatCache</c>, A-03, A-21).
/// </summary>
public sealed class LongCatCacheNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "longcat.cache";
    /// <inheritdoc />
    public override string DisplayName => "LongCat Cache";
    /// <inheritdoc />
    public override string Category => "LongCat Avatar";

    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("offload_device", PortTypes.Text, Optional: true, DefaultValue: "cpu"),
        new("cache_dtype", PortTypes.Text, Optional: true, DefaultValue: "int8"),
    ];

    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("model", PortTypes.Model),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string offload = context.TryGetInput("offload_device", out string o) && !string.IsNullOrWhiteSpace(o) ? o : "cpu";
        string dtype = context.TryGetInput("cache_dtype", out string d) && !string.IsNullOrWhiteSpace(d) ? d : "int8";
        var configured = new ConfiguredModelHandle(model, $"longcat_cache:{offload}:{dtype}", new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["offload_device"] = offload,
            ["cache_dtype"] = dtype,
        });
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = configured };
    }
}
