using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.YuE2;

/// <summary>Creates an empty 64-channel temporal audio latent for YuE2 (<c>EmptyYuE2LatentAudio</c>).</summary>
public sealed class EmptyYuE2LatentAudioNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.empty_latent_audio";
    /// <inheritdoc />
    public override string DisplayName => "Empty YuE2 Latent Audio";
    /// <inheritdoc />
    public override string Category => "YuE2 Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("duration_sec", PortTypes.Number, Optional: true, DefaultValue: 30.0f),
        new("batch_size", PortTypes.WholeNumber, Optional: true, DefaultValue: 1),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        float sec = context.TryGetInput("duration_sec", out float d) && d > 0f ? d : 30.0f;
        int batch = context.TryGetInput("batch_size", out int b) && b > 0 ? b : 1;
        int steps = Math.Max(1, (int)MathF.Round(sec * 25.0f)); // 25 Hz audio latent rate
        var fmt = new LatentFormatInfo("yue2-audio-64", Channels: 64, SpatialDownsampleFactor: 1, HasTemporalDimension: true);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["latent"] = new LatentPayload(fmt, BatchSize: steps, Height: batch, Width: 1, Data: new float[batch * 64 * steps]),
        };
    }
}

/// <summary>
/// Transcribes an input audio clip into ABC musical notation via SheetSage2 (<c>SheetSage2AudioToABC</c>).
/// Requires the loaded audio encoder handle to expose <see cref="IMusicNotationEncoder"/>; otherwise fails explicitly
/// instead of fabricating placeholder notation (Audit P0-02).
/// </summary>
public sealed class SheetSage2AudioToAbcNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.sheetsage2_audio_to_abc";
    /// <inheritdoc />
    public override string DisplayName => "SheetSage2 Audio To ABC";
    /// <inheritdoc />
    public override string Category => "YuE2 Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("audio_encoder", PortTypes.AudioEncoder),
        new("audio", PortTypes.Audio),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("abc_notation", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IAudioEncoderHandle enc = context.GetInput<IAudioEncoderHandle>("audio_encoder");
        AudioPayload audio = context.GetInput<AudioPayload>("audio");
        if (enc is not IMusicNotationEncoder notation)
        {
            throw new NotSupportedException(
                $"Audio encoder '{enc.Fingerprint}' does not implement {nameof(IMusicNotationEncoder)}; " +
                "SheetSage2 audio-to-ABC decoding is not available for this encoder (Audit P0-02: no placeholder notation is fabricated).");
        }

        string abc = notation.AudioToAbc(audio);
        if (string.IsNullOrWhiteSpace(abc))
        {
            throw new InvalidOperationException("SheetSage2 audio-to-ABC encoder returned empty notation.");
        }

        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["abc_notation"] = abc };
    }
}

/// <summary>
/// Generates ABC chord/melody score conditioning from genre tags and lyrics (<c>YuE2GenerateABC</c>).
/// Requires the loaded model handle to expose <see cref="IAbcNotationGenerator"/>; otherwise fails explicitly
/// instead of returning a hardcoded score (Audit P0-02).
/// </summary>
public sealed class YuE2GenerateAbcNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.generate_abc";
    /// <inheritdoc />
    public override string DisplayName => "YuE2 Generate ABC";
    /// <inheritdoc />
    public override string Category => "YuE2 Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("tags", PortTypes.Text, DefaultValue: "pop, energetic, female vocal"),
        new("lyrics", PortTypes.Text, DefaultValue: ""),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("abc_notation", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string tags = context.GetInput<string>("tags");
        string lyrics = context.GetInput<string>("lyrics");
        if (model is not IAbcNotationGenerator generator)
        {
            throw new NotSupportedException(
                $"Model handle '{model.ArchitectureId}' ({model.Fingerprint}) does not implement {nameof(IAbcNotationGenerator)}; " +
                "YuE2 ABC generation is not wired for this model (Audit P0-02: no hardcoded notation is fabricated).");
        }

        string abc = generator.GenerateAbc(tags, lyrics);
        if (string.IsNullOrWhiteSpace(abc))
        {
            throw new InvalidOperationException("YuE2 ABC generator returned empty notation.");
        }

        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["abc_notation"] = abc };
    }
}

/// <summary>
/// Generates music conditioning from tags, lyrics, and optional ABC notation (<c>YuE2GenerateMusic</c>).
/// Requires the loaded model handle to expose <see cref="IMusicConditioningEncoder"/>; otherwise fails explicitly
/// instead of emitting zero-filled conditioning (Audit P0-02).
/// </summary>
public sealed class YuE2GenerateMusicNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "yue2.generate_music";
    /// <inheritdoc />
    public override string DisplayName => "YuE2 Generate Music";
    /// <inheritdoc />
    public override string Category => "YuE2 Music";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("tags", PortTypes.Text, DefaultValue: "pop, energetic, female vocal"),
        new("lyrics", PortTypes.Text, DefaultValue: ""),
        new("abc_notation", PortTypes.Text, Optional: true),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } =
    [
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
    ];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        string tags = context.GetInput<string>("tags");
        string lyrics = context.GetInput<string>("lyrics");
        string? abc = context.TryGetInput("abc_notation", out string a) ? a : null;
        if (model is not IMusicConditioningEncoder encoder)
        {
            throw new NotSupportedException(
                $"Model handle '{model.ArchitectureId}' ({model.Fingerprint}) does not implement {nameof(IMusicConditioningEncoder)}; " +
                "YuE2 text conditioning is not wired for this model (Audit P0-02: no zero-filled conditioning is fabricated).");
        }

        (ConditioningPayload pos, ConditioningPayload neg) = encoder.EncodeMusicConditioning(tags, lyrics, abc);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = pos,
            ["negative"] = neg,
        };
    }
}
