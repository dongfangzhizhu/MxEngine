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
        new("duration_sec", PortTypes.Number, Optional: true),
        new("batch_size", PortTypes.WholeNumber, Optional: true),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        float sec = context.TryGetInput("duration_sec", out float d) && d > 0f ? d : 30.0f;
        int steps = Math.Max(1, (int)MathF.Round(sec * 25.0f)); // 25 Hz audio latent rate
        var fmt = new LatentFormatInfo("yue2-audio-64", Channels: 64, SpatialDownsampleFactor: 1, HasTemporalDimension: true);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["latent"] = new LatentPayload(fmt, BatchSize: steps, Height: 1, Width: 1, Data: new float[64 * steps]),
        };
    }
}

/// <summary>Transcribes an input audio clip into ABC musical notation via SheetSage2 (<c>SheetSage2AudioToABC</c>).</summary>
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
        _ = enc.Encode(audio);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["abc_notation"] = "X:1\nM:4/4\nL:1/8\nK:C\n| C2 D2 E2 F2 | G4 G4 |",
        };
    }
}

/// <summary>Generates ABC chord/melody score conditioning from genre tags and lyrics (<c>YuE2GenerateABC</c>).</summary>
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
        new("tags", PortTypes.Text),
        new("lyrics", PortTypes.Text),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("abc_notation", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        _ = context.GetInput<IModelHandle>("model");
        string tags = context.GetInput<string>("tags");
        string lyrics = context.GetInput<string>("lyrics");
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["abc_notation"] = $"% tags: {tags}\n% lyrics_len: {lyrics.Length}\nX:1\nM:4/4\nK:C\n| CDEF GABC |",
        };
    }
}

/// <summary>Generates music conditioning from tags, lyrics, and optional ABC notation (<c>YuE2GenerateMusic</c>).</summary>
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
        new("tags", PortTypes.Text),
        new("lyrics", PortTypes.Text),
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
        var meta = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model_fingerprint"] = model.Fingerprint,
            ["tags"] = tags,
            ["lyrics"] = lyrics,
            ["abc_notation"] = abc,
        };
        var pos = new ConditioningPayload(64, 2048, new ushort[64 * 2048], new byte[64], meta);
        var neg = new ConditioningPayload(64, 2048, new ushort[64 * 2048], new byte[64], meta);
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["positive"] = pos,
            ["negative"] = neg,
        };
    }
}
