using System.Buffers.Binary;
using System.IO.Compression;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>
/// Generic reusable node that allocates an empty zero-initialized latent for any model family (AGENTS.md A-03, A-16).
/// </summary>
public sealed class EmptyLatentNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.empty_latent",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("width", PortTypes.WholeNumber),
            new("height", PortTypes.WholeNumber),
            new("batch_size", PortTypes.WholeNumber),
            new("channels", PortTypes.WholeNumber),
            new("downsample", PortTypes.WholeNumber),
            new("model_family", PortTypes.Text),
        ],
        Outputs: [new("latent", PortTypes.Latent)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        int width = context.GetInput<int>("width");
        int height = context.GetInput<int>("height");
        int batch = context.GetInput<int>("batch_size");
        int channels = context.GetInput<int>("channels");
        int downsample = context.GetInput<int>("downsample");
        string family = context.GetInput<string>("model_family");

        if (width <= 0 || height <= 0 || width % downsample != 0 || height % downsample != 0)
        {
            throw new ArgumentException($"Canvas {width}x{height} must be positive multiples of {downsample}.");
        }

        int lh = height / downsample;
        int lw = width / downsample;
        var format = new LatentFormatInfo(family, channels, downsample, HasTemporalDimension: false);
        var payload = new LatentPayload(format, batch, lh, lw, new float[batch * lh * lw * channels]);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = payload };
    }
}

/// <summary>
/// Generic reusable VAE Decode node that decodes any compatible <c>LATENT</c> via an <see cref="IVaeHandle"/> (A-03, A-40).
/// </summary>
public sealed class VaeDecodeNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.vae_decode",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("latent", PortTypes.Latent),
            new("vae", PortTypes.Vae),
        ],
        Outputs: [new("image", PortTypes.Image)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload image = vae.Decode(latent);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["image"] = image };
    }
}

/// <summary>
/// Generic reusable VAE Encode node that encodes any NHWC [0,1] sRGB <c>IMAGE</c> via an <see cref="IVaeHandle"/> (A-03, A-40, V-12).
/// </summary>
public sealed class VaeEncodeNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.vae_encode",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("image", PortTypes.Image),
            new("vae", PortTypes.Vae),
        ],
        Outputs: [new("latent", PortTypes.Latent)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ImagePayload image = context.GetInput<ImagePayload>("image");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        LatentPayload latent = vae.Encode(image);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = latent };
    }
}

/// <summary>
/// Generic reusable Text Encode node supporting any <see cref="ITextEncoderHandle"/> (A-03, A-40).
/// </summary>
public sealed class TextEncodeNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.text_encode",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("text", PortTypes.Text),
            new("text_encoder", PortTypes.TextEncoder),
        ],
        Outputs: [new("conditioning", PortTypes.Conditioning)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        string text = context.GetInput<string>("text");
        ITextEncoderHandle encoder = context.GetInput<ITextEncoderHandle>("text_encoder");
        ConditioningPayload cond = encoder.Encode(text);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = cond };
    }
}

/// <summary>
/// Generic reusable KSampler node delegating to host <see cref="IDiffusionSamplerService"/> (A-03, A-44).
/// </summary>
public sealed class KSamplerNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.ksampler",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("model", PortTypes.Model),
            new("positive", PortTypes.Conditioning),
            new("negative", PortTypes.Conditioning),
            new("latent", PortTypes.Latent),
            new("seed", PortTypes.WholeNumber),
            new("steps", PortTypes.WholeNumber),
            new("cfg", PortTypes.Number),
            new("shift", PortTypes.Number),
        ],
        Outputs: [new("latent", PortTypes.Latent)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IModelHandle model = context.GetInput<IModelHandle>("model");
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        ConditioningPayload neg = context.GetInput<ConditioningPayload>("negative");
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        long seed = context.GetInput<long>("seed");
        int steps = context.GetInput<int>("steps");
        float cfg = context.GetInput<float>("cfg");
        float shift = context.GetInput<float>("shift");

        IDiffusionSamplerService sampler = context.GetRequiredService<IDiffusionSamplerService>();
        LatentPayload denoised = sampler.Sample(model, pos, neg, latent, seed, steps, cfg, shift, context.CancellationToken);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = denoised };
    }
}

/// <summary>
/// Generic reusable LoRA Loader node overlaying an immutable <c>WeightPatch</c> onto any <see cref="IModelHandle"/>
/// without mutating base weights (AGENTS.md A-03, A-33).
/// </summary>
public sealed class LoraLoaderNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.lora_loader",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: false,
        Inputs:
        [
            new("model", PortTypes.Model),
            new("lora_path", PortTypes.Text),
            new("strength", PortTypes.Number),
        ],
        Outputs: [new("model", PortTypes.Model)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        IModelHandle baseModel = context.GetInput<IModelHandle>("model");
        string loraPath = context.GetInput<string>("lora_path");
        float strength = context.GetInput<float>("strength");
        IModelAssetLoader loader = context.GetRequiredService<IModelAssetLoader>();
        IModelHandle patched = loader.ApplyLora(baseModel, loraPath, strength);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["model"] = patched };
    }
}

/// <summary>
/// Generic reusable SaveImage node writing NHWC FP32 [0,1] sRGB <see cref="ImagePayload"/> to a standard 24-bit RGB PNG file
/// with zero third-party dependencies (AGENTS.md A-03, A-15, C-04).
/// </summary>
public sealed class SaveImageNode : INode
{
    /// <inheritdoc />
    public NodeDescriptor Descriptor { get; } = new(
        TypeId: "core.save_image",
        Version: 1,
        IsDeterministic: true,
        HasSideEffects: true,
        Inputs:
        [
            new("image", PortTypes.Image),
            new("output_path", PortTypes.Text),
        ],
        Outputs: [new("saved_path", PortTypes.Text)]);

    /// <inheritdoc />
    public IReadOnlyDictionary<string, object?> Execute(NodeExecutionContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ImagePayload image = context.GetInput<ImagePayload>("image");
        string outputPath = context.GetInput<string>("output_path");
        WritePng(image, outputPath);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["saved_path"] = outputPath };
    }

    /// <summary>Encodes batch item 0 of <paramref name="image"/> to an 8-bit RGB PNG file at <paramref name="outputPath"/>.</summary>
    public static void WritePng(ImagePayload image, string outputPath)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

        string? dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        int w = image.Width;
        int h = image.Height;
        int rowBytes = 1 + w * 3; // filter byte (0=None) + RGB24
        byte[] raw = new byte[h * rowBytes];
        float[] src = image.DataNhwc;

        for (int y = 0; y < h; y++)
        {
            int dstRow = y * rowBytes;
            raw[dstRow] = 0; // PNG filter type 0 (None)
            int srcRow = y * w * 3;
            for (int x = 0; x < w * 3; x++)
            {
                float v = Math.Clamp(src[srcRow + x], 0.0f, 1.0f);
                raw[dstRow + 1 + x] = (byte)MathF.Round(v * 255.0f);
            }
        }

        byte[] compressed;
        using (var ms = new MemoryStream())
        {
            using (var zlib = new ZLibStream(ms, CompressionLevel.Fastest, leaveOpen: true))
            {
                zlib.Write(raw, 0, raw.Length);
            }
            compressed = ms.ToArray();
        }

        using FileStream fs = new(outputPath, FileMode.Create, FileAccess.Write, FileShare.None);
        // PNG signature
        fs.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);

        // IHDR: width, height, bit_depth=8, color_type=2 (RGB), compression=0, filter=0, interlace=0
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), w);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), h);
        ihdr[8] = 8;
        ihdr[9] = 2;
        WriteChunk(fs, "IHDR"u8, ihdr);
        WriteChunk(fs, "IDAT"u8, compressed);
        WriteChunk(fs, "IEND"u8, ReadOnlySpan<byte>.Empty);
    }

    private static void WriteChunk(Stream s, ReadOnlySpan<byte> type4, ReadOnlySpan<byte> data)
    {
        Span<byte> lenBuf = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(lenBuf, data.Length);
        s.Write(lenBuf);
        s.Write(type4);
        s.Write(data);

        uint crc = 0xFFFFFFFFu;
        crc = UpdateCrc32(crc, type4);
        crc = UpdateCrc32(crc, data);
        crc ^= 0xFFFFFFFFu;

        Span<byte> crcBuf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBuf, crc);
        s.Write(crcBuf);
    }

    private static uint UpdateCrc32(uint crc, ReadOnlySpan<byte> bytes)
    {
        foreach (byte b in bytes)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++)
            {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
            }
        }
        return crc;
    }
}
