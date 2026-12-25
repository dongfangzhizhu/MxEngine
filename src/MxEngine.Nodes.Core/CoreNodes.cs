using System.Buffers.Binary;
using System.IO.Compression;
using MxEngine.Nodes.Sdk;

namespace MxEngine.Nodes.Core;

/// <summary>
/// Generic reusable node that allocates an empty zero-initialized latent for any model family (AGENTS.md A-03, A-16).
/// </summary>
public sealed class EmptyLatentNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.empty_latent";
    /// <inheritdoc />
    public override string DisplayName => "Empty Latent";
    /// <inheritdoc />
    public override string Category => "Latent";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("width", PortTypes.WholeNumber, DefaultValue: 1024),
        new("height", PortTypes.WholeNumber, DefaultValue: 1024),
        new("batch_size", PortTypes.WholeNumber, DefaultValue: 1),
        new("channels", PortTypes.WholeNumber, DefaultValue: 128),
        new("downsample", PortTypes.WholeNumber, DefaultValue: 16),
        new("model_family", PortTypes.Text, DefaultValue: "moss_image_r4"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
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
public sealed class VaeDecodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.vae_decode";
    /// <inheritdoc />
    public override string DisplayName => "VAE Decode";
    /// <inheritdoc />
    public override string Category => "VAE";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("latent", PortTypes.Latent),
        new("vae", PortTypes.Vae),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("image", PortTypes.Image)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        ImagePayload image = vae.Decode(latent);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["image"] = image };
    }
}

/// <summary>
/// Generic reusable VAE Encode node that encodes any NHWC [0,1] sRGB <c>IMAGE</c> via an <see cref="IVaeHandle"/> (A-03, A-40, V-12).
/// </summary>
public sealed class VaeEncodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.vae_encode";
    /// <inheritdoc />
    public override string DisplayName => "VAE Encode";
    /// <inheritdoc />
    public override string Category => "VAE";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("image", PortTypes.Image),
        new("vae", PortTypes.Vae),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ImagePayload image = context.GetInput<ImagePayload>("image");
        IVaeHandle vae = context.GetInput<IVaeHandle>("vae");
        LatentPayload latent = vae.Encode(image);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = latent };
    }
}

/// <summary>
/// Generic reusable Text Encode node supporting any <see cref="ITextEncoderHandle"/> (A-03, A-40).
/// </summary>
public sealed class TextEncodeNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.text_encode";
    /// <inheritdoc />
    public override string DisplayName => "Text Encode";
    /// <inheritdoc />
    public override string Category => "Conditioning";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("text", PortTypes.Text, DefaultValue: ""),
        new("text_encoder", PortTypes.TextEncoder),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("conditioning", PortTypes.Conditioning)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string text = context.GetInput<string>("text");
        ITextEncoderHandle encoder = context.GetInput<ITextEncoderHandle>("text_encoder");
        ConditioningPayload cond = encoder.Encode(text);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["conditioning"] = cond };
    }
}

/// <summary>
/// Generic reusable KSampler node delegating to host <see cref="IDiffusionSamplerService"/> (A-03, A-44).
/// </summary>
public sealed class KSamplerNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.ksampler";
    /// <inheritdoc />
    public override string DisplayName => "KSampler";
    /// <inheritdoc />
    public override string Category => "Sampling";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("positive", PortTypes.Conditioning),
        new("negative", PortTypes.Conditioning),
        new("latent", PortTypes.Latent),
        new("seed", PortTypes.WholeNumber, DefaultValue: 42L),
        new("steps", PortTypes.WholeNumber, DefaultValue: 8),
        new("cfg", PortTypes.Number, DefaultValue: 1.0f),
        new("shift", PortTypes.Number, DefaultValue: 5.0f),
        new("denoise", PortTypes.Number, Optional: true, DefaultValue: 1.0f),
        new("skip_layers", PortTypes.Text, Optional: true, DefaultValue: "22"),
        new("sampler_name", PortTypes.Text, Optional: true, DefaultValue: SamplerNames.Euler),
        new("scheduler", PortTypes.Text, Optional: true, DefaultValue: SchedulerNames.Simple),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("latent", PortTypes.Latent)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        IModelHandle model = context.GetInput<IModelHandle>("model");
        ConditioningPayload pos = context.GetInput<ConditioningPayload>("positive");
        ConditioningPayload neg = context.GetInput<ConditioningPayload>("negative");
        LatentPayload latent = context.GetInput<LatentPayload>("latent");
        long seed = context.GetInput<long>("seed");
        int steps = context.GetInput<int>("steps");
        float cfg = context.GetInput<float>("cfg");
        float shift = context.GetInput<float>("shift");
        float denoise = context.TryGetInput<float>("denoise", out float d) ? d : 1.0f;
        string? skipLayers = context.TryGetInput<string>("skip_layers", out string? sl) ? sl : "22";
        string samplerName = context.TryGetInput<string>("sampler_name", out string? sn) && !string.IsNullOrWhiteSpace(sn)
            ? sn
            : SamplerNames.Euler;
        string scheduler = context.TryGetInput<string>("scheduler", out string? sch) && !string.IsNullOrWhiteSpace(sch)
            ? sch
            : SchedulerNames.Simple;

        IDiffusionSamplerService sampler = context.GetRequiredService<IDiffusionSamplerService>();
        var options = new SamplerOptions(
            SamplerName: samplerName,
            Scheduler: scheduler,
            Shift: shift,
            Denoise: denoise,
            UncondSkipLayers: skipLayers);
        LatentPayload denoised = sampler.Sample(model, pos, neg, latent, seed, steps, cfg, options, context.CancellationToken);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["latent"] = denoised };
    }
}

/// <summary>
/// Generic reusable LoRA Loader node overlaying an immutable <c>WeightPatch</c> onto any <see cref="IModelHandle"/>
/// without mutating base weights (AGENTS.md A-03, A-33).
/// </summary>
public sealed class LoraLoaderNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.lora_loader";
    /// <inheritdoc />
    public override string DisplayName => "LoRA Loader";
    /// <inheritdoc />
    public override string Category => "Loaders";
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("model", PortTypes.Model),
        new("lora_path", PortTypes.Text, DefaultValue: "MOSS-Image-Base-8-steps-dmd.safetensors", AssetRoot: "loras"),
        new("strength", PortTypes.Number, DefaultValue: 1.0f),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("model", PortTypes.Model)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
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
public sealed class SaveImageNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.save_image";
    /// <inheritdoc />
    public override string DisplayName => "Save Image";
    /// <inheritdoc />
    public override string Category => "Image";
    /// <inheritdoc />
    public override bool HasSideEffects => true;
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } =
    [
        new("image", PortTypes.Image),
        new("output_path", PortTypes.Text, DefaultValue: "output/moss_preview.png"),
    ];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("saved_path", PortTypes.Text)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        ImagePayload image = context.GetInput<ImagePayload>("image");
        string outputPath = context.GetInput<string>("output_path");
        if (context.TryGetService<IOutputPathGuard>(out IOutputPathGuard? guard) && guard is not null)
        {
            outputPath = guard.ResolveSafeOutputPath(outputPath);
        }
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

/// <summary>
/// Generic reusable LoadImage node reading standard 8-bit RGB/RGBA PNG files into NHWC FP32 [0,1] sRGB
/// <see cref="ImagePayload"/> with zero third-party dependencies (AGENTS.md A-03, A-15, C-04).
/// </summary>
public sealed class LoadImageNode : NodeBase
{
    /// <inheritdoc />
    public override string TypeId => "core.load_image";
    /// <inheritdoc />
    public override string DisplayName => "Load Image";
    /// <inheritdoc />
    public override string Category => "Image";
    /// <inheritdoc />
    /// <remarks>Disabled because an empty <c>image_path</c> resolves to the most recent generated image at execution time (Audit P1-03).</remarks>
    public override bool IsDeterministic => false;
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Inputs { get; } = [new("image_path", PortTypes.Text, DefaultValue: "")];
    /// <inheritdoc />
    public override IReadOnlyList<PortDescriptor> Outputs { get; } = [new("image", PortTypes.Image)];

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, object?> ExecuteCore(NodeExecutionContext context)
    {
        string path = context.GetInput<string>("image_path");
        if (string.IsNullOrWhiteSpace(path))
        {
            path = ResolveMostRecentOutputImage()
                ?? throw new FileNotFoundException(
                    "LoadImage received an empty 'image_path' and no previously generated PNG was found in 'output/' or 'outputs/'. " +
                    "Set 'image_path' explicitly, or run an image generation preset (e.g. MOSS-Image 8-Step DMD) first.");
        }
        ImagePayload img = ReadPng(path);
        return new Dictionary<string, object?>(StringComparer.Ordinal) { ["image"] = img };
    }

    /// <summary>
    /// Finds the newest PNG under the configured output directories, enabling the Img2Img preset to chain from the
    /// latest generated result without a hardcoded upstream path (Audit P1-03).
    /// </summary>
    public static string? ResolveMostRecentOutputImage()
    {
        string? envDir = Environment.GetEnvironmentVariable("MXENGINE_OUTPUTS_DIR");
        string cwd = Directory.GetCurrentDirectory();
        string[] candidates =
        [
            .. (!string.IsNullOrWhiteSpace(envDir) ? new[] { envDir } : Array.Empty<string>()),
            Path.Combine(cwd, "output"),
            Path.Combine(cwd, "outputs"),
            Path.Combine(AppContext.BaseDirectory, "output"),
            Path.Combine(AppContext.BaseDirectory, "outputs"),
        ];

        string? newest = null;
        DateTime newestUtc = DateTime.MinValue;
        foreach (string dir in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!Directory.Exists(dir)) continue;
            foreach (string file in Directory.EnumerateFiles(dir, "*.png", SearchOption.TopDirectoryOnly))
            {
                DateTime utc = File.GetLastWriteTimeUtc(file);
                if (utc > newestUtc)
                {
                    newestUtc = utc;
                    newest = Path.GetFullPath(file);
                }
            }
        }
        return newest;
    }

    /// <summary>Decodes an 8-bit RGB or RGBA PNG file into an NHWC FP32 [0,1] <see cref="ImagePayload"/>.</summary>
    public static ImagePayload ReadPng(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        byte[] file = File.ReadAllBytes(path);
        if (file.Length < 33 ||
            !file.AsSpan(0, 8).SequenceEqual(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }))
        {
            throw new InvalidDataException($"File '{path}' is not a valid PNG.");
        }

        int width = 0, height = 0, bitDepth = 0, colorType = 0;
        using var idat = new MemoryStream();
        int offset = 8;
        while (offset + 12 <= file.Length)
        {
            int len = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(offset, 4));
            ReadOnlySpan<byte> type = file.AsSpan(offset + 4, 4);
            ReadOnlySpan<byte> data = file.AsSpan(offset + 8, len);
            offset += 12 + len;

            if (type.SequenceEqual("IHDR"u8))
            {
                width = BinaryPrimitives.ReadInt32BigEndian(data[0..4]);
                height = BinaryPrimitives.ReadInt32BigEndian(data[4..8]);
                bitDepth = data[8];
                colorType = data[9];
                if (bitDepth != 8 || (colorType != 2 && colorType != 6) || data[12] != 0)
                {
                    throw new NotSupportedException($"Only non-interlaced 8-bit RGB/RGBA PNGs are supported (got depth={bitDepth}, colorType={colorType}).");
                }
            }
            else if (type.SequenceEqual("IDAT"u8))
            {
                idat.Write(data);
            }
            else if (type.SequenceEqual("IEND"u8))
            {
                break;
            }
        }

        int bpp = colorType == 6 ? 4 : 3;
        int stride = width * bpp;
        byte[] raw = new byte[height * (1 + stride)];
        idat.Position = 0;
        using (var zlib = new ZLibStream(idat, CompressionMode.Decompress))
        {
            zlib.ReadExactly(raw);
        }

        byte[] recon = new byte[height * stride];
        for (int y = 0; y < height; y++)
        {
            byte filter = raw[y * (1 + stride)];
            int srcOff = y * (1 + stride) + 1;
            int dstOff = y * stride;
            int prevOff = (y - 1) * stride;

            for (int x = 0; x < stride; x++)
            {
                byte f = raw[srcOff + x];
                byte a = x >= bpp ? recon[dstOff + x - bpp] : (byte)0;
                byte b = y > 0 ? recon[prevOff + x] : (byte)0;
                byte c = (x >= bpp && y > 0) ? recon[prevOff + x - bpp] : (byte)0;
                recon[dstOff + x] = filter switch
                {
                    0 => f,
                    1 => (byte)(f + a),
                    2 => (byte)(f + b),
                    3 => (byte)(f + ((a + b) >> 1)),
                    4 => (byte)(f + Paeth(a, b, c)),
                    _ => throw new InvalidDataException($"Unsupported PNG scanline filter {filter}."),
                };
            }
        }

        float[] nhwc = new float[height * width * 3];
        const float inv255 = 1.0f / 255.0f;
        for (int i = 0; i < height * width; i++)
        {
            nhwc[i * 3 + 0] = recon[i * bpp + 0] * inv255;
            nhwc[i * 3 + 1] = recon[i * bpp + 1] * inv255;
            nhwc[i * 3 + 2] = recon[i * bpp + 2] * inv255;
        }
        return new ImagePayload(BatchSize: 1, Height: height, Width: width, DataNhwc: nhwc);
    }

    private static byte Paeth(byte a, byte b, byte c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        return pb <= pc ? b : c;
    }
}
