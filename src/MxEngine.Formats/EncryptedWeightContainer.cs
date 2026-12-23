using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace MxEngine.Formats;

/// <summary>Metadata for one AES-256-GCM encrypted tensor inside a versioned <c>.mxenc</c> commercial weight container (Audit I03).</summary>
public sealed record EncryptedTensorEntry(
    string Name,
    string DType,
    long[] Shape,
    long CipherOffset,
    long ByteLength,
    string NonceBase64,
    string TagBase64);

/// <summary>Parsed header of a versioned <c>.mxenc</c> (<c>MXENC001</c>) commercial encrypted weight container (AGENTS.md C-21, Audit I03).</summary>
public sealed record EncryptedWeightHeader(
    int ContainerVersion,
    string Algorithm,
    string Fingerprint,
    IReadOnlyList<EncryptedTensorEntry> Tensors,
    long DataBaseOffset);

/// <summary>
/// Versioned commercial encrypted weight container (<c>.mxenc</c>, magic <c>MXENC001</c>) backed by audited OS
/// <see cref="AesGcm"/> (Windows CNG / OpenSSL 3) for creation and native non-pageable VRAM streaming decryption
/// (<c>mx_buf_upload_encrypted_aead</c>) during GPU loading (Audit I03).
/// </summary>
public static class EncryptedWeightContainer
{
    /// <summary>8-byte container magic header (<c>MXENC001</c>).</summary>
    public static ReadOnlySpan<byte> Magic => "MXENC001"u8;

    /// <summary>Returns <c>true</c> if <paramref name="filePath"/> begins with the <c>MXENC001</c> magic header.</summary>
    public static bool IsEncryptedContainer(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath)) return false;
        using FileStream fs = File.OpenRead(filePath);
        if (fs.Length < 12) return false;
        Span<byte> head = stackalloc byte[8];
        return fs.Read(head) == 8 && head.SequenceEqual(Magic);
    }

    /// <summary>
    /// Encrypts an existing SafeTensors file into a versioned <c>.mxenc</c> container using audited OS AES-256-GCM
    /// (per-tensor 96-bit CSPRNG nonce + 128-bit authentication tag). Plaintext is wiped immediately after encryption.
    /// </summary>
    public static void EncryptSafeTensors(string srcSafeTensorsPath, string dstMxEncPath, ReadOnlySpan<byte> key32)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(srcSafeTensorsPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(dstMxEncPath);
        if (key32.Length != 32) throw new ArgumentException("AES-256-GCM requires a 32-byte key.", nameof(key32));

        SafeTensorsHeader header = SafeTensorsReader.ReadHeader(srcSafeTensorsPath);
        var entries = new List<EncryptedTensorEntry>(header.Tensors.Count);
        var cipherBlobs = new List<byte[]>(header.Tensors.Count);
        long relOffset = 0;

        using FileStream inFs = File.OpenRead(srcSafeTensorsPath);
        using var aesGcm = new AesGcm(key32, tagSizeInBytes: 16);
        foreach (SafeTensorEntry t in header.Tensors.Values.OrderBy(static e => e.DataOffsetStart))
        {
            int len = checked((int)t.ByteLength);
            byte[] plain = new byte[len];
            byte[] cipher = new byte[len];
            byte[] nonce = RandomNumberGenerator.GetBytes(12);
            byte[] tag = new byte[16];
            try
            {
                inFs.Seek(header.DataBaseOffset + t.DataOffsetStart, SeekOrigin.Begin);
                inFs.ReadExactly(plain);
                aesGcm.Encrypt(nonce, plain, cipher, tag);
            }
            finally
            {
                CryptographicOperations.ZeroMemory(plain);
            }

            entries.Add(new EncryptedTensorEntry(
                t.Name,
                t.DType,
                t.Shape.ToArray(),
                relOffset,
                t.ByteLength,
                Convert.ToBase64String(nonce),
                Convert.ToBase64String(tag)));
            cipherBlobs.Add(cipher);
            relOffset += len;
        }

        string fp = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(
            string.Join("|", entries.Select(static e => $"{e.Name}:{e.ByteLength}:{e.TagBase64}"))))).ToLowerInvariant()[..16];

        byte[] headerJson = JsonSerializer.SerializeToUtf8Bytes(new
        {
            container_version = 1,
            algorithm = "aes-256-gcm",
            fingerprint = $"mxenc:{fp}",
            tensors = entries.Select(static e => new
            {
                name = e.Name,
                dtype = e.DType,
                shape = e.Shape,
                offset = e.CipherOffset,
                length = e.ByteLength,
                nonce = e.NonceBase64,
                tag = e.TagBase64,
            }),
        });

        using FileStream outFs = File.Create(dstMxEncPath);
        outFs.Write(Magic);
        Span<byte> lenBytes = stackalloc byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(lenBytes, (uint)headerJson.Length);
        outFs.Write(lenBytes);
        outFs.Write(headerJson);
        foreach (byte[] blob in cipherBlobs)
        {
            outFs.Write(blob);
        }
    }

    /// <summary>Parses and validates the versioned header of an <c>.mxenc</c> container.</summary>
    public static EncryptedWeightHeader ReadHeader(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using FileStream fs = File.OpenRead(filePath);
        Span<byte> magic = stackalloc byte[8];
        fs.ReadExactly(magic);
        if (!magic.SequenceEqual(Magic))
        {
            throw new InvalidDataException($"File '{filePath}' is not a valid MXENC001 encrypted weight container.");
        }
        Span<byte> lenBytes = stackalloc byte[4];
        fs.ReadExactly(lenBytes);
        uint headerLen = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(lenBytes);
        if (headerLen == 0 || headerLen > 64 * 1024 * 1024)
        {
            throw new InvalidDataException($"Invalid MXENC001 header length: {headerLen}.");
        }
        byte[] headerBuf = new byte[headerLen];
        fs.ReadExactly(headerBuf);
        long dataBaseOffset = 12L + headerLen;

        using JsonDocument doc = JsonDocument.Parse(headerBuf);
        JsonElement root = doc.RootElement;
        int ver = root.GetProperty("container_version").GetInt32();
        if (ver != 1)
        {
            throw new NotSupportedException($"Unsupported MXENC container_version={ver} (expected 1).");
        }
        string alg = root.GetProperty("algorithm").GetString() ?? "aes-256-gcm";
        string fp = root.TryGetProperty("fingerprint", out JsonElement fpEl) ? fpEl.GetString() ?? "mxenc" : "mxenc";

        var list = new List<EncryptedTensorEntry>();
        foreach (JsonElement t in root.GetProperty("tensors").EnumerateArray())
        {
            long[] shape = t.GetProperty("shape").EnumerateArray().Select(static x => x.GetInt64()).ToArray();
            list.Add(new EncryptedTensorEntry(
                t.GetProperty("name").GetString()!,
                t.GetProperty("dtype").GetString()!,
                shape,
                t.GetProperty("offset").GetInt64(),
                t.GetProperty("length").GetInt64(),
                t.GetProperty("nonce").GetString()!,
                t.GetProperty("tag").GetString()!));
        }
        return new EncryptedWeightHeader(ver, alg, fp, list, dataBaseOffset);
    }
}
