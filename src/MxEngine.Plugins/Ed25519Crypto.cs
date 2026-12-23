using System.Numerics;
using System.Security.Cryptography;

namespace MxEngine.Plugins;

/// <summary>
/// Self-contained RFC-8032 Ed25519 digital signature verifier and signer with zero third-party dependencies
/// (AGENTS.md C-04, Audit H08). Supports raw 32-byte keys, <c>ed25519:&lt;base64&gt;</c> strings, and standard
/// X.509 SubjectPublicKeyInfo PEM (<c>OID 1.3.101.112</c>).
/// </summary>
public static class Ed25519Crypto
{
    private static readonly BigInteger P = (BigInteger.One << 255) - 19;
    private static readonly BigInteger L = (BigInteger.One << 252) + BigInteger.Parse("27742317777372353535851937790883648493", System.Globalization.CultureInfo.InvariantCulture);
    private static readonly BigInteger D = Mod(-121665 * ModInv(121666, P), P);
    private static readonly BigInteger SqrtM1 = BigInteger.ModPow(2, (P - 1) / 4, P);
    private static readonly BigInteger By = Mod(4 * ModInv(5, P), P);
    private static readonly BigInteger Bx = RecoverX(By, false);
    private static readonly Point BasePoint = new(Bx, By, BigInteger.One, Mod(Bx * By, P));

    // Standard DER prefix for SubjectPublicKeyInfo Ed25519 (OID 1.3.101.112): 30 2a 30 05 06 03 2b 65 70 03 21 00
    private static readonly byte[] SpkiPrefix = [0x30, 0x2A, 0x30, 0x05, 0x06, 0x03, 0x2B, 0x65, 0x70, 0x03, 0x21, 0x00];

    private readonly record struct Point(BigInteger X, BigInteger Y, BigInteger Z, BigInteger T);

    /// <summary>Generates a fresh cryptographically random Ed25519 key pair (32-byte seed, 32-byte public key, SPKI PEM).</summary>
    public static (byte[] PrivateSeed32, byte[] PublicKey32, string PublicKeyPem) GenerateKeyPair()
    {
        byte[] seed = RandomNumberGenerator.GetBytes(32);
        byte[] pub = DerivePublicKey(seed);
        return (seed, pub, ExportPublicKeyPem(pub));
    }

    /// <summary>Derives the 32-byte compressed Ed25519 public key from a 32-byte private seed.</summary>
    public static byte[] DerivePublicKey(ReadOnlySpan<byte> privateSeed32)
    {
        if (privateSeed32.Length != 32) throw new ArgumentException("Ed25519 seed must be 32 bytes.", nameof(privateSeed32));
        byte[] h = SHA512.HashData(privateSeed32);
        BigInteger s = ClampScalar(h.AsSpan(0, 32));
        Point a = ScalarMult(BasePoint, s);
        return EncodePoint(a);
    }

    /// <summary>Exports a 32-byte Ed25519 public key as a standard X.509 SubjectPublicKeyInfo PEM.</summary>
    public static string ExportPublicKeyPem(ReadOnlySpan<byte> publicKey32)
    {
        if (publicKey32.Length != 32) throw new ArgumentException("Ed25519 public key must be 32 bytes.", nameof(publicKey32));
        byte[] der = new byte[SpkiPrefix.Length + 32];
        SpkiPrefix.CopyTo(der, 0);
        publicKey32.CopyTo(der.AsSpan(SpkiPrefix.Length));
        return $"-----BEGIN PUBLIC KEY-----\n{Convert.ToBase64String(der)}\n-----END PUBLIC KEY-----";
    }

    /// <summary>Parses a 32-byte Ed25519 public key from SPKI PEM or <c>ed25519:&lt;base64&gt;</c> format.</summary>
    public static bool TryParsePublicKey(string keyText, out byte[] publicKey32)
    {
        publicKey32 = Array.Empty<byte>();
        if (string.IsNullOrWhiteSpace(keyText)) return false;
        string trimmed = keyText.Trim();
        if (trimmed.StartsWith("ed25519:", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                byte[] raw = Convert.FromBase64String(trimmed["ed25519:".Length..].Trim());
                if (raw.Length == 32) { publicKey32 = raw; return true; }
            }
            catch (FormatException) { return false; }
            return false;
        }
        if (trimmed.Contains("BEGIN PUBLIC KEY", StringComparison.Ordinal))
        {
            string b64 = string.Concat(trimmed
                .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
                .Where(static l => !l.StartsWith("-----", StringComparison.Ordinal)));
            try
            {
                byte[] der = Convert.FromBase64String(b64);
                if (der.Length == SpkiPrefix.Length + 32 && der.AsSpan(0, SpkiPrefix.Length).SequenceEqual(SpkiPrefix))
                {
                    publicKey32 = der.AsSpan(SpkiPrefix.Length, 32).ToArray();
                    return true;
                }
            }
            catch (FormatException) { return false; }
        }
        return false;
    }

    /// <summary>Computes a deterministic RFC-8032 64-byte Ed25519 signature over <paramref name="message"/>.</summary>
    public static byte[] Sign(ReadOnlySpan<byte> privateSeed32, ReadOnlySpan<byte> message)
    {
        if (privateSeed32.Length != 32) throw new ArgumentException("Ed25519 seed must be 32 bytes.", nameof(privateSeed32));
        byte[] h = SHA512.HashData(privateSeed32);
        BigInteger s = ClampScalar(h.AsSpan(0, 32));
        byte[] aBytes = EncodePoint(ScalarMult(BasePoint, s));

        byte[] rHashInput = new byte[32 + message.Length];
        h.AsSpan(32, 32).CopyTo(rHashInput);
        message.CopyTo(rHashInput.AsSpan(32));
        BigInteger r = Mod(FromLittleEndian(SHA512.HashData(rHashInput)), L);

        byte[] rBytes = EncodePoint(ScalarMult(BasePoint, r));

        byte[] kHashInput = new byte[64 + message.Length];
        rBytes.CopyTo(kHashInput, 0);
        aBytes.CopyTo(kHashInput, 32);
        message.CopyTo(kHashInput.AsSpan(64));
        BigInteger k = Mod(FromLittleEndian(SHA512.HashData(kHashInput)), L);

        BigInteger sVal = Mod(r + k * s, L);
        byte[] sig = new byte[64];
        rBytes.CopyTo(sig, 0);
        ToLittleEndian32(sVal, sig.AsSpan(32, 32));
        return sig;
    }

    /// <summary>Verifies an RFC-8032 64-byte Ed25519 signature against <paramref name="publicKey32"/>.</summary>
    public static bool Verify(ReadOnlySpan<byte> publicKey32, ReadOnlySpan<byte> message, ReadOnlySpan<byte> signature64)
    {
        if (publicKey32.Length != 32 || signature64.Length != 64) return false;
        if (!TryDecodePoint(publicKey32, out Point a)) return false;
        if (!TryDecodePoint(signature64[..32], out Point r)) return false;

        BigInteger s = FromLittleEndian(signature64[32..64]);
        if (s < 0 || s >= L) return false;

        byte[] kHashInput = new byte[64 + message.Length];
        signature64[..32].CopyTo(kHashInput.AsSpan(0, 32));
        publicKey32.CopyTo(kHashInput.AsSpan(32, 32));
        message.CopyTo(kHashInput.AsSpan(64));
        BigInteger k = Mod(FromLittleEndian(SHA512.HashData(kHashInput)), L);

        Point lhs = ScalarMult(BasePoint, s);
        Point rhs = PointAdd(r, ScalarMult(a, k));
        return PointsEqual(lhs, rhs);
    }

    private static BigInteger ClampScalar(ReadOnlySpan<byte> low32)
    {
        Span<byte> clamped = stackalloc byte[32];
        low32.CopyTo(clamped);
        clamped[0] &= 248;
        clamped[31] &= 127;
        clamped[31] |= 64;
        return FromLittleEndian(clamped);
    }

    private static BigInteger Mod(BigInteger a, BigInteger m)
    {
        BigInteger r = a % m;
        return r.Sign < 0 ? r + m : r;
    }

    private static BigInteger ModInv(BigInteger a, BigInteger m) => BigInteger.ModPow(Mod(a, m), m - 2, m);

    private static BigInteger FromLittleEndian(ReadOnlySpan<byte> bytes) => new(bytes, isUnsigned: true, isBigEndian: false);

    private static void ToLittleEndian32(BigInteger value, Span<byte> dst)
    {
        dst.Clear();
        byte[] raw = value.ToByteArray(isUnsigned: true, isBigEndian: false);
        int len = Math.Min(32, raw.Length);
        raw.AsSpan(0, len).CopyTo(dst);
    }

    private static BigInteger RecoverX(BigInteger y, bool sign)
    {
        BigInteger y2 = Mod(y * y, P);
        BigInteger x2 = Mod((y2 - 1) * ModInv(D * y2 + 1, P), P);
        if (x2.IsZero) return sign ? -BigInteger.One : BigInteger.Zero;
        BigInteger x = BigInteger.ModPow(x2, (P + 3) / 8, P);
        if (Mod(x * x - x2, P) != 0) x = Mod(x * SqrtM1, P);
        if (Mod(x * x - x2, P) != 0) return -BigInteger.One;
        bool xOdd = !x.IsEven;
        if (xOdd != sign) x = P - x;
        return x;
    }

    private static byte[] EncodePoint(Point pt)
    {
        BigInteger zInv = ModInv(pt.Z, P);
        BigInteger x = Mod(pt.X * zInv, P);
        BigInteger y = Mod(pt.Y * zInv, P);
        byte[] outBytes = new byte[32];
        ToLittleEndian32(y, outBytes);
        if (!x.IsEven) outBytes[31] |= 0x80;
        return outBytes;
    }

    private static bool TryDecodePoint(ReadOnlySpan<byte> enc, out Point pt)
    {
        pt = default;
        if (enc.Length != 32) return false;
        Span<byte> copy = stackalloc byte[32];
        enc.CopyTo(copy);
        bool sign = (copy[31] & 0x80) != 0;
        copy[31] &= 0x7F;
        BigInteger y = FromLittleEndian(copy);
        if (y >= P) return false;
        BigInteger x = RecoverX(y, sign);
        if (x.Sign < 0) return false;
        pt = new Point(x, y, BigInteger.One, Mod(x * y, P));
        return true;
    }

    private static Point PointAdd(Point p1, Point p2)
    {
        BigInteger a = Mod((p1.Y - p1.X) * (p2.Y - p2.X), P);
        BigInteger b = Mod((p1.Y + p1.X) * (p2.Y + p2.X), P);
        BigInteger c = Mod(2 * p1.T * p2.T * D, P);
        BigInteger d = Mod(2 * p1.Z * p2.Z, P);
        BigInteger e = Mod(b - a, P);
        BigInteger f = Mod(d - c, P);
        BigInteger g = Mod(d + c, P);
        BigInteger h = Mod(b + a, P);
        return new Point(Mod(e * f, P), Mod(g * h, P), Mod(f * g, P), Mod(e * h, P));
    }

    private static Point ScalarMult(Point pt, BigInteger s)
    {
        Point q = new(BigInteger.Zero, BigInteger.One, BigInteger.One, BigInteger.Zero);
        Point cur = pt;
        BigInteger k = s;
        while (k > 0)
        {
            if (!k.IsEven) q = PointAdd(q, cur);
            cur = PointAdd(cur, cur);
            k >>= 1;
        }
        return q;
    }

    private static bool PointsEqual(Point a, Point b) =>
        Mod(a.X * b.Z - b.X * a.Z, P).IsZero && Mod(a.Y * b.Z - b.Y * a.Z, P).IsZero;
}
