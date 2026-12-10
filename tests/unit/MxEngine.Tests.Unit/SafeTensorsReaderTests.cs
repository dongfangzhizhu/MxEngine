using System.Buffers.Binary;
using System.Text;
using MxEngine.Formats;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class SafeTensorsReaderTests
{
    [Fact]
    public void ReadHeader_ParsesValidSyntheticArchive()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"mx_test_{Guid.NewGuid():N}.safetensors");
        try
        {
            const string headerJson = """
            {
              "__metadata__": { "format": "pt", "quantization": "int8-convrot" },
              "layers.0.proj.qkv.weight": { "dtype": "I8", "shape": [4, 4], "data_offsets": [0, 16] }
            }
            """;
            byte[] headerBytes = Encoding.UTF8.GetBytes(headerJson);
            byte[] lenBytes = new byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBytes, (ulong)headerBytes.Length);
            byte[] payload = new byte[16];

            using (FileStream fs = File.Create(tempPath))
            {
                fs.Write(lenBytes);
                fs.Write(headerBytes);
                fs.Write(payload);
            }

            SafeTensorsHeader header = SafeTensorsReader.ReadHeader(tempPath);
            Assert.Equal(8L + headerBytes.Length, header.DataBaseOffset);
            Assert.Equal("int8-convrot", header.Metadata["quantization"]);
            Assert.Single(header.Tensors);
            SafeTensorEntry entry = header.Tensors["layers.0.proj.qkv.weight"];
            Assert.Equal("I8", entry.DType);
            Assert.Equal([4L, 4L], entry.Shape);
            Assert.Equal(16L, entry.ByteLength);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }

    [Fact]
    public void ReadHeader_RejectsOutOfBoundsOffsets()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"mx_bad_{Guid.NewGuid():N}.safetensors");
        try
        {
            const string headerJson = """
            {
              "bad": { "dtype": "F32", "shape": [4], "data_offsets": [0, 1024] }
            }
            """;
            byte[] headerBytes = Encoding.UTF8.GetBytes(headerJson);
            byte[] lenBytes = new byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBytes, (ulong)headerBytes.Length);

            using (FileStream fs = File.Create(tempPath))
            {
                fs.Write(lenBytes);
                fs.Write(headerBytes);
                fs.Write(new byte[16]);
            }

            Assert.Throws<InvalidDataException>(() => SafeTensorsReader.ReadHeader(tempPath));
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }
}
