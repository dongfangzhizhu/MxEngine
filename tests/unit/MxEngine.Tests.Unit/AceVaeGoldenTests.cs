using System.Diagnostics;
using System.Runtime.InteropServices;
using MxEngine.Interop;
using MxEngine.Models.AceMusic;
using MxEngine.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace MxEngine.Tests.Unit;

/// <summary>
/// Golden alignment for the ACE-Music audio VAE decoder against the official ComfyUI
/// implementation (ADR-0005, <c>tools/golden/ace/vae.npz</c>).
/// </summary>
[Collection("GpuSerial")]
[Trait("Category", "Gpu")]
public sealed class AceVaeGoldenTests
{
    private readonly ITestOutputHelper _output;

    public AceVaeGoldenTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static string? ResolveCheckpoint(out string goldenDir)
    {
        string? repo = GpuTestSupport.FindRepoRoot();
        Assert.NotNull(repo);
        goldenDir = Path.Combine(repo!, "tools", "golden", "ace");
        return GpuTestSupport.ResolveAceCheckpoint();
    }

    private static MxContextHandle CreateContext()
    {
        MxNativeMethods.SetNativeLibrarySearchPath(GpuTestSupport.ResolveNativeLib());
        MxCtxOptions opts = new()
        {
            StructSize = (uint)Marshal.SizeOf<MxCtxOptions>(),
            AbiVersion = MxNativeMethods.ExpectedAbiVersion,
            DeviceIndex = 0,
            VramBudgetBytes = 20UL * 1024UL * 1024UL * 1024UL,
        };
        Assert.Equal(MxStatus.Ok, MxNativeMethods.ContextCreate(in opts, out MxContextHandle ctx));
        return ctx;
    }

    [Fact]
    public void VaeDecode_MatchesComfyGolden()
    {
        string? checkpoint = ResolveCheckpoint(out string goldenDir);
        if (checkpoint is null)
        {
            _output.WriteLine("Skipping: ACE checkpoint not available.");
            if (GpuTestSupport.RequireWeights) Assert.Fail("ACE checkpoint is required.");
            return;
        }

        using var npz = new NpzReader(Path.Combine(goldenDir, "vae.npz"));
        float[] z = npz.GetFloat32("z");            // logical [1, 128, 26] C-order -> [128, 26]
        float[] expected = npz.GetFloat32("audio"); // logical [1, 49920, 2] (Fortran -> reordered to C)
        const int frames = 26;
        const int samplesPerChannel = frames * 1920;
        Assert.Equal(128 * frames, z.Length);
        Assert.Equal(samplesPerChannel * 2, expected.Length);

        using MxContextHandle ctx = CreateContext();
        Stopwatch sw = Stopwatch.StartNew();
        using ResidentWeightStore weights = ResidentWeightStore.LoadFromSafeTensors(
            ctx, checkpoint, tensorFilter: AceMusicVaeDecoder.WeightFilter);
        sw.Stop();
        _output.WriteLine($"Loaded ACE VAE weights {weights.TotalUploadedBytes / (1024.0 * 1024.0):F1} MiB in {sw.Elapsed.TotalSeconds:F1}s");

        sw.Restart();
        using var decoder = AceMusicVaeDecoder.Compile(ctx, weights, frames, enableCudaGraph: true);
        sw.Stop();
        _output.WriteLine($"Compiled VAE plan in {sw.Elapsed.TotalMilliseconds:F0}ms");

        sw.Restart();
        float[] actual = decoder.Decode(z, frames);
        sw.Stop();
        _output.WriteLine($"Decoded {frames} latent frames -> {samplesPerChannel} samples/ch in {sw.Elapsed.TotalMilliseconds:F0}ms");
        Assert.Equal(expected.Length, actual.Length);

        double max = 0, sum = 0;
        double expMax = 0, actMax = 0;
        for (int i = 0; i < samplesPerChannel; i++)
        {
            for (int c = 0; c < 2; c++)
            {
                float e = expected[i * 2 + c];
                float a = actual[c * samplesPerChannel + i];
                double d = Math.Abs(e - a);
                if (d > max) max = d;
                sum += d;
                expMax = Math.Max(expMax, Math.Abs(e));
                actMax = Math.Max(actMax, Math.Abs(a));
            }
        }
        double mean = sum / (samplesPerChannel * 2);
        _output.WriteLine($"VAE audio: max|d|={max:E3} mean|d|={mean:E3} expected absmax={expMax:F4} actual absmax={actMax:F4}");

        var zr = new float[104 * 2048];
        var zi = new float[104 * 2048];
        sw.Restart();
        _ = AceIstft.ProcessChannel(zr, zi, 104);
        sw.Stop();
        _output.WriteLine($"iSTFT 104 frames x1 channel: {sw.Elapsed.TotalMilliseconds:F0}ms");
        Assert.True(max < 5e-2 && mean < 5e-3, $"VAE decode mismatch: max {max}, mean {mean}");
    }
}
