using MxEngine.Runtime;
using MxEngine.Worker;
using Xunit;

namespace MxEngine.Tests.Unit;

public sealed class StabilityAndLruTests
{
    private sealed class TrackedResource : IDisposable
    {
        public bool Disposed { get; private set; }
        public void Dispose() => Disposed = true;
    }

    [Fact]
    public void TokenLengthBucketer_MapsVariedPromptsToFixedBuckets()
    {
        Assert.Equal(64, TokenLengthBucketer.Bucketize(1));
        Assert.Equal(64, TokenLengthBucketer.Bucketize(64));
        Assert.Equal(128, TokenLengthBucketer.Bucketize(65));
        Assert.Equal(256, TokenLengthBucketer.Bucketize(200));
        Assert.Equal(512, TokenLengthBucketer.Bucketize(512));
        Assert.Equal(1024, TokenLengthBucketer.Bucketize(777));
        Assert.Equal(4096, TokenLengthBucketer.Bucketize(4096));
    }

    [Fact]
    public void BoundedLruCache_EvictsAndDisposesBeforeAllocatingNewEntry_PreventsOom()
    {
        using var cache = new BoundedLruCache<int, TrackedResource>(capacity: 2);
        var resources = new List<TrackedResource>();

        // Simulate 15 different prompt shapes / LoRA strength tweaks (Audit P0-01 & P0-02)
        for (int i = 0; i < 15; i++)
        {
            var r = cache.GetOrAdd(i, _ =>
            {
                // Verify evicted resources were ALREADY disposed before factory runs
                Assert.True(cache.Count <= 1);
                var created = new TrackedResource();
                resources.Add(created);
                return created;
            });
            Assert.False(r.Disposed);
        }

        Assert.Equal(2, cache.Count);
        Assert.Equal(13, cache.EvictionCount);
        Assert.Equal(13, resources.Count(r => r.Disposed));
        Assert.Equal(2, resources.Count(r => !r.Disposed));
    }

    [Fact]
    public void ParseSkipLayers_ParsesFullArbitraryLayerList_NotJust22()
    {
        HashSet<int>? set = MossImageHostServices.ParseSkipLayers("18, 20, 22");
        Assert.NotNull(set);
        Assert.Equal(3, set!.Count);
        Assert.Contains(18, set);
        Assert.Contains(20, set);
        Assert.Contains(22, set);

        Assert.Null(MossImageHostServices.ParseSkipLayers(""));
        Assert.Null(MossImageHostServices.ParseSkipLayers(null));
    }
}
