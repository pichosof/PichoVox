using PichoVox.Core.Audio;
using Xunit;

namespace PichoVox.Core.Tests;

public sealed class PcmBufferTests
{
    [Fact]
    public void ReadsInOrderAcrossRingWrap()
    {
        var buffer = new PcmBuffer(8, 2);
        Assert.True(buffer.TryWrite([1, 2, 3, 4, 5, 6]));
        byte[] first = new byte[4];
        Assert.Equal(4, buffer.Read(first));
        Assert.Equal(new byte[] { 1, 2, 3, 4 }, first);
        Assert.True(buffer.TryWrite([7, 8, 9, 10, 11, 12]));
        byte[] second = new byte[8];
        Assert.Equal(8, buffer.Read(second));
        Assert.Equal(new byte[] { 5, 6, 7, 8, 9, 10, 11, 12 }, second);
    }

    [Fact]
    public void RejectsOverflowWithoutPartialWrite()
    {
        var buffer = new PcmBuffer(4, 2);
        Assert.True(buffer.TryWrite([1, 2, 3, 4]));
        Assert.False(buffer.TryWrite([5, 6]));
        Assert.Equal(new PcmBufferSnapshot(4, 4, 2, 0), buffer.Snapshot());
        byte[] output = new byte[4];
        buffer.Read(output);
        Assert.Equal(new byte[] { 1, 2, 3, 4 }, output);
    }

    [Fact]
    public void UnderflowFillsSilenceAndCountsMissingBytes()
    {
        var buffer = new PcmBuffer(8, 2);
        buffer.TryWrite([1, 2]);
        byte[] output = [99, 99, 99, 99];
        Assert.Equal(2, buffer.Read(output));
        Assert.Equal(new byte[] { 1, 2, 0, 0 }, output);
        Assert.Equal(2, buffer.Snapshot().SilenceBytes);
    }

    [Fact]
    public void ClearPreventsOldAudioFromPlaying()
    {
        var buffer = new PcmBuffer(4, 2);
        buffer.TryWrite([1, 2, 3, 4]);
        buffer.Clear();
        byte[] output = new byte[4];
        Assert.Equal(0, buffer.Read(output));
        Assert.Equal(new byte[4], output);
    }

    [Fact]
    public void SeparateBuffersDoNotMixDirections()
    {
        var outbound = new PcmBuffer(4, 2);
        var inbound = new PcmBuffer(4, 2);
        outbound.TryWrite([1, 2]);
        inbound.TryWrite([3, 4]);
        byte[] output = new byte[2];
        outbound.Read(output);
        Assert.Equal(new byte[] { 1, 2 }, output);
        inbound.Read(output);
        Assert.Equal(new byte[] { 3, 4 }, output);
    }

    [Fact]
    public void RejectsPartialPcmFrames()
    {
        var buffer = new PcmBuffer(8, 2);
        Assert.Throws<ArgumentException>(() => buffer.TryWrite(new byte[3]));
        Assert.Throws<ArgumentException>(() => buffer.Read(new byte[3]));
        Assert.Throws<ArgumentException>(() => new PcmBuffer(5, 2));
    }
}
