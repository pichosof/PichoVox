using NAudio.CoreAudioApi;
using NAudio.Wave;
using PichoVox.Audio.Windows;
using Xunit;

namespace PichoVox.Audio.Tests;

public sealed class AudioFormatTests
{
    [Fact]
    public void SyntheticWavResamplesStereo48kToMono16k()
    {
        using var storage = new MemoryStream();
        using (var writer = new WaveFileWriter(storage, new WaveFormat(48000, 16, 2)))
        {
            for (int i = 0; i < 48000; i++)
            {
                writer.WriteSample(0.25f);
                writer.WriteSample(0.25f);
            }
        }

        using var reader = new WaveFileReader(new MemoryStream(storage.ToArray()));
        var converted = AudioFormat.Adapt(reader, new WaveFormat(16000, 16, 1));
        Assert.Equal(16000, converted.WaveFormat.SampleRate);
        Assert.Equal(1, converted.WaveFormat.Channels);
        float[] samples = new float[16000];
        int read = converted.Read(samples, 0, samples.Length);
        Assert.InRange(read, 15900, 16000);
        Assert.InRange(samples[8000], 0.23f, 0.27f);
    }

    [Fact]
    public void PeakReadsSignedPcm16()
    {
        Assert.Equal(1f, AudioFormat.Peak([0, 128, 0, 0], new WaveFormat(16000, 16, 1)));
    }

    [Fact]
    public void FreeCableCannotFeedItself()
    {
        var capture = new AudioEndpoint("in", "CABLE Output (VB-Audio Virtual Cable)", DataFlow.Capture, 48000, 2);
        var render = new AudioEndpoint("out", "CABLE Input (VB-Audio Virtual Cable)", DataFlow.Render, 48000, 2);
        Assert.Throws<ArgumentException>(() => AudioDevices.ValidateRoute(capture, render, false));
    }

    [Fact]
    public void LoopbackCannotRenderToItsOwnEndpoint()
    {
        var device = new AudioEndpoint("same", "Headset", DataFlow.Render, 48000, 2);
        Assert.Throws<ArgumentException>(() => AudioDevices.ValidateRoute(device, device, true));
    }

    [Fact]
    public void IndependentEndpointsCanRoute()
    {
        var source = new AudioEndpoint("hdmi", "HDMI", DataFlow.Render, 48000, 2);
        var target = new AudioEndpoint("headset", "Headset", DataFlow.Render, 48000, 2);
        AudioDevices.ValidateRoute(source, target, true);
    }
}
