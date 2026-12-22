using NAudio.Wave;
using PichoVox.Audio.Windows;
using Xunit;

namespace PichoVox.Audio.Tests;

public sealed class StreamingNormalizerTests
{
    [Theory]
    [InlineData(48000)]
    [InlineData(44100)]
    [InlineData(16000)]
    public void ConvertsContinuousNativeFramesToMono16k(int sampleRate)
    {
        var format = new WaveFormat(sampleRate, 16, 2);
        var normalizer = new StreamingNormalizer(format);
        int samples = 0;
        for (int block = 0; block < 100; block++)
        {
            byte[] pcm = new byte[sampleRate / 100 * format.BlockAlign];
            for (int i = 0; i < pcm.Length; i += 2)
            {
                pcm[i] = 0;
                pcm[i + 1] = 32;
            }
            byte[] result = normalizer.Convert(pcm);
            samples += result.Length / 2;
        }
        Assert.InRange(samples, 15980, 16020);
    }
}
