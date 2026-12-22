using NAudio.Wave;
using PichoVox.Core.Audio;

namespace PichoVox.Audio.Windows;

internal sealed class PcmWaveProvider(PcmBuffer buffer, WaveFormat format) : IWaveProvider
{
    public WaveFormat WaveFormat => format;

    public int Read(byte[] destination, int offset, int count)
    {
        buffer.Read(destination.AsSpan(offset, count));
        return count;
    }
}
