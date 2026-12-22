using System.Buffers.Binary;
using NAudio.Dsp;
using NAudio.Wave;

namespace PichoVox.Audio.Windows;

/// <summary>Stateful, input-driven WDL resampling to mono PCM16 at 16 kHz.</summary>
public sealed class StreamingNormalizer
{
    private readonly WaveFormat format;
    private readonly WdlResampler resampler = new();
    public const int SampleRate = 16000;

    public StreamingNormalizer(WaveFormat format)
    {
        this.format = AudioFormat.Normalize(format);
        if (format.Channels is not (1 or 2)) throw new NotSupportedException("Live input must be mono or stereo.");
        resampler.SetMode(true, 2, false, 64, 32);
        resampler.SetFeedMode(true);
        resampler.SetRates(format.SampleRate, SampleRate);
    }

    public byte[] Convert(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length % format.BlockAlign != 0) throw new ArgumentException("Incomplete PCM frame.");
        int frames = bytes.Length / format.BlockAlign;
        if (frames == 0) return [];
        int requested = resampler.ResamplePrepare(frames, 1, out var input, out int offset);
        if (requested != frames) throw new IOException("Resampler could not accept the complete input block.");
        int width = format.BitsPerSample / 8;
        for (int frame = 0; frame < frames; frame++)
        {
            int position = frame * format.BlockAlign;
            float sample = AudioFormat.ReadSample(bytes.Slice(position, width), format);
            if (format.Channels == 2)
                sample = (sample + AudioFormat.ReadSample(bytes.Slice(position + width, width), format)) * 0.5f;
            input[offset + frame] = float.IsFinite(sample) ? Math.Clamp(sample, -1f, 1f) : 0;
        }
        var output = new float[(int)Math.Ceiling(frames * (double)SampleRate / format.SampleRate) + 256];
        int count = resampler.ResampleOut(output, 0, frames, output.Length, 1);
        byte[] pcm = new byte[count * 2];
        for (int i = 0; i < count; i++)
        {
            short value = (short)Math.Clamp(Math.Round(output[i] * 32768), short.MinValue, short.MaxValue);
            BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i * 2), value);
        }
        return pcm;
    }

    public void Reset() => resampler.Reset();
}
