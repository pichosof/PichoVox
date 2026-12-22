using System.Buffers.Binary;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace PichoVox.Audio.Windows;

internal static class AudioFormat
{
    public static WaveFormat Normalize(WaveFormat format)
    {
        var standard = format is WaveFormatExtensible extensible
            ? extensible.ToStandardWaveFormat() : format;
        if (standard.Encoding == WaveFormatEncoding.IeeeFloat && standard.BitsPerSample == 32)
            return standard;
        if (standard.Encoding == WaveFormatEncoding.Pcm && standard.BitsPerSample is 16 or 24 or 32)
            return standard;
        throw new NotSupportedException($"Unsupported PCM format: {standard}.");
    }

    public static ISampleProvider Adapt(IWaveProvider source, WaveFormat target)
    {
        ISampleProvider samples = source.ToSampleProvider();
        if (samples.WaveFormat.Channels != target.Channels)
        {
            samples = (samples.WaveFormat.Channels, target.Channels) switch
            {
                (1, 2) => new MonoToStereoSampleProvider(samples),
                (2, 1) => new StereoToMonoSampleProvider(samples),
                _ => throw new NotSupportedException("Select mono or stereo endpoints with compatible channel counts.")
            };
        }

        if (samples.WaveFormat.SampleRate != target.SampleRate)
            samples = new WdlResamplingSampleProvider(samples, target.SampleRate);
        return samples;
    }

    public static float Peak(ReadOnlySpan<byte> bytes, WaveFormat format)
    {
        int step = format.BitsPerSample / 8;
        float peak = 0;
        for (int i = 0; i + step <= bytes.Length; i += step)
        {
            float value = ReadSample(bytes.Slice(i, step), format);
            if (float.IsFinite(value))
                peak = Math.Max(peak, Math.Abs(value));
        }
        return peak;
    }

    public static float ReadSample(ReadOnlySpan<byte> sample, WaveFormat format) =>
        format.Encoding == WaveFormatEncoding.IeeeFloat
            ? BinaryPrimitives.ReadSingleLittleEndian(sample)
            : sample.Length switch
            {
                2 => BinaryPrimitives.ReadInt16LittleEndian(sample) / 32768f,
                3 => ((sample[0] << 8) | (sample[1] << 16) | (sample[2] << 24)) / 2147483648f,
                4 => BinaryPrimitives.ReadInt32LittleEndian(sample) / 2147483648f,
                _ => throw new NotSupportedException("Unsupported PCM width.")
            };
}
