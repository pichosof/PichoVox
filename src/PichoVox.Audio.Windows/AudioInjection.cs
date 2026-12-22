using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace PichoVox.Audio.Windows;

public static class AudioInjection
{
    /// <summary>Plays an explicitly selected local WAV to a dedicated endpoint for a synthetic live test.</summary>
    public static async Task PlayAsync(AudioEndpoint endpoint, string path, CancellationToken cancellationToken)
    {
        if (endpoint.Flow != DataFlow.Render) throw new ArgumentException("Synthetic source must be a render endpoint.");
        using var reader = new WaveFileReader(path);
        using var enumerator = new MMDeviceEnumerator();
        using var device = enumerator.GetDevice(endpoint.Id);
        using var client = device.AudioClient;
        using var output = new WasapiOut(device, AudioClientShareMode.Shared, true, 40);
        output.Init(AudioFormat.Adapt(reader, client.MixFormat).ToWaveProvider());
        var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        output.PlaybackStopped += (_, e) =>
        {
            if (e.Exception != null) completion.TrySetException(e.Exception);
            else completion.TrySetResult();
        };
        output.Play();
        try { await completion.Task.WaitAsync(reader.TotalTime + TimeSpan.FromSeconds(5), cancellationToken); }
        finally { output.Stop(); }
    }
}
