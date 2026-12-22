using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace PichoVox.Audio.Windows;

public sealed record CableReceiveMetrics(long ReceivedBytes, float MaximumPeak);

/// <summary>Receives the free cable's output for a local test, retaining only counters.</summary>
public static class CableReceiveMonitor
{
    public static async Task<CableReceiveMetrics> MeasureAsync(TimeSpan duration, CancellationToken cancellationToken)
    {
        var endpoint = AudioDevices.List().SingleOrDefault(e => e.Flow == DataFlow.Capture && AudioDevices.IsFreeCable(e.Name))
            ?? throw new InvalidOperationException("Free VB-CABLE capture endpoint is unavailable.");
        using var enumerator = new MMDeviceEnumerator();
        using var device = enumerator.GetDevice(endpoint.Id);
        using var capture = new WasapiCapture(device, true, 20);
        var format = AudioFormat.Normalize(capture.WaveFormat);
        var gate = new object();
        long received = 0;
        float maximumPeak = 0;
        capture.DataAvailable += (_, e) =>
        {
            lock (gate)
            {
                received += e.BytesRecorded;
                maximumPeak = Math.Max(maximumPeak, AudioFormat.Peak(e.Buffer.AsSpan(0, e.BytesRecorded), format));
            }
        };
        var stopped = new TaskCompletionSource<Exception>(TaskCreationOptions.RunContinuationsAsynchronously);
        capture.RecordingStopped += (_, e) => stopped.TrySetResult(e.Exception ?? new IOException("Cable capture stopped."));

        capture.StartRecording();
        try
        {
            var wait = Task.Delay(duration, cancellationToken);
            if (await Task.WhenAny(wait, stopped.Task) == stopped.Task) throw await stopped.Task;
            await wait;
        }
        finally { capture.StopRecording(); }

        lock (gate) return new(received, maximumPeak);
    }
}
