using System.Diagnostics;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace PichoVox.Audio.Windows;

public sealed record CableProbeResult(bool Success, string Method, string Capture, string Render,
    IReadOnlyList<double> DetectionMilliseconds, double? P50Milliseconds, double? P95Milliseconds,
    string? Error);

public static class CableProbe
{
    public static async Task<CableProbeResult> RunAsync()
    {
        var endpoints = AudioDevices.List();
        var input = endpoints.SingleOrDefault(e => e.Flow == DataFlow.Capture && AudioDevices.IsFreeCable(e.Name));
        // Pack46 exposes an extra 16-channel input sharing the same cable.
        // Select the normal stereo input instead of treating them as two cables.
        var output = endpoints.SingleOrDefault(e => e.Flow == DataFlow.Render && AudioDevices.IsFreeCable(e.Name)
            && e.Name.StartsWith("CABLE Input", StringComparison.OrdinalIgnoreCase));
        if (input is null || output is null)
            throw new InvalidOperationException("Free VB-CABLE capture and render endpoints must both be active.");

        const string method = "Ten 1 kHz synthetic tones; elapsed time from WASAPI Play request to capture callback above 0.03 peak. Includes startup and buffering, not physical microphone-to-speaker latency.";
        using var enumerator = new MMDeviceEnumerator();
        using var inDevice = enumerator.GetDevice(input.Id);
        using var outDevice = enumerator.GetDevice(output.Id);
        using var capture = new WasapiCapture(inDevice, true, 20);
        var format = AudioFormat.Normalize(capture.WaveFormat);
        var samples = new List<double>();
        TaskCompletionSource<long>? detection = null;
        int nonSilent = 0;

        capture.DataAvailable += (_, e) =>
        {
            if (AudioFormat.Peak(e.Buffer.AsSpan(0, e.BytesRecorded), format) > 0.03f)
            {
                Interlocked.Exchange(ref nonSilent, 1);
                Volatile.Read(ref detection)?.TrySetResult(Stopwatch.GetTimestamp());
            }
        };

        try
        {
            capture.StartRecording();
            for (int i = 0; i < 10; i++)
            {
                // Require a quiet cable before each trial to avoid counting other audio.
                Interlocked.Exchange(ref nonSilent, 0);
                await Task.Delay(250);
                if (Volatile.Read(ref nonSilent) != 0)
                    return Failure("Cable is already carrying audio. Close other sources and retry.");

                using var render = new WasapiOut(outDevice, AudioClientShareMode.Shared, true, 40);
                using var mixClient = outDevice.AudioClient;
                var mix = mixClient.MixFormat;
                var tone = new SignalGenerator(mix.SampleRate, mix.Channels)
                    { Frequency = 1000, Gain = 0.1, Type = SignalGeneratorType.Sin };
                render.Init(tone.Take(TimeSpan.FromMilliseconds(200)).ToWaveProvider());
                var trial = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
                long start = Stopwatch.GetTimestamp();
                Volatile.Write(ref detection, trial);
                render.Play();
                try
                {
                    var timestamp = await trial.Task.WaitAsync(TimeSpan.FromSeconds(2));
                    samples.Add(Stopwatch.GetElapsedTime(start, timestamp).TotalMilliseconds);
                }
                catch (TimeoutException)
                {
                    return Failure("No synthetic signal detected within 2 seconds.");
                }
                finally
                {
                    Volatile.Write(ref detection, null);
                    render.Stop();
                }

                await Task.Delay(300);
            }
        }
        finally { capture.StopRecording(); }

        var ordered = samples.Order().ToArray();
        return new(true, method, input.Name, output.Name, samples,
            (ordered[4] + ordered[5]) / 2, ordered[^1], null);

        CableProbeResult Failure(string reason) => new(false, method, input.Name, output.Name,
            samples, null, null, reason);
    }
}
