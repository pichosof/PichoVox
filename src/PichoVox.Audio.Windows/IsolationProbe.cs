using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace PichoVox.Audio.Windows;

public sealed record IsolationTrial(string Name, double CablePeak, double LoopbackPeak, bool Success);
public sealed record IsolationProbeResult(string Cable, string ReservedEndpoint,
    IReadOnlyList<IsolationTrial> Trials, bool Success);

/// <summary>Checks a free cable and an explicitly selected dedicated render endpoint without microphone capture.</summary>
public static class IsolationProbe
{
    private const float DetectionThreshold = 0.03f;

    public static async Task<IsolationProbeResult> RunAsync(string loopbackId)
    {
        var endpoints = AudioDevices.List();
        var cableInput = endpoints.SingleOrDefault(e => e.Flow == DataFlow.Render &&
            AudioDevices.IsFreeCable(e.Name) && e.Name.StartsWith("CABLE Input", StringComparison.OrdinalIgnoreCase));
        var cableOutput = endpoints.SingleOrDefault(e => e.Flow == DataFlow.Capture && AudioDevices.IsFreeCable(e.Name));
        var reserved = endpoints.SingleOrDefault(e => e.Id == loopbackId && e.Flow == DataFlow.Render);
        if (cableInput is null || cableOutput is null || reserved is null || AudioDevices.IsFreeCable(reserved.Name))
            throw new ArgumentException("Choose an independent, reserved render endpoint with the free VB-CABLE installed.");
        using var enumerator = new MMDeviceEnumerator();
        foreach (var role in new[] { Role.Multimedia, Role.Communications })
        {
            if (!enumerator.HasDefaultAudioEndpoint(DataFlow.Render, role)) continue;
            using var defaultDevice = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, role);
            if (defaultDevice.ID == loopbackId)
                throw new ArgumentException("The reserved endpoint must be separate from the default playback device.");
        }

        using var cableRender = enumerator.GetDevice(cableInput.Id);
        using var cableCaptureDevice = enumerator.GetDevice(cableOutput.Id);
        using var reservedDevice = enumerator.GetDevice(reserved.Id);
        using var cableCapture = new WasapiCapture(cableCaptureDevice, true, 20);
        using var loopbackCapture = new WasapiLoopbackCapture(reservedDevice);
        var cableMeter = new PeakWindow(AudioFormat.Normalize(cableCapture.WaveFormat));
        var loopbackMeter = new PeakWindow(AudioFormat.Normalize(loopbackCapture.WaveFormat));
        cableCapture.DataAvailable += (_, e) => cableMeter.Add(e);
        loopbackCapture.DataAvailable += (_, e) => loopbackMeter.Add(e);
        var trials = new List<IsolationTrial>();
        try
        {
            cableCapture.StartRecording();
            loopbackCapture.StartRecording();
            await Task.Delay(350);
            if (cableMeter.Reset() >= DetectionThreshold || loopbackMeter.Reset() >= DetectionThreshold)
                throw new InvalidOperationException("One test endpoint is already carrying audio; reserve both endpoints first.");
            await TestAsync("cable only", true, false);
            await TestAsync("loopback only", false, true);
            await TestAsync("simultaneous", true, true);
        }
        finally
        {
            cableCapture.StopRecording();
            loopbackCapture.StopRecording();
        }

        return new(cableInput.Name, reserved.Name, trials, trials.All(t => t.Success));

        async Task TestAsync(string name, bool sendCable, bool sendReserved)
        {
            cableMeter.Reset();
            loopbackMeter.Reset();
            using var cableTone = sendCable ? Tone(cableRender, 1000) : null;
            using var loopbackTone = sendReserved ? Tone(reservedDevice, 1400) : null;
            cableTone?.Play();
            loopbackTone?.Play();
            await Task.Delay(750);
            cableTone?.Stop();
            loopbackTone?.Stop();
            float a = cableMeter.Reset();
            float b = loopbackMeter.Reset();
            trials.Add(new(name, a, b, (a >= DetectionThreshold) == sendCable && (b >= DetectionThreshold) == sendReserved));
            await Task.Delay(350);
        }
    }

    private static WasapiOut Tone(MMDevice device, double frequency)
    {
        using var client = device.AudioClient;
        var format = client.MixFormat;
        var generator = new SignalGenerator(format.SampleRate, format.Channels)
        {
            Frequency = frequency, Gain = 0.1, Type = SignalGeneratorType.Sin
        };
        var render = new WasapiOut(device, AudioClientShareMode.Shared, true, 40);
        try
        {
            render.Init(generator.Take(TimeSpan.FromMilliseconds(350)).ToWaveProvider());
            return render;
        }
        catch { render.Dispose(); throw; }
    }

    private sealed class PeakWindow(WaveFormat format)
    {
        private readonly object gate = new();
        private float peak;

        public void Add(WaveInEventArgs e)
        {
            float value = AudioFormat.Peak(e.Buffer.AsSpan(0, e.BytesRecorded), format);
            lock (gate) peak = Math.Max(peak, value);
        }

        public float Reset()
        {
            lock (gate) { float value = peak; peak = 0; return value; }
        }
    }
}
