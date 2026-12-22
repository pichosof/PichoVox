using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using PichoVox.Core.Audio;

namespace PichoVox.Audio.Windows;

public sealed record RouteMetrics(double QueueMilliseconds, double CapacityMilliseconds,
    double Peak, long CapturedBytes, long RejectedBytes, double InsertedSilenceMilliseconds, bool Muted);

/// <summary>One explicit, non-translating WASAPI route. It faults on buffer overflow.</summary>
public sealed class BypassRoute : IDisposable
{
    private readonly object gate = new();
    private readonly MMDeviceEnumerator enumerator;
    private readonly MMDevice captureDevice;
    private readonly MMDevice renderDevice;
    private readonly WasapiCapture capture;
    private readonly WasapiOut render;
    private readonly PcmBuffer buffer;
    private readonly WaveFormat format;
    private readonly VolumeSampleProvider volume;
    private readonly TaskCompletionSource<Exception> failure = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private long capturedBytes;
    private float peak;
    private bool muted;
    private bool stopping;

    public BypassRoute(AudioEndpoint source, AudioEndpoint destination, bool loopback)
    {
        AudioDevices.ValidateRoute(source, destination, loopback);
        enumerator = new MMDeviceEnumerator();
        captureDevice = enumerator.GetDevice(source.Id);
        renderDevice = enumerator.GetDevice(destination.Id);
        capture = loopback ? new WasapiLoopbackCapture(captureDevice) : new WasapiCapture(captureDevice, true, 20);
        render = new WasapiOut(renderDevice, AudioClientShareMode.Shared, true, 40);
        try
        {
            format = AudioFormat.Normalize(capture.WaveFormat);
            using var targetClient = renderDevice.AudioClient;
            var target = targetClient.MixFormat;
            // Limit backlog to 200 ms; drift or overload is reported as a route fault.
            buffer = new PcmBuffer(format.SampleRate / 5 * format.BlockAlign, format.BlockAlign);
            var wave = new PcmWaveProvider(buffer, format);
            volume = new VolumeSampleProvider(AudioFormat.Adapt(wave, target));
            render.Init(volume.ToWaveProvider());
            capture.DataAvailable += OnData;
            capture.RecordingStopped += OnStopped;
            render.PlaybackStopped += OnStopped;
        }
        catch
        {
            render.Dispose();
            capture.Dispose();
            renderDevice.Dispose();
            captureDevice.Dispose();
            enumerator.Dispose();
            throw;
        }
    }

    public Task<Exception> Failure => failure.Task;

    public void Start()
    {
        capture.StartRecording();
        render.Play();
    }

    public void SetMuted(bool value)
    {
        lock (gate)
        {
            if (stopping) return;
            muted = value;
            volume.Volume = value ? 0 : 1;
            buffer.Clear();
            peak = 0;
        }
    }

    public RouteMetrics Metrics()
    {
        lock (gate)
        {
            var snapshot = buffer.Snapshot();
            double millisecondsPerByte = 1000d / format.AverageBytesPerSecond;
            return new(snapshot.BufferedBytes * millisecondsPerByte,
                snapshot.CapacityBytes * millisecondsPerByte, peak, capturedBytes,
                snapshot.RejectedBytes, snapshot.SilenceBytes * millisecondsPerByte, muted);
        }
    }

    private void OnData(object? sender, WaveInEventArgs args)
    {
        lock (gate)
        {
            if (stopping || muted) return;
            try
            {
                var data = args.Buffer.AsSpan(0, args.BytesRecorded);
                capturedBytes += args.BytesRecorded;
                peak = AudioFormat.Peak(data, format);
                if (!buffer.TryWrite(data))
                    Fault(new InvalidOperationException("PCM queue overflow; route stopped to avoid growing delay."));
            }
            catch (Exception error)
            {
                Fault(error);
            }
        }
    }

    private void OnStopped(object? sender, StoppedEventArgs args)
    {
        lock (gate)
        {
            if (!stopping)
                Fault(args.Exception ?? new IOException("The audio endpoint stopped unexpectedly."));
        }
    }

    private void Fault(Exception error)
    {
        stopping = true;
        volume.Volume = 0;
        buffer.Clear();
        failure.TrySetResult(error);
    }

    public void Dispose()
    {
        lock (gate)
        {
            stopping = true;
            volume.Volume = 0;
            buffer.Clear();
        }
        capture.DataAvailable -= OnData;
        capture.RecordingStopped -= OnStopped;
        render.PlaybackStopped -= OnStopped;
        try { capture.StopRecording(); }
        finally
        {
            try { render.Stop(); }
            finally
            {
                capture.Dispose();
                render.Dispose();
                renderDevice.Dispose();
                captureDevice.Dispose();
                enumerator.Dispose();
            }
        }
    }
}
