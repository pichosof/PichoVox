using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using PichoVox.Core.Audio;

namespace PichoVox.Audio.Windows;

public sealed record SpeechTiming(long SegmentId, double SpeechStartMs, double SpeechEndMs,
    double CommitSourceMs, double InferenceMs, string Reason, double LengthScale,
    double AsrMs, double TranslationMs, double SynthesisMs, double CpuQueueMs, double ReadyWaitMs, double ReviewMs,
    bool Continuation = false, bool Prepared = false);
public sealed record PlaybackLatency(long SegmentId, double FromSpeechStartMs, double FromSpeechEndMs,
    double FromCommitMs, double InferenceMs, string Reason, double LengthScale,
    double AsrMs, double TranslationMs, double SynthesisMs, double CpuQueueMs, double ReadyWaitMs,
    double PlaybackWaitMs, double QueuedBeforeMs, double ReviewMs, bool Continuation = false, bool Prepared = false);
public sealed record PlaybackSnapshot(long Enqueued, long Started, long Completed, long Discarded,
    double QueuedMs, double PeakQueuedMs, IReadOnlyList<PlaybackLatency> Latencies);

/// <summary>Bounded PCM16 output, with latency recorded when the render chain first pulls committed audio.</summary>
public sealed class LiveAudioOutput : IDisposable
{
    private readonly object gate = new();
    private readonly MMDeviceEnumerator enumerator = new();
    private readonly MMDevice device;
    private readonly WasapiOut render;
    private readonly WaveFormat format;
    private readonly PcmBuffer buffer;
    private readonly VolumeSampleProvider volume;
    private readonly Queue<Marker> markers = new();
    private readonly Queue<PlaybackLatency> latencies = new();
    private readonly TaskCompletionSource<Exception> failure = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool muted;
    private bool stopping;
    private long enqueued, started, completed, discarded;
    private double peakQueued;

    public LiveAudioOutput(AudioEndpoint endpoint, int sampleRate)
    {
        if (endpoint.Flow != DataFlow.Render) throw new ArgumentException("A render endpoint is required.");
        format = new WaveFormat(sampleRate, 16, 1);
        buffer = new PcmBuffer(format.AverageBytesPerSecond * 8, format.BlockAlign);
        device = enumerator.GetDevice(endpoint.Id);
        render = new WasapiOut(device, AudioClientShareMode.Shared, true, 30);
        try
        {
            using var client = device.AudioClient;
            volume = new VolumeSampleProvider(AudioFormat.Adapt(new LiveWaveProvider(this), client.MixFormat));
            render.Init(volume.ToWaveProvider());
            render.PlaybackStopped += OnStopped;
        }
        catch { render.Dispose(); device.Dispose(); enumerator.Dispose(); throw; }
    }

    public Task<Exception> Failure => failure.Task;
    public int SampleRate => format.SampleRate;
    public double QueuedMilliseconds { get { lock (gate) return QueueMs(); } }
    public void Start() => render.Play();

    public void Enqueue(ReadOnlySpan<byte> pcm, SpeechTiming timing)
    {
        lock (gate)
        {
            if (stopping || muted) { discarded++; return; }
            double queuedBefore = QueueMs();
            if (!buffer.TryWrite(pcm))
            {
                Fault(new IOException("Translated audio queue exceeded eight seconds; route stopped."));
                throw new IOException("Translated audio backlog exceeded its limit.");
            }
            markers.Enqueue(new Marker(pcm.Length, timing, AudioClock.NowMs, queuedBefore));
            enqueued++;
            peakQueued = Math.Max(peakQueued, QueueMs());
        }
    }

    public void SetMuted(bool value)
    {
        lock (gate)
        {
            if (stopping || muted == value) return;
            muted = value;
            volume.Volume = value ? 0 : 1;
            Clear();
        }
    }

    public PlaybackSnapshot Snapshot()
    {
        lock (gate) return new(enqueued, started, completed, discarded, QueueMs(), peakQueued, latencies.ToArray());
    }

    private double QueueMs() => buffer.Snapshot().BufferedBytes * 1000d / format.AverageBytesPerSecond;

    private int Read(byte[] destination, int offset, int count)
    {
        lock (gate)
        {
            var span = destination.AsSpan(offset, count);
            int read = buffer.Read(span);
            while (read > 0 && markers.TryPeek(out var marker))
            {
                if (!marker.Started)
                {
                    marker.Started = true;
                    started++;
                    double now = AudioClock.NowMs;
                    var timing = marker.Timing;
                    if (latencies.Count == 4096) latencies.Dequeue();
                    latencies.Enqueue(new(timing.SegmentId, now - timing.SpeechStartMs, now - timing.SpeechEndMs,
                        now - timing.CommitSourceMs, timing.InferenceMs, timing.Reason, timing.LengthScale,
                        timing.AsrMs, timing.TranslationMs, timing.SynthesisMs, timing.CpuQueueMs, timing.ReadyWaitMs,
                        now - marker.EnqueuedAtMs, marker.QueuedBeforeMs, timing.ReviewMs, timing.Continuation, timing.Prepared));
                }
                int consumed = Math.Min(read, marker.Remaining);
                read -= consumed;
                marker.Remaining -= consumed;
                if (marker.Remaining == 0) { markers.Dequeue(); completed++; }
            }
            return count;
        }
    }

    private void Clear()
    {
        discarded += markers.Count;
        markers.Clear();
        buffer.Clear();
    }

    private void OnStopped(object? sender, StoppedEventArgs e)
    {
        lock (gate) if (!stopping) Fault(e.Exception ?? new IOException("Live render endpoint stopped unexpectedly."));
    }

    private void Fault(Exception error)
    {
        stopping = true;
        volume.Volume = 0;
        Clear();
        failure.TrySetResult(error);
    }

    public void Dispose()
    {
        lock (gate) { stopping = true; volume.Volume = 0; Clear(); }
        render.PlaybackStopped -= OnStopped;
        try { render.Stop(); }
        finally { render.Dispose(); device.Dispose(); enumerator.Dispose(); }
    }

    private sealed class Marker(int remaining, SpeechTiming timing, double enqueuedAtMs, double queuedBeforeMs)
    {
        public int Remaining = remaining;
        public bool Started;
        public SpeechTiming Timing { get; } = timing;
        public double EnqueuedAtMs { get; } = enqueuedAtMs;
        public double QueuedBeforeMs { get; } = queuedBeforeMs;
    }

    private sealed class LiveWaveProvider(LiveAudioOutput owner) : IWaveProvider
    {
        public WaveFormat WaveFormat => owner.format;
        public int Read(byte[] buffer, int offset, int count) => owner.Read(buffer, offset, count);
    }
}
