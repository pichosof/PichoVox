using System.Diagnostics;
using System.Threading.Channels;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace PichoVox.Audio.Windows;

public sealed record CapturedPacket(byte[] Pcm, double StartMs, long Generation);

public static class AudioClock
{
    public static double NowMs => Stopwatch.GetTimestamp() * 1000d / Stopwatch.Frequency;
}

/// <summary>Captures native format blocks into a bounded channel, without inference on the audio callback.</summary>
public sealed class LiveAudioCapture : IDisposable
{
    private readonly object gate = new();
    private readonly MMDeviceEnumerator enumerator = new();
    private readonly MMDevice device;
    private readonly WasapiCapture capture;
    private readonly Channel<CapturedPacket> packets = Channel.CreateBounded<CapturedPacket>(new BoundedChannelOptions(512)
    { SingleReader = true, SingleWriter = false, FullMode = BoundedChannelFullMode.Wait });
    private readonly TaskCompletionSource<Exception> failure = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly int maxQueuedBytes;
    private int queuedBytes;
    private int peakQueuedBytes;
    private long generation;
    private bool muted;
    private bool stopping;

    public LiveAudioCapture(AudioEndpoint endpoint, bool loopback)
    {
        if (endpoint.Flow != (loopback ? DataFlow.Render : DataFlow.Capture)) throw new ArgumentException("Wrong source endpoint flow.");
        device = enumerator.GetDevice(endpoint.Id);
        capture = loopback ? new WasapiLoopbackCapture(device) : new WasapiCapture(device, true, 20);
        Format = AudioFormat.Normalize(capture.WaveFormat);
        maxQueuedBytes = Format.AverageBytesPerSecond * 5;
        capture.DataAvailable += OnData;
        capture.RecordingStopped += OnStopped;
    }

    public WaveFormat Format { get; }
    public Task<Exception> Failure => failure.Task;
    public double QueuedMilliseconds => Volatile.Read(ref queuedBytes) * 1000d / Format.AverageBytesPerSecond;
    public double PeakQueuedMilliseconds => Volatile.Read(ref peakQueuedBytes) * 1000d / Format.AverageBytesPerSecond;
    public long Generation => Interlocked.Read(ref generation);
    public bool Muted { get { lock (gate) return muted; } }

    public void Start() => capture.StartRecording();

    public void SetMuted(bool value)
    {
        lock (gate)
        {
            if (muted == value || stopping) return;
            muted = value;
            Interlocked.Increment(ref generation);
        }
    }

    public async ValueTask<CapturedPacket> ReadAsync(CancellationToken cancellationToken)
    {
        CapturedPacket packet = await packets.Reader.ReadAsync(cancellationToken);
        Interlocked.Add(ref queuedBytes, -packet.Pcm.Length);
        return packet;
    }

    private void OnData(object? sender, WaveInEventArgs args)
    {
        lock (gate)
        {
            if (muted || stopping || args.BytesRecorded == 0) return;
            int queued = Interlocked.Add(ref queuedBytes, args.BytesRecorded);
            if (queued > maxQueuedBytes)
            {
                Interlocked.Add(ref queuedBytes, -args.BytesRecorded);
                Fault(new IOException("Live input backlog exceeded five seconds; stopped rather than losing speech."));
                return;
            }
            if (queued > peakQueuedBytes) Volatile.Write(ref peakQueuedBytes, queued);
            var packet = new CapturedPacket(args.Buffer.AsSpan(0, args.BytesRecorded).ToArray(),
                AudioClock.NowMs - args.BytesRecorded * 1000d / Format.AverageBytesPerSecond, generation);
            if (!packets.Writer.TryWrite(packet))
            {
                Interlocked.Add(ref queuedBytes, -args.BytesRecorded);
                Fault(new IOException("Live capture channel is full."));
            }
        }
    }

    private void OnStopped(object? sender, StoppedEventArgs args)
    {
        lock (gate)
            if (!stopping) Fault(args.Exception ?? new IOException("Live capture endpoint stopped unexpectedly."));
    }

    private void Fault(Exception error)
    {
        stopping = true;
        failure.TrySetResult(error);
        packets.Writer.TryComplete(error);
    }

    public void Dispose()
    {
        lock (gate) { stopping = true; packets.Writer.TryComplete(); }
        capture.DataAvailable -= OnData;
        capture.RecordingStopped -= OnStopped;
        try { capture.StopRecording(); }
        finally { capture.Dispose(); device.Dispose(); enumerator.Dispose(); }
    }
}
