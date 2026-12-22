using System.Text.Json;
using PichoVox.Audio.Windows;

namespace PichoVox.Cli;

internal sealed record LiveRouteConfig(AudioEndpoint Capture, AudioEndpoint Render, bool Loopback, string Direction);

internal sealed class LiveSession : IDisposable
{
    private readonly InferenceWorker worker;
    private readonly LiveAudioCapture source;
    private readonly LiveAudioOutput sink;
    private readonly object routeGate = new();
    private readonly StreamingNormalizer normalizer;
    private readonly string session = Guid.NewGuid().ToString("N");
    private readonly string profile;
    private readonly bool captions;
    private readonly byte[] batch;
    private int batchLength;
    private double batchStartMs;
    private long sequence;
    private long lastSegment;
    private long generation;
    private long noSpeechCommits;
    private long discardedCommits;
    private long asrRealignments;
    private long asrSkippedTails;
    private volatile bool pending;

    public LiveSession(InferenceWorker worker, LiveRouteConfig config, string profile, int sampleRate, bool captions)
    {
        this.worker = worker;
        Config = config;
        this.profile = profile;
        this.captions = captions;
        // Poll provisional audio every 32 ms without changing the other profiles.
        batch = new byte[profile switch { "speculative" => 1024, "precision" => 4096, _ => 2048 }];
        AudioDevices.ValidateRoute(config.Capture, config.Render, config.Loopback);
        source = new LiveAudioCapture(config.Capture, config.Loopback);
        try
        {
            normalizer = new StreamingNormalizer(source.Format);
            sink = new LiveAudioOutput(config.Render, sampleRate);
        }
        catch { source.Dispose(); throw; }
    }

    public LiveRouteConfig Config { get; }
    public bool Muted => source.Muted;
    public bool PendingVoice => pending;
    public PlaybackSnapshot Playback => sink.Snapshot();
    public Task<Exception> CaptureFailure => source.Failure;
    public Task<Exception> RenderFailure => sink.Failure;

    public async Task OpenAsync(CancellationToken cancellationToken, string[] names) =>
        await worker.RequestBinaryAsync("stream-open", new()
        {
            ["session"] = session, ["direction"] = Config.Direction, ["profile"] = profile, ["names"] = names
        }, ReadOnlyMemory<byte>.Empty, cancellationToken);

    public async Task<JsonElement> WarmupAsync(CancellationToken cancellationToken)
    {
        var reply = await worker.RequestBinaryAsync("stream-warmup", new() { ["session"] = session },
            ReadOnlyMemory<byte>.Empty, cancellationToken);
        if (reply.Audio.Length != 0) throw new IOException("Warm-up must not send audio to playback.");
        return reply.Result;
    }

    public void Start()
    {
        sink.Start();
        source.Start();
    }

    public void SetMuted(bool value)
    {
        lock (routeGate)
        {
            if (value) { sink.SetMuted(true); source.SetMuted(true); }
            else { source.SetMuted(false); sink.SetMuted(false); }
        }
    }

    public object Snapshot(bool includeLatencies = false)
    {
        var metrics = sink.Snapshot();
        return new { Direction = Config.Direction, Capture = Config.Capture.Name, Render = Config.Render.Name,
            Muted, PendingVoice = pending, InputQueueMs = source.QueuedMilliseconds, InputPeakQueueMs = source.PeakQueuedMilliseconds,
            SentBatches = Interlocked.Read(ref sequence),
            LastCommittedSegment = Interlocked.Read(ref lastSegment), NoSpeechCommits = Interlocked.Read(ref noSpeechCommits),
            DiscardedCommits = Interlocked.Read(ref discardedCommits),
            AsrRealignments = Interlocked.Read(ref asrRealignments), AsrSkippedTails = Interlocked.Read(ref asrSkippedTails),
            LatencySummary = includeLatencies ? Summary(metrics.Latencies) : null,
            Output = includeLatencies ? metrics : metrics with { Latencies = Array.Empty<PlaybackLatency>() } };
    }

    private static object Summary(IReadOnlyList<PlaybackLatency> latencies) => new
    {
        Samples = latencies.Count,
        SourceUnits = latencies.Count(x => !x.Continuation),
        EarlyChunks = latencies.Count(x => x.Reason == "speculative"),
        ReusedPredictions = latencies.Count(x => x.Prepared),
        FirstOutputMs = Percentiles(latencies.Where(x => !x.Continuation).Select(x => x.FromSpeechStartMs)),
        FromSpeechStartMs = Percentiles(latencies.Select(x => x.FromSpeechStartMs)),
        FromSpeechEndMs = Percentiles(latencies.Select(x => x.FromSpeechEndMs)),
        FromCommitMs = Percentiles(latencies.Select(x => x.FromCommitMs)),
        InferenceMs = Percentiles(latencies.Select(x => x.InferenceMs)),
        AsrMs = Percentiles(latencies.Select(x => x.AsrMs)),
        ReviewMs = Percentiles(latencies.Select(x => x.ReviewMs)),
        TranslationMs = Percentiles(latencies.Select(x => x.TranslationMs)),
        SynthesisMs = Percentiles(latencies.Select(x => x.SynthesisMs)),
        PlaybackWaitMs = Percentiles(latencies.Select(x => x.PlaybackWaitMs))
    };

    private static object? Percentiles(IEnumerable<double> samples)
    {
        var sorted = samples.Order().ToArray();
        if (sorted.Length == 0) return null;
        double Rank(double probability) => Math.Round(sorted[(int)Math.Ceiling(probability * sorted.Length) - 1], 2);
        double median = (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        return new { P50 = Math.Round(median, 2), P95 = Rank(0.95), P99 = Rank(0.99) };
    }

    public async Task RunAsync(CancellationToken cancellationToken)
    {
        double lastCaptureMs = 0;
        bool flushed = true;
        int idleMs = profile == "precision" ? 700 : 300;
        int readTimeoutMs = profile == "precision" ? 120 : 80;
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                if (source.Failure.IsCompleted) throw await source.Failure;
                if (sink.Failure.IsCompleted) throw await sink.Failure;
                if (source.Generation != generation)
                {
                    generation = source.Generation;
                    batchLength = 0;
                    normalizer.Reset();
                    flushed = true;
                    await Request("stream-reset", new(), ReadOnlyMemory<byte>.Empty, cancellationToken);
                }

                CapturedPacket packet;
                using var readTimeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                readTimeout.CancelAfter(pending ? 20 : readTimeoutMs);
                try { packet = await source.ReadAsync(readTimeout.Token); }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    // WASAPI loopback endpoints may stop delivering callbacks entirely while idle.
                    if (!flushed && !source.Muted && AudioClock.NowMs - lastCaptureMs >= idleMs)
                    {
                        if (batchLength > 0)
                        {
                            int padded = (batchLength + 1023) / 1024 * 1024;
                            batch.AsSpan(batchLength, padded - batchLength).Clear();
                            await PushAsync(padded, cancellationToken);
                        }
                        await Request("stream-flush", new() { ["commitMs"] = AudioClock.NowMs }, ReadOnlyMemory<byte>.Empty, cancellationToken);
                        normalizer.Reset();
                        flushed = true;
                    }
                    else if (pending && !source.Muted && source.Generation == generation)
                    {
                        await Request("stream-poll", new(), ReadOnlyMemory<byte>.Empty, cancellationToken);
                    }
                    continue;
                }

                if (packet.Generation != generation || source.Muted || packet.Generation != source.Generation) continue;
                lastCaptureMs = packet.StartMs + packet.Pcm.Length * 1000d / source.Format.AverageBytesPerSecond;
                flushed = false;
                byte[] pcm = normalizer.Convert(packet.Pcm);
                int offset = 0;
                while (offset < pcm.Length && !source.Muted && source.Generation == generation)
                {
                    if (batchLength == 0) batchStartMs = packet.StartMs + offset * 1000d / (StreamingNormalizer.SampleRate * 2);
                    int count = Math.Min(batch.Length - batchLength, pcm.Length - offset);
                    pcm.AsSpan(offset, count).CopyTo(batch.AsSpan(batchLength));
                    batchLength += count;
                    offset += count;
                    if (batchLength == batch.Length) await PushAsync(batchLength, cancellationToken);
                }
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { }
        catch (IOException) when (cancellationToken.IsCancellationRequested) { }
    }

    private async Task PushAsync(int count, CancellationToken cancellationToken)
    {
        await Request("stream-push", new() { ["sequence"] = sequence++, ["captureStartMs"] = batchStartMs },
            batch.AsMemory(0, count), cancellationToken);
        batchLength = 0;
    }

    private async Task Request(string operation, Dictionary<string, object?> fields, ReadOnlyMemory<byte> pcm,
        CancellationToken cancellationToken)
    {
        fields.Add("session", session);
        fields.Add("queuedMs", sink.QueuedMilliseconds);
        long requestedGeneration = generation;
        var reply = await worker.RequestBinaryAsync(operation, fields, pcm, cancellationToken);
        if (reply.Result.TryGetProperty("asrRealignments", out var aligned))
            Interlocked.Add(ref asrRealignments, aligned.GetInt32());
        if (reply.Result.TryGetProperty("asrSkippedTails", out var skipped))
            Interlocked.Add(ref asrSkippedTails, skipped.GetInt32());
        pending = reply.Result.TryGetProperty("pending", out var more) && more.GetBoolean();
        if (!reply.Result.TryGetProperty("segments", out var segments)) return;
        int offset = 0;
        foreach (var segment in segments.EnumerateArray())
        {
            long segmentId = segment.GetProperty("segmentId").GetInt64();
            int length = segment.GetProperty("audioBytes").GetInt32();
            if (segmentId != lastSegment + 1 || length < 0 || length % 2 != 0 || length > reply.Audio.Length - offset)
                throw new IOException("Out-of-order speech commit or invalid PCM payload.");
            Interlocked.Exchange(ref lastSegment, segmentId);
            if (length == 0) Interlocked.Increment(ref noSpeechCommits);
            else
            {
                if (segment.GetProperty("sampleRate").GetInt32() != sink.SampleRate)
                    throw new IOException("Synthesized sample rate changed during the session.");
                double Optional(string key) => segment.TryGetProperty(key, out var value) ? value.GetDouble() : 0;
                var timing = new SpeechTiming(segmentId, segment.GetProperty("speechStartMs").GetDouble(),
                    segment.GetProperty("speechEndMs").GetDouble(), segment.GetProperty("commitSourceMs").GetDouble(),
                    segment.GetProperty("totalMs").GetDouble(), segment.GetProperty("reason").GetString() ?? "unknown",
                    segment.GetProperty("lengthScale").GetDouble(), Optional("asrMs"), Optional("mtMs"),
                    Optional("ttsMs"), Optional("cpuQueueMs"), Optional("readyWaitMs"), Optional("reviewMs"),
                    segment.TryGetProperty("continuation", out var continuation) && continuation.GetBoolean(),
                    segment.TryGetProperty("prepared", out var prepared) && prepared.GetBoolean());
                // A mute and unmute must not slip between verifying the generation and enqueueing.
                bool accepted;
                lock (routeGate)
                {
                    accepted = requestedGeneration == source.Generation && !source.Muted && !cancellationToken.IsCancellationRequested;
                    if (accepted) sink.Enqueue(reply.Audio.AsSpan(offset, length), timing);
                    else Interlocked.Increment(ref discardedCommits);
                }
                if (captions && accepted)
                    Console.WriteLine($"[{Config.Direction}] {segment.GetProperty("translation").GetString()}");
            }
            offset += length;
        }
        if (offset != reply.Audio.Length) throw new IOException("Unclaimed synthesized PCM payload.");
    }

    public void Dispose()
    {
        try { sink.Dispose(); }
        finally { source.Dispose(); }
    }
}
