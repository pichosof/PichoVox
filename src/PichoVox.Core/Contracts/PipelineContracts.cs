namespace PichoVox.Core.Contracts;

public enum Direction { PortugueseToEnglish, EnglishToPortuguese }
public enum SessionState { Stopped, Starting, Running, Degraded, Stopping, Faulted }
public enum PcmEncoding { Signed16LittleEndian, Float32LittleEndian }

public sealed record SessionConfig(Guid SessionId, Direction Direction, string SourceLanguage,
    string TargetLanguage, string CaptureDeviceId, string RenderDeviceId, string EngineProfile);

// Monotonic timestamps are TimeProvider.System.GetTimestamp() values on the local host.
public sealed record AudioFrame(Guid SessionId, Direction Direction, long Sequence,
    long CaptureTimestamp, int SampleRate, int Channels, PcmEncoding Encoding, ReadOnlyMemory<byte> Pcm);

public sealed record SpeechSegment(Guid SessionId, Direction Direction, long SegmentId,
    long StartTimestamp, long EndTimestamp, int SampleRate, ReadOnlyMemory<byte> MonoPcm16);

public sealed record TranscriptUpdate(Guid SessionId, long SegmentId, int Revision,
    string Text, bool IsFinal, double Stability);

public sealed record TranslationUpdate(Guid SessionId, long SegmentId, int Revision,
    string TargetLanguage, string Text, bool IsCommitted);

public sealed record SynthesizedAudio(Guid SessionId, long SegmentId, long Sequence,
    int SampleRate, ReadOnlyMemory<byte> MonoPcm16);

public sealed record PipelineStatus(Guid SessionId, SessionState State, TimeSpan QueuedAudio,
    TimeSpan? FirstOutputLatency, string? LastError);

public interface IAudioSource
{
    IAsyncEnumerable<AudioFrame> CaptureAsync(SessionConfig session, CancellationToken cancellationToken);
}

public interface IAudioSink
{
    ValueTask PlayAsync(SynthesizedAudio audio, CancellationToken cancellationToken);
}

public interface IVoiceActivityDetector
{
    IAsyncEnumerable<SpeechSegment> SegmentAsync(IAsyncEnumerable<AudioFrame> frames,
        CancellationToken cancellationToken);
}

public interface ISpeechRecognizer
{
    IAsyncEnumerable<TranscriptUpdate> RecognizeAsync(SpeechSegment segment, string language,
        CancellationToken cancellationToken);
}

public interface ITextTranslator
{
    ValueTask<TranslationUpdate> TranslateAsync(TranscriptUpdate transcript, string sourceLanguage,
        string targetLanguage, CancellationToken cancellationToken);
}

public interface ISpeechSynthesizer
{
    IAsyncEnumerable<SynthesizedAudio> SynthesizeAsync(TranslationUpdate committedTranslation,
        CancellationToken cancellationToken);
}

/// <summary>One incremental speech-to-speech session. Each session owns its state and sequence.</summary>
public interface ITranslationEngine
{
    IAsyncEnumerable<SynthesizedAudio> TranslateAsync(SessionConfig session,
        IAsyncEnumerable<AudioFrame> frames, CancellationToken cancellationToken);
}
