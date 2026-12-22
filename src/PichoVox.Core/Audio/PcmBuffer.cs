namespace PichoVox.Core.Audio;

/// <summary>A bounded, frame-aligned PCM ring. Overflow rejects a complete write.</summary>
public sealed class PcmBuffer
{
    private readonly object gate = new();
    private readonly byte[] storage;
    private readonly int blockAlign;
    private int readPosition;
    private int writePosition;
    private int count;
    private long rejectedBytes;
    private long silenceBytes;

    public PcmBuffer(int capacityBytes, int blockAlign)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockAlign);
        ArgumentOutOfRangeException.ThrowIfLessThan(capacityBytes, blockAlign);
        if (capacityBytes % blockAlign != 0)
            throw new ArgumentException("Capacity must be frame-aligned.", nameof(capacityBytes));

        storage = new byte[capacityBytes];
        this.blockAlign = blockAlign;
    }

    public bool TryWrite(ReadOnlySpan<byte> source)
    {
        ValidateAlignment(source.Length);
        lock (gate)
        {
            if (source.Length > storage.Length - count)
            {
                rejectedBytes += source.Length;
                return false;
            }

            int first = Math.Min(source.Length, storage.Length - writePosition);
            source[..first].CopyTo(storage.AsSpan(writePosition));
            source[first..].CopyTo(storage);
            writePosition = (writePosition + source.Length) % storage.Length;
            count += source.Length;
            return true;
        }
    }

    /// <summary>Reads available complete PCM frames and fills the rest with silence.</summary>
    public int Read(Span<byte> destination)
    {
        ValidateAlignment(destination.Length);
        lock (gate)
        {
            int available = Math.Min(count, destination.Length);
            int first = Math.Min(available, storage.Length - readPosition);
            storage.AsSpan(readPosition, first).CopyTo(destination);
            storage.AsSpan(0, available - first).CopyTo(destination[first..]);
            destination[available..].Clear();
            readPosition = (readPosition + available) % storage.Length;
            count -= available;
            silenceBytes += destination.Length - available;
            return available;
        }
    }

    public void Clear()
    {
        lock (gate)
        {
            Array.Clear(storage);
            readPosition = writePosition = count = 0;
        }
    }

    public PcmBufferSnapshot Snapshot()
    {
        lock (gate)
            return new(count, storage.Length, rejectedBytes, silenceBytes);
    }

    private void ValidateAlignment(int bytes)
    {
        if (bytes % blockAlign != 0)
            throw new ArgumentException("PCM data must contain complete frames.");
    }
}

public readonly record struct PcmBufferSnapshot(
    int BufferedBytes, int CapacityBytes, long RejectedBytes, long SilenceBytes);
