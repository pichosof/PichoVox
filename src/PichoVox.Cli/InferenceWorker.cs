using System.Diagnostics;
using System.Buffers.Binary;
using System.Text.Json;

namespace PichoVox.Cli;

internal sealed class InferenceWorker : IAsyncDisposable
{
    private readonly Process process;
    private readonly Task stderr;
    private readonly Queue<string> recentErrors = new();
    private readonly object stderrGate = new();
    private readonly bool binary;
    private readonly SemaphoreSlim requestGate = new(1, 1);
    private int sequence;

    private InferenceWorker(Process process, bool binary, Action<string>? progress)
    {
        this.process = process;
        this.binary = binary;
        stderr = ObserveStderrAsync(progress);
    }

    private async Task ObserveStderrAsync(Action<string>? progress)
    {
        while (await process.StandardError.ReadLineAsync() is { } line)
        {
            const string prefix = "PICHO_STATUS ";
            if (line.StartsWith(prefix, StringComparison.Ordinal)) progress?.Invoke(line[prefix.Length..]);
            else
            {
                lock (stderrGate)
                {
                    if (recentErrors.Count == 10) recentErrors.Dequeue();
                    recentErrors.Enqueue(line);
                }
            }
        }
    }

    public static async Task<InferenceWorker> StartAsync(CancellationToken cancellationToken, bool binary = false,
        Action<string>? progress = null)
    {
        string root = FindRoot();
        string python = Path.Combine(root, ".tools", "inference", "Scripts", "python.exe");
        if (!File.Exists(python)) throw new FileNotFoundException("Inference environment missing. Run scripts/provision-models.ps1.");

        var start = new ProcessStartInfo(python)
        {
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new System.Text.UTF8Encoding(false),
            StandardOutputEncoding = System.Text.Encoding.UTF8,
            StandardErrorEncoding = System.Text.Encoding.UTF8
        };
        start.Environment["PYTHONIOENCODING"] = "utf-8";
        start.ArgumentList.Add(Path.Combine(root, "workers", "inference-python", "worker.py"));
        if (binary) start.ArgumentList.Add("--binary");
        var worker = new InferenceWorker(Process.Start(start) ?? throw new IOException("Unable to start inference worker."), binary, progress);
        try
        {
            var hello = await worker.RequestAsync("hello", new(), cancellationToken);
            if (hello.GetProperty("protocol").GetInt32() != 1)
                throw new IOException("Worker protocol version mismatch.");
            if (binary && !hello.GetProperty("capabilities").EnumerateArray().Any(x => x.GetString() == "binary-stream-v1"))
                throw new IOException("Worker does not support the streaming protocol.");
            return worker;
        }
        catch
        {
            await worker.DisposeAsync();
            throw;
        }
    }

    private string WorkerExitMessage()
    {
        lock (stderrGate)
        {
            string code = process.HasExited ? $" (exit {process.ExitCode})" : "";
            string detail = recentErrors.Count == 0 ? "" : $". Diagnóstico: {string.Join(" | ", recentErrors)}";
            return $"Inference worker ended unexpectedly{code}{detail}";
        }
    }

    public async Task<JsonElement> RequestAsync(string operation, Dictionary<string, object?> fields,
        CancellationToken cancellationToken)
    {
        if (binary) return (await RequestBinaryAsync(operation, fields, ReadOnlyMemory<byte>.Empty, cancellationToken)).Result;
        string id = (++sequence).ToString(System.Globalization.CultureInfo.InvariantCulture);
        fields.Add("id", id);
        fields.Add("version", 1);
        fields.Add("op", operation);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(operation == "translate" ? TimeSpan.FromMinutes(10) : TimeSpan.FromMinutes(3));
        try
        {
            await process.StandardInput.WriteLineAsync(JsonSerializer.Serialize(fields).AsMemory(), timeout.Token);
            await process.StandardInput.FlushAsync(timeout.Token);
            string? line = await process.StandardOutput.ReadLineAsync(timeout.Token);
            if (line is null) throw new IOException(WorkerExitMessage());
            using var response = JsonDocument.Parse(line);
            var answer = response.RootElement;
            if (answer.GetProperty("version").GetInt32() != 1 || answer.GetProperty("id").GetString() != id)
                throw new IOException("Invalid worker response ID or protocol version.");
            if (!answer.GetProperty("ok").GetBoolean())
                throw new InvalidOperationException(answer.GetProperty("error").GetProperty("message").GetString());
            return answer.GetProperty("result").Clone();
        }
        catch (OperationCanceledException error)
        {
            if (!process.HasExited) process.Kill(entireProcessTree: true);
            if (!cancellationToken.IsCancellationRequested)
                throw new TimeoutException($"Inference worker timed out during {operation}.", error);
            throw;
        }
    }

    public async Task<BinaryReply> RequestBinaryAsync(string operation, Dictionary<string, object?> fields,
        ReadOnlyMemory<byte> pcm, CancellationToken cancellationToken)
    {
        if (!binary) throw new InvalidOperationException("Worker is not using binary framing.");
        await requestGate.WaitAsync(cancellationToken);
        try
        {
            string id = (++sequence).ToString(System.Globalization.CultureInfo.InvariantCulture);
            fields.Add("id", id);
            fields.Add("version", 1);
            fields.Add("op", operation);
            byte[] header = JsonSerializer.SerializeToUtf8Bytes(fields);
            if (header.Length > 65536 || pcm.Length > 2097152) throw new IOException("Binary request too large.");
            byte[] prefix = new byte[8];
            BinaryPrimitives.WriteInt32LittleEndian(prefix, header.Length);
            BinaryPrimitives.WriteInt32LittleEndian(prefix.AsSpan(4), pcm.Length);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(operation is "initialize" or "stream-warmup" ? TimeSpan.FromMinutes(3) : TimeSpan.FromSeconds(15));
            var input = process.StandardInput.BaseStream;
            var output = process.StandardOutput.BaseStream;
            try
            {
                await input.WriteAsync(prefix, timeout.Token);
                await input.WriteAsync(header, timeout.Token);
                if (!pcm.IsEmpty) await input.WriteAsync(pcm, timeout.Token);
                await input.FlushAsync(timeout.Token);
                await output.ReadExactlyAsync(prefix, timeout.Token);
                int headerLength = BinaryPrimitives.ReadInt32LittleEndian(prefix);
                int audioLength = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(4));
                if (headerLength is < 1 or > 65536 || audioLength is < 0 or > 2097152)
                    throw new IOException("Invalid binary response length.");
                header = new byte[headerLength];
                var audio = new byte[audioLength];
                await output.ReadExactlyAsync(header, timeout.Token);
                if (audioLength != 0) await output.ReadExactlyAsync(audio, timeout.Token);
                using var response = JsonDocument.Parse(header);
                var answer = response.RootElement;
                if (answer.GetProperty("version").GetInt32() != 1 || answer.GetProperty("id").GetString() != id)
                    throw new IOException("Invalid worker response ID or version.");
                if (!answer.GetProperty("ok").GetBoolean())
                    throw new InvalidOperationException(answer.GetProperty("error").GetProperty("message").GetString());
                return new(answer.GetProperty("result").Clone(), audio);
            }
            catch (OperationCanceledException error)
            {
                if (!process.HasExited) process.Kill(entireProcessTree: true);
                if (!cancellationToken.IsCancellationRequested)
                    throw new TimeoutException($"Inference worker timed out during {operation}.", error);
                throw;
            }
            catch (EndOfStreamException error)
            {
                throw new IOException(WorkerExitMessage(), error);
            }
        }
        finally { requestGate.Release(); }
    }

    public async ValueTask DisposeAsync()
    {
        try
        {
            if (!process.HasExited)
            {
                process.StandardInput.Close();
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(3));
                try { await process.WaitForExitAsync(timeout.Token); }
                catch (OperationCanceledException) { process.Kill(entireProcessTree: true); await process.WaitForExitAsync(); }
            }
            await stderr;
        }
        finally { process.Dispose(); requestGate.Dispose(); }
    }

    private static string FindRoot()
    {
        foreach (string start in new[] { Environment.CurrentDirectory, AppContext.BaseDirectory })
        {
            for (var folder = new DirectoryInfo(start); folder is not null; folder = folder.Parent)
            {
                if (File.Exists(Path.Combine(folder.FullName, "workers", "inference-python", "worker.py")))
                    return folder.FullName;
            }
        }
        throw new DirectoryNotFoundException("Could not locate the PichoVox worker. Run the CLI from the project directory.");
    }
}

internal sealed record BinaryReply(JsonElement Result, byte[] Audio);
