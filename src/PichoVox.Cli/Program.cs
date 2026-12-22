using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using NAudio.CoreAudioApi;
using PichoVox.Audio.Windows;
using PichoVox.Cli;

Console.OutputEncoding = System.Text.Encoding.UTF8;
try
{
    if (args.Length == 0 || args[0] is "help" or "--help")
    {
        PrintHelp();
        return 0;
    }

    switch (args[0])
    {
        case "devices":
            if (args.Length != 1) throw new ArgumentException("devices accepts no options.");
            PrintDevices(AudioDevices.List());
            return 0;
        case "diagnose":
            if (args.Length != 1) throw new ArgumentException("diagnose accepts no options.");
            var endpoints = AudioDevices.List();
            var diagnostic = new
            {
                Os = RuntimeInformation.OSDescription,
                Architecture = RuntimeInformation.OSArchitecture.ToString(),
                Runtime = RuntimeInformation.FrameworkDescription,
                LogicalProcessors = Environment.ProcessorCount,
                Gpu = await QueryGpuAsync(),
                DefaultPlayback = AudioDevices.DefaultName(DataFlow.Render, Role.Multimedia),
                DefaultRecording = AudioDevices.DefaultName(DataFlow.Capture, Role.Multimedia),
                CommunicationsPlayback = AudioDevices.DefaultName(DataFlow.Render, Role.Communications),
                CommunicationsRecording = AudioDevices.DefaultName(DataFlow.Capture, Role.Communications),
                FreeCableCapture = endpoints.Any(e => e.Flow == DataFlow.Capture && AudioDevices.IsFreeCable(e.Name)),
                FreeCableRender = endpoints.Any(e => e.Flow == DataFlow.Render && AudioDevices.IsFreeCable(e.Name)),
                Endpoints = endpoints.Select(e => new { e.Id, e.Name, Flow = e.Flow.ToString(), e.SampleRate, e.Channels })
            };
            Console.WriteLine(JsonSerializer.Serialize(diagnostic, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        case "route":
            await RunRouteAsync(args[1..]);
            return 0;
        case "translate-file":
            return await TranslateFileAsync(args[1..]);
        case "live":
        case "call":
        case "call-test":
            return await LiveCommand.RunAsync(args[0], args[1..]);
        case "probe":
            if (args.Length != 1) throw new ArgumentException("probe accepts no options.");
            var results = await CableProbe.RunAsync();
            Console.WriteLine(JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
            return results.Success ? 0 : 2;
        case "probe-isolation":
            if (args.Length != 2) throw new ArgumentException("probe-isolation requires a dedicated render endpoint ID.");
            var isolation = await IsolationProbe.RunAsync(args[1]);
            Console.WriteLine(JsonSerializer.Serialize(isolation, new JsonSerializerOptions { WriteIndented = true }));
            return isolation.Success ? 0 : 2;
        case "cable-meter":
            if (args.Length != 2 || !int.TryParse(args[1], out int duration) || duration is < 1 or > 30)
                throw new ArgumentException("cable-meter requires a duration between 1 and 30 seconds.");
            var received = await CableReceiveMonitor.MeasureAsync(TimeSpan.FromSeconds(duration), CancellationToken.None);
            Console.WriteLine(JsonSerializer.Serialize(received));
            return received.ReceivedBytes > 0 ? 0 : 2;
        default:
            throw new ArgumentException($"Unknown command: {args[0]}");
    }
}
catch (Exception error)
{
    Console.Error.WriteLine($"PichoVox: {error.Message}");
    return 1;
}

static void PrintHelp() => Console.WriteLine("""
    PichoVox — audio and offline file translation laboratory
    devices                       List active capture and render endpoint IDs
    diagnose                      JSON diagnostics, without meeting content
    probe                         Send and detect a synthetic tone over free VB-CABLE
    probe-isolation <render ID>   Test free cable and independent render loopback using synthetic tones
    cable-meter <seconds>         Measure receive bytes and peak on free VB-CABLE (1–30s)
    route --capture <ID> --render <ID> --bypass [--loopback] [--seconds <1-3600>]
    translate-file --input <WAV> --output <WAV> --direction <pt-en|en-pt>
      [--model <tiny|base|small>] [--device <auto|cpu|cuda>]
      [--compute <auto|int8|int8_float16|float16|float32>] [--mode <cascade|whisper-translate>]
    live --capture <ID> --render <ID> --direction <pt-en|en-pt> [--loopback]
      [--fixture <WAV>] [--profile <turbo|balanced|precision|speculative>] [--seconds <1-3600>] [--captions]
      The speculative profile and optional --names <name1,name2,...> use --model nemotron.
    call --mic <ID> --remote <render ID> --headset <ID> [--profile <profile>] [--seconds <1-3600>] [--captions] [--check]
    call-test --mic <render ID> --remote <render ID> --headset <ID> --pt-fixture <WAV> --en-fixture <WAV>
      [--profile <profile>] [--seconds <1-3600>]
    live, call, call-test: [--model <small|base|tiny|nemotron>] [--device <auto|cuda|cpu>]
      --standby waits for Enter after loading models; --no-warmup skips the extra live-route warm-up.
      nemotron uses the streaming Rust core (scripts/build-nemo.ps1).

    --bypass explicitly forwards original audio. Use only in a controlled test.
    --loopback captures a selected render endpoint; assign the conference to a
    separate, unused output to avoid capturing the translated headphone output.
    During route: M toggles mute, Ctrl+C stops. Default duration: 30 seconds.
    """);

static async Task<int> TranslateFileAsync(string[] options)
{
    var fields = new Dictionary<string, string>(StringComparer.Ordinal);
    var allowed = new HashSet<string> { "--input", "--output", "--direction", "--model", "--device", "--compute", "--mode" };
    for (int i = 0; i < options.Length; i += 2)
    {
        if (i + 1 == options.Length || !allowed.Contains(options[i]) || !fields.TryAdd(options[i], options[i + 1]))
            throw new ArgumentException("Invalid translate-file options; see help.");
    }
    if (!fields.TryGetValue("--input", out var input) || !fields.TryGetValue("--output", out var output) ||
        !fields.TryGetValue("--direction", out var direction) || direction is not ("pt-en" or "en-pt"))
        throw new ArgumentException("translate-file requires --input, --output and --direction pt-en|en-pt.");
        if (fields.GetValueOrDefault("--model", "small") is not ("tiny" or "base" or "small"))
            throw new ArgumentException("translate-file supports tiny, base or small. Use live or call for Nemotron.");
    using var cancellation = new CancellationTokenSource();
    ConsoleCancelEventHandler stop = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
    Console.CancelKeyPress += stop;
    try
    {
        await using var worker = await InferenceWorker.StartAsync(cancellation.Token);
        var profile = await worker.RequestAsync("initialize", new()
        {
            ["model"] = fields.GetValueOrDefault("--model", "small"),
            ["device"] = fields.GetValueOrDefault("--device", "auto"),
            ["computeType"] = fields.GetValueOrDefault("--compute", "auto")
        }, cancellation.Token);
        var result = await worker.RequestAsync("translate", new()
        {
            ["input"] = Path.GetFullPath(input), ["output"] = Path.GetFullPath(output),
            ["direction"] = direction, ["mode"] = fields.GetValueOrDefault("--mode", "cascade")
        }, cancellation.Token);
        Console.WriteLine(JsonSerializer.Serialize(new { profile, result }, new JsonSerializerOptions { WriteIndented = true }));
        return result.GetProperty("status").GetString() == "ok" ? 0 : 2;
    }
    finally { Console.CancelKeyPress -= stop; }
}

static void PrintDevices(IReadOnlyList<AudioEndpoint> devices)
{
    foreach (var device in devices)
    {
        Console.WriteLine($"{device.Flow,-7} {device.Name} ({device.SampleRate} Hz, {device.Channels} ch)");
        Console.WriteLine($"        {device.Id}");
    }
}

static async Task<string?> QueryGpuAsync()
{
    try
    {
        using var process = Process.Start(new ProcessStartInfo("nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader")
        { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true });
        if (process is null) return null;
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(3));
        var output = process.StandardOutput.ReadToEndAsync(timeout.Token);
        try { await process.WaitForExitAsync(timeout.Token); }
        catch (OperationCanceledException) { process.Kill(); return null; }
        return process.ExitCode == 0 ? (await output).Trim() : null;
    }
    catch (System.ComponentModel.Win32Exception) { return null; }
}

static async Task RunRouteAsync(string[] options)
{
    string? captureId = null, renderId = null;
    bool bypass = false, loopback = false;
    int seconds = 30;
    for (int i = 0; i < options.Length; i++)
    {
        switch (options[i])
        {
            case "--capture" when i + 1 < options.Length: captureId = options[++i]; break;
            case "--render" when i + 1 < options.Length: renderId = options[++i]; break;
            case "--loopback": loopback = true; break;
            case "--bypass": bypass = true; break;
            case "--seconds" when i + 1 < options.Length && int.TryParse(options[++i], out seconds): break;
            default: throw new ArgumentException("Invalid route options; see help.");
        }
    }
    if (!bypass || captureId is null || renderId is null || seconds is < 1 or > 3600)
        throw new ArgumentException("Explicit --capture, --render and --bypass are required, with seconds 1–3600.");

    var devices = AudioDevices.List();
    var capture = devices.SingleOrDefault(d => d.Id == captureId) ?? throw new ArgumentException("Capture endpoint not found.");
    var render = devices.SingleOrDefault(d => d.Id == renderId) ?? throw new ArgumentException("Render endpoint not found.");
    using var route = new BypassRoute(capture, render, loopback);
    using var cancellation = new CancellationTokenSource(TimeSpan.FromSeconds(seconds));
    ConsoleCancelEventHandler stop = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
    Console.CancelKeyPress += stop;
    try
    {
        Console.WriteLine($"BYPASS active: {capture.Name} → {render.Name} (original audio; no translation)");
        route.Start();
        bool muted = false;
        var timer = Stopwatch.StartNew();
        while (!cancellation.IsCancellationRequested)
        {
            if (route.Failure.IsCompleted) throw await route.Failure;
            if (!Console.IsInputRedirected && Console.KeyAvailable && Console.ReadKey(true).Key == ConsoleKey.M)
            {
                muted = !muted;
                route.SetMuted(muted);
            }
            if (timer.ElapsedMilliseconds >= 1000)
            {
                var status = route.Metrics();
                Console.WriteLine($"queue={status.QueueMilliseconds:F1}ms peak={status.Peak:F3} " +
                    $"captured={status.CapturedBytes}B rejected={status.RejectedBytes}B " +
                    $"silence={status.InsertedSilenceMilliseconds:F0}ms muted={status.Muted}");
                timer.Restart();
            }
            await Task.Delay(50, cancellation.Token);
        }
    }
    catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }
    finally { Console.CancelKeyPress -= stop; }
    if (route.Failure.IsCompleted) throw await route.Failure;
    var final = route.Metrics();
    Console.WriteLine($"Final: captured={final.CapturedBytes}B rejected={final.RejectedBytes}B " +
        $"silence={final.InsertedSilenceMilliseconds:F0}ms");
    Console.WriteLine("Route stopped.");
}
