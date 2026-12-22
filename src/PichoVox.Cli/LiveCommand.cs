using System.Diagnostics;
using System.Text.Json;
using NAudio.CoreAudioApi;
using PichoVox.Audio.Windows;

namespace PichoVox.Cli;

internal static class LiveCommand
{
    public static async Task<int> RunAsync(string command, string[] args)
    {
        var options = new Dictionary<string, string>(StringComparer.Ordinal);
        var flags = new HashSet<string>();
        var allowed = new HashSet<string> { "--capture", "--render", "--direction", "--mic", "--remote", "--headset",
            "--seconds", "--profile", "--model", "--device", "--names", "--fixture", "--pt-fixture", "--en-fixture" };
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] is "--loopback" or "--captions" or "--check" or "--standby" or "--no-warmup")
            {
                if (!flags.Add(args[i])) throw new ArgumentException("Duplicate live flag.");
                continue;
            }
            if (!allowed.Contains(args[i]) || i + 1 >= args.Length || !options.TryAdd(args[i], args[++i]))
                throw new ArgumentException("Invalid live options; see help.");
        }
        var common = new HashSet<string> { "--seconds", "--profile", "--model", "--device", "--names" };
        common.UnionWith(command switch
        {
            "live" => ["--capture", "--render", "--direction", "--fixture"],
            "call-test" => ["--mic", "--remote", "--headset", "--pt-fixture", "--en-fixture"],
            _ => ["--mic", "--remote", "--headset"]
        });
        if (options.Keys.Any(key => !common.Contains(key)) || (command != "live" && flags.Contains("--loopback")))
            throw new ArgumentException("Option does not apply to this command.");
        if (flags.Contains("--standby") && (flags.Contains("--check") || Console.IsInputRedirected))
            throw new ArgumentException("Standby requires an interactive console and cannot be combined with --check.");
        string profile = options.GetValueOrDefault("--profile", "balanced");
        if (profile is not ("turbo" or "balanced" or "precision" or "speculative"))
            throw new ArgumentException("Invalid latency profile.");
        string[] names = options.TryGetValue("--names", out var words)
            ? words.Split(',', StringSplitOptions.TrimEntries).Distinct(StringComparer.Ordinal).ToArray() : [];
        if (names.Length > 32 || names.Any(n => n.Length == 0 || n.Any(char.IsControl) || System.Text.Encoding.UTF8.GetByteCount(n) > 128))
            throw new ArgumentException("Provide up to 32 comma-separated names of 1 to 128 UTF-8 bytes each.");
        string model = options.GetValueOrDefault("--model", profile == "speculative" || names.Length > 0 ? "nemotron" : "small");
        if (names.Length > 0 && model != "nemotron")
            throw new ArgumentException("Recognition names require Nemotron.");
        if (profile == "speculative" && model != "nemotron")
            throw new ArgumentException("The speculative profile requires Nemotron.");
        if (!int.TryParse(options.GetValueOrDefault("--seconds", "300"), out int seconds) || seconds is < 1 or > 3600)
            throw new ArgumentException("Duration must be 1–3600 seconds.");
        Console.WriteLine("PichoVox: consultando dispositivos de áudio...");
        var endpoints = AudioDevices.List();
        AudioEndpoint Endpoint(string option) => options.TryGetValue(option, out string? id)
            ? endpoints.SingleOrDefault(e => e.Id == id) ?? throw new ArgumentException($"Endpoint not found for {option}.")
            : throw new ArgumentException($"Required option: {option}.");
        var injection = new List<(AudioEndpoint Endpoint, string File)>();
        var routes = new List<LiveRouteConfig>();
        if (command == "live")
        {
            string direction = options.GetValueOrDefault("--direction", "");
            if (direction is not ("pt-en" or "en-pt")) throw new ArgumentException("Specify --direction pt-en|en-pt.");
            var capture = Endpoint("--capture");
            routes.Add(new(capture, Endpoint("--render"), flags.Contains("--loopback"), direction));
            if (options.TryGetValue("--fixture", out var file))
            {
                if (!flags.Contains("--loopback")) throw new ArgumentException("Fixture injection requires --loopback.");
                injection.Add((capture, Path.GetFullPath(file)));
            }
        }
        else
        {
            var mic = Endpoint("--mic");
            var remote = Endpoint("--remote");
            var headset = Endpoint("--headset");
            var cable = endpoints.SingleOrDefault(e => e.Flow == DataFlow.Render && AudioDevices.IsFreeCable(e.Name)
                && e.Name.StartsWith("CABLE Input", StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException("Free VB-CABLE input is missing.");
            if (AudioDevices.IsFreeCable(remote.Name) || AudioDevices.IsFreeCable(headset.Name) ||
                remote.Id == headset.Id || mic.Id == remote.Id || mic.Id == headset.Id)
                throw new ArgumentException("Microphone, dedicated remote output, headset and cable must be independent endpoints.");
            bool test = command == "call-test";
            if (test)
            {
                if (!options.TryGetValue("--pt-fixture", out var pt) || !options.TryGetValue("--en-fixture", out var en))
                    throw new ArgumentException("call-test requires both explicitly selected WAVs.");
                injection.Add((mic, Path.GetFullPath(pt)));
                injection.Add((remote, Path.GetFullPath(en)));
            }
            routes.Add(new(mic, cable, test, "pt-en"));
            routes.Add(new(remote, headset, true, "en-pt"));
        }
        foreach (var route in routes) AudioDevices.ValidateRoute(route.Capture, route.Render, route.Loopback);
        foreach (var source in routes.Where(r => r.Loopback))
        {
            if (source.Capture.Name == AudioDevices.DefaultName(DataFlow.Render, Role.Multimedia) ||
                source.Capture.Name == AudioDevices.DefaultName(DataFlow.Render, Role.Communications))
                throw new ArgumentException("Loopback input must be a dedicated endpoint, separate from default playback.");
        }
        foreach (var item in injection)
            if (item.File.StartsWith("\\\\", StringComparison.Ordinal) || !File.Exists(item.File) ||
                Path.GetExtension(item.File).ToLowerInvariant() != ".wav")
                throw new FileNotFoundException("Synthetic fixture must be an existing local WAV.");

        using var stop = new CancellationTokenSource();
        ConsoleCancelEventHandler cancel = (_, e) => { e.Cancel = true; stop.Cancel(); };
        Console.CancelKeyPress += cancel;
        var sessions = new List<LiveSession>();
        var tasks = new List<Task>();
        try
        {
            Console.WriteLine("PichoVox: iniciando processo de inferência local. Aguarde a inicialização dos modelos...");
            await using var worker = await InferenceWorker.StartAsync(stop.Token, binary: true,
                progress: message => Console.WriteLine($"PichoVox: {message}"));
            var initialize = worker.RequestAsync("initialize", new()
            {
                ["model"] = model, ["profile"] = profile,
                ["device"] = options.GetValueOrDefault("--device", "auto"), ["computeType"] = "auto"
            }, stop.Token);
            var startupTimer = Stopwatch.StartNew();
            while (!initialize.IsCompleted)
            {
                if (await Task.WhenAny(initialize, Task.Delay(5000, stop.Token)) == initialize || stop.IsCancellationRequested)
                    break;
                Console.WriteLine($"PichoVox: inicialização em andamento ({startupTimer.Elapsed.TotalSeconds:F0}s)...");
            }
            var configuration = await initialize;
            foreach (var route in routes)
            {
                Console.WriteLine($"PichoVox: preparando áudio {route.Direction}...");
                int sampleRate = configuration.GetProperty("ttsSampleRates").GetProperty(route.Direction == "pt-en" ? "en" : "pt").GetInt32();
                var session = new LiveSession(worker, route, profile, sampleRate, flags.Contains("--captions"));
                sessions.Add(session);
                await session.OpenAsync(stop.Token, names);
            }
            if (configuration.GetProperty("model").GetString() == "nemotron" && !flags.Contains("--no-warmup"))
            {
                foreach (var session in sessions)
                {
                    Console.WriteLine($"PichoVox: aquecendo a tradução ao vivo {session.Config.Direction}...");
                    var warmup = await session.WarmupAsync(stop.Token);
                    Console.WriteLine(JsonSerializer.Serialize(new { Warmup = warmup }));
                }
            }
            if (flags.Contains("--check"))
            {
                Console.WriteLine(JsonSerializer.Serialize(configuration));
                Console.WriteLine("CHECK OK: modelos, GPU/CPU e endpoints preparados. Captura não iniciada.");
                return 0;
            }
            Console.WriteLine($"PichoVox: modelos e rotas preparados em {startupTimer.Elapsed.TotalSeconds:F1}s.");
            if (flags.Contains("--standby"))
            {
                Console.WriteLine("STANDBY: modelos em memória. Pressione Enter para iniciar a captura ou Ctrl+C para sair.");
                try
                {
                    while (!stop.IsCancellationRequested)
                    {
                        if (Console.KeyAvailable && Console.ReadKey(true).Key == ConsoleKey.Enter) break;
                        await Task.Delay(100, stop.Token);
                    }
                }
                catch (OperationCanceledException) when (stop.IsCancellationRequested) { return 0; }
                if (stop.IsCancellationRequested) return 0;
            }
            var timer = Stopwatch.StartNew();
            Exception? fault = null;
            bool intentionalMute = false;
            try
            {
                Console.WriteLine(JsonSerializer.Serialize(configuration));
                foreach (var session in sessions)
                {
                    Console.WriteLine($"{session.Config.Direction}: {session.Config.Capture.Name} → {session.Config.Render.Name}");
                    session.Start();
                    tasks.Add(session.RunAsync(stop.Token));
                }
                Console.WriteLine($"READY: {profile}, {seconds}s; M mutes all, 1/2 toggles a direction, Ctrl+C stops.");
                stop.CancelAfter(TimeSpan.FromSeconds(seconds));
                if (injection.Count > 0) tasks.Add(InjectAsync(injection, stop.Token));
                while (!stop.IsCancellationRequested)
                {
                    foreach (var session in sessions)
                    {
                        if (session.CaptureFailure.IsCompleted) throw await session.CaptureFailure;
                        if (session.RenderFailure.IsCompleted) throw await session.RenderFailure;
                    }
                    foreach (var task in tasks.Where(t => t.IsFaulted)) await task;
                    if (!Console.IsInputRedirected && Console.KeyAvailable)
                    {
                        var key = Console.ReadKey(true).Key;
                        if (key == ConsoleKey.M)
                        {
                            intentionalMute = true;
                            bool mute = sessions.Any(s => !s.Muted);
                            foreach (var session in sessions) session.SetMuted(mute);
                        }
                        else if (key is ConsoleKey.D1 or ConsoleKey.D2)
                        {
                            int index = key == ConsoleKey.D1 ? 0 : 1;
                            if (index < sessions.Count) { intentionalMute = true; sessions[index].SetMuted(!sessions[index].Muted); }
                        }
                    }
                    if (timer.ElapsedMilliseconds >= 3000)
                    {
                        foreach (var session in sessions) Console.WriteLine(JsonSerializer.Serialize(new { Status = session.Snapshot() }));
                        timer.Restart();
                    }
                    await Task.Delay(100, stop.Token);
                }
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
            catch (Exception error) { fault = error; }
            finally
            {
                stop.Cancel();
                foreach (var session in sessions) session.SetMuted(true);
                try { await Task.WhenAll(tasks); }
                catch (OperationCanceledException) { }
                catch (Exception error) { fault ??= error; }
                if (fault is null && injection.Count > 0 && !intentionalMute && sessions.Any(s =>
                    s.PendingVoice || s.Playback.Completed == 0 || s.Playback.Completed != s.Playback.Enqueued || s.Playback.Discarded != 0))
                    fault = new IOException("Synthetic test did not complete playback of every committed segment in every direction.");
                Console.WriteLine(JsonSerializer.Serialize(new { Final = sessions.Select(s => s.Snapshot(includeLatencies: true)), Error = fault?.Message },
                    new JsonSerializerOptions { WriteIndented = true }));
            }
            if (fault is not null) throw fault;
            return 0;
        }
        finally
        {
            stop.Cancel();
            foreach (var session in sessions) session.Dispose();
            Console.CancelKeyPress -= cancel;
        }
    }

    private static async Task InjectAsync(List<(AudioEndpoint Endpoint, string File)> injection, CancellationToken cancellationToken)
    {
        await Task.Delay(500, cancellationToken);
        await Task.WhenAll(injection.Select(item => AudioInjection.PlayAsync(item.Endpoint, item.File, cancellationToken)));
    }
}
