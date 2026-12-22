using NAudio.CoreAudioApi;

namespace PichoVox.Audio.Windows;

public sealed record AudioEndpoint(string Id, string Name, DataFlow Flow, int SampleRate, int Channels);

public static class AudioDevices
{
    public static IReadOnlyList<AudioEndpoint> List()
    {
        using var enumerator = new MMDeviceEnumerator();
        var devices = new List<AudioEndpoint>();
        foreach (var device in enumerator.EnumerateAudioEndPoints(DataFlow.All, DeviceState.Active))
        {
            using (device)
            {
                using var client = device.AudioClient;
                var format = client.MixFormat;
                devices.Add(new(device.ID, device.FriendlyName, device.DataFlow,
                    format.SampleRate, format.Channels));
            }
        }
        return devices;
    }

    public static string? DefaultName(DataFlow flow, Role role)
    {
        using var enumerator = new MMDeviceEnumerator();
        if (!enumerator.HasDefaultAudioEndpoint(flow, role)) return null;
        using var device = enumerator.GetDefaultAudioEndpoint(flow, role);
        return device.FriendlyName;
    }

    public static void ValidateRoute(AudioEndpoint capture, AudioEndpoint render, bool loopback)
    {
        if (capture.Flow != (loopback ? DataFlow.Render : DataFlow.Capture) || render.Flow != DataFlow.Render)
            throw new ArgumentException("Capture/render endpoint direction is invalid.");
        if (capture.Id.Equals(render.Id, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Capture and render cannot use the same endpoint.");
        if (IsFreeCable(capture.Name) && IsFreeCable(render.Name))
            throw new ArgumentException("Routing the free VB-CABLE output into its own input would cause feedback.");
    }

    public static bool IsFreeCable(string name) =>
        name.Contains("VB-Audio Virtual Cable", StringComparison.OrdinalIgnoreCase);
}
