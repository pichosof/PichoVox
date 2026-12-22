"""Generate consent-free synthetic WAV fixtures and benchmark persistent workers."""
import argparse
import csv
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
import wave

from catalog import ARTIFACTS, ROOT, require_verified


class Client:
    def __init__(self, log, root):
        self.log = log.open("w", encoding="utf-8")
        self.process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("worker.py")),
                                         "--models-root", str(root)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8")
        self.sequence = 0
        self.responses = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def request(self, op, **fields):
        self.sequence += 1
        request_id = str(self.sequence)
        request = dict(id=request_id, version=1, op=op, **fields)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        answer = self.responses.get(timeout=360)
        if answer is None:
            try:
                exit_code = self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                exit_code = "unknown"
            raise RuntimeError(f"Worker exited (code {exit_code}); see {self.log.name}.")
        answer = json.loads(answer)
        if answer.get("id") != request_id or answer.get("version") != 1:
            raise RuntimeError("Invalid worker response.")
        if not answer["ok"]:
            raise RuntimeError(answer["error"]["message"])
        return answer["result"]

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
            self.log.close()


def gpu_memory():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=True)
        return int(result.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def working_set(pid):
    if os.name != "nt":
        return None, None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (field, ctypes.c_size_t) for field in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
             "PeakPagefileUsage")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        return None, None
    try:
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None, None
        return round(counters.WorkingSetSize / 1048576, 2), round(counters.PeakWorkingSetSize / 1048576, 2)
    finally:
        kernel.CloseHandle(handle)


def word_error_rate(reference, hypothesis):
    def words(text):
        return re.findall(r"\w+", text.casefold())

    source, target = words(reference), words(hypothesis)
    previous = list(range(len(target) + 1))
    for i, first in enumerate(source, 1):
        current = [i]
        for j, second in enumerate(target, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (first != second)))
        previous = current
    return round(previous[-1] / max(1, len(source)), 4)


def fixtures(folder, reuse=None):
    from piper_tts import PiperVoice

    definitions = json.loads((ROOT / "tests" / "inference" / "fixtures.json").read_text(encoding="utf-8"))
    voices = ({lang: PiperVoice.load(next(require_verified(ARTIFACTS, f"tts-{lang}").glob("*.onnx")))
               for lang in ("pt", "en")} if reuse is None else None)
    for fixture in definitions:
        path = (folder if reuse is None else reuse) / f"{fixture['id']}.wav"
        if voices is not None:
            with wave.open(str(path), "wb") as wav:
                voices[fixture["direction"].split("-")[0]].synthesize_wav(fixture["text"], wav)
        elif not path.is_file():
            raise FileNotFoundError(path)
        fixture["path"] = str(path)
    silence = folder / "silence.wav"
    with wave.open(str(silence), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(bytes(32000))
    return definitions, silence


def benchmark_profile(profile, folder, definitions, silence, compare_whisper):
    model, device, precision = profile.split(":")
    name = profile.replace(":", "-")
    folder = folder / name
    folder.mkdir()
    data = {"profile": profile, "gpuBeforeMiB": gpu_memory(), "results": []}
    client = Client(folder / "worker.log", ARTIFACTS)
    try:
        worker_pid = client.request("hello")["workerPid"]
        started = time.perf_counter()
        data["configuration"] = client.request("initialize", model=model, device=device, computeType=precision)
        data["initializationMs"] = round((time.perf_counter() - started) * 1000, 3)
        data["gpuAfterLoadMiB"] = gpu_memory()
        for fixture in definitions:
            modes = ["cascade", "whisper-translate"] if compare_whisper and fixture["direction"] == "pt-en" else ["cascade"]
            for mode in modes:
                result = client.request("translate", input=fixture["path"], output=str(folder / f"{fixture['id']}-{mode}.wav"),
                                        direction=fixture["direction"], mode=mode)
                rss, peak = working_set(worker_pid)
                result.update(profile=profile, fixture=fixture["id"], sourceText=fixture["text"], reference=fixture["reference"],
                              gpuUsedMiB=gpu_memory(), workerRssMiB=rss, workerPeakRssMiB=peak)
                if result.get("transcript"):
                    result["wer"] = word_error_rate(fixture["text"], result["transcript"])
                data["results"].append(result)
                print(f"{profile} {fixture['id']} {mode}: {result['status']} {result['totalMs']} ms", flush=True)
        data["silence"] = client.request("translate", input=str(silence), output=str(folder / "silence-out.wav"),
                                          direction="pt-en")
        client.request("shutdown")
    except Exception as error:
        data["error"] = str(error)
        print(f"{profile}: {error}", flush=True)
    finally:
        client.close()
    return data


def save(folder, results):
    (folder / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [row for profile in results for row in profile["results"]]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Benchmark de inferência local", "", "Amostras sintéticas Piper; tempos após aquecimento. VRAM é uso global da GPU, não exclusivo do worker.", "",
             "| Perfil | Resultado | P50 tempo (ms) | RTF médio | Pico RAM worker (MiB) |", "|---|---:|---:|---:|---:|"]
    for profile in results:
        measured = [row for row in profile["results"] if row.get("status") == "ok" and row.get("mode") == "cascade"]
        if measured:
            peaks = [row["workerPeakRssMiB"] for row in measured if row["workerPeakRssMiB"] is not None]
            status = f"{len(measured)} (parcial)" if profile.get("error") else str(len(measured))
            lines.append(f"| {profile['profile']} | {status} | {statistics.median(row['totalMs'] for row in measured):.1f} | "
                         f"{statistics.mean(row['realTimeFactor'] for row in measured):.3f} | {max(peaks) if peaks else 'n/d'} |")
        else:
            lines.append(f"| {profile['profile']} | {profile.get('error', 'sem saída')} | — | — | — |")
    errors = [profile for profile in results if profile.get("error")]
    if errors:
        lines.extend(["", "## Falhas", ""])
        lines.extend(f"- {profile['profile']}: {profile['error']}" for profile in errors)
    lines.extend(["", "## Saídas e referências", ""])
    for row in rows:
        lines.extend([f"### {row['profile']} / {row['fixture']} / {row['mode']}", "", f"- Original: {row['sourceText']}",
                      f"- Transcrição: {row.get('transcript')}", f"- Tradução: {row.get('translation')}",
                      f"- Referência: {row['reference']}", ""])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", default=["tiny:cpu:int8", "base:cpu:int8", "small:cpu:int8"])
    parser.add_argument("--compare-whisper", action="store_true")
    parser.add_argument("--fixtures-dir", type=Path, help="Reuse the exact synthetic WAVs of a previous benchmark.")
    args = parser.parse_args()
    folder = ROOT / "benchmarks" / "local" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    inputs = folder / "fixtures"
    inputs.mkdir()
    definitions, silence = fixtures(inputs, args.fixtures_dir.resolve() if args.fixtures_dir else None)
    results = []
    for profile in args.profiles:
        results.append(benchmark_profile(profile, folder, definitions, silence, args.compare_whisper))
        save(folder, results)
    print(f"Report: {folder / 'report.md'}", flush=True)
    return 0 if all(not result.get("error") and any(row.get("status") == "ok" for row in result["results"]) for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
