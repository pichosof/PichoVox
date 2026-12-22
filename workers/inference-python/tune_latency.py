"""Compare segmentation and decoding settings on identical synthetic speech.

Inference durations are measured on the local model. The playback schedule is a
simulation based on those durations, not a WASAPI latency measurement.
"""
from datetime import datetime
import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from catalog import ARTIFACTS, ROOT
from engine import LocalInference, enable_offline
from streaming import FRAME_MS, FRAME_SAMPLES, Segmenter

SETTINGS = [
    ("original", 12, 125, 0.85, 2, False, None),
    ("pause-256-context", 8, 125, 0.82, 2, False, None),
    ("pause-224-context", 7, 125, 0.80, 2, False, None),
    ("soft-2800", 8, 125, 0.82, 2, False, 88),
    ("soft-2400", 8, 125, 0.82, 2, False, 75),
    ("pause-256-context-fast-decoder", 8, 125, 0.82, 2, True, None),
    ("original-fast-decoder", 12, 125, 0.82, 2, True, None),
    ("pause-256-fast-voice", 8, 125, 0.78, 2, True, None),
    ("soft-2800-4480", 8, 140, 0.80, 2, True, 88),
    ("soft-2400-4480", 8, 140, 0.80, 2, True, 75),
    ("soft-2800-4800", 8, 150, 0.80, 2, False, 88),
    ("pause-256-greedy-context", 8, 125, 0.78, 1, True, None),
]


def commits(audio, pause, maximum, soft):
    segmenter = Segmenter("balanced")
    segmenter.pause_frames = pause
    segmenter.maximum_frames = maximum
    segmenter.soft_frames = soft
    samples = np.clip(audio * 32768, -32768, 32767).astype("<i2")
    samples = np.pad(samples, (0, FRAME_SAMPLES * 25 + (-len(samples)) % FRAME_SAMPLES))
    results = []
    for offset in range(0, len(samples), FRAME_SAMPLES * 4):
        results.extend(segmenter.push(samples[offset:offset + FRAME_SAMPLES * 4].tobytes(), offset / 16))
    results.extend(segmenter.flush(len(samples) / 16))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=[setting[0] for setting in SETTINGS])
    args = parser.parse_args()
    enable_offline()
    from faster_whisper.audio import decode_audio

    source = ROOT / "benchmarks" / "local" / "live-fixtures"
    audio = {"pt-en": decode_audio(str(source / "pt-long.wav")),
             "en-pt": decode_audio(str(source / "en-long.wav"))}
    engine = LocalInference(ARTIFACTS, "small", "auto")
    results = []
    folder = ROOT / "benchmarks" / "local" / ("latency-tuning-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True)
    print(json.dumps(engine.configuration()), flush=True)
    for name, pause, maximum, scale, beam, fast, soft in SETTINGS:
        if args.settings and name not in args.settings:
            continue
        scheduled = [(direction, metadata, pcm) for direction, waveform in audio.items()
                     for metadata, pcm in commits(waveform, pause, maximum, soft)]
        scheduled.sort(key=lambda item: item[1]["commitSourceMs"])
        worker_ready = 0.0
        playback_ready = {"pt-en": 0.0, "en-pt": 0.0}
        rows = []
        for direction, metadata, pcm in scheduled:
            start = max(worker_ready, metadata["commitSourceMs"])
            queue = max(0.0, playback_ready[direction] - start)
            length = round(max(0.75, scale - min(0.10, queue / 30000)), 3)
            result, _ = engine.translate_segment(pcm, direction, length, beam_size=beam, fast_decoder=fast)
            worker_ready = start + result["totalMs"]
            if result["status"] != "ok":
                rows.append(dict(direction=direction, **metadata, **result))
                continue
            play = max(worker_ready, playback_ready[direction])
            playback_ready[direction] = play + result["outputSeconds"] * 1000
            rows.append(dict(direction=direction, **metadata, **result,
                             simulatedStartMs=round(play-metadata["speechStartMs"], 2),
                             simulatedEndMs=round(play-metadata["speechEndMs"], 2),
                             simulatedCommitMs=round(play-metadata["commitSourceMs"], 2)))
        measurement = {"setting": name, "pauseMs": pause*FRAME_MS, "maxMs": maximum*FRAME_MS,
                       "softMs": None if soft is None else soft*FRAME_MS,
                       "lengthScale": scale, "beam": beam, "fastDecoder": fast, "rows": rows}
        results.append(measurement)
        successful = [row for row in rows if row["status"] == "ok"]
        print(f"{name}: commits={len(successful)}/{len(rows)}, simulated P50 onset="
              f"{statistics.median(r['simulatedStartMs'] for r in successful):.0f} ms, "
              f"inference P50={statistics.median(r['totalMs'] for r in successful):.0f} ms", flush=True)
        (folder / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {folder}", flush=True)


if __name__ == "__main__":
    main()
