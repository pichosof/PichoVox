"""Opt-in integration with local CUDA, model files and synthetic WAVs. No WASAPI."""
import os
from pathlib import Path
import re
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers" / "inference-python"))
from catalog import ARTIFACTS, ROOT
from engine import LocalInference, enable_offline
from nemo_session import NemoSession


@pytest.mark.skipif(os.getenv("PICHOVOX_TEST_CUDA") != "1", reason="requires local NeMo, CUDA and fixtures")
@pytest.mark.parametrize("profile", ["balanced", "speculative"])
def test_nemotron_live_both_directions(profile):
    enable_offline()
    from faster_whisper.audio import decode_audio

    folder = ROOT / "benchmarks/local/live-fixtures"
    inputs = {}
    for direction in ("pt-en", "en-pt"):
        path = folder / f"{direction[:2]}-long.wav"
        assert path.is_file(), "Generate synthetic WAVs with generate_live_fixtures.py"
        inputs[direction] = (decode_audio(str(path)) * 32768).clip(-32768, 32767).astype("<i2").tobytes()

    engine = LocalInference(ARTIFACTS, "nemotron", "cuda", profile=profile)
    sessions = {}
    rows = {d: [] for d in inputs}
    sequences = {d: 0 for d in inputs}

    def push(direction, block):
        sequence = sequences[direction]
        sequences[direction] += 1
        return sessions[direction].push(sequence, block, sequence * 64)

    def collect(direction, response):
        result, audio = response
        assert len(audio) == sum(item["audioBytes"] for item in result["segments"])
        for item in result["segments"]:
            assert item["segmentId"] == len(rows[direction]) + 1 and item["direction"] == direction
            assert item["speechStartMs"] <= item["speechEndMs"] <= item["commitSourceMs"]
            assert item["translation"] and audio and any(audio)
            rows[direction].append(item)
        return result["pending"]

    try:
        for direction in inputs:
            sessions[direction] = NemoSession(engine, direction, profile)
            warmed = sessions[direction].warmup()
            assert warmed["direction"] == direction and warmed["segments"] > 0
            assert sessions[direction].next_sequence == sessions[direction].delivered == 0
            assert sessions[direction].poll() == ({"segments": [], "pending": False}, b"")
        # Mute mid-speech. No prefix or delayed audio must survive the reset.
        for i in range(0, 2048 * (12 if profile == "speculative" else 20), 2048):
            push("pt-en", inputs["pt-en"][i:i + 2048])
        sessions["pt-en"].reset()
        for _ in range(20):
            assert push("pt-en", bytes(2048)) == ({"segments": [], "pending": False}, b"")
        assert sessions["pt-en"].flush(sequences["pt-en"] * 64) == ({"segments": [], "pending": False}, b"")

        for offset in range(0, max(map(len, inputs.values())), 2048):
            for direction, data in inputs.items():
                pending = collect(direction, push(direction, data[offset:offset + 2048].ljust(2048, b"\0")))
                # Fast file replay would otherwise supersede all provisional
                # results before the worker gets any CPU time.
                while profile == "speculative" and pending:
                    time.sleep(.005)
                    pending = collect(direction, sessions[direction].poll())
        for direction, session in sessions.items():
            pending = collect(direction, session.flush(sequences[direction] * 64))
            while pending:
                time.sleep(.01)
                pending = collect(direction, session.poll())
            assert session.poll() == ({"segments": [], "pending": False}, b"")
            assert len(rows[direction]) >= 2
            if profile == "speculative":
                first, second = rows[direction][:2]
                assert first["reason"] == "speculative" and not first["continuation"]
                assert second["continuation"] and first["speechStartMs"] == second["speechStartMs"]
                assert first["commitSourceMs"] < second["commitSourceMs"]
            else:
                assert all(item["reason"] != "speculative" for item in rows[direction])
        english = " ".join(item["translation"] for item in rows["pt-en"]).casefold()
        portuguese = " ".join(item["translation"] for item in rows["en-pt"]).casefold()
        assert len(re.findall(r"nine thirty|9[:h]30", english)) == 1, english
        assert "não" in portuguese and len(re.findall(r"\b23\b|vinte e três", portuguese)) == 1, portuguese
        assert english.count("next steps") == portuguese.count("próximos passos") == 1
    finally:
        for session in sessions.values():
            session.close()
        engine.asr.close()
