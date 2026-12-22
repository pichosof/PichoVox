import io
import json
import struct
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers" / "inference-python"))
from streaming import Segmenter, StreamSession, StreamingVad, FRAME_SAMPLES, FRAME_MS
from worker import Worker, binary_loop


class FakeVad:
    def probabilities(self, frames):
        return (frames[:, 0] > 0).astype(np.float32)

    def reset(self):
        pass


def frame(value):
    return np.full(FRAME_SAMPLES, value, dtype="<i2").tobytes()


def feed(segmenter, values, start=0):
    return [commit for i, value in enumerate(values)
            for commit in segmenter.push(frame(value), (i + start) * FRAME_MS)]


def test_pause_and_flush_only_commit_once():
    segmenter = Segmenter("balanced", FakeVad())
    commits = feed(segmenter, [0]*6 + [1000]*20 + [0]*12)
    assert len(commits) == 1 and commits[0][0]["reason"] == "pause"
    assert commits[0][0]["segmentId"] == 1
    assert segmenter.flush(3000) == []
    commits = feed(segmenter, [2000]*15, 50)
    assert not commits
    assert segmenter.flush(4000)[0][0]["segmentId"] == 2


def test_long_utterance_never_replays_samples():
    segmenter = Segmenter("turbo", FakeVad())
    values = list(range(1, 201))
    commits = feed(segmenter, values) + segmenter.flush(6500)
    assert len(commits) >= 3
    recovered = [round(float(sample) * 32768) for _, audio in commits for sample in audio[::FRAME_SAMPLES]]
    assert recovered == values
    assert [meta["segmentId"] for meta, _ in commits] == list(range(1, len(commits) + 1))


def test_reset_discards_uncommitted_audio():
    segmenter = Segmenter("balanced", FakeVad())
    feed(segmenter, [1000] * 15)
    segmenter.reset()
    assert segmenter.flush(1000) == []


def test_sessions_have_independent_sequence_and_state():
    class Engine:
        def translate_segment(self, audio, direction, length_scale, *, fast_decoder=False):
            return {"status": "ok", "sampleRate": 22050}, b"\x01\x00"

    a = StreamSession.__new__(StreamSession)
    b = StreamSession.__new__(StreamSession)
    for stream, direction in ((a, "pt-en"), (b, "en-pt")):
        stream.engine, stream.direction, stream.next_sequence = Engine(), direction, 0
        stream.length_scale = 0.85
        stream.fast_decoder = True
        stream.segmenter = Segmenter("balanced", FakeVad())
    a.push(0, frame(1000)*8, 0)
    b.push(0, frame(2000)*8, 0)
    with pytest.raises(ValueError, match="sequence"):
        a.push(0, frame(1000), 256)
    result_a, audio_a = a.flush(300)
    result_b, audio_b = b.flush(300)
    assert audio_a == audio_b == b"\x01\x00"
    assert result_a["segments"][0]["direction"] == "pt-en"
    assert result_b["segments"][0]["direction"] == "en-pt"
    assert result_a["segments"][0]["segmentId"] == result_b["segments"][0]["segmentId"] == 1


def test_binary_handshake_and_limits(tmp_path):
    def request(op):
        header = json.dumps({"id": op, "version": 1, "op": op}).encode()
        return struct.pack("<II", len(header), 0) + header

    output = io.BytesIO()
    binary_loop(Worker(tmp_path), io.BytesIO(request("hello") + request("shutdown")), output)
    output.seek(0)
    size, payload = struct.unpack("<II", output.read(8))
    assert payload == 0 and json.loads(output.read(size))["result"]["protocol"] == 1
    with pytest.raises(ValueError, match="limits"):
        binary_loop(Worker(tmp_path), io.BytesIO(struct.pack("<II", 65537, 0)), io.BytesIO())


def test_batched_silero_matches_single_window_processing():
    frames = np.random.default_rng(123).normal(0, 0.03, (12, FRAME_SAMPLES)).astype(np.float32)
    direct = StreamingVad()
    batched = StreamingVad()
    expected = np.concatenate([direct.probabilities(frame.reshape(1, -1)) for frame in frames])
    actual = np.concatenate([batched.probabilities(part) for part in np.split(frames, 3)])
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
