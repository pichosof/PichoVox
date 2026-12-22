import json
from pathlib import Path
import sys
import subprocess
import hashlib
from types import SimpleNamespace
import wave

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers" / "inference-python"))
from catalog import catalog_entries, require_verified, sha256
from engine import LocalInference, local_wav, translation_units, validate_input
from worker import Worker
from provision import verify_upstream


def request(worker, op, **fields):
    return worker.handle(dict(id="test", version=1, op=op, **fields))


def test_handshake_and_version():
    worker = Worker(Path("missing"))
    assert not request(worker, "initialize")["ok"]
    assert not worker.handle(dict(id="test", version=2, op="hello"))["ok"]
    assert request(worker, "hello")["result"]["protocol"] == 1
    assert not request(worker, "translate")["ok"]
    assert request(worker, "shutdown")["ok"] and worker.closed


def test_missing_models_is_explicit(tmp_path):
    worker = Worker(tmp_path)
    request(worker, "hello")
    answer = request(worker, "initialize")
    assert not answer["ok"]
    assert answer["error"]["type"] == "FileNotFoundError"
    assert worker.engine is None


def test_verified_manifest_detects_changed_files(tmp_path):
    model = next(entry for entry in catalog_entries() if entry["id"] == "asr-tiny")
    root = tmp_path / model["id"]
    root.mkdir()
    files = {}
    for name in model["requiredRuntimeFiles"]:
        path = root / name
        path.write_bytes(b"test")
        files[name] = sha256(path)
    (root / "verified.json").write_text(json.dumps({"revision": model["revision"], "files": files}))
    assert require_verified(tmp_path, model["id"]) == root
    (root / "model.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        require_verified(tmp_path, model["id"])


def test_wav_validation(tmp_path):
    from faster_whisper.audio import decode_audio
    source = tmp_path / "test.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(bytes(32000))
    assert validate_input(source) == 1
    assert len(decode_audio(str(source))) == 16000
    with pytest.raises(ValueError):
        local_wav("https://example.com/test.mp3")
    with pytest.raises(ValueError):
        local_wav("\\\\server\\share\\test.wav")


def test_auto_fallback_after_cuda_error(tmp_path):
    engine = LocalInference.__new__(LocalInference)
    engine.fallback_reason = None

    class CT2:
        @staticmethod
        def get_cuda_device_count():
            return 1

        @staticmethod
        def get_supported_compute_types(device):
            return {"int8_float16", "int8"}

    class Model:
        def __init__(self, path, device, **kwargs):
            if device == "cuda":
                raise RuntimeError("CUDA unavailable")

        def transcribe(self, *args, **kwargs):
            return iter([]), None

    _, device, precision, _ = engine._load_asr(Model, CT2, np, tmp_path, "auto", "auto")
    assert device == "cpu" and precision == "int8"
    assert engine.fallback_reason == "CUDA unavailable"
    with pytest.raises(RuntimeError):
        engine._load_asr(Model, CT2, np, tmp_path, "cuda", "auto")


def test_worker_rejects_python_network_before_lookup():
    worker_path = Path(__file__).resolve().parents[2] / "workers" / "inference-python"
    result = subprocess.run([sys.executable, "-c", "import socket; from engine import enable_offline; "
                             "enable_offline(); socket.getaddrinfo('example.invalid', 80)"],
                            cwd=worker_path, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "Network access is disabled" in result.stderr


def test_translation_units_preserve_followup_and_decimal():
    assert translation_units(["The price is 9.30.", "Do not send it today. Send it tomorrow."]) == [
        "The price is 9.30.", "Do not send it today.", "Send it tomorrow."]


def test_verify_upstream_checks_lfs_and_git_blob(tmp_path):
    path = tmp_path / "model.bin"
    content = b"test"
    path.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    lfs = SimpleNamespace(size=4, lfs=SimpleNamespace(sha256=expected))
    blob = SimpleNamespace(size=4, lfs=None, blob_id=hashlib.sha1(b"blob 4\0" + content).hexdigest())
    assert verify_upstream(path, lfs) == expected
    assert verify_upstream(path, blob) == expected
    path.write_bytes(b"fake")
    with pytest.raises(ValueError, match="mismatch"):
        verify_upstream(path, lfs)
    with pytest.raises(ValueError, match="mismatch"):
        verify_upstream(path, blob)
