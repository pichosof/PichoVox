"""Private synchronous binding to the streaming Rust core on the IPC thread."""
import ctypes as ffi
import json
import os
from pathlib import Path

import numpy as np

from catalog import ROOT, sha256
from streaming import FRAME_SAMPLES, StreamingVad

# Keep the order in sync with pv_open and Reason in the Rust core.
PROFILES = ("turbo", "balanced", "precision", "speculative")
EVENTS = ("clause", "pause", "flush", "limit", "draft", "discard", "realigned", "skipped")


class Event(ffi.Structure):
    _fields_ = [("text", ffi.c_void_p), ("size", ffi.c_size_t),
                ("start", ffi.c_double), ("end", ffi.c_double), ("at", ffi.c_double),
                ("work", ffi.c_double), ("scale", ffi.c_double), ("reason", ffi.c_uint32), ("review", ffi.c_uint32)]


def load_core(root):
    spec = json.loads((ROOT / "models/nemotron.json").read_text(encoding="utf8"))
    model = Path(root) / spec["file"]
    sdk = ROOT / ".tools/nemo" / spec["sdk"] / "bin"
    library = ROOT / "workers/pichovox-core/target/release/pichovox_core.dll"
    if not library.is_file():
        raise FileNotFoundError("Núcleo Rust ausente. Execute scripts/build-nemo.ps1.")
    for path, expected in [(model, spec["sha256"]), *((sdk / k, v) for k, v in spec["libraries"].items())]:
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Arquivo NeMo ausente ou alterado: {path.name}. Execute scripts/build-nemo.ps1.")
    with os.add_dll_directory(str(sdk)):
        dll = ffi.CDLL(str(library))
    ptr, uint, real = ffi.c_void_p, ffi.c_uint32, ffi.c_double
    signatures = {
        "pv_error": (ffi.c_char_p, []),
        "pv_create": (ptr, [ffi.c_char_p, ffi.c_int32, ffi.c_int32]),
        "pv_destroy": (None, [ptr]),
        "pv_open": (ptr, [ptr, uint, uint]),
        "pv_open_named": (ptr, [ptr, uint, uint, ffi.c_char_p]),
        "pv_process": (ffi.c_int32, [ptr, uint, ptr, ptr, ffi.c_size_t, real, real]),
        "pv_take": (ffi.c_int32, [ptr, ffi.POINTER(Event)]),
        "pv_close": (None, [ptr]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(dll, name)
        function.restype, function.argtypes = result, args
    return dll, str(model.resolve()).encode("utf8")


class Nemo:
    def __init__(self, root, device, context=1):
        self.dll, path = load_core(root)
        self.context = context
        self.fallback = None
        self.handle = None
        for backend in (["cuda", "cpu"] if device == "auto" else [device]):
            self.device = backend
            self.handle = self.dll.pv_create(path, 0 if backend == "cuda" else -1, context)
            try:
                if not self.handle:
                    self.fail()
                # Exercise actual streaming decode, including both language prompts.
                for direction in ("pt-en", "en-pt"):
                    stream = NativeStream(self, direction, "balanced")
                    try:
                        stream.process(0, 0., 0., np.zeros((8, FRAME_SAMPLES), np.float32), np.ones(8, np.float32))
                        stream.process(1, 256., 0.)
                    finally:
                        stream.close()
                break
            except RuntimeError as error:
                self.close()
                if backend != "cuda" or device != "auto":
                    raise
                self.fallback = str(error)

    def fail(self):
        raise RuntimeError(self.dll.pv_error().decode("utf8", "replace"))

    def close(self):
        if self.handle:
            self.dll.pv_destroy(self.handle)
            self.handle = None


def vocabulary(names):
    if not isinstance(names, (list, tuple)) or len(names) > 32:
        raise ValueError("Provide at most 32 recognition names.")
    if any(not isinstance(n, str) or not n.strip() or len(n.encode("utf8")) > 128
           or not n.isprintable() for n in names):
        raise ValueError("Recognition names must be printable and at most 128 UTF-8 bytes each.")
    return "\n".join(dict.fromkeys(n.strip() for n in names)).encode("utf8")


class NativeStream:
    def __init__(self, core, direction, profile, names=()):
        if direction not in ("pt-en", "en-pt") or profile not in PROFILES:
            raise ValueError("Invalid stream direction or profile.")
        self.core = core
        self.vad = StreamingVad()
        phrases = vocabulary(names)
        args = (core.handle, direction == "pt-en", PROFILES.index(profile))
        self.handle = core.dll.pv_open_named(*args, phrases) if phrases else core.dll.pv_open(*args)
        if not self.handle:
            core.fail()

    def push(self, pcm, at, queue):
        if not 0 < len(pcm) <= 8192 or len(pcm) % (2 * FRAME_SAMPLES):
            raise ValueError("Expected 1–8 complete PCM16 frames.")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32).reshape(-1, FRAME_SAMPLES) / 32768.
        scores = self.vad.probabilities(samples)
        return self.process(0, at, queue, samples, scores)

    def process(self, op, at, queue, samples=None, scores=None):
        if op == 0:
            samples = np.ascontiguousarray(samples, dtype=np.float32)
            scores = np.ascontiguousarray(scores, dtype=np.float32)
            if scores.ndim != 1 or samples.shape != (len(scores), FRAME_SAMPLES):
                raise ValueError("Invalid audio or VAD frame dimensions.")
            frames = (samples.ctypes.data, scores.ctypes.data, len(scores))
        else:
            self.vad.reset()
            frames = (None, None, 0)
        if self.core.dll.pv_process(self.handle, op, *frames, at, queue) != 0:
            self.core.fail()
        event, commits = Event(), []
        while True:
            status = self.core.dll.pv_take(self.handle, ffi.byref(event))
            if status < 0:
                self.core.fail()
            if status == 0:
                return commits
            text = ffi.string_at(event.text, event.size).decode("utf8")
            commits.append(dict(transcript=text, review=bool(event.review), speechStartMs=event.start, speechEndMs=event.end,
                                commitSourceMs=event.at, asrMs=round(event.work, 3), lengthScale=round(event.scale, 3),
                                reason=EVENTS[event.reason]))

    def close(self):
        if self.handle:
            self.core.dll.pv_close(self.handle)
            self.handle = None
