"""Session-isolated, bounded Silero VAD and incremental immutable speech commits."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

FRAME_SAMPLES = 512
FRAME_MS = 32
PROFILES = {"turbo": (8, 75), "balanced": (8, 125), "precision": (19, 187)}
SPEECH_LENGTH = {"turbo": 0.78, "balanced": 0.78, "precision": 0.95}


class StreamingVad:
    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(64, dtype=np.float32)

    def probabilities(self, frames):
        # The bundled Silero v6 model consumes sequential windows in one call,
        # carrying its LSTM state internally across the windows.
        contexts = np.concatenate((self.context.reshape(1, -1), frames[:-1, -64:]), axis=0)
        inputs = np.concatenate((contexts, frames), axis=1)
        output, self.h, self.c = self.session.run(None, {"input": inputs, "h": self.h, "c": self.c})
        self.context = frames[-1, -64:].copy()
        return output.reshape(-1)


@dataclass
class Frame:
    audio: np.ndarray
    start_ms: float
    voiced: bool


class Segmenter:
    def __init__(self, profile, vad=None):
        if profile not in PROFILES:
            raise ValueError("Unknown latency profile.")
        self.pause_frames, self.maximum_frames = PROFILES[profile]
        self.soft_frames = None
        self.soft_pause_frames = 4
        self.vad = StreamingVad() if vad is None else vad
        self.preroll = deque(maxlen=6)
        self.active = []
        self.sequence = 0
        self.silence = 0

    def push(self, pcm, start_ms):
        if not math.isfinite(start_ms) or len(pcm) == 0 or len(pcm) % (FRAME_SAMPLES * 2) or len(pcm) > 8192:
            raise ValueError("Expected 1–8 complete PCM16 VAD frames and a finite capture timestamp.")
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        commits = []
        frames = audio.reshape(-1, FRAME_SAMPLES)
        probabilities = self.vad.probabilities(frames)
        for index, (values, probability) in enumerate(zip(frames, probabilities, strict=True)):
            voiced = probability >= (0.35 if self.active else 0.5)
            frame = Frame(values.copy(), start_ms + index * FRAME_MS, voiced)
            if not self.active:
                if not voiced:
                    self.preroll.append(frame)
                    continue
                self.active = list(self.preroll)
                self.preroll.clear()
            self.active.append(frame)
            self.silence = 0 if voiced else self.silence + 1
            soft_pause = (self.soft_frames is not None and len(self.active) >= self.soft_frames
                          and self.silence >= self.soft_pause_frames)
            if self.silence >= self.pause_frames or soft_pause:
                # Keep 160 ms of trailing silence; no overlapping speech is replayed.
                cut = max(1, len(self.active) - self.silence + min(self.silence, 5))
                reason = "pause" if self.silence >= self.pause_frames else "soft-pause"
                commits.extend(self._commit(cut, reason, frame.start_ms + FRAME_MS))
                self.preroll.extend(self.active[-6:])
                self.active.clear()
                self.silence = 0
            elif len(self.active) >= self.maximum_frames:
                # Prefer a recent pause after at least a second of context. A hard
                # cut is bounded; never retransmit previously committed PCM.
                cut = len(self.active)
                for i in range(len(self.active) - 1, max(31, len(self.active) - 30), -1):
                    if not self.active[i].voiced and not self.active[i - 1].voiced:
                        cut = i + 1
                        break
                commits.extend(self._commit(cut, "limit", frame.start_ms + FRAME_MS))
                self.silence = 0
                for remaining in reversed(self.active):
                    if remaining.voiced:
                        break
                    self.silence += 1
        return commits

    def flush(self, commit_ms):
        commits = self._commit(len(self.active), "flush", commit_ms) if self.active else []
        self.preroll.clear()
        self.active.clear()
        self.silence = 0
        self.vad.reset()
        return commits

    def reset(self):
        self.preroll.clear()
        self.active.clear()
        self.silence = 0
        self.vad.reset()

    def _commit(self, cut, reason, commit_ms):
        frames, self.active = self.active[:cut], self.active[cut:]
        voiced = [frame for frame in frames if frame.voiced]
        if len(voiced) < 5:
            return []
        self.sequence += 1
        return [(dict(segmentId=self.sequence, reason=reason, speechStartMs=voiced[0].start_ms,
                      speechEndMs=voiced[-1].start_ms + FRAME_MS, commitSourceMs=commit_ms),
                 np.concatenate([frame.audio for frame in frames]))]


class StreamSession:
    def __init__(self, engine, direction, profile):
        if direction not in ("pt-en", "en-pt"):
            raise ValueError("Invalid translation direction.")
        self.engine = engine
        self.direction = direction
        self.segmenter = Segmenter(profile)
        self.length_scale = SPEECH_LENGTH[profile]
        self.fast_decoder = profile == "balanced"
        self.next_sequence = 0

    def push(self, sequence, pcm, start_ms, queued_ms=0):
        self._validate_queue(queued_ms)
        if sequence != self.next_sequence:
            raise ValueError("Unexpected audio sequence; session must be restarted.")
        commits = self.segmenter.push(pcm, start_ms)
        self.next_sequence += 1
        return self._translate(commits, queued_ms)

    def flush(self, commit_ms, queued_ms=0):
        self._validate_queue(queued_ms)
        if not math.isfinite(commit_ms):
            raise ValueError("Invalid flush timestamp.")
        return self._translate(self.segmenter.flush(commit_ms), queued_ms)

    def reset(self):
        self.segmenter.reset()

    @staticmethod
    def _validate_queue(queued_ms):
        if not math.isfinite(queued_ms) or not 0 <= queued_ms <= 8000:
            raise ValueError("Invalid playback queue duration.")

    def _translate(self, commits, queued_ms):
        results = []
        payloads = []
        for metadata, audio in commits:
            # Slightly accelerate future synthesis when translated playback falls
            # behind, while keeping a conservative lower bound on voice duration.
            length_scale = round(max(0.75, self.length_scale - min(0.10, queued_ms / 30000)), 3)
            result, pcm = self.engine.translate_segment(audio, self.direction, length_scale,
                                                        fast_decoder=self.fast_decoder)
            result.update(metadata, audioBytes=len(pcm), direction=self.direction)
            queued_ms = min(8000, queued_ms + result.get("outputSeconds", 0) * 1000)
            results.append(result)
            payloads.append(pcm)
        return {"segments": results}, b"".join(payloads)
