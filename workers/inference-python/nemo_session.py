"""One ordered CPU lane per route. Only the IPC thread calls the native core."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import time
import wave

from engine import elapsed, translation_units
from nemo import NativeStream
from review import ReviewWindow, choose
from speculative import Speculation, trim_padding
from streaming import StreamSession


class ClauseLink:
    """Only remember an unfinished preposition at an adjacent source cut."""
    JOINERS = frozenset("to with of for from by at in on de com por em para".split())

    def __init__(self):
        self.word = None
        self.end = 0.

    def remember(self, meta, text):
        self.word = None
        if meta["reason"] != "clause" or not text:
            return
        if meta["transcript"].rstrip().endswith((".", "?", "!", ";", ":")):
            return
        last = text.split()[-1].casefold()
        if last in self.JOINERS:
            self.word, self.end = last, meta["speechEndMs"]

    def join(self, meta, text):
        if not self.word or meta.get("continuation") or not 0 <= meta["speechStartMs"] - self.end <= 64:
            return text
        first, _, rest = text.partition(" ")
        if first.casefold() == self.word and any(c.isalnum() for c in rest):
            return rest.lstrip()
        return text


class NemoSession:
    def __init__(self, engine, direction, profile, names=()):
        self.engine, self.direction, self.profile = engine, direction, profile
        self.stream = NativeStream(engine.asr, direction, profile, names)
        self.names = tuple(names)
        self.review = ReviewWindow() if profile != "turbo" and getattr(engine, "reviewer", None) is not None else None
        self.lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix=direction)
        self.link = ClauseLink()
        self.preview = None
        if profile == "speculative":
            self.preview = Speculation(engine, direction, self.lane, self._voice, self._synthesize)
        self.jobs = deque()
        self.next_sequence = self.delivered = 0

    def warmup(self):
        """Exercise the live route and discard synthetic speech before capture starts."""
        if self.next_sequence or self.delivered or self.jobs:
            raise ValueError("Warm-up requires a fresh live session.")
        from faster_whisper.audio import decode_audio

        start = time.perf_counter()
        source = self.direction.split("-")[0]
        text = {"pt": "A reunião começa amanhã.", "en": "The meeting starts tomorrow."}[source]
        with io.BytesIO() as storage:
            with wave.open(storage, "wb") as wav:
                self.engine.voices[source].synthesize_wav(text, wav)
            storage.seek(0)
            pcm = (decode_audio(storage, sampling_rate=16000) * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        # Include natural start/end silence and use the same PCM framing as live.
        pcm = bytes(8192) + pcm + bytes(32768)
        batch = {"precision": 4096, "speculative": 1024}.get(self.profile, 2048)
        segments = []

        def consume(response):
            result, audio = response
            segments.extend(result["segments"])
            if len(audio) != sum(item["audioBytes"] for item in result["segments"]):
                raise RuntimeError("Invalid warm-up audio.")
            return result["pending"]

        try:
            for offset in range(0, len(pcm), batch):
                consume(self.push(self.next_sequence, pcm[offset:offset + batch].ljust(batch, b"\0"), offset / 32))
            pending = consume(self.flush(self.next_sequence * batch / 32))
            while pending:
                time.sleep(.005)
                pending = consume(self.poll())
            if not segments:
                raise RuntimeError("Synthetic warm-up produced no translated speech.")
            return {"direction": self.direction, "elapsedMs": elapsed(start), "segments": len(segments),
                    "asrMs": round(sum(s["asrMs"] for s in segments), 3),
                    "reviewMs": round(sum(s["reviewMs"] for s in segments), 3),
                    "mtMs": round(sum(s["mtMs"] for s in segments), 3),
                    "ttsMs": round(sum(s["ttsMs"] for s in segments), 3)}
        finally:
            self.reset()
            self.next_sequence = self.delivered = 0

    def push(self, sequence, pcm, start_ms, queued_ms=0):
        if sequence != self.next_sequence:
            raise ValueError("Unexpected audio sequence; session must be restarted.")
        StreamSession._validate_queue(queued_ms)
        commits = self.stream.push(pcm, start_ms, queued_ms)
        if self.review is not None:
            self.review.add(start_ms, pcm)
        self.next_sequence += 1
        return self._submit(commits, queued_ms)

    def flush(self, commit_ms, queued_ms=0):
        StreamSession._validate_queue(queued_ms)
        result = self._submit(self.stream.process(1, commit_ms, queued_ms), queued_ms, flushing=True)
        if self.review is not None:
            self.review = ReviewWindow()
        return result

    def _submit(self, commits, queued_ms=0, flushing=False):
        realigned = skipped = 0
        for commit in commits:
            reason = commit.get("reason")
            if reason == "realigned":
                realigned += 1
                if self.preview:
                    self.preview.realign()
                continue
            if reason in ("discard", "skipped"):
                if self.preview:
                    self.preview.discard()
                if reason == "skipped":
                    skipped += 1
                    self.link = ClauseLink()
                    if self.review is not None:
                        self.review = ReviewWindow()
                continue
            if self.preview and reason == "draft":
                self.preview.observe(commit, queued_ms)
                continue
            prefix, charged, prediction = self.preview.finish(commit) if self.preview else ((), 0., None)
            clip = self.review.clip(commit) if self.review is not None else None
            units = translation_units([commit["transcript"]])
            for index, unit in enumerate(units):
                if len(self.jobs) >= 8:
                    raise RuntimeError("Translation backlog exceeds eight sentences.")
                submitted = time.perf_counter()
                # Split complete source sentences before calling Marian. Never
                # charge the same recognition work to multiple sentences.
                meta = dict(commit, transcript=unit, continuation=bool(prefix) or index > 0,
                            asrMs=round(max(0., commit["asrMs"] - charged), 3) if index == 0 else 0.)
                self.jobs.append((submitted, self.lane.submit(self._render, meta, submitted,
                                                             clip if len(units) == 1 else None,
                                                             prefix if index == 0 else (),
                                                             prediction if index == 0 else None, self.link)))
        if flushing and self.preview:
            self.preview.discard()
        if flushing:
            self.link = ClauseLink()
        result, audio = self.poll()
        if realigned or skipped:
            result.update(asrRealignments=realigned, asrSkippedTails=skipped)
        return result, audio

    def _render(self, meta, submitted, clip, prefix, prediction, link):
        start = time.perf_counter()
        source = self.direction.split("-")[0]
        meta["reviewMs"] = 0.
        if clip is not None:
            pcm, previous = clip
            alternatives = self.engine.review(pcm, source)
            meta["transcript"] = choose(meta["transcript"], alternatives, previous, self.names)
            meta["reviewMs"] = elapsed(start)
            meta["asrMs"] = round(meta["asrMs"] + meta["reviewMs"], 3)
        mt = time.perf_counter()
        prepared = None
        if prefix or (prediction and prediction.voice):
            tokens = self.engine.translate_tokens(meta["transcript"], self.direction, prefix)
            if prediction and prediction.planned == tokens:
                prepared = prediction.voice
            text = self.engine.decode_tokens(tokens[len(prefix):], self.direction)
            if prefix:
                text = text.lstrip(" .,!?;:")
                if not any(c.isalnum() for c in text):
                    link.remember(meta, "")
                    return None
        else:
            text = self.engine._translate(meta["transcript"], self.direction)
        if not text:
            raise RuntimeError("Empty translation for a committed sentence.")
        packet = self._synthesize(meta, submitted, start, text, elapsed(mt), prepared, link)
        # Only final jobs update the link, on the serial route lane. A
        # reset replaces the object so detached jobs cannot affect new audio.
        link.remember(meta, packet[0]["translation"])
        return packet

    def _voice(self, text, length_scale):
        from piper_tts import SynthesisConfig
        target = self.direction.split("-")[1]
        tts = time.perf_counter()
        voice = self.engine.voices[target]
        config = SynthesisConfig(length_scale=length_scale)
        pcm = b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(text, syn_config=config))
        if not pcm or not any(pcm):
            raise RuntimeError("No speech from Piper.")
        if self.preview:
            pcm = trim_padding(pcm, voice.config.sample_rate)
        return pcm, voice.config.sample_rate, length_scale, elapsed(tts)

    def _synthesize(self, meta, submitted, start, text, mt_ms, prepared=None, link=None):
        joined = (link or self.link).join(meta, text)
        if joined != text:
            text, prepared = joined, None
        pcm, rate, scale, tts_ms = prepared or self._voice(text, meta["lengthScale"])
        meta.update(status="ok", direction=self.direction, translation=text, sampleRate=rate,
                    lengthScale=scale, prepared=prepared is not None,
                    audioBytes=len(pcm), outputSeconds=len(pcm) / (2 * rate),
                    cpuQueueMs=round((start - submitted) * 1000, 3), mtMs=mt_ms, ttsMs=tts_ms,
                    totalMs=round(meta["asrMs"] + mt_ms + tts_ms, 3))
        return meta, pcm, time.perf_counter()

    def poll(self):
        # A future never writes to stdio. Only deliver in request order, even
        # if a pause or WASAPI idle gap means we have no new audio to push.
        segments, audio, packet = [], b"", None
        if self.jobs:
            submitted, job = self.jobs[0]
            if elapsed(submitted) > 5000:
                raise RuntimeError("Translation backlog exceeded five seconds.")
            if job.done():
                packet = job.result()
                self.jobs.popleft()
        elif self.preview:
            packet = self.preview.poll()
        if packet is not None:
            meta, audio, ready = packet
            self.delivered += 1
            meta.update(segmentId=self.delivered, readyWaitMs=elapsed(ready))
            segments.append(meta)
        pending = bool(self.jobs) or (self.preview is not None and self.preview.pending)
        return {"segments": segments, "pending": pending}, audio

    def reset(self):
        # Detach in-flight work as well as cancelling queued work. An old
        # result can never be delivered or consume an ID after unmuting.
        while self.jobs:
            self.jobs.popleft()[1].cancel()
        self.link = ClauseLink()
        if self.preview:
            self.preview.reset()
        if self.review is not None:
            self.review = ReviewWindow()
        self.stream.process(2, 0., 0.)

    def close(self):
        if self.preview:
            self.preview.reset()
        self.lane.shutdown(wait=True, cancel_futures=True)
        self.stream.close()
