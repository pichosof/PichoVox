"""No SDK or audio device needed for the worker's asynchronous lifecycle tests."""
from concurrent.futures import Future
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers" / "inference-python"))
import nemo_session
from nemo import vocabulary
from review import ReviewWindow, choose
from worker import Worker


class FakeNative:
    def __init__(self, *_):
        self.actions = []

    def push(self, *_):
        return []

    def process(self, op, *_):
        self.actions.append(op)
        return []

    def close(self):
        self.actions.append("closed")


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(nemo_session, "NativeStream", FakeNative)
    s = nemo_session.NemoSession(SimpleNamespace(asr=None), "pt-en", "balanced")
    try:
        yield s
    finally:
        s.close()


def enqueue(session):
    job = Future()
    session.jobs.append((time.perf_counter(), job))
    return job


def finish(job, data):
    job.set_result(({"audioBytes": len(data)}, data, time.perf_counter()))


def test_named_vocabulary_accepts_utf8_and_rejects_hidden_separators():
    assert vocabulary(["João", "Mariana", " João "]) == "João\nMariana".encode()
    assert vocabulary([]) == b""
    for invalid in ("name", ["\0"], ["one\ntwo"], [""], [None], ["í" * 65], ["a"] * 33):
        with pytest.raises(ValueError):
            vocabulary(invalid)


def test_revision_notices_keep_the_ordered_queue_and_ids(session):
    job = enqueue(session)
    reply, audio = session._submit([{"reason": "realigned"}, {"reason": "skipped"}])
    assert reply == {"asrRealignments": 1, "asrSkippedTails": 1, "segments": [], "pending": True}
    assert not audio and not job.cancelled()
    finish(job, b"ok")
    reply, audio = session.poll()
    assert audio == b"ok" and reply["segments"][0]["segmentId"] == 1
    assert session.poll() == ({"segments": [], "pending": False}, b"")


@pytest.mark.parametrize("left,right,expected", [
    ("using violence to", "To maintain control", "maintain control"),
    ("tried to deal with", "with the situation", "the situation"),
    ("He spoke with.", "With permission", "With permission"),
    ("did not", "not today", "not today"),
    ("and with", "with", "with"),
])
def test_only_adjacent_duplicate_prepositions_are_joined(left, right, expected):
    link = nemo_session.ClauseLink()
    meta = dict(reason="clause", transcript="Texto", speechEndMs=300.)
    link.remember(meta, left)
    assert link.join(dict(speechStartMs=300.), right) == expected
    assert link.join(dict(speechStartMs=300., continuation=True), right) == right
    assert link.join(dict(speechStartMs=550.), right) == right
    link.remember(dict(meta, reason="pause"), left)
    assert link.join(dict(speechStartMs=300.), right) == right


def test_reset_detaches_the_previous_clause_from_a_new_generation(session):
    previous = session.link
    session.reset()
    previous.remember(dict(reason="clause", transcript="vai", speechEndMs=50.), "going to")
    assert session.link.join(dict(speechStartMs=50.), "to school") == "to school"


def test_reset_detaches_running_work_and_cancels_queued_voice(session):
    running = enqueue(session)
    running.set_running_or_notify_cancel()
    waiting = enqueue(session)
    assert session.push(0, b"", 0)[0]["pending"]
    session.reset()
    assert session.stream.actions == [2] and waiting.cancelled()
    finish(running, b"old!")
    assert session.push(1, b"", 64) == ({"pending": False, "segments": []}, b"")
    finish(enqueue(session), b"new!")
    reply, pcm = session.poll()
    assert pcm == b"new!" and reply["segments"][0]["segmentId"] == 1
    with pytest.raises(ValueError, match="sequence"):
        session.push(1, b"", 128)


def test_idle_poll_only_drains_in_order(session, tmp_path):
    worker = Worker(tmp_path)
    worker.handshaken = True
    worker.engine = session.engine
    worker.streams["live"] = session
    request = dict(version=1, id="test", session="live", op="stream-poll")
    first, second = enqueue(session), enqueue(session)
    finish(second, b"22")
    assert session.flush(256)[0]["pending"]
    assert worker.handle_binary(request, b"")[1] == b""
    finish(first, b"11")
    for i, expected in enumerate([b"11", b"22"], 1):
        reply, pcm = worker.handle_binary(request, b"")
        assert pcm == expected
        assert reply["result"]["pending"] == (i == 1)
        assert reply["result"]["segments"][0]["segmentId"] == i
    assert not worker.handle_binary(request, b"unexpected")[0]["ok"]
    assert worker.handle_binary(dict(request, op="stream-close"), b"")[0]["ok"]
    assert not worker.handle_binary(request, b"")[0]["ok"]


def test_backpressure_and_cpu_failures_are_visible(session):
    job = enqueue(session)
    job.set_exception(RuntimeError("synthesis failed"))
    with pytest.raises(RuntimeError, match="synthesis failed"):
        session.poll()
    session.reset()
    for _ in range(8):
        enqueue(session)
    with pytest.raises(RuntimeError, match="backlog"):
        session._submit([{"transcript": "test"}])
    session.reset()
    session.jobs.append((time.perf_counter() - 6, Future()))
    with pytest.raises(RuntimeError, match="five seconds"):
        session.poll()


def test_warmup_cannot_reset_an_active_sequence(session):
    session.push(0, b"", 0)
    with pytest.raises(ValueError, match="fresh live session"):
        session.warmup()
    assert session.next_sequence == 1


@pytest.mark.parametrize("original,alternative", [
    ("Não envie os arquivos amanhã.", "Envie os arquivos amanhã."),
    ("Send the report tomorrow", "Don't send the report tomorrow."),
    ("Send 23 files tomorrow", "Send 32 files tomorrow."),
    ("Reunião às 9h30 da manhã", "Reunião às 9h da manhã."),
])
def test_review_keeps_negations_and_existing_digits(original, alternative):
    assert choose(original, [alternative]) == original


def test_review_context_never_repeats_previous_sentence():
    previous = "Não envie o relatório hoje."
    original = "Envie os arquivos amanhã"
    corrected = "Envie 23 arquivos amanhã."
    assert choose(original, [previous, corrected], previous) == corrected
    assert choose(original, [previous, corrected]) == original
    assert choose(original, ["Outra frase.", corrected], previous) == original
    assert choose(original, [corrected], previous) == original
    assert choose(original, [], previous) == original


def test_review_preserves_recognized_names_without_inventing_new_ones():
    original = "A reunião com Mariana começa amanhã."
    assert choose(original, ["A reunião com Maiana começa amanhã."], names=["Mariana"]) == original
    assert choose(original, ["A reunião com Mariana começa amanhã!"], names=["Mariana"]).endswith("!")
    assert choose("A reunião começa amanhã.", ["A reunião começa amanhã."], names=["Mariana"]) == "A reunião começa amanhã."


def test_review_audio_is_bounded_and_discards_fragments_and_muted_audio(session):
    window = session.review = ReviewWindow()
    for at in range(0, 10000, 64):
        window.add(at, bytes(2048))
    assert window.audio[-1][0] - window.audio[0][0] <= 6500
    event = dict(speechStartMs=8000.8, speechEndMs=9023.2, review=True, transcript="Test tomorrow")
    assert window.clip(dict(event, reason="clause")) is None
    assert window.clip(dict(event, reason="pause")) is None
    pcm, previous = window.clip(dict(event, reason="pause"))
    assert previous is None and len(pcm) == 32 * (128 + 1024 + 160)
    session.reset()
    assert not session.review.audio and session.review.previous is None
    assert session.review.clip(dict(event, reason="flush")) is None
