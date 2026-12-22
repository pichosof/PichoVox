"""Deterministic tests of provisional translation and irreversible output."""
from concurrent.futures import Future
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers" / "inference-python"))
from engine import LocalInference
import nemo_session
from speculative import NextWord, Prediction, agreement, safe_words, trim_padding


def pieces(text):
    return tuple("▁" + word for word in text.split())


def decode(tokens):
    return "".join(tokens).replace("▁", " ").strip()


def test_agreement_needs_new_words_and_target_word_boundaries():
    first = Prediction(("vamos", "discutir"), ("▁Let", "'", "s", "▁discuss", "▁it", "."))
    second = Prediction(first.source + ("os",), ("▁Let", "'", "s", "▁discuss", "▁the", "▁proposal"))
    assert agreement(first, first, (), decode) == ((), "")
    assert agreement(first, Prediction(("vamos", "mudar", "os"), second.tokens), (), decode) == ((), "")
    prefix, text = agreement(first, second, (), decode)
    assert prefix == first.tokens[:4] and text == "Let's discuss"
    changed = Prediction(second.source, prefix + ("ing", "▁it"))
    assert agreement(first, changed, (), decode) == ((), "")
    older = Prediction(first.source, changed.tokens)
    assert agreement(older, second, (), decode) == ((), "")
    third = Prediction(second.source + ("projetos",), second.tokens + ("▁today",))
    assert agreement(second, third, prefix, decode) == ((), "")


@pytest.mark.parametrize("text", ["Mariana disse", "Vamos chamar Maria", "I wouldn't send", "Não devemos ir",
                                  "We have 12", "Vamos amanhã", "Eu concordo. Mas", "A", ""])
def test_unsafe_previews_wait_for_the_full_unit(text):
    assert not safe_words(text)


def test_next_word_needs_a_repeated_and_unambiguous_context_and_forgets_old_counts():
    model = NextWord()
    words = ("vamos", "discutir")
    model.learn("Vamos discutir os planos.")
    assert model.predict(words) is None
    model.learn("Vamos discutir os resultados!")
    assert model.predict(words) == "os"
    model.learn("Vamos discutir sobre isso")
    assert model.predict(words) is None
    for _ in range(260):
        model.learn("Vamos confirmar os detalhes")
    assert len(model.history) == 256 and model.predict(words) is None
    model.learn("Vamos visitar Mariana")
    model.learn("Vamos visitar Mariana")
    assert model.predict(("vamos", "visitar")) is None


class Lane:
    """Manual clock for simulating superseded, running and cancelled jobs."""
    def __init__(self):
        self.tasks = []

    def submit(self, func, *args):
        job = Future()
        self.tasks.append((job, func, args))
        return job

    def run(self):
        job, func, args = self.tasks.pop(0)
        if job.running() or job.set_running_or_notify_cancel():
            job.set_result(func(*args))

    def shutdown(self, **_):
        pass


def event(transcript, at=10., reason="draft", **kwargs):
    return dict(reason=reason, transcript=transcript, speechStartMs=at, lengthScale=.78,
                asrMs=10. * len(transcript.split()), review=False) | kwargs


@pytest.fixture
def route(monkeypatch):
    outputs = {
        "Vamos discutir": "Let's discuss it",
        "Vamos discutir os": "Let's discuss the",
        "Vamos discutir os projetos": "Let's discuss the projects",
        "Vamos rever tudo": "We should review everything",
        "Vamos discutir.": "Let's discuss .",
    }
    prefixes, voices = [], []

    def translate(text, direction, prefix):
        assert direction == "pt-en"
        prefixes.append(prefix)
        return pieces(outputs[text])

    def voice(self, text, scale):
        voices.append(text)
        return b"pcm", 22050, scale, 4.

    engine = SimpleNamespace(asr=None, translate_tokens=translate, decode_tokens=lambda t, _: decode(t),
                             _translate=lambda text, _: outputs[text])
    native = SimpleNamespace(process=lambda *_: [], close=lambda: None)
    monkeypatch.setattr(nemo_session, "NativeStream", lambda *_: native)
    monkeypatch.setattr(nemo_session, "ThreadPoolExecutor", lambda **_: Lane())
    monkeypatch.setattr(nemo_session.NemoSession, "_voice", voice)
    session = nemo_session.NemoSession(engine, "pt-en", "speculative")
    yield session, voices, prefixes
    session.close()


EMPTY = ({"segments": [], "pending": False}, b"")
PENDING = ({"segments": [], "pending": True}, b"")


def step(session, item):
    assert session._submit([item]) == PENDING
    session.lane.run()
    return session.poll()


def test_voice_is_private_until_confirmed_then_only_the_suffix_is_spoken(route):
    session, voices, prefixes = route
    assert step(session, event("Vamos discutir")) == EMPTY
    assert voices == ["Let's discuss"] and session.delivered == 0
    reply, pcm = step(session, event("Vamos discutir os"))
    first, = reply["segments"]
    assert pcm and first["prepared"] and first["segmentId"] == 1 and not first["continuation"]
    assert first["reason"] == "speculative" and first["asrMs"] == 30.
    # A later review cue must revoke guesses without unlocking spoken text.
    assert session._submit([event("Vamos discutir os prazos", review=True)]) == EMPTY
    reply, pcm = step(session, event("Vamos discutir os projetos", reason="pause"))
    final, = reply["segments"]
    assert prefixes[-1] == pieces("Let's discuss") and voices == ["Let's discuss", "the projects"]
    assert pcm and final["segmentId"] == 2 and final["continuation"] and final["asrMs"] == 10.
    assert not session.preview.spoken and session.poll() == EMPTY


def test_prediction_of_the_next_source_word_only_primes_the_private_voice_cache(route):
    session, voices, _ = route
    for _ in range(2):
        step(session, event("Vamos discutir os projetos", reason="pause"))
    voices.clear()
    actual = pieces("Let's discuss")
    inputs = []

    def predict(text, direction, prefix):
        inputs.append(text)
        return actual if text == "Vamos discutir" else actual + ("▁the",)

    session.engine.translate_tokens = predict
    assert step(session, event("Vamos discutir")) == EMPTY
    assert inputs == ["Vamos discutir", "Vamos discutir os"]
    assert voices == ["Let's discuss"] and session.preview.previous.tokens == actual
    assert session.preview.previous.source == ("vamos", "discutir")
    assert session.poll() == EMPTY and session.delivered == 2
    reply, pcm = step(session, event("Vamos discutir os"))
    assert pcm and reply["segments"][0]["prepared"] and voices == ["Let's discuss"]
    session.reset()
    assert not session.preview.next_word.history
    assert step(session, event("Vamos discutir")) == EMPTY
    assert voices == ["Let's discuss"]


@pytest.mark.parametrize("ending", ["confirmed", "final", "revised"])
def test_prepared_continuation_requires_an_exact_token_match(route, ending):
    session, voices, _ = route
    step(session, event("Vamos discutir"))
    step(session, event("Vamos discutir os"))
    source = "Vamos discutir os próximos passos"
    prefix = pieces("Let's discuss")

    def translate(text, direction, spoken):
        assert spoken == prefix
        return prefix + pieces({
            source: "the next steps",
            source + " deste": "the next steps of",
            "Vamos discutir os projetos": "the new projects",
        }[text])

    session.engine.translate_tokens = translate
    assert step(session, event(source)) == EMPTY
    assert voices == ["Let's discuss", "the next steps"]
    last = {"confirmed": event(source + " deste"),
            "final": event(source, reason="pause"),
            "revised": event("Vamos discutir os projetos", reason="pause")}[ending]
    reply, pcm = step(session, last)
    item, = reply["segments"]
    assert pcm and item["continuation"] and item["segmentId"] == 2
    assert item["prepared"] == (ending != "revised")
    assert item["translation"] == ("the new projects" if ending == "revised" else "the next steps")
    assert len(voices) == (3 if ending == "revised" else 2)


def test_punctuation_only_tail_does_not_use_an_id_or_invoke_piper(route):
    session, voices, _ = route
    step(session, event("Vamos discutir"))
    step(session, event("Vamos discutir os"))
    assert step(session, event("Vamos discutir.", reason="pause")) == EMPTY
    assert session.delivered == 1 and voices == ["Let's discuss"]


def test_source_realignment_preserves_spoken_prefix_and_cancels_stale_pcm(route):
    session, voices, prefixes = route
    step(session, event("Vamos discutir"))
    step(session, event("Vamos discutir os"))
    assert session._submit([event("Vamos discutir os projetos")]) == PENDING
    stale = session.preview.job
    stale.set_running_or_notify_cancel()
    notice, pcm = session._submit([{"reason": "realigned"}])
    assert notice["asrRealignments"] == 1 and not pcm
    session.lane.run()
    assert session.poll() == EMPTY
    reply, pcm = step(session, event("Vamos discutir os projetos", reason="pause"))
    assert pcm and reply["segments"][0]["segmentId"] == 2
    assert reply["segments"][0]["translation"] == "the projects"
    assert prefixes[-1] == pieces("Let's discuss") and voices.count("Let's discuss") == 1


def test_ambiguous_tail_never_replays_or_stops_the_next_sentence(route):
    session, _, _ = route
    step(session, event("Vamos discutir"))
    step(session, event("Vamos discutir os"))
    reply, pcm = session._submit([{"reason": "skipped"}])
    assert reply["asrSkippedTails"] == 1 and not pcm and not session.preview.spoken
    reply, pcm = step(session, event("Vamos rever tudo", at=2300, reason="pause"))
    item, = reply["segments"]
    assert pcm and item["segmentId"] == 2 and not item["continuation"]
    assert item["translation"] == "We should review everything"


def test_joined_opening_invalidates_pcm_that_still_contains_the_duplicate(route):
    session, voices, _ = route
    session.link.remember(dict(reason="clause", transcript="lidar", speechEndMs=10.), "deal with")
    session.engine.translate_tokens = lambda *_: pieces("with the situation tomorrow")
    assert step(session, event("vamos lidar")) == EMPTY
    reply, pcm = step(session, event("vamos lidar com"))
    item, = reply["segments"]
    assert pcm and item["translation"] == "the situation" and not item["prepared"]
    assert voices == ["with the situation", "the situation"]


def test_private_prediction_failure_keeps_committed_tokens_and_falls_back(route, capsys):
    session, voices, _ = route
    step(session, event("Vamos discutir"))
    step(session, event("Vamos discutir os"))
    assert session._submit([event("Vamos discutir os projetos")]) == PENDING
    task, _, _ = session.lane.tasks.pop()
    task.set_exception(RuntimeError("private transcript"))
    assert session.poll() == EMPTY
    assert "private transcript" not in capsys.readouterr().err
    assert session._submit([event("Vamos discutir os projetos agora")]) == EMPTY
    reply, pcm = step(session, event("Vamos discutir os projetos", reason="pause"))
    assert pcm and reply["segments"][0]["continuation"] and not session.preview.suspended
    assert voices == ["Let's discuss", "the projects"]


@pytest.mark.parametrize("cancel", ["reset", "flush", "discard", "risk", "queue", "changed", "new start", "final"])
def test_unconfirmed_or_stale_voice_never_escapes(route, cancel):
    session, _, prefixes = route
    step(session, event("Vamos discutir"))
    assert session._submit([event("Vamos discutir os")]) == PENDING
    session.preview.job.set_running_or_notify_cancel()
    if cancel == "reset":
        session.reset()
    elif cancel == "flush":
        assert session.flush(200.) == EMPTY
    elif cancel == "discard":
        assert session._submit([event("", reason="discard")]) == EMPTY
    elif cancel == "risk":
        assert session._submit([event("Vamos discutir os valores", review=True)]) == EMPTY
    elif cancel == "queue":
        assert session._submit([event("Vamos discutir os projetos")], 1500) == EMPTY
    elif cancel == "changed":
        assert session._submit([event("Vamos discutir os projetos"), event("Vamos rever tudo")]) == PENDING
    elif cancel == "new start":
        assert session._submit([event("Vamos discutir os projetos", at=900.)]) == PENDING
    else:
        assert session._submit([event("Vamos rever tudo", reason="pause")]) == PENDING
    session.lane.run()
    assert session.poll()[1] == b"" and not session.preview.spoken
    if session.lane.tasks:
        session.lane.run()
        reply, pcm = session.poll()
        if cancel == "final":
            assert pcm and reply["segments"][0]["translation"] == "We should review everything"
        else:
            assert not pcm and prefixes == [(), (), ()]
    assert session.delivered == int(cancel == "final") and session.poll() == EMPTY


def test_marian_must_respect_exact_spoken_tokens():
    tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda ids: ids, encode=lambda text: [text])
    def translate(batch, **options):
        assert options["target_prefix"] == [["▁We", "▁have"]]
        return [SimpleNamespace(hypotheses=[["▁They", "▁have"]])]

    engine = SimpleNamespace(tokenizers={"pt-en": tokenizer},
                             translators={"pt-en": SimpleNamespace(translate_batch=translate)})
    with pytest.raises(RuntimeError, match="spoken translation prefix"):
        LocalInference.translate_tokens(engine, "Nós temos", "pt-en", pieces("We have"))


def test_other_recognizers_reject_the_speculative_profile_before_loading_models(tmp_path):
    with pytest.raises(ValueError, match="requires Nemotron"):
        LocalInference(tmp_path, "small", profile="speculative")


def test_trim_only_bounds_external_padding():
    voice = b"\x00\x80" + bytes(600) + b"\x00\x02"
    assert trim_padding(bytes(400) + voice + bytes(400), 1000) == bytes(70) + voice + bytes(130)
    assert trim_padding(voice, 1000) == voice
