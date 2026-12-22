"""Provisional Marian translations. Only the IPC thread can release audio."""
from collections import Counter, deque
from dataclasses import dataclass
import time

from engine import elapsed, startup_status


# A capitalized first word is ambiguous. Prefer falling back to a complete
# sentence over speaking a probable name before the ASR has finished it.
STARTERS = frozenset("""
    a o as os eu nós você vocês ele ela eles elas vamos precisamos podemos
    temos quero gostaria acho vou estamos este essa esse isso aqui agora por para
    e mas então depois primeiro antes quando como se obrigado obrigada bom boa
    i i'm we we're you they he she it it's the an this that our my can could let's
    please there here how what where when if and but then now first after before
    good thank thanks
""".split())
UNFINISHED = frozenset("""
    a o as os ao à às de da do das dos em na no nas nos com por para que e ou se
    mas um uma está estão é são vai vão vamos meu minha nosso nossa este esta isso
    esse essa próximo próxima próximos próximas
    the an to at of in on by from with for and or but if that is are was were has
    have had will would should could can may do does did my your our their this
    these those its next let's
""".split())
SENSITIVE = frozenset("""
    não sem nunca nem jamais nenhum nenhuma hoje amanhã ontem hora horas prazo valor
    preço quantidade data no not never without nothing today tomorrow yesterday
    time deadline amount price date zero one two three four five six seven eight
    nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen
    nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand
    million um uma dois duas três quatro cinco seis sete oito nove dez onze doze
    treze catorze quatorze quinze dezesseis dezessete dezoito dezenove vinte trinta
    quarenta cinquenta sessenta setenta oitenta noventa cem cento mil milhão milhões
""".split())


def trim_padding(pcm, rate):
    """Bound the Piper padding that would otherwise accumulate per chunk."""
    import numpy as np
    samples = np.frombuffer(pcm, dtype="<i2")
    voiced = np.flatnonzero((samples > 40) | (samples < -40))
    if not len(voiced):
        return pcm
    left = max(0, voiced[0] - rate * 35 // 1000)
    right = voiced[-1] + 1 + rate * 65 // 1000
    return pcm[2 * left:2 * right]


def safe_words(text):
    if any(c.isdigit() or c in ".!?,;:" for c in text):
        return ()
    words = text.replace("’", "'").split()
    keys = tuple(w.casefold() for w in words)
    if len(keys) < 2 or (words[0][0].isupper() and keys[0] not in STARTERS):
        return ()
    if any(w[0].isupper() and w != "I" for w in words[1:]):
        return ()
    if any(w in SENSITIVE or w.endswith("n't") for w in keys):
        return ()
    return keys


class NextWord:
    """A bounded trigram model of completed, non-sensitive source units."""
    def __init__(self):
        self.history = deque(maxlen=256)

    def learn(self, text):
        words = safe_words(text.rstrip(" .!?,;:"))
        for triple in zip(words, words[1:], words[2:]):
            if all(word.isalpha() and len(word) <= 32 for word in triple):
                self.history.append(triple)

    def predict(self, words):
        # Estimate P(next | last two). A single occurrence isn't evidence
        # of a recurring expression. Avoid branching the translation queue.
        counts = Counter(c for a, b, c in self.history if (a, b) == words[-2:])
        if counts:
            word, count = counts.most_common(1)[0]
            if count >= 2 and count / counts.total() >= .8:
                return word
        return None


@dataclass(frozen=True)
class Prediction:
    source: tuple
    tokens: tuple
    planned: tuple = ()
    voice: tuple | None = None


def agreement(previous, current, spoken, decode):
    """Two translations must agree after new source words, including word breaks."""
    if (not previous or len(current.source) <= len(previous.source)
            or current.source[:len(previous.source)] != previous.source):
        return (), ""
    return candidate(current.tokens, spoken, decode, previous.tokens)


def candidate(tokens, spoken, decode, evidence=None):
    common = len(tokens)
    if evidence is not None:
        common = 0
        for left, right in zip(evidence, tokens):
            if left != right:
                break
            common += 1
    # Always retain a word on the right for delivery. A shared SentencePiece
    # prefix alone cannot distinguish "review" from "reviewing". A private
    # continuation can include the last word while we wait for evidence.
    private_tail = bool(spoken) and evidence is None
    limit = len(tokens) if private_tail else len(tokens) - 1
    for end in range(min(common, limit), len(spoken), -1):
        if end < len(tokens) and not tokens[end].startswith("▁"):
            continue
        if evidence and end < len(evidence) and not evidence[end].startswith(("▁", ".", "!", "?", ",")):
            continue
        text = decode(tokens[len(spoken):end])
        words = safe_words(text)
        if len(words) >= (3 if spoken else 2) and words[-1] not in UNFINISHED:
            return tokens[:end], text
    return (), ""


class Speculation:
    """One running prediction and at most one newer observation per route."""
    def __init__(self, engine, direction, lane, voice, synthesize):
        self.engine, self.direction = engine, direction
        self.lane, self.voice, self.synthesize = lane, voice, synthesize
        self.job = None
        self.reset()

    def _invalidate(self):
        if self.job:
            self.job.cancel()
        self.previous = self.job = self.waiting = None

    def realign(self):
        # Already delivered tokens remain locked for this source unit.
        self._invalidate()

    def reset(self):
        self.next_word = NextWord()
        self.discard()

    def discard(self):
        self._invalidate()
        self.start = None
        self.spoken = ()
        self.charged = 0.
        self.suspended = False

    @property
    def pending(self):
        return self.job is not None or self.waiting is not None

    def observe(self, meta, queued_ms):
        if self.start != meta["speechStartMs"]:
            self.discard()
            self.start = meta["speechStartMs"]
        # Rust flags dates, numbers and negations even when written as words.
        words = safe_words(meta["transcript"])
        # A new clause can begin while the previous one is playing. Leave
        # less room for further splits of a clause already in the queue.
        limit = 900 if self.spoken else 1500
        if self.suspended or meta["review"] or not words or queued_ms >= limit:
            self._invalidate()
            return
        self.waiting = (meta, words)

    def finish(self, meta):
        result = (self.spoken, self.charged, self.previous) if self.start == meta["speechStartMs"] else ((), 0., None)
        self.discard()
        if not meta["review"]:
            self.next_word.learn(meta["transcript"])
        return result

    def poll(self):
        if self.job is not None:
            if not self.job.done():
                return None
            try:
                self.previous, prefix, packet, charged = self.job.result()
            except (ValueError, RuntimeError):
                # Partial words may fail tokenization or synthesis. Keep any
                # spoken prefix and let the normal final path report real errors.
                self._invalidate()
                self.suspended = True
                startup_status(f"{self.direction}: previsão indisponível neste trecho. Aguardando o fechamento.")
                return None
            self.job = None
            # A newer hypothesis supersedes all provisional PCM. It may
            # still use the last translation as evidence of agreement.
            if packet and not self.waiting:
                self.spoken, self.charged = prefix, charged
                return packet
        if self.waiting:
            meta, words = self.waiting
            self.waiting = None
            forecast = self.next_word.predict(words) if not self.spoken else None
            self.job = self.lane.submit(self._predict, meta, words, time.perf_counter(),
                                        self.previous, self.spoken, self.charged, forecast)
        return None

    def _predict(self, meta, words, submitted, previous, spoken, charged, forecast):
        # Run on the same serial lane as final MT/TTS, using immutable
        # snapshots. Resetting or finishing a unit detaches this future.
        start = time.perf_counter()
        tokens = self.engine.translate_tokens(meta["transcript"], self.direction, spoken)
        current = Prediction(words, tokens)

        def decode(pieces):
            return self.engine.decode_tokens(pieces, self.direction)

        prefix, text = agreement(previous, current, spoken, decode)
        packet = None
        if prefix:
            cached = previous.voice if previous.planned == prefix else None
            item = dict(meta, reason="speculative", continuation=bool(spoken), reviewMs=0.,
                        asrMs=round(max(0., meta["asrMs"] - charged), 3))
            packet = self.synthesize(item, submitted, start, text, elapsed(start), cached)
        else:
            # Speculatively synthesize a likely phrase privately. Reuse only
            # on exact token agreement, never on an approximate text match.
            plan, guess = candidate(tokens, spoken, decode)
            if not plan and forecast:
                # Predict one word of right context for the private voice
                # cache only. The evidence in current always stays verbatim.
                future = self.engine.translate_tokens(meta["transcript"] + " " + forecast,
                                                      self.direction, ())
                plan, guess = candidate(future, (), decode, evidence=tokens)
            if plan and len(plan) - len(spoken) <= 16:
                voice = (previous.voice if previous and previous.planned == plan
                         else self.voice(guess, meta["lengthScale"]))
                current = Prediction(words, tokens, plan, voice)
        return current, prefix, packet, meta["asrMs"]
