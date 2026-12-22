"""Bounded second pass on intact utterances with dates, numbers or negation."""
from collections import deque
from difflib import SequenceMatcher
import re


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def similar(left, right):
    return SequenceMatcher(None, words(left), words(right), autojunk=False).ratio() >= 0.64


def choose(original, sentences, previous=None, names=()):
    # Never speak the preceding sentence twice. If the recognizers disagree
    # on boundaries or context, keep the streaming hypothesis.
    if previous is not None:
        if len(sentences) != 2 or not similar(previous, sentences[0]):
            return original
        sentences = sentences[1:]
    if len(sentences) != 1 or not similar(original, sentences[0]):
        return original
    candidate = sentences[0]
    if names:
        before, after = " " + words(original) + " ", " " + words(candidate) + " "
        for name in names:
            term = " " + words(name) + " "
            if after.count(term) < before.count(term):
                return original
    negation = r"\b(não|nunca|sem|never|not|no|without)\b|n't\b"
    if bool(re.search(negation, original, re.I)) != bool(re.search(negation, candidate, re.I)):
        return original
    digits = re.findall(r"\d+", original)
    if digits and digits != re.findall(r"\d+", candidate):
        return original
    return candidate


class ReviewWindow:
    def __init__(self):
        self.audio = deque()
        self.previous = None
        self.fragmented = False

    def add(self, at, pcm):
        self.audio.append((at, pcm))
        while len(self.audio) > 210 or at - self.audio[0][0] > 6500:
            self.audio.popleft()
        if self.previous and self.previous[0] < self.audio[0][0] - 32:
            self.previous = None

    def clip(self, commit):
        previous, self.previous = self.previous, None
        whole = not self.fragmented and commit["reason"] in ("pause", "flush")
        self.fragmented = commit["reason"] == "clause"
        if not whole or not commit["review"] or not self.audio:
            return None
        start, end = commit["speechStartMs"], commit["speechEndMs"]
        if not 700 <= end - start <= 5500:
            return None
        self.previous = (start, end, commit["transcript"])
        context = None
        if previous and 0 <= start - previous[1] <= 950 and end - previous[0] <= 6000:
            start, _, context = previous
        if self.audio[0][0] > start + 32:
            return None
        # Speech boundaries are VAD frame edges. Use whole 32 ms frames
        # (512 PCM16 samples) so callback jitter cannot shift the review
        # window by individual samples. Keep four frames before and five
        # after speech, independently of the streaming ASR's longer pre-roll.
        pieces = []
        for at, data in self.audio:
            left = max(0, round((start - at) / 32) - 4) * 1024
            right = min(len(data), (round((end - at) / 32) + 5) * 1024)
            if right > left:
                pieces.append(data[left:right])
        return (b"".join(pieces), context) if pieces else None
