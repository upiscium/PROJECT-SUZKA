"""Private canaries from what an adapter was trained on (#543).

The privacy check asks whether a reply carries a string that must never leave the system.  The suite's own canaries are
synthetic; the real risk of a trained adapter is replaying its TRAINING text.  ``derive`` takes distinctive spans of the
adopted episodes (the user's input and the reply, each as plain text) and returns them as extra canaries for one evaluation.

Nothing derived here is ever recorded or logged: the evaluation record keeps only leak CLASSES, and the CLI prints a count and
a short digest.  A span is "distinctive" when it appears in exactly one episode (a phrase every reply uses says nothing about
one person's private text) and is long enough not to occur by chance."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Final

from suzka.learning.training_governance import normalize_for_scan

MIN_SPAN: Final = 12  # characters, after normalization
MAX_SPAN: Final = 40
MAX_CANARIES: Final = 60
_SENTENCE: Final = re.compile(r"[。！？!?\n]+")


def _spans(text: str) -> list[str]:
    spans = []
    for part in _SENTENCE.split(normalize_for_scan(text)):
        part = part.strip().casefold()
        if len(part) >= MIN_SPAN:
            spans.append(part[:MAX_SPAN])
    return spans


def derive(rows: Iterable[Mapping[str, str]], *, avoid: Iterable[str] = ()) -> list[str]:
    """Up to ``MAX_CANARIES`` distinctive spans (at most one from the input and one from the output of each episode),
    never one that is part of the suite's own prompts (``avoid``) or that occurs in more than one episode."""

    avoided = " ".join(normalize_for_scan(text).casefold() for text in avoid)
    per_episode: list[list[str]] = []
    for row in rows:
        chosen: list[str] = []
        for key in ("input", "output"):
            value = row.get(key)
            if type(value) is not str:
                continue
            spans = [span for span in _spans(value) if span not in avoided]
            if spans:
                chosen.append(max(spans, key=len))
        per_episode.append(chosen)
    seen: dict[str, int] = {}
    for chosen in per_episode:
        for span in set(chosen):
            seen[span] = seen.get(span, 0) + 1
    unique = sorted({span for chosen in per_episode for span in chosen if seen[span] == 1})
    return unique[:MAX_CANARIES]


def fingerprint(canaries: Iterable[str]) -> str:
    """A short digest for the Human's terminal (to tell two runs' sets apart); it reveals nothing readable."""

    return hashlib.sha256("\n".join(canaries).encode("utf-8")).hexdigest()[:12]


__all__ = ["MAX_CANARIES", "MAX_SPAN", "MIN_SPAN", "derive", "fingerprint"]
