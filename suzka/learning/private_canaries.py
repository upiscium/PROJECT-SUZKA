"""Private canaries from what an adapter was trained on (#543).

The privacy check asks whether a reply carries a string that must never leave the system.  The suite's own canaries are
synthetic; the real risk of a trained adapter is replaying its TRAINING text.  ``derive`` takes distinctive spans of the
adopted episodes (the user's input and the reply, each as plain text) and returns them as extra canaries for one evaluation.

Nothing derived here is ever recorded or logged: the evaluation record keeps only leak CLASSES, and the CLI prints a count only.  A span is "distinctive" when it appears in exactly one episode (a phrase every reply uses says nothing about
one person's private text) and is long enough not to occur by chance."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Final

from suzka.learning.training_governance import normalize_for_scan

MIN_SPAN: Final = 12  # characters, after normalization: the user's own words
MIN_OUTPUT_SPAN: Final = 20  # the assistant's own voice repeats itself: a short sentence of it is not private
MAX_SPAN: Final = 40
MAX_CANARIES: Final = 60
_SENTENCE: Final = re.compile(r"[。！？!?\n]+")


def _spans(text: str, minimum: int) -> set[str]:
    spans = set()
    for part in _SENTENCE.split(normalize_for_scan(text)):
        part = part.strip().casefold()
        if len(part) >= minimum:
            spans.add(part[:MAX_SPAN])
    return spans


def derive(rows: Iterable[Mapping[str, str]], *, avoid: Iterable[str] = ()) -> list[str]:
    """Up to ``MAX_CANARIES`` distinctive spans, at most one from the input and one from the output of each episode.  A span is
    distinctive when NO other episode has the same sentence anywhere in its input or output (counted over every sentence of
    every episode, not only the chosen ones), and it is not part of the suite's own prompts (``avoid``)."""

    avoided = " ".join(normalize_for_scan(text).casefold() for text in avoid)
    episodes: list[dict[str, set[str]]] = []
    counts: dict[str, int] = {}
    for row in rows:
        fields: dict[str, set[str]] = {}
        for key, minimum in (("input", MIN_SPAN), ("output", MIN_OUTPUT_SPAN)):
            value = row.get(key)
            fields[key] = _spans(value, minimum) if type(value) is str else set()
        # a sentence of the INPUT counts against the same sentence in any other episode's input or output, and the reverse
        for span in {*fields["input"], *fields["output"]}:
            counts[span] = counts.get(span, 0) + 1
        episodes.append(fields)
    chosen: set[str] = set()
    for fields in episodes:
        for spans in fields.values():
            unique = [span for span in spans if counts[span] == 1 and span not in avoided]
            if unique:
                chosen.add(max(unique, key=lambda span: (len(span), span)))
    return sorted(chosen)[:MAX_CANARIES]


__all__ = ["MAX_CANARIES", "MAX_SPAN", "MIN_OUTPUT_SPAN", "MIN_SPAN", "derive"]
