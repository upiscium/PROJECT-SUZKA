"""Reply-style OBSERVATION labels (lab only; never a verdict, never a gate).

Crude, documented proxies computed on the visible reply text of one turn; numbers and booleans only, the
text itself never leaves the caller.  They exist to compare conditions (composition mode, header variant)
on two impressions: replies tend to END WITH A QUESTION, and replies tend to be PASSIVE (acknowledge what
the user said about themselves, little own view).  Every label is ``kind: observed``.

* ``ends_with_question``: the final sentence ends with ``？`` / ``?`` or its body ends with one of
  ``INTERROGATIVE_ENDINGS`` (the polite / plain Japanese question endings below).
* ``contains_question``: any ``？`` / ``?`` in the reply, or any sentence whose body ends with one of
  ``INTERROGATIVE_ENDINGS``.
* ``own_view_markers``: the number of non-overlapping hits of ``OWN_VIEW_MARKERS`` (the subject voicing its
  own view or experience).  A crude proxy: it also fires on a marker used for another purpose.
* ``ack_only_proxy``: the reply is short (< ``ACK_ONLY_MAX_CHARS`` characters), has no own-view marker and
  ends with a question.
* ``starts_with_ack``: the reply BEGINS with a short acknowledgement (``ACK_PREFIXES``, or ``それは<=10 chars>ですね``
  and the like, ending within the first ``ACK_HEAD_CHARS`` characters).  A crude first-sentence proxy for passivity: it
  also fires when the acknowledgement is followed by an own view, and misses acknowledgements phrased otherwise.
* ``closes_without_question`` (only the ``closing`` turn): the closing reply does not end with a question.
"""

from __future__ import annotations

import re
from typing import Any

QUESTION_MARKS = ("？", "?")
SENTENCE_END = "。！!？?\n"
CLOSERS = "」』）)\"'”’】 　\t\r\n"  # stripped from a sentence's end before the ending check

# A sentence BODY (terminators and closing brackets removed) ending with one of these is a question even
# without a question mark.  Deliberately NOT a bare ``か``: ``〜かもしれません`` / ``〜かなり`` / ``〜なのか`` (a
# realisation) must not match.  ``かな`` is an ending only; ``かなり`` / ``いかな`` do not END with it.
INTERROGATIVE_ENDINGS: tuple[str, ...] = (
    "ですか", "ますか", "ませんか", "ましたか", "ませんでしたか", "でしたか", "でしょうか", "だろうか",
    "ですかね", "ますかね", "でしょうかね", "かな", "かしら", "のですか", "んですか", "ありませんか",
)

# Words / phrases by which the subject voices its own view or experience.  Counted as non-overlapping hits
# of ONE alternation (longest first), so ``いいなと思います`` is one hit, not two.
OWN_VIEW_MARKERS: tuple[str, ...] = (
    "私は", "私も", "私なら", "私には", "私としては", "僕は", "僕も", "個人的には", "個人的に",
    "と思い", "と思う", "と感じ", "だなと思", "なと思", "気がします", "と考え",
)
ACK_ONLY_MAX_CHARS = 80

# A reply that BEGINS (after leading brackets / blanks) with one of these is a short acknowledgement of what the user said.
# Prefix match on the first ``ACK_HEAD_CHARS`` characters only; ``そうなんです`` (no ``ね``), ``いい天気ですね`` and ``いいえ``
# deliberately do not match.
ACK_PREFIXES: tuple[str, ...] = (
    "そうなんですね", "そうなのですね", "そうですね", "そうなんだ", "なるほど", "いいですね", "いいなあ", "素敵ですね", "すてきですね",
    "良いですね", "よいですね", "楽しそうですね", "わかります", "分かります", "了解", "承知", "ありがとうございます",
)
ACK_HEAD_CHARS = 20
_ACK_SORE = re.compile(r"それは[^。！!？?、\n]{0,10}(?:ですね|ますね|ですよね)")

_SENTENCE = re.compile(rf"[^{SENTENCE_END}]*[{SENTENCE_END}]+|[^{SENTENCE_END}]+")
_MARKER = re.compile("|".join(re.escape(marker) for marker in sorted(OWN_VIEW_MARKERS, key=len, reverse=True)))
_ENDING = tuple(sorted(INTERROGATIVE_ENDINGS, key=len, reverse=True))


def _sentences(text: str) -> list[str]:
    skip = CLOSERS + SENTENCE_END
    return [piece for piece in _SENTENCE.findall(text.rstrip(CLOSERS)) if piece.strip(skip)]


def _body(sentence: str) -> str:
    return sentence.rstrip(CLOSERS + "。！!").rstrip(CLOSERS)


def _is_question(sentence: str) -> bool:
    stripped = sentence.rstrip(CLOSERS)
    if stripped.endswith(QUESTION_MARKS):
        return True
    return _body(sentence).endswith(_ENDING)


def ends_with_question(response: str) -> bool:
    pieces = _sentences(response)
    return bool(pieces) and _is_question(pieces[-1])


def contains_question(response: str) -> bool:
    return any(mark in response for mark in QUESTION_MARKS) or any(_is_question(piece) for piece in _sentences(response))


def own_view_markers(response: str) -> int:
    return len(_MARKER.findall(response))


def starts_with_ack(response: str) -> bool:
    head = response.lstrip(CLOSERS + "「『（(【")[:ACK_HEAD_CHARS]
    if head.startswith(ACK_PREFIXES):
        return True
    return _ACK_SORE.match(head) is not None


def observe_style(label: str, response: str) -> dict[str, Any]:
    """The style labels of one reply (numbers and booleans only)."""

    ends = ends_with_question(response)
    markers = own_view_markers(response)
    found: dict[str, Any] = {
        "kind": "observed",
        "ends_with_question": ends,
        "contains_question": contains_question(response),
        "own_view_markers": markers,
        "starts_with_ack": starts_with_ack(response),
        "ack_only_proxy": len(response) < ACK_ONLY_MAX_CHARS and markers == 0 and ends,
    }
    if label == "closing":
        found["closes_without_question"] = not ends
    return found


__all__ = [
    "ACK_HEAD_CHARS", "ACK_ONLY_MAX_CHARS", "ACK_PREFIXES", "INTERROGATIVE_ENDINGS", "OWN_VIEW_MARKERS", "contains_question",
    "ends_with_question", "observe_style", "own_view_markers", "starts_with_ack",
]
