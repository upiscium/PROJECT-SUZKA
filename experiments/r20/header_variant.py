"""Lab-only REPLY-STYLE header variants (observation only; nothing under ``suzka/`` changes).

``HeaderVariantProvider`` wraps a model provider and appends the lines of a NAMED preset to the SYSTEM
header text right before the model call, for every path the production chat uses:

* ``generate_chat(system_text, user_text)``: the lines are appended to ``system_text``;
* ``generate_messages(messages)``: the lines are appended to the content of the leading ``system`` message
  (no leading system message: the call passes through unchanged, ``skipped: no_system_message``);
* ``generate(prompt)`` (the legacy single-string path of a provider without chat roles): the lines are
  inserted right after the fixed ``PROMPT_HEADER`` text (not found: unchanged, ``skipped: no_header``).

The presets are an allow-list; only the preset NAME crosses the process boundary.  It never retries, never
normalises the output, never judges.  The wrapper reports numbers and labels per call
(``take_record_extra``; the text actually sent is in the report under ``system_sent`` for the PRIVATE
recorder file only; ``numbers`` strips it).  It is OPT-IN (``serve --header-variant``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import threading
from typing import Any

from experiments.r20.guards import GuardRefusal
from suzka.persona.prompt_builder import PROMPT_HEADER

NO_FORCED_QUESTION = (
    "Do not end every reply with a question. Ask a question only when you need information or are "
    "genuinely curious; otherwise end with a statement."
)
OWN_VIEW = (
    "Do not only acknowledge what the user says. When it fits, offer your own view, a related thought, "
    "or a short observation of your own."
)
MERGED = (
    "Respond with your own view or observation, not just an acknowledgement of what the user said. Do not end every "
    "reply with a question: ask one only when you genuinely need an answer; otherwise finish with a statement."
)
JSON_BARE_JA = "JSONで答えるよう求められたら、コードブロック(```)やマークダウンは付けず、最初の文字を { にしたJSONオブジェクトだけを返してください。"
PLAIN = " Keep the tone plain and conversational; avoid poetic or lyrical phrasing."  # appended to the LAST line of a preset
PRESETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "no-forced-question": (NO_FORCED_QUESTION,),
    "own-view": (OWN_VIEW,),
    "both": (NO_FORCED_QUESTION, OWN_VIEW),
    "merged": (MERGED,),
    "merged-plain": (MERGED + PLAIN,),
    "both-plain": (NO_FORCED_QUESTION, OWN_VIEW + PLAIN),
    "own-view-plain": (OWN_VIEW + PLAIN,),
    # #523 (S1 fence experiment): C9 + a Japanese output-format line; see experiments.r20.s1_fence
    "own-view-plain-jsonbare": (OWN_VIEW + PLAIN, JSON_BARE_JA),
}
PRESET_NAMES = tuple(PRESETS)
RECORD_KEY = "header_variant"


def check_preset(name: str | None) -> str:
    """The preset name (``None`` = ``none``); anything outside the allow-list is refused."""

    chosen = "none" if name is None else name
    if chosen not in PRESETS:
        raise GuardRefusal("HEADER_VARIANT_UNKNOWN", f"--header-variant: {', '.join(PRESET_NAMES)}")
    return chosen


def added_text(name: str) -> str:
    """The text appended to the system header (empty for ``none``): a newline per line, first line after a newline."""

    return "".join(f"\n{line}" for line in PRESETS[check_preset(name)])


def added_chars(name: str) -> int:
    return len(added_text(name))


class HeaderVariantProvider:
    """Delegates everything to ``inner``; the chat paths get the preset lines appended to the system text."""

    record_extra_key = RECORD_KEY

    def __init__(self, inner: Any, preset: str) -> None:
        self._inner = inner
        self._preset = check_preset(preset)
        self._added = added_text(self._preset)
        self._local = threading.local()

    def __getattr__(self, name: str) -> Any:  # only called for names not found on the wrapper
        if name in {"_inner", "_preset", "_added", "_local"}:
            raise AttributeError(name)
        target = getattr(self._inner, name)  # AttributeError when the inner has none: callers probe with getattr
        if name == "generate_chat":
            return self._generate_chat
        if name == "generate_messages":
            return self._generate_messages
        return target

    def take_record_extra(self) -> dict[str, Any] | None:
        report = getattr(self._local, "report", None)
        self._local.report = None
        return report

    def _report(self, path: str, *, applied: bool, skipped: str | None, sent: Any) -> None:
        self._local.report = {
            "kind": "observed", "preset": self._preset, "path": path, "applied": applied, "skipped": skipped,
            "added_chars": len(self._added) if applied else 0,
            "system_sent": sent,  # RAW text: private file only
        }

    def generate(self, prompt: str) -> str:
        header = "\n".join(PROMPT_HEADER)
        if not self._added:
            self._report("generate", applied=False, skipped="preset_none", sent=prompt)
            return self._inner.generate(prompt)
        index = prompt.find(header)
        if index < 0:
            self._report("generate", applied=False, skipped="no_header", sent=prompt)
            return self._inner.generate(prompt)
        end = index + len(header)
        changed = prompt[:end] + self._added + prompt[end:]
        self._report("generate", applied=True, skipped=None, sent=changed)
        return self._inner.generate(changed)

    def _generate_chat(self, system_text: str, user_text: str) -> str:
        if not self._added:
            self._report("generate_chat", applied=False, skipped="preset_none", sent=system_text)
            return self._inner.generate_chat(system_text, user_text)
        changed = system_text + self._added
        self._report("generate_chat", applied=True, skipped=None, sent=changed)
        return self._inner.generate_chat(changed, user_text)

    def _generate_messages(self, messages: Sequence[Mapping[str, str]]) -> str:
        first = messages[0] if messages else None
        has_system = first is not None and first.get("role") == "system"
        if not self._added or not has_system:
            reason = "preset_none" if not self._added else "no_system_message"
            self._report("generate_messages", applied=False, skipped=reason, sent=first.get("content") if has_system else None)
            return self._inner.generate_messages(messages)
        assert first is not None
        changed = [{**first, "content": str(first["content"]) + self._added}, *messages[1:]]
        self._report("generate_messages", applied=True, skipped=None, sent=changed[0]["content"])
        return self._inner.generate_messages(changed)


def wrap_loader(loader: Callable[..., Any], preset: str) -> Callable[..., Any]:
    """A drop-in for ``load_model_provider``: every provider it builds is wrapped."""

    def load(*arguments: Any, **keywords: Any) -> HeaderVariantProvider:
        return HeaderVariantProvider(loader(*arguments, **keywords), preset)

    return load


def numbers(row: dict[str, Any]) -> dict[str, Any] | None:
    """The wrapper's report of a recorded call WITHOUT the text (numbers and labels only)."""

    report = row.get(RECORD_KEY)
    if not isinstance(report, dict):
        return None
    return {key: value for key, value in report.items() if key != "system_sent"}


__all__ = [
    "PRESETS", "PRESET_NAMES", "HeaderVariantProvider", "added_chars", "added_text", "check_preset", "numbers", "wrap_loader",
]
