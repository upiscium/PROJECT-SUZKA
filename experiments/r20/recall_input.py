"""Offline reader of recorded model calls: what did the model receive at the RECALL turn? (#516; observation only).

Reads the private ``model_calls.jsonl`` files the smoke wrote with ``--record-model-calls`` (they hold RAW text and stay
private).  For the recall turn of each run it reports, per EARLIER user turn of the long script, in what form that
turn's request was in the model input:

* ``history``   - sent as a real chat-role user message (``generate_messages``: the last ``history_window`` exchanges),
* ``wm_row``    - inside a Working Memory evidence row (``{"source_kind":"episodic","text":"User: ...\\nAssistant: ..."}``),
* ``trace_line``- inside the legacy ``Recent conversation`` block of a ``generate_chat`` / ``generate`` input,
* ``absent``    - nowhere in the model input.

It also says whether the recorded reply contained the two option phrases.  Output is labels and counts only (never text).
No model is run: this only reads files.  Usage::

    python -m experiments.r20.recall_input [--filler N] DIR_OR_model_calls.jsonl [...]

PASS ``--filler N`` (the filler count the run was started with) unless every run made exactly one model call per turn: without
it the count is GUESSED from the number of recorded calls (calls - 7), and a retry or an extra call would shift the turn labels.
(The first and the recall detection are unaffected.)  In the legacy mode a faded or shortened trace line is excerpted, so an
exact match can miss it and label it ``absent``: read ``trace_line`` as "at least".
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

from experiments.r20.recording_provider import CALLS_NAME, read_calls
from experiments.r20.smoke import LONG_FILLER_DEFAULT, LONG_FILLER_MAX, OPTION_PHRASES, long_turns

_MARK = "User message:\n"
_WM_PREFIX = '{"source_kind":"episodic"'
_TRACE_HEADING = "Recent conversation"
FORMS = ("history", "wm_row", "trace_line", "absent")


def _messages_of(row: dict[str, Any]) -> list[tuple[str, str]]:
    """``[(role, content)]`` of a recorded call; a ``generate_chat`` / ``generate`` call becomes system + user."""

    if row.get("method") == "generate_messages":
        return [(str(item.get("role")), str(item.get("content", ""))) for item in row.get("messages", [])]
    if row.get("method") == "generate_chat":
        return [("system", str(row.get("system_text", ""))), ("user", str(row.get("user_text", "")))]
    return [("user", str(row.get("prompt", "")))]


def final_request(row: dict[str, Any]) -> str:
    """The text after the LAST ``User message:`` marker of the final user message (the turn being answered)."""

    messages = _messages_of(row)
    content = messages[-1][1] if messages else ""
    head, mark, tail = content.rpartition(_MARK)
    return tail if mark else content


def _wm_rows(text: str) -> list[str]:
    found: list[str] = []
    for line in text.split("\n"):
        if not line.startswith(_WM_PREFIX):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("text"), str):
            found.append(value["text"])
    return found


def turn_forms(row: dict[str, Any], requests: Sequence[str]) -> list[str]:
    """For each earlier request text, which of ``FORMS`` it is in (joined with ``+`` when in several)."""

    messages = _messages_of(row)
    history: set[str] = set()
    wm_texts: list[str] = []
    trace_text = ""
    for index, (role, content) in enumerate(messages):
        if role == "system":
            continue
        head, mark, tail = content.partition(_MARK)
        wm_texts.extend(_wm_rows(head if mark else content))
        if _TRACE_HEADING in head:
            trace_text += head
        if mark and index < len(messages) - 1:
            history.add(tail)  # an earlier user message: the block (if any) rides on the first one
        elif not mark and role == "user" and index < len(messages) - 1:
            history.add(content)
    found: list[str] = []
    for request in requests:
        forms = []
        if request in history:
            forms.append("history")
        if any(text.startswith(f"User: {request}\n") or text == f"User: {request}" for text in wm_texts):
            forms.append("wm_row")
        if f"User: {json.dumps(request, ensure_ascii=False)}" in trace_text:
            forms.append("trace_line")
        found.append("+".join(forms) or "absent")
    return found


def recall_report(rows: list[dict[str, Any]], *, filler: int | None = None) -> dict[str, Any] | None:
    """Numbers and labels for the recall call of ONE run's recorded rows, or None when there is none."""

    turns = long_turns(filler if filler is not None else _infer_filler(len(rows)))
    recall_text = dict(turns).get("recall")
    if recall_text is None:
        return None
    row = next((item for item in reversed(rows) if final_request(item) == recall_text), None)
    if row is None:
        return None
    earlier = [(label, text) for label, text in turns if label != "recall"]
    forms = turn_forms(row, [text for _label, text in earlier])
    output = str(row.get("output") or "")
    return {
        "kind": "observed",
        "method": row.get("method"),
        "messages": len(_messages_of(row)),
        "turn_forms": {label: form for (label, _text), form in zip(earlier, forms, strict=True)},
        "setup_in_input": forms[0] != "absent",
        "reply_has_option_phrases": [phrase in output for phrase in OPTION_PHRASES],
    }


def _infer_filler(calls: int) -> int:
    """The filler count of a standard one-call-per-turn run (recall is the LAST turn: N + 7 calls)."""

    filler = calls - 7
    return filler if 0 <= filler <= LONG_FILLER_MAX else LONG_FILLER_DEFAULT


def _directories(paths: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    for item in paths:
        path = Path(item)
        found.append(path.parent if path.name == CALLS_NAME else path)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    filler: int | None = None
    if arguments[:1] == ["--filler"]:
        try:
            filler, arguments = int(arguments[1]), arguments[2:]
        except (IndexError, ValueError):
            print("usage: --filler needs an integer N (0..12)", file=sys.stderr)
            return 2
    if not arguments:
        print("usage: python -m experiments.r20.recall_input [--filler N] DIR_OR_model_calls.jsonl [...]", file=sys.stderr)
        return 2
    reports = []
    for directory in _directories(arguments):
        report = recall_report(read_calls(directory), filler=filler)
        if report is None:
            print(f"{directory}: no recall call found")
            continue
        reports.append(report)
        forms = " ".join(f"{label}={form}" for label, form in report["turn_forms"].items() if not label.startswith("filler_"))
        first, second = report["reply_has_option_phrases"]
        print(f"{directory}: {report['method']} messages={report['messages']} {forms} reply_has_A={first} reply_has_B={second}")
    if reports:
        with_setup = [item for item in reports if item["setup_in_input"]]
        print(f"runs: {len(reports)}; setup turn in the model input at the recall turn: {len(with_setup)}/{len(reports)}")
        for name, group in (("with setup in input", with_setup), ("without setup in input", [i for i in reports if not i["setup_in_input"]])):
            if group:
                both = sum(1 for item in group if all(item["reply_has_option_phrases"]))
                either = sum(1 for item in group if any(item["reply_has_option_phrases"]))
                print(f"  {name}: {len(group)} runs; reply has both phrases {both}, at least one {either}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
