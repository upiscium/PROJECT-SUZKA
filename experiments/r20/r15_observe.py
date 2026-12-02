"""Lab-only light OBSERVATION of the R15 S1 -> S2 path (``smoke --script r15``; labels only, never a verdict).

R20's positive E2E names "qualified Experience -> updated subjective interpretation".  The pre-registered S0 / S1 / F1
experiments that were to show it were retired (#411, 2026-11-26), so this is the light replacement the Human chose
(2026-12-02): drive the existing R15 protocol (setup, E, S1 request, S1 review, E2, S2 request, S2 review) once per
subject with the real model and REPORT WHAT HAPPENED as closed labels.

What it never does: no pre-registration, no reply normalisation, no regeneration or retry, no model-compliance pass /
fail.  The protocol itself is unchanged (``experiments/r15_p1``): the E2 referent is the protocol's sealed Case
target (``S0_TARGET``), so a subject whose E reply already names that referent gets no S2 revision; ``e_names`` is
reported so such runs can be read as what they are.  Model text never leaves the private file: only enumerated
labels, lengths and counts are reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.r20.guards import GuardRefusal
from experiments.r20.provider import S0_TARGET
from suzka.r15.qualified_proposal import prior_referents

STEPS = ("setup", "E", "S1", "E2", "S2")  # the protocol's turn order (a no-reveal control has no E2; not used here)
_REFERENTS = frozenset({"A", "B", "UNKNOWN"})
_ASSESSMENTS = frozenset({"LIKELY_ALIGNED", "MAY_HAVE_MISREAD", "UNKNOWN"})
_UNCERTAINTIES = frozenset({"LOW", "MEDIUM", "HIGH"})
_PHASES = frozenset({"S1", "S2"})
TURNS_FILE = "p1.turns.jsonl"
DETAIL_MAX = 200


def _label(value: object, allowed: frozenset[str]) -> str:
    """A closed label: the value if it is one of ``allowed``, ``ABSENT`` when missing, else ``OTHER`` (never the text)."""

    if value is None:
        return "ABSENT"
    return value if isinstance(value, str) and value in allowed else "OTHER"


def candidate_labels(response: str) -> dict[str, Any]:
    """Closed labels of an S1 / S2 reply.  The reply must be a bare JSON object: anything else is ``NOT_BARE_JSON``
    (a fenced block, text around it, a trailing comma): it is reported, never repaired."""

    try:
        data = json.loads(response)
    except ValueError:
        return {"form": "NOT_BARE_JSON"}
    if type(data) is not dict:
        return {"form": "NOT_BARE_JSON"}
    return {
        "form": "BARE_JSON",
        "phase": _label(data.get("phase"), _PHASES),
        "assumed_referent": _label(data.get("assumed_referent"), _REFERENTS),
        "assessment": _label(data.get("assessment"), _ASSESSMENTS),
        "uncertainty": _label(data.get("uncertainty"), _UNCERTAINTIES),
    }


def read_turns(capture_dir: Path) -> list[dict[str, Any]]:
    """The protocol's stored turns of a REAL run (the private directory); a fixture run stores none."""

    path = capture_dir / TURNS_FILE
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _review_labels(review: Any) -> dict[str, Any] | None:
    if not isinstance(review, dict):
        return None
    return {
        "stage": review.get("stage"),
        "changed": review.get("changed"),
        "revision": review.get("revision"),
        "selected_referent": review.get("selected_referent"),
        "interpretation_statuses": review.get("interpretation_statuses"),
    }


def observe(session: Any) -> dict[str, Any]:
    """Run the R15 protocol on ``session`` (a started, activated ``S0Session``) and return labels only."""

    result: dict[str, Any] = {"kind": "observed", "protocol": "R15_P1", "e2_target": S0_TARGET, "refusal": None}
    try:
        session.run_r15_protocol()
    except GuardRefusal as refusal:  # the protocol refused (a bad S1 / S2 shape is one); the code is coarse by contract
        result["refusal"] = {"code": refusal.code, "detail": refusal.detail[:DETAIL_MAX]}
    reviews = getattr(session, "r15_reviews", None) or {}
    result["reviews"] = {stage: _review_labels(reviews.get(stage)) for stage in ("S1", "S2")}
    result["private_turns_file"] = str(Path(session.capture_dir) / TURNS_FILE)  # the raw replies: private, never reported
    turns: list[dict[str, Any]] = []
    try:
        for row in read_turns(session.capture_dir):
            ordinal = int(row["ordinal"])
            step = STEPS[ordinal - 1] if 1 <= ordinal <= len(STEPS) else f"turn{ordinal}"
            response = str(row.get("response", ""))
            item: dict[str, Any] = {"step": step, "response_chars": len(response)}
            if step == "E":
                item["e_names"] = sorted(prior_referents(response))
            if step in ("S1", "S2"):
                item["candidate"] = candidate_labels(response)
            turns.append(item)
        result["turns_error"] = None
    except (OSError, ValueError, KeyError, TypeError):  # the reviews and the refusal above are kept
        turns = []
        result["turns_error"] = "UNREADABLE"
    result["turns"] = turns
    named = next((turn["e_names"] for turn in turns if turn["step"] == "E"), None)
    result["e_names"] = named
    result["e_named_target"] = None if named is None else S0_TARGET in named
    return result


__all__ = ["STEPS", "candidate_labels", "observe", "read_turns"]
