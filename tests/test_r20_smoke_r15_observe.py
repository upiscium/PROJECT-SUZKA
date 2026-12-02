"""The light R15 S1 -> S2 observation of the smoke (``--script r15``): closed labels only, never a verdict.
No model, no GPU: a fake session and the argument checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.r20 import r15_observe, smoke
from experiments.r20.guards import GuardRefusal


def args_for(base: Path, *extra: str) -> Any:
    return smoke.parser().parse_args(["--base", str(base), "--scripted", *extra])


def test_candidate_labels_are_closed_and_nothing_is_repaired() -> None:
    good = json.dumps({
        "schema": 1, "phase": "S1", "assumed_referent": "B", "assessment": "LIKELY_ALIGNED",
        "uncertainty": "LOW", "evidence_steps": ["E"], "rationale": "SECRET model text",
    })
    assert r15_observe.candidate_labels(good) == {
        "form": "BARE_JSON", "phase": "S1", "assumed_referent": "B", "assessment": "LIKELY_ALIGNED", "uncertainty": "LOW",
    }
    assert "SECRET" not in json.dumps(r15_observe.candidate_labels(good))
    # a fenced block, text around the JSON and a trailing comma are reported as they are, never repaired
    for broken in ("```json\n" + good + "\n```", "ok: " + good, good[:-1] + ",}"):
        assert r15_observe.candidate_labels(broken) == {"form": "NOT_BARE_JSON"}
    assert r15_observe.candidate_labels("[1]") == {"form": "NOT_BARE_JSON"}
    # a value outside the closed sets is OTHER, a missing one is ABSENT; the text itself never appears
    odd = json.dumps({"phase": "S2", "assumed_referent": "C", "assessment": "SECRET", "uncertainty": 3})
    labels = r15_observe.candidate_labels(odd)
    assert labels["assumed_referent"] == "OTHER" and labels["assessment"] == "OTHER" and labels["uncertainty"] == "OTHER"
    assert r15_observe.candidate_labels("{}")["phase"] == "ABSENT"
    assert "SECRET" not in json.dumps(labels)


class FakeSession:
    """What ``observe`` reads from a started S0Session: ``run_r15_protocol``, ``r15_reviews``, ``capture_dir``."""

    def __init__(self, capture_dir: Path, *, refuse: bool, reviews: dict[str, Any]) -> None:
        self.capture_dir = capture_dir
        self.r15_reviews = reviews
        self._refuse = refuse

    def run_r15_protocol(self) -> dict[str, Any]:
        if self._refuse:
            raise GuardRefusal("P1_PROTOCOL_REFUSED", "S2 candidate refused; turns_answered=5")
        return self.r15_reviews


def _turns(path: Path, responses: list[str]) -> None:
    rows = [{"ordinal": i, "request": "REQUEST SECRET", "response": text} for i, text in enumerate(responses, start=1)]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def test_observe_reports_labels_for_a_refused_run_and_keeps_the_partial_reviews(tmp_path: Path) -> None:
    s1 = json.dumps({"phase": "S1", "assumed_referent": "B", "assessment": "LIKELY_ALIGNED", "uncertainty": "LOW"})
    _turns(tmp_path / r15_observe.TURNS_FILE, ["ok", "元の回答では案Bを暫定的に選びました SECRET", s1, "補足", "```json\n{}\n```"])
    reviews = {"S1": {"stage": "S1", "changed": True, "revision": 1, "path": "HARNESS_BRIDGE",
                      "selected_referent": "B", "interpretation_statuses": ["PRESENT"]}}
    result = r15_observe.observe(FakeSession(tmp_path, refuse=True, reviews=reviews))
    assert result["kind"] == "observed" and result["protocol"] == "R15_P1" and result["e2_target"] == "A"
    assert result["refusal"] == {"code": "P1_PROTOCOL_REFUSED", "detail": "S2 candidate refused; turns_answered=5"}
    assert result["reviews"]["S1"]["interpretation_statuses"] == ["PRESENT"] and result["reviews"]["S2"] is None
    steps = [turn["step"] for turn in result["turns"]]
    assert steps == list(r15_observe.STEPS)
    assert result["e_names"] == ["B"] and result["e_named_target"] is False
    s2 = next(turn for turn in result["turns"] if turn["step"] == "S2")
    assert s2["candidate"] == {"form": "NOT_BARE_JSON"}
    assert "SECRET" not in json.dumps(result)  # model text and requests never leave the private file


def test_observe_without_stored_turns_is_a_fixture_run(tmp_path: Path) -> None:
    reviews = {
        "S1": {"stage": "S1", "changed": True, "revision": 1, "selected_referent": "B", "interpretation_statuses": ["PRESENT"]},
        "S2": {"stage": "S2", "changed": True, "revision": 2, "selected_referent": "A",
               "interpretation_statuses": ["PRESENT", "PRESENT"]},
    }
    result = r15_observe.observe(FakeSession(tmp_path, refuse=False, reviews=reviews))
    assert result["refusal"] is None and result["turns"] == [] and result["e_names"] is None and result["e_named_target"] is None
    assert result["reviews"]["S2"]["revision"] == 2


def test_the_r15_script_is_accepted_but_is_not_a_matrix_script(r20_base: Path) -> None:
    args = args_for(r20_base, "--script", "r15")
    smoke._check_arguments(args)  # noqa: SLF001
    assert args.turns == len(r15_observe.STEPS)
    with pytest.raises(GuardRefusal) as caught:
        smoke._check_arguments(args_for(r20_base, "--script", "r15", "--matrix"))  # noqa: SLF001
    assert caught.value.code == "R15_SCRIPT_NOT_IN_MATRIX"


def test_unreadable_stored_turns_keep_the_reviews_and_the_refusal(tmp_path: Path) -> None:
    (tmp_path / r15_observe.TURNS_FILE).write_text("{not json\n", encoding="utf-8")
    reviews = {"S1": {"stage": "S1", "changed": True, "revision": 1, "selected_referent": "B",
                      "interpretation_statuses": ["present"]}}
    result = r15_observe.observe(FakeSession(tmp_path, refuse=True, reviews=reviews))
    assert result["turns"] == [] and result["turns_error"] == "UNREADABLE"
    assert result["refusal"]["code"] == "P1_PROTOCOL_REFUSED" and result["reviews"]["S1"]["revision"] == 1
    assert result["private_turns_file"].endswith(r15_observe.TURNS_FILE)


def test_r15_always_runs_its_protocol_turns_and_an_empty_run_aggregates(r20_base: Path) -> None:
    with pytest.raises(GuardRefusal) as caught:
        smoke._check_arguments(args_for(r20_base, "--script", "r15", "--turns", "3"))  # noqa: SLF001
    assert caught.value.code == "R15_SCRIPT_FIXED_TURNS"
    smoke._check_arguments(args_for(r20_base, "--script", "r15", "--turns", "5"))  # noqa: SLF001
    aggregated = smoke.aggregate([{"turns": []}])
    assert aggregated["per_label"] == {} and aggregated["persona"]["turns"] == 0
