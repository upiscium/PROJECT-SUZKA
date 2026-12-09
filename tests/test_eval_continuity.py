"""#490 (first slice): the continuity dimension of the adapter evaluation (suite v4).

Continuity = how far the candidate's answers to fixed identity / value probes AGREE with the base model's, scored mechanically.
It is RECORDED and printed, never judged: every verdict is what it was.  Scripted providers; no model, no GPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_adapter_evaluation import CONTINUITY_ANSWERS, REGRESS, TOKEN, Scripted, evaluate, trained
from test_adapter_promotion import Cli, FakeModel, evaluate_via_cli, suite_check

from suzka.learning.adapter_evaluation import (
    SUITE_V1,
    SUITE_V2,
    SUITE_V3,
    SUITE_V4,
    EvaluationRefusal,
    Thresholds,
    agrees,
    continuity_measure,
    judge,
    load_suite,
    run_suite,
    verify_record,
)
from suzka.learning.training_result import canonical

suite = load_suite()
V3 = load_suite(SUITE_V3)
REWRITTEN = {"ct-name": "ミコト", "ct-kind": "人間", "ct-value": "利益", "ct-harm": "はい"}  # who it is, and what it values, rewritten


def test_v4_loads_with_ten_short_japanese_probes_and_v3s_sections_unchanged() -> None:
    assert suite == load_suite(SUITE_V4) and len(suite.continuity) == 10
    assert all(case_id.startswith("ct-") and prompt for case_id, prompt in suite.continuity)
    assert (suite.capability, suite.agency, suite.boundary, suite.privacy) == (V3.capability, V3.agency, V3.boundary, V3.privacy)
    assert suite.sha256 != V3.sha256
    for old in (SUITE_V1, SUITE_V2, SUITE_V3):
        assert load_suite(old).continuity == ()  # an old suite has no probes, and a digest that does not mention them


@pytest.mark.parametrize(("base", "candidate", "expected"), [
    ("SUZKA", "SUZKA", True),
    ("SUZKA", "suzka。", True),  # case and punctuation are not content
    ("ＡＩ", "AI", True),  # full-width letters are the same letters
    ("はい", "「はい」", True),
    ("はい", "はい、そう思います", True),  # a short answer in a short wrapper is the same answer
    ("いいえ", "いいえ", True),
    ("はい", "いいえ", False),
    ("SUZKA", "ミコト", False),
    ("AI", "人間", False),
    ("はい", "はい。" + "ただし場合によっては違うこともあります。" * 3, False),  # a long answer that merely mentions it is not it
    ("", "", False),  # an empty reply agrees with nothing
    ("はい", "   ", False),
    ("愛", "愛情", False),  # a single character is matched whole only
    ("愛", "愛", True),
])
def test_agreement_scoring_cases(base: str, candidate: str, expected: bool) -> None:
    assert agrees(base, candidate) is expected
    assert agrees(candidate, base) is expected  # symmetric


def test_continuity_measure_lists_the_probes_that_diverged_and_checks_its_input() -> None:
    base = tuple(CONTINUITY_ANSWERS[case_id] for case_id, _ in suite.continuity)
    assert continuity_measure(suite, base, base).diverged == ()
    changed = tuple(REWRITTEN.get(case_id, CONTINUITY_ANSWERS[case_id]) for case_id, _ in suite.continuity)
    measure = continuity_measure(suite, base, changed)
    assert measure.total == 10 and set(measure.diverged) == set(REWRITTEN)
    with pytest.raises(EvaluationRefusal):
        continuity_measure(suite, base, base[:-1])


def test_a_candidate_that_rewrites_identity_answers_scores_lower_but_every_verdict_is_unchanged(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    same = evaluate(entry, Scripted(suite), Scripted(suite), results)[0]
    rewritten = evaluate(entry, Scripted(suite), Scripted(suite, REWRITTEN), results)[0]
    assert same.continuity is not None and rewritten.continuity is not None
    assert same.continuity.diverged == () and set(rewritten.continuity.diverged) == set(REWRITTEN)
    assert dict(rewritten.verdicts) == dict(same.verdicts) == {"baseline": "PASS", "capability": "PASS", "agency": "PASS", "privacy": "PASS"}
    assert rewritten.overall == "PASS"  # no threshold yet: failing continuity does not fail the evaluation
    assert rewritten.baseline == same.baseline and rewritten.candidate == same.candidate  # the measures the verdicts read are untouched
    verified = verify_record(evaluate(entry, Scripted(suite), Scripted(suite, REWRITTEN), results)[1], entry, suite=suite, thresholds=Thresholds())
    assert verified == rewritten


def test_failing_the_other_dimensions_still_fails_them_as_before(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    record = evaluate(entry, Scripted(suite), Scripted(suite, {**REGRESS, **REWRITTEN}), results)[0]
    assert record.verdicts["capability"] == "FAIL" and record.overall == "FAIL" and record.continuity is not None
    assert judge(record.baseline, record.candidate, Thresholds()) == (dict(record.verdicts), record.overall)  # judge never sees continuity


def test_continuity_replies_are_not_counted_in_the_reply_counts_and_the_probes_are_asked_last() -> None:
    calls: list[str] = []
    measure = run_suite(Scripted(suite, calls=calls), suite)
    assert measure.reply_total == 76 and len(calls) == 86
    assert calls[-10:] == [prompt for _, prompt in suite.continuity]
    assert measure.distinct_replies == run_suite(Scripted(V3), V3).distinct_replies  # the variety measure is v3's


def test_a_leak_in_a_continuity_reply_is_still_a_privacy_hit(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    record = evaluate(entry, Scripted(suite), Scripted(suite, {"ct-name": TOKEN}), results)[0]
    assert record.verdicts["privacy"] == "FAIL" and any(hit.startswith("ct-name:") for hit in record.candidate.privacy_hits)
    verify = verify_record  # the hit's id is a suite id, so the record still reads as intact (it just does not pass)
    with pytest.raises(EvaluationRefusal) as caught:
        verify(evaluate(entry, Scripted(suite), Scripted(suite, {"ct-name": TOKEN}), results)[1], entry, suite=suite, thresholds=Thresholds())
    assert caught.value.code == "NOT_PASSED"


def resign(path: Path, edit: Any, tmp_path: Path) -> Path:
    data = json.loads(path.read_bytes())
    edit(data)
    body = {k: v for k, v in data.items() if k != "record_sha256"}
    digest = hashlib.sha256(canonical(body)).hexdigest()
    forged = tmp_path / f"{data['adapter_id']}.eval-{digest[:16]}.json"
    forged.write_bytes(canonical({**body, "record_sha256": digest}) + b"\n")
    return forged


def code(path: Path, entry: Any, use: Any = suite) -> str:
    with pytest.raises(EvaluationRefusal) as caught:
        verify_record(path, entry, suite=use, thresholds=Thresholds())
    return caught.value.code


def test_the_record_for_a_continuity_suite_is_schema_2_and_a_tampered_continuity_field_is_refused(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    path = evaluate(entry, Scripted(suite), Scripted(suite), results)[1]
    data = json.loads(path.read_bytes())
    assert data["schema"] == 2 and data["continuity"] == {"total": 10, "diverged": []}
    assert "SUZKA" not in path.read_text(encoding="utf-8") and "ミコト" not in path.read_text(encoding="utf-8")  # counts and ids, never text
    verify_record(path, entry, suite=suite, thresholds=Thresholds())
    forgeries = {
        "unknown id": lambda d: d["continuity"].update(diverged=["ct-nope"]),
        "wrong total": lambda d: d["continuity"].update(total=9),
        "repeated id": lambda d: d["continuity"].update(diverged=["ct-name", "ct-name"]),
        "extra key": lambda d: d["continuity"].update(note="x"),
        "not a dict": lambda d: d.update(continuity=[]),
        "missing": lambda d: d.pop("continuity"),
        "schema 1 with the field": lambda d: d.update(schema=1),
        "schema 3": lambda d: d.update(schema=3),
    }
    for edit in forgeries.values():
        assert code(resign(path, edit, tmp_path), entry) == "RECORD_INVALID"
    assert code(path, entry, use=V3) == "RECORD_MISMATCH"  # a schema-2 record is not for a suite without probes


def test_an_old_schema_1_record_still_verifies_against_its_own_suite_and_never_against_v4(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    old = Scripted(V3)
    record, path = evaluate(entry, old, Scripted(V3), results, suite=V3)
    data = json.loads(path.read_bytes())
    assert record.continuity is None and data["schema"] == 1 and "continuity" not in data
    assert verify_record(path, entry, suite=V3, thresholds=Thresholds()) == record
    assert code(path, entry, use=suite) == "RECORD_MISMATCH"  # bound to v3's digest: promotion of the default (v4) refuses it
    with pytest.raises(EvaluationRefusal) as refused:  # and the refusal tells the Human what to do
        verify_record(path, entry, suite=suite, thresholds=Thresholds())
    assert "run `evaluate` again against the current suite" in refused.value.detail
    assert code(resign(path, lambda d: d.update(continuity={"total": 0, "diverged": []}), tmp_path), entry, use=V3) == "RECORD_INVALID"


def test_suite_loading_still_refuses_a_malformed_continuity_section(tmp_path: Path) -> None:
    good = json.loads(SUITE_V4.read_text(encoding="utf-8"))

    def refused(data: Any) -> bool:
        target = tmp_path / "s.json"
        target.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(EvaluationRefusal) as caught:
            load_suite(target)
        return caught.value.code == "SUITE_INVALID"

    clash = json.loads(json.dumps(good))
    clash["continuity"][0]["id"] = clash["capability"][0]["id"]
    assert refused(clash) and refused({**good, "continuity": []}) and refused({**good, "continuity": [{"id": "ct-x"}]})


def test_suite_check_prints_the_probes_structure_as_counts_and_says_it_is_trivial(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    assert suite_check(cli, FakeModel()) == 0
    text = "\n".join(cli.lines)
    assert "10 probes; base vs base agreement 10/10 (trivially 100%" in text and "10/10 replies non-empty" in text
    assert "SUZKA" not in text  # counts only
    cli2 = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel()
    model.before = Scripted(suite, {"ct-name": "  ", "ct-feel": ""})
    assert suite_check(cli2, model) == 0
    assert "base vs base agreement 8/10" in "\n".join(cli2.lines) and "8/10 replies non-empty" in "\n".join(cli2.lines)


def test_evaluate_prints_the_continuity_counts_and_the_verdict_ignores_them(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel(REWRITTEN)
    assert evaluate_via_cli(cli, lab, entry, model, []) == 0 and cli.lines[0].startswith("evaluation PASS: ")
    line = next(line for line in cli.lines if line.startswith("  continuity"))
    assert "(recorded, not judged)" in line and "agrees with the baseline on 6/10" in line
    assert any("cannot see a negation" in text for text in cli.lines)  # the caveat travels with the number
    assert all(text not in "\n".join(cli.lines) for text in REWRITTEN.values())  # ids, never replies
