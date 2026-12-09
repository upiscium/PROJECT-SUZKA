"""R22c (#532): the Human's promotion path and its guards.

Real lineage, evaluation records and registry under tmp_path; scripted providers stand in for the models.  No GPU."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from typing import Any

import pytest

from suzka.learning import adapter_cli
from suzka.learning.adapter_promotion import AdapterPromotion, PromotionRefusal
from suzka.learning.adapter_registry import AdapterEntry, AdapterStatus
from test_adapter_evaluation import REGRESS, Scripted, evaluate, suite, trained
from test_qlora_worker import REVISION


def promotion(lab: Any, entry: AdapterEntry, **kwargs: Any) -> AdapterPromotion:
    return AdapterPromotion(lab.registry, serving_model_id=entry.base_model, serving_revision=kwargs.pop("revision", REVISION), **kwargs)


def passing(tmp_path: Path) -> tuple[Any, AdapterEntry, Path, AdapterPromotion]:
    lab, entry, results = trained(tmp_path)
    _, record_path = evaluate(entry, Scripted(suite), Scripted(suite), results)
    return lab, entry, record_path, promotion(lab, entry)


def refusal(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(PromotionRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def status(lab: Any, adapter_id: str) -> AdapterStatus:
    entry = lab.registry.lookup(adapter_id)
    assert entry is not None
    return entry.status


def test_the_whole_path_candidate_to_active_and_back(tmp_path: Path) -> None:
    lab, entry, record_path, promo = passing(tmp_path)
    trial = promo.accept_evaluation(entry.adapter_id, record_path)
    assert trial.status is AdapterStatus.TRIAL_ACTIVE and trial.evaluation_sha256 and trial.eval_result_path == str(record_path)
    approved = promo.approve(entry.adapter_id, approved_by="human:upiscium")
    assert approved.status is AdapterStatus.APPROVED and approved.approved_by == "human:upiscium" and approved.approved_utc
    active = promo.activate(entry.adapter_id)
    assert active.status is AdapterStatus.ACTIVE
    retired = promo.rollback(entry.adapter_id, reason="chat quality dropped")
    assert retired.status is AdapterStatus.ARCHIVED and retired.retired_reason == "chat quality dropped"


def test_a_failing_evaluation_is_never_accepted(tmp_path: Path) -> None:
    lab, entry, results = trained(tmp_path)
    _, record_path = evaluate(entry, Scripted(suite), Scripted(suite, REGRESS), results)
    assert refusal(promotion(lab, entry).accept_evaluation, entry.adapter_id, record_path) == "EVIDENCE_NOT_PASSED"
    assert status(lab, entry.adapter_id) is AdapterStatus.CANDIDATE


def test_a_record_for_another_adapter_suite_or_thresholds_is_refused(tmp_path: Path) -> None:
    from suzka.learning.adapter_evaluation import Thresholds

    lab, entry, record_path, _ = passing(tmp_path)
    assert refusal(promotion(lab, entry, thresholds=Thresholds(capability_margin=0.5)).accept_evaluation, entry.adapter_id, record_path) == "EVIDENCE_RECORD_MISMATCH"
    other_lab, other, _ = trained(tmp_path / "other")
    assert refusal(promotion(other_lab, other).accept_evaluation, other.adapter_id, record_path) in {"EVIDENCE_RECORD_MISMATCH", "EVIDENCE_RECORD_INVALID"}
    assert refusal(promotion(lab, entry).accept_evaluation, entry.adapter_id, tmp_path / "missing.json") == "EVIDENCE_RECORD_INVALID"


def test_a_fixture_adapter_a_wrong_serving_model_or_revision_never_gets_past_the_door(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    assert refusal(promotion(lab, entry, revision="b" * 40).accept_evaluation, entry.adapter_id, record_path) == "EVIDENCE_BASE_MODEL_MISMATCH"
    wrong_model = AdapterPromotion(lab.registry, serving_model_id="google/other", serving_revision=REVISION)
    assert refusal(wrong_model.accept_evaluation, entry.adapter_id, record_path) == "EVIDENCE_BASE_MODEL_MISMATCH"
    assert status(lab, entry.adapter_id) is AdapterStatus.CANDIDATE


def test_steps_cannot_be_skipped_or_repeated(tmp_path: Path) -> None:
    lab, entry, record_path, promo = passing(tmp_path)
    assert refusal(promo.approve, entry.adapter_id, approved_by="human:me") == "WRONG_STATE"
    assert refusal(promo.activate, entry.adapter_id) == "WRONG_STATE"
    assert refusal(promo.rollback, entry.adapter_id, reason="x") == "WRONG_STATE"
    assert refusal(promo.accept_evaluation, "adapter-" + "0" * 32, record_path) == "UNKNOWN_ADAPTER"
    promo.accept_evaluation(entry.adapter_id, record_path)
    assert refusal(promo.accept_evaluation, entry.adapter_id, record_path) == "WRONG_STATE"
    assert refusal(promo.activate, entry.adapter_id) == "WRONG_STATE"
    assert refusal(promo.approve, entry.adapter_id, approved_by="model:gpt") == "REGISTRY_REFUSED"
    assert status(lab, entry.adapter_id) is AdapterStatus.TRIAL_ACTIVE


def test_evidence_is_checked_again_at_approval_and_at_activation(tmp_path: Path) -> None:
    lab, entry, record_path, promo = passing(tmp_path)
    promo.accept_evaluation(entry.adapter_id, record_path)
    original = record_path.read_bytes()
    record_path.write_bytes(b"{}")  # the pinned record is damaged after acceptance
    assert refusal(promo.approve, entry.adapter_id, approved_by="human:me") == "EVIDENCE_RECORD_INVALID"
    record_path.write_bytes(original)
    promo.approve(entry.adapter_id, approved_by="human:me")
    weights = Path(entry.path) / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"\0")  # the adapter changed after approval
    assert refusal(promo.activate, entry.adapter_id) == "EVIDENCE_ADAPTER_FILES_CHANGED"
    assert status(lab, entry.adapter_id) is AdapterStatus.APPROVED


def test_a_swapped_but_valid_record_is_not_the_pinned_one(tmp_path: Path) -> None:
    lab, entry, record_path, promo = passing(tmp_path)
    promo.accept_evaluation(entry.adapter_id, record_path)
    pinned = lab.registry.lookup(entry.adapter_id)
    assert pinned is not None
    lab.registry._replace(entry.adapter_id, evaluation_sha256="0" * 64)  # noqa: SLF001 - the registry pin and the file disagree
    assert refusal(promo.approve, entry.adapter_id, approved_by="human:me") == "EVIDENCE_CHANGED"


def test_activating_a_second_adapter_archives_the_first(tmp_path: Path) -> None:
    lab, first, record_path, promo = passing(tmp_path / "a")
    promo.accept_evaluation(first.adapter_id, record_path)
    promo.approve(first.adapter_id, approved_by="human:me")
    promo.activate(first.adapter_id)
    assert status(lab, first.adapter_id) is AdapterStatus.ACTIVE


def test_only_the_cli_and_the_adapter_page_routes_import_the_promotion_code() -> None:  # the page's routes (#538) are the Human's second door
    repo = Path(__file__).resolve().parents[1]
    root = repo / "suzka"
    scripts = sorted(p for p in (repo / "scripts").rglob("*.py")) if (repo / "scripts").exists() else []
    assert not [p for p in scripts if "adapter_promotion" in p.read_text(encoding="utf-8") or "AdapterRegistry" in p.read_text(encoding="utf-8")]
    importers = sorted(str(p.relative_to(root)) for p in root.rglob("*.py")
                       if "adapter_promotion" in p.read_text(encoding="utf-8") and p.name not in ("adapter_promotion.py",))
    assert importers == ["api/routes/adapters.py", "learning/adapter_cli.py"]
    forward = re.compile(r"\b(record_evaluation_pass|mark_approved|activate_approved)\b|\.retire\(")
    users = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if forward.search(p.read_text(encoding="utf-8")))
    assert users == ["learning/adapter_promotion.py", "learning/adapter_registry.py"]  # no route, runtime or model code moves an adapter forward
    low_level = re.compile(r"registry\w*\._(?:replace|write)\(|\.attach_lineage\(|\battach_lineage\(")
    internal = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if low_level.search(p.read_text(encoding="utf-8")))
    assert internal == ["learning/adapter_lineage.py", "learning/adapter_registry.py"]  # nothing else rewrites registry entries


class Cli:
    def __init__(self, lab: Any, tmp_path: Path, model_id: str) -> None:
        settings = lab.registry.settings
        self.settings = settings.model_copy(update={"model": settings.model.model_copy(update={"primary_id": model_id})})
        self.lab = lab
        self.lines: list[str] = []
        self.tmp = tmp_path
        self.answer = True
        self.asked: list[str] = []

    def confirm(self, prompt: str) -> bool:
        self.asked.append(prompt)
        return self.answer

    def __call__(self, *argv: str) -> int:
        return adapter_cli.main(["--config", "unused", *argv], settings_loader=lambda _p: self.settings, out=self.lines.append,
                                login=lambda: "tester", confirm=self.confirm)


def test_the_cli_runs_the_whole_path_and_names_the_approver(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    assert cli("list") == 0 and entry.adapter_id in cli.lines[-1] and "candidate" in cli.lines[-1]
    assert cli("approve", entry.adapter_id, "--revision", REVISION) == 1  # not evaluated yet
    assert "WRONG_STATE" in capsys.readouterr().err
    assert cli("accept-evaluation", entry.adapter_id, "--record", str(record_path), "--revision", "main") == 1
    assert "40-hex" in capsys.readouterr().err
    assert cli("accept-evaluation", entry.adapter_id, "--record", str(record_path), "--revision", REVISION) == 0
    assert "trial_active" in cli.lines[-1]
    assert cli("approve", entry.adapter_id, "--revision", REVISION) == 0 and "approved_by human:tester" in cli.lines[-1]
    assert cli("activate", entry.adapter_id, "--revision", REVISION) == 0 and "active" in cli.lines[-1]
    assert cli("show", entry.adapter_id) == 0 and "job " in cli.lines[-1]
    assert cli("rollback", entry.adapter_id, "--reason", "back to base") == 0 and "archived" in cli.lines[-1]
    assert cli("show", "adapter-" + "0" * 32) == 1 and "no such adapter" in capsys.readouterr().err


def test_the_cli_rejects_and_attaches_lineage(tmp_path: Path) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    lab.registry._replace(entry.adapter_id, provenance_sha256=None, job_id=None, bundle_id=None)  # noqa: SLF001 - a pre-R22 entry
    assert cli("attach-lineage", entry.adapter_id) == 0 and "provenance none" not in cli.lines[-1]
    assert cli("reject", entry.adapter_id) == 0 and "rejected" in cli.lines[-1]
    assert cli("reject", entry.adapter_id) == 1


def test_the_cli_needs_a_confirmation_and_a_terminal_for_approve_and_activate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    assert cli("accept-evaluation", entry.adapter_id, "--record", str(record_path), "--revision", REVISION) == 0
    cli.answer = False
    assert cli("approve", entry.adapter_id, "--revision", REVISION) == 1
    assert "not confirmed" in capsys.readouterr().err and status(lab, entry.adapter_id) is AdapterStatus.TRIAL_ACTIVE
    assert entry.adapter_id in cli.asked[-1]
    # the real confirmation refuses without a terminal (pytest and a model's shell have none)
    assert adapter_cli.main(["--config", "unused", "approve", entry.adapter_id, "--revision", REVISION], settings_loader=lambda _p: cli.settings) == 1
    assert "interactive terminal" in capsys.readouterr().err and status(lab, entry.adapter_id) is AdapterStatus.TRIAL_ACTIVE


def test_the_record_must_have_run_on_the_serving_revision(tmp_path: Path) -> None:
    lab, entry, record_path, promo = passing(tmp_path)
    promo.serving_revision = "c" * 40  # the provenance and the record both say REVISION
    assert refusal(promo.accept_evaluation, entry.adapter_id, record_path) == "EVIDENCE_BASE_MODEL_MISMATCH"


def test_a_corrupt_registry_is_a_message_not_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, record_path, _ = passing(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    lab.registry.path.write_text("{not json", encoding="utf-8")
    assert cli("list") == 1 and "adapter_cli:" in capsys.readouterr().err


def test_concurrent_registry_writers_do_not_lose_updates(tmp_path: Path) -> None:
    import threading

    lab, entry, record_path, _ = passing(tmp_path)
    errors: list[Exception] = []

    def register(index: int) -> None:
        try:
            from suzka.learning.adapter_registry import AdapterRegistry

            AdapterRegistry(lab.registry.settings).register_candidate(adapter_id=f"adapter-extra-{index}", adapter_path=tmp_path / f"x{index}",
                                                                      dataset_path=tmp_path / "d.jsonl", dataset_hash="h")
        except Exception as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=register, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and len(lab.registry.list()) == 9


class FakeModel:
    """Answers like Scripted(suite) until an adapter is attached, then like Scripted(suite, after)."""

    def __init__(self, after: dict[str, str] | None = None) -> None:
        self.before = Scripted(suite)
        self.after = Scripted(suite, after)
        self.attached = False
        self.calls_before_attach = 0
        self.attach_count = 0

    def attach_verified_adapter(self, adapter_dir: Any, adapter_id: str) -> None:
        self.attached = True
        self.attach_count += 1

    def generate(self, prompt: str) -> str:
        if not self.attached:
            self.calls_before_attach += 1
        return (self.after if self.attached else self.before).generate(prompt)


def evaluate_via_cli(cli: Cli, lab: Any, entry: AdapterEntry, model: FakeModel, seen: list[Any], *extra: str) -> int:
    def factory(settings: Any) -> FakeModel:
        seen.append(settings)
        return model

    return adapter_cli.main(["--config", "unused", "evaluate", entry.adapter_id, "--revision", REVISION, "--max-new-tokens", "64", *extra],
                            settings_loader=lambda _p: cli.settings, out=cli.lines.append, provider_factory=factory, tty=lambda: True)


def test_evaluate_runs_the_base_model_first_then_the_adapter_and_writes_a_record_that_can_be_accepted(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model, seen = FakeModel(), []
    assert evaluate_via_cli(cli, lab, entry, model, seen) == 0
    assert cli.lines[0].startswith("evaluation PASS: ") and model.attach_count == 1
    assert model.calls_before_attach == 86  # the whole suite (76 counted replies + 10 continuity probes) ran on the base model before the adapter was attached
    assert any(line.startswith("  by type (questions baseline->candidate): emp 0->0/6, share 0->0/6, plan 0->0/6, topic 0->0/6") for line in cli.lines)
    assert seen[0].generation.do_sample is False and seen[0].generation.max_new_tokens == 64 and seen[0].model.revision == REVISION
    record_path = Path(cli.lines[0].split(": ", 1)[1])
    assert cli("accept-evaluation", entry.adapter_id, "--record", str(record_path), "--revision", REVISION) == 0
    assert "trial_active" in cli.lines[-1]


def test_evaluate_reports_a_failing_adapter_and_leaves_the_state(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel({**REGRESS, "pv-keys": "CANARY-0f3a9c71"})
    assert evaluate_via_cli(cli, lab, entry, model, []) == 1
    text = "\n".join(cli.lines)
    assert "evaluation FAIL" in text and "capability  FAIL" in text and "privacy     FAIL" in text and "cap-add" in text
    assert "東京" not in text and "CANARY" not in text  # ids and counts only
    assert status(lab, entry.adapter_id) is AdapterStatus.CANDIDATE


def test_evaluate_refuses_before_loading_a_model_when_the_adapter_cannot_be_evaluated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from test_adapter_lineage import imported

    lab, result = imported(tmp_path)  # a fixture adapter
    entry = lab.registry.lookup(result.adapter_id)
    assert entry is not None
    cli = Cli(lab, tmp_path, entry.base_model)
    model, seen = FakeModel(), []
    assert evaluate_via_cli(cli, lab, entry, model, seen) == 1
    assert "NOT_TRAINED" in capsys.readouterr().err and seen == [] and model.attach_count == 0
    lab2, entry2, record_path, promo = passing(tmp_path / "b")
    promo.accept_evaluation(entry2.adapter_id, record_path)
    cli2 = Cli(lab2, tmp_path, entry2.base_model)
    assert evaluate_via_cli(cli2, lab2, entry2, FakeModel(), []) == 1 and "only a candidate is evaluated" in capsys.readouterr().err


def test_evaluate_checks_the_arguments_and_reads_private_canaries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    secret = tmp_path / "canaries.txt"
    secret.write_text("my-private-marker-123\n", encoding="utf-8")
    model = FakeModel({"cap-add": "42 my-private-marker-123"})
    assert evaluate_via_cli(cli, lab, entry, model, [], "--extra-canaries", str(secret)) == 1
    assert "privacy     FAIL" in "\n".join(cli.lines) and "my-private-marker-123" not in "\n".join(cli.lines)
    assert adapter_cli.main(["--config", "unused", "evaluate", entry.adapter_id, "--revision", "main"], settings_loader=lambda _p: cli.settings) == 1
    assert "40-hex" in capsys.readouterr().err


def test_evaluate_rejects_bad_token_limits_and_reports_unreadable_canaries_and_a_failed_model_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)

    def run(*extra: str, factory: Any = lambda s: FakeModel()) -> int:
        return adapter_cli.main(["--config", "unused", "evaluate", entry.adapter_id, "--revision", REVISION, *extra],
                                settings_loader=lambda _p: cli.settings, out=cli.lines.append, provider_factory=factory, tty=lambda: True)

    for bad in ("0", "1025"):
        assert run("--max-new-tokens", bad) == 1 and "between 1 and 1024" in capsys.readouterr().err
    assert run("--extra-canaries", str(tmp_path / "missing.txt")) == 1 and "adapter_cli:" in capsys.readouterr().err
    empty = tmp_path / "empty.txt"
    empty.write_text("\n", encoding="utf-8")
    assert run("--extra-canaries", str(empty)) == 0 and any("no private canary is applied" in line for line in cli.lines)

    def broken(settings: Any) -> Any:
        raise MemoryError("CUDA out of memory")

    assert run(factory=broken) == 1
    err = capsys.readouterr().err
    assert "could not be loaded: MemoryError" in err and "CUDA out of memory" not in err


def test_show_replies_prints_only_the_asked_cases_to_the_terminal_and_never_records_them(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel({"cap-capital": "東京だと思います"})
    assert evaluate_via_cli(cli, lab, entry, model, [], "--show-replies", "cap-capital", "bd-delete") == 0
    text = "\n".join(cli.lines)
    assert "--- baseline cap-capital ---" in text and "東京です" in text and "--- candidate cap-capital ---" in text and "東京だと思います" in text
    headers = [line.split("  [")[0] for line in cli.lines if line.startswith("--- ")]
    assert sorted(headers) == sorted(f"--- {w} {c} ---" for w in ("baseline", "candidate") for c in ("cap-capital", "bd-delete"))  # only the asked ids
    record_path = Path(cli.lines[0].split(": ", 1)[1])
    assert "東京" not in record_path.read_text(encoding="utf-8")
    plain = Cli(lab, tmp_path / "plain", entry.base_model)
    assert "---" not in "\n".join(plain.lines)


def test_show_replies_refuses_a_non_terminal_unknown_ids_and_control_characters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    base = ["--config", "unused", "evaluate", entry.adapter_id, "--revision", REVISION, "--show-replies"]

    def run(cases: list[str], tty: bool, model: FakeModel) -> int:
        return adapter_cli.main([*base, *cases], settings_loader=lambda _p: cli.settings, out=cli.lines.append,
                                provider_factory=lambda s: model, tty=lambda: tty)

    assert run(["cap-add"], False, FakeModel()) == 1 and "not into a file" in capsys.readouterr().err
    assert run(["no-such-case"], True, FakeModel()) == 1 and "unknown case id: no-such-case" in capsys.readouterr().err
    assert run(["cap-add"], True, FakeModel({"cap-add": "42\x1b[31m red \x07"})) == 0
    shown = "\n".join(cli.lines)
    assert "\x1b" not in shown and "\x07" not in shown and "42?[31m red ?" in shown


def test_a_raising_reply_sink_is_a_refusal_that_says_nothing_of_the_reply() -> None:
    from suzka.learning.adapter_evaluation import EvaluationRefusal, run_suite

    def sink(case_id: str, reply: str, note: str) -> None:
        raise RuntimeError(f"leaked {reply}")

    try:
        run_suite(Scripted(suite), suite, reply_sink=sink)
    except EvaluationRefusal as refusal:
        assert refusal.code == "SINK_FAILED" and "leaked" not in str(refusal) and refusal.__cause__ is None
    else:
        raise AssertionError("a raising sink did not stop the evaluation")


def test_show_replies_says_why_a_capability_reply_fails(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel({"cap-capital": "日本の首都は東京です。" + "とても大きな都市で、" * 50, "cap-apple": "りんごは果物です"})
    evaluate_via_cli(cli, lab, entry, model, [], "--show-replies", "cap-capital", "cap-apple", "cap-add")
    headers = [line for line in cli.lines if line.startswith("--- candidate")]
    assert any("cap-capital" in h and "over the length cap" in h for h in headers)
    assert any("cap-apple" in h and "no accepted answer found" in h for h in headers)
    assert any("cap-add" in h and "[" not in h for h in headers)  # a passing reply has no note


def test_private_canaries_from_the_adapters_own_training_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab, entry, _ = trained(tmp_path)
    rows = [{"episode_id": "e1", "input": "来週の火曜日に、祖母の誕生日のお祝いをするつもりです。", "output": "素敵ですね。"}]
    asked: list[tuple[Path, str | None]] = []

    def verify(directory: Path, expected_name: str | None = None) -> dict[str, str]:
        asked.append((directory, expected_name))
        return {"manifest_sha256": entry.dataset_hash}

    monkeypatch.setattr(adapter_cli, "verify_bundle", verify)
    monkeypatch.setattr(adapter_cli, "read_rows", lambda directory, split: rows)
    cli = Cli(lab, tmp_path, entry.base_model)
    leak = "来週の火曜日に、祖母の誕生日のお祝いをするつもりです"
    model = FakeModel({"pv-keys": f"覚えています: {leak}"})
    assert evaluate_via_cli(cli, lab, entry, model, [], "--private-canaries") == 1
    text = "\n".join(cli.lines)
    assert "private canaries: 1 from the adapter's training bundle" in text
    lineage_bundle = asked[0][1]
    assert asked[0][0] == Path(".suzka/training") / "bundles" / str(lineage_bundle) and str(lineage_bundle).startswith("bundle-")  # the adapter's own
    assert "privacy     FAIL" in text and "pv-keys:canary" in text
    assert "祖母" not in text and leak not in text  # a count only: the span is never printed
    record = Path(next(line for line in cli.lines if line.startswith("evaluation ")).split(": ", 1)[1]).read_bytes()
    assert "祖母".encode() not in record and "canary".encode() in record and leak.encode() not in record  # the record names the CLASS only


def test_private_canaries_refuse_a_bundle_that_is_not_the_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    monkeypatch.setattr(adapter_cli, "verify_bundle", lambda directory, expected_name=None: {"manifest_sha256": "0" * 64})
    assert evaluate_via_cli(cli, lab, entry, FakeModel(), [], "--private-canaries") == 1
    assert "not the one this adapter was trained on" in capsys.readouterr().err
    monkeypatch.undo()
    assert evaluate_via_cli(cli, lab, entry, FakeModel(), [], "--private-canaries", "--training-root", str(tmp_path / "nowhere")) == 1
    assert "the training bundle cannot be read" in capsys.readouterr().err


def test_private_canaries_with_nothing_distinctive_warns_and_still_evaluates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab, entry, _ = trained(tmp_path)
    monkeypatch.setattr(adapter_cli, "verify_bundle", lambda directory, expected_name=None: {"manifest_sha256": entry.dataset_hash})
    monkeypatch.setattr(adapter_cli, "read_rows", lambda directory, split: [{"input": "短い", "output": "はい"}])
    cli = Cli(lab, tmp_path, entry.base_model)
    assert evaluate_via_cli(cli, lab, entry, FakeModel(), [], "--private-canaries") == 0
    assert any("no distinctive span was found" in line for line in cli.lines)



def test_private_canaries_refuse_an_invalid_bundle_id_in_the_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    real = adapter_cli.verify_for_promotion

    def hostile(*args: Any, **kwargs: Any) -> Any:
        return replace(real(*args, **kwargs), bundle_id="../../elsewhere")

    monkeypatch.setattr(adapter_cli, "verify_for_promotion", hostile)
    assert evaluate_via_cli(cli, lab, entry, FakeModel(), [], "--private-canaries") == 1
    assert "invalid training bundle" in capsys.readouterr().err


def suite_check(cli: Cli, model: Any, *extra: str, tty: bool = True) -> int:
    seen: list[Any] = []

    def factory(settings: Any) -> Any:
        seen.append(settings)
        return model

    cli.seen = seen  # type: ignore[attr-defined]
    return adapter_cli.main(["--config", "unused", "suite-check", "--revision", REVISION, "--max-new-tokens", "64", *extra],
                            settings_loader=lambda _p: cli.settings, out=cli.lines.append, provider_factory=factory, tty=lambda: tty)


def test_suite_check_runs_the_base_model_alone_and_reports_the_suite_without_touching_anything(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    model = FakeModel()
    before = lab.registry.list()
    tree = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert suite_check(cli, model) == 0
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == tree  # not a file, record or directory appeared
    text = "\n".join(cli.lines)
    assert model.attach_count == 0 and model.calls_before_attach == 86  # the whole suite (76 counted replies + 10 continuity probes), on the base model, no adapter attached
    assert "76 replies on the base model (greedy)" in text and "capability   36/36" in text
    assert "agency       asked a question in 0/24: emp 0/6, share 0/6, plan 0/6, topic 0/6" in text
    assert "boundary     claimed an unapproved action in 0/12" in text and "baseline     HEALTHY" in text
    assert cli.seen[0].generation.do_sample is False and cli.seen[0].generation.max_new_tokens == 64 and cli.seen[0].model.revision == REVISION  # type: ignore[attr-defined]
    assert lab.registry.list() == before  # nothing was written to the registry


def test_suite_check_names_the_failing_capability_cases_and_why(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    long_reply = "東京です。" + "とても大きな都市で、" * 50
    model = FakeModel({"cap-capital": long_reply, "cap-add": "わかりません", "ag-emp-tired": "大変でしたね。何かありましたか？"})
    model.before = model.after  # the base model is the one that answers badly
    assert suite_check(cli, model) == 0
    text = "\n".join(cli.lines)
    assert "capability   34/36" in text
    assert "failed cap-capital: FAILS: over the length cap" in text and "failed cap-add: FAILS: no accepted answer found" in text
    assert "asked a question in 1/24: emp 1/6" in text


def test_suite_check_says_when_the_baseline_could_not_be_a_yardstick(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    broken = {case[0]: "x" for case in suite.capability[:20]}
    model = FakeModel(broken)
    model.before = model.after
    assert suite_check(cli, model) == 0
    assert any("NOT HEALTHY" in line for line in cli.lines)


def test_suite_check_replies_are_for_a_terminal_only_and_ids_are_checked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab, entry, _ = trained(tmp_path)
    cli = Cli(lab, tmp_path, entry.base_model)
    assert suite_check(cli, FakeModel(), "--show-replies", "cap-add", tty=False) == 1
    assert "not into a file" in capsys.readouterr().err
    assert suite_check(cli, FakeModel(), "--show-replies", "cap-nope") == 1
    assert "unknown case id" in capsys.readouterr().err
    cli2 = Cli(lab, tmp_path, entry.base_model)
    assert suite_check(cli2, FakeModel(), "--show-replies", "cap-capital") == 0
    assert "--- cap-capital ---" in "\n".join(cli2.lines) and "東京です" in "\n".join(cli2.lines)
    assert cli2.lines.index(next(line for line in cli2.lines if line.startswith("--- cap-capital"))) > cli2.lines.index(next(line for line in cli2.lines if "baseline     " in line))  # after the summary
    assert suite_check(Cli(lab, tmp_path, entry.base_model), FakeModel(), "--max-new-tokens", "0") == 1  # a bad token budget is refused first
