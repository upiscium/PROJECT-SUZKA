"""R21c-1 (#525): the training result file and its validation.  Files under tmp_path only; no model, no GPU."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from suzka.learning import training_result as tr
from suzka.learning.training_bundle import BundleSpec, build_bundle, verify_bundle, write_bundle
from suzka.learning.training_governance import Adoption, CandidateRecord, govern
from suzka.learning.training_result import ResultRefusal, describe_adapter, validate_result

REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
JOB = "job-" + "1" * 32


def manifest_of(tmp_path: Path) -> dict[str, Any]:
    candidates = [CandidateRecord(f"episode-{i:03d}", "context-0", f"{i}番目の入力です。", f"{i}番目の応答です。", {}) for i in range(10)]
    split, not_adopted = govern(candidates, [Adoption(c.episode_id, "Human adopted") for c in candidates], seed=3)
    spec = BundleSpec("google/gemma-4-12B-it", REVISION, 3, {"r": 16, "lora_alpha": 32, "max_steps": 20}, "6ae06ad")
    directory, _ = write_bundle(tmp_path / "bundles", build_bundle(split, spec, not_adopted=not_adopted))
    return verify_bundle(directory)


def make_job(tmp_path: Path, manifest: dict[str, Any], **overrides: Any) -> tuple[Path, Path]:
    """A job directory with an adapter and a result.json for ``manifest``; returns (result path, adapter dir)."""

    job_dir = tmp_path / "job"
    adapter = job_dir / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "base_model_name_or_path": manifest["base_model"]["id"], "r": 16,
    }))
    (adapter / "adapter_model.safetensors").write_bytes(b"weights" * 100)
    files = describe_adapter(adapter)
    result: dict[str, Any] = {
        "schema": 1, "backend": "qlora", "job_id": JOB, "bundle_id": manifest["bundle_id"], "base_model": manifest["base_model"],
        "seed": manifest["seed"], "hyperparameters": manifest["hyperparameters"], "steps_done": 20,
        "losses": {"first": 2.5, "last": 1.1}, "validation": {"before": 2.4, "after": 1.3, "rows": manifest["counts"]["validation"]},
        "resources": {"peak_allocated_bytes": 9_000_000_000, "peak_reserved_bytes": 10_000_000_000, "seconds": 123.5},
        "adapter": {"files": files, "total_bytes": sum(item["bytes"] for item in files.values())},
    }
    result.update(overrides)
    path = job_dir / "result.json"
    path.write_bytes(tr.canonical(result))
    return path, adapter


def refused(tmp_path: Path, manifest: dict[str, Any], **kwargs: Any) -> str:
    result_path, adapter = make_job(tmp_path, manifest, **kwargs.pop("overrides", {}))
    kwargs.get("tamper", lambda *_: None)(result_path, adapter)
    with pytest.raises(ResultRefusal) as caught:
        validate_result(result_path, adapter, job_id=kwargs.get("job_id", JOB), bundle_manifest=manifest, allow_fixture=kwargs.get("allow", False))
    return caught.value.code


def test_a_valid_result_is_accepted_and_reported(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    result_path, adapter = make_job(tmp_path, manifest)
    result = validate_result(result_path, adapter, job_id=JOB, bundle_manifest=manifest)
    assert result.backend == "qlora" and result.job_id == JOB and result.bundle_id == manifest["bundle_id"] and result.steps_done == 20
    assert (result.first_loss, result.last_loss, result.validation_before, result.validation_after) == (2.5, 1.1, 2.4, 1.3)
    assert set(result.adapter_files) == {"adapter_config.json", "adapter_model.safetensors"}
    assert result.peak_allocated_bytes == 9_000_000_000 and result.seconds == 123.5 and len(result.sha256) == 64


def test_a_fixture_result_is_refused_unless_the_caller_opts_in(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    assert refused(tmp_path / "a", manifest, overrides={"backend": "fixture"}) == "FIXTURE_REFUSED"
    result_path, adapter = make_job(tmp_path / "b", manifest, backend="fixture")
    assert validate_result(result_path, adapter, job_id=JOB, bundle_manifest=manifest, allow_fixture=True).backend == "fixture"


def test_a_result_for_another_job_bundle_base_seed_or_settings_is_refused(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    assert refused(tmp_path / "1", manifest, job_id="job-" + "2" * 32) == "RESULT_MISMATCH"
    assert refused(tmp_path / "2", manifest, overrides={"bundle_id": "bundle-" + "0" * 32}) == "RESULT_MISMATCH"
    assert refused(tmp_path / "3", manifest, overrides={"base_model": {"id": "google/other", "revision": REVISION}}) == "RESULT_MISMATCH"
    assert refused(tmp_path / "4", manifest, overrides={"base_model": {"id": manifest["base_model"]["id"], "revision": "0" * 40}}) == "RESULT_MISMATCH"
    assert refused(tmp_path / "5", manifest, overrides={"seed": 99}) == "RESULT_MISMATCH"
    assert refused(tmp_path / "6", manifest, overrides={"hyperparameters": {**manifest["hyperparameters"], "r": 64}}) == "RESULT_MISMATCH"
    assert refused(tmp_path / "7", manifest, overrides={"validation": {"before": 1.0, "after": 1.0, "rows": 99}}) == "RESULT_MISMATCH"


def test_a_job_that_did_not_run_all_its_steps_or_reports_bad_numbers_is_refused(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    assert refused(tmp_path / "1", manifest, overrides={"steps_done": 19}) == "RESULT_INVALID"
    assert refused(tmp_path / "2", manifest, overrides={"steps_done": True}) == "RESULT_INVALID"
    assert refused(tmp_path / "3", manifest, overrides={"losses": {"first": 1.0}}) == "RESULT_INVALID"
    assert refused(tmp_path / "4", manifest, overrides={"losses": {"first": "1", "last": 1.0}}) == "RESULT_INVALID"
    assert refused(tmp_path / "6", manifest, overrides={"resources": {"peak_allocated_bytes": -1, "peak_reserved_bytes": 0, "seconds": 1.0}}) == "RESULT_INVALID"
    assert refused(tmp_path / "7", manifest, overrides={"resources": {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0, "seconds": -2.0}}) == "RESULT_INVALID"
    assert refused(tmp_path / "8", manifest, overrides={"backend": "magic"}) == "RESULT_INVALID"
    assert refused(tmp_path / "9", manifest, overrides={"extra": 1}) == "RESULT_INVALID"


def test_nan_in_the_raw_file_is_refused(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    result_path, adapter = make_job(tmp_path, manifest)
    result_path.write_bytes(result_path.read_bytes().replace(b'"first":2.5', b'"first":NaN'))
    with pytest.raises(ResultRefusal) as caught:
        validate_result(result_path, adapter, job_id=JOB, bundle_manifest=manifest)
    assert caught.value.code == "RESULT_INVALID"


def test_the_result_file_itself_must_be_a_bounded_regular_json_file(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)

    def replace_with(data: bytes) -> Any:
        def tamper(result_path: Path, _adapter: Path) -> None:
            result_path.write_bytes(data)

        return tamper

    assert refused(tmp_path / "1", manifest, tamper=replace_with(b"not json")) == "RESULT_INVALID"
    assert refused(tmp_path / "2", manifest, tamper=replace_with(b"x" * (tr.MAX_RESULT_BYTES + 1))) == "RESULT_INVALID"
    assert refused(tmp_path / "3", manifest, tamper=replace_with(b"[1, 2]")) == "RESULT_INVALID"

    def link(result_path: Path, _adapter: Path) -> None:
        real = result_path.parent / "real.json"
        result_path.rename(real)
        result_path.symlink_to(real)

    assert refused(tmp_path / "4", manifest, tamper=link) == "RESULT_INVALID"
    with pytest.raises(ResultRefusal):
        validate_result(tmp_path / "nowhere" / "result.json", tmp_path, job_id=JOB, bundle_manifest=manifest)


def test_the_adapter_directory_must_match_the_result_exactly(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)

    def edit(name: str, data: bytes) -> Any:
        return lambda _r, adapter: (adapter / name).write_bytes(data)

    assert refused(tmp_path / "1", manifest, tamper=edit("adapter_model.safetensors", b"other")) == "ADAPTER_INVALID"  # digest
    assert refused(tmp_path / "2", manifest, tamper=edit("extra.bin", b"x")) == "ADAPTER_INVALID"  # an unlisted file
    assert refused(tmp_path / "3", manifest, tamper=lambda _r, adapter: (adapter / "adapter_model.safetensors").unlink()) == "ADAPTER_INVALID"

    def link(_result: Path, adapter: Path) -> None:
        weights = adapter / "adapter_model.safetensors"
        data = weights.read_bytes()
        weights.unlink()
        (adapter.parent / "elsewhere").write_bytes(data)
        weights.symlink_to(adapter.parent / "elsewhere")

    assert refused(tmp_path / "4", manifest, tamper=link) == "ADAPTER_INVALID"

    def not_lora(_result: Path, adapter: Path) -> None:
        config = adapter / "adapter_config.json"
        config.write_text(json.dumps({"peft_type": "PREFIX", "base_model_name_or_path": manifest["base_model"]["id"], "r": 16}))

    # the file digest no longer matches: still a refusal (the result is the authority on the files)
    assert refused(tmp_path / "5", manifest, tamper=not_lora) == "ADAPTER_INVALID"


def _with_config(config: dict[str, Any]) -> Any:
    """A tamper that rewrites adapter_config.json AND re-describes the adapter in result.json (a consistent forgery)."""

    def tamper(result_path: Path, adapter: Path) -> None:
        (adapter / "adapter_config.json").write_text(json.dumps(config))
        data = json.loads(result_path.read_bytes())
        files = describe_adapter(adapter)
        data["adapter"] = {"files": files, "total_bytes": sum(item["bytes"] for item in files.values())}
        result_path.write_bytes(tr.canonical(data))

    return tamper


def test_a_consistent_forgery_still_fails_the_config_checks(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    base = manifest["base_model"]["id"]
    assert refused(tmp_path / "1", manifest, tamper=_with_config({"peft_type": "PREFIX_TUNING", "base_model_name_or_path": base, "r": 16})) == "ADAPTER_INVALID"
    assert refused(tmp_path / "2", manifest, tamper=_with_config({"peft_type": "LORA", "base_model_name_or_path": "google/other", "r": 16})) == "RESULT_MISMATCH"
    assert refused(tmp_path / "3", manifest, tamper=_with_config({"peft_type": "LORA", "base_model_name_or_path": base, "r": 4})) == "RESULT_MISMATCH"
    assert refused(tmp_path / "4", manifest, tamper=lambda r, a: (a / "adapter_config.json").write_text("not json")) == "ADAPTER_INVALID"


def test_the_file_table_is_bounded_and_the_total_must_add_up(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)

    def total(result_path: Path, _adapter: Path) -> None:
        data = json.loads(result_path.read_bytes())
        data["adapter"]["total_bytes"] += 1
        result_path.write_bytes(tr.canonical(data))

    assert refused(tmp_path / "1", manifest, tamper=total) == "ADAPTER_INVALID"

    def bad_name(result_path: Path, _adapter: Path) -> None:
        data = json.loads(result_path.read_bytes())
        data["adapter"]["files"]["../escape"] = data["adapter"]["files"]["adapter_config.json"]
        result_path.write_bytes(tr.canonical(data))

    assert refused(tmp_path / "2", manifest, tamper=bad_name) == "ADAPTER_INVALID"

    def empty(result_path: Path, _adapter: Path) -> None:
        data = json.loads(result_path.read_bytes())
        data["adapter"]["files"] = {}
        result_path.write_bytes(tr.canonical(data))

    assert refused(tmp_path / "3", manifest, tamper=empty) == "ADAPTER_INVALID"


def test_a_real_run_must_report_its_peak_vram_and_validation_losses_and_the_rank_default_applies(tmp_path: Path) -> None:
    manifest = manifest_of(tmp_path)
    assert refused(tmp_path / "1", manifest, overrides={"resources": {"peak_allocated_bytes": None, "peak_reserved_bytes": None, "seconds": 1.0}}) == "RESULT_INVALID"
    ok_fixture = make_job(tmp_path / "2", manifest, backend="fixture", resources={"peak_allocated_bytes": None, "peak_reserved_bytes": None, "seconds": 1.0})
    validate_result(ok_fixture[0], ok_fixture[1], job_id=JOB, bundle_manifest=manifest, allow_fixture=True)  # a fixture has none
    assert refused(tmp_path / "3", manifest, overrides={"validation": {"before": None, "after": 1.0, "rows": manifest["counts"]["validation"]}}) == "RESULT_INVALID"
    assert refused(tmp_path / "4", manifest, overrides={"validation": {"before": 1.0, "after": 1.0, "rows": True}}) == "RESULT_MISMATCH"
    no_rank = dict(manifest)
    no_rank["hyperparameters"] = {k: v for k, v in manifest["hyperparameters"].items() if k != "r"}
    result_path, adapter = make_job(tmp_path / "5", no_rank, hyperparameters=no_rank["hyperparameters"])
    validate_result(result_path, adapter, job_id=JOB, bundle_manifest=no_rank)  # the config has r = 16 = the worker's default
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": manifest["base_model"]["id"], "r": 4}))
    data = json.loads(result_path.read_bytes())
    files = describe_adapter(adapter)
    data["adapter"] = {"files": files, "total_bytes": sum(item["bytes"] for item in files.values())}
    result_path.write_bytes(tr.canonical(data))
    with pytest.raises(ResultRefusal) as caught:
        validate_result(result_path, adapter, job_id=JOB, bundle_manifest=no_rank)
    assert caught.value.code == "RESULT_MISMATCH"  # without a stated r the default 16 still has to match: 4 does not
