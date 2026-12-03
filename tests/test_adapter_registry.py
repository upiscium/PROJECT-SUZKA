from pathlib import Path

import pytest

from suzka.config import Settings, load_settings
from suzka.learning import AdapterRegistry, AdapterStatus


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def test_candidate_registration_writes_registry_entry(tmp_path: Path) -> None:
    registry = AdapterRegistry(_settings_for_tmp_registry(tmp_path))

    entry = registry.register_candidate(
        adapter_id="adapter-a",
        adapter_path=tmp_path / "adapter-a",
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_hash="hash-a",
    )

    assert entry.status == AdapterStatus.CANDIDATE
    assert registry.path.exists()
    assert registry.lookup("adapter-a") == entry


def test_no_forward_step_works_without_its_evidence(tmp_path: Path) -> None:
    registry = _registry_with_candidate(tmp_path, "adapter-a")
    registry.register_candidate(adapter_id="adapter-old", adapter_path=tmp_path / "old", dataset_path=tmp_path / "d.jsonl", dataset_hash="h")

    with pytest.raises(ValueError, match="no recorded origin"):
        registry.record_evaluation_pass("adapter-old", record_sha256="a" * 64, record_path=tmp_path / "eval.json")
    with pytest.raises(ValueError, match="no passing evaluation"):
        registry.mark_approved("adapter-a", approved_by="human:me")
    with pytest.raises(ValueError, match="not been approved"):
        registry.activate_approved("adapter-a")
    assert registry.lookup("adapter-a").status == AdapterStatus.CANDIDATE
    for removed in ("apply_evaluation", "approve", "activate", "transition"):
        assert not hasattr(registry, removed)  # the unverified paths are gone, not merely unused


def test_the_forward_steps_record_their_evidence_and_the_previous_active_is_archived(tmp_path: Path) -> None:
    registry = _registry_with_candidate(tmp_path, "adapter-a")
    _walk_to_approved(registry, "adapter-a")
    first = registry.activate_approved("adapter-a")
    assert first.status == AdapterStatus.ACTIVE and first.approved_by == "human:me" and first.replaces is None
    registry.register_candidate(adapter_id="adapter-b", adapter_path=tmp_path / "adapter-b", dataset_path=tmp_path / "d.jsonl",
                                dataset_hash="hash-b", provenance_sha256="b" * 64, job_id="job-b", bundle_id="bundle-b")
    _walk_to_approved(registry, "adapter-b")

    second = registry.activate_approved("adapter-b")

    assert second.replaces == "adapter-a" and second.status == AdapterStatus.ACTIVE
    old = registry.lookup("adapter-a")
    assert old.status == AdapterStatus.ARCHIVED and old.retired_reason == "replaced by adapter-b"


def test_rollback_archives_the_active_adapter_with_a_reason(tmp_path: Path) -> None:
    registry = _registry_with_candidate(tmp_path, "adapter-a")
    _walk_to_approved(registry, "adapter-a")
    registry.activate_approved("adapter-a")

    retired = registry.retire("adapter-a", reason="quality regression seen in chat")

    assert retired.status == AdapterStatus.ARCHIVED and retired.retired_reason == "quality regression seen in chat"
    with pytest.raises(ValueError, match="plain line"):
        registry.retire("adapter-a", reason="two\nlines")
    with pytest.raises(ValueError, match="Invalid adapter status transition"):
        registry.retire("adapter-a", reason="again")


def test_the_approver_must_be_a_named_human_and_rejection_is_always_allowed_before_active(tmp_path: Path) -> None:
    registry = _registry_with_candidate(tmp_path, "adapter-a")
    registry.record_evaluation_pass("adapter-a", record_sha256="a" * 64, record_path=tmp_path / "eval.json")
    for bad in ("me", "human:", "model:gpt", "human:a b"):
        with pytest.raises(ValueError, match="named human"):
            registry.mark_approved("adapter-a", approved_by=bad)
    assert registry.reject("adapter-a").status == AdapterStatus.REJECTED
    with pytest.raises(ValueError, match="Invalid adapter status transition"):
        registry.reject("adapter-a")


def test_a_malformed_evaluation_digest_is_refused(tmp_path: Path) -> None:
    registry = _registry_with_candidate(tmp_path, "adapter-a")
    with pytest.raises(ValueError, match="malformed"):
        registry.record_evaluation_pass("adapter-a", record_sha256="short", record_path=tmp_path / "eval.json")


def _walk_to_approved(registry: AdapterRegistry, adapter_id: str) -> None:
    registry.record_evaluation_pass(adapter_id, record_sha256="a" * 64, record_path=registry.path.parent / "eval.json")
    registry.mark_approved(adapter_id, approved_by="human:me")


def _registry_with_candidate(tmp_path: Path, adapter_id: str) -> AdapterRegistry:
    registry = AdapterRegistry(_settings_for_tmp_registry(tmp_path))
    registry.register_candidate(
        adapter_id=adapter_id,
        adapter_path=tmp_path / adapter_id,
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_hash="hash",
        provenance_sha256="a" * 64,
        job_id="job-a",
        bundle_id="bundle-a",
    )
    return registry


def _settings_for_tmp_registry(tmp_path: Path) -> Settings:
    settings = load_settings(CONFIG_PATH)
    return settings.model_copy(
        update={
            "adapter_registry": settings.adapter_registry.model_copy(
                update={
                    "path": tmp_path / "adapter_registry.json",
                    "eval_result_dir": tmp_path / "eval_results",
                    "eval_sets": [],
                    "trial_threshold": 0.8,
                    "reject_threshold": 0.4,
                }
            )
        }
    )
