"""R22a (#532): the recorded origin of an adapter, re-checked from disk before it is evaluated, approved or loaded.

Real files under tmp_path and the real registry; the R21 fixture job stands in for a training run.  No model, no GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_qlora_worker import REVISION
from test_training_import import Lab

from suzka.learning.adapter_lineage import (
    LineageRefusal,
    attach_lineage_from_disk,
    read_lineage,
    verify_for_promotion,
)
from suzka.learning.adapter_registry import AdapterEntry, AdapterStatus
from suzka.learning.training_import import PROVENANCE_NAME
from suzka.learning.training_result import canonical


def imported(tmp_path: Path) -> tuple[Lab, Any]:
    lab = Lab(tmp_path)
    return lab, lab.run()


def as_trained(lab: Lab, adapter_dir: Path, *, backend: str = "qlora", **changes: Any) -> str:
    """Rewrite provenance.json as a real training backend would have written it, and re-record its digest in the registry."""

    path = adapter_dir / PROVENANCE_NAME
    data = json.loads(path.read_bytes())
    data.update(backend=backend, **changes)
    raw = canonical(data) + b"\n"
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    adapter_id = data["adapter_id"]
    lab.registry._replace(adapter_id, provenance_sha256=digest)  # noqa: SLF001 - a test standing in for an import
    return digest


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(LineageRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def entry_of(lab: Lab, adapter_id: str) -> AdapterEntry:
    entry = lab.registry.lookup(adapter_id)
    assert entry is not None
    return entry


def test_the_import_records_the_origin_in_the_registry_entry(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    entry = entry_of(lab, result.adapter_id)
    assert entry.provenance_sha256 == result.provenance_sha256
    assert entry.job_id == lab.job.job_id and entry.bundle_id == lab.manifest["bundle_id"]
    lineage = read_lineage(result.adapter_dir)
    assert lineage.parent is None and lineage.adapter_id == result.adapter_id and lineage.job_id == lab.job.job_id
    assert lineage.bundle_id == lab.manifest["bundle_id"] and lineage.backend == "fixture"
    assert lineage.base_model_id == lab.manifest["base_model"]["id"] and lineage.base_model_revision == lab.manifest["base_model"]["revision"]
    assert lineage.provenance_sha256 == result.provenance_sha256


def test_a_fixture_adapter_is_never_promotable(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    entry = entry_of(lab, result.adapter_id)
    assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision=REVISION) == "NOT_TRAINED"


def test_a_trained_adapter_of_the_serving_model_is_promotable(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir)
    entry = entry_of(lab, result.adapter_id)
    lineage = verify_for_promotion(entry, serving_model_id=entry.base_model, serving_revision=REVISION)
    assert lineage.backend == "qlora" and lineage.parent is None


def test_another_serving_model_or_revision_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir)
    entry = entry_of(lab, result.adapter_id)
    assert code_of(verify_for_promotion, entry, serving_model_id="google/other-model", serving_revision=REVISION) == "BASE_MODEL_MISMATCH"
    assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision="b" * 40) == "BASE_MODEL_MISMATCH"


def test_an_entry_without_a_recorded_origin_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir)
    legacy = AdapterEntry(adapter_id=result.adapter_id, base_model=entry_of(lab, result.adapter_id).base_model, path=str(result.adapter_dir),
                          status=AdapterStatus.CANDIDATE, dataset_path="x", dataset_hash="y")
    assert code_of(verify_for_promotion, legacy, serving_model_id=legacy.base_model, serving_revision=REVISION) == "LINEAGE_MISSING"


def test_a_provenance_that_is_not_the_recorded_one_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir)
    entry = entry_of(lab, result.adapter_id)
    path = result.adapter_dir / PROVENANCE_NAME
    data = json.loads(path.read_bytes())
    data["steps_done"] += 1
    path.write_bytes(canonical(data) + b"\n")
    assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision=REVISION) == "PROVENANCE_CHANGED"


def test_a_provenance_naming_another_adapter_or_job_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir, job_id="job-" + "0" * 32)
    entry = entry_of(lab, result.adapter_id)
    assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision=REVISION) == "LINEAGE_MISMATCH"


def test_changed_weights_an_extra_file_or_a_link_are_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path / "a")
    weights = result.adapter_dir / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"\0")
    assert code_of(read_lineage, result.adapter_dir) == "ADAPTER_FILES_CHANGED"
    lab, result = imported(tmp_path / "b")
    (result.adapter_dir / "extra.bin").write_bytes(b"x")
    assert code_of(read_lineage, result.adapter_dir) == "ADAPTER_FILES_CHANGED"
    lab, result = imported(tmp_path / "c")
    config = result.adapter_dir / "adapter_config.json"
    raw = config.read_bytes()
    config.unlink()
    (tmp_path / "elsewhere.json").write_bytes(raw)
    os.symlink(tmp_path / "elsewhere.json", config)
    assert code_of(read_lineage, result.adapter_dir) == "ADAPTER_FILES_CHANGED"


def test_a_missing_or_linked_directory_or_provenance_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    assert code_of(read_lineage, tmp_path / "nowhere") == "ADAPTER_DIR_INVALID"
    link = tmp_path / "link"
    os.symlink(result.adapter_dir, link)
    assert code_of(read_lineage, link) == "ADAPTER_DIR_INVALID"
    path = result.adapter_dir / PROVENANCE_NAME
    raw = path.read_bytes()
    path.unlink()
    assert code_of(read_lineage, result.adapter_dir) == "PROVENANCE_UNREADABLE"
    (tmp_path / "p.json").write_bytes(raw)
    os.symlink(tmp_path / "p.json", path)
    assert code_of(read_lineage, result.adapter_dir) == "PROVENANCE_UNREADABLE"


def test_a_malformed_provenance_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    path = result.adapter_dir / PROVENANCE_NAME
    good = json.loads(path.read_bytes())
    for bad in (b"not json", b"[]", canonical({**good, "extra": 1}), canonical({**good, "schema": 2}), canonical({**good, "seed": "1"}),
                canonical({**good, "base_model": {"id": "m"}}), b" " * (64 * 1024 + 1)):
        path.write_bytes(bad)
        assert code_of(read_lineage, result.adapter_dir) == "PROVENANCE_INVALID"


def test_weights_that_are_no_longer_a_language_model_lora_are_refused(tmp_path: Path) -> None:
    from suzka.learning.safetensors_header import write_minimal
    from suzka.learning.training_result import describe_adapter

    lab, result = imported(tmp_path)
    weights = result.adapter_dir / "adapter_model.safetensors"
    prefix = "base_model.model.model.vision_tower.layers.0.self_attn.q_proj"  # a LoRA of the VISION tower, digests then made consistent
    write_minimal(weights, {f"{prefix}.lora_A.weight": ("F32", [16, 4], bytes(16 * 4 * 4)), f"{prefix}.lora_B.weight": ("F32", [4, 16], bytes(4 * 16 * 4))})
    provenance = result.adapter_dir / PROVENANCE_NAME
    data = json.loads(provenance.read_bytes())
    files = describe_adapter(result.adapter_dir)
    data["adapter_files"] = {name: meta for name, meta in files.items() if name != PROVENANCE_NAME}
    provenance.write_bytes(canonical(data) + b"\n")
    assert code_of(read_lineage, result.adapter_dir) == "WEIGHTS_INVALID"


def test_attach_lineage_fills_a_legacy_candidate_once(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    lab.registry._replace(result.adapter_id, provenance_sha256=None, job_id=None, bundle_id=None)  # noqa: SLF001 - a pre-R22 entry
    assert entry_of(lab, result.adapter_id).provenance_sha256 is None
    attached = lab.registry.attach_lineage(result.adapter_id, provenance_sha256=result.provenance_sha256, job_id=lab.job.job_id, bundle_id=result.bundle_id)
    assert attached.provenance_sha256 == result.provenance_sha256
    again = lab.registry.attach_lineage(result.adapter_id, provenance_sha256=result.provenance_sha256, job_id=lab.job.job_id, bundle_id=result.bundle_id)
    assert again == attached
    with pytest.raises(ValueError, match="different lineage"):
        lab.registry.attach_lineage(result.adapter_id, provenance_sha256="0" * 64, job_id=lab.job.job_id, bundle_id=result.bundle_id)
    lab.registry.transition(result.adapter_id, AdapterStatus.REJECTED)
    with pytest.raises(ValueError, match="candidate"):
        lab.registry.attach_lineage(result.adapter_id, provenance_sha256=result.provenance_sha256, job_id=lab.job.job_id, bundle_id=result.bundle_id)


def test_registry_entries_without_the_new_fields_still_load() -> None:
    entry = AdapterEntry.from_json({"adapter_id": "a", "base_model": "m", "path": "/p", "status": "candidate", "dataset_path": "d", "dataset_hash": "h"})
    assert entry.provenance_sha256 is None and entry.job_id is None and entry.bundle_id is None


def test_a_fifo_named_like_a_listed_file_is_refused_and_never_waited_on(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    config = result.adapter_dir / "adapter_config.json"
    config.unlink()
    os.mkfifo(config)
    assert code_of(read_lineage, result.adapter_dir) == "ADAPTER_FILES_CHANGED"  # returns at once


def test_attach_from_disk_checks_the_files_and_the_entry(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    lab.registry._replace(result.adapter_id, provenance_sha256=None, job_id=None, bundle_id=None)  # noqa: SLF001 - a pre-R22 entry
    attached = attach_lineage_from_disk(lab.registry, result.adapter_id)
    assert attached.provenance_sha256 == result.provenance_sha256 and attached.job_id == lab.job.job_id
    assert code_of(attach_lineage_from_disk, lab.registry, "adapter-" + "0" * 32) == "UNKNOWN_ADAPTER"
    forged, other = imported(tmp_path / "forged")
    forged.registry._replace(other.adapter_id, provenance_sha256=None, job_id=None, bundle_id=None, dataset_hash="0" * 64)  # noqa: SLF001
    assert code_of(attach_lineage_from_disk, forged.registry, other.adapter_id) == "LINEAGE_MISMATCH"
    (other.adapter_dir / "adapter_model.safetensors").write_bytes(b"junk")
    forged.registry._replace(other.adapter_id, dataset_hash=forged.manifest["manifest_sha256"])  # noqa: SLF001
    assert code_of(attach_lineage_from_disk, forged.registry, other.adapter_id) == "ADAPTER_FILES_CHANGED"


def test_the_dataset_hash_bundle_and_adapter_id_must_agree(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    as_trained(lab, result.adapter_dir)
    for change in ({"dataset_hash": "0" * 64}, {"bundle_id": "bundle-" + "0" * 32}):
        lab.registry._replace(result.adapter_id, **change)  # noqa: SLF001
        entry = entry_of(lab, result.adapter_id)
        assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision=REVISION) == "LINEAGE_MISMATCH"
        lab.registry._replace(result.adapter_id, dataset_hash=lab.manifest["manifest_sha256"], bundle_id=lab.manifest["bundle_id"])  # noqa: SLF001
    path = result.adapter_dir / PROVENANCE_NAME
    data = json.loads(path.read_bytes())
    data["adapter_id"] = "adapter-" + "1" * 32
    raw = canonical(data) + b"\n"
    path.write_bytes(raw)
    lab.registry._replace(result.adapter_id, provenance_sha256=hashlib.sha256(raw).hexdigest())  # noqa: SLF001
    entry = entry_of(lab, result.adapter_id)
    assert code_of(verify_for_promotion, entry, serving_model_id=entry.base_model, serving_revision=REVISION) == "LINEAGE_MISMATCH"


def test_a_rank_outside_the_sane_range_is_refused(tmp_path: Path) -> None:
    lab, result = imported(tmp_path)
    path = result.adapter_dir / PROVENANCE_NAME
    data = json.loads(path.read_bytes())
    for rank in (0, -1, 100_000):
        data["hyperparameters"] = {**data["hyperparameters"], "r": rank}
        path.write_bytes(canonical(data) + b"\n")
        assert code_of(read_lineage, result.adapter_dir) == "PROVENANCE_INVALID"
