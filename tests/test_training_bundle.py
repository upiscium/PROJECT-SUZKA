"""R21a (#525): the immutable, reproducible TrainingBundle.  Files under tmp_path only; no model, no GPU."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from typing import Any

import pytest

from suzka.learning import training_bundle as tb
from suzka.learning.training_bundle import BundleRefusal, BundleSpec, build_bundle, read_rows, verify_bundle, write_bundle
from suzka.learning.training_governance import (
    Adoption,
    CandidateRecord,
    GovernanceRefusal,
    assign_splits,
    govern,
    select_adopted,
)

REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
COMMIT = "6ae06ad"


def spec(**changes: Any) -> BundleSpec:
    values: dict[str, Any] = {
        "base_model_id": "google/gemma-4-12B-it", "base_model_revision": REVISION, "seed": 7,
        "hyperparameters": {"r": 16, "lora_alpha": 32, "learning_rate": 0.0002, "max_steps": 30, "quantization": "nf4"},
        "code_version": COMMIT,
    }
    values.update(changes)
    return BundleSpec(**values)


def record(index: int, **overrides: Any) -> CandidateRecord:
    fields: dict[str, Any] = {
        "episode_id": f"episode-{index:03d}", "context_id": f"context-{index % 2}",
        "user_input": f"{index}番目: 休日に川沿いを散歩しました。", "response": f"{index}番目ですね。いい散歩です。", "metadata": {},
    }
    fields.update(overrides)
    return CandidateRecord(**fields)


def governed(count: int = 12, seed: int = 7) -> Any:
    candidates = [record(i) for i in range(count + 2)]
    return govern(candidates, [Adoption(f"episode-{i:03d}", "Human adopted") for i in range(count)], seed=seed)


def make() -> tb.TrainingBundle:
    split, not_adopted = governed()
    return build_bundle(split, spec(), not_adopted=not_adopted)


# ------------------------------------------------------------------------------------------ building


def test_the_same_inputs_give_the_same_bundle_and_no_clock_enters_the_manifest() -> None:
    first, second = make(), make()
    assert first.bundle_id == second.bundle_id and first.files == second.files and first.manifest == second.manifest
    assert first.bundle_id.startswith("bundle-") and len(first.bundle_id) == len("bundle-") + 32
    text = json.dumps(first.manifest)
    assert "created" not in text and "time" not in text and "date" not in text
    counts = first.manifest["counts"]
    assert counts["adopted"] == 12 and counts["not_adopted"] == 2 and counts["train"] + counts["validation"] == 12


def test_any_change_of_records_split_or_settings_changes_the_id() -> None:
    base = make().bundle_id
    assert build_bundle(governed()[0], spec(seed=8), not_adopted=2).bundle_id != base
    assert build_bundle(governed()[0], spec(code_version="abcdef0"), not_adopted=2).bundle_id != base
    changed = dict(spec().hyperparameters, max_steps=31)
    assert build_bundle(governed()[0], spec(hyperparameters=changed), not_adopted=2).bundle_id != base
    other_split, other_not = governed(count=11)
    assert build_bundle(other_split, spec(), not_adopted=other_not).bundle_id != base


def test_the_spec_is_validated() -> None:
    split = governed()[0]
    for bad in (
        spec(base_model_revision="main"), spec(base_model_revision=REVISION.upper()), spec(base_model_id="gemma"),
        spec(seed=True), spec(seed="7"), spec(code_version="HEAD"), spec(code_version="abc"),
        spec(hyperparameters={}), spec(hyperparameters={"max_steps": 30, "evil": 1}),
        spec(hyperparameters={"r": 16}), spec(hyperparameters={"max_steps": 0}), spec(hyperparameters={"max_steps": True}),
        spec(hyperparameters={"max_steps": tb.MAX_STEPS_LIMIT + 1}),
        spec(hyperparameters={"max_steps": 30, "learning_rate": float("nan")}),
        spec(hyperparameters={"max_steps": 30, "learning_rate": float("inf")}),
        spec(hyperparameters={"max_steps": 30, "quantization": "x" * 65}),
        spec(tokenizer_id="nope"), spec(tokenizer_revision="main"),
    ):
        with pytest.raises(BundleRefusal) as caught:
            build_bundle(split, bad, not_adopted=0)
        assert caught.value.code == "SPEC_INVALID", bad
    with pytest.raises(BundleRefusal):
        build_bundle(split, spec(), not_adopted=-1)


def test_building_runs_the_inspection_gates_even_if_governance_was_skipped() -> None:
    leak = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    selected, _ = select_adopted([record(0), record(1, user_input=f"鍵は {leak}"), record(2), record(3)],
                                 [Adoption(f"episode-{i:03d}", "r") for i in range(4)])
    split = assign_splits(selected, seed=1)  # no inspection here
    with pytest.raises(GovernanceRefusal) as caught:
        build_bundle(split, spec(), not_adopted=0)
    assert caught.value.code == "SECRET_DETECTED"


# ------------------------------------------------------------------------------------------ writing


def test_a_bundle_is_written_privately_verified_and_reused(tmp_path: Path) -> None:
    bundle = make()
    root = tmp_path / "bundles"
    directory, created = write_bundle(root, bundle)
    assert created is True and directory == root / bundle.bundle_id
    assert stat.S_IMODE(root.stat().st_mode) == 0o700 and stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert sorted(p.name for p in directory.iterdir()) == ["manifest.json", "train.jsonl", "validation.jsonl"]
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o400 for p in directory.iterdir())
    assert verify_bundle(directory) == bundle.manifest
    assert not [p for p in root.iterdir() if p.name.startswith(".tmp-")]
    again, created_again = write_bundle(root, bundle)  # the same bundle: verified and reused, nothing rewritten
    assert again == directory and created_again is False
    train = read_rows(directory, "train")
    assert len(train) == bundle.manifest["counts"]["train"] and set(train[0]) == {"episode_id", "input", "output"}
    with pytest.raises(BundleRefusal):
        read_rows(directory, "test")


def test_an_existing_directory_with_other_content_is_a_refusal(tmp_path: Path) -> None:
    bundle = make()
    root = tmp_path / "bundles"
    root.mkdir(mode=0o700)
    (root / bundle.bundle_id).mkdir()
    with pytest.raises(BundleRefusal) as caught:
        write_bundle(root, bundle)
    assert caught.value.code == "BUNDLE_INVALID"


def test_a_symlinked_root_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(BundleRefusal) as caught:
        write_bundle(link, make())
    assert caught.value.code == "ROOT_INVALID"


# ---------------------------------------------------------------------------------------- tampering


def _written(tmp_path: Path) -> Path:
    return write_bundle(tmp_path / "bundles", make())[0]


def _rewrite(path: Path, data: bytes) -> None:
    os.chmod(path, 0o600)
    path.write_bytes(data)
    os.chmod(path, 0o400)


def test_every_kind_of_tampering_is_detected(tmp_path: Path) -> None:
    def refused(directory: Path) -> str:
        with pytest.raises(BundleRefusal) as caught:
            verify_bundle(directory)
        return caught.value.code

    directory = _written(tmp_path)
    train = directory / "train.jsonl"
    original = train.read_bytes()
    _rewrite(train, original.replace("川沿い".encode(), "海沿い".encode(), 1))
    assert refused(directory) == "BUNDLE_INVALID"  # a file no longer matches the manifest
    _rewrite(train, original)
    verify_bundle(directory)
    extra = directory / "notes.txt"
    extra.write_text("x")
    assert refused(directory) == "BUNDLE_INVALID"  # an extra file
    extra.unlink()
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_text())
    data["counts"]["train"] += 1
    _rewrite(manifest, json.dumps(data).encode())
    assert refused(directory) == "BUNDLE_INVALID"  # the manifest digest no longer matches
    _rewrite(manifest, b"not json")
    assert refused(directory) == "BUNDLE_INVALID"
    os.chmod(manifest, 0o600)
    manifest.unlink()
    assert refused(directory) == "BUNDLE_INVALID"  # a missing file


def test_a_renamed_directory_and_a_crash_leftover_do_not_verify_or_block(tmp_path: Path) -> None:
    directory = _written(tmp_path)
    renamed = directory.parent / ("bundle-" + "0" * 32)
    directory.rename(renamed)
    with pytest.raises(BundleRefusal):
        verify_bundle(renamed)
    renamed.rename(directory)
    verify_bundle(directory)
    leftover = directory.parent / ".tmp-deadbeef"  # a crash leftover is not a bundle and does not block a write
    leftover.mkdir()
    assert write_bundle(directory.parent, make())[1] is False


def test_the_split_files_hold_no_content_group_in_both(tmp_path: Path) -> None:
    same = {"user_input": "同じ入力です。", "response": "同じ応答です。"}
    candidates = [record(i, **same) if i < 3 else record(i) for i in range(14)]
    split, not_adopted = govern(candidates, [Adoption(c.episode_id, "r") for c in candidates], seed=5)
    directory = write_bundle(tmp_path / "b", build_bundle(split, spec(), not_adopted=not_adopted))[0]
    manifest = verify_bundle(directory)
    assert manifest["counts"]["duplicate_groups"] == 2
    texts = {name: {(r["input"], r["output"]) for r in read_rows(directory, name)} for name in ("train", "validation")}
    assert not (texts["train"] & texts["validation"])
