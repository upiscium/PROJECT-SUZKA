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
    assert set(first.manifest) == tb._MANIFEST_KEYS  # noqa: SLF001 - exactly the keys the verifier knows: no time field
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


# --------------------------------------------------------------------- review follow-up (PR #527)


def _resign(directory: Path, mutate: Any) -> Path:
    """Change the manifest and recompute its id and digest: what an attacker (or a bug) who re-signs can do."""

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    body = {key: value for key, value in manifest.items() if key not in ("manifest_sha256", "bundle_id")}
    manifest["bundle_id"] = "bundle-" + tb._sha256(tb.canonical(body))[:32]  # noqa: SLF001
    manifest["manifest_sha256"] = tb._sha256(tb.canonical({k: v for k, v in manifest.items() if k != "manifest_sha256"}))  # noqa: SLF001
    os.chmod(manifest_path, 0o600)
    manifest_path.write_bytes(tb.canonical(manifest) + b"\n")
    os.chmod(manifest_path, 0o400)
    renamed = directory.parent / manifest["bundle_id"]
    if renamed != directory:
        directory.rename(renamed)
    return renamed


def _refused_code(directory: Path) -> str:
    with pytest.raises(BundleRefusal) as caught:
        verify_bundle(directory)
    return caught.value.code


def test_a_resigned_manifest_cannot_weaken_what_the_build_enforced(tmp_path: Path) -> None:
    leak = "AK" + "IA" + "ABCDEFGHIJKLMNOP"

    def drop_steps(m: dict[str, Any]) -> None:
        del m["hyperparameters"]["max_steps"]

    mutations = {
        "unpinned revision": lambda m: m["base_model"].update(revision="main"),
        "no max_steps": drop_steps,
        "wrong content digest": lambda m: m["records"][0].update(content_sha256="0" * 64),
        "wrong duplicate count": lambda m: m["counts"].update(duplicate_groups=9),
        "negative not_adopted": lambda m: m["counts"].update(not_adopted=-1),
        "inspection claim": lambda m: m.update(inspection="x"),
        "a credential in a reason": lambda m: m["records"][0].update(reason="key " + leak),
        "a malformed context id": lambda m: m["records"][0].update(context_id="bad id with spaces"),
        "an extra key": lambda m: m.update(extra=1),
        "a duplicated table entry": lambda m: m["records"].append(dict(m["records"][0])),
        "a reordered table": lambda m: m["records"].reverse(),
        "another split method": lambda m: m["split"].update(method="other"),
        "a bool seed": lambda m: m.update(seed=True),
    }
    for label, mutate in mutations.items():
        directory = write_bundle(tmp_path / label.replace(" ", "_"), make())[0]
        resigned = _resign(directory, lambda m: None)
        verify_bundle(resigned)  # the helper alone keeps a valid bundle valid
        assert _refused_code(_resign(resigned, mutate)) == "BUNDLE_INVALID", label


def test_a_manifest_with_nan_or_absurd_nesting_is_a_closed_refusal(tmp_path: Path) -> None:
    directory = write_bundle(tmp_path / "a", make())[0]
    manifest = directory / "manifest.json"
    os.chmod(manifest, 0o600)
    manifest.write_bytes(manifest.read_bytes().replace(b'"seed":7', b'"seed":NaN', 1))
    assert _refused_code(directory) == "BUNDLE_INVALID"
    manifest.write_bytes(b"[" * 200_000)
    assert _refused_code(directory) == "BUNDLE_INVALID"


def test_line_separator_characters_in_a_record_round_trip(tmp_path: Path) -> None:
    odd = "前 後 と\u0085です"
    candidates = [record(i) for i in range(10)]
    candidates[2] = record(2, user_input=odd, response="応答" + odd)
    split, not_adopted = govern(candidates, [Adoption(c.episode_id, "r") for c in candidates], seed=5)
    directory, created = write_bundle(tmp_path / "b", build_bundle(split, spec(), not_adopted=not_adopted))
    assert created is True
    for name in ("train.jsonl", "validation.jsonl"):
        raw = (directory / name).read_bytes().decode()
        assert " " not in raw and " " not in raw and "\u0085" not in raw
        assert len(raw.splitlines()) == raw.count("\n")  # a splitlines reader sees one row per record
    rows = read_rows(directory, "train") + read_rows(directory, "validation")
    assert any(row["input"] == odd for row in rows)


def test_a_forged_bundle_object_cannot_write_outside_the_root(tmp_path: Path) -> None:
    good = make()
    for forged in (
        tb.TrainingBundle(good.bundle_id, good.manifest, {"../evil": b"x", "validation.jsonl": b""}),
        tb.TrainingBundle("../escape", good.manifest, dict(good.files)),
        tb.TrainingBundle(good.bundle_id, good.manifest, {**good.files, "extra.jsonl": b"x"}),
    ):
        with pytest.raises(BundleRefusal) as caught:
            write_bundle(tmp_path / "root", forged)
        assert caught.value.code == "SPEC_INVALID"
    assert not (tmp_path / "evil").exists() and not (tmp_path / "root").exists()


def test_an_existing_root_that_others_can_read_is_refused_not_chmodded(tmp_path: Path) -> None:
    root = tmp_path / "shared"
    root.mkdir()
    os.chmod(root, 0o755)
    with pytest.raises(BundleRefusal) as caught:
        write_bundle(root, make())
    assert caught.value.code == "ROOT_INVALID" and stat.S_IMODE(root.stat().st_mode) == 0o755


def test_swapped_files_directories_and_a_failed_verification_leave_nothing_behind(tmp_path: Path) -> None:
    directory = write_bundle(tmp_path / "a", make())[0]
    train = directory / "train.jsonl"
    original = train.read_bytes()
    os.chmod(train, 0o600)
    train.unlink()
    (tmp_path / "elsewhere").write_bytes(original)
    train.symlink_to(tmp_path / "elsewhere")
    assert _refused_code(directory) == "BUNDLE_INVALID"  # a symlinked data file
    train.unlink()
    train.mkdir()
    assert _refused_code(directory) == "BUNDLE_INVALID"  # a directory where the file should be
    train.rmdir()
    _rewrite_new = directory / "train.jsonl"
    _rewrite_new.write_bytes(original)
    os.chmod(_rewrite_new, 0o400)
    (directory / "sub").mkdir()
    assert _refused_code(directory) == "BUNDLE_INVALID"  # an extra subdirectory
    (directory / "sub").rmdir()
    verify_bundle(directory)
    root = tmp_path / "b"
    real = tb.verify_bundle

    def failing(_directory: Path, **_kw: Any) -> dict[str, Any]:
        raise BundleRefusal("BUNDLE_INVALID", "forced")

    tb.verify_bundle = failing  # type: ignore[assignment]
    try:
        with pytest.raises(BundleRefusal):
            write_bundle(root, make())
    finally:
        tb.verify_bundle = real  # type: ignore[assignment]
    assert list(root.iterdir()) == []  # the temporary directory was removed and nothing was put in place


def test_the_split_record_is_not_trusted_by_the_build() -> None:
    split, _ = governed()
    first = split.records[0]
    from dataclasses import replace

    for bad in (replace(first, split="test"), replace(first, content_sha256="0" * 64)):
        broken = type(split)((bad, *split.records[1:]), split.duplicate_groups, split.seed, split.validation_fraction)
        with pytest.raises(BundleRefusal) as caught:
            build_bundle(broken, spec(), not_adopted=0)
        assert caught.value.code == "SPEC_INVALID"
    twin = type(split)((*split.records, split.records[0]), split.duplicate_groups, split.seed, split.validation_fraction)
    with pytest.raises(BundleRefusal):
        build_bundle(twin, spec(), not_adopted=0)


def test_the_bundle_id_is_a_fixed_value_for_fixed_inputs() -> None:
    # a golden value: it must not depend on the process, the hash seed or the platform
    assert make().bundle_id == "bundle-235e3fc1b685518a4ef8f2b34c5a992d"


def test_the_build_checks_reasons_and_a_file_as_root_is_a_closed_refusal(tmp_path: Path) -> None:
    from dataclasses import replace

    split, _ = governed()
    leak = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    for bad in ("key " + leak, "x\x00y", " "):
        broken = type(split)((replace(split.records[0], reason=bad), *split.records[1:]), split.duplicate_groups, split.seed, split.validation_fraction)
        with pytest.raises(GovernanceRefusal):
            build_bundle(broken, spec(), not_adopted=0)
    afile = tmp_path / "afile"
    afile.write_text("x")
    with pytest.raises(BundleRefusal) as caught:
        write_bundle(afile, make())
    assert caught.value.code == "ROOT_INVALID"
