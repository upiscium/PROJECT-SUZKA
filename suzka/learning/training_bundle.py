"""R21 (#525, unit 21a): the immutable, reproducible TrainingBundle.

A bundle is a directory ``<root>/<bundle_id>/`` holding ``train.jsonl``, ``validation.jsonl`` and
``manifest.json``.  It is content addressed: ``bundle_id`` is the digest of the manifest's canonical core, the
manifest records the digest and size of every file and a digest of itself, and NO wall-clock time enters the
manifest, so the same adopted records, split and settings always give the same bundle.  A trainer (21c) reads only
a bundle that ``verify_bundle`` accepted; the Training Job (21b) records the ``bundle_id`` it ran.

Writing never overwrites: a bundle that already exists is verified and reused; a directory that exists with other
content is a refusal.  The files are written to a temporary sibling, fsynced, made read-only and renamed into place
(atomic on one filesystem), so a crash leaves either nothing or a complete bundle.  The directory is private
(0700, files 0400): it holds the user's own words.

No model, no GPU, no owner state; the governance gates are ``suzka.learning.training_governance``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import uuid
from typing import Any, Final

from suzka.learning.training_governance import (
    SCANNER_VERSION,
    CandidateRecord,
    GovernanceRefusal,
    SplitResult,
    content_digest,
    inspect_record,
)

SCHEMA: Final = 1
KIND: Final = "TRAINING_BUNDLE_V1"
SPLITS: Final = ("train", "validation")
FILE_NAMES: Final = ("train.jsonl", "validation.jsonl")
MANIFEST_NAME: Final = "manifest.json"
MAX_MANIFEST_BYTES: Final = 8 * 1024 * 1024
MAX_FILE_BYTES: Final = 256 * 1024 * 1024
MAX_STEPS_LIMIT: Final = 10_000
_REVISION: Final = re.compile(r"[0-9a-f]{40}")
_MODEL_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*/[A-Za-z0-9][A-Za-z0-9._\-]*")
_CODE_VERSION: Final = re.compile(r"[0-9a-f]{7,40}")
_BUNDLE_ID: Final = re.compile(r"bundle-[0-9a-f]{32}")
HYPERPARAMETER_KEYS: Final = frozenset({
    "r", "lora_alpha", "lora_dropout", "learning_rate", "max_steps", "max_seq_len",
    "per_device_batch_size", "gradient_accumulation_steps", "quantization", "compute_dtype",
})


class BundleRefusal(ValueError):
    """A closed refusal; ``code`` names it, ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class BundleSpec:
    """What makes a bundle reproducible besides the records: the base model, tokenizer, seed, settings, code."""

    base_model_id: str
    base_model_revision: str  # the pinned 40-hex revision, never "main"
    seed: int
    hyperparameters: Mapping[str, int | float | str | bool]
    code_version: str  # the git commit (7-40 hex) of the code that built the bundle
    tokenizer_id: str | None = None  # default: the base model's
    tokenizer_revision: str | None = None


@dataclass(frozen=True, slots=True)
class TrainingBundle:
    bundle_id: str
    manifest: dict[str, Any]
    files: Mapping[str, bytes]


def canonical(value: Any) -> bytes:
    """Canonical JSON: sorted keys, no spaces, UTF-8, no NaN / Infinity."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_spec(spec: BundleSpec) -> dict[str, Any]:
    if type(spec.base_model_id) is not str or not _MODEL_ID.fullmatch(spec.base_model_id):
        raise BundleRefusal("SPEC_INVALID", "base_model_id must look like org/name")
    if type(spec.base_model_revision) is not str or not _REVISION.fullmatch(spec.base_model_revision):
        raise BundleRefusal("SPEC_INVALID", "base_model_revision must be a pinned 40-hex revision")
    tokenizer_id = spec.tokenizer_id if spec.tokenizer_id is not None else spec.base_model_id
    tokenizer_revision = spec.tokenizer_revision if spec.tokenizer_revision is not None else spec.base_model_revision
    if not _MODEL_ID.fullmatch(tokenizer_id) or not _REVISION.fullmatch(tokenizer_revision):
        raise BundleRefusal("SPEC_INVALID", "tokenizer id / revision")
    if type(spec.seed) is not int or isinstance(spec.seed, bool):
        raise BundleRefusal("SPEC_INVALID", "seed must be an int")
    if type(spec.code_version) is not str or not _CODE_VERSION.fullmatch(spec.code_version):
        raise BundleRefusal("SPEC_INVALID", "code_version must be a git commit (7-40 hex)")
    parameters = dict(spec.hyperparameters)
    if not parameters or set(parameters) - HYPERPARAMETER_KEYS:
        raise BundleRefusal("SPEC_INVALID", "hyperparameters must be a non-empty subset of the closed key set")
    for key, value in parameters.items():
        if isinstance(value, bool) or isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):  # NaN / Infinity
                raise BundleRefusal("SPEC_INVALID", f"{key} is not finite")
        elif type(value) is not str or not 0 < len(value) <= 64:
            raise BundleRefusal("SPEC_INVALID", f"{key} has an unsupported value type")
    steps = parameters.get("max_steps")
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS_LIMIT:
        raise BundleRefusal("SPEC_INVALID", f"max_steps is required and must be an int in 1..{MAX_STEPS_LIMIT} (a bounded job)")
    return {
        "base_model": {"id": spec.base_model_id, "revision": spec.base_model_revision},
        "tokenizer": {"id": tokenizer_id, "revision": tokenizer_revision},
        "seed": spec.seed,
        "hyperparameters": parameters,
        "code_version": spec.code_version,
    }


def _jsonl(rows: list[dict[str, str]]) -> bytes:
    return b"".join(canonical(row) + b"\n" for row in rows)


def build_bundle(split: SplitResult, spec: BundleSpec, *, not_adopted: int) -> TrainingBundle:
    """The bundle for an already governed split.  Pure: the same inputs always give the same bytes and id."""

    settings = _check_spec(spec)
    for item in split.records:  # the gates run at build time too: a bundle never holds a record that fails them
        inspect_record(item.record)
    if type(not_adopted) is not int or not_adopted < 0:
        raise BundleRefusal("SPEC_INVALID", "not_adopted must be a non-negative int")
    ordered = sorted(split.records, key=lambda item: item.record.episode_id)
    rows: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    for item in ordered:
        rows[item.split].append({"episode_id": item.record.episode_id, "input": item.record.user_input, "output": item.record.response})
    if not rows["train"] or not rows["validation"]:
        raise BundleRefusal("SPEC_INVALID", "both splits must be non-empty")
    files = {"train.jsonl": _jsonl(rows["train"]), "validation.jsonl": _jsonl(rows["validation"])}
    core: dict[str, Any] = {
        "schema": SCHEMA,
        "kind": KIND,
        **settings,
        "split": {"method": "sha256-content-group", "seed": split.seed, "validation_fraction": split.validation_fraction},
        "inspection": {"private_fields": "PASS", "secrets": "PASS", "scanner": SCANNER_VERSION},
        "counts": {
            "adopted": len(ordered), "not_adopted": not_adopted, "train": len(rows["train"]),
            "validation": len(rows["validation"]), "duplicate_groups": split.duplicate_groups,
        },
        "records": [
            {"episode_id": item.record.episode_id, "context_id": item.record.context_id, "split": item.split,
             "reason": item.reason, "content_sha256": item.content_sha256}
            for item in ordered
        ],
        "files": {
            name: {"sha256": _sha256(data), "bytes": len(data), "records": data.count(b"\n")}
            for name, data in files.items()
        },
    }
    bundle_id = "bundle-" + _sha256(canonical(core))[:32]
    manifest = {**core, "bundle_id": bundle_id}
    manifest["manifest_sha256"] = _sha256(canonical(manifest))
    return TrainingBundle(bundle_id, manifest, files)


# --------------------------------------------------------------------------------------- verification


def _read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise BundleRefusal("BUNDLE_INVALID", f"{path.name} is missing or not a regular file")
    if path.stat().st_size > limit:
        raise BundleRefusal("BUNDLE_INVALID", f"{path.name} is too large")
    return path.read_bytes()


def verify_bundle(directory: Path, *, expected_name: str | None = None) -> dict[str, Any]:
    """Recompute every digest, count and gate of a bundle directory; return its manifest or refuse.

    Checks the directory name, the manifest digest and id, each file's digest / size / record count, that the
    manifest's record table matches the files, that no content group crosses the splits, that there are no extra
    files, and runs the inspection gates again over the rows (defence in depth)."""

    if directory.is_symlink() or not directory.is_dir():
        raise BundleRefusal("BUNDLE_INVALID", "not a bundle directory")
    if sorted(entry.name for entry in directory.iterdir()) != sorted((*FILE_NAMES, MANIFEST_NAME)):
        raise BundleRefusal("BUNDLE_INVALID", "unexpected or missing files")
    try:
        manifest = json.loads(_read(directory / MANIFEST_NAME, MAX_MANIFEST_BYTES))
    except ValueError as error:
        raise BundleRefusal("BUNDLE_INVALID", "manifest is not JSON") from error
    if type(manifest) is not dict or manifest.get("schema") != SCHEMA or manifest.get("kind") != KIND:
        raise BundleRefusal("BUNDLE_INVALID", "manifest schema / kind")
    declared = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if declared != _sha256(canonical(body)):
        raise BundleRefusal("BUNDLE_INVALID", "manifest digest mismatch")
    bundle_id = manifest.get("bundle_id")
    core = {key: value for key, value in body.items() if key != "bundle_id"}
    if bundle_id != "bundle-" + _sha256(canonical(core))[:32] or not isinstance(bundle_id, str) or not _BUNDLE_ID.fullmatch(bundle_id):
        raise BundleRefusal("BUNDLE_INVALID", "bundle id mismatch")
    # the directory is named by the id it holds; a temporary directory is checked against the id it will be renamed to
    if (expected_name if expected_name is not None else directory.name) != bundle_id:
        raise BundleRefusal("BUNDLE_INVALID", "directory name is not the bundle id")
    table = manifest.get("records")
    files = manifest.get("files")
    if type(table) is not list or type(files) is not dict or set(files) != set(FILE_NAMES):
        raise BundleRefusal("BUNDLE_INVALID", "records / files tables")
    seen: dict[str, str] = {}
    groups: dict[str, set[str]] = {name: set() for name in SPLITS}
    by_file = {"train": "train.jsonl", "validation": "validation.jsonl"}
    for split_name, file_name in by_file.items():
        data = _read(directory / file_name, MAX_FILE_BYTES)
        meta = files[file_name]
        if type(meta) is not dict or meta.get("sha256") != _sha256(data) or meta.get("bytes") != len(data) or meta.get("records") != data.count(b"\n"):
            raise BundleRefusal("BUNDLE_INVALID", f"{file_name} does not match the manifest")
        try:
            text_rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
        except ValueError as error:  # not UTF-8 or not JSON
            raise BundleRefusal("BUNDLE_INVALID", f"{file_name} is not valid JSONL") from error
        for row in text_rows:
            if type(row) is not dict or set(row) != {"episode_id", "input", "output"} or not all(type(v) is str for v in row.values()):
                raise BundleRefusal("BUNDLE_INVALID", f"{file_name} has a malformed row")
            candidate = CandidateRecord(row["episode_id"], None, row["input"], row["output"], {})
            try:
                inspect_record(candidate)
            except GovernanceRefusal as refusal:
                raise BundleRefusal("BUNDLE_INVALID", f"{file_name} fails inspection: {refusal.code}") from refusal
            if row["episode_id"] in seen:
                raise BundleRefusal("BUNDLE_INVALID", "an episode appears twice")
            seen[row["episode_id"]] = split_name
            groups[split_name].add(content_digest(candidate))
    if groups["train"] & groups["validation"]:
        raise BundleRefusal("BUNDLE_INVALID", "a content group crosses the splits")
    declared_rows = {entry.get("episode_id"): entry.get("split") for entry in table if type(entry) is dict}
    if declared_rows != seen:
        raise BundleRefusal("BUNDLE_INVALID", "the record table does not match the files")
    counts = manifest.get("counts")
    if type(counts) is not dict or counts.get("adopted") != len(seen) or counts.get("train") != sum(1 for s in seen.values() if s == "train") \
            or counts.get("validation") != sum(1 for s in seen.values() if s == "validation"):
        raise BundleRefusal("BUNDLE_INVALID", "counts do not match the files")
    return manifest  # type: ignore[no-any-return]


# ----------------------------------------------------------------------------------------- writing


def _write_private(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o400)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_bundle(root: Path, bundle: TrainingBundle) -> tuple[Path, bool]:
    """Write ``bundle`` under ``root``; returns ``(directory, created)``.

    An existing bundle with the same id is verified and reused (``created`` False); an existing directory whose
    verified manifest differs refuses.  The write goes to a temporary sibling and is renamed into place."""

    if root.is_symlink():
        raise BundleRefusal("ROOT_INVALID", "the bundle root must not be a symlink")
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    final = root / bundle.bundle_id

    def reuse() -> tuple[Path, bool]:
        if verify_bundle(final) != bundle.manifest:
            raise BundleRefusal("BUNDLE_EXISTS_DIFFERENT", "a bundle with this id exists with another manifest")
        return final, False

    if os.path.lexists(final):
        return reuse()
    temporary = root / f".tmp-{uuid.uuid4().hex}"
    temporary.mkdir(mode=0o700)
    try:
        for name, data in bundle.files.items():
            _write_private(temporary / name, data)
        _write_private(temporary / MANIFEST_NAME, canonical(bundle.manifest) + b"\n")
        _fsync_directory(temporary)
        verify_bundle(temporary, expected_name=bundle.bundle_id)  # a bundle that fails its own checks is never put in place
        try:
            os.rename(temporary, final)
        except OSError:  # another writer finished first (a non-empty directory): reuse theirs if it verifies
            shutil.rmtree(temporary, ignore_errors=True)
            if os.path.lexists(final):
                return reuse()
            raise
        _fsync_directory(root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return final, True


def read_rows(directory: Path, split: str) -> list[dict[str, str]]:
    """The rows of one split of a VERIFIED bundle (verifies first)."""

    if split not in SPLITS:
        raise BundleRefusal("SPEC_INVALID", "split must be train or validation")
    verify_bundle(directory)
    data = (directory / f"{split}.jsonl").read_bytes().decode("utf-8")
    return [json.loads(line) for line in data.splitlines()]


__all__ = [
    "FILE_NAMES", "HYPERPARAMETER_KEYS", "KIND", "MANIFEST_NAME", "SCHEMA", "SPLITS", "BundleRefusal", "BundleSpec",
    "TrainingBundle", "build_bundle", "canonical", "read_rows", "verify_bundle", "write_bundle",
]
