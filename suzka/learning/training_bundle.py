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

The manifest holds the Human's adoption reasons and the context ids next to the content digests: it is private
like the files.  A Training Job record (21b), a status API or any display must carry the ``bundle_id`` and the
counts, never the manifest itself.  Read rows only through ``read_rows`` (it splits on ``\\n`` only and verifies
first).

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
import stat
import uuid
from typing import Any, Final

from suzka.learning.training_governance import (
    SCANNER_VERSION,
    CandidateRecord,
    GovernanceRefusal,
    SplitResult,
    check_identifier,
    content_digest,
    inspect_record,
    validate_reason,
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


_LINE_BREAKS: Final = {"\u2028": "\\u2028", "\u2029": "\\u2029", "\u0085": "\\u0085"}


def canonical(value: Any) -> bytes:
    """Canonical JSON: sorted keys, no spaces, UTF-8, no NaN / Infinity.

    U+2028, U+2029 and U+0085 are written as JSON escapes: they only occur inside strings, and a reader that splits
    rows with ``str.splitlines`` (which treats them as line breaks) still sees one row per record."""

    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    for character, escape in _LINE_BREAKS.items():
        text = text.replace(character, escape)
    return text.encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_spec(spec: BundleSpec) -> dict[str, Any]:
    if type(spec.base_model_id) is not str or not _MODEL_ID.fullmatch(spec.base_model_id):
        raise BundleRefusal("SPEC_INVALID", "base_model_id must look like org/name")
    if type(spec.base_model_revision) is not str or not _REVISION.fullmatch(spec.base_model_revision):
        raise BundleRefusal("SPEC_INVALID", "base_model_revision must be a pinned 40-hex revision")
    tokenizer_id = spec.tokenizer_id if spec.tokenizer_id is not None else spec.base_model_id
    tokenizer_revision = spec.tokenizer_revision if spec.tokenizer_revision is not None else spec.base_model_revision
    if (type(tokenizer_id) is not str or type(tokenizer_revision) is not str
            or not _MODEL_ID.fullmatch(tokenizer_id) or not _REVISION.fullmatch(tokenizer_revision)):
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
    seen_ids: set[str] = set()
    for item in split.records:  # the gates run at build time too: a bundle never holds a record that fails them
        inspect_record(item.record)
        validate_reason(item.reason)
        if item.split not in SPLITS or item.content_sha256 != content_digest(item.record):
            raise BundleRefusal("SPEC_INVALID", "a split record has an unknown split or a stale content digest")
        if item.record.episode_id in seen_ids:
            raise BundleRefusal("SPEC_INVALID", "an episode appears twice")
        seen_ids.add(item.record.episode_id)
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


_MANIFEST_KEYS: Final = frozenset({
    "schema", "kind", "base_model", "tokenizer", "seed", "hyperparameters", "code_version", "split", "inspection",
    "counts", "records", "files", "bundle_id", "manifest_sha256",
})
_RECORD_KEYS: Final = frozenset({"episode_id", "context_id", "split", "reason", "content_sha256"})
_COUNT_KEYS: Final = frozenset({"adopted", "not_adopted", "train", "validation", "duplicate_groups"})
_FILE_KEYS: Final = frozenset({"sha256", "bytes", "records"})
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_INSPECTION: Final = {"private_fields": "PASS", "secrets": "PASS", "scanner": SCANNER_VERSION}


def _refuse(detail: str) -> BundleRefusal:
    return BundleRefusal("BUNDLE_INVALID", detail)


def _no_constant(_name: str) -> Any:
    raise ValueError("NaN / Infinity is not JSON")


def _lines(data: bytes) -> list[str]:
    """The rows of a JSONL file, split on ``\\n`` ONLY (``str.splitlines`` would also split on U+2028 and friends)."""

    text = data.decode("utf-8")
    if not text:
        return []
    if not text.endswith("\n"):
        raise ValueError("the last row has no newline")
    return text[:-1].split("\n")


def _is_int(value: object) -> bool:
    return type(value) is int


def _check_manifest_shape(manifest: dict[str, Any]) -> None:
    """Re-check everything a re-signed manifest could still get wrong (a digest is integrity, not authority)."""

    if set(manifest) != _MANIFEST_KEYS:
        raise _refuse("unexpected manifest keys")
    base, tokenizer = manifest["base_model"], manifest["tokenizer"]
    if type(base) is not dict or type(tokenizer) is not dict or set(base) != {"id", "revision"} or set(tokenizer) != {"id", "revision"}:
        raise _refuse("model / tokenizer table")
    parameters = manifest["hyperparameters"]
    if type(parameters) is not dict:
        raise _refuse("hyperparameters")
    try:
        settings = _check_spec(BundleSpec(
            base["id"], base["revision"], manifest["seed"], parameters, manifest["code_version"], tokenizer["id"], tokenizer["revision"],
        ))
    except BundleRefusal as refusal:
        raise _refuse(f"settings: {refusal.detail}") from refusal
    if {key: manifest[key] for key in settings} != settings:
        raise _refuse("settings are not in canonical form")
    split = manifest["split"]
    if (type(split) is not dict or set(split) != {"method", "seed", "validation_fraction"} or split["method"] != "sha256-content-group"
            or not _is_int(split["seed"]) or type(split["validation_fraction"]) is not float or not 0.0 < split["validation_fraction"] < 1.0):
        raise _refuse("split table")
    if manifest["inspection"] != _INSPECTION:
        raise _refuse("inspection table")


def verify_bundle(directory: Path, *, expected_name: str | None = None) -> dict[str, Any]:
    """Recompute every digest, count and gate of a bundle directory; return its manifest or refuse.

    Checks the directory name, the manifest digest and id, the manifest's own shape and settings (so a re-signed
    manifest cannot weaken them), each file's digest / size / record count, that the manifest's record table
    (ids, splits, content digests, reasons, contexts) matches the files, that no content group crosses the
    splits, that there are no extra files, and runs the inspection gates again over the rows (defence in depth).
    Every failure is a ``BundleRefusal``."""

    try:
        return _verify(directory, expected_name)
    except BundleRefusal:
        raise
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError, OSError) as error:  # a malformed bundle: closed
        raise _refuse(f"unreadable: {type(error).__name__}") from error


def _verify(directory: Path, expected_name: str | None) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise _refuse("not a bundle directory")
    if sorted(entry.name for entry in directory.iterdir()) != sorted((*FILE_NAMES, MANIFEST_NAME)):
        raise _refuse("unexpected or missing files")
    manifest = json.loads(_read(directory / MANIFEST_NAME, MAX_MANIFEST_BYTES), parse_constant=_no_constant)
    if type(manifest) is not dict or manifest.get("schema") != SCHEMA or manifest.get("kind") != KIND:
        raise _refuse("manifest schema / kind")
    _check_manifest_shape(manifest)
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest["manifest_sha256"] != _sha256(canonical(body)):
        raise _refuse("manifest digest mismatch")
    bundle_id = manifest["bundle_id"]
    core = {key: value for key, value in body.items() if key != "bundle_id"}
    if not isinstance(bundle_id, str) or not _BUNDLE_ID.fullmatch(bundle_id) or bundle_id != "bundle-" + _sha256(canonical(core))[:32]:
        raise _refuse("bundle id mismatch")
    # the directory is named by the id it holds; a temporary directory is checked against the id it will be renamed to
    if (expected_name if expected_name is not None else directory.name) != bundle_id:
        raise _refuse("directory name is not the bundle id")
    table, files = manifest["records"], manifest["files"]
    if type(table) is not list or type(files) is not dict or set(files) != set(FILE_NAMES):
        raise _refuse("records / files tables")
    row_split: dict[str, str] = {}
    row_digest: dict[str, str] = {}
    groups: dict[str, set[str]] = {name: set() for name in SPLITS}
    for split_name, file_name in {"train": "train.jsonl", "validation": "validation.jsonl"}.items():
        data = _read(directory / file_name, MAX_FILE_BYTES)
        meta = files[file_name]
        rows = _lines(data)
        if (type(meta) is not dict or set(meta) != _FILE_KEYS or meta["sha256"] != _sha256(data) or meta["bytes"] != len(data)
                or meta["records"] != len(rows)):
            raise _refuse(f"{file_name} does not match the manifest")
        for line in rows:
            row = json.loads(line, parse_constant=_no_constant)
            if type(row) is not dict or set(row) != {"episode_id", "input", "output"} or not all(type(v) is str for v in row.values()):
                raise _refuse(f"{file_name} has a malformed row")
            candidate = CandidateRecord(row["episode_id"], None, row["input"], row["output"], {})
            try:
                inspect_record(candidate)
            except GovernanceRefusal as refusal:
                raise _refuse(f"{file_name} fails inspection: {refusal.code}") from refusal
            if row["episode_id"] in row_split:
                raise _refuse("an episode appears twice")
            row_split[row["episode_id"]] = split_name
            row_digest[row["episode_id"]] = content_digest(candidate)
            groups[split_name].add(row_digest[row["episode_id"]])
    if groups["train"] & groups["validation"]:
        raise _refuse("a content group crosses the splits")
    if len(table) != len(row_split) or [entry.get("episode_id") if type(entry) is dict else None for entry in table] != sorted(row_split):
        raise _refuse("the record table does not list the files' episodes, once each, in order")
    for entry in table:
        if (set(entry) != _RECORD_KEYS or entry["split"] != row_split[entry["episode_id"]]
                or entry["content_sha256"] != row_digest[entry["episode_id"]] or not _SHA256.fullmatch(entry["content_sha256"])):
            raise _refuse("a record table entry does not match its row")
        if entry["context_id"] is not None:
            try:
                check_identifier(entry["context_id"], "context id", "RECORD_INVALID")
            except GovernanceRefusal as refusal:
                raise _refuse("a context id is malformed") from refusal
        try:
            validate_reason(entry["reason"])
        except GovernanceRefusal as refusal:
            raise _refuse("a reason is malformed or looks like a credential") from refusal
    counts = manifest["counts"]
    trains = sum(1 for name in row_split.values() if name == "train")
    if (type(counts) is not dict or set(counts) != _COUNT_KEYS or not all(_is_int(counts[key]) and counts[key] >= 0 for key in _COUNT_KEYS)
            or counts["adopted"] != len(row_split) or counts["train"] != trains or counts["validation"] != len(row_split) - trains
            or counts["duplicate_groups"] != len(row_split) - len(set(row_digest.values()))):
        raise _refuse("counts do not match the files")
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

    if not _BUNDLE_ID.fullmatch(bundle.bundle_id) or set(bundle.files) != set(FILE_NAMES) or not all(
        type(data) is bytes for data in bundle.files.values()
    ):
        raise BundleRefusal("SPEC_INVALID", "a bundle has exactly the id form and the two data files")
    if root.is_symlink():
        raise BundleRefusal("ROOT_INVALID", "the bundle root must not be a symlink")
    existed = root.exists()
    if existed and not root.is_dir():
        raise BundleRefusal("ROOT_INVALID", "the bundle root exists and is not a directory")
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if existed and stat.S_IMODE(root.stat().st_mode) & 0o077:
        # never chmod a directory that is not ours: refuse one that others could read
        raise BundleRefusal("ROOT_INVALID", "the bundle root must be a directory that only its owner can access (0700)")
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
    return [json.loads(line) for line in _lines((directory / f"{split}.jsonl").read_bytes())]


__all__ = [
    "FILE_NAMES", "HYPERPARAMETER_KEYS", "KIND", "MANIFEST_NAME", "SCHEMA", "SPLITS", "BundleRefusal", "BundleSpec",
    "TrainingBundle", "build_bundle", "canonical", "read_rows", "verify_bundle", "write_bundle",
]
