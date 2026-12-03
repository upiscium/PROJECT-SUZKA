"""R22 (#532, unit 22a): where an adapter came from, read back from disk and checked before it is evaluated or promoted.

The lineage is ONE generation: base model (pinned revision) -> adapter, through the Training Job and Bundle that made
it.  ``read_lineage`` re-reads ``provenance.json`` (written by the R21 import), re-checks that the adapter directory is
exactly what it lists (each file's digest and size, nothing else) and that the weights are still a LoRA of the recorded
rank for the language model only.  ``verify_for_promotion`` is what a promotion (R22c) and the serving loader (R22d)
call on a registry entry: the entry must carry its origin, the provenance on disk must be the one the registry
recorded, the adapter must come from a real training backend (a fixture adapter is LoRA-shaped zeros) and its base
model must be the serving model.  Anything else is a closed ``LineageRefusal``; nothing is loaded or written, and no
record text is read.  Multi-generation lineage is deferred (#324)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Final

from suzka.learning.adapter_registry import AdapterEntry, AdapterRegistry
from suzka.learning.safetensors_header import WeightsRefusal, check_lora, read_header
from suzka.learning.training_import import PROVENANCE_NAME, PROVENANCE_SCHEMA
from suzka.learning.training_result import DEFAULT_RANK, hash_file

MAX_PROVENANCE_BYTES: Final = 64 * 1024
MAX_RANK: Final = 256
TRAINED_BACKENDS: Final = frozenset({"qlora"})
WEIGHTS_NAME: Final = "adapter_model.safetensors"
_KEYS: Final = frozenset({
    "schema", "adapter_id", "job_id", "bundle_id", "bundle_manifest_sha256", "base_model", "seed", "hyperparameters",
    "code_version", "backend", "result_sha256", "adapter_files", "steps_done",
})


class LineageRefusal(ValueError):
    """A closed refusal; ``code`` names it and ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class Lineage:
    adapter_id: str
    parent: str | None  # None: the parent is the base model itself (the only generation R22 records)
    base_model_id: str
    base_model_revision: str
    job_id: str
    bundle_id: str
    bundle_manifest_sha256: str
    backend: str
    code_version: str
    seed: int
    steps_done: int
    provenance_sha256: str
    adapter_files: tuple[tuple[str, str, int], ...] = ()  # (name, sha256, bytes) of every file the provenance lists


def _refuse(code: str, detail: str = "") -> LineageRefusal:
    return LineageRefusal(code, detail)


def _read_regular(path: Path, limit: int) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        raise _refuse("PROVENANCE_UNREADABLE", type(error).__name__) from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise _refuse("PROVENANCE_UNREADABLE", "not a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
    finally:
        os.close(descriptor)
    if len(data) > limit:
        raise _refuse("PROVENANCE_INVALID", "too large")
    return data


def read_lineage(adapter_dir: Path) -> Lineage:
    """The lineage recorded in ``adapter_dir/provenance.json``, after the directory has been re-checked against it."""

    if (adapter_dir.is_symlink() or not adapter_dir.is_dir() or not adapter_dir.is_absolute()
            or Path(os.path.realpath(adapter_dir)) != adapter_dir):
        raise _refuse("ADAPTER_DIR_INVALID", "the adapter directory is missing, relative, or reached through a link")
    raw = _read_regular(adapter_dir / PROVENANCE_NAME, MAX_PROVENANCE_BYTES)
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise _refuse("PROVENANCE_INVALID", "not JSON") from error
    if type(data) is not dict or set(data) != _KEYS or data["schema"] != PROVENANCE_SCHEMA or type(data["schema"]) is not int:
        raise _refuse("PROVENANCE_INVALID", "unexpected shape")
    base = data["base_model"]
    listed = data["adapter_files"]
    params = data["hyperparameters"]
    strings = ("adapter_id", "job_id", "bundle_id", "bundle_manifest_sha256", "code_version", "backend", "result_sha256")
    if (not all(type(data[key]) is str and data[key] for key in strings)
            or type(base) is not dict or type(base.get("id")) is not str or type(base.get("revision")) is not str
            or not base["id"] or not base["revision"]
            or type(listed) is not dict or WEIGHTS_NAME not in listed or type(params) is not dict
            or type(data["seed"]) is not int or type(data["steps_done"]) is not int):
        raise _refuse("PROVENANCE_INVALID", "unexpected field")
    names = {entry.name for entry in adapter_dir.iterdir()}
    if names != {*listed, PROVENANCE_NAME}:
        raise _refuse("ADAPTER_FILES_CHANGED", "the directory holds other files than its provenance lists")
    for name, meta in listed.items():
        if (type(name) is not str or not name or "/" in name or name in (".", "..", PROVENANCE_NAME)
                or type(meta) is not dict or set(meta) != {"sha256", "bytes"} or type(meta["bytes"]) is not int
                or type(meta["sha256"]) is not str):
            raise _refuse("PROVENANCE_INVALID", "unexpected file entry")
        path = adapter_dir / name
        try:
            actual = hash_file(path) if not path.is_symlink() else None
        except OSError as error:
            raise _refuse("ADAPTER_FILES_CHANGED", f"{name} cannot be read") from error
        if actual != (meta["sha256"], meta["bytes"]):
            raise _refuse("ADAPTER_FILES_CHANGED", f"{name} differs from its provenance")
    rank = params.get("r", DEFAULT_RANK)
    if type(rank) is not int or not 1 <= rank <= MAX_RANK:
        raise _refuse("PROVENANCE_INVALID", "unexpected rank")
    try:
        check_lora(read_header(adapter_dir / WEIGHTS_NAME), rank)
        weights = listed[WEIGHTS_NAME]
        if hash_file(adapter_dir / WEIGHTS_NAME) != (weights["sha256"], weights["bytes"]):  # the file checked is the file hashed
            raise _refuse("ADAPTER_FILES_CHANGED", f"{WEIGHTS_NAME} changed while it was checked")
    except WeightsRefusal as refusal:
        raise _refuse("WEIGHTS_INVALID", refusal.code) from refusal
    except OSError as error:
        raise _refuse("ADAPTER_FILES_CHANGED", f"{WEIGHTS_NAME} cannot be read") from error
    return Lineage(
        adapter_id=data["adapter_id"], parent=None, base_model_id=base["id"], base_model_revision=base["revision"],
        job_id=data["job_id"], bundle_id=data["bundle_id"], bundle_manifest_sha256=data["bundle_manifest_sha256"],
        backend=data["backend"], code_version=data["code_version"], seed=data["seed"], steps_done=data["steps_done"],
        provenance_sha256=hashlib.sha256(raw).hexdigest(),
        adapter_files=tuple((name, meta["sha256"], meta["bytes"]) for name, meta in sorted(listed.items())),
    )


def verify_for_promotion(entry: AdapterEntry, *, serving_model_id: str, serving_revision: str) -> Lineage:
    """The lineage of a registry entry, only if it may be evaluated, approved or loaded.

    Refuses (``LineageRefusal``): an entry with no recorded origin (``LINEAGE_MISSING``), a provenance that is not the
    one the registry recorded (``PROVENANCE_CHANGED``), an adapter of another id / job / bundle than the entry says
    (``LINEAGE_MISMATCH``), a backend that did not train (``NOT_TRAINED``: fixture), and a base model other than the
    serving model or another revision (``BASE_MODEL_MISMATCH``: the revision is required, never skipped).

    This is a check at one moment: a loader (22d) must verify again, hashing the weights from the descriptor it then
    loads, because the directory can change after this returns."""

    if entry.provenance_sha256 is None or entry.job_id is None or entry.bundle_id is None:
        raise _refuse("LINEAGE_MISSING", "the registry entry records no origin")
    lineage = read_lineage(Path(entry.path))
    if lineage.provenance_sha256 != entry.provenance_sha256:
        raise _refuse("PROVENANCE_CHANGED", "provenance.json is not the one the registry recorded")
    if (lineage.adapter_id, lineage.job_id, lineage.bundle_id, lineage.bundle_manifest_sha256) != (
            entry.adapter_id, entry.job_id, entry.bundle_id, entry.dataset_hash):
        raise _refuse("LINEAGE_MISMATCH", "the provenance names another adapter, job or bundle")
    if lineage.backend not in TRAINED_BACKENDS:
        raise _refuse("NOT_TRAINED", f"backend {lineage.backend} did not train this adapter")
    if lineage.base_model_id != entry.base_model or lineage.base_model_id != serving_model_id:
        raise _refuse("BASE_MODEL_MISMATCH", "the adapter was not trained on the serving model")
    if lineage.base_model_revision != serving_revision:
        raise _refuse("BASE_MODEL_MISMATCH", "the adapter was trained on another revision of the base model")
    return lineage


def attach_lineage_from_disk(registry: AdapterRegistry, adapter_id: str) -> AdapterEntry:
    """Record the origin of a pre-R22 CANDIDATE from the provenance on disk (checked first, and it must name this adapter
    and the dataset hash the entry already holds).  The provenance is as trustworthy as whoever can write the adapters
    directory (the same user who can edit the registry): this closes accidents and mix-ups, not a hostile owner."""

    entry = registry.lookup(adapter_id)
    if entry is None:
        raise _refuse("UNKNOWN_ADAPTER", "no such adapter")
    lineage = read_lineage(Path(entry.path))
    if lineage.adapter_id != entry.adapter_id or lineage.bundle_manifest_sha256 != entry.dataset_hash:
        raise _refuse("LINEAGE_MISMATCH", "the provenance names another adapter or dataset")
    try:
        return registry.attach_lineage(adapter_id, provenance_sha256=lineage.provenance_sha256, job_id=lineage.job_id, bundle_id=lineage.bundle_id)
    except ValueError as error:
        raise _refuse("LINEAGE_NOT_ATTACHED", str(error)[:120]) from error


__all__ = ["Lineage", "LineageRefusal", "attach_lineage_from_disk", "read_lineage", "verify_for_promotion"]
