"""R21 (#525, unit 21c-1): the Training Job's result file and its validation.

A training worker (``qlora_worker``) writes ``result.json`` as its LAST act; the job runner records the file's
digest and a job completes only with it.  This module owns the schema and the checks, so the worker that writes it
and the importer (21c-2) that trusts it use the same rules:

* the result names the job and the bundle it ran, and the base model / revision / hyperparameters of the bundle's
  manifest: a result for another bundle, another base or another setting is refused;
* the bounded job ran all its steps (``steps_done == max_steps``) and every reported number is finite;
* the adapter directory holds exactly the files the result lists, each with the stated size and digest, no links,
  no extras, the PEFT files present, ``adapter_config.json`` a LoRA config for this base and this rank;
* a ``fixture`` result (a worker that trained nothing) is accepted only when the caller says so: a mocked job can
  never be mistaken for a real one (#323: "a mocked GPU job is not equivalent").

A limit that is by design: a FORGERY that is consistent (digests and config rewritten together) is not caught here;
this module checks that the result, the adapter and the bundle agree, not who wrote them.  The importer (21c-2) adds
the check of the weights file itself (the safetensors header: tensor names and shapes).

Pure code plus reads of the result and adapter files.  No model, no GPU, no record text.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Final

SCHEMA: Final = 1
BACKENDS: Final = ("qlora", "fixture")
MAX_RESULT_BYTES: Final = 64 * 1024
MAX_ADAPTER_BYTES: Final = 2 * 1024 * 1024 * 1024
MAX_ADAPTER_FILES: Final = 16
DEFAULT_RANK: Final = 16  # the worker's rank when the bundle's hyperparameters do not name one
REQUIRED_FILES: Final = ("adapter_config.json", "adapter_model.safetensors")
_FILE_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_KEYS: Final = frozenset({
    "schema", "backend", "job_id", "bundle_id", "base_model", "seed", "hyperparameters", "steps_done", "losses",
    "validation", "resources", "adapter",
})


class ResultRefusal(ValueError):
    """A closed refusal; ``code`` names it and ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class TrainingResult:
    backend: str
    job_id: str
    bundle_id: str
    steps_done: int
    first_loss: float
    last_loss: float
    validation_before: float | None
    validation_after: float | None
    adapter_files: Mapping[str, tuple[str, int]]  # name -> (sha256, bytes)
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    seconds: float
    sha256: str  # of result.json itself


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def hash_file(path: Path) -> tuple[str, int]:
    """(sha256, size) of a regular file, opened without following links.  A FIFO or device is refused (``OSError``),
    never waited on."""

    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        hasher = hashlib.sha256()
        size = 0
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
                size += len(chunk)
        return hasher.hexdigest(), size
    finally:
        os.close(descriptor)


def describe_adapter(adapter_dir: Path) -> dict[str, dict[str, Any]]:
    """The ``adapter.files`` table of a directory a worker just wrote: name -> {sha256, bytes}."""

    files: dict[str, dict[str, Any]] = {}
    for entry in sorted(adapter_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            raise ResultRefusal("ADAPTER_INVALID", f"{entry.name} is not a regular file")
        digest, size = hash_file(entry)
        files[entry.name] = {"sha256": digest, "bytes": size}
    return files


def _finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ResultRefusal("RESULT_INVALID", f"{what} must be a finite number")
    return float(value)


def _optional_count(value: object, what: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ResultRefusal("RESULT_INVALID", f"{what} must be a non-negative int or null")
    return value


def validate_result(
    result_path: Path, adapter_dir: Path, *, job_id: str, bundle_manifest: Mapping[str, Any], allow_fixture: bool = False,
) -> TrainingResult:
    """Check a finished job's ``result.json`` against its adapter directory and the bundle it ran.

    ``bundle_manifest`` is the VERIFIED manifest of the bundle the job was requested for.  Returns the result
    or refuses; nothing is written."""

    if result_path.is_symlink() or not result_path.is_file() or result_path.stat().st_size > MAX_RESULT_BYTES:
        raise ResultRefusal("RESULT_INVALID", "result.json is missing, not a regular file or too large")
    raw = result_path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise ResultRefusal("RESULT_INVALID", "result.json is not JSON") from error
    if type(data) is not dict or set(data) != _KEYS or data["schema"] != SCHEMA or type(data["schema"]) is not int:
        raise ResultRefusal("RESULT_INVALID", "schema or keys")
    if data["backend"] not in BACKENDS:
        raise ResultRefusal("RESULT_INVALID", "unknown backend")
    if data["backend"] == "fixture" and not allow_fixture:
        raise ResultRefusal("FIXTURE_REFUSED", "a fixture result trained nothing and is not accepted as a real one")
    if data["job_id"] != job_id or data["bundle_id"] != bundle_manifest.get("bundle_id"):
        raise ResultRefusal("RESULT_MISMATCH", "the result is for another job or another bundle")
    if data["base_model"] != bundle_manifest.get("base_model") or data["seed"] != bundle_manifest.get("seed") \
            or data["hyperparameters"] != bundle_manifest.get("hyperparameters"):
        raise ResultRefusal("RESULT_MISMATCH", "base model, seed or hyperparameters differ from the bundle's manifest")
    parameters = bundle_manifest["hyperparameters"]
    steps = data["steps_done"]
    if type(steps) is not int or steps != parameters["max_steps"]:
        raise ResultRefusal("RESULT_INVALID", "the bounded job did not run all its steps")
    losses, validation, resources = data["losses"], data["validation"], data["resources"]
    if type(losses) is not dict or set(losses) != {"first", "last"} or type(validation) is not dict \
            or set(validation) != {"before", "after", "rows"} or type(resources) is not dict \
            or set(resources) != {"peak_allocated_bytes", "peak_reserved_bytes", "seconds"}:
        raise ResultRefusal("RESULT_INVALID", "losses / validation / resources tables")
    first, last = _finite(losses["first"], "first loss"), _finite(losses["last"], "last loss")
    before = None if validation["before"] is None else _finite(validation["before"], "validation before")
    after = None if validation["after"] is None else _finite(validation["after"], "validation after")
    if type(validation["rows"]) is not int or validation["rows"] != bundle_manifest["counts"]["validation"]:
        raise ResultRefusal("RESULT_MISMATCH", "the validation row count differs from the bundle's")
    if validation["rows"] > 0 and (validation["before"] is None or validation["after"] is None):
        raise ResultRefusal("RESULT_INVALID", "validation losses are missing although the bundle has validation rows")
    if data["backend"] == "qlora" and (resources["peak_allocated_bytes"] is None or resources["peak_reserved_bytes"] is None):
        raise ResultRefusal("RESULT_INVALID", "a real run must report its peak VRAM (the measurement 21d exists to take)")
    seconds = _finite(resources["seconds"], "seconds")
    if seconds < 0:
        raise ResultRefusal("RESULT_INVALID", "seconds is negative")
    adapter = data["adapter"]
    if type(adapter) is not dict or set(adapter) != {"files", "total_bytes"} or type(adapter["files"]) is not dict:
        raise ResultRefusal("RESULT_INVALID", "adapter table")
    files = _check_adapter(adapter_dir, adapter["files"], adapter["total_bytes"], bundle_manifest)
    return TrainingResult(
        data["backend"], job_id, data["bundle_id"], steps, first, last, before, after, files,
        _optional_count(resources["peak_allocated_bytes"], "peak_allocated_bytes"),
        _optional_count(resources["peak_reserved_bytes"], "peak_reserved_bytes"), seconds, hashlib.sha256(raw).hexdigest(),
    )


def _check_adapter(
    adapter_dir: Path, listed: Mapping[str, Any], total: object, bundle_manifest: Mapping[str, Any]
) -> dict[str, tuple[str, int]]:
    if adapter_dir.is_symlink() or not adapter_dir.is_dir():
        raise ResultRefusal("ADAPTER_INVALID", "the adapter directory is missing or a link")
    if not listed or len(listed) > MAX_ADAPTER_FILES or any(type(name) is not str or not _FILE_NAME.fullmatch(name) for name in listed):
        raise ResultRefusal("ADAPTER_INVALID", "the file table is empty, too large or has a malformed name")
    if sorted(entry.name for entry in adapter_dir.iterdir()) != sorted(listed):
        raise ResultRefusal("ADAPTER_INVALID", "the directory does not hold exactly the listed files")
    missing = [name for name in REQUIRED_FILES if name not in listed]
    if missing:
        raise ResultRefusal("ADAPTER_INVALID", "missing PEFT files: " + ",".join(missing))
    checked: dict[str, tuple[str, int]] = {}
    size_sum = 0
    for name, meta in listed.items():
        if type(meta) is not dict or set(meta) != {"sha256", "bytes"} or not _SHA256.fullmatch(str(meta["sha256"])) \
                or type(meta["bytes"]) is not int or meta["bytes"] < 0:
            raise ResultRefusal("ADAPTER_INVALID", f"{name}: file entry")
        path = adapter_dir / name
        if path.is_symlink() or not path.is_file():
            raise ResultRefusal("ADAPTER_INVALID", f"{name} is not a regular file")
        if path.stat().st_size > MAX_ADAPTER_BYTES:  # before hashing a huge file
            raise ResultRefusal("ADAPTER_INVALID", f"{name} is above the size limit")
        digest, size = hash_file(path)
        if digest != meta["sha256"] or size != meta["bytes"]:
            raise ResultRefusal("ADAPTER_INVALID", f"{name} does not match the result")
        checked[name] = (digest, size)
        size_sum += size
    if total != size_sum or size_sum > MAX_ADAPTER_BYTES or size_sum == 0:
        raise ResultRefusal("ADAPTER_INVALID", "the total size is wrong, zero or above the limit")
    try:
        config = json.loads((adapter_dir / "adapter_config.json").read_bytes())
    except ValueError as error:
        raise ResultRefusal("ADAPTER_INVALID", "adapter_config.json is not JSON") from error
    if type(config) is not dict or str(config.get("peft_type", "")).upper() != "LORA":
        raise ResultRefusal("ADAPTER_INVALID", "adapter_config.json is not a LoRA config")
    if config.get("base_model_name_or_path") != bundle_manifest["base_model"]["id"]:
        raise ResultRefusal("RESULT_MISMATCH", "the adapter was trained on another base model")
    if config.get("r") != bundle_manifest["hyperparameters"].get("r", DEFAULT_RANK):  # the worker trains with 16 when r is absent
        raise ResultRefusal("RESULT_MISMATCH", "the adapter's LoRA rank differs from the bundle's")
    return checked


__all__ = [
    "BACKENDS", "REQUIRED_FILES", "SCHEMA", "ResultRefusal", "TrainingResult", "canonical", "describe_adapter",
    "hash_file", "validate_result",
]
