"""R21 (#525, unit 21c-2): import a COMPLETED Training Job's adapter as a registry CANDIDATE, with its provenance.

``import_job`` is the only path from a job's directory into the adapter registry.  It never activates, evaluates or
approves anything (R22): the registry entry is a ``candidate``.  In order, it checks

1. the job is COMPLETED.  An import already RECORDED is answered first, from what is on disk (the adapter directory is
   what its provenance lists, the provenance is the recorded one, the registry entry points at it), without the job
   directory or the bundle: the call is IDEMPOTENT, still works after those were cleaned up, and refuses
   (``IMPORT_RECORD_INCONSISTENT``) rather than re-import if something changed;
2. the bundle it ran still verifies;
3. ``validate_result`` (job, bundle, base, seed, settings, all steps, finite numbers, exact adapter files, a LoRA
   config for this base and rank; a fixture result only with ``allow_fixture``), and ``result.json`` is byte-for-byte
   the file the runner recorded;
4. the WEIGHTS file's safetensors header (a well-formed file, LoRA tensors of this rank, language model only), without
   loading a tensor: once early on the source, and again, authoritatively, on the COPY after its digest is confirmed.

Then it copies the adapter files (regular files only) into ``<adapters_root>/adapter-<job>/`` through a temporary
sibling, adds ``provenance.json`` (adapter, job, bundle id and manifest digest, base model, seed, settings, result
digest: what makes the adapter attributable), re-checks every digest, renames the directory into place, registers the
candidate, and records ``job -> adapter`` in the job store.  The adapter id is derived from the job id, so a crash at
any step is completed by running the import again.  A directory or registry entry that exists with other content is a
refusal, never overwritten.

``README.md`` (PEFT writes one) and other extra files are carried along as long as the result lists them.
No model, no GPU, no record text.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time
from typing import Any, Final, Protocol
import uuid

from suzka.learning.safetensors_header import WeightsRefusal, check_lora, read_header
from suzka.learning.training_bundle import BundleRefusal, canonical, verify_bundle
from suzka.learning.training_job_store import JobRefusal, JobState, JobStore
from suzka.learning.training_result import DEFAULT_RANK, ResultRefusal, TrainingResult, hash_file, validate_result

PROVENANCE_NAME: Final = "provenance.json"
PROVENANCE_SCHEMA: Final = 1
NOTES_MAX: Final = 400


class ImportRefusal(ValueError):
    """A closed refusal; ``code`` names it and ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class RegistryPort(Protocol):
    """The part of ``AdapterRegistry`` the import uses (kept narrow so the registry's state machine stays R22's)."""

    def lookup(self, adapter_id: str) -> Any: ...

    def register_candidate(
        self, *, adapter_id: str, adapter_path: str | Path, dataset_path: str | Path, dataset_hash: str,
        base_model: str | None = None, notes: str = "", provenance_sha256: str | None = None, job_id: str | None = None,
        bundle_id: str | None = None,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class ImportedAdapter:
    adapter_id: str
    adapter_dir: Path
    job_id: str
    bundle_id: str
    provenance_sha256: str
    created: bool  # False when the import had already been done


def adapter_id_for(job_id: str) -> str:
    return "adapter-" + job_id.removeprefix("job-")


def _provenance(job_id: str, adapter_id: str, manifest: Mapping[str, Any], result: TrainingResult) -> dict[str, Any]:
    return {
        "schema": PROVENANCE_SCHEMA, "adapter_id": adapter_id, "job_id": job_id, "bundle_id": manifest["bundle_id"],
        "bundle_manifest_sha256": manifest["manifest_sha256"], "base_model": manifest["base_model"], "seed": manifest["seed"],
        "hyperparameters": manifest["hyperparameters"], "code_version": manifest["code_version"], "backend": result.backend,
        "result_sha256": result.sha256, "adapter_files": {name: {"sha256": digest, "bytes": size} for name, (digest, size) in sorted(result.adapter_files.items())},
        "steps_done": result.steps_done,
    }


def import_job(
    store: JobStore, jobs_root: Path, bundle_root: Path, registry: RegistryPort, adapters_root: Path, job_id: str,
    *, allow_fixture: bool = False,
) -> ImportedAdapter:
    """Import a COMPLETED job as a registry candidate (see the module docstring).

    ``allow_fixture`` is for tests and for checking the plumbing against a THROWAWAY registry.  A fixture adapter is
    LoRA-shaped zeros: it gets ``candidate`` like any other entry, marked only in its notes and its provenance, so a
    production tool (the 21c-3 CLI) must not expose the flag, and R22 must read ``provenance.json``'s ``backend``
    before it loads or promotes an adapter."""

    job = store.get(job_id)
    if job.state is not JobState.COMPLETED or job.result_sha256 is None:
        raise ImportRefusal("JOB_NOT_COMPLETED", f"the job is {job.state.value}")
    adapter_id = adapter_id_for(job_id)
    adapters_root = adapters_root.absolute()  # the registry stores this path: never a path relative to some cwd
    final = adapters_root / adapter_id
    job_dir = jobs_root / job_id
    if adapters_root.is_symlink():
        raise ImportRefusal("ROOT_INVALID", "the adapters root must not be a link")
    adapters_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    status = os.stat(adapters_root)
    if not stat.S_ISDIR(status.st_mode) or status.st_mode & 0o077 or status.st_uid != os.getuid():
        raise ImportRefusal("ROOT_INVALID", "the adapters root must be a directory of this user that only they can access (0700)")
    with _lock(adapters_root):  # one import at a time: the registry file is read-modify-written
        recorded = store.get_import(job_id)
        if recorded is not None:  # done before: answered from what is on disk, with no need for the job directory or the bundle
            return _already_imported(registry, final, adapter_id, job_id, recorded)
        try:
            manifest = verify_bundle(bundle_root / job.bundle_id)
        except BundleRefusal as refusal:
            raise ImportRefusal("BUNDLE_INVALID", refusal.detail) from refusal
        try:
            result = validate_result(job_dir / "result.json", job_dir / "adapter", job_id=job_id, bundle_manifest=manifest, allow_fixture=allow_fixture)
        except ResultRefusal as refusal:
            raise ImportRefusal(refusal.code, refusal.detail) from refusal
        if result.sha256 != job.result_sha256:
            raise ImportRefusal("RESULT_CHANGED", "result.json is not the file the runner recorded")
        rank = int(manifest["hyperparameters"].get("r", DEFAULT_RANK))
        _check_weights(job_dir / "adapter" / "adapter_model.safetensors", rank)  # an early refusal, before any copying
        provenance = canonical(_provenance(job_id, adapter_id, manifest, result)) + b"\n"
        provenance_sha = hashlib.sha256(provenance).hexdigest()
        created = False
        if os.path.lexists(final):
            _check_existing(final, result, provenance)  # a crash left it: complete the import, never overwrite
        else:
            for stale in adapters_root.glob(f".tmp-{adapter_id}-*"):  # a crashed earlier import (any pid): the lock makes this safe
                shutil.rmtree(stale, ignore_errors=True)
            _copy_into_place(job_dir / "adapter", final, adapters_root, result, provenance, rank)
            created = True
        existing = registry.lookup(adapter_id)
        if existing is None:
            try:
                registry.register_candidate(
                    adapter_id=adapter_id, adapter_path=final, dataset_path=bundle_root / job.bundle_id / "train.jsonl",
                    dataset_hash=str(manifest["manifest_sha256"]), base_model=str(manifest["base_model"]["id"]),
                    notes=f"r21 job={job_id} bundle={manifest['bundle_id']} backend={result.backend}"[:NOTES_MAX],
                    provenance_sha256=provenance_sha, job_id=job_id, bundle_id=str(manifest["bundle_id"]),
                )
            except ValueError as error:  # registered by someone else between the lookup and now
                raise ImportRefusal("REGISTRY_CONFLICT", "the adapter id was registered meanwhile") from error
        elif str(getattr(existing, "path", "")) != str(final) or str(getattr(existing, "dataset_hash", "")) != str(manifest["manifest_sha256"]):
            raise ImportRefusal("REGISTRY_CONFLICT", "the registry has this adapter id with other content")
        try:
            store.record_import(job_id, adapter_id, provenance_sha)
        except JobRefusal as refusal:
            raise ImportRefusal(refusal.code, refusal.detail) from refusal
    return ImportedAdapter(adapter_id, final, job_id, str(manifest["bundle_id"]), provenance_sha, created)


def _check_weights(path: Path, rank: int) -> None:
    try:
        check_lora(read_header(path), rank)
    except WeightsRefusal as refusal:
        raise ImportRefusal(refusal.code, refusal.detail) from refusal


def _already_imported(registry: RegistryPort, final: Path, adapter_id: str, job_id: str, recorded: tuple[str, str]) -> ImportedAdapter:
    """The answer for a job whose import is recorded: the adapter directory is what its provenance says (the files
    it lists, and only those, with their digests), the provenance is the recorded one, and the registry entry points
    at it.  Anything else is a refusal, not a silent re-import."""

    recorded_adapter, recorded_sha = recorded
    provenance_path = final / PROVENANCE_NAME
    try:
        if recorded_adapter != adapter_id or final.is_symlink() or provenance_path.is_symlink():
            raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", "the recorded adapter is not this job's")
        provenance_bytes = provenance_path.read_bytes()
        if hashlib.sha256(provenance_bytes).hexdigest() != recorded_sha:
            raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", "provenance.json is not the recorded one")
        provenance = json.loads(provenance_bytes)
        listed = provenance["adapter_files"]
        if {entry.name for entry in final.iterdir()} != {*listed, PROVENANCE_NAME}:
            raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", "the adapter directory holds other files than its provenance lists")
        for name, meta in listed.items():
            if (final / name).is_symlink() or hash_file(final / name) != (meta["sha256"], meta["bytes"]):
                raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", f"{name} differs from its provenance")
        entry = registry.lookup(adapter_id)
        if entry is None or str(getattr(entry, "path", "")) != str(final) or str(getattr(entry, "dataset_hash", "")) != provenance["bundle_manifest_sha256"]:
            raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", "the registry entry is missing or points elsewhere")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ImportRefusal("IMPORT_RECORD_INCONSISTENT", type(error).__name__) from error
    return ImportedAdapter(adapter_id, final, job_id, str(provenance["bundle_id"]), recorded_sha, False)


class _lock:  # noqa: N801 - a small context manager
    """An exclusive ``flock`` on ``<root>/.import.lock``, waited for up to ``TIMEOUT_S`` (``IMPORT_BUSY`` after that)."""

    TIMEOUT_S = 120.0

    def __init__(self, root: Path) -> None:
        self.path = root / ".import.lock"
        self.fd: int | None = None

    def __enter__(self) -> None:
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        deadline = time.monotonic() + self.TIMEOUT_S
        try:
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise ImportRefusal("IMPORT_BUSY", "another import holds the lock") from None
                    time.sleep(0.05)
        except BaseException:
            os.close(descriptor)  # never leak the descriptor on a timeout or an error
            raise
        self.fd = descriptor

    def __exit__(self, *_exc: object) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _check_existing(final: Path, result: TrainingResult, provenance: bytes) -> None:
    """An adapter directory that is already there must be EXACTLY what this import would write."""

    expected = {*result.adapter_files, PROVENANCE_NAME}
    if final.is_symlink() or not final.is_dir() or {entry.name for entry in final.iterdir()} != expected:
        raise ImportRefusal("ADAPTER_EXISTS_DIFFERENT", "the adapter directory is not what this import would write")
    for name, (digest, size) in result.adapter_files.items():
        if (final / name).is_symlink() or hash_file(final / name) != (digest, size):
            raise ImportRefusal("ADAPTER_EXISTS_DIFFERENT", f"{name} differs")
    if (final / PROVENANCE_NAME).is_symlink() or (final / PROVENANCE_NAME).read_bytes() != provenance:
        raise ImportRefusal("ADAPTER_EXISTS_DIFFERENT", "provenance.json differs")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _copy_into_place(source: Path, final: Path, root: Path, result: TrainingResult, provenance: bytes, rank: int) -> None:
    temporary = root / f".tmp-{final.name}-{uuid.uuid4().hex}"
    temporary.mkdir(mode=0o700)
    try:
        for name in result.adapter_files:
            descriptor = os.open(source / name, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(descriptor, "rb") as reader, open(os.open(temporary / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as writer:
                shutil.copyfileobj(reader, writer, 1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
        (temporary / PROVENANCE_NAME).write_bytes(provenance)
        os.chmod(temporary / PROVENANCE_NAME, 0o600)
        for name, (digest, size) in result.adapter_files.items():  # the copy, not the source, is what is checked
            if hash_file(temporary / name) != (digest, size):
                raise ImportRefusal("ADAPTER_COPY_MISMATCH", f"{name} changed while it was copied")
        # The authoritative weights check runs on the COPY, after its digest is confirmed: what was inspected is exactly
        # what is put in place, and a file swapped in the source between the checks cannot be the one that is kept.
        _check_weights(temporary / "adapter_model.safetensors", rank)
        _fsync_directory(temporary)
        os.rename(temporary, final)
        _fsync_directory(root)  # the rename itself survives a power cut
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


__all__ = ["PROVENANCE_NAME", "ImportRefusal", "ImportedAdapter", "RegistryPort", "adapter_id_for", "import_job"]
