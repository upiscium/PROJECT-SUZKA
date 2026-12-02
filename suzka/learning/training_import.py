"""R21 (#525, unit 21c-2): import a COMPLETED Training Job's adapter as a registry CANDIDATE, with its provenance.

``import_job`` is the only path from a job's directory into the adapter registry.  It never activates, evaluates or
approves anything (R22): the registry entry is a ``candidate``.  In order, it checks

1. the job is COMPLETED and has not been imported (an import already recorded is returned, after checking that the
   registry and the adapter directory still agree: the call is IDEMPOTENT and crash-safe);
2. the bundle it ran still verifies, and the job's ``result.json`` is byte-for-byte the file the runner recorded;
3. ``validate_result`` (job, bundle, base, seed, settings, all steps, finite numbers, exact adapter files, a LoRA
   config for this base and rank; a fixture result only with ``allow_fixture``);
4. the WEIGHTS file's safetensors header (a well-formed file, LoRA tensors of this rank, language model only),
   without loading a tensor.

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
import os
from pathlib import Path
import shutil
from typing import Any, Final, Protocol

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
        base_model: str | None = None, notes: str = "",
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
    job = store.get(job_id)
    if job.state is not JobState.COMPLETED or job.result_sha256 is None:
        raise ImportRefusal("JOB_NOT_COMPLETED", f"the job is {job.state.value}")
    adapter_id = adapter_id_for(job_id)
    final = adapters_root / adapter_id
    job_dir = jobs_root / job_id
    try:
        manifest = verify_bundle(bundle_root / job.bundle_id)
    except BundleRefusal as refusal:
        raise ImportRefusal("BUNDLE_INVALID", refusal.detail) from refusal
    result_path = job_dir / "result.json"
    try:
        result = validate_result(result_path, job_dir / "adapter", job_id=job_id, bundle_manifest=manifest, allow_fixture=allow_fixture)
    except ResultRefusal as refusal:
        raise ImportRefusal(refusal.code, refusal.detail) from refusal
    if result.sha256 != job.result_sha256:
        raise ImportRefusal("RESULT_CHANGED", "result.json is not the file the runner recorded")
    try:
        table = read_header(job_dir / "adapter" / "adapter_model.safetensors")
        check_lora(table, int(manifest["hyperparameters"].get("r", DEFAULT_RANK)))
    except WeightsRefusal as refusal:
        raise ImportRefusal(refusal.code, refusal.detail) from refusal
    provenance = canonical(_provenance(job_id, adapter_id, manifest, result)) + b"\n"
    provenance_sha = hashlib.sha256(provenance).hexdigest()
    adapters_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if adapters_root.is_symlink() or os.stat(adapters_root).st_mode & 0o077:
        raise ImportRefusal("ROOT_INVALID", "the adapters root must be a private (0700) directory, not a link")
    with _lock(adapters_root):  # one import at a time: the registry file is read-modify-written
        created = False
        if os.path.lexists(final):
            _check_existing(final, result, provenance)  # a crash left it: complete the import, never overwrite
        else:
            _copy_into_place(job_dir / "adapter", final, adapters_root, result, provenance)
            created = True
        existing = registry.lookup(adapter_id)
        if existing is None:
            registry.register_candidate(
                adapter_id=adapter_id, adapter_path=final, dataset_path=bundle_root / job.bundle_id / "train.jsonl",
                dataset_hash=str(manifest["manifest_sha256"]), base_model=str(manifest["base_model"]["id"]),
                notes=f"r21 job={job_id} bundle={manifest['bundle_id']} backend={result.backend}"[:NOTES_MAX],
            )
        elif str(getattr(existing, "path", "")) != str(final) or str(getattr(existing, "dataset_hash", "")) != str(manifest["manifest_sha256"]):
            raise ImportRefusal("REGISTRY_CONFLICT", "the registry has this adapter id with other content")
        try:
            store.record_import(job_id, adapter_id, provenance_sha)
        except JobRefusal as refusal:
            raise ImportRefusal(refusal.code, refusal.detail) from refusal
    return ImportedAdapter(adapter_id, final, job_id, str(manifest["bundle_id"]), provenance_sha, created)


class _lock:  # noqa: N801 - a small context manager
    def __init__(self, root: Path) -> None:
        self.path = root / ".import.lock"
        self.fd: int | None = None

    def __enter__(self) -> None:
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        fcntl.flock(self.fd, fcntl.LOCK_EX)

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


def _copy_into_place(source: Path, final: Path, root: Path, result: TrainingResult, provenance: bytes) -> None:
    temporary = root / f".tmp-{final.name}-{os.getpid()}"
    shutil.rmtree(temporary, ignore_errors=True)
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
        descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.rename(temporary, final)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


__all__ = ["PROVENANCE_NAME", "ImportRefusal", "ImportedAdapter", "RegistryPort", "adapter_id_for", "import_job"]
