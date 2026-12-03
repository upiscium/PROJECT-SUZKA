"""JSON-backed adapter lifecycle registry."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
import fcntl
import functools
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any

from suzka.config import Settings


class AdapterStatus(StrEnum):
    CANDIDATE = "candidate"
    TRIAL_ACTIVE = "trial_active"
    APPROVED = "approved"
    ACTIVE = "active"
    REJECTED = "rejected"
    ARCHIVED = "archived"


@dataclass(frozen=True)
class AdapterEntry:
    adapter_id: str
    base_model: str
    path: str
    status: AdapterStatus
    dataset_path: str
    dataset_hash: str
    eval_score: float | None = None
    eval_result_path: str | None = None
    created_at: str = ""
    updated_at: str = ""
    notes: str = ""
    # R22a (#532): where the adapter came from.  None on entries made before R22 (they cannot be promoted).
    provenance_sha256: str | None = None
    job_id: str | None = None
    bundle_id: str | None = None
    # R22c (#532): the evidence a promotion rests on.  Only ``AdapterPromotion`` (after re-verifying lineage and the
    # evaluation record) sets these; the registry refuses to move an adapter forward without them.
    evaluation_sha256: str | None = None
    approved_by: str | None = None
    approved_utc: str | None = None
    replaces: str | None = None
    retired_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["state"] = self.status.value
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "AdapterEntry":
        status = AdapterStatus(str(data.get("status", data.get("state"))))
        return cls(
            adapter_id=str(data["adapter_id"]),
            base_model=str(data["base_model"]),
            path=str(data["path"]),
            status=status,
            dataset_path=str(data["dataset_path"]),
            dataset_hash=str(data["dataset_hash"]),
            eval_score=_optional_float(data.get("eval_score")),
            eval_result_path=_optional_str(data.get("eval_result_path")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            notes=str(data.get("notes", "")),
            provenance_sha256=_optional_str(data.get("provenance_sha256")),
            job_id=_optional_str(data.get("job_id")),
            bundle_id=_optional_str(data.get("bundle_id")),
            evaluation_sha256=_optional_str(data.get("evaluation_sha256")),
            approved_by=_optional_str(data.get("approved_by")),
            approved_utc=_optional_str(data.get("approved_utc")),
            replaces=_optional_str(data.get("replaces")),
            retired_reason=_optional_str(data.get("retired_reason")),
        )


def _serialized(method):  # type: ignore[no-untyped-def]
    """Run a mutating registry method under the registry's cross-process lock."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        with self._locked():
            return method(self, *args, **kwargs)

    return wrapper


class AdapterRegistry:
    """Persist and validate adapter lifecycle transitions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.adapter_registry.path
        self._lock_depth = 0

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """One writer at a time across processes (the server and the Human CLI): an exclusive flock on ``<registry>.lock``,
        re-entrant within this object so a method may call another."""

        if self._lock_depth:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        target = Path(os.path.realpath(self.path))
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(target.parent / f".{target.name}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            self._lock_depth = 1
            try:
                yield
            finally:
                self._lock_depth = 0
        finally:
            os.close(descriptor)

    @_serialized
    def register_candidate(
        self,
        *,
        adapter_id: str,
        adapter_path: str | Path,
        dataset_path: str | Path,
        dataset_hash: str,
        base_model: str | None = None,
        notes: str = "",
        provenance_sha256: str | None = None,
        job_id: str | None = None,
        bundle_id: str | None = None,
    ) -> AdapterEntry:
        if self.lookup(adapter_id) is not None:
            raise ValueError(f"Adapter already registered: {adapter_id}")
        now = _now_iso()
        entry = AdapterEntry(
            adapter_id=adapter_id,
            base_model=base_model or self.settings.model.primary_id,
            path=str(adapter_path),
            status=AdapterStatus.CANDIDATE,
            dataset_path=str(dataset_path),
            dataset_hash=dataset_hash,
            created_at=now,
            updated_at=now,
            notes=notes,
            provenance_sha256=provenance_sha256,
            job_id=job_id,
            bundle_id=bundle_id,
        )
        entries = self.list()
        entries.append(entry)
        self._write(entries)
        return entry

    @_serialized
    def attach_lineage(self, adapter_id: str, *, provenance_sha256: str, job_id: str, bundle_id: str) -> AdapterEntry:
        """Low level: pin an origin on a CANDIDATE that has none (made before R22).  It trusts its arguments: callers use
        ``adapter_lineage.attach_lineage_from_disk``, which checks them against the files.  Once recorded it never changes."""

        entry = self._require(adapter_id)
        if entry.status != AdapterStatus.CANDIDATE:
            raise ValueError("Lineage can only be attached to a candidate adapter")
        if entry.provenance_sha256 is not None:
            if (entry.provenance_sha256, entry.job_id, entry.bundle_id) == (provenance_sha256, job_id, bundle_id):
                return entry
            raise ValueError("The adapter already has a different lineage")
        return self._replace(adapter_id, provenance_sha256=provenance_sha256, job_id=job_id, bundle_id=bundle_id)

    def list(self) -> list[AdapterEntry]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as registry_file:
            data = json.load(registry_file)
        adapters = data.get("adapters", []) if isinstance(data, dict) else []
        return [
            AdapterEntry.from_json(item) for item in adapters if isinstance(item, dict)
        ]

    def lookup(self, adapter_id: str) -> AdapterEntry | None:
        return next(
            (entry for entry in self.list() if entry.adapter_id == adapter_id), None
        )

    @_serialized
    def record_evaluation_pass(self, adapter_id: str, *, record_sha256: str, record_path: str | Path) -> AdapterEntry:
        """CANDIDATE -> TRIAL_ACTIVE ("passed evaluation, awaiting approval"), pinning the evaluation record's digest.
        Needs a recorded origin.  Called by ``AdapterPromotion`` after it verified the record: never by a request."""

        entry = self._require(adapter_id)
        if entry.provenance_sha256 is None:
            raise ValueError("The adapter has no recorded origin")
        if not _SHA256.fullmatch(record_sha256):
            raise ValueError("The evaluation digest is malformed")
        self._ensure_transition(entry.status, AdapterStatus.TRIAL_ACTIVE)
        return self._replace(adapter_id, status=AdapterStatus.TRIAL_ACTIVE, evaluation_sha256=record_sha256, eval_result_path=str(record_path))

    @_serialized
    def mark_approved(self, adapter_id: str, *, approved_by: str) -> AdapterEntry:
        """TRIAL_ACTIVE -> APPROVED, recording who approved and when.  Needs the pinned evaluation record."""

        entry = self._require(adapter_id)
        if entry.evaluation_sha256 is None:
            raise ValueError("The adapter has no passing evaluation record")
        if not _APPROVER.fullmatch(approved_by):
            raise ValueError("The approver must be a named human (human:<login>)")
        self._ensure_transition(entry.status, AdapterStatus.APPROVED)
        return self._replace(adapter_id, status=AdapterStatus.APPROVED, approved_by=approved_by, approved_utc=_now_iso())

    @_serialized
    def activate_approved(self, adapter_id: str) -> AdapterEntry:
        """APPROVED -> ACTIVE.  The adapter that was ACTIVE is archived (``retired_reason`` says why); the new entry
        records which one it replaced."""

        entry = self._require(adapter_id)
        if entry.approved_by is None or entry.evaluation_sha256 is None:
            raise ValueError("The adapter has not been approved on a passing evaluation")
        self._ensure_transition(entry.status, AdapterStatus.ACTIVE)
        now = _now_iso()
        previous = [e.adapter_id for e in self.list() if e.status == AdapterStatus.ACTIVE]
        entries = []
        activated: AdapterEntry | None = None
        for existing in self.list():
            if existing.adapter_id == adapter_id:
                activated = _copy_entry(existing, status=AdapterStatus.ACTIVE, updated_at=now, replaces=previous[0] if previous else None)
                entries.append(activated)
            elif existing.status == AdapterStatus.ACTIVE:
                entries.append(_copy_entry(existing, status=AdapterStatus.ARCHIVED, updated_at=now, retired_reason=f"replaced by {adapter_id}"))
            else:
                entries.append(existing)
        self._write(entries)
        if activated is None:
            raise ValueError(f"Unknown adapter: {adapter_id}")
        return activated

    @_serialized
    def retire(self, adapter_id: str, *, reason: str) -> AdapterEntry:
        """ACTIVE -> ARCHIVED with a reason: the rollback.  With no ACTIVE adapter serving runs the base model."""

        if not _REASON.fullmatch(reason):
            raise ValueError("The reason must be one plain line of at most 200 characters")
        entry = self._require(adapter_id)
        self._ensure_transition(entry.status, AdapterStatus.ARCHIVED)
        return self._replace(adapter_id, status=AdapterStatus.ARCHIVED, retired_reason=reason)

    @_serialized
    def reject(self, adapter_id: str) -> AdapterEntry:
        """Any not-yet-active adapter -> REJECTED.  Always allowed to the cautious side."""

        entry = self._require(adapter_id)
        self._ensure_transition(entry.status, AdapterStatus.REJECTED)
        return self._replace(adapter_id, status=AdapterStatus.REJECTED)

    def _require(self, adapter_id: str) -> AdapterEntry:
        entry = self.lookup(adapter_id)
        if entry is None:
            raise ValueError(f"Unknown adapter: {adapter_id}")
        return entry

    @_serialized
    def _replace(self, adapter_id: str, **updates: Any) -> AdapterEntry:
        entries = []
        updated_entry: AdapterEntry | None = None
        for entry in self.list():
            if entry.adapter_id != adapter_id:
                entries.append(entry)
                continue
            updated_entry = _copy_entry(entry, updated_at=_now_iso(), **updates)
            entries.append(updated_entry)
        self._write(entries)
        if updated_entry is None:
            raise ValueError(f"Unknown adapter: {adapter_id}")
        return updated_entry

    def _write(self, entries: builtins.list[AdapterEntry]) -> None:
        """Write the registry whole or not at all: a uniquely named temporary file in the same directory (two threads
        or processes never share one), fsynced, renamed over the registry, and the directory fsynced.  The existing
        file's permissions are kept (a new file is private); a registry that is a symlink is written THROUGH, as before."""

        target = Path(os.path.realpath(self.path))
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as registry_file:
                json.dump(
                    {"adapters": [entry.to_json() for entry in entries]},
                    registry_file,
                    indent=2,
                )
                registry_file.flush()
                os.fsync(registry_file.fileno())
            if target.exists():
                os.chmod(temporary, stat.S_IMODE(target.stat().st_mode))
            os.replace(temporary, target)
            directory = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)

    def _ensure_transition(self, current: AdapterStatus, target: AdapterStatus) -> None:
        allowed = {
            AdapterStatus.CANDIDATE: {
                AdapterStatus.TRIAL_ACTIVE,
                AdapterStatus.REJECTED,
            },
            AdapterStatus.TRIAL_ACTIVE: {AdapterStatus.APPROVED, AdapterStatus.REJECTED},
            AdapterStatus.APPROVED: {AdapterStatus.ACTIVE, AdapterStatus.REJECTED},
            AdapterStatus.ACTIVE: {AdapterStatus.ARCHIVED},
            AdapterStatus.REJECTED: set(),
            AdapterStatus.ARCHIVED: set(),
        }
        if target not in allowed[current]:
            raise ValueError(
                f"Invalid adapter status transition: {current} -> {target}"
            )


_SHA256 = re.compile(r"[0-9a-f]{64}")
_APPROVER = re.compile(r"human:[A-Za-z0-9._-]{1,64}")
_REASON = re.compile(r"[^\x00-\x1f\x7f\u2028\u2029\x85]{1,200}")


def _copy_entry(entry: AdapterEntry, **updates: Any) -> AdapterEntry:
    data = asdict(entry)
    data.update(updates)
    return AdapterEntry(**data)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)
