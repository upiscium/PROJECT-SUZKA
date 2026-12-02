"""R21 (#525, unit 21b): the persistent Training Job record and its state machine.

A job is one run of one verified TrainingBundle.  The store is a private SQLite file outside the runtime's R07
transactions (a job outlives any one event); it holds **only** the job's identity and state, never record text:
the bundle id and counts, who asked, the state, the exit code, a closed reason and the digest of the result file.

* **Request and execution are separate** (Human policy 2026-12-02, #526): ``request`` creates a QUEUED job and
  records ``requested_by``; the runner (``training_job_runner``) executes it.  Today the only requester is
  ``HUMAN``; a later requester (SUZKA's own governed Decision) is one more value, not a new path.
* **One worker**: a partial unique index allows at most one job in RUNNING or CANCEL_REQUESTED (one 24 GiB GPU).
* **Closed state machine**, enforced by triggers as well as by code, with an append-only event log:
  ``QUEUED -> RUNNING | CANCELLED | FAILED`` (FAILED = it could not start); ``RUNNING -> COMPLETED | FAILED | CANCEL_REQUESTED``;
  ``CANCEL_REQUESTED -> CANCELLED``.  COMPLETED, FAILED and CANCELLED are terminal and never change again.
* ``job_imports`` (schema 2, 21c-2) records which adapter a COMPLETED job produced, once, append-only.
* Rows are never deleted, so every job stays attributable (which bundle, which request, how it ended).
* A terminal row is frozen by a trigger, so the runner / exit / result columns are written WITH the transition that
  needs them (``transition(..., runner=..., exit_code=..., result=...)``), never afterwards.

No model, no GPU, no owner state, no wall-clock in any bundle: times here belong to the job, not to its data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Final

SCHEMA_VERSION: Final = 2
_JOB_ID: Final = re.compile(r"job-[0-9a-f]{32}")
_BUNDLE_ID: Final = re.compile(r"bundle-[0-9a-f]{32}")
_KEY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
MAX_RESULT_BYTES: Final = 64 * 1024


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class Requester(StrEnum):
    HUMAN = "HUMAN"  # the only requester in R21; a SUZKA-originated request is a later, governed addition (#526)


TERMINAL: Final = frozenset({JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED})
ACTIVE: Final = frozenset({JobState.RUNNING, JobState.CANCEL_REQUESTED})
TRANSITIONS: Final[dict[JobState, frozenset[JobState]]] = {
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.CANCELLED, JobState.FAILED}),  # FAILED: it could not start
    JobState.RUNNING: frozenset({JobState.COMPLETED, JobState.FAILED, JobState.CANCEL_REQUESTED}),
    JobState.CANCEL_REQUESTED: frozenset({JobState.CANCELLED}),
    JobState.COMPLETED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
}
REASONS: Final = frozenset({
    "REQUESTED", "STARTED", "COMPLETED", "EXIT_NONZERO", "NO_RESULT", "RESULT_INVALID", "BUNDLE_INVALID", "START_FAILED",
    "INTERRUPTED", "INTERRUPTED_RESTART", "CANCEL_REQUESTED", "CANCELLED_BEFORE_START", "CANCELLED",
})


class JobRefusal(ValueError):
    """A closed refusal; ``code`` names it and ``detail`` never holds record text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class TrainingJob:
    job_id: str
    bundle_id: str
    requested_by: Requester
    state: JobState
    created_utc: str
    updated_utc: str
    reason: str
    runner_pid: int | None
    runner_start_ticks: int | None
    runner_boot_id: str | None
    exit_code: int | None
    result_sha256: str | None
    result_bytes: int | None


_ADAPTER_ID: Final = re.compile(r"adapter-[0-9a-f]{32}")


def _v2_statements() -> tuple[str, ...]:
    return (
        """CREATE TABLE job_imports (
    job_id TEXT PRIMARY KEY NOT NULL REFERENCES jobs (job_id),
    adapter_id TEXT NOT NULL UNIQUE CHECK (length(adapter_id) = 40 AND adapter_id GLOB 'adapter-[0-9a-f]*'),
    provenance_sha256 TEXT NOT NULL CHECK (length(provenance_sha256) = 64),
    imported_utc TEXT NOT NULL
) STRICT""",
        "CREATE TRIGGER job_imports_no_update BEFORE UPDATE ON job_imports BEGIN SELECT RAISE(ABORT, 'job imports are append-only'); END",
        "CREATE TRIGGER job_imports_no_delete BEFORE DELETE ON job_imports BEGIN SELECT RAISE(ABORT, 'job imports are append-only'); END",
        """CREATE TRIGGER job_imports_only_completed BEFORE INSERT ON job_imports
WHEN NOT EXISTS (SELECT 1 FROM jobs WHERE job_id = NEW.job_id AND state = 'COMPLETED')
BEGIN SELECT RAISE(ABORT, 'only a COMPLETED job can be imported'); END""",
    )


def _statements() -> tuple[str, ...]:
    states = ",".join(f"'{state.value}'" for state in JobState)
    reasons = ",".join(f"'{reason}'" for reason in sorted(REASONS))
    allowed = " OR ".join(
        f"(OLD.state = '{old.value}' AND NEW.state IN ({','.join(repr(new.value) for new in sorted(news, key=str))}))"
        for old, news in TRANSITIONS.items() if news
    )
    return (
        f"""CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY NOT NULL CHECK (length(job_id) = 36 AND job_id GLOB 'job-[0-9a-f]*'),
    bundle_id TEXT NOT NULL CHECK (length(bundle_id) = 39 AND bundle_id GLOB 'bundle-[0-9a-f]*'),
    requested_by TEXT NOT NULL CHECK (requested_by IN ('HUMAN')),
    idempotency_key TEXT UNIQUE CHECK (idempotency_key IS NULL OR length(idempotency_key) BETWEEN 1 AND 128),
    state TEXT NOT NULL CHECK (state IN ({states})),
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    runner_pid INTEGER,
    runner_start_ticks INTEGER,
    runner_boot_id TEXT,
    exit_code INTEGER,
    result_sha256 TEXT CHECK (result_sha256 IS NULL OR length(result_sha256) = 64),
    result_bytes INTEGER CHECK (result_bytes IS NULL OR result_bytes BETWEEN 0 AND {MAX_RESULT_BYTES})
) STRICT""",
        "CREATE UNIQUE INDEX one_active_job ON jobs ((1)) WHERE state IN ('RUNNING', 'CANCEL_REQUESTED')",
        f"""CREATE TABLE job_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs (job_id),
    from_state TEXT,
    to_state TEXT NOT NULL CHECK (to_state IN ({states})),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    at_utc TEXT NOT NULL
) STRICT""",
        "CREATE TRIGGER job_events_no_update BEFORE UPDATE ON job_events BEGIN SELECT RAISE(ABORT, 'job events are append-only'); END",
        "CREATE TRIGGER job_events_no_delete BEFORE DELETE ON job_events BEGIN SELECT RAISE(ABORT, 'job events are append-only'); END",
        "CREATE TRIGGER jobs_no_delete BEFORE DELETE ON jobs BEGIN SELECT RAISE(ABORT, 'jobs are never deleted'); END",
        f"""CREATE TRIGGER jobs_state_machine BEFORE UPDATE OF state ON jobs
WHEN NEW.state IS NOT OLD.state AND NOT ({allowed})
BEGIN SELECT RAISE(ABORT, 'illegal job state transition'); END""",
        """CREATE TRIGGER jobs_identity_is_fixed BEFORE UPDATE ON jobs
WHEN NEW.job_id IS NOT OLD.job_id OR NEW.bundle_id IS NOT OLD.bundle_id OR NEW.requested_by IS NOT OLD.requested_by
    OR NEW.created_utc IS NOT OLD.created_utc OR NEW.idempotency_key IS NOT OLD.idempotency_key
BEGIN SELECT RAISE(ABORT, 'a job''s identity never changes'); END""",
        """CREATE TRIGGER jobs_terminal_is_final BEFORE UPDATE ON jobs
WHEN OLD.state IN ('COMPLETED', 'FAILED', 'CANCELLED')
BEGIN SELECT RAISE(ABORT, 'a terminal job never changes'); END""",
        *_v2_statements(),
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


def utc_now() -> datetime:
    return datetime.now(UTC)


class JobStore:
    """The job table.  Every method opens, uses and closes its own connection (no shared state between threads)."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] = utc_now) -> None:
        self.path = path
        self._clock = clock
        if path.is_symlink():
            raise JobRefusal("STORE_INVALID", "the job store must not be a symlink")
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")  # one writer at a time: a second first start waits, then sees the schema
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                        raise JobRefusal("STORE_INVALID", "the file is a database that is not a job store")
                    for statement in _statements():  # every DDL statement and user_version, or none of them
                        connection.execute(statement)
                elif version == 1:  # 21b's store: add the import table, in this same transaction
                    for statement in _v2_statements():
                        connection.execute(statement)
                    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                elif version != SCHEMA_VERSION:
                    raise JobRefusal("STORE_INVALID", "unsupported job store schema")
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        os.chmod(path, 0o600)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30.0, isolation_level=None)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._enable_wal(connection)
            connection.execute("PRAGMA synchronous = FULL")
            connection.row_factory = sqlite3.Row
            yield connection

    @staticmethod
    def _enable_wal(connection: sqlite3.Connection) -> None:
        """``PRAGMA journal_mode = WAL`` needs the database briefly to itself and, unlike a statement, does not wait
        for the busy timeout when another connection holds a write lock (the first start of two processes at once):
        retry for a few seconds.  Once the file is in WAL mode (it is persistent) the pragma changes nothing."""

        for _attempt in range(200):
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as error:
                busy = getattr(error, "sqlite_errorname", "") in ("SQLITE_BUSY", "SQLITE_LOCKED") or "locked" in str(error) or "busy" in str(error)
                if not busy:
                    raise
                time.sleep(0.05)
        connection.execute("PRAGMA journal_mode = WAL")  # still busy after ~10 s: let the error surface

    def _now(self) -> str:
        return self._clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _job(row: sqlite3.Row) -> TrainingJob:
        return TrainingJob(
            row["job_id"], row["bundle_id"], Requester(row["requested_by"]), JobState(row["state"]), row["created_utc"],
            row["updated_utc"], row["reason"], row["runner_pid"], row["runner_start_ticks"], row["runner_boot_id"],
            row["exit_code"], row["result_sha256"], row["result_bytes"],
        )

    def request(self, bundle_id: str, requested_by: Requester, *, idempotency_key: str | None = None) -> TrainingJob:
        """Create a QUEUED job.  The same ``idempotency_key`` returns the job it created before (nothing new)."""

        if type(bundle_id) is not str or not _BUNDLE_ID.fullmatch(bundle_id):
            raise JobRefusal("REQUEST_INVALID", "bundle_id must look like bundle-<32 hex>")
        if not isinstance(requested_by, Requester):
            raise JobRefusal("REQUEST_INVALID", "unknown requester")
        if idempotency_key is not None and (type(idempotency_key) is not str or not _KEY.fullmatch(idempotency_key)):
            raise JobRefusal("REQUEST_INVALID", "idempotency_key form")
        with self._connect() as connection:
            job_id = "job-" + secrets.token_hex(16)
            now = self._now()
            try:
                connection.execute("BEGIN IMMEDIATE")  # the lookup, the row and its event in ONE transaction: no race on the key
                if idempotency_key is not None:
                    row = connection.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
                    if row is not None:
                        if row["bundle_id"] != bundle_id or row["requested_by"] != requested_by.value:
                            raise JobRefusal("IDEMPOTENCY_CONFLICT", "that key was used for another request")
                        connection.execute("COMMIT")
                        return self._job(row)
                connection.execute(
                    "INSERT INTO jobs (job_id, bundle_id, requested_by, idempotency_key, state, created_utc, updated_utc, reason) "
                    "VALUES (?, ?, ?, ?, 'QUEUED', ?, ?, 'REQUESTED')",
                    (job_id, bundle_id, requested_by.value, idempotency_key, now, now),
                )
                connection.execute(
                    "INSERT INTO job_events (job_id, from_state, to_state, reason, at_utc) VALUES (?, NULL, 'QUEUED', 'REQUESTED', ?)",
                    (job_id, now),
                )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        return self.get(job_id)

    def get(self, job_id: str) -> TrainingJob:
        if type(job_id) is not str or not _JOB_ID.fullmatch(job_id):
            raise JobRefusal("JOB_UNKNOWN", "job id form")
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobRefusal("JOB_UNKNOWN", "no such job")
        return self._job(row)

    def list_jobs(self, state: JobState | None = None) -> list[TrainingJob]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs" + ("" if state is None else " WHERE state = ?") + " ORDER BY created_utc, job_id",
                () if state is None else (state.value,),
            ).fetchall()
        return [self._job(row) for row in rows]

    def record_import(self, job_id: str, adapter_id: str, provenance_sha256: str) -> None:
        """Record, once, which adapter a COMPLETED job became.  The same values again are a no-op; other values for
        the same job (or the same adapter id for another job) are ``IMPORT_CONFLICT``."""

        if type(adapter_id) is not str or not _ADAPTER_ID.fullmatch(adapter_id) or type(provenance_sha256) is not str \
                or len(provenance_sha256) != 64:
            raise JobRefusal("REQUEST_INVALID", "adapter id or provenance digest form")
        job = self.get(job_id)
        if job.state is not JobState.COMPLETED:
            raise JobRefusal("JOB_NOT_COMPLETED", f"the job is {job.state.value}")
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT adapter_id, provenance_sha256 FROM job_imports WHERE job_id = ?", (job_id,)).fetchone()
                if row is not None:
                    connection.execute("COMMIT")
                    if (row["adapter_id"], row["provenance_sha256"]) != (adapter_id, provenance_sha256):
                        raise JobRefusal("IMPORT_CONFLICT", "this job was imported as another adapter")
                    return
                if connection.execute("SELECT 1 FROM job_imports WHERE adapter_id = ?", (adapter_id,)).fetchone() is not None:
                    raise JobRefusal("IMPORT_CONFLICT", "that adapter id belongs to another job")
                connection.execute(
                    "INSERT INTO job_imports (job_id, adapter_id, provenance_sha256, imported_utc) VALUES (?, ?, ?, ?)",
                    (job_id, adapter_id, provenance_sha256, self._now()),
                )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def get_import(self, job_id: str) -> tuple[str, str] | None:
        """(adapter id, provenance digest) of a job's import, or None."""

        self.get(job_id)
        with self._connect() as connection:
            row = connection.execute("SELECT adapter_id, provenance_sha256 FROM job_imports WHERE job_id = ?", (job_id,)).fetchone()
        return None if row is None else (row["adapter_id"], row["provenance_sha256"])

    def events(self, job_id: str) -> list[tuple[str | None, str, str]]:
        self.get(job_id)
        with self._connect() as connection:
            rows = connection.execute("SELECT from_state, to_state, reason FROM job_events WHERE job_id = ? ORDER BY seq", (job_id,)).fetchall()
        return [(row["from_state"], row["to_state"], row["reason"]) for row in rows]

    def transition(
        self, job_id: str, to_state: JobState, reason: str, *, expect: JobState | None = None,
        runner: tuple[int, int, str] | None = None, exit_code: int | None = None, result: tuple[str, int] | None = None,
    ) -> TrainingJob:
        """Move a job to ``to_state`` (one transaction: the row and its event).  ``expect`` makes it a compare-and-set
        (a refusal ``STATE_CONFLICT`` if the job is no longer in that state).  A second RUNNING job is refused
        (``WORKER_BUSY``), an illegal move is refused (``ILLEGAL_TRANSITION``); the triggers enforce both too."""

        if reason not in REASONS:
            raise JobRefusal("REQUEST_INVALID", "unknown reason code")
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if row is None:
                    raise JobRefusal("JOB_UNKNOWN", "no such job")
                current = JobState(row["state"])
                if expect is not None and current is not expect:
                    raise JobRefusal("STATE_CONFLICT", f"the job is {current.value}, not {expect.value}")
                if to_state not in TRANSITIONS[current]:
                    raise JobRefusal("ILLEGAL_TRANSITION", f"{current.value} -> {to_state.value}")
                now = self._now()
                columns: dict[str, object] = {"state": to_state.value, "reason": reason, "updated_utc": now}
                if runner is not None:
                    columns.update(runner_pid=runner[0], runner_start_ticks=runner[1], runner_boot_id=runner[2])
                if exit_code is not None:
                    columns["exit_code"] = exit_code
                if result is not None:
                    columns.update(result_sha256=result[0], result_bytes=result[1])
                assignments = ", ".join(f"{name} = ?" for name in columns)
                try:
                    connection.execute(f"UPDATE jobs SET {assignments} WHERE job_id = ?", (*columns.values(), job_id))
                except sqlite3.IntegrityError as error:
                    if to_state is JobState.RUNNING and (
                        "one_active_job" in str(error) or getattr(error, "sqlite_errorname", "") == "SQLITE_CONSTRAINT_UNIQUE"
                    ):
                        raise JobRefusal("WORKER_BUSY", "another job is running") from error
                    raise
                connection.execute(
                    "INSERT INTO job_events (job_id, from_state, to_state, reason, at_utc) VALUES (?, ?, ?, ?, ?)",
                    (job_id, current.value, to_state.value, reason, now),
                )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        return self.get(job_id)


__all__ = [
    "ACTIVE", "MAX_RESULT_BYTES", "REASONS", "TERMINAL", "TRANSITIONS", "JobRefusal", "JobState", "JobStore",
    "Requester", "TrainingJob", "utc_now",
]
