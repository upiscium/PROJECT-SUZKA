"""Delegation S4 (#430, D6 minimal): a read-only stub SubAgent.  Its only effect is a stored CANDIDATE row.

Owns: Human-submitted jobs (one task text each), their bounded execution by a registered executor, and the stored
result.
May: read and write its own private SQLite file; call a registered executor with the task text and a cancel flag.
Must not: call a model, a provider, a Tool or the AgentRuntime; open a socket or a subprocess; write or execute
anything outside its own store; submit a job from inside a job (one level only: an executor receives a string and a
cancel flag, never this object); hand a result to the subject.  No notification and no Chat/Memory write exists here.

The result is a CANDIDATE: provenance (job id, executor name, sha256 of the output, time) plus bounded text, status
``CANDIDATE`` forever.  It is not a verified fact, not the subject's own thought and not adopted by anything; cognition
return (D7) is a later, separately approved slice.  Registered executors are code; the only one shipped is ``stub``
(deterministic, no model).  A real-model executor is a separate approval.

Bounds (all mechanical): task text, concurrency, wall-clock timeout, output bytes, queued jobs.  A timed-out or
cancelled job's late result is discarded (the finish is a compare-and-set on RUNNING), so a forged or slow executor can
never turn a terminal job into a success.  The executor's exception text is never stored (class name only).  A restart
fails every RUNNING row (INTERRUPTED): a job is never silently re-run.

No thread of its own for scheduling: ``tick`` is called by the existing DelegationTrigger tick; each running job gets
one short-lived daemon thread.  When disabled nothing constructs this class: no file and no thread.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Event, Lock, Thread
from typing import Final

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.ledger import utc_now

_LOG = logging.getLogger(__name__)
SCHEMA_VERSION: Final = 1
_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"
BUSY_TIMEOUT_S: Final = 5.0
MAX_LABEL: Final = 120
MAX_TASK: Final = 4000
MIN_TIMEOUT_S: Final = 1
MAX_TIMEOUT_S: Final = 600
DEFAULT_TIMEOUT_S: Final = 30
DEFAULT_MAX_OUTPUT: Final = 16 * 1024
MAX_QUEUED: Final = 32
STATES: Final = ("QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED")
TERMINAL: Final = ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED")
REASONS: Final = ("EXECUTOR_ERROR", "BAD_OUTPUT", "INTERRUPTED", "NO_EXECUTOR")
_LABEL_OK = re.compile(r"^[^\x00-\x1f\x7f]*$")

Executor = Callable[[str, Event], str]  # (task text, cancel flag) -> output text


def stub_executor(task: str, cancel: Event) -> str:
    """Deterministic, no model, no I/O: proves the contract (bounds, provenance, cancel) without a real agent."""

    return f"[stub] {len(task)} characters received"


BUILTIN_EXECUTORS: Final[Mapping[str, Executor]] = {"stub": stub_executor}


def _fmt(value: datetime) -> str:
    return value.astimezone(UTC).strftime(_FORMAT)


def _parse(text: str) -> datetime:
    return datetime.strptime(text, _FORMAT).replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class SubAgentLimits:
    max_concurrent: int = 1
    max_output_bytes: int = DEFAULT_MAX_OUTPUT

    def __post_init__(self) -> None:
        for name in ("max_concurrent", "max_output_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class JobRow:
    job_id: str
    label: str
    executor: str
    timeout_s: int
    state: str
    reason: str | None
    created_utc: str
    started_utc: str | None
    finished_utc: str | None


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: int
    job_id: str
    executor: str
    status: str  # always CANDIDATE
    output: str
    output_sha256: str
    truncated: bool
    created_utc: str


def _statements() -> tuple[str, ...]:
    states = ",".join(f"'{s}'" for s in STATES)
    reasons = ",".join(f"'{r}'" for r in REASONS)
    return (
        f"""CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY NOT NULL CHECK (length(job_id) = 36 AND job_id GLOB 'sub-[0-9a-f]*'),
    label TEXT NOT NULL CHECK (length(label) <= {MAX_LABEL}),
    task TEXT NOT NULL CHECK (length(task) BETWEEN 1 AND {MAX_TASK}),
    executor TEXT NOT NULL CHECK (length(executor) BETWEEN 1 AND 64),
    timeout_s INTEGER NOT NULL CHECK (timeout_s BETWEEN {MIN_TIMEOUT_S} AND {MAX_TIMEOUT_S}),
    state TEXT NOT NULL CHECK (state IN ({states})),
    reason TEXT CHECK (reason IS NULL OR reason IN ({reasons})),
    created_utc TEXT NOT NULL,
    started_utc TEXT,
    finished_utc TEXT
) STRICT""",
        """CREATE TABLE candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL UNIQUE REFERENCES jobs (job_id),
    executor TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status = 'CANDIDATE'),
    output TEXT NOT NULL,
    output_sha256 TEXT NOT NULL CHECK (length(output_sha256) = 64),
    truncated INTEGER NOT NULL CHECK (truncated IN (0, 1)),
    created_utc TEXT NOT NULL
) STRICT""",
        "CREATE TRIGGER jobs_no_delete BEFORE DELETE ON jobs BEGIN SELECT RAISE(ABORT, 'jobs are never deleted'); END",
        """CREATE TRIGGER jobs_request_is_fixed BEFORE UPDATE ON jobs
WHEN NEW.job_id IS NOT OLD.job_id OR NEW.label IS NOT OLD.label OR NEW.task IS NOT OLD.task
    OR NEW.executor IS NOT OLD.executor OR NEW.timeout_s IS NOT OLD.timeout_s OR NEW.created_utc IS NOT OLD.created_utc
BEGIN SELECT RAISE(ABORT, 'a job''s request never changes'); END""",
        """CREATE TRIGGER jobs_terminal_is_final BEFORE UPDATE ON jobs
WHEN OLD.state IN ('SUCCEEDED', 'FAILED', 'TIMED_OUT', 'CANCELLED')
BEGIN SELECT RAISE(ABORT, 'a finished job never changes'); END""",
        "CREATE TRIGGER candidates_no_delete BEFORE DELETE ON candidates BEGIN SELECT RAISE(ABORT, 'candidates are never deleted'); END",
        "CREATE TRIGGER candidates_no_update BEFORE UPDATE ON candidates BEGIN SELECT RAISE(ABORT, 'a candidate never changes'); END",
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


def _job(r: sqlite3.Row) -> JobRow:
    return JobRow(r["job_id"], r["label"], r["executor"], r["timeout_s"], r["state"], r["reason"],
                  r["created_utc"], r["started_utc"], r["finished_utc"])


def _candidate(r: sqlite3.Row) -> Candidate:
    return Candidate(r["candidate_id"], r["job_id"], r["executor"], r["status"], r["output"], r["output_sha256"],
                     bool(r["truncated"]), r["created_utc"])


def bound_output(output: object, max_bytes: int) -> tuple[str, bool] | None:
    """The stored form of an executor's return value, or None when it is not text.  Cut on a UTF-8 boundary."""

    if not isinstance(output, str):
        return None
    raw = output.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace"), False
    return raw[:max_bytes].decode("utf-8", errors="ignore"), True


class SubAgentRunner:
    """Every store method opens, uses and closes its own connection.  One process owns the store."""

    def __init__(self, path: Path, *, executors: Mapping[str, Executor] | None = None, limits: SubAgentLimits | None = None,
                 clock: Callable[[], datetime] = utc_now, busy_timeout: float = BUSY_TIMEOUT_S) -> None:
        self.path = path
        self._executors = dict(BUILTIN_EXECUTORS if executors is None else executors)
        self._limits = limits or SubAgentLimits()
        self._clock = clock
        self._busy_timeout = busy_timeout
        self._lock = Lock()
        # job_id -> [thread, cancel flag, deadline or None once timed out].  An entry lives until its THREAD ends, so a
        # stuck executor keeps occupying a concurrency slot instead of letting threads pile up.
        self._running: dict[str, list] = {}
        if path.is_symlink():
            raise ContractRefusal("STORE_INVALID", "the sub-agent store must not be a symlink")
        directory = path.parent
        created = not directory.exists()
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        if created:
            os.chmod(directory, 0o700)
        with self._write_raw() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                    raise ContractRefusal("STORE_INVALID", "the file is a database that is not a sub-agent store")
                for statement in _statements():
                    connection.execute(statement)
            elif version != SCHEMA_VERSION:
                raise ContractRefusal(
                    "STORE_INVALID",
                    f"the sub-agent store {path} has schema {version}, this build needs {SCHEMA_VERSION}. Move the old "
                    "file (and its -wal / -shm) aside and restart; it is never migrated or deleted automatically")
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(f"{path}{suffix}"):
                os.chmod(f"{path}{suffix}", 0o600)
        self.recover()

    # -- plumbing -----------------------------------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout, isolation_level=None)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.row_factory = sqlite3.Row
            yield connection

    @contextmanager
    def _write_raw(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    _write = _write_raw

    def _now(self) -> datetime:
        return self._clock().astimezone(UTC)

    def recover(self) -> int:
        """Fail every RUNNING row this process does not own (a crash or restart).  Never re-runs a job."""

        with self._lock:
            owned = tuple(self._running)
        with self._write() as connection:
            rows = connection.execute("SELECT job_id FROM jobs WHERE state = 'RUNNING'").fetchall()
            stale = [r["job_id"] for r in rows if r["job_id"] not in owned]
            for job_id in stale:
                connection.execute("UPDATE jobs SET state = 'FAILED', reason = 'INTERRUPTED', finished_utc = ? WHERE job_id = ?",
                                   (_fmt(self._now()), job_id))
        return len(stale)

    # -- the Human's side ---------------------------------------------------------------------------------------

    def submit(self, *, task: str, label: str = "", executor: str = "stub", timeout_s: int = DEFAULT_TIMEOUT_S) -> JobRow:
        if not isinstance(task, str) or not 1 <= len(task) <= MAX_TASK or "\x00" in task:
            raise ContractRefusal("SUBAGENT_INVALID", f"task must be text of 1 to {MAX_TASK} characters")
        if not isinstance(label, str) or len(label) > MAX_LABEL or not _LABEL_OK.match(label):
            raise ContractRefusal("SUBAGENT_INVALID", f"label must be printable text of at most {MAX_LABEL} characters")
        if executor not in self._executors:
            raise ContractRefusal("SUBAGENT_INVALID", "unknown executor")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or not MIN_TIMEOUT_S <= timeout_s <= MAX_TIMEOUT_S:
            raise ContractRefusal("SUBAGENT_INVALID", f"timeout must be an integer from {MIN_TIMEOUT_S} to {MAX_TIMEOUT_S} seconds")
        job_id = "sub-" + secrets.token_hex(16)
        with self._write() as connection:
            queued = connection.execute("SELECT count(*) FROM jobs WHERE state IN ('QUEUED', 'RUNNING')").fetchone()[0]
            if queued >= MAX_QUEUED:
                raise ContractRefusal("SUBAGENT_LIMIT", f"at most {MAX_QUEUED} queued or running jobs")
            connection.execute(
                "INSERT INTO jobs (job_id, label, task, executor, timeout_s, state, created_utc) VALUES (?, ?, ?, ?, ?, 'QUEUED', ?)",
                (job_id, label, task, executor, timeout_s, _fmt(self._now())))
            return _job(connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone())

    def cancel(self, job_id: str) -> JobRow:
        """QUEUED or RUNNING -> CANCELLED.  The executor gets its cancel flag set; a result it returns later is discarded."""

        with self._write() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise ContractRefusal("SUBAGENT_UNKNOWN", "no such job")
            if row["state"] in TERMINAL:
                raise ContractRefusal("SUBAGENT_FINAL", f"the job is already {row['state']}")
            connection.execute("UPDATE jobs SET state = 'CANCELLED', finished_utc = ? WHERE job_id = ?",
                               (_fmt(self._now()), job_id))
            result = _job(connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone())
        with self._lock:
            entry = self._running.get(job_id)
        if entry is not None:
            entry[1].set()
        return result

    def list_jobs(self) -> list[JobRow]:
        with self._connect() as connection:
            return [_job(r) for r in connection.execute("SELECT * FROM jobs ORDER BY rowid")]

    def list_candidates(self) -> list[Candidate]:
        with self._connect() as connection:
            return [_candidate(r) for r in connection.execute("SELECT * FROM candidates ORDER BY candidate_id")]

    def get_candidate(self, job_id: str) -> Candidate:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM candidates WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise ContractRefusal("SUBAGENT_UNKNOWN", "no candidate for that job")
        return _candidate(row)

    # -- the tick -----------------------------------------------------------------------------------------------

    def tick(self) -> int:
        """Time out overdue jobs, then start queued ones up to the concurrency cap.  Returns how many were started."""

        now = self._now()
        with self._lock:
            overdue = [job_id for job_id, entry in self._running.items() if entry[2] is not None and now >= entry[2]]
            for job_id in overdue:
                self._running[job_id][2] = None
        for job_id in overdue:
            self._finish(job_id, "TIMED_OUT", None)
            with self._lock:
                entry = self._running.get(job_id)
            if entry is not None:
                entry[1].set()
        with self._lock:
            slots = self._limits.max_concurrent - len(self._running)
        if slots <= 0:
            return 0
        started = 0
        with self._write() as connection:
            rows = connection.execute("SELECT * FROM jobs WHERE state = 'QUEUED' ORDER BY rowid LIMIT ?", (slots,)).fetchall()
            claimed = []
            for r in rows:
                if r["executor"] not in self._executors:
                    connection.execute("UPDATE jobs SET state = 'FAILED', reason = 'NO_EXECUTOR', finished_utc = ? WHERE job_id = ?",
                                       (_fmt(now), r["job_id"]))
                    continue
                connection.execute("UPDATE jobs SET state = 'RUNNING', started_utc = ? WHERE job_id = ?", (_fmt(now), r["job_id"]))
                claimed.append(r)
        for r in claimed:
            cancel = Event()
            thread = Thread(target=self._execute, args=(r["job_id"], r["executor"], r["task"], cancel),
                            name=f"suzka-subagent-{r['job_id'][4:12]}", daemon=True)
            with self._lock:
                self._running[r["job_id"]] = [thread, cancel, now + timedelta(seconds=r["timeout_s"])]
            thread.start()
            started += 1
        return started

    def _execute(self, job_id: str, executor: str, task: str, cancel: Event) -> None:
        try:
            self._run_job(job_id, executor, task, cancel)
        finally:
            with self._lock:
                self._running.pop(job_id, None)

    def _run_job(self, job_id: str, executor: str, task: str, cancel: Event) -> None:
        try:
            output = self._executors[executor](task, cancel)
        except Exception as error:  # class name only: an executor's message may echo the task
            _LOG.warning("sub-agent job %s failed: %s", job_id, type(error).__name__)
            self._finish(job_id, "FAILED", None, reason="EXECUTOR_ERROR")
            return
        bounded = bound_output(output, self._limits.max_output_bytes)
        if bounded is None:
            self._finish(job_id, "FAILED", None, reason="BAD_OUTPUT")
            return
        self._finish(job_id, "SUCCEEDED", (executor, *bounded))

    def _finish(self, job_id: str, state: str, result: tuple[str, str, bool] | None, reason: str | None = None) -> bool:
        """Compare-and-set RUNNING -> ``state``.  False (and nothing written) when the job was already cancelled, timed out
        or failed: a late result never revives it."""

        try:
            with self._write() as connection:
                now = _fmt(self._now())
                changed = connection.execute(
                    "UPDATE jobs SET state = ?, reason = ?, finished_utc = ? WHERE job_id = ? AND state = 'RUNNING'",
                    (state, reason, now, job_id)).rowcount
                if changed and result is not None:
                    executor, text, truncated = result
                    connection.execute(
                        "INSERT INTO candidates (job_id, executor, status, output, output_sha256, truncated, created_utc) "
                        "VALUES (?, ?, 'CANDIDATE', ?, ?, ?, ?)",
                        (job_id, executor, text, hashlib.sha256(text.encode("utf-8")).hexdigest(), int(truncated), now))
        except sqlite3.Error:
            _LOG.warning("sub-agent job %s could not be finished", job_id, exc_info=True)
            return False
        return bool(changed)

    def join(self, timeout: float = 5.0) -> None:
        """Wait for the running job threads (tests and teardown)."""

        with self._lock:
            threads = [entry[0] for entry in self._running.values()]
        for thread in threads:
            thread.join(timeout)


__all__ = ["BUILTIN_EXECUTORS", "Candidate", "Executor", "JobRow", "SubAgentLimits", "SubAgentRunner", "bound_output", "stub_executor"]
