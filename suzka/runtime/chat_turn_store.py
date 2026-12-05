"""R23 (#546, unit 23a-1): the durable index of chat turns, with a closed state machine.

One row per ATTEMPT of a client ``request_id`` (the latest attempt is the turn): its state (QUEUED -> RUNNING -> PREPARED -> COMPLETED, or FAILED / CANCELLED), the
runtime event and transaction that carry it, and a digest of the request.  It holds NO text: the user's message and the
reply live in the stores that already hold them (memory, experience, transcript); a result is found from the
``transaction_id`` (the episode id derives from it).

What the store guarantees, enforced by SQLite triggers and constraints (not by the callers):

* a ``request_id`` has one LIVE attempt at most; a second ``accept`` with the same digest returns it (an idempotent resend), with
  another digest it is ``IDEMPOTENCY_CONFLICT``.  After an attempt FAILED (it was never committed: that is what FAILED means) the
  same ``request_id`` and digest start the NEXT attempt; a COMPLETED or CANCELLED turn is final;
* only the closed transitions exist (QUEUED -> RUNNING | CANCELLED | FAILED; RUNNING -> PREPARED | CANCELLED | FAILED;
  PREPARED -> COMPLETED | FAILED) and a terminal row never changes again (a COMPLETED turn is never failed afterwards);
* identity, ``event_id`` and ``transaction_id`` are set once;
* PREPARED needs a transaction id and no pending cancel: a cancel that arrives first wins, one that arrives after
  PREPARED is ``TOO_LATE`` (decided in one transaction, so the two cannot both succeed);
* the state log is append-only while a turn is live.

A turn that was QUEUED or RUNNING when the process ended cannot be resumed (its handler died with the process); the start-up
pass is ``chat_turn_recovery.settle_from_journal``, which reads the Journal and is the ONLY way a turn is settled after a crash.
The store itself never fails a turn it has no evidence about: a PREPARED turn (handed to the transaction coordinator) fails
only with ``journal_confirmed=True``.

Every actor names the ATTEMPT it belongs to; an actor of an earlier attempt is ``STALE_ATTEMPT`` and moves nothing.
The invariant the callers keep: ``prepare`` precedes the coordinator's own preparation, so a RUNNING turn has never been
committed and a PREPARED one may have been."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Final

SCHEMA_VERSION: Final = 1
MAX_ATTEMPTS: Final = 20  # a request_id that has failed this often is a client bug: it must use a new id
_REQUEST_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_UUID: Final = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")
_EPISODE_ID: Final = re.compile(r"episode-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_EXPERIENCE_ID: Final = re.compile(r"experience-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class TurnState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PREPARED = "PREPARED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL: Final = frozenset({TurnState.COMPLETED, TurnState.FAILED, TurnState.CANCELLED})
TRANSITIONS: Final = {
    TurnState.QUEUED: frozenset({TurnState.RUNNING, TurnState.CANCELLED, TurnState.FAILED}),
    TurnState.RUNNING: frozenset({TurnState.PREPARED, TurnState.CANCELLED, TurnState.FAILED}),
    TurnState.PREPARED: frozenset({TurnState.COMPLETED, TurnState.FAILED}),
}
REASONS: Final = frozenset({
    "ACCEPTED", "STARTED", "PREPARED", "COMPLETED", "CANCELLED", "CANCEL_REQUESTED", "HANDLER_FAILED", "INTERRUPTED", "ABORTED", "ADMISSION_REFUSED", "REQUEST_REJECTED",
})
FAIL_REASONS: Final = frozenset({"HANDLER_FAILED", "INTERRUPTED", "ABORTED", "ADMISSION_REFUSED", "REQUEST_REJECTED"})


class ChatTurnRefusal(ValueError):
    """A closed refusal; ``code`` names it and ``detail`` never holds message text."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class ChatTurn:
    request_id: str
    attempt: int
    request_digest: str
    state: TurnState
    cancel_requested: bool
    event_id: str | None
    transaction_id: str | None
    reason: str
    episode_id: str | None
    experience_id: str | None
    created_utc: str
    updated_utc: str
    terminal_utc: str | None


def utc_now() -> datetime:
    return datetime.now(UTC)


def _statements() -> tuple[str, ...]:
    states = ",".join(f"'{state.value}'" for state in TurnState)
    reasons = ",".join(f"'{reason}'" for reason in sorted(REASONS))
    terminal = ",".join(f"'{state.value}'" for state in sorted(TERMINAL, key=str))
    allowed = " OR ".join(
        f"(OLD.state = '{old.value}' AND NEW.state IN ({','.join(repr(new.value) for new in sorted(news, key=str))}))"
        for old, news in TRANSITIONS.items()
    )
    return (
        f"""CREATE TABLE turns (
    request_id TEXT NOT NULL CHECK (length(request_id) BETWEEN 1 AND 128 AND request_id NOT GLOB '*[^A-Za-z0-9._:-]*'),
    attempt INTEGER NOT NULL CHECK (attempt BETWEEN 1 AND {MAX_ATTEMPTS}),
    request_digest TEXT NOT NULL CHECK (length(request_digest) = 64 AND request_digest NOT GLOB '*[^0-9a-f]*'),
    state TEXT NOT NULL CHECK (state IN ({states})),
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
    event_id TEXT UNIQUE CHECK (event_id IS NULL OR (length(event_id) = 36 AND event_id NOT GLOB '*[^0-9a-f-]*')),
    transaction_id TEXT UNIQUE CHECK (transaction_id IS NULL OR (length(transaction_id) = 36 AND transaction_id NOT GLOB '*[^0-9a-f-]*')),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    episode_id TEXT CHECK (episode_id IS NULL OR (length(episode_id) = 44 AND substr(episode_id, 1, 8) = 'episode-' AND substr(episode_id, 9) NOT GLOB '*[^0-9a-f-]*')),
    experience_id TEXT CHECK (experience_id IS NULL OR (length(experience_id) = 47 AND substr(experience_id, 1, 11) = 'experience-' AND substr(experience_id, 12) NOT GLOB '*[^0-9a-f-]*')),
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    terminal_utc TEXT,
    PRIMARY KEY (request_id, attempt),
    CHECK ((state IN ({terminal})) = (terminal_utc IS NOT NULL)),
    CHECK (state != 'QUEUED' OR (cancel_requested = 0 AND event_id IS NULL AND transaction_id IS NULL)),
    CHECK (state != 'RUNNING' OR (event_id IS NOT NULL AND transaction_id IS NULL)),
    CHECK (state NOT IN ('PREPARED', 'COMPLETED') OR (event_id IS NOT NULL AND transaction_id IS NOT NULL)),
    CHECK (state NOT IN ('PREPARED', 'COMPLETED') OR cancel_requested = 0),
    CHECK (state = 'COMPLETED' OR (episode_id IS NULL AND experience_id IS NULL))
) STRICT""",
        f"""CREATE TABLE turn_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL CHECK (to_state IN ({states})),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    at_utc TEXT NOT NULL,
    FOREIGN KEY (request_id, attempt) REFERENCES turns (request_id, attempt)
) STRICT""",
        "CREATE TRIGGER turn_events_no_update BEFORE UPDATE ON turn_events BEGIN SELECT RAISE(ABORT, 'turn events are append-only'); END",
        f"""CREATE TRIGGER turn_events_delete_only_when_terminal BEFORE DELETE ON turn_events
WHEN EXISTS (SELECT 1 FROM turns WHERE request_id = OLD.request_id AND attempt = OLD.attempt AND state NOT IN ({terminal}))
BEGIN SELECT RAISE(ABORT, 'a live turn''s events are never deleted'); END""",
        f"""CREATE TRIGGER turns_delete_only_when_terminal BEFORE DELETE ON turns
WHEN OLD.state NOT IN ({terminal})
BEGIN SELECT RAISE(ABORT, 'a live turn is never deleted'); END""",
        f"""CREATE TRIGGER turns_state_machine BEFORE UPDATE OF state ON turns
WHEN NEW.state IS NOT OLD.state AND NOT ({allowed})
BEGIN SELECT RAISE(ABORT, 'illegal turn state transition'); END""",
        """CREATE TRIGGER turns_identity_is_fixed BEFORE UPDATE ON turns
WHEN NEW.request_id IS NOT OLD.request_id OR NEW.attempt IS NOT OLD.attempt OR NEW.request_digest IS NOT OLD.request_digest OR NEW.created_utc IS NOT OLD.created_utc
BEGIN SELECT RAISE(ABORT, 'a turn''s identity never changes'); END""",
        """CREATE TRIGGER turns_links_are_set_once BEFORE UPDATE ON turns
WHEN (OLD.event_id IS NOT NULL AND NEW.event_id IS NOT OLD.event_id) OR (OLD.transaction_id IS NOT NULL AND NEW.transaction_id IS NOT OLD.transaction_id)
    OR (OLD.episode_id IS NOT NULL AND NEW.episode_id IS NOT OLD.episode_id) OR (OLD.experience_id IS NOT NULL AND NEW.experience_id IS NOT OLD.experience_id)
BEGIN SELECT RAISE(ABORT, 'event, transaction and result ids are set once'); END""",
        f"""CREATE TRIGGER turns_terminal_is_final BEFORE UPDATE ON turns
WHEN OLD.state IN ({terminal})
BEGIN SELECT RAISE(ABORT, 'a terminal turn never changes'); END""",
        """CREATE TRIGGER turns_cancel_only_while_running BEFORE UPDATE OF cancel_requested ON turns
WHEN NEW.cancel_requested = 1 AND OLD.cancel_requested = 0 AND OLD.state != 'RUNNING'
BEGIN SELECT RAISE(ABORT, 'a cancel can only be requested of a running turn'); END""",
        """CREATE TRIGGER turns_cancel_flag_is_one_way BEFORE UPDATE OF cancel_requested ON turns
WHEN OLD.cancel_requested = 1 AND NEW.cancel_requested = 0
BEGIN SELECT RAISE(ABORT, 'a requested cancel is never withdrawn'); END""",
        """CREATE TRIGGER turns_prepare_needs_no_pending_cancel BEFORE UPDATE ON turns
WHEN NEW.state = 'PREPARED' AND (NEW.cancel_requested = 1 OR OLD.cancel_requested = 1)
BEGIN SELECT RAISE(ABORT, 'a cancelled turn cannot be prepared'); END""",
        """CREATE TRIGGER turns_first_attempt_is_the_first BEFORE INSERT ON turns
WHEN NEW.attempt = 1 AND EXISTS (SELECT 1 FROM turns WHERE request_id = NEW.request_id)
BEGIN SELECT RAISE(ABORT, 'a request already has attempts'); END""",
        """CREATE TRIGGER turns_next_attempt_only_after_a_failure BEFORE INSERT ON turns
WHEN NEW.attempt > 1 AND NOT EXISTS (
    SELECT 1 FROM turns WHERE request_id = NEW.request_id AND attempt = NEW.attempt - 1 AND state = 'FAILED' AND request_digest = NEW.request_digest)
BEGIN SELECT RAISE(ABORT, 'a new attempt follows a failed attempt of the same request'); END""",
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


def _schema_of(connection: sqlite3.Connection) -> dict[str, str]:
    """Every table, index and trigger of a database, as name -> its CREATE text."""

    return {name: sql for name, sql in connection.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")}


_REFERENCE: dict[str, str] = {}


def _reference_schema() -> dict[str, str]:
    """The schema this version creates, built once in memory: an existing store must match it exactly (a dropped trigger or a
    loosened constraint is as bad as a foreign file)."""

    if not _REFERENCE:
        with closing(sqlite3.connect(":memory:")) as scratch:
            for statement in _statements():
                scratch.execute(statement)
            _REFERENCE.update(_schema_of(scratch))
    return _REFERENCE


def is_episode_id(value: object) -> bool:
    return type(value) is str and _EPISODE_ID.fullmatch(value) is not None


def is_experience_id(value: object) -> bool:
    return type(value) is str and _EXPERIENCE_ID.fullmatch(value) is not None


class ChatTurnStore:
    """The turn index.  Every method opens, uses and closes its own connection (no state shared between threads)."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] = utc_now) -> None:
        self.path = path
        self._clock = clock
        if path.is_symlink():
            raise ChatTurnRefusal("STORE_INVALID", "the turn store must not be a symlink")
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))  # private from the first byte (never widened by the umask)
        os.chmod(path, 0o600)
        # Look at the file BEFORE anything is written to it (no WAL switch on a file that is then refused).
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30.0)) as probe:
                version = probe.execute("PRAGMA user_version").fetchone()[0]
                existing = _schema_of(probe)
        except sqlite3.DatabaseError as error:
            raise ChatTurnRefusal("STORE_INVALID", "the file is not a turn store database") from error
        if version == SCHEMA_VERSION and existing != _reference_schema():
            raise ChatTurnRefusal("STORE_INVALID", "the database is not this store's schema (a table, trigger or constraint differs)")
        if version not in (0, SCHEMA_VERSION):
            raise ChatTurnRefusal("STORE_INVALID", "unsupported turn store schema")
        if version == 0 and existing:
            raise ChatTurnRefusal("STORE_INVALID", "the file is a database that is not a turn store")
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")  # one writer: a second first start waits, then sees the schema
                if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                    if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                        raise ChatTurnRefusal("STORE_INVALID", "the file is a database that is not a turn store")
                    for statement in _statements():
                        connection.execute(statement)
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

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
        """``PRAGMA journal_mode = WAL`` does not wait for the busy timeout (the first start of two processes at once):
        retry for a few seconds (see ``JobStore._enable_wal``)."""

        for _attempt in range(200):
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as error:
                busy = getattr(error, "sqlite_errorname", "") in ("SQLITE_BUSY", "SQLITE_LOCKED") or "locked" in str(error) or "busy" in str(error)
                if not busy:
                    raise
                time.sleep(0.05)
        connection.execute("PRAGMA journal_mode = WAL")

    def _now(self) -> str:
        return self._clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _turn(row: sqlite3.Row) -> ChatTurn:
        return ChatTurn(
            row["request_id"], row["attempt"], row["request_digest"], TurnState(row["state"]), bool(row["cancel_requested"]), row["event_id"],
            row["transaction_id"], row["reason"], row["episode_id"], row["experience_id"], row["created_utc"], row["updated_utc"], row["terminal_utc"],
        )

    @staticmethod
    def _check_id(value: object, pattern: re.Pattern[str], what: str) -> str:
        if type(value) is not str or not pattern.fullmatch(value):
            raise ChatTurnRefusal("REQUEST_INVALID", f"{what} form")
        return value

    def _locked(self, work: Callable[[sqlite3.Connection], ChatTurn | list[ChatTurn] | int]) -> ChatTurn | list[ChatTurn] | int:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                result = work(connection)
                connection.execute("COMMIT")
                return result
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def _row(self, connection: sqlite3.Connection, request_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM turns WHERE request_id = ? ORDER BY attempt DESC LIMIT 1", (request_id,)).fetchone()
        if row is None:
            raise ChatTurnRefusal("NOT_FOUND", "no such turn")
        return row

    def _latest(self, connection: sqlite3.Connection, request_id: str, attempt: int) -> sqlite3.Row:
        """The live row of ``request_id``, for an actor that names the ATTEMPT it belongs to.  An actor of an earlier attempt (a
        late callback, a stale handler) is ``STALE_ATTEMPT``: it must never move the attempt that replaced its own."""

        if type(attempt) is not int or attempt < 1:
            raise ChatTurnRefusal("REQUEST_INVALID", "attempt form")
        row = self._row(connection, request_id)
        if row["attempt"] != attempt:
            raise ChatTurnRefusal("STALE_ATTEMPT", f"attempt {attempt} was replaced by attempt {row['attempt']}")
        return row

    def _move(self, connection: sqlite3.Connection, request_id: str, new: TurnState, reason: str, **fields: object) -> ChatTurn:
        """One state change and its log line, in the caller's transaction.  Illegal moves are refused by the triggers."""

        old = self._row(connection, request_id)
        if old["state"] == new.value:
            raise ChatTurnRefusal("ILLEGAL_TRANSITION", f"the turn is already {new.value}")
        now = self._now()
        assignments = ["state = ?", "reason = ?", "updated_utc = ?", "terminal_utc = ?"]
        values: list[object] = [new.value, reason, now, now if new in TERMINAL else None]
        for column, value in fields.items():
            assignments.append(f"{column} = ?")
            values.append(value)
        try:
            connection.execute(f"UPDATE turns SET {', '.join(assignments)} WHERE request_id = ? AND attempt = ?", (*values, request_id, old["attempt"]))
        except sqlite3.IntegrityError as error:
            if "UNIQUE" in str(error):
                raise ChatTurnRefusal("LINK_CONFLICT", "that event or transaction id belongs to another turn") from error
            raise ChatTurnRefusal("ILLEGAL_TRANSITION", f"{old['state']} -> {new.value}: {str(error)[:80]}") from error
        connection.execute(
            "INSERT INTO turn_events (request_id, attempt, from_state, to_state, reason, at_utc) VALUES (?, ?, ?, ?, ?, ?)",
            (request_id, old["attempt"], old["state"], new.value, reason, now),
        )
        return self._turn(self._row(connection, request_id))

    # ------------------------------------------------------------------ the lifecycle

    def accept(self, request_id: str, request_digest: str) -> tuple[ChatTurn, bool]:
        """Record a QUEUED turn.  The same ``request_id`` and digest returns the latest attempt (``created`` False) unless that
        attempt FAILED: then the next attempt starts (``created`` True).  The same id with another digest is
        ``IDEMPOTENCY_CONFLICT``.  A COMPLETED or CANCELLED turn is final (a resend gets it back)."""

        self._check_id(request_id, _REQUEST_ID, "request_id")
        self._check_id(request_digest, _DIGEST, "request_digest")
        with self._connect() as connection:  # the lookup and the insert in ONE transaction: no race on the id
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT * FROM turns WHERE request_id = ? ORDER BY attempt DESC LIMIT 1", (request_id,)).fetchone()
                if row is not None and row["request_digest"] != request_digest:
                    raise ChatTurnRefusal("IDEMPOTENCY_CONFLICT", "that request_id was used for another request")
                if row is not None and TurnState(row["state"]) is not TurnState.FAILED:
                    turn, created = self._turn(row), False
                else:
                    attempt = 1 if row is None else row["attempt"] + 1
                    if attempt > MAX_ATTEMPTS:
                        raise ChatTurnRefusal("TOO_MANY_ATTEMPTS", "this request_id has failed too many times: use a new one")
                    now = self._now()
                    connection.execute(
                        "INSERT INTO turns (request_id, attempt, request_digest, state, cancel_requested, reason, created_utc, updated_utc) "
                        "VALUES (?, ?, ?, 'QUEUED', 0, 'ACCEPTED', ?, ?)", (request_id, attempt, request_digest, now, now),
                    )
                    connection.execute(
                        "INSERT INTO turn_events (request_id, attempt, from_state, to_state, reason, at_utc) VALUES (?, ?, NULL, 'QUEUED', 'ACCEPTED', ?)",
                        (request_id, attempt, now),
                    )
                    turn, created = self._turn(self._row(connection, request_id)), True
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        return turn, created

    def get(self, request_id: str) -> ChatTurn | None:
        self._check_id(request_id, _REQUEST_ID, "request_id")
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM turns WHERE request_id = ? ORDER BY attempt DESC LIMIT 1", (request_id,)).fetchone()
        return None if row is None else self._turn(row)

    def start(self, request_id: str, attempt: int, event_id: str) -> ChatTurn:
        """QUEUED -> RUNNING, binding the runtime event.  A turn cancelled while it waited is not QUEUED any more:
        ``ILLEGAL_TRANSITION`` (the handler then leaves without calling the model)."""

        self._check_id(event_id, _UUID, "event_id")
        self._check_id(request_id, _REQUEST_ID, "request_id")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._latest(connection, request_id, attempt)
            if TurnState(row["state"]) is TurnState.RUNNING and row["event_id"] == event_id:
                return self._turn(row)  # the same start again: nothing to write
            return self._move(connection, request_id, TurnState.RUNNING, "STARTED", event_id=event_id)

        return self._locked(work)  # type: ignore[return-value]

    def request_cancel(self, request_id: str) -> ChatTurn:
        """QUEUED -> CANCELLED at once; RUNNING gets ``cancel_requested`` (the handler settles it at its next checkpoint);
        an already CANCELLED turn is returned as it is; PREPARED / COMPLETED / FAILED is ``TOO_LATE``."""

        self._check_id(request_id, _REQUEST_ID, "request_id")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._row(connection, request_id)
            state = TurnState(row["state"])
            if state is TurnState.CANCELLED:
                return self._turn(row)
            if state is TurnState.QUEUED:
                return self._move(connection, request_id, TurnState.CANCELLED, "CANCELLED")
            if state is TurnState.RUNNING:
                if not row["cancel_requested"]:
                    now = self._now()
                    connection.execute("UPDATE turns SET cancel_requested = 1, updated_utc = ? WHERE request_id = ? AND attempt = ?", (now, request_id, row["attempt"]))
                    connection.execute(
                        "INSERT INTO turn_events (request_id, attempt, from_state, to_state, reason, at_utc) VALUES (?, ?, 'RUNNING', 'RUNNING', 'CANCEL_REQUESTED', ?)",
                        (request_id, row["attempt"], now),
                    )
                return self._turn(self._row(connection, request_id))
            raise ChatTurnRefusal("TOO_LATE", f"the turn is {state.value}")

        return self._locked(work)  # type: ignore[return-value]

    def cancel_pending(self, request_id: str, attempt: int) -> bool:
        """Whether the handler of this ATTEMPT should stop at its checkpoint: a cancel was requested, the turn is CANCELLED, or
        the attempt was replaced / is unknown (a stale handler stops too)."""

        turn = self.get(request_id)
        return turn is None or turn.attempt != attempt or turn.cancel_requested or turn.state is TurnState.CANCELLED

    def settle_cancelled(self, request_id: str, attempt: int) -> ChatTurn:
        """RUNNING (cancel requested) -> CANCELLED, from the handler's checkpoint."""

        self._check_id(request_id, _REQUEST_ID, "request_id")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._latest(connection, request_id, attempt)
            if TurnState(row["state"]) is TurnState.CANCELLED:
                return self._turn(row)
            if not row["cancel_requested"]:
                raise ChatTurnRefusal("ILLEGAL_TRANSITION", "no cancel was requested")
            return self._move(connection, request_id, TurnState.CANCELLED, "CANCELLED")

        return self._locked(work)  # type: ignore[return-value]

    def prepare(self, request_id: str, attempt: int, transaction_id: str) -> ChatTurn:
        """RUNNING -> PREPARED, binding the transaction.  Refused (``CANCEL_REQUESTED``) if a cancel got there first; after
        this point a cancel is ``TOO_LATE``.  Idempotent for the same transaction."""

        self._check_id(request_id, _REQUEST_ID, "request_id")
        self._check_id(transaction_id, _UUID, "transaction_id")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._latest(connection, request_id, attempt)
            if TurnState(row["state"]) is TurnState.PREPARED and row["transaction_id"] == transaction_id:
                return self._turn(row)
            if row["cancel_requested"]:
                raise ChatTurnRefusal("CANCEL_REQUESTED", "a cancel arrived before the turn was prepared")
            return self._move(connection, request_id, TurnState.PREPARED, "PREPARED", transaction_id=transaction_id)

        return self._locked(work)  # type: ignore[return-value]

    def complete(self, request_id: str, attempt: int, transaction_id: str, *, episode_id: str | None = None,
                 experience_id: str | None = None) -> ChatTurn:
        """PREPARED -> COMPLETED.  Idempotent for the same transaction (a finalize that runs twice, or a reconcile).

        ``episode_id`` / ``experience_id`` are the IDS of what the turn committed (no text: the reply is read from the memory
        store by that id).  They are recorded with the completion, once; a repeat call returns the row as it is."""

        self._check_id(request_id, _REQUEST_ID, "request_id")
        self._check_id(transaction_id, _UUID, "transaction_id")
        if episode_id is not None:
            self._check_id(episode_id, _EPISODE_ID, "episode_id")
        if experience_id is not None:
            self._check_id(experience_id, _EXPERIENCE_ID, "experience_id")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._latest(connection, request_id, attempt)
            if row["transaction_id"] != transaction_id:
                raise ChatTurnRefusal("TRANSACTION_MISMATCH", "the turn belongs to another transaction")
            if TurnState(row["state"]) is TurnState.COMPLETED:
                return self._turn(row)
            return self._move(connection, request_id, TurnState.COMPLETED, "COMPLETED", episode_id=episode_id, experience_id=experience_id)

        return self._locked(work)  # type: ignore[return-value]

    def fail(self, request_id: str, attempt: int, reason: str, *, journal_confirmed: bool = False) -> ChatTurn:
        """Any live turn -> FAILED.  FAILED means "never committed": a resend may then start the next attempt, so the store
        only fails what cannot have committed.  A QUEUED turn never ran and a RUNNING one has handed nothing to the
        coordinator yet, so both may fail on the caller's word.  A PREPARED turn HAS been handed over: it fails only with
        ``journal_confirmed=True`` (the caller read the Journal and it says NOT_COMMITTED), else ``EVIDENCE_REQUIRED``.
        A turn already FAILED is returned as it is; COMPLETED / CANCELLED is ``ILLEGAL_TRANSITION``."""

        self._check_id(request_id, _REQUEST_ID, "request_id")
        if reason not in FAIL_REASONS:
            raise ChatTurnRefusal("REQUEST_INVALID", "unknown failure reason")

        def work(connection: sqlite3.Connection) -> ChatTurn:
            row = self._latest(connection, request_id, attempt)
            state = TurnState(row["state"])
            if state is TurnState.FAILED:
                return self._turn(row)
            if state is TurnState.PREPARED and not journal_confirmed:
                raise ChatTurnRefusal("EVIDENCE_REQUIRED", "a prepared turn fails only on the Journal's word")
            return self._move(connection, request_id, TurnState.FAILED, reason)

        return self._locked(work)  # type: ignore[return-value]

    # ------------------------------------------------------------------ retention and reading

    def unfinished(self) -> list[ChatTurn]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM turns WHERE state NOT IN ('COMPLETED', 'FAILED', 'CANCELLED') ORDER BY created_utc, request_id").fetchall()
        return [self._turn(row) for row in rows]

    def events(self, request_id: str, attempt: int | None = None) -> list[tuple[str | None, str, str]]:
        """The state log of a request (every attempt, in order) or of one ``attempt``."""

        self._check_id(request_id, _REQUEST_ID, "request_id")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT from_state, to_state, reason FROM turn_events WHERE request_id = ?" + ("" if attempt is None else " AND attempt = ?") + " ORDER BY seq",
                (request_id,) if attempt is None else (request_id, attempt),
            ).fetchall()
        return [(row["from_state"], row["to_state"], row["reason"]) for row in rows]

    def purge_terminal_before(self, cutoff: datetime) -> int:
        """Retention: delete the TERMINAL turns (every attempt, and the log) whose latest attempt ended before ``cutoff``.  Live turns are never deleted
        (the triggers refuse).  Returns how many turns were deleted.

        The retention window IS the idempotency window: once a turn is purged its ``request_id`` can be accepted as new.
        ``cutoff`` must be timezone-aware (a naive one is refused)."""

        if cutoff.tzinfo is None:
            raise ChatTurnRefusal("REQUEST_INVALID", "the retention cutoff must be timezone-aware")
        stamp = cutoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        def work(connection: sqlite3.Connection) -> int:
            ids = [row["request_id"] for row in connection.execute(
                "SELECT request_id FROM turns AS t WHERE attempt = (SELECT max(attempt) FROM turns WHERE request_id = t.request_id) "
                "AND terminal_utc IS NOT NULL AND terminal_utc < ?", (stamp,))]
            for request_id in ids:
                connection.execute("DELETE FROM turn_events WHERE request_id = ?", (request_id,))
                connection.execute("DELETE FROM turns WHERE request_id = ?", (request_id,))
            return len(ids)

        return self._locked(work)  # type: ignore[return-value]


__all__ = ["ChatTurn", "ChatTurnRefusal", "ChatTurnStore", "TurnState", "TERMINAL", "TRANSITIONS", "is_episode_id", "is_experience_id"]
