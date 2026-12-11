"""Delegation S1 (#430): the persistent ledger of one-shot delegations, their events and their notifications.

A private SQLite file of its own (not the Journal, not AgentState, not the R19 Outbox).  It holds ids, closed states,
times and the Human's own short ``label``; it never holds anything the model said.  The state machine is the one of
``contracts`` and is enforced twice: by ``step`` in code and by triggers in the schema.

* ``register`` writes REQUESTED -> ARMED in one transaction; the same idempotency key with the same request returns
  the same delegation, with another request it is ``IDEMPOTENCY_CONFLICT``.
* Claim before fire: ``claim`` (ARMED -> CLAIMED) is its own transaction and is a compare-and-set, so of two firers
  exactly one wins and a cancelled delegation can no longer be claimed.  ``fire`` (CLAIMED -> FIRED plus the
  ``notifications`` row, one transaction) follows.  ``recover`` after a restart FAILs every CLAIMED delegation: its
  outcome is unknown and it is never fired again.
* ``notifications`` is what the Human reads.  One row per delegation at most (UNIQUE); the only update allowed is
  ``acked_utc`` going from NULL to a time.  Rows are never deleted.
* Events are append-only.  Times are UTC, ``...Z`` strings; the clock is injected.

S2 (recurring schedules).  A ``schedules`` row is the parent: a recurrence spec (see ``recurrence``), a late window and
``next_due_utc``, the first occurrence not yet materialized.  Each occurrence is an ordinary delegation row (kind
OCCURRENCE) that goes through the very same claim / fire / expire, so nothing below this paragraph changes for it.

* Materializing (inside ``sweep``, one write transaction): when ``next_due_utc <= now`` the occurrence row is inserted
  ARMED and ``next_due_utc`` advances to the first occurrence after ``now``, atomically.  Rows are unique per
  (schedule, occurrence time), so a restart or a second process cannot make the same occurrence twice.
* Missed-fire policy: after downtime several occurrences may be due.  Only the LATEST is materialized (it fires if it
  is still inside its late window, else it expires like any late delegation) and ``skipped`` on its row, and on its
  notification, says how many earlier ones were dropped.  There is never a catch-up burst, and the next occurrence is
  computed from ``now``.
* ``cancel_schedule`` stops all future occurrences and cancels the ARMED ones; one already CLAIMED is not recalled (the
  fire wins, as for a one-shot).  A SQL trigger refuses an occurrence of a cancelled schedule.
* Clock: a regressed reading materializes nothing.  When the high-water mark heals itself after a far-behind reading
  (a poisoned future mark), a schedule whose ``next_due_utc`` is later than its real next occurrence is re-anchored to
  that occurrence, so one far-future reading cannot silence a schedule.
* A schedule that cannot be computed (unknown zone, a reading past the supported years) is skipped for that sweep and
  logged once; it never blocks other schedules, one-shots or the clock mark.

Known limits.  (1) A far-future clock reading materializes (and may fire or expire) that reading's occurrence; the
already-materialized row for that occurrence time then suppresses the real one if the clock later returns, so one
occurrence per schedule can be lost or fired early, and it is never fired again.  (2) The missed-occurrence count is
capped at ``recurrence.MAX_CATCHUP_STEPS`` (100,000 daily / weekly steps), so after a gap of centuries the occurrence
chosen is not the true latest one and simply EXPIRES (no notification).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
import os
import re
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Final

from suzka.delegation.recurrence import (
    ALL_WEEKDAYS,
    MAX_INTERVAL_SECONDS,
    Recurrence,
    RecurrenceSpec,
    first_occurrence,
    latest_due,
)
from suzka.delegation.contracts import (
    SCHEMA_VERSION as ENVELOPE_VERSION,
    MAX_LABEL,
    TRANSITIONS,
    Action,
    ContractRefusal,
    DelegationEnvelope,
    Due,
    Event,
    Kind,
    Reason,
    Requester,
    State,
    judge_due,
    step,
)

_LOG = logging.getLogger(__name__)
SCHEMA_VERSION: Final = 2  # 2 = S2 (schedules, occurrence columns); an S1 file is refused, never migrated
_KEY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"
BUSY_TIMEOUT_S: Final = 5.0  # short, so stop() never waits long behind a locked file
MAX_REGRESSION: Final = timedelta(hours=1)  # a clock further behind than this is a reset, not a small step back
HIGH_WATER_STEP: Final = timedelta(seconds=30)  # the high-water mark is rewritten at most this often when nothing is due
MAX_ACTIVE_SCHEDULES: Final = 100
MAX_LATE_WINDOW_SECONDS: Final = 7 * 86400


def utc_now() -> datetime:
    return datetime.now(UTC)


def _fmt(value: datetime) -> str:
    return value.astimezone(UTC).strftime(_FORMAT)


def _parse(text: str) -> datetime:
    return datetime.strptime(text, _FORMAT).replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class DelegationRow:
    delegation_id: str
    idempotency_key: str
    fire_at: datetime
    expires_at: datetime
    label: str
    state: State
    reason: Reason
    created_utc: str
    updated_utc: str
    schedule_id: str | None = None  # S2: the parent schedule of an OCCURRENCE
    skipped: int = 0  # S2: occurrences dropped before this one (missed-fire policy)


@dataclass(frozen=True, slots=True)
class Notification:
    notification_id: int
    delegation_id: str
    label: str
    created_utc: str
    acked_utc: str | None
    schedule_id: str | None = None
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class ScheduleRow:
    schedule_id: str
    idempotency_key: str
    spec: RecurrenceSpec
    late_window_seconds: int
    label: str
    state: str  # ACTIVE | CANCELLED
    next_due: datetime
    created_utc: str
    updated_utc: str


@dataclass(frozen=True, slots=True)
class Sweep:
    due: tuple[str, ...]  # ARMED delegations that are due and should be claimed now
    expired: int
    clock_regressed: bool
    scheduled: int = 0  # S2: occurrences materialized by this sweep


_TRIGGER_NAME = re.compile(r"^\s*CREATE TRIGGER (\w+)\b")


def _expected_triggers() -> frozenset[str]:
    """The names of every trigger ``_statements`` creates (the set an opened ledger must carry)."""

    return frozenset(m.group(1) for s in _statements() if (m := _TRIGGER_NAME.match(s)))


def _statements() -> tuple[str, ...]:
    states = ",".join(f"'{s.value}'" for s in State)
    reasons = ",".join(f"'{r.value}'" for r in Reason)
    allowed = " OR ".join(
        f"(OLD.state = '{old.value}' AND NEW.state IN ({','.join(repr(n.value) for n in sorted(news, key=str))}))"
        for old, news in TRANSITIONS.items() if news
    )
    pairs = " OR ".join(
        f"(NEW.from_state = '{old.value}' AND NEW.to_state IN ({','.join(repr(n.value) for n in sorted(news, key=str))}))"
        for old, news in TRANSITIONS.items() if news
    )
    kinds = ",".join(f"'{r.value}'" for r in Recurrence)
    return (
        f"""CREATE TABLE schedules (
    schedule_id TEXT PRIMARY KEY NOT NULL CHECK (length(schedule_id) = 36 AND schedule_id GLOB 'sch-[0-9a-f]*'),
    idempotency_key TEXT NOT NULL UNIQUE CHECK (length(idempotency_key) BETWEEN 1 AND 128),
    recurrence TEXT NOT NULL CHECK (recurrence IN ({kinds})),
    interval_seconds INTEGER,
    anchor_utc TEXT,
    tz TEXT,
    local_time TEXT,
    weekdays INTEGER NOT NULL CHECK (weekdays BETWEEN 1 AND {ALL_WEEKDAYS}),
    late_window_seconds INTEGER NOT NULL CHECK (late_window_seconds BETWEEN 1 AND {MAX_LATE_WINDOW_SECONDS}),
    label TEXT NOT NULL CHECK (length(label) <= 120),
    state TEXT NOT NULL CHECK (state IN ('ACTIVE', 'CANCELLED')),
    next_due_utc TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    CHECK ((recurrence = 'INTERVAL' AND interval_seconds BETWEEN 60 AND {MAX_INTERVAL_SECONDS} AND anchor_utc IS NOT NULL
            AND tz IS NULL AND local_time IS NULL AND weekdays = {ALL_WEEKDAYS})
        OR (recurrence IN ('DAILY', 'WEEKLY') AND interval_seconds IS NULL AND anchor_utc IS NULL AND tz IS NOT NULL
            AND local_time IS NOT NULL AND length(local_time) = 5 AND (recurrence = 'WEEKLY' OR weekdays = {ALL_WEEKDAYS})))
) STRICT""",
        f"""CREATE TABLE delegations (
    delegation_id TEXT PRIMARY KEY NOT NULL CHECK (length(delegation_id) = 36 AND delegation_id GLOB 'dlg-[0-9a-f]*'),
    idempotency_key TEXT NOT NULL UNIQUE CHECK (length(idempotency_key) BETWEEN 1 AND 128),
    kind TEXT NOT NULL CHECK (kind IN ('{Kind.ONE_SHOT.value}', '{Kind.OCCURRENCE.value}')),
    requester TEXT NOT NULL CHECK (requester IN ('{Requester.HUMAN.value}')),
    action TEXT NOT NULL CHECK (action IN ('{Action.NOTIFY.value}')),
    fire_at TEXT NOT NULL,
    expires_at TEXT NOT NULL CHECK (expires_at >= fire_at),
    label TEXT NOT NULL CHECK (length(label) <= 120),
    schema_version INTEGER NOT NULL CHECK (schema_version = {ENVELOPE_VERSION}),
    state TEXT NOT NULL CHECK (state IN ({states})),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    schedule_id TEXT REFERENCES schedules (schedule_id),
    occurrence_utc TEXT,
    skipped INTEGER NOT NULL DEFAULT 0 CHECK (skipped >= 0),
    CHECK ((kind = 'ONE_SHOT' AND schedule_id IS NULL AND occurrence_utc IS NULL AND skipped = 0)
        OR (kind = 'OCCURRENCE' AND schedule_id IS NOT NULL AND occurrence_utc IS NOT NULL AND occurrence_utc = fire_at))
) STRICT""",
        "CREATE UNIQUE INDEX delegations_one_per_occurrence ON delegations (schedule_id, occurrence_utc)",
        f"""CREATE TABLE delegation_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    delegation_id TEXT NOT NULL REFERENCES delegations (delegation_id),
    from_state TEXT,
    to_state TEXT NOT NULL CHECK (to_state IN ({states})),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    at_utc TEXT NOT NULL
) STRICT""",
        """CREATE TABLE notifications (
    notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
    delegation_id TEXT NOT NULL UNIQUE REFERENCES delegations (delegation_id),
    kind TEXT NOT NULL CHECK (kind IN ('TRIGGER_FIRED', 'SCHEDULE_FIRED')),
    label TEXT NOT NULL CHECK (length(label) <= 120),
    created_utc TEXT NOT NULL,
    acked_utc TEXT,
    schedule_id TEXT,
    skipped INTEGER NOT NULL DEFAULT 0 CHECK (skipped >= 0)
) STRICT""",
        "CREATE TABLE clock_seen (id INTEGER PRIMARY KEY CHECK (id = 1), last_seen_utc TEXT NOT NULL) STRICT",
        """CREATE TRIGGER delegations_born_requested BEFORE INSERT ON delegations
WHEN NEW.state IS NOT 'REQUESTED' OR NEW.reason IS NOT 'REQUESTED'
BEGIN SELECT RAISE(ABORT, 'a delegation starts REQUESTED'); END""",
        f"""CREATE TRIGGER delegation_events_valid BEFORE INSERT ON delegation_events
WHEN NOT (
    (NEW.from_state IS NULL AND NEW.to_state = 'REQUESTED' AND NOT EXISTS (SELECT 1 FROM delegation_events WHERE delegation_id = NEW.delegation_id))
    OR (NEW.from_state IS NOT NULL AND ({pairs})
        AND NEW.to_state = (SELECT state FROM delegations WHERE delegation_id = NEW.delegation_id)
        AND NEW.from_state = (SELECT to_state FROM delegation_events WHERE delegation_id = NEW.delegation_id ORDER BY seq DESC LIMIT 1))
)
BEGIN SELECT RAISE(ABORT, 'an event must be a legal, in-order move of its delegation'); END""",
        """CREATE TRIGGER delegations_reason_follows_state BEFORE UPDATE ON delegations
WHEN NEW.reason IS NOT OLD.reason AND NEW.state IS OLD.state
BEGIN SELECT RAISE(ABORT, 'a reason changes only with a state move'); END""",
        """CREATE TRIGGER delegations_claim_before_deadline BEFORE UPDATE OF state ON delegations
WHEN NEW.state = 'CLAIMED' AND NEW.updated_utc > NEW.expires_at
BEGIN SELECT RAISE(ABORT, 'a delegation past its deadline cannot be claimed'); END""",
        """CREATE TRIGGER notifications_only_after_fire BEFORE INSERT ON notifications
WHEN NOT EXISTS (SELECT 1 FROM delegations WHERE delegation_id = NEW.delegation_id AND state = 'FIRED')
BEGIN SELECT RAISE(ABORT, 'a notification needs a FIRED delegation'); END""",
        "CREATE TRIGGER delegation_events_no_update BEFORE UPDATE ON delegation_events BEGIN SELECT RAISE(ABORT, 'events are append-only'); END",
        "CREATE TRIGGER delegation_events_no_delete BEFORE DELETE ON delegation_events BEGIN SELECT RAISE(ABORT, 'events are append-only'); END",
        "CREATE TRIGGER delegations_no_delete BEFORE DELETE ON delegations BEGIN SELECT RAISE(ABORT, 'delegations are never deleted'); END",
        f"""CREATE TRIGGER delegations_state_machine BEFORE UPDATE OF state ON delegations
WHEN NEW.state IS NOT OLD.state AND NOT ({allowed})
BEGIN SELECT RAISE(ABORT, 'illegal delegation state transition'); END""",
        """CREATE TRIGGER delegations_identity_is_fixed BEFORE UPDATE ON delegations
WHEN NEW.delegation_id IS NOT OLD.delegation_id OR NEW.idempotency_key IS NOT OLD.idempotency_key OR NEW.kind IS NOT OLD.kind
    OR NEW.requester IS NOT OLD.requester OR NEW.action IS NOT OLD.action OR NEW.fire_at IS NOT OLD.fire_at
    OR NEW.expires_at IS NOT OLD.expires_at OR NEW.label IS NOT OLD.label OR NEW.created_utc IS NOT OLD.created_utc
    OR NEW.schedule_id IS NOT OLD.schedule_id OR NEW.occurrence_utc IS NOT OLD.occurrence_utc OR NEW.skipped IS NOT OLD.skipped
BEGIN SELECT RAISE(ABORT, 'a delegation''s request never changes'); END""",
        """CREATE TRIGGER delegations_terminal_is_final BEFORE UPDATE ON delegations
WHEN OLD.state IN ('NOTIFIED', 'CANCELLED', 'EXPIRED', 'FAILED')
BEGIN SELECT RAISE(ABORT, 'a terminal delegation never changes'); END""",
        "CREATE TRIGGER notifications_no_delete BEFORE DELETE ON notifications BEGIN SELECT RAISE(ABORT, 'notifications are never deleted'); END",
        """CREATE TRIGGER notifications_only_ack BEFORE UPDATE ON notifications
WHEN NEW.notification_id IS NOT OLD.notification_id OR NEW.delegation_id IS NOT OLD.delegation_id OR NEW.kind IS NOT OLD.kind
    OR NEW.label IS NOT OLD.label OR NEW.created_utc IS NOT OLD.created_utc OR NEW.schedule_id IS NOT OLD.schedule_id
    OR NEW.skipped IS NOT OLD.skipped OR OLD.acked_utc IS NOT NULL OR NEW.acked_utc IS NULL
BEGIN SELECT RAISE(ABORT, 'a notification can only be acknowledged, once'); END""",
        """CREATE TRIGGER schedules_born_active BEFORE INSERT ON schedules
WHEN NEW.state IS NOT 'ACTIVE'
BEGIN SELECT RAISE(ABORT, 'a schedule starts ACTIVE'); END""",
        "CREATE TRIGGER schedules_no_delete BEFORE DELETE ON schedules BEGIN SELECT RAISE(ABORT, 'schedules are never deleted'); END",
        """CREATE TRIGGER schedules_cancelled_is_final BEFORE UPDATE ON schedules
WHEN OLD.state = 'CANCELLED'
BEGIN SELECT RAISE(ABORT, 'a cancelled schedule never changes'); END""",
        """CREATE TRIGGER schedules_only_cursor_and_cancel BEFORE UPDATE ON schedules
WHEN NEW.schedule_id IS NOT OLD.schedule_id OR NEW.idempotency_key IS NOT OLD.idempotency_key OR NEW.recurrence IS NOT OLD.recurrence
    OR NEW.interval_seconds IS NOT OLD.interval_seconds OR NEW.anchor_utc IS NOT OLD.anchor_utc OR NEW.tz IS NOT OLD.tz
    OR NEW.local_time IS NOT OLD.local_time OR NEW.weekdays IS NOT OLD.weekdays OR NEW.late_window_seconds IS NOT OLD.late_window_seconds
    OR NEW.label IS NOT OLD.label OR NEW.created_utc IS NOT OLD.created_utc OR NEW.state NOT IN ('ACTIVE', 'CANCELLED')
BEGIN SELECT RAISE(ABORT, 'a schedule''s request never changes; only its cursor and its cancellation do'); END""",
        """CREATE TRIGGER occurrences_need_an_active_schedule BEFORE INSERT ON delegations
WHEN NEW.schedule_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM schedules WHERE schedule_id = NEW.schedule_id AND state = 'ACTIVE')
BEGIN SELECT RAISE(ABORT, 'an occurrence needs an ACTIVE schedule'); END""",
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


class DelegationLedger:
    """Every method opens, uses and closes its own connection (no shared state between threads or processes)."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] = utc_now, busy_timeout: float = BUSY_TIMEOUT_S) -> None:
        self.path = path
        self._clock = clock
        self._busy_timeout = busy_timeout
        self._skipped_schedules: set[tuple[str, str]] = set()  # (schedule id, error class) already logged
        if path.is_symlink():
            raise ContractRefusal("STORE_INVALID", "the ledger must not be a symlink")
        created = not path.parent.exists()
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if created:  # a directory that already existed (cwd, /tmp, ...) is never chmod-ed; only one this call made
            os.chmod(path.parent, 0o700)
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                        raise ContractRefusal("STORE_INVALID", "the file is a database that is not a delegation ledger")
                    for statement in _statements():
                        connection.execute(statement)
                elif version != SCHEMA_VERSION:
                    raise ContractRefusal("STORE_INVALID", "unsupported ledger schema")
                else:
                    present = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
                    missing = sorted(_expected_triggers() - present)
                    if missing:
                        raise ContractRefusal(
                            "STORE_INVALID",
                            f"the ledger lacks required safety triggers ({', '.join(missing)}); it is from an older build. "
                            "Move the old file (and its -wal / -shm) aside and restart; it is never migrated or deleted automatically",
                        )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(f"{path}{suffix}"):
                os.chmod(f"{path}{suffix}", 0o600)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout, isolation_level=None)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            for _attempt in range(200):  # WAL needs the file briefly to itself on a first start
                try:
                    connection.execute("PRAGMA journal_mode = WAL")
                    break
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error) and "busy" not in str(error):
                        raise
                    time.sleep(0.05)
            connection.execute("PRAGMA synchronous = FULL")
            connection.row_factory = sqlite3.Row
            yield connection

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def _now(self) -> datetime:
        return self._clock().astimezone(UTC)

    @staticmethod
    def _row(row: sqlite3.Row) -> DelegationRow:
        return DelegationRow(
            row["delegation_id"], row["idempotency_key"], _parse(row["fire_at"]), _parse(row["expires_at"]), row["label"],
            State(row["state"]), Reason(row["reason"]), row["created_utc"], row["updated_utc"], row["schedule_id"], row["skipped"],
        )

    @staticmethod
    def _notification(row: sqlite3.Row) -> Notification:
        return Notification(
            row["notification_id"], row["delegation_id"], row["label"], row["created_utc"], row["acked_utc"], row["schedule_id"], row["skipped"]
        )

    @staticmethod
    def _schedule(row: sqlite3.Row) -> ScheduleRow:
        spec = RecurrenceSpec(
            Recurrence(row["recurrence"]),
            interval_seconds=row["interval_seconds"],
            anchor=None if row["anchor_utc"] is None else _parse(row["anchor_utc"]),
            tz=row["tz"],
            at=row["local_time"],
            weekdays=row["weekdays"],
        )
        return ScheduleRow(
            row["schedule_id"], row["idempotency_key"], spec, row["late_window_seconds"], row["label"], row["state"],
            _parse(row["next_due_utc"]), row["created_utc"], row["updated_utc"],
        )

    def _move(self, connection: sqlite3.Connection, delegation_id: str, event: Event, reason: Reason, now: str) -> bool:
        """Apply ``event`` inside the caller's transaction.  False: a duplicate (nothing written); an illegal move raises."""

        row = connection.execute("SELECT state FROM delegations WHERE delegation_id = ?", (delegation_id,)).fetchone()
        if row is None:
            raise ContractRefusal("DELEGATION_UNKNOWN", "no such delegation")
        current = State(row["state"])
        result = step(current, event)
        if not result.applied:
            return False
        connection.execute(
            "UPDATE delegations SET state = ?, reason = ?, updated_utc = ? WHERE delegation_id = ?",
            (result.state.value, reason.value, now, delegation_id),
        )
        connection.execute(
            "INSERT INTO delegation_events (delegation_id, from_state, to_state, reason, at_utc) VALUES (?, ?, ?, ?, ?)",
            (delegation_id, current.value, result.state.value, reason.value, now),
        )
        return True

    # -- the Human's side ---------------------------------------------------------------------------------------

    def register(self, *, fire_at: datetime, expires_at: datetime, label: str, idempotency_key: str) -> DelegationRow:
        """Create a delegation (REQUESTED -> ARMED).  Only the Human's CLI calls this."""

        now = self._now()
        envelope = DelegationEnvelope(
            "dlg-" + secrets.token_hex(16), idempotency_key, Kind.ONE_SHOT, Requester.HUMAN, Action.NOTIFY,
            fire_at, expires_at, now, label,
        )
        if envelope.expires_at < now:
            raise ContractRefusal("ENVELOPE_INVALID", "expires_at is already in the past")
        with self._write() as connection:
            row = connection.execute("SELECT * FROM delegations WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if row is not None:
                existing = self._row(row)
                if (existing.fire_at, existing.expires_at, existing.label) != (envelope.fire_at, envelope.expires_at, envelope.label):
                    raise ContractRefusal("IDEMPOTENCY_CONFLICT", "that key was used for another request")
                return existing
            text = _fmt(now)
            connection.execute(
                "INSERT INTO delegations (delegation_id, idempotency_key, kind, requester, action, fire_at, expires_at, label, "
                "schema_version, state, reason, created_utc, updated_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'REQUESTED', 'REQUESTED', ?, ?)",
                (envelope.delegation_id, idempotency_key, envelope.kind.value, envelope.requester.value, envelope.action.value,
                 _fmt(envelope.fire_at), _fmt(envelope.expires_at), envelope.label, envelope.schema_version, text, text),
            )
            connection.execute(
                "INSERT INTO delegation_events (delegation_id, from_state, to_state, reason, at_utc) "
                "VALUES (?, NULL, 'REQUESTED', 'REQUESTED', ?)", (envelope.delegation_id, text),
            )
            self._move(connection, envelope.delegation_id, Event.ARM, Reason.ARMED, text)
        return self.get(envelope.delegation_id)

    def cancel(self, delegation_id: str) -> DelegationRow:
        """Cancel before it is claimed.  After the claim the fire wins and this raises ``ILLEGAL_TRANSITION``."""

        with self._write() as connection:
            self._move(connection, delegation_id, Event.CANCEL, Reason.CANCELLED_BY_HUMAN, _fmt(self._now()))
        return self.get(delegation_id)

    def ack(self, notification_id: int) -> Notification:
        """The Human has read the notification (FIRED -> NOTIFIED).  Acknowledging twice is a no-op."""

        with self._write() as connection:
            row = connection.execute("SELECT * FROM notifications WHERE notification_id = ?", (notification_id,)).fetchone()
            if row is None:
                raise ContractRefusal("NOTIFICATION_UNKNOWN", "no such notification")
            if row["acked_utc"] is None:
                now = _fmt(self._now())
                connection.execute("UPDATE notifications SET acked_utc = ? WHERE notification_id = ?", (now, notification_id))
                self._move(connection, row["delegation_id"], Event.ACK, Reason.ACKNOWLEDGED, now)
        return self.get_notification(notification_id)

    def register_schedule(self, *, spec: RecurrenceSpec, late_window_seconds: int, label: str, idempotency_key: str) -> ScheduleRow:
        """Create a recurring schedule (ACTIVE).  Only the Human's CLI calls this.  The first occurrence is the first one
        at or after now (an interval schedule: its anchor).  The same key with the same request returns the same schedule."""

        now = self._now()
        if type(spec) is not RecurrenceSpec:
            raise ContractRefusal("SCHEDULE_INVALID", "spec must be a RecurrenceSpec")
        if type(idempotency_key) is not str or not _KEY.fullmatch(idempotency_key):
            raise ContractRefusal("SCHEDULE_INVALID", "idempotency_key form")
        if type(label) is not str or len(label) > MAX_LABEL or not label.isprintable():
            raise ContractRefusal("SCHEDULE_INVALID", "label must be short printable display text")
        if type(late_window_seconds) is not int or not 1 <= late_window_seconds <= MAX_LATE_WINDOW_SECONDS:
            raise ContractRefusal("SCHEDULE_INVALID", f"the late window must be 1..{MAX_LATE_WINDOW_SECONDS} whole seconds")
        first = first_occurrence(spec, now)
        with self._write() as connection:
            row = connection.execute("SELECT * FROM schedules WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if row is not None:
                existing = self._schedule(row)
                if (existing.spec, existing.late_window_seconds, existing.label) != (spec, late_window_seconds, label):
                    raise ContractRefusal("IDEMPOTENCY_CONFLICT", "that key was used for another request")
                return existing
            active = connection.execute("SELECT count(*) FROM schedules WHERE state = 'ACTIVE'").fetchone()[0]
            if active >= MAX_ACTIVE_SCHEDULES:
                raise ContractRefusal("SCHEDULE_LIMIT", f"at most {MAX_ACTIVE_SCHEDULES} active schedules")
            schedule_id = "sch-" + secrets.token_hex(16)
            text = _fmt(now)
            connection.execute(
                "INSERT INTO schedules (schedule_id, idempotency_key, recurrence, interval_seconds, anchor_utc, tz, local_time, weekdays, "
                "late_window_seconds, label, state, next_due_utc, created_utc, updated_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?)",
                (schedule_id, idempotency_key, spec.kind.value, spec.interval_seconds, None if spec.anchor is None else _fmt(spec.anchor),
                 spec.tz, spec.at, spec.weekdays, late_window_seconds, label, _fmt(first), text, text),
            )
        return self.get_schedule(schedule_id)

    def cancel_schedule(self, schedule_id: str) -> ScheduleRow:
        """Stop all future occurrences and cancel the ARMED ones.  An occurrence already CLAIMED (or FIRED) is not recalled.
        Cancelling twice is a no-op."""

        with self._write() as connection:
            row = connection.execute("SELECT state FROM schedules WHERE schedule_id = ?", (schedule_id,)).fetchone()
            if row is None:
                raise ContractRefusal("SCHEDULE_UNKNOWN", "no such schedule")
            if row["state"] == "ACTIVE":
                now = _fmt(self._now())
                connection.execute("UPDATE schedules SET state = 'CANCELLED', updated_utc = ? WHERE schedule_id = ?", (now, schedule_id))
                for armed in connection.execute(
                    "SELECT delegation_id FROM delegations WHERE schedule_id = ? AND state = 'ARMED'", (schedule_id,)
                ).fetchall():
                    self._move(connection, armed["delegation_id"], Event.CANCEL, Reason.CANCELLED_BY_HUMAN, now)
        return self.get_schedule(schedule_id)

    def _materialize_guarded(self, connection: sqlite3.Connection, row: sqlite3.Row, now: datetime, healed: bool) -> int:
        """One schedule must never block the rest of the sweep (other schedules, S1 one-shots, the clock mark).  A schedule
        that cannot be computed (a zone missing from the tz database, a reading beyond the supported years) is left
        unchanged and skipped, logged once per schedule and error class; a savepoint undoes anything it half wrote."""

        connection.execute("SAVEPOINT materialize")
        try:
            written = self._materialize(connection, self._schedule(row), now, healed)
        except (ValueError, KeyError, OverflowError) as error:  # ContractRefusal and ZoneInfoNotFoundError are among these
            connection.execute("ROLLBACK TO materialize")
            connection.execute("RELEASE materialize")
            marker = (row["schedule_id"], type(error).__name__)
            if marker not in self._skipped_schedules:
                self._skipped_schedules.add(marker)
                _LOG.warning("delegation schedule %s skipped this sweep (%s)", row["schedule_id"], type(error).__name__)
            return 0
        connection.execute("RELEASE materialize")
        return written

    def _materialize(self, connection: sqlite3.Connection, schedule: ScheduleRow, now: datetime, healed: bool) -> int:
        """Inside the sweep's write transaction: turn what is due of one ACTIVE schedule into at most one ARMED occurrence
        and advance ``next_due`` to the first occurrence after ``now``.  Returns 1 when an occurrence row was written."""

        spec, due = schedule.spec, schedule.next_due
        if healed:  # a poisoned far-future mark left a later cursor than the real next occurrence: re-anchor it
            real = first_occurrence(spec, now)
            if due > real:
                due = real
                connection.execute("UPDATE schedules SET next_due_utc = ?, updated_utc = ? WHERE schedule_id = ?",
                                   (_fmt(real), _fmt(now), schedule.schedule_id))
        if due > now:
            return 0
        latest, skipped = latest_due(spec, due, now)
        following = first_occurrence(spec, now + timedelta(microseconds=1))
        key = f"{schedule.schedule_id}:{latest:%Y%m%dT%H%M%SZ}"
        written = 0
        if connection.execute(
            "SELECT 1 FROM delegations WHERE schedule_id = ? AND occurrence_utc = ?", (schedule.schedule_id, _fmt(latest))
        ).fetchone() is None:
            envelope = DelegationEnvelope(
                "dlg-" + secrets.token_hex(16), key, Kind.OCCURRENCE, Requester.HUMAN, Action.NOTIFY,
                latest, latest + timedelta(seconds=schedule.late_window_seconds), now, schedule.label,
            )
            text = _fmt(now)
            connection.execute(
                "INSERT INTO delegations (delegation_id, idempotency_key, kind, requester, action, fire_at, expires_at, label, "
                "schema_version, state, reason, created_utc, updated_utc, schedule_id, occurrence_utc, skipped) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'REQUESTED', 'REQUESTED', ?, ?, ?, ?, ?)",
                (envelope.delegation_id, key, envelope.kind.value, envelope.requester.value, envelope.action.value,
                 _fmt(envelope.fire_at), _fmt(envelope.expires_at), envelope.label, envelope.schema_version, text, text,
                 schedule.schedule_id, _fmt(latest), skipped),
            )
            connection.execute(
                "INSERT INTO delegation_events (delegation_id, from_state, to_state, reason, at_utc) "
                "VALUES (?, NULL, 'REQUESTED', 'REQUESTED', ?)", (envelope.delegation_id, text),
            )
            self._move(connection, envelope.delegation_id, Event.ARM, Reason.ARMED, text)
            written = 1
        connection.execute("UPDATE schedules SET next_due_utc = ?, updated_utc = ? WHERE schedule_id = ?",
                           (_fmt(following), _fmt(now), schedule.schedule_id))
        return written

    # -- the Trigger's side -------------------------------------------------------------------------------------

    def sweep(self, now: datetime | None = None) -> Sweep:
        """One due check.  Expires ARMED delegations past their deadline and returns the ones due now.

        Clock guard: ``clock_seen`` is the latest reading seen.  A reading slightly behind it (at most
        ``MAX_REGRESSION``) is a regression and decides nothing.  A reading far behind it is taken as a reset (the
        old mark was wrong, e.g. one far-future reading) and replaces the mark, so a poisoned mark heals itself;
        ``reset_clock`` does the same by hand.  Nothing can tell a true far-future reading from a real one: such a
        reading may fire or expire delegations early.

        Nothing is written (no lock, no fsync) while no delegation is armed, or while none is due and the mark is fresh."""

        now = (self._now() if now is None else now).astimezone(UTC)
        with self._connect() as connection:  # cheap read first
            seen = connection.execute("SELECT last_seen_utc FROM clock_seen WHERE id = 1").fetchone()
            armed = connection.execute("SELECT fire_at, expires_at FROM delegations WHERE state = 'ARMED'").fetchall()
            schedules = connection.execute("SELECT next_due_utc FROM schedules WHERE state = 'ACTIVE'").fetchall()
        last = None if seen is None else _parse(seen["last_seen_utc"])
        if not armed and not schedules:
            return Sweep((), 0, last is not None and now < last and last - now <= MAX_REGRESSION)
        if last is not None and last - MAX_REGRESSION <= now < last:
            return Sweep((), 0, True)  # a small step back: decide nothing, write nothing
        if last is not None and last <= now < last + HIGH_WATER_STEP and not any(
            now >= _parse(r["fire_at"]) or now > _parse(r["expires_at"]) for r in armed
        ) and not any(now >= _parse(r["next_due_utc"]) for r in schedules):
            return Sweep((), 0, False)  # nothing due and the mark is fresh enough
        due: list[str] = []
        expired = scheduled = 0
        with self._write() as connection:
            seen = connection.execute("SELECT last_seen_utc FROM clock_seen WHERE id = 1").fetchone()
            last = None if seen is None else _parse(seen["last_seen_utc"])
            regressed = last is not None and last - MAX_REGRESSION <= now < last
            healed = last is not None and now < last - MAX_REGRESSION
            if not regressed:
                connection.execute(
                    "INSERT INTO clock_seen (id, last_seen_utc) VALUES (1, ?) ON CONFLICT (id) DO UPDATE SET last_seen_utc = excluded.last_seen_utc",
                    (_fmt(now),),
                )
                last = None if last is not None and now < last else last  # a far-behind mark was a reset
                for schedule_row in connection.execute("SELECT * FROM schedules WHERE state = 'ACTIVE' ORDER BY schedule_id").fetchall():
                    scheduled += self._materialize_guarded(connection, schedule_row, now, healed)
            for row in connection.execute("SELECT * FROM delegations WHERE state = 'ARMED' ORDER BY fire_at, delegation_id").fetchall():
                verdict = judge_due(now, _parse(row["fire_at"]), _parse(row["expires_at"]), last)
                if verdict is Due.EXPIRE:
                    expired += self._move(connection, row["delegation_id"], Event.EXPIRE, Reason.EXPIRED, _fmt(now))
                elif verdict is Due.FIRE:
                    due.append(row["delegation_id"])
        return Sweep(tuple(due), expired, regressed, scheduled)

    def reset_clock(self) -> None:
        """Human reset path: forget the clock high-water mark (the next sweep records the current reading)."""

        with self._write() as connection:
            connection.execute("DELETE FROM clock_seen")

    def claim(self, delegation_id: str) -> bool:
        """ARMED -> CLAIMED, a compare-and-set: True for the one caller that got it, False for any other (already
        claimed, cancelled, expired)."""

        with self._write() as connection:
            now = self._now()
            row = connection.execute("SELECT expires_at FROM delegations WHERE delegation_id = ?", (delegation_id,)).fetchone()
            if row is not None and now > _parse(row["expires_at"]):
                return False  # past the deadline: left ARMED, the next sweep expires it
            try:
                return self._move(connection, delegation_id, Event.CLAIM, Reason.CLAIMED, _fmt(now))
            except ContractRefusal as error:
                if error.code == "ILLEGAL_TRANSITION":
                    return False
                raise

    def fire(self, delegation_id: str) -> Notification:
        """CLAIMED -> FIRED and the notification row, in one transaction.  Calling it again returns the same row."""

        with self._write() as connection:
            now = _fmt(self._now())
            if self._move(connection, delegation_id, Event.FIRE, Reason.FIRED, now):
                source = connection.execute(
                    "SELECT label, schedule_id, skipped FROM delegations WHERE delegation_id = ?", (delegation_id,)
                ).fetchone()
                connection.execute(
                    "INSERT INTO notifications (delegation_id, kind, label, created_utc, schedule_id, skipped) VALUES (?, ?, ?, ?, ?, ?)",
                    (delegation_id, "TRIGGER_FIRED" if source["schedule_id"] is None else "SCHEDULE_FIRED", source["label"], now,
                     source["schedule_id"], source["skipped"]),
                )
            row = connection.execute("SELECT * FROM notifications WHERE delegation_id = ?", (delegation_id,)).fetchone()
        return self._notification(row)

    def fail(self, delegation_id: str, reason: Reason) -> bool:
        with self._write() as connection:
            return self._move(connection, delegation_id, Event.FAIL, reason, _fmt(self._now()))

    def recover(self) -> int:
        """After a restart: every CLAIMED delegation is FAILED (unknown outcome, never fired again).  ARMED ones stay."""

        count = 0
        with self._write() as connection:
            for row in connection.execute("SELECT delegation_id FROM delegations WHERE state = 'CLAIMED'").fetchall():
                count += self._move(connection, row["delegation_id"], Event.FAIL, Reason.INTERRUPTED_RESTART, _fmt(self._now()))
        return count

    # -- reading ------------------------------------------------------------------------------------------------

    def get(self, delegation_id: str) -> DelegationRow:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM delegations WHERE delegation_id = ?", (delegation_id,)).fetchone()
        if row is None:
            raise ContractRefusal("DELEGATION_UNKNOWN", "no such delegation")
        return self._row(row)

    def list_delegations(self) -> list[DelegationRow]:
        with self._connect() as connection:
            return [self._row(r) for r in connection.execute("SELECT * FROM delegations ORDER BY fire_at, delegation_id")]

    def get_schedule(self, schedule_id: str) -> ScheduleRow:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM schedules WHERE schedule_id = ?", (schedule_id,)).fetchone()
        if row is None:
            raise ContractRefusal("SCHEDULE_UNKNOWN", "no such schedule")
        return self._schedule(row)

    def list_schedules(self) -> list[ScheduleRow]:
        with self._connect() as connection:
            return [self._schedule(r) for r in connection.execute("SELECT * FROM schedules ORDER BY created_utc, schedule_id")]

    def events(self, delegation_id: str) -> list[tuple[str | None, str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT from_state, to_state, reason FROM delegation_events WHERE delegation_id = ? ORDER BY seq", (delegation_id,)
            ).fetchall()
        return [(r["from_state"], r["to_state"], r["reason"]) for r in rows]

    def get_notification(self, notification_id: int) -> Notification:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM notifications WHERE notification_id = ?", (notification_id,)).fetchone()
        if row is None:
            raise ContractRefusal("NOTIFICATION_UNKNOWN", "no such notification")
        return self._notification(row)

    def list_notifications(self, *, unacked_only: bool = False) -> list[Notification]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM notifications" + (" WHERE acked_utc IS NULL" if unacked_only else "") + " ORDER BY notification_id"
            ).fetchall()
        return [self._notification(r) for r in rows]


__all__ = ["SCHEMA_VERSION", "DelegationLedger", "DelegationRow", "Notification", "ScheduleRow", "Sweep", "utc_now"]
