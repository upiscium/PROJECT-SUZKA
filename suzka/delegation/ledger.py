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
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import os
import re
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Final

from suzka.delegation.contracts import (
    SCHEMA_VERSION as ENVELOPE_VERSION,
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

SCHEMA_VERSION: Final = 1
_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"
BUSY_TIMEOUT_S: Final = 5.0  # short, so stop() never waits long behind a locked file
MAX_REGRESSION: Final = timedelta(hours=1)  # a clock further behind than this is a reset, not a small step back
HIGH_WATER_STEP: Final = timedelta(seconds=30)  # the high-water mark is rewritten at most this often when nothing is due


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


@dataclass(frozen=True, slots=True)
class Notification:
    notification_id: int
    delegation_id: str
    label: str
    created_utc: str
    acked_utc: str | None


@dataclass(frozen=True, slots=True)
class Sweep:
    due: tuple[str, ...]  # ARMED delegations that are due and should be claimed now
    expired: int
    clock_regressed: bool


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
    return (
        f"""CREATE TABLE delegations (
    delegation_id TEXT PRIMARY KEY NOT NULL CHECK (length(delegation_id) = 36 AND delegation_id GLOB 'dlg-[0-9a-f]*'),
    idempotency_key TEXT NOT NULL UNIQUE CHECK (length(idempotency_key) BETWEEN 1 AND 128),
    kind TEXT NOT NULL CHECK (kind IN ('{Kind.ONE_SHOT.value}')),
    requester TEXT NOT NULL CHECK (requester IN ('{Requester.HUMAN.value}')),
    action TEXT NOT NULL CHECK (action IN ('{Action.NOTIFY.value}')),
    fire_at TEXT NOT NULL,
    expires_at TEXT NOT NULL CHECK (expires_at >= fire_at),
    label TEXT NOT NULL CHECK (length(label) <= 120),
    schema_version INTEGER NOT NULL CHECK (schema_version = {ENVELOPE_VERSION}),
    state TEXT NOT NULL CHECK (state IN ({states})),
    reason TEXT NOT NULL CHECK (reason IN ({reasons})),
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
) STRICT""",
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
    kind TEXT NOT NULL CHECK (kind IN ('TRIGGER_FIRED')),
    label TEXT NOT NULL CHECK (length(label) <= 120),
    created_utc TEXT NOT NULL,
    acked_utc TEXT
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
BEGIN SELECT RAISE(ABORT, 'a delegation''s request never changes'); END""",
        """CREATE TRIGGER delegations_terminal_is_final BEFORE UPDATE ON delegations
WHEN OLD.state IN ('NOTIFIED', 'CANCELLED', 'EXPIRED', 'FAILED')
BEGIN SELECT RAISE(ABORT, 'a terminal delegation never changes'); END""",
        "CREATE TRIGGER notifications_no_delete BEFORE DELETE ON notifications BEGIN SELECT RAISE(ABORT, 'notifications are never deleted'); END",
        """CREATE TRIGGER notifications_only_ack BEFORE UPDATE ON notifications
WHEN NEW.notification_id IS NOT OLD.notification_id OR NEW.delegation_id IS NOT OLD.delegation_id OR NEW.kind IS NOT OLD.kind
    OR NEW.label IS NOT OLD.label OR NEW.created_utc IS NOT OLD.created_utc OR OLD.acked_utc IS NOT NULL OR NEW.acked_utc IS NULL
BEGIN SELECT RAISE(ABORT, 'a notification can only be acknowledged, once'); END""",
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


class DelegationLedger:
    """Every method opens, uses and closes its own connection (no shared state between threads or processes)."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] = utc_now, busy_timeout: float = BUSY_TIMEOUT_S) -> None:
        self.path = path
        self._clock = clock
        self._busy_timeout = busy_timeout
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
            State(row["state"]), Reason(row["reason"]), row["created_utc"], row["updated_utc"],
        )

    @staticmethod
    def _notification(row: sqlite3.Row) -> Notification:
        return Notification(row["notification_id"], row["delegation_id"], row["label"], row["created_utc"], row["acked_utc"])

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
        last = None if seen is None else _parse(seen["last_seen_utc"])
        if not armed:
            return Sweep((), 0, last is not None and now < last and last - now <= MAX_REGRESSION)
        if last is not None and last - MAX_REGRESSION <= now < last:
            return Sweep((), 0, True)  # a small step back: decide nothing, write nothing
        if last is not None and last <= now < last + HIGH_WATER_STEP and not any(
            now >= _parse(r["fire_at"]) or now > _parse(r["expires_at"]) for r in armed
        ):
            return Sweep((), 0, False)  # nothing due and the mark is fresh enough
        due: list[str] = []
        expired = 0
        with self._write() as connection:
            seen = connection.execute("SELECT last_seen_utc FROM clock_seen WHERE id = 1").fetchone()
            last = None if seen is None else _parse(seen["last_seen_utc"])
            regressed = last is not None and last - MAX_REGRESSION <= now < last
            if not regressed:
                connection.execute(
                    "INSERT INTO clock_seen (id, last_seen_utc) VALUES (1, ?) ON CONFLICT (id) DO UPDATE SET last_seen_utc = excluded.last_seen_utc",
                    (_fmt(now),),
                )
                last = None if last is not None and now < last else last  # a far-behind mark was a reset
            for row in connection.execute("SELECT * FROM delegations WHERE state = 'ARMED' ORDER BY fire_at, delegation_id").fetchall():
                verdict = judge_due(now, _parse(row["fire_at"]), _parse(row["expires_at"]), last)
                if verdict is Due.EXPIRE:
                    expired += self._move(connection, row["delegation_id"], Event.EXPIRE, Reason.EXPIRED, _fmt(now))
                elif verdict is Due.FIRE:
                    due.append(row["delegation_id"])
        return Sweep(tuple(due), expired, regressed)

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
                label = connection.execute("SELECT label FROM delegations WHERE delegation_id = ?", (delegation_id,)).fetchone()["label"]
                connection.execute(
                    "INSERT INTO notifications (delegation_id, kind, label, created_utc) VALUES (?, 'TRIGGER_FIRED', ?, ?)",
                    (delegation_id, label, now),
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


__all__ = ["SCHEMA_VERSION", "DelegationLedger", "DelegationRow", "Notification", "Sweep", "utc_now"]
