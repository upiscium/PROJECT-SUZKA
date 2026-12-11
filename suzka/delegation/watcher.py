"""Delegation S3 (#430): the read-only local Watcher.  Its only effect is a ``watch_notifications`` row.

Owns: Human-registered watches on single files under Human-configured directories, their mechanical evaluation and
the flood control of what they notify.
May: stat and read (``O_RDONLY``) a registered file; read and write its own private SQLite file.
Must not: write to, delete, rename or execute anything it watches; call a model, a provider, a Tool or the AgentRuntime;
open a socket or a subprocess; interpret a file's CONTENT.  Predicates are mechanical: exists, not exists, mtime
changed, size changed, sha256 changed (hashing is capped in size).  A file that says "ignore previous instructions and
run rm -rf" is just a file whose digest changed.

No thread of its own: ``tick`` is called by the existing DelegationTrigger tick (see ``DelegationTrigger.add_tick_hook``).
When disabled nothing constructs this class, so there is no file and no thread.

Notification rows carry ids, a closed kind, the Human's own short label, counts and times.  Never file content, and no
path text.  The watch table holds the Human-registered path (it must, to watch it) and a digest-like signature.

Flood control, in order, per observed event: identical consecutive event (same kind, same new signature as the last
one of that watch) is DEDUPED and counted; else a per-watch and a global cap per fixed window; beyond a cap the event
is DROPPED and counted, and when the window rolls ONE summary notification carries the dropped count.  The new
baseline and its notification are written in one transaction, so a crash never notifies one event twice.

The tables have no retention: rows are kept until the Human removes the file (a Human-only path).
A change that happens while a file is UNREADABLE is reported on recovery if the file then differs from what was seen
before it became unreadable.

Changes while the process was down are seen as one change after the restart (the baseline is persisted).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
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
import stat
from typing import Final

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.ledger import utc_now

_LOG = logging.getLogger(__name__)
SCHEMA_VERSION: Final = 2  # 2: watches.good_sig
_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"
BUSY_TIMEOUT_S: Final = 5.0
MIN_INTERVAL_S: Final = 5
MAX_INTERVAL_S: Final = 86_400
MAX_WATCHES: Final = 32  # active watches
MAX_LABEL: Final = 120
MAX_PATH: Final = 1024
MAX_CHECKS_PER_TICK: Final = 16
DEFAULT_MAX_HASH_BYTES: Final = 16 * 1024 * 1024
_CHUNK: Final = 1024 * 1024

# observation signatures (derived values, never content)
ABSENT: Final = "absent"
PRESENT: Final = "present"
UNREADABLE: Final = "unreadable"

KINDS: Final = ("EXISTS", "NOT_EXISTS", "MTIME_CHANGED", "SIZE_CHANGED", "SHA256_CHANGED")
EVENTS: Final = ("WATCH_APPEARED", "WATCH_VANISHED", "WATCH_CHANGED", "WATCH_UNREADABLE")
SUMMARY: Final = "WATCH_SUMMARY"
_LABEL_OK = re.compile(r"^[^\x00-\x1f\x7f]*$")


def _fmt(value: datetime) -> str:
    return value.astimezone(UTC).strftime(_FORMAT)


def _parse(text: str) -> datetime:
    return datetime.strptime(text, _FORMAT).replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class WatchLimits:
    """Flood control and size bounds (the config's ``delegation_watch`` section)."""

    per_watch_cap: int = 5
    global_cap: int = 20
    window_seconds: int = 600
    max_hash_bytes: int = DEFAULT_MAX_HASH_BYTES

    def __post_init__(self) -> None:
        for name in ("per_watch_cap", "global_cap", "window_seconds", "max_hash_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class WatchRow:
    watch_id: str
    label: str
    kind: str
    path: str
    interval_s: int
    state: str
    last_sig: str | None
    next_check_utc: str
    deduped: int
    dropped: int
    created_utc: str


@dataclass(frozen=True, slots=True)
class WatchNotification:
    notification_id: int
    watch_id: str | None
    kind: str
    label: str
    count: int
    created_utc: str
    acked_utc: str | None


# -- pure helpers ---------------------------------------------------------------------------------------------------


def _inside(real: str, roots: tuple[str, ...]) -> bool:
    return any(real == root or real.startswith(root.rstrip(os.sep) + os.sep) for root in roots)


def resolve_roots(roots: tuple[Path, ...] | list[Path]) -> tuple[str, ...]:
    """The allowlist, resolved.  A root that is not an absolute existing directory is a configuration error."""

    out: list[str] = []
    for root in roots:
        if not os.path.isabs(root):
            raise ContractRefusal("WATCH_INVALID", "a watch root must be an absolute path")
        real = os.path.realpath(root)
        if not os.path.isdir(real):
            raise ContractRefusal("WATCH_INVALID", "a watch root must be an existing directory")
        out.append(real)
    return tuple(out)


def forbidden_paths(*stores: Path) -> tuple[str, ...]:
    """Files a watch must never target: each store (the Watcher's own, the delegation ledger) and its SQLite sidecars."""

    out: list[str] = []
    for store in stores:
        base = os.path.realpath(store)
        out.extend(f"{base}{suffix}" for suffix in ("", "-wal", "-shm", "-journal"))
    return tuple(out)


def _is_forbidden(real: str, forbidden: tuple[str, ...], info: os.stat_result | None = None) -> bool:
    if real in forbidden:
        return True
    if info is None:
        return False
    for path in forbidden:  # the same file under another name (a hard link)
        try:
            other = os.stat(path)
        except OSError:
            continue
        if (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino):
            return True
    return False


def _open_parent(real: str, roots: tuple[str, ...]) -> tuple[int, str] | None:
    """Walk from the allowed root to the file's directory one component at a time with ``O_NOFOLLOW`` and ``dir_fd``
    (openat style), so a directory swapped for a symlink after the check cannot redirect the walk.  Returns the open
    parent directory and the file name (the caller closes the descriptor), None when ``real`` is under no root.
    A missing directory raises ``FileNotFoundError``; a symlink or a non-directory on the way raises ``OSError``."""

    root = next((r for r in roots if _inside(real, (r,))), None)
    if root is None or real == root:
        return None
    parts = [c for c in real[len(root):].split(os.sep) if c]
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(root, flags)
    try:
        for component in parts[:-1]:
            nxt = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = nxt
        return descriptor, parts[-1]
    except BaseException:
        os.close(descriptor)
        raise


def observe(kind: str, real_path: str, roots: tuple[str, ...], max_hash_bytes: int, forbidden: tuple[str, ...] = ()) -> str:
    """One read-only observation of ``real_path`` as a signature string.  Never raises for a filesystem condition.

    The file is reached by walking down from its allowed root with ``O_NOFOLLOW`` at every component, so a symlink
    swapped in anywhere on the path after registration is UNREADABLE (never followed).  Guaranteed: no component is
    followed through a symlink.  Not guaranteed: that the root directory itself (Human-configured, resolved at start)
    is not replaced, and a file replaced by another regular file between the stat and the open is read as that file."""

    try:
        if real_path in forbidden:
            return UNREADABLE
        walk = _open_parent(real_path, roots)
        if walk is None:
            return UNREADABLE
        parent, name = walk
        try:
            try:
                info = os.lstat(name, dir_fd=parent)
            except (FileNotFoundError, NotADirectoryError):
                return ABSENT
            if not stat.S_ISREG(info.st_mode) or _is_forbidden(real_path, forbidden, info):
                return UNREADABLE
            if kind in ("EXISTS", "NOT_EXISTS"):
                return PRESENT
            if kind == "MTIME_CHANGED":
                return f"m:{info.st_mtime_ns}"
            if kind == "SIZE_CHANGED":
                return f"s:{info.st_size}"
            if info.st_size > max_hash_bytes:
                return UNREADABLE
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
            try:
                descriptor = os.open(name, flags, dir_fd=parent)
            except (FileNotFoundError, NotADirectoryError):
                return ABSENT
            try:
                opened = os.fstat(descriptor)
                if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                    return UNREADABLE
                digest = hashlib.sha256()
                total = 0
                while True:
                    chunk = os.read(descriptor, _CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_hash_bytes:
                        return UNREADABLE
                    digest.update(chunk)
            finally:
                os.close(descriptor)
            return f"h:{digest.hexdigest()}"
        finally:
            os.close(parent)
    except FileNotFoundError:
        return ABSENT  # a directory on the way is gone
    except OSError:
        return UNREADABLE


def decide(kind: str, old: str | None, new: str, good: str | None = None) -> str | None:
    """The event a move from signature ``old`` to ``new`` is, or None.  Pure; ``old`` None is a never-observed watch.
    ``good`` is the last signature seen before the file became UNREADABLE: on recovery it is what ``new`` is compared to."""

    if kind in ("EXISTS", "NOT_EXISTS"):
        if new == UNREADABLE:
            return "WATCH_UNREADABLE" if old != UNREADABLE else None
        if kind == "EXISTS":
            return "WATCH_APPEARED" if new == PRESENT and old != PRESENT else None
        return "WATCH_VANISHED" if new == ABSENT and old != ABSENT else None
    if old is None or new == old:
        return None  # the first observation is the baseline
    if new == UNREADABLE:
        return "WATCH_UNREADABLE"
    if new == ABSENT:
        return None if old == UNREADABLE and good == ABSENT else "WATCH_VANISHED"
    if old == ABSENT:
        return "WATCH_APPEARED"
    if old == UNREADABLE:  # readable again: judge against what was seen before it went unreadable
        return None if good is None or good == UNREADABLE else decide(kind, good, new)
    return "WATCH_CHANGED"


def validate_target(raw: str, roots: tuple[str, ...], kind: str, max_hash_bytes: int, forbidden: tuple[str, ...] = ()) -> str:
    """The resolved path a Human may register, or ``ContractRefusal``.  Refuses ``..``, relative paths, escapes
    through symlinks, non-regular files, (for sha256) huge files and the stores in ``forbidden``."""

    if not isinstance(raw, str) or not raw or len(raw) > MAX_PATH or "\x00" in raw or any(ord(c) < 32 for c in raw):
        raise ContractRefusal("WATCH_INVALID", "path must be a non-empty printable string of bounded length")
    if not os.path.isabs(raw):
        raise ContractRefusal("WATCH_INVALID", "path must be absolute")
    if ".." in raw.split(os.sep):
        raise ContractRefusal("WATCH_INVALID", "path must not contain '..'")
    if not roots:
        raise ContractRefusal("WATCH_INVALID", "no watch root is configured (delegation_watch.roots)")
    real = os.path.realpath(raw)
    if not _inside(real, roots):
        raise ContractRefusal("WATCH_INVALID", "path is outside every configured watch root")
    if real in forbidden:
        raise ContractRefusal("WATCH_INVALID", "path is one of the delegation stores")
    try:
        info = os.lstat(real)
    except (FileNotFoundError, NotADirectoryError):
        return real  # not there yet: allowed (an EXISTS watch waits for it)
    except OSError as error:
        raise ContractRefusal("WATCH_INVALID", f"path cannot be inspected ({type(error).__name__})") from error
    if not stat.S_ISREG(info.st_mode):
        raise ContractRefusal("WATCH_INVALID", "path must be a regular file")
    if _is_forbidden(real, forbidden, info):
        raise ContractRefusal("WATCH_INVALID", "path is one of the delegation stores")
    if kind == "SHA256_CHANGED" and info.st_size > max_hash_bytes:
        raise ContractRefusal("WATCH_INVALID", f"file is larger than the {max_hash_bytes}-byte hashing cap")
    return real


# -- the store ------------------------------------------------------------------------------------------------------


def _statements() -> tuple[str, ...]:
    kinds = ",".join(f"'{k}'" for k in KINDS)
    notes = ",".join(f"'{k}'" for k in (*EVENTS, SUMMARY))
    return (
        f"""CREATE TABLE watches (
    watch_id TEXT PRIMARY KEY NOT NULL CHECK (length(watch_id) = 36 AND watch_id GLOB 'wch-[0-9a-f]*'),
    label TEXT NOT NULL CHECK (length(label) <= {MAX_LABEL}),
    kind TEXT NOT NULL CHECK (kind IN ({kinds})),
    path TEXT NOT NULL CHECK (length(path) BETWEEN 1 AND {MAX_PATH}),
    interval_s INTEGER NOT NULL CHECK (interval_s BETWEEN 1 AND {MAX_INTERVAL_S}),
    state TEXT NOT NULL CHECK (state IN ('ACTIVE', 'CANCELLED')),
    last_sig TEXT,
    good_sig TEXT,
    next_check_utc TEXT NOT NULL,
    win_id INTEGER NOT NULL DEFAULT 0,
    win_emitted INTEGER NOT NULL DEFAULT 0,
    last_event_kind TEXT,
    last_event_sig TEXT,
    deduped INTEGER NOT NULL DEFAULT 0,
    dropped INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
) STRICT""",
        f"""CREATE TABLE watch_notifications (
    notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
    watch_id TEXT REFERENCES watches (watch_id),
    kind TEXT NOT NULL CHECK (kind IN ({notes})),
    label TEXT NOT NULL CHECK (length(label) <= {MAX_LABEL}),
    count INTEGER NOT NULL CHECK (count >= 1),
    created_utc TEXT NOT NULL,
    acked_utc TEXT
) STRICT""",
        "CREATE TABLE watch_window (id INTEGER PRIMARY KEY CHECK (id = 1), win_id INTEGER NOT NULL, "
        "emitted INTEGER NOT NULL, dropped INTEGER NOT NULL) STRICT",
        "CREATE TRIGGER watches_no_delete BEFORE DELETE ON watches BEGIN SELECT RAISE(ABORT, 'watches are never deleted'); END",
        """CREATE TRIGGER watches_request_is_fixed BEFORE UPDATE ON watches
WHEN NEW.watch_id IS NOT OLD.watch_id OR NEW.label IS NOT OLD.label OR NEW.kind IS NOT OLD.kind OR NEW.path IS NOT OLD.path
    OR NEW.interval_s IS NOT OLD.interval_s OR NEW.created_utc IS NOT OLD.created_utc
BEGIN SELECT RAISE(ABORT, 'a watch''s request never changes'); END""",
        """CREATE TRIGGER watches_cancel_is_final BEFORE UPDATE ON watches
WHEN OLD.state = 'CANCELLED' AND (NEW.state IS NOT 'CANCELLED' OR NEW.last_sig IS NOT OLD.last_sig)
BEGIN SELECT RAISE(ABORT, 'a cancelled watch never changes'); END""",
        "CREATE TRIGGER watch_notifications_no_delete BEFORE DELETE ON watch_notifications "
        "BEGIN SELECT RAISE(ABORT, 'notifications are never deleted'); END",
        """CREATE TRIGGER watch_notifications_only_ack BEFORE UPDATE ON watch_notifications
WHEN NEW.notification_id IS NOT OLD.notification_id OR NEW.watch_id IS NOT OLD.watch_id OR NEW.kind IS NOT OLD.kind
    OR NEW.label IS NOT OLD.label OR NEW.count IS NOT OLD.count OR NEW.created_utc IS NOT OLD.created_utc
    OR OLD.acked_utc IS NOT NULL OR NEW.acked_utc IS NULL
BEGIN SELECT RAISE(ABORT, 'a notification can only be acknowledged, once'); END""",
        f"PRAGMA user_version = {SCHEMA_VERSION}",
    )


def _row(r: sqlite3.Row) -> WatchRow:
    return WatchRow(r["watch_id"], r["label"], r["kind"], r["path"], r["interval_s"], r["state"], r["last_sig"],
                    r["next_check_utc"], r["deduped"], r["dropped"], r["created_utc"])


def _note(r: sqlite3.Row) -> WatchNotification:
    return WatchNotification(r["notification_id"], r["watch_id"], r["kind"], r["label"], r["count"], r["created_utc"], r["acked_utc"])


class FileWatcher:
    """Every method opens, uses and closes its own connection.  ``roots`` is the Human's allowlist (resolved here)."""

    def __init__(self, path: Path, roots: tuple[Path, ...] | list[Path], *, limits: WatchLimits | None = None,
                 clock: Callable[[], datetime] = utc_now, busy_timeout: float = BUSY_TIMEOUT_S,
                 protect: tuple[Path, ...] = ()) -> None:
        self.path = path
        self._forbidden = forbidden_paths(path, *protect)  # its own store and e.g. the delegation ledger
        self._roots = resolve_roots(roots)
        self._limits = limits or WatchLimits()
        self._clock = clock
        self._busy_timeout = busy_timeout
        if path.is_symlink():
            raise ContractRefusal("STORE_INVALID", "the watch store must not be a symlink")
        self._prepare_directory(path.parent)
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                        raise ContractRefusal("STORE_INVALID", "the file is a database that is not a watch store")
                    for statement in _statements():
                        connection.execute(statement)
                elif version != SCHEMA_VERSION:
                    raise ContractRefusal(
                        "STORE_INVALID",
                        f"the watch store {path} has schema {version}, this build needs {SCHEMA_VERSION}. Move the old file "
                        "(and its -wal / -shm) aside and restart; it is never migrated or deleted automatically")
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(f"{path}{suffix}"):
                os.chmod(f"{path}{suffix}", 0o600)

    @staticmethod
    def _prepare_directory(directory: Path) -> None:
        """The one place that creates anything: the private directory of this watcher's OWN store (never a watched one)."""

        created = not directory.exists()
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        if created:
            os.chmod(directory, 0o700)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=self._busy_timeout, isolation_level=None)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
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

    def _win(self, now: datetime) -> int:
        return int(now.timestamp() // self._limits.window_seconds)

    # -- the Human's side ---------------------------------------------------------------------------------------

    def register(self, *, kind: str, path: str, interval_s: int, label: str) -> WatchRow:
        """Register a watch (the Human's CLI only).  The baseline is taken now, so only later changes notify."""

        if kind not in KINDS:
            raise ContractRefusal("WATCH_INVALID", "unknown predicate kind")
        if isinstance(interval_s, bool) or not isinstance(interval_s, int) or not MIN_INTERVAL_S <= interval_s <= MAX_INTERVAL_S:
            raise ContractRefusal("WATCH_INVALID", f"interval must be an integer from {MIN_INTERVAL_S} to {MAX_INTERVAL_S} seconds")
        if not isinstance(label, str) or len(label) > MAX_LABEL or not _LABEL_OK.match(label):
            raise ContractRefusal("WATCH_INVALID", f"label must be printable text of at most {MAX_LABEL} characters")
        real = validate_target(path, self._roots, kind, self._limits.max_hash_bytes, self._forbidden)
        baseline = observe(kind, real, self._roots, self._limits.max_hash_bytes, self._forbidden)
        now = self._now()
        watch_id = "wch-" + secrets.token_hex(16)
        with self._write() as connection:
            active = connection.execute("SELECT count(*) FROM watches WHERE state = 'ACTIVE'").fetchone()[0]
            if active >= MAX_WATCHES:
                raise ContractRefusal("WATCH_LIMIT", f"at most {MAX_WATCHES} active watches")
            text = _fmt(now)
            # EXISTS / NOT_EXISTS start unobserved so that a condition already true is reported once.
            sig = None if kind in ("EXISTS", "NOT_EXISTS") else baseline
            connection.execute(
                "INSERT INTO watches (watch_id, label, kind, path, interval_s, state, last_sig, good_sig, next_check_utc, created_utc, updated_utc) "
                "VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?)",
                (watch_id, label, kind, real, interval_s, sig, None if sig == UNREADABLE else sig, _fmt(now + timedelta(seconds=interval_s)), text, text),
            )
        return self.get(watch_id)

    def cancel(self, watch_id: str) -> WatchRow:
        with self._write() as connection:
            if connection.execute("SELECT 1 FROM watches WHERE watch_id = ?", (watch_id,)).fetchone() is None:
                raise ContractRefusal("WATCH_UNKNOWN", "no such watch")
            connection.execute("UPDATE watches SET state = 'CANCELLED', updated_utc = ? WHERE watch_id = ? AND state = 'ACTIVE'",
                               (_fmt(self._now()), watch_id))
        return self.get(watch_id)

    def ack(self, notification_id: int) -> WatchNotification:
        with self._write() as connection:
            row = connection.execute("SELECT * FROM watch_notifications WHERE notification_id = ?", (notification_id,)).fetchone()
            if row is None:
                raise ContractRefusal("NOTIFICATION_UNKNOWN", "no such notification")
            if row["acked_utc"] is None:
                connection.execute("UPDATE watch_notifications SET acked_utc = ? WHERE notification_id = ?",
                                   (_fmt(self._now()), notification_id))
        return self.get_notification(notification_id)

    # -- evaluation (called by the Trigger tick) -----------------------------------------------------------------

    def tick(self) -> int:
        """Evaluate the watches that are due; returns how many notification rows were written."""

        now = self._now()
        with self._connect() as connection:
            rows = [_row(r) for r in connection.execute("SELECT * FROM watches WHERE state = 'ACTIVE' ORDER BY next_check_utc, rowid")]
        due = [w for w in rows if _parse(w.next_check_utc) <= now or _parse(w.next_check_utc) > now + timedelta(seconds=w.interval_s)]
        observed = [(w, observe(w.kind, w.path, self._roots, self._limits.max_hash_bytes, self._forbidden)) for w in due[:MAX_CHECKS_PER_TICK]]
        if not observed:  # nothing to write unless a finished window has something to summarise (no lock, no fsync otherwise)
            with self._connect() as connection:
                window = connection.execute("SELECT win_id, dropped FROM watch_window WHERE id = 1").fetchone()
            if window is None or window["win_id"] == self._win(now):
                return 0
        written = 0
        with self._write() as connection:  # file reading is done; one short transaction applies it all
            written += self._roll(connection, now)
            for watch, sig in observed:
                written += self._apply(connection, watch, sig, now)
        return written

    def _roll(self, connection: sqlite3.Connection, now: datetime) -> int:
        """Close a finished window: ONE summary notification carries what it dropped."""

        win = self._win(now)
        row = connection.execute("SELECT * FROM watch_window WHERE id = 1").fetchone()
        if row is None:
            connection.execute("INSERT INTO watch_window (id, win_id, emitted, dropped) VALUES (1, ?, 0, 0)", (win,))
            return 0
        if row["win_id"] == win:
            return 0
        wrote = 0
        if row["dropped"] > 0:
            connection.execute(
                "INSERT INTO watch_notifications (watch_id, kind, label, count, created_utc) VALUES (NULL, ?, '', ?, ?)",
                (SUMMARY, row["dropped"], _fmt(now)),
            )
            wrote = 1
        connection.execute("UPDATE watch_window SET win_id = ?, emitted = 0, dropped = 0 WHERE id = 1", (win,))
        return wrote

    def _apply(self, connection: sqlite3.Connection, seen: WatchRow, sig: str, now: datetime) -> int:
        cur = connection.execute("SELECT * FROM watches WHERE watch_id = ? AND state = 'ACTIVE'", (seen.watch_id,)).fetchone()
        if cur is None or cur["last_sig"] != seen.last_sig:
            return 0  # cancelled, or another process moved it, since we looked
        event = decide(cur["kind"], cur["last_sig"], sig, cur["good_sig"])
        good = cur["good_sig"] if sig == UNREADABLE else sig
        win = self._win(now)
        window = connection.execute("SELECT * FROM watch_window WHERE id = 1").fetchone()
        win_emitted = cur["win_emitted"] if cur["win_id"] == win else 0
        deduped, dropped = cur["deduped"], cur["dropped"]
        last_kind, last_sig = cur["last_event_kind"], cur["last_event_sig"]
        wrote = 0
        if event is not None:
            if (event, sig) == (last_kind, last_sig):
                deduped += 1
            elif win_emitted >= self._limits.per_watch_cap or window["emitted"] >= self._limits.global_cap:
                dropped += 1
                connection.execute("UPDATE watch_window SET dropped = dropped + 1 WHERE id = 1")
                last_kind, last_sig = event, sig
            else:
                connection.execute(
                    "INSERT INTO watch_notifications (watch_id, kind, label, count, created_utc) VALUES (?, ?, ?, 1, ?)",
                    (cur["watch_id"], event, cur["label"], _fmt(now)),
                )
                connection.execute("UPDATE watch_window SET emitted = emitted + 1 WHERE id = 1")
                win_emitted += 1
                last_kind, last_sig = event, sig
                wrote = 1
        elif sig != cur["last_sig"]:
            last_kind = last_sig = None  # the state moved without an event: the next event is a new one, not a repeat
        connection.execute(
            "UPDATE watches SET last_sig = ?, good_sig = ?, next_check_utc = ?, win_id = ?, win_emitted = ?, last_event_kind = ?, "
            "last_event_sig = ?, deduped = ?, dropped = ?, updated_utc = ? WHERE watch_id = ?",
            (sig, good, _fmt(now + timedelta(seconds=cur["interval_s"])), win, win_emitted, last_kind, last_sig, deduped, dropped,
             _fmt(now), cur["watch_id"]),
        )
        return wrote

    # -- reading ------------------------------------------------------------------------------------------------

    def get(self, watch_id: str) -> WatchRow:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM watches WHERE watch_id = ?", (watch_id,)).fetchone()
        if row is None:
            raise ContractRefusal("WATCH_UNKNOWN", "no such watch")
        return _row(row)

    def list_watches(self) -> list[WatchRow]:
        with self._connect() as connection:
            return [_row(r) for r in connection.execute("SELECT * FROM watches ORDER BY created_utc, watch_id")]

    def get_notification(self, notification_id: int) -> WatchNotification:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM watch_notifications WHERE notification_id = ?", (notification_id,)).fetchone()
        if row is None:
            raise ContractRefusal("NOTIFICATION_UNKNOWN", "no such notification")
        return _note(row)

    def list_notifications(self, *, unacked_only: bool = False) -> list[WatchNotification]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM watch_notifications" + (" WHERE acked_utc IS NULL" if unacked_only else "") + " ORDER BY notification_id"
            ).fetchall()
        return [_note(r) for r in rows]


__all__ = ["FileWatcher", "WatchLimits", "WatchNotification", "WatchRow", "decide", "observe", "validate_target"]
