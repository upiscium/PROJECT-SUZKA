"""#489 / #488 first slice: the recall-event ledger.

An append-only record of which memory items ENTERED THE PROMPT at each Chat turn.  "Recalled" here means "was in the model
input" (history exchange, Working Memory evidence row, or conversation-trace line), not "was retrieved": a retrieval top-k is
mostly unused.  It is an OBSERVATION: it never feeds retrieval, ranking, archiving or any behaviour, and it is not a
statement that anything was forgotten.

* The file holds ids, ranks and counters only.  No user, model or memory text, ever (the schema has no text column and ids
  are checked against a closed pattern).
* Strict schema, private 0600 file, append-only triggers (UPDATE and DELETE abort), a hard page cap.
* One ``recall_turns`` row per recorded turn, with a monotone ``turn_seq`` and the ``item_count`` of its items, so a deleted
  row or a half-written turn is detectable.  ``dropped_before`` counts the turns THIS process failed to record just before
  this one, and ``event_sequence`` (the runtime's own counter) exposes a turn that was never recorded, so "not recorded" is
  distinguishable from "not recalled".
* ``record_turn`` is best effort: it never raises, uses a short bounded lock wait, and logs only an error class.
* ``offered_count`` is the number of items the caller offered; ``item_count`` is how many were stored.  Items dropped for an
  invalid id or rank, a duplicate ``(source_kind, domain, item_id)`` or the 64-item cap make ``offered_count > item_count``,
  so a truncated turn is detectable.  The uniqueness key includes ``domain``, so a WM_EVIDENCE episodic row and a semantic
  row that share an id are two rows, not one merged row.
* Schema version 2 added ``offered_count``.  A file at version 1 (or a non-empty file with version 0) is REFUSED with a
  clear error rather than guessed at or silently written to: move it aside to start a new ledger.

Known approximations (both are on purpose and neither changes behaviour):

* When the evidence limit's row count disagrees with the Attention payload, ``_episodes_in_working_memory_prompt`` fails
  closed and reports no Working Memory rows, so that turn UNDER-records WM_EVIDENCE.  Absence of a WM_EVIDENCE row is
  therefore "not shown or not known to be shown", never proof the row was absent from the prompt.
* A turn is recorded right BEFORE the model call, keyed by ``event_id``.  If the event is retried (replayed), the first
  record is kept and the later one is a quiet no-op, even if the retried prompt differs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Final

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION: Final = 2
MAX_ITEMS_PER_TURN: Final = 64
MAX_RANK: Final = 1023
BUSY_TIMEOUT_SECONDS: Final = 0.25  # a locked file costs a Chat turn at most this long, once
_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")


class SourceKind(StrEnum):
    HISTORY = "HISTORY"  # an exchange sent as chat history (rank 0 = oldest sent)
    WM_EVIDENCE = "WM_EVIDENCE"  # a Working Memory evidence row that survived the evidence limit (rank = order in the view)
    TRACE_LINE = "TRACE_LINE"  # a conversation-trace line rendered into the state block (legacy path)


class Domain(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


@dataclass(frozen=True, slots=True)
class RecallItem:
    source_kind: SourceKind
    domain: Domain
    item_id: str
    rank: int


def valid_id(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _statements() -> tuple[str, ...]:
    kinds = ",".join(f"'{kind.value}'" for kind in SourceKind)
    domains = ",".join(f"'{domain.value}'" for domain in Domain)
    id_check = "length({0}) BETWEEN 1 AND 128 AND {0} NOT GLOB '*[^A-Za-z0-9._:-]*'"
    return (
        f"""CREATE TABLE recall_turns (
    turn_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE CHECK ({id_check.format("event_id")}),
    context_id TEXT NOT NULL CHECK ({id_check.format("context_id")}),
    event_sequence INTEGER CHECK (event_sequence IS NULL OR event_sequence >= 0),
    item_count INTEGER NOT NULL CHECK (item_count BETWEEN 0 AND {MAX_ITEMS_PER_TURN}),
    offered_count INTEGER NOT NULL CHECK (offered_count >= item_count),
    dropped_before INTEGER NOT NULL CHECK (dropped_before >= 0),
    recorded_utc TEXT NOT NULL
) STRICT""",
        f"""CREATE TABLE recall_items (
    item_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_seq INTEGER NOT NULL REFERENCES recall_turns (turn_seq),
    source_kind TEXT NOT NULL CHECK (source_kind IN ({kinds})),
    domain TEXT NOT NULL CHECK (domain IN ({domains})),
    item_id TEXT NOT NULL CHECK ({id_check.format("item_id")}),
    rank INTEGER NOT NULL CHECK (rank BETWEEN 0 AND {MAX_RANK}),
    UNIQUE (turn_seq, source_kind, domain, item_id)
) STRICT""",
        "CREATE INDEX recall_items_by_item ON recall_items (item_id)",
        *(
            f"CREATE TRIGGER {table}_no_{verb.lower()} BEFORE {verb} ON {table} "
            f"BEGIN SELECT RAISE(ABORT, 'the recall ledger is append-only'); END"
            for table in ("recall_turns", "recall_items")
            for verb in ("UPDATE", "DELETE")
        ),
    )


def _secure_file(path: Path) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
    finally:
        os.close(descriptor)


def open_for_read(path: Path) -> sqlite3.Connection:
    """A read-only connection (``mode=ro``): it can neither create nor change the file."""

    connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=BUSY_TIMEOUT_SECONDS)
    connection.execute("PRAGMA query_only = ON")
    return connection


class RecallLedger:
    """The append-only store.  Construction creates the file; failures raise (callers that must not fail use ``record_turn``)."""

    def __init__(self, path: Path, *, max_page_count: int = 65_536) -> None:
        self.path = Path(path)
        self._max_page_count = int(max_page_count)
        self._lock = threading.Lock()
        self._dropped = 0
        _secure_file(self.path)
        with closing(self._connect()) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] != 0:
                        raise RuntimeError(
                            "recall ledger file is not empty but has no schema version; refusing to use it "
                            "(move it aside to start a new ledger)"
                        )
                    for statement in _statements():
                        connection.execute(statement)
                    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                except BaseException:
                    connection.rollback()
                    raise
                connection.commit()
            elif version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"recall ledger schema version {version} is not supported (expected {SCHEMA_VERSION}); "
                    "refusing to use it (move it aside to start a new ledger)"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA max_page_count = {self._max_page_count}")
        return connection

    @contextmanager
    def _writer(self) -> Iterator[sqlite3.Connection]:
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            connection.commit()

    def append_turn(
        self,
        *,
        event_id: str,
        context_id: str,
        event_sequence: int | None,
        items: Sequence[RecallItem],
    ) -> int | None:
        """Append one turn and its items atomically; returns ``turn_seq`` (None when the event was already recorded)."""

        if not (valid_id(event_id) and valid_id(context_id)):
            raise ValueError("invalid ledger id")
        clean: list[RecallItem] = []
        seen: set[tuple[SourceKind, Domain, str]] = set()
        offered = len(items)
        for item in items:
            key = (item.source_kind, item.domain, item.item_id)
            if valid_id(item.item_id) and 0 <= item.rank <= MAX_RANK and key not in seen and len(clean) < MAX_ITEMS_PER_TURN:
                seen.add(key)
                clean.append(item)
        with self._writer() as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO recall_turns"
                    " (event_id, context_id, event_sequence, item_count, offered_count, dropped_before, recorded_utc)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        context_id,
                        event_sequence,
                        len(clean),
                        offered,
                        self._dropped,
                        datetime.now(UTC).isoformat(),
                    ),
                )
            except sqlite3.IntegrityError as error:
                if getattr(error, "sqlite_errorname", "") == "SQLITE_CONSTRAINT_UNIQUE" and "event_id" in str(error):
                    return None  # a replay of the same event: one turn is one row
                raise  # a CHECK or other constraint failure is a real drop: record_turn counts and logs it
            turn_seq = cursor.lastrowid
            connection.executemany(
                "INSERT INTO recall_items (turn_seq, source_kind, domain, item_id, rank) VALUES (?, ?, ?, ?, ?)",
                [(turn_seq, item.source_kind.value, item.domain.value, item.item_id, item.rank) for item in clean],
            )
        self._dropped = 0
        return turn_seq

    def record_turn(
        self,
        *,
        event_id: str,
        context_id: str,
        event_sequence: int | None,
        items: Sequence[RecallItem],
    ) -> bool:
        """Best-effort ``append_turn``: never raises, never retries, logs an error class only."""

        try:
            self.append_turn(event_id=event_id, context_id=context_id, event_sequence=event_sequence, items=items)
            return True
        except Exception as error:  # noqa: BLE001 - a Chat turn must never fail because of an observation
            self._dropped += 1
            LOGGER.warning("recall ledger write failed (%s); the turn is not recorded", type(error).__name__)
            return False
