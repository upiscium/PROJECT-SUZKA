"""R23a-1 (#546): the durable chat-turn index and its closed state machine.

Real SQLite files under tmp_path.  No model, no runtime, no text."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import os
from pathlib import Path
import sqlite3
import stat
import threading
import uuid

import pytest

from suzka.runtime.chat_turn_store import ChatTurnRefusal, ChatTurnStore, TurnState


def digest(text: str = "request") -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def new_id() -> str:
    return str(uuid.uuid4())


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def store(tmp_path: Path, clock: Clock | None = None) -> ChatTurnStore:
    return ChatTurnStore(tmp_path / "state" / "turns.sqlite3", clock=clock or Clock())


def code_of(function: object, *args: object, **kwargs: object) -> str:
    with pytest.raises(ChatTurnRefusal) as caught:
        function(*args, **kwargs)  # type: ignore[operator]
    return caught.value.code


def raw(turns: ChatTurnStore) -> sqlite3.Connection:
    connection = sqlite3.connect(turns.path, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def test_accept_is_idempotent_and_a_different_request_under_the_same_id_conflicts(tmp_path: Path) -> None:
    turns = store(tmp_path)
    first, created = turns.accept("req-1", digest("a"))
    again, created_again = turns.accept("req-1", digest("a"))
    assert created is True and created_again is False and again == first
    assert first.state is TurnState.QUEUED and first.reason == "ACCEPTED" and first.event_id is None and first.transaction_id is None
    assert code_of(turns.accept, "req-1", digest("b")) == "IDEMPOTENCY_CONFLICT"
    assert turns.get("req-2") is None
    for bad in ("", " ", "-x", "a b", "x" * 129, "日本語"):
        assert code_of(turns.accept, bad, digest()) == "REQUEST_INVALID"
    assert code_of(turns.accept, "req-3", "short") == "REQUEST_INVALID"


def test_the_whole_lifecycle_and_its_log(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req-1", digest())
    event, transaction = new_id(), new_id()
    assert turns.start("req-1", 1, event).state is TurnState.RUNNING
    prepared = turns.prepare("req-1", 1, transaction)
    assert prepared.state is TurnState.PREPARED and prepared.transaction_id == transaction and prepared.event_id == event
    done = turns.complete("req-1", 1, transaction)
    assert done.state is TurnState.COMPLETED and done.terminal_utc is not None
    assert turns.events("req-1") == [(None, "QUEUED", "ACCEPTED"), ("QUEUED", "RUNNING", "STARTED"), ("RUNNING", "PREPARED", "PREPARED"),
                                     ("PREPARED", "COMPLETED", "COMPLETED")]
    assert turns.complete("req-1", 1, transaction) == done  # idempotent
    assert code_of(turns.complete, "req-1", 1, new_id()) == "TRANSACTION_MISMATCH"


def test_a_terminal_turn_never_changes_again(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("done", digest())
    turns.start("done", 1, new_id())
    transaction = new_id()
    turns.prepare("done", 1, transaction)
    turns.complete("done", 1, transaction)
    assert code_of(turns.fail, "done", 1, "HANDLER_FAILED") == "ILLEGAL_TRANSITION"  # a COMPLETED turn is never failed afterwards
    assert code_of(turns.request_cancel, "done") == "TOO_LATE"
    assert turns.get("done").state is TurnState.COMPLETED  # type: ignore[union-attr]
    turns.accept("failed", digest("f"))
    failed = turns.fail("failed", 1, "HANDLER_FAILED")
    assert turns.fail("failed", 1, "HANDLER_FAILED") == failed  # idempotent
    assert code_of(turns.start, "failed", 1, new_id()) == "ILLEGAL_TRANSITION"
    turns.accept("cancelled", digest("c"))
    cancelled = turns.request_cancel("cancelled")
    assert cancelled.state is TurnState.CANCELLED and turns.request_cancel("cancelled") == cancelled


def test_cancel_before_the_turn_runs_and_while_it_runs(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("queued", digest("q"))
    assert turns.request_cancel("queued").state is TurnState.CANCELLED
    assert turns.cancel_pending("queued", 1) is True
    assert code_of(turns.start, "queued", 1, new_id()) == "ILLEGAL_TRANSITION"  # the handler leaves without calling the model
    turns.accept("running", digest("r"))
    turns.start("running", 1, new_id())
    assert turns.cancel_pending("running", 1) is False
    flagged = turns.request_cancel("running")
    assert flagged.state is TurnState.RUNNING and flagged.cancel_requested is True
    assert turns.cancel_pending("running", 1) is True
    assert code_of(turns.prepare, "running", 1, new_id()) == "CANCEL_REQUESTED"  # the cancel got there first
    settled = turns.settle_cancelled("running", 1)
    assert settled.state is TurnState.CANCELLED and turns.settle_cancelled("running", 1) == settled
    turns.accept("plain", digest("p"))
    turns.start("plain", 1, new_id())
    assert code_of(turns.settle_cancelled, "plain", 1) == "ILLEGAL_TRANSITION"  # nothing was requested


def test_a_cancel_after_prepare_is_too_late_and_the_two_cannot_both_win(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("late", digest("l"))
    turns.start("late", 1, new_id())
    turns.prepare("late", 1, new_id())
    assert code_of(turns.request_cancel, "late") == "TOO_LATE"
    wins = {"prepare": 0, "cancel": 0}
    outcomes: list[str] = []
    for index in range(20):
        request_id = f"race-{index}"
        turns.accept(request_id, digest(request_id))
        turns.start(request_id, 1, new_id())
        barrier = threading.Barrier(2)

        def do_prepare() -> None:
            barrier.wait()
            try:
                turns.prepare(request_id, 1, new_id())
                wins["prepare"] += 1
            except ChatTurnRefusal:
                pass

        def do_cancel() -> None:
            barrier.wait()
            try:
                turns.request_cancel(request_id)
                wins["cancel"] += 1
            except ChatTurnRefusal:
                pass

        threads = [threading.Thread(target=do_prepare), threading.Thread(target=do_cancel)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        final = turns.get(request_id)
        assert final is not None
        if final.state is TurnState.PREPARED:
            assert final.cancel_requested is False  # never both prepared and cancel-flagged
            outcomes.append("prepared")
        else:
            assert final.state is TurnState.RUNNING and final.cancel_requested is True
            outcomes.append("cancel")
    assert len(outcomes) == 20 and all(o in ("prepared", "cancel") for o in outcomes)
    # every race had exactly one winner: a prepare that won made the cancel TOO_LATE, a cancel that won made the prepare refuse
    assert wins["prepare"] == outcomes.count("prepared") and wins["cancel"] >= outcomes.count("cancel")


def test_concurrent_accepts_of_one_id_make_one_row(tmp_path: Path) -> None:
    turns = store(tmp_path)
    results: list[bool] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def go() -> None:
        barrier.wait()
        try:
            results.append(turns.accept("same", digest("s"))[1])
        except Exception as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and results.count(True) == 1 and results.count(False) == 7
    assert len(raw(turns).execute("SELECT * FROM turns").fetchall()) == 1


def test_the_database_itself_refuses_illegal_changes(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    connection = raw(turns)
    for statement in (
        "UPDATE turns SET state = 'COMPLETED', transaction_id = '" + new_id() + "', terminal_utc = 'x' WHERE request_id = 'req'",  # QUEUED -> COMPLETED
        "UPDATE turns SET request_digest = '" + "0" * 64 + "' WHERE request_id = 'req'",
        "UPDATE turns SET request_id = 'other' WHERE request_id = 'req'",
        "DELETE FROM turns WHERE request_id = 'req'",
        "DELETE FROM turn_events WHERE request_id = 'req'",
        "UPDATE turn_events SET reason = 'STARTED'",
    ):
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(statement)
    turns.start("req", 1, new_id())
    transaction = new_id()
    turns.prepare("req", 1, transaction)
    for statement in (
        "UPDATE turns SET transaction_id = '" + new_id() + "' WHERE request_id = 'req'",  # set once
        "UPDATE turns SET event_id = '" + new_id() + "' WHERE request_id = 'req'",
        "UPDATE turns SET cancel_requested = 1 WHERE request_id = 'req'",  # too late to cancel
        "UPDATE turns SET state = 'RUNNING' WHERE request_id = 'req'",  # no way back
    ):
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(statement)
    turns.complete("req", 1, transaction)
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET reason = 'ABORTED' WHERE request_id = 'req'")  # terminal is final


def test_a_prepared_or_completed_row_must_carry_its_transaction(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    turns.start("req", 1, new_id())
    with pytest.raises(sqlite3.DatabaseError):
        raw(turns).execute("UPDATE turns SET state = 'PREPARED' WHERE request_id = 'req'")  # no transaction id


def test_the_store_never_fails_a_prepared_turn_on_its_own_word(tmp_path: Path) -> None:
    turns = store(tmp_path)
    for name in ("queued", "running", "prepared"):
        turns.accept(name, digest(name))
    turns.start("running", 1, new_id())
    turns.start("prepared", 1, new_id())
    turns.prepare("prepared", 1, new_id())
    # nothing has run: a QUEUED turn and a RUNNING one (handed nothing to the coordinator yet) fail on the caller's word
    assert turns.fail("queued", 1, "INTERRUPTED").state is TurnState.FAILED
    assert turns.fail("running", 1, "HANDLER_FAILED").state is TurnState.FAILED
    # a PREPARED turn HAS been handed over: it may have committed, so only the Journal's word fails it
    assert code_of(turns.fail, "prepared", 1, "ABORTED") == "EVIDENCE_REQUIRED"
    assert code_of(turns.fail, "prepared", 1, "INTERRUPTED") == "EVIDENCE_REQUIRED"
    assert turns.get("prepared").state is TurnState.PREPARED  # type: ignore[union-attr]
    assert turns.fail("prepared", 1, "ABORTED", journal_confirmed=True).state is TurnState.FAILED
    assert not hasattr(turns, "settle_interrupted")  # the start-up pass is settle_from_journal, which reads the Journal


def test_an_actor_of_an_earlier_attempt_moves_nothing(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("r", digest("a"))
    old_event, old_transaction = new_id(), new_id()
    turns.start("r", 1, old_event)
    turns.prepare("r", 1, old_transaction)
    turns.fail("r", 1, "ABORTED", journal_confirmed=True)
    second, created = turns.accept("r", digest("a"))
    assert (second.attempt, created) == (2, True)
    new_event = new_id()
    turns.start("r", 2, new_event)
    # a late callback of attempt 1 now tries every move: all are STALE_ATTEMPT, and attempt 2 is untouched
    for call in (lambda: turns.start("r", 1, new_id()), lambda: turns.prepare("r", 1, old_transaction), lambda: turns.complete("r", 1, old_transaction),
                 lambda: turns.fail("r", 1, "HANDLER_FAILED"), lambda: turns.settle_cancelled("r", 1)):
        assert code_of(call) == "STALE_ATTEMPT"
    assert turns.cancel_pending("r", 1) is True  # the stale handler is told to stop
    assert turns.cancel_pending("r", 2) is False
    live = turns.get("r")
    assert live is not None and (live.attempt, live.state, live.event_id, live.transaction_id) == (2, TurnState.RUNNING, new_event, None)
    # a stale start of an attempt that never ran cannot bind the new attempt to the wrong event either
    turns.accept("q", digest("q"))
    turns.fail("q", 1, "ADMISSION_REFUSED")
    turns.accept("q", digest("q"))
    assert code_of(turns.start, "q", 1, new_id()) == "STALE_ATTEMPT"
    assert turns.get("q").state is TurnState.QUEUED  # type: ignore[union-attr]
    assert code_of(turns.start, "q", 0, new_id()) == "REQUEST_INVALID"


def test_a_resend_after_a_failed_attempt_starts_the_next_attempt_and_other_endings_are_final(tmp_path: Path) -> None:
    turns = store(tmp_path)
    first, created = turns.accept("req", digest("a"))
    assert (first.attempt, created) == (1, True)
    turns.start("req", 1, new_id())
    turns.fail("req", 1, "INTERRUPTED")
    assert turns.get("req").state is TurnState.FAILED  # type: ignore[union-attr]
    second, created_again = turns.accept("req", digest("a"))  # the client resends: a new attempt, never a rewrite of the failed one
    assert (second.attempt, created_again, second.state) == (2, True, TurnState.QUEUED)
    same, created_same = turns.accept("req", digest("a"))
    assert created_same is False and same == second  # a resend while attempt 2 is live is the same turn
    assert code_of(turns.accept, "req", digest("other")) == "IDEMPOTENCY_CONFLICT"
    turns.start("req", 2, new_id())
    transaction = new_id()
    turns.prepare("req", 2, transaction)
    done = turns.complete("req", 2, transaction)
    again, created_final = turns.accept("req", digest("a"))
    assert created_final is False and again == done and again.attempt == 2  # COMPLETED is final: the resend gets the result back
    turns.accept("gone", digest("g"))
    turns.request_cancel("gone")
    gone, created_gone = turns.accept("gone", digest("g"))
    assert created_gone is False and gone.state is TurnState.CANCELLED  # a cancelled request_id is not re-run: the client uses a new one
    # the log keeps every attempt
    assert turns.events("req")[0] == (None, "QUEUED", "ACCEPTED") and turns.events("req").count((None, "QUEUED", "ACCEPTED")) == 2


def test_attempts_are_capped_and_cannot_be_forged_in_sql(tmp_path: Path) -> None:
    from suzka.runtime.chat_turn_store import MAX_ATTEMPTS

    turns = store(tmp_path)
    for index in range(MAX_ATTEMPTS):
        turn, created = turns.accept("flaky", digest("f"))
        assert created is True and turn.attempt == index + 1
        turns.fail("flaky", index + 1, "HANDLER_FAILED")
    assert code_of(turns.accept, "flaky", digest("f")) == "TOO_MANY_ATTEMPTS"
    connection = raw(turns)
    now = "2026-12-05T12:00:00.000000Z"
    insert = "INSERT INTO turns (request_id, attempt, request_digest, state, cancel_requested, reason, created_utc, updated_utc) VALUES "
    turns.accept("live", digest("l"))
    with pytest.raises(sqlite3.DatabaseError):  # attempt 2 while attempt 1 is still live
        connection.execute(insert + f"('live', 2, '{digest('l')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    turns.fail("live", 1, "HANDLER_FAILED")
    with pytest.raises(sqlite3.DatabaseError):  # a different request digest under the same id
        connection.execute(insert + f"('live', 2, '{digest('x')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    with pytest.raises(sqlite3.DatabaseError):  # a gap in the attempts
        connection.execute(insert + f"('live', 3, '{digest('l')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    with pytest.raises(sqlite3.DatabaseError):  # a duplicate attempt number
        connection.execute(insert + f"('live', 1, '{digest('l')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET attempt = 9 WHERE request_id = 'live'")


def test_an_event_or_transaction_is_never_reused_across_attempts(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest("a"))
    event = new_id()
    turns.start("req", 1, event)
    turns.fail("req", 1, "HANDLER_FAILED")
    turns.accept("req", digest("a"))
    assert code_of(turns.start, "req", 2, event) == "LINK_CONFLICT"  # one runtime event carried one attempt


def test_retention_deletes_only_old_terminal_turns(tmp_path: Path) -> None:
    clock = Clock()
    turns = store(tmp_path, clock)
    turns.accept("old-failed", digest("1"))
    turns.fail("old-failed", 1, "HANDLER_FAILED")
    turns.accept("old-failed", digest("1"))  # a second attempt: purged together with the first
    turns.fail("old-failed", 2, "HANDLER_FAILED")
    turns.accept("live", digest("2"))
    clock.now += timedelta(days=31)
    turns.accept("recent-failed", digest("3"))
    turns.fail("recent-failed", 1, "HANDLER_FAILED")
    removed = turns.purge_terminal_before(clock.now - timedelta(days=30))
    assert removed == 1 and turns.get("old-failed") is None and turns.get("live") is not None and turns.get("recent-failed") is not None
    assert turns.events("old-failed") == []
    assert [row[0] for row in raw(turns).execute("SELECT request_id FROM turns ORDER BY request_id")] == ["live", "recent-failed"]


def test_the_store_is_private_holds_no_text_and_refuses_foreign_files(tmp_path: Path) -> None:
    turns = store(tmp_path)
    assert stat.S_IMODE(turns.path.stat().st_mode) == 0o600
    columns = {row[1] for row in raw(turns).execute("PRAGMA table_info(turns)")}
    assert columns == {"request_id", "attempt", "request_digest", "state", "cancel_requested", "event_id", "transaction_id", "reason", "episode_id",
                       "experience_id", "created_utc", "updated_utc", "terminal_utc"}  # ids, digest, state: no message text, no reply
    link = tmp_path / "link.sqlite3"
    os.symlink(turns.path, link)
    assert code_of(ChatTurnStore, link) == "STORE_INVALID"
    foreign = tmp_path / "foreign.sqlite3"
    sqlite3.connect(foreign).executescript("CREATE TABLE other (x INTEGER);")
    assert code_of(ChatTurnStore, foreign) == "STORE_INVALID"
    again = ChatTurnStore(turns.path)  # reopening an existing store is fine
    assert again.get("nothing") is None


def test_a_missing_turn_is_not_found(tmp_path: Path) -> None:
    turns = store(tmp_path)
    for call in (lambda: turns.start("nope", 1, new_id()), lambda: turns.request_cancel("nope"), lambda: turns.prepare("nope", 1, new_id()),
                 lambda: turns.complete("nope", 1, new_id()), lambda: turns.fail("nope", 1, "HANDLER_FAILED"), lambda: turns.settle_cancelled("nope", 1)):
        assert code_of(call) == "NOT_FOUND"
    assert turns.cancel_pending("nope", 1) is True  # an unknown turn is not worth running
    assert code_of(turns.fail, "nope", 1, "BOGUS") == "REQUEST_INVALID"


def test_the_cancel_flag_is_one_way_and_only_a_running_turn_can_carry_it(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    connection = raw(turns)
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET cancel_requested = 1 WHERE request_id = 'req'")  # a QUEUED turn is cancelled by state, not by flag
    turns.start("req", 1, new_id())
    turns.request_cancel("req")
    for statement in (
        "UPDATE turns SET cancel_requested = 0 WHERE request_id = 'req'",  # a requested cancel is never withdrawn
        "UPDATE turns SET state = 'PREPARED', cancel_requested = 0, transaction_id = '" + new_id() + "' WHERE request_id = 'req'",
        "UPDATE turns SET state = 'PREPARED', transaction_id = '" + new_id() + "' WHERE request_id = 'req'",
    ):
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(statement)
    assert turns.get("req").cancel_requested is True  # type: ignore[union-attr]
    assert turns.events("req")[-1] == ("RUNNING", "RUNNING", "CANCEL_REQUESTED")  # the request left a trace
    again = turns.request_cancel("req")
    assert again.cancel_requested is True and turns.events("req").count(("RUNNING", "RUNNING", "CANCEL_REQUESTED")) == 1  # once


def test_the_database_refuses_rows_the_api_never_makes(tmp_path: Path) -> None:
    turns = store(tmp_path)
    connection = raw(turns)
    now = "2026-12-05T12:00:00.000000Z"
    base = "INSERT INTO turns (request_id, request_digest, state, cancel_requested, event_id, transaction_id, reason, created_utc, updated_utc{extra}) VALUES "
    good_digest = digest()
    bad_rows = (
        ("running without an event", f"('r1', '{good_digest}', 'RUNNING', 0, NULL, NULL, 'STARTED', '{now}', '{now}')"),
        ("queued with a transaction", f"('r2', '{good_digest}', 'QUEUED', 0, NULL, '{new_id()}', 'ACCEPTED', '{now}', '{now}')"),
        ("queued with a cancel flag", f"('r3', '{good_digest}', 'QUEUED', 1, NULL, NULL, 'ACCEPTED', '{now}', '{now}')"),
        ("running with a transaction", f"('r4', '{good_digest}', 'RUNNING', 0, '{new_id()}', '{new_id()}', 'STARTED', '{now}', '{now}')"),
        ("a request id with a space", f"('not an id', '{good_digest}', 'QUEUED', 0, NULL, NULL, 'ACCEPTED', '{now}', '{now}')"),
        ("a digest that is not hex", f"('r5', '{'z' * 64}', 'QUEUED', 0, NULL, NULL, 'ACCEPTED', '{now}', '{now}')"),
        ("an event id that is not a uuid", f"('r6', '{good_digest}', 'RUNNING', 0, '{'z' * 36}', NULL, 'STARTED', '{now}', '{now}')"),
    )
    for what, values in bad_rows:
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(base.format(extra="") + values)
        assert connection.execute("SELECT count(*) FROM turns").fetchone()[0] == 0, what


def test_an_existing_store_must_have_exactly_this_schema(tmp_path: Path) -> None:
    turns = store(tmp_path)
    raw(turns).execute("DROP TRIGGER turns_terminal_is_final")  # a store that lost a guard
    assert code_of(ChatTurnStore, turns.path) == "STORE_INVALID"
    fake = tmp_path / "fake.sqlite3"
    connection = sqlite3.connect(fake)
    connection.executescript("CREATE TABLE turns (request_id TEXT); PRAGMA user_version = 1;")  # a foreign file claiming version 1
    connection.close()
    assert code_of(ChatTurnStore, fake) == "STORE_INVALID"
    garbage = tmp_path / "garbage.sqlite3"
    garbage.write_bytes(b"this is not a database at all, " * 40)
    assert code_of(ChatTurnStore, garbage) == "STORE_INVALID"
    assert garbage.read_bytes().startswith(b"this is not")  # refused untouched: no WAL switch, no schema written


def test_a_foreign_database_is_not_switched_to_wal_before_it_is_refused(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.sqlite3"
    connection = sqlite3.connect(foreign)
    connection.executescript("CREATE TABLE other (x INTEGER);")
    connection.close()
    assert code_of(ChatTurnStore, foreign) == "STORE_INVALID"
    assert sqlite3.connect(foreign).execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert not Path(str(foreign) + "-wal").exists()


def test_the_same_start_twice_is_a_no_op_and_ids_cannot_be_reused_across_turns(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("a", digest("a"))
    turns.accept("b", digest("b"))
    event = new_id()
    first = turns.start("a", 1, event)
    assert turns.start("a", 1, event) == first and turns.events("a").count(("QUEUED", "RUNNING", "STARTED")) == 1
    assert code_of(turns.start, "a", 1, new_id()) == "ILLEGAL_TRANSITION"  # a different event for a running turn
    assert code_of(turns.start, "b", 1, event) == "LINK_CONFLICT"  # one runtime event cannot carry two turns
    transaction = new_id()
    turns.prepare("a", 1, transaction)
    turns.start("b", 1, new_id())
    assert code_of(turns.prepare, "b", 1, transaction) == "LINK_CONFLICT"  # nor one transaction
    assert code_of(turns.complete, "b", 1, new_id()) == "TRANSACTION_MISMATCH"
    assert turns.get("b").state is TurnState.RUNNING  # type: ignore[union-attr]  # a refused move left it untouched


def test_the_files_are_private_from_the_start_including_the_wal_side_files(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    names = [turns.path] + [Path(str(turns.path) + suffix) for suffix in ("-wal", "-shm") if Path(str(turns.path) + suffix).exists()]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in names), names


def test_a_naive_retention_cutoff_is_refused(tmp_path: Path) -> None:
    assert code_of(store(tmp_path).purge_terminal_before, datetime(2026, 1, 1)) == "REQUEST_INVALID"


def test_the_attempt_cap_is_in_the_schema_and_a_deleted_first_attempt_cannot_be_forged_back(tmp_path: Path) -> None:
    from suzka.runtime.chat_turn_store import MAX_ATTEMPTS

    turns = store(tmp_path)
    connection = raw(turns)
    now = "2026-12-05T12:00:00.000000Z"
    insert = "INSERT INTO turns (request_id, attempt, request_digest, state, cancel_requested, reason, created_utc, updated_utc) VALUES "
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute(insert + f"('over', {MAX_ATTEMPTS + 1}, '{digest('o')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    turns.accept("req", digest("a"))
    turns.fail("req", 1, "HANDLER_FAILED")
    turns.accept("req", digest("a"))  # attempt 2 is live
    connection.execute("DELETE FROM turn_events WHERE request_id = 'req' AND attempt = 1")
    connection.execute("DELETE FROM turns WHERE request_id = 'req' AND attempt = 1")  # raw SQL removed the failed attempt 1
    with pytest.raises(sqlite3.DatabaseError):  # ...and attempt 1 cannot be inserted again beside the live attempt 2
        connection.execute(insert + f"('req', 1, '{digest('a')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    assert [row[0] for row in connection.execute("SELECT attempt FROM turns WHERE request_id = 'req'")] == [2]


def test_the_event_log_can_be_read_per_attempt(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest("a"))
    turns.start("req", 1, new_id())
    turns.fail("req", 1, "HANDLER_FAILED")
    turns.accept("req", digest("a"))
    assert turns.events("req", 1) == [(None, "QUEUED", "ACCEPTED"), ("QUEUED", "RUNNING", "STARTED"), ("RUNNING", "FAILED", "HANDLER_FAILED")]
    assert turns.events("req", 2) == [(None, "QUEUED", "ACCEPTED")]
    assert len(turns.events("req")) == 4


EPISODE = "episode-" + "0123abcd-4567-89ab-cdef-0123456789ab"
EXPERIENCE = "experience-" + "0123abcd-4567-89ab-cdef-0123456789ab"


def prepared(turns: ChatTurnStore, name: str = "req") -> str:
    turns.accept(name, digest(name))
    turns.start(name, 1, new_id())
    transaction = new_id()
    turns.prepare(name, 1, transaction)
    return transaction


def test_a_completed_turn_records_the_ids_of_what_it_committed_once(tmp_path: Path) -> None:
    turns = store(tmp_path)
    transaction = prepared(turns)
    done = turns.complete("req", 1, transaction, episode_id=EPISODE, experience_id=EXPERIENCE)
    assert (done.episode_id, done.experience_id) == (EPISODE, EXPERIENCE)
    again = turns.complete("req", 1, transaction)  # a repeat, or a repair, changes nothing
    assert again == done
    other = prepared(turns, "other")
    plain = turns.complete("other", 1, other)
    assert plain.episode_id is None and plain.experience_id is None  # a turn with no episode id is still COMPLETED


def test_result_ids_are_only_ids_of_the_right_form_only_on_a_completed_turn_and_never_change(tmp_path: Path) -> None:
    turns = store(tmp_path)
    transaction = prepared(turns)
    for bad in ("episode-x", "experience-" + "0" * 36, "episode-" + "g" * 36, "a reply that is text", "episode-" + "0123abcd-4567-89ab-cdef-0123456789ab" + "0"):
        assert code_of(turns.complete, "req", 1, transaction, episode_id=bad) == "REQUEST_INVALID"
    assert code_of(turns.complete, "req", 1, transaction, experience_id=EPISODE) == "REQUEST_INVALID"  # an episode id is not an experience id
    assert turns.get("req").state is TurnState.PREPARED  # type: ignore[union-attr]  # the refusals changed nothing
    connection = raw(turns)
    with pytest.raises(sqlite3.DatabaseError):  # only a COMPLETED turn carries them
        connection.execute(f"UPDATE turns SET episode_id = '{EPISODE}' WHERE request_id = 'req'")
    turns.complete("req", 1, transaction, episode_id=EPISODE)
    with pytest.raises(sqlite3.DatabaseError):  # set once
        connection.execute(f"UPDATE turns SET episode_id = '{EPISODE[:-1]}c' WHERE request_id = 'req'")
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET experience_id = '" + EXPERIENCE + "' WHERE request_id = 'req'")  # terminal is final
