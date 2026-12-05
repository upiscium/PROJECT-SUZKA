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
    assert turns.start("req-1", event).state is TurnState.RUNNING
    prepared = turns.prepare("req-1", transaction)
    assert prepared.state is TurnState.PREPARED and prepared.transaction_id == transaction and prepared.event_id == event
    done = turns.complete("req-1", transaction)
    assert done.state is TurnState.COMPLETED and done.terminal_utc is not None
    assert turns.events("req-1") == [(None, "QUEUED", "ACCEPTED"), ("QUEUED", "RUNNING", "STARTED"), ("RUNNING", "PREPARED", "PREPARED"),
                                     ("PREPARED", "COMPLETED", "COMPLETED")]
    assert turns.complete("req-1", transaction) == done  # idempotent
    assert code_of(turns.complete, "req-1", new_id()) == "TRANSACTION_MISMATCH"


def test_a_terminal_turn_never_changes_again(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("done", digest())
    turns.start("done", new_id())
    transaction = new_id()
    turns.prepare("done", transaction)
    turns.complete("done", transaction)
    assert code_of(turns.fail, "done", "HANDLER_FAILED") == "ILLEGAL_TRANSITION"  # a COMPLETED turn is never failed afterwards
    assert code_of(turns.request_cancel, "done") == "TOO_LATE"
    assert turns.get("done").state is TurnState.COMPLETED  # type: ignore[union-attr]
    turns.accept("failed", digest("f"))
    failed = turns.fail("failed", "HANDLER_FAILED")
    assert turns.fail("failed", "HANDLER_FAILED") == failed  # idempotent
    assert code_of(turns.start, "failed", new_id()) == "ILLEGAL_TRANSITION"
    turns.accept("cancelled", digest("c"))
    cancelled = turns.request_cancel("cancelled")
    assert cancelled.state is TurnState.CANCELLED and turns.request_cancel("cancelled") == cancelled


def test_cancel_before_the_turn_runs_and_while_it_runs(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("queued", digest("q"))
    assert turns.request_cancel("queued").state is TurnState.CANCELLED
    assert turns.cancel_pending("queued") is True
    assert code_of(turns.start, "queued", new_id()) == "ILLEGAL_TRANSITION"  # the handler leaves without calling the model
    turns.accept("running", digest("r"))
    turns.start("running", new_id())
    assert turns.cancel_pending("running") is False
    flagged = turns.request_cancel("running")
    assert flagged.state is TurnState.RUNNING and flagged.cancel_requested is True
    assert turns.cancel_pending("running") is True
    assert code_of(turns.prepare, "running", new_id()) == "CANCEL_REQUESTED"  # the cancel got there first
    settled = turns.settle_cancelled("running")
    assert settled.state is TurnState.CANCELLED and turns.settle_cancelled("running") == settled
    turns.accept("plain", digest("p"))
    turns.start("plain", new_id())
    assert code_of(turns.settle_cancelled, "plain") == "ILLEGAL_TRANSITION"  # nothing was requested


def test_a_cancel_after_prepare_is_too_late_and_the_two_cannot_both_win(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("late", digest("l"))
    turns.start("late", new_id())
    turns.prepare("late", new_id())
    assert code_of(turns.request_cancel, "late") == "TOO_LATE"
    wins = {"prepare": 0, "cancel": 0}
    outcomes: list[str] = []
    for index in range(20):
        request_id = f"race-{index}"
        turns.accept(request_id, digest(request_id))
        turns.start(request_id, new_id())
        barrier = threading.Barrier(2)

        def do_prepare() -> None:
            barrier.wait()
            try:
                turns.prepare(request_id, new_id())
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
    turns.start("req", new_id())
    transaction = new_id()
    turns.prepare("req", transaction)
    for statement in (
        "UPDATE turns SET transaction_id = '" + new_id() + "' WHERE request_id = 'req'",  # set once
        "UPDATE turns SET event_id = '" + new_id() + "' WHERE request_id = 'req'",
        "UPDATE turns SET cancel_requested = 1 WHERE request_id = 'req'",  # too late to cancel
        "UPDATE turns SET state = 'RUNNING' WHERE request_id = 'req'",  # no way back
    ):
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(statement)
    turns.complete("req", transaction)
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET reason = 'ABORTED' WHERE request_id = 'req'")  # terminal is final


def test_a_prepared_or_completed_row_must_carry_its_transaction(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    turns.start("req", new_id())
    with pytest.raises(sqlite3.DatabaseError):
        raw(turns).execute("UPDATE turns SET state = 'PREPARED' WHERE request_id = 'req'")  # no transaction id


def test_start_up_closes_queued_and_running_turns_and_leaves_prepared_ones(tmp_path: Path) -> None:
    turns = store(tmp_path)
    for name in ("queued", "running", "prepared", "completed"):
        turns.accept(name, digest(name))
    turns.start("running", new_id())
    turns.start("prepared", new_id())
    turns.prepare("prepared", new_id())
    turns.start("completed", new_id())
    transaction = new_id()
    turns.prepare("completed", transaction)
    turns.complete("completed", transaction)
    settled = turns.settle_interrupted()
    assert sorted(t.request_id for t in settled) == ["queued", "running"]
    assert all(t.state is TurnState.FAILED and t.reason == "INTERRUPTED" for t in settled)
    assert [t.request_id for t in turns.unfinished()] == ["prepared"]
    assert turns.get("completed").state is TurnState.COMPLETED  # type: ignore[union-attr]
    assert turns.settle_interrupted() == []  # nothing left to settle


def test_a_resend_after_a_failed_attempt_starts_the_next_attempt_and_other_endings_are_final(tmp_path: Path) -> None:
    turns = store(tmp_path)
    first, created = turns.accept("req", digest("a"))
    assert (first.attempt, created) == (1, True)
    turns.start("req", new_id())
    turns.settle_interrupted()
    assert turns.get("req").state is TurnState.FAILED  # type: ignore[union-attr]
    second, created_again = turns.accept("req", digest("a"))  # the client resends: a new attempt, never a rewrite of the failed one
    assert (second.attempt, created_again, second.state) == (2, True, TurnState.QUEUED)
    same, created_same = turns.accept("req", digest("a"))
    assert created_same is False and same == second  # a resend while attempt 2 is live is the same turn
    assert code_of(turns.accept, "req", digest("other")) == "IDEMPOTENCY_CONFLICT"
    turns.start("req", new_id())
    transaction = new_id()
    turns.prepare("req", transaction)
    done = turns.complete("req", transaction)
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
        turns.fail("flaky", "HANDLER_FAILED")
    assert code_of(turns.accept, "flaky", digest("f")) == "TOO_MANY_ATTEMPTS"
    connection = raw(turns)
    now = "2026-12-05T12:00:00.000000Z"
    insert = "INSERT INTO turns (request_id, attempt, request_digest, state, cancel_requested, reason, created_utc, updated_utc) VALUES "
    turns.accept("live", digest("l"))
    with pytest.raises(sqlite3.DatabaseError):  # attempt 2 while attempt 1 is still live
        connection.execute(insert + f"('live', 2, '{digest('l')}', 'QUEUED', 0, 'ACCEPTED', '{now}', '{now}')")
    turns.fail("live", "HANDLER_FAILED")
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
    turns.start("req", event)
    turns.fail("req", "HANDLER_FAILED")
    turns.accept("req", digest("a"))
    assert code_of(turns.start, "req", event) == "LINK_CONFLICT"  # one runtime event carried one attempt


def test_retention_deletes_only_old_terminal_turns(tmp_path: Path) -> None:
    clock = Clock()
    turns = store(tmp_path, clock)
    turns.accept("old-failed", digest("1"))
    turns.fail("old-failed", "HANDLER_FAILED")
    turns.accept("old-failed", digest("1"))  # a second attempt: purged together with the first
    turns.fail("old-failed", "HANDLER_FAILED")
    turns.accept("live", digest("2"))
    clock.now += timedelta(days=31)
    turns.accept("recent-failed", digest("3"))
    turns.fail("recent-failed", "HANDLER_FAILED")
    removed = turns.purge_terminal_before(clock.now - timedelta(days=30))
    assert removed == 1 and turns.get("old-failed") is None and turns.get("live") is not None and turns.get("recent-failed") is not None
    assert turns.events("old-failed") == []
    assert [row[0] for row in raw(turns).execute("SELECT request_id FROM turns ORDER BY request_id")] == ["live", "recent-failed"]


def test_the_store_is_private_holds_no_text_and_refuses_foreign_files(tmp_path: Path) -> None:
    turns = store(tmp_path)
    assert stat.S_IMODE(turns.path.stat().st_mode) == 0o600
    columns = {row[1] for row in raw(turns).execute("PRAGMA table_info(turns)")}
    assert columns == {"request_id", "attempt", "request_digest", "state", "cancel_requested", "event_id", "transaction_id", "reason", "created_utc",
                       "updated_utc", "terminal_utc"}  # ids, digest, state: no message text, no reply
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
    for call in (lambda: turns.start("nope", new_id()), lambda: turns.request_cancel("nope"), lambda: turns.prepare("nope", new_id()),
                 lambda: turns.complete("nope", new_id()), lambda: turns.fail("nope", "HANDLER_FAILED"), lambda: turns.settle_cancelled("nope")):
        assert code_of(call) == "NOT_FOUND"
    assert turns.cancel_pending("nope") is True  # an unknown turn is not worth running
    assert code_of(turns.fail, "nope", "BOGUS") == "REQUEST_INVALID"


def test_the_cancel_flag_is_one_way_and_only_a_running_turn_can_carry_it(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    connection = raw(turns)
    with pytest.raises(sqlite3.DatabaseError):
        connection.execute("UPDATE turns SET cancel_requested = 1 WHERE request_id = 'req'")  # a QUEUED turn is cancelled by state, not by flag
    turns.start("req", new_id())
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
    first = turns.start("a", event)
    assert turns.start("a", event) == first and turns.events("a").count(("QUEUED", "RUNNING", "STARTED")) == 1
    assert code_of(turns.start, "a", new_id()) == "ILLEGAL_TRANSITION"  # a different event for a running turn
    assert code_of(turns.start, "b", event) == "LINK_CONFLICT"  # one runtime event cannot carry two turns
    transaction = new_id()
    turns.prepare("a", transaction)
    turns.start("b", new_id())
    assert code_of(turns.prepare, "b", transaction) == "LINK_CONFLICT"  # nor one transaction
    assert code_of(turns.complete, "b", new_id()) == "TRANSACTION_MISMATCH"
    assert turns.get("b").state is TurnState.RUNNING  # type: ignore[union-attr]  # a refused move left it untouched


def test_the_files_are_private_from_the_start_including_the_wal_side_files(tmp_path: Path) -> None:
    turns = store(tmp_path)
    turns.accept("req", digest())
    names = [turns.path] + [Path(str(turns.path) + suffix) for suffix in ("-wal", "-shm") if Path(str(turns.path) + suffix).exists()]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in names), names


def test_a_naive_retention_cutoff_is_refused(tmp_path: Path) -> None:
    assert code_of(store(tmp_path).purge_terminal_before, datetime(2026, 1, 1)) == "REQUEST_INVALID"
