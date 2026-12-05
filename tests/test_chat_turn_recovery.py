"""R23a-2 (#546): the turn index is repaired from the Journal.

A real EventJournal and TransactionCoordinator (the kit of tests/test_transaction_coordinator.py), a real ChatTurnStore.
No model, no runtime thread."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest

from suzka.runtime import CoordinatedResult, EventFailureCategory, EventLifecycle, TransactionKind
from suzka.runtime.chat_turn_recovery import JournalOutcome, journal_outcome, settle_from_journal
from suzka.runtime.chat_turn_store import ChatTurnStore, TurnState
from suzka.runtime.transaction_coordinator import TransactionCoordinator, TransactionPreparationError
from test_transaction_coordinator import ABORT_CAPABILITIES, HASH_0, FakeParticipant, commit_internal, coordinator, event, journal, start


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def turns(tmp_path: Path) -> ChatTurnStore:
    return ChatTurnStore(tmp_path / "turns.sqlite3")


def prepared_turn(store: ChatTurnStore, name: str, item: object) -> str:
    """A turn as the handler leaves it: started on the event, prepared with the transaction the coordinator will derive."""

    transaction_id = TransactionCoordinator.derive_transaction_id(item, TransactionKind.EVENT_MUTATION)  # type: ignore[arg-type]
    store.accept(name, digest(name))
    store.start(name, item.event_id)  # type: ignore[attr-defined]
    store.prepare(name, transaction_id)
    return transaction_id


def commit(value: object, item: object) -> None:
    coord = coordinator(value)  # type: ignore[arg-type]
    coord.prepare_result(item, CoordinatedResult("public", (FakeParticipant("ordinary.participant"),)))  # type: ignore[arg-type]
    coord.finalize_event(item, commit_internal(value, item))  # type: ignore[arg-type]


def test_a_committed_turn_is_completed(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("committed", 1)
    start(value, item)
    transaction_id = prepared_turn(store, "committed", item)
    commit(value, item)
    assert journal_outcome(value.inspect(), event_id=item.event_id, transaction_id=transaction_id) is JournalOutcome.COMMITTED
    report = settle_from_journal(store, value.inspect())
    assert report.completed == ("committed",) and report.failed == report.open == report.unknown == ()
    done = store.get("committed")
    assert done is not None and done.state is TurnState.COMPLETED and done.transaction_id == transaction_id
    assert settle_from_journal(store, value.inspect()) == settle_from_journal(store, value.inspect())  # nothing left: idempotent
    assert store.unfinished() == []


def test_an_aborted_transaction_fails_the_prepared_turn(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("aborted", 1)
    start(value, item)
    prepared_turn(store, "aborted", item)
    with pytest.raises(TransactionPreparationError):
        coordinator(value).prepare_result(item, CoordinatedResult("public", (FakeParticipant("ordinary.participant", capabilities=ABORT_CAPABILITIES, fail_prepare=True),)))
    report = settle_from_journal(store, value.inspect())
    assert report.failed == ("aborted",)
    failed = store.get("aborted")
    assert failed is not None and failed.state is TurnState.FAILED and failed.reason == "ABORTED"


def test_an_open_transaction_is_left_alone_until_it_is_resolved(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("in-doubt", 1)
    start(value, item)
    prepared_turn(store, "in-doubt", item)
    coordinator(value).prepare_result(item, CoordinatedResult("public", (FakeParticipant("ordinary.participant"),)))  # prepared, not finalized
    report = settle_from_journal(store, value.inspect())
    assert report.open == ("in-doubt",) and report.completed == report.failed == ()
    assert store.get("in-doubt").state is TurnState.PREPARED  # type: ignore[union-attr]


def test_an_open_transaction_that_later_commits_completes_the_turn(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("later", 1)
    start(value, item)
    prepared_turn(store, "later", item)
    coord = coordinator(value)
    coord.prepare_result(item, CoordinatedResult("public", (FakeParticipant("ordinary.participant"),)))
    assert settle_from_journal(store, value.inspect()).open == ("later",)
    coord.finalize_event(item, commit_internal(value, item))  # what the runtime's recovery / the finishing handler does
    report = settle_from_journal(store, value.inspect())
    assert report.completed == ("later",) and store.get("later").state is TurnState.COMPLETED  # type: ignore[union-attr]


def test_a_failed_handler_fails_a_running_turn_with_that_reason(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("handler-failed", 1)
    start(value, item)
    store.accept("handler-failed", digest("h"))
    store.start("handler-failed", item.event_id)
    value.append_failed(item, 0, HASH_0)
    report = settle_from_journal(store, value.inspect())
    assert report.failed == ("handler-failed",)
    failed = store.get("handler-failed")
    assert failed is not None and failed.state is TurnState.FAILED and failed.reason == "HANDLER_FAILED"


def test_a_committed_turn_the_index_never_saw_prepared_is_prepared_then_completed(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("late-index", 1)
    start(value, item)
    store.accept("late-index", digest("l"))
    store.start("late-index", item.event_id)  # RUNNING; the crash came before store.prepare
    commit(value, item)
    report = settle_from_journal(store, value.inspect())
    assert report.completed == ("late-index",)
    done = store.get("late-index")
    assert done is not None and done.state is TurnState.COMPLETED
    assert done.transaction_id == TransactionCoordinator.derive_transaction_id(item, TransactionKind.EVENT_MUTATION)


def test_a_turn_the_journal_does_not_know_is_reported_and_left_alone(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    store.accept("ghost", digest("g"))
    store.start("ghost", str(uuid.uuid4()))
    report = settle_from_journal(store, value.inspect())
    assert report.unknown == ("ghost",) and report.completed == report.failed == report.open == ()
    assert store.get("ghost").state is TurnState.RUNNING  # type: ignore[union-attr]  # neither completed nor failed: nobody guesses


def test_a_queued_turn_never_started_is_interrupted(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    store.accept("waiting", digest("w"))
    report = settle_from_journal(store, value.inspect())
    assert report.failed == ("waiting",)
    waiting = store.get("waiting")
    assert waiting is not None and waiting.state is TurnState.FAILED and waiting.reason == "INTERRUPTED"


def fake_inspection(*records: object) -> SimpleNamespace:
    return SimpleNamespace(records=records, carried_records=(), open_transactions=(), reconciliation_required_transactions=(), completed_transactions=(),
                           reconciled_transactions=(), abort_required_transactions=(), aborted_transactions=())


def record(lifecycle: EventLifecycle, event_id: str, category: EventFailureCategory | None = None) -> SimpleNamespace:
    return SimpleNamespace(lifecycle=lifecycle, event_id=event_id, failure_category=category)


def test_the_journals_start_up_classification_decides_a_turn_with_no_transaction() -> None:
    event_id = str(uuid.uuid4())
    for category, expected in (
        (EventFailureCategory.ACCEPTED_NOT_STARTED, JournalOutcome.NOT_COMMITTED),
        (EventFailureCategory.UNCOMMITTED_AFTER_CRASH, JournalOutcome.NOT_COMMITTED),
        (EventFailureCategory.COMMITTED_BEFORE_CRASH, JournalOutcome.COMMITTED),
    ):
        inspection = fake_inspection(record(EventLifecycle.ACCEPTED, event_id), record(EventLifecycle.STARTED, event_id),
                                     record(EventLifecycle.RECOVERY_CLASSIFIED, event_id, category))
        assert journal_outcome(inspection, event_id=event_id, transaction_id=None) is expected, category
    only_started = fake_inspection(record(EventLifecycle.ACCEPTED, event_id), record(EventLifecycle.STARTED, event_id))
    assert journal_outcome(only_started, event_id=event_id, transaction_id=None) is JournalOutcome.OPEN
    assert journal_outcome(only_started, event_id=None, transaction_id=None) is JournalOutcome.UNKNOWN
    assert journal_outcome(fake_inspection(), event_id=event_id, transaction_id=None) is JournalOutcome.UNKNOWN
    completed = fake_inspection(record(EventLifecycle.COMPLETED, event_id))
    assert journal_outcome(completed, event_id=event_id, transaction_id=None) is JournalOutcome.COMMITTED
    failed = fake_inspection(record(EventLifecycle.FAILED, event_id, EventFailureCategory.HANDLER_FAILURE))
    assert journal_outcome(failed, event_id=event_id, transaction_id=None) is JournalOutcome.NOT_COMMITTED
