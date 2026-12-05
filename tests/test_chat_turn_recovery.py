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
from suzka.runtime.chat_turn_recovery import JournalOutcome, SettleReport, journal_outcome, settle_from_journal
from suzka.runtime.chat_turn_store import ChatTurnRefusal, ChatTurnStore, TurnState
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
    store.start(name, 1, item.event_id)  # type: ignore[attr-defined]
    store.prepare(name, 1, transaction_id)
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
    assert settle_from_journal(store, value.inspect()) == SettleReport()  # nothing left to do: an empty report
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
    store.start("handler-failed", 1, item.event_id)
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
    store.start("late-index", 1, item.event_id)  # RUNNING; the crash came before store.prepare
    commit(value, item)
    report = settle_from_journal(store, value.inspect())
    assert report.completed == ("late-index",)
    done = store.get("late-index")
    assert done is not None and done.state is TurnState.COMPLETED
    assert done.transaction_id == TransactionCoordinator.derive_transaction_id(item, TransactionKind.EVENT_MUTATION)


def test_a_turn_the_journal_does_not_know_is_reported_and_left_alone(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    store.accept("ghost", digest("g"))
    store.start("ghost", 1, str(uuid.uuid4()))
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


def test_a_committed_turn_with_a_pending_cancel_is_reported_not_failed_and_the_others_are_still_settled(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("cancelled-late", 1)
    start(value, item)
    store.accept("cancelled-late", digest("c"))
    store.start("cancelled-late", 1, item.event_id)
    store.request_cancel("cancelled-late")  # the cancel arrived, and then the turn committed anyway
    commit(value, item)
    store.accept("bystander", digest("b"))  # QUEUED, after it in the order
    report = settle_from_journal(store, value.inspect())
    assert report.conflicted == ("cancelled-late",) and report.failed == ("bystander",) and report.completed == ()
    assert store.get("cancelled-late").state is TurnState.RUNNING  # type: ignore[union-attr]  # neither COMPLETED nor FAILED: the Journal says committed
    assert store.get("bystander").state is TurnState.FAILED  # type: ignore[union-attr]


def test_one_turns_store_refusal_does_not_stop_the_rest(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    store.accept("first", digest("f"))  # QUEUED: it will be failed, and the store will refuse that for this one turn
    second = event("second", 1)
    start(value, second)
    prepared_turn(store, "second", second)
    commit(value, second)
    real_fail = store.fail

    def refusing(request_id: str, attempt: int, reason: str, **kwargs: object):  # type: ignore[no-untyped-def]
        if request_id == "first":
            raise ChatTurnRefusal("ILLEGAL_TRANSITION", "simulated")
        return real_fail(request_id, attempt, reason, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "fail", refusing)
        report = settle_from_journal(store, value.inspect())
    assert report.errors == ("first",) and report.completed == ("second",)  # the refusal is reported and the loop went on
    assert store.get("first").state is TurnState.QUEUED and store.get("second").state is TurnState.COMPLETED  # type: ignore[union-attr]


def test_a_transaction_named_by_an_event_is_only_used_when_it_is_unambiguous() -> None:
    event_id = str(uuid.uuid4())

    def transaction(name: str, kind: str) -> SimpleNamespace:
        return SimpleNamespace(transaction_id=name, event_id=event_id, kind=SimpleNamespace(value=kind))

    one = fake_inspection()
    one.completed_transactions = (transaction("tx-1", "event_mutation"),)
    assert journal_outcome(one, event_id=event_id, transaction_id=None) is JournalOutcome.COMMITTED
    ambiguous = fake_inspection()
    ambiguous.completed_transactions = (transaction("tx-1", "event_mutation"), transaction("tx-2", "event_mutation"))
    assert journal_outcome(ambiguous, event_id=event_id, transaction_id=None) is JournalOutcome.UNKNOWN  # nobody guesses which
    other_kind = fake_inspection()
    other_kind.aborted_transactions = (transaction("tx-m", "maintenance_mutation"),)
    other_kind.completed_transactions = (transaction("tx-1", "event_mutation"),)
    assert journal_outcome(other_kind, event_id=event_id, transaction_id=None) is JournalOutcome.COMMITTED  # the other kind does not shadow it


def test_every_transaction_bucket_maps_to_its_outcome() -> None:
    event_id = str(uuid.uuid4())

    def inspection_with(attribute: str) -> SimpleNamespace:
        found = fake_inspection()
        setattr(found, attribute, (SimpleNamespace(transaction_id="tx", event_id=event_id, kind=SimpleNamespace(value="event_mutation")),))
        return found

    expected = {
        "completed_transactions": JournalOutcome.COMMITTED, "reconciled_transactions": JournalOutcome.COMMITTED,
        "aborted_transactions": JournalOutcome.NOT_COMMITTED, "open_transactions": JournalOutcome.OPEN,
        "reconciliation_required_transactions": JournalOutcome.OPEN, "abort_required_transactions": JournalOutcome.OPEN,
    }
    for attribute, outcome in expected.items():
        assert journal_outcome(inspection_with(attribute), event_id=event_id, transaction_id="tx") is outcome, attribute


def test_a_prepared_turn_whose_event_completed_but_whose_transaction_left_the_snapshot_is_completed_from_its_own_record(tmp_path: Path) -> None:
    store = turns(tmp_path)
    event_id = str(uuid.uuid4())
    transaction_id = str(uuid.uuid4())
    store.accept("old", digest("o"))
    store.start("old", 1, event_id)
    store.prepare("old", 1, transaction_id)
    inspection = fake_inspection(record(EventLifecycle.COMPLETED, event_id))  # the transaction itself was archived
    report = settle_from_journal(store, inspection)
    assert report.completed == ("old",) and store.get("old").state is TurnState.COMPLETED  # type: ignore[union-attr]


def test_settling_a_second_attempt_acts_on_that_attempt_and_leaves_the_failed_first_alone(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    store.accept("retried", digest("r"))
    store.fail("retried", 1, "INTERRUPTED")  # attempt 1 never ran
    store.accept("retried", digest("r"))  # attempt 2
    item = event("retried-2", 1)
    start(value, item)
    transaction_id = TransactionCoordinator.derive_transaction_id(item, TransactionKind.EVENT_MUTATION)
    store.start("retried", 2, item.event_id)
    store.prepare("retried", 2, transaction_id)
    commit(value, item)
    report = settle_from_journal(store, value.inspect())
    assert report.completed == ("retried",)
    done = store.get("retried")
    assert done is not None and (done.attempt, done.state) == (2, TurnState.COMPLETED)
    assert store.events("retried", 1)[-1] == ("QUEUED", "FAILED", "INTERRUPTED")  # attempt 1 stays as it ended


def test_a_turn_completed_at_start_up_gets_its_episode_id_from_the_journals_operation_digest(tmp_path: Path) -> None:
    from suzka.memory.episodic_participant import MEMORY_EPISODIC_PARTICIPANT_ID, episodic_episode_id

    store = turns(tmp_path)
    event_id, transaction_id = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept("restarted", digest("r"))
    store.start("restarted", 1, event_id)
    store.prepare("restarted", 1, transaction_id)
    operation_digest = hashlib.sha256(b"the memory operation").hexdigest()
    requirement = SimpleNamespace(participant_id=MEMORY_EPISODIC_PARTICIPANT_ID, operation_digest=operation_digest)
    committed = SimpleNamespace(transaction_id=transaction_id, event_id=event_id, kind=SimpleNamespace(value="event_mutation"), required_participants=(requirement,))
    inspection = fake_inspection(record(EventLifecycle.COMPLETED, event_id))
    inspection.completed_transactions = (committed,)
    report = settle_from_journal(store, inspection)
    assert report.completed == ("restarted",)
    done = store.get("restarted")
    assert done is not None and done.episode_id == episodic_episode_id(transaction_id, MEMORY_EPISODIC_PARTICIPANT_ID, operation_digest)


def test_a_turn_completed_at_start_up_without_a_named_episode_is_completed_without_an_id(tmp_path: Path) -> None:
    value, store = journal(tmp_path / "events.jsonl"), turns(tmp_path)
    item = event("no-memory", 1)
    start(value, item)
    prepared_turn(store, "no-memory", item)
    commit(value, item)  # the kit's participant is not memory.episodic
    assert settle_from_journal(store, value.inspect()).completed == ("no-memory",)
    assert store.get("no-memory").episode_id is None  # type: ignore[union-attr]


def test_a_turn_in_the_reconciled_bucket_is_completed_with_its_derived_episode_id(tmp_path: Path) -> None:
    from suzka.memory.episodic_participant import MEMORY_EPISODIC_PARTICIPANT_ID, episodic_episode_id

    store = turns(tmp_path)
    event_id, transaction_id = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept("reconciled", digest("r"))
    store.start("reconciled", 1, event_id)
    store.prepare("reconciled", 1, transaction_id)
    operation_digest = hashlib.sha256(b"op").hexdigest()
    transaction = SimpleNamespace(transaction_id=transaction_id, event_id=event_id, kind=SimpleNamespace(value="event_mutation"),
                                  required_participants=(SimpleNamespace(participant_id=MEMORY_EPISODIC_PARTICIPANT_ID, operation_digest=operation_digest),))
    inspection = fake_inspection()
    inspection.reconciled_transactions = (transaction,)  # the runtime's recovery rolled it forward
    assert settle_from_journal(store, inspection).completed == ("reconciled",)
    assert store.get("reconciled").episode_id == episodic_episode_id(transaction_id, MEMORY_EPISODIC_PARTICIPANT_ID, operation_digest)  # type: ignore[union-attr]
