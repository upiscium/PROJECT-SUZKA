"""R23 (#546, unit 23a-2): the chat-turn index is repaired from the Journal, which stays the only authority on a commit.

``ChatTurnStore`` (23a-1) is a DERIVED index.  Whether a turn's effects were committed is what the Journal says: its
transaction ended ``TRANSACTION_COMPLETED`` / ``TRANSACTION_RECONCILED`` (committed), ``TRANSACTION_ABORTED`` or the event
``FAILED`` / was classified at start-up as never started or uncommitted (not committed), or is still unresolved.
``journal_outcome`` reads exactly that from a ``journal.inspect()`` snapshot; ``settle_from_journal`` applies it to the
store, to be called ONCE at start-up AFTER the runtime's own recovery (so that in-doubt transactions have been resolved by
the existing participants) and before the runtime accepts a chat.

What it never does: invent an outcome.  A turn the Journal does not know (its records are gone, or never existed) is
reported as ``unknown`` and left as it is; a transaction that is still open is ``open`` and left as it is.  Nothing here
changes ``AgentRuntime``, ``TransactionCoordinator``, start-up reconciliation or any participant."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from suzka.runtime.chat_turn_store import ChatTurn, ChatTurnStore, TurnState
from suzka.runtime.event_journal import EventFailureCategory, EventLifecycle


class JournalOutcome(StrEnum):
    COMMITTED = "COMMITTED"
    NOT_COMMITTED = "NOT_COMMITTED"
    OPEN = "OPEN"  # still unresolved: a later reconciliation will decide
    UNKNOWN = "UNKNOWN"  # the Journal has nothing about it


@dataclass(frozen=True, slots=True)
class SettleReport:
    completed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    open: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


def _transactions(inspection: Any) -> dict[str, tuple[str, str]]:
    """transaction_id -> (event_id, 'committed' | 'aborted' | 'open') for every transaction the snapshot classifies."""

    out: dict[str, tuple[str, str]] = {}
    for attribute, kind in (
        ("open_transactions", "open"), ("reconciliation_required_transactions", "open"), ("abort_required_transactions", "open"),
        ("completed_transactions", "committed"), ("reconciled_transactions", "committed"), ("aborted_transactions", "aborted"),
    ):
        for transaction in getattr(inspection, attribute, ()):
            out[transaction.transaction_id] = (transaction.event_id, kind)
    return out


def _records(inspection: Any) -> list[Any]:
    return [*getattr(inspection, "carried_records", ()), *getattr(inspection, "records", ())]


def journal_outcome(inspection: Any, *, event_id: str | None, transaction_id: str | None) -> JournalOutcome:
    """What the Journal says happened to one turn, from its transaction (if known) and otherwise from its event."""

    transactions = _transactions(inspection)
    if transaction_id is None and event_id is not None:  # the index may not have recorded the transaction: the event names it
        transaction_id = _transaction_of_event(inspection, event_id)
    known = None if transaction_id is None else transactions.get(transaction_id)
    if known is not None:
        return {"committed": JournalOutcome.COMMITTED, "aborted": JournalOutcome.NOT_COMMITTED, "open": JournalOutcome.OPEN}[known[1]]
    if event_id is None:
        return JournalOutcome.UNKNOWN
    lifecycles = {record.lifecycle for record in _records(inspection) if record.event_id == event_id}
    if not lifecycles:
        return JournalOutcome.UNKNOWN
    categories = {record.failure_category for record in _records(inspection)
                  if record.event_id == event_id and record.lifecycle is EventLifecycle.RECOVERY_CLASSIFIED}
    if EventFailureCategory.COMMITTED_BEFORE_CRASH in categories:
        return JournalOutcome.COMMITTED
    if categories & {EventFailureCategory.UNCOMMITTED_AFTER_CRASH, EventFailureCategory.ACCEPTED_NOT_STARTED}:
        return JournalOutcome.NOT_COMMITTED
    if EventLifecycle.FAILED in lifecycles:
        return JournalOutcome.NOT_COMMITTED
    if EventLifecycle.COMPLETED in lifecycles:
        return JournalOutcome.COMMITTED
    return JournalOutcome.OPEN  # accepted / started / prepared and nothing after


def _transaction_of_event(inspection: Any, event_id: str) -> str | None:
    return next((tx for tx, (event, _kind) in _transactions(inspection).items() if event == event_id), None)


def settle_from_journal(store: ChatTurnStore, inspection: Any) -> SettleReport:
    """Close every unfinished turn the Journal has an answer for; report the rest.  START-UP ONLY, after recovery.

    * QUEUED: its handler never started: FAILED(INTERRUPTED).
    * RUNNING / PREPARED: the Journal's outcome decides: COMMITTED -> COMPLETED (a RUNNING one is prepared first, with the
      transaction the Journal names), NOT_COMMITTED -> FAILED (``HANDLER_FAILED`` when the event failed, ``ABORTED`` for a
      prepared turn whose transaction aborted, ``INTERRUPTED`` otherwise), OPEN and UNKNOWN stay as they are."""

    completed: list[str] = []
    failed: list[str] = []
    still_open: list[str] = []
    unknown: list[str] = []
    for turn in store.unfinished():
        if turn.state is TurnState.QUEUED:
            store.fail(turn.request_id, "INTERRUPTED")
            failed.append(turn.request_id)
            continue
        outcome = journal_outcome(inspection, event_id=turn.event_id, transaction_id=turn.transaction_id)
        if outcome is JournalOutcome.COMMITTED:
            transaction_id = turn.transaction_id or (None if turn.event_id is None else _transaction_of_event(inspection, turn.event_id))
            if transaction_id is None:  # committed event without a transaction we can name: do not guess
                unknown.append(turn.request_id)
                continue
            if turn.state is TurnState.RUNNING:
                store.prepare(turn.request_id, transaction_id)
            store.complete(turn.request_id, transaction_id)
            completed.append(turn.request_id)
        elif outcome is JournalOutcome.NOT_COMMITTED:
            store.fail(turn.request_id, _failure_reason(turn, inspection))
            failed.append(turn.request_id)
        elif outcome is JournalOutcome.OPEN:
            still_open.append(turn.request_id)
        else:
            unknown.append(turn.request_id)
    return SettleReport(tuple(completed), tuple(failed), tuple(still_open), tuple(unknown))


def _failure_reason(turn: ChatTurn, inspection: Any) -> str:
    if turn.transaction_id is not None and _transactions(inspection).get(turn.transaction_id, ("", ""))[1] == "aborted":
        return "ABORTED"
    if turn.event_id is not None and any(record.event_id == turn.event_id and record.lifecycle is EventLifecycle.FAILED for record in _records(inspection)):
        return "HANDLER_FAILED"
    return "INTERRUPTED"


__all__ = ["JournalOutcome", "SettleReport", "journal_outcome", "settle_from_journal"]
