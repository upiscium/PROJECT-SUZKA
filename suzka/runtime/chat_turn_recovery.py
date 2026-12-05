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

from suzka.runtime.chat_turn_store import ChatTurn, ChatTurnRefusal, ChatTurnStore, TurnState, is_episode_id
from suzka.runtime.event_journal import EventFailureCategory, EventLifecycle


class JournalOutcome(StrEnum):
    COMMITTED = "COMMITTED"
    NOT_COMMITTED = "NOT_COMMITTED"
    OPEN = "OPEN"  # still unresolved: a later reconciliation will decide
    UNKNOWN = "UNKNOWN"  # the Journal has nothing about it


@dataclass(frozen=True, slots=True)
class SettleReport:
    """What ``settle_from_journal`` did, by ``request_id``.  Every unfinished turn lands in exactly one bucket.

    ``conflicted``: the Journal says COMMITTED but the index cannot say so (a cancel was requested of the turn, and a
    COMPLETED row cannot carry a cancel request): left as it is, for the operator.  ``errors``: the store refused the move
    for that turn (the code is not recorded here); the other turns were still settled."""

    completed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    open: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    conflicted: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _transactions(inspection: Any) -> dict[str, tuple[str, str, str]]:
    """transaction_id -> (event_id, 'committed' | 'aborted' | 'open', kind) for every transaction the snapshot classifies."""

    out: dict[str, tuple[str, str, str]] = {}
    for attribute, kind in (
        ("open_transactions", "open"), ("reconciliation_required_transactions", "open"), ("abort_required_transactions", "open"),
        ("completed_transactions", "committed"), ("reconciled_transactions", "committed"), ("aborted_transactions", "aborted"),
    ):
        for transaction in getattr(inspection, attribute, ()):
            out[transaction.transaction_id] = (transaction.event_id, kind, str(getattr(getattr(transaction, "kind", ""), "value", "")))
    return out


def _episode_id(inspection: Any, transaction_id: str) -> str | None:
    """The episode a transaction committed, derived (as the memory participant derives it) from the transaction and the
    operation digest the Journal recorded for ``memory.episodic``.  None when the Journal does not name it."""

    from suzka.memory.episodic_participant import MEMORY_EPISODIC_PARTICIPANT_ID, episodic_episode_id

    for attribute in ("completed_transactions", "reconciled_transactions"):
        for transaction in getattr(inspection, attribute, ()):
            if transaction.transaction_id != transaction_id:
                continue
            for requirement in transaction.required_participants:
                if requirement.participant_id == MEMORY_EPISODIC_PARTICIPANT_ID:
                    try:
                        return episodic_episode_id(transaction_id, requirement.participant_id, requirement.operation_digest)
                    except (TypeError, ValueError):
                        return None
    return None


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
    if known is None and transaction_id is not None and event_id is None:
        return JournalOutcome.UNKNOWN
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
    """The transaction an event carried: the EVENT_MUTATION one a chat turn uses.  An event with several candidates (or none)
    is ambiguous and yields None: nobody guesses which one is the turn's."""

    found = [tx for tx, (event, _bucket, kind) in _transactions(inspection).items() if event == event_id and kind in ("event_mutation", "")]
    return found[0] if len(found) == 1 else None


def settle_from_journal(store: ChatTurnStore, inspection: Any) -> SettleReport:
    """Close every unfinished turn the Journal has an answer for; report the rest.  START-UP ONLY, after recovery.

    Each turn is settled on its own: a refusal from the store for one turn is reported under ``errors`` and the loop goes on.

    * QUEUED: its handler never started: FAILED(INTERRUPTED).
    * RUNNING / PREPARED: the Journal's outcome decides: COMMITTED -> COMPLETED (a RUNNING one is prepared first, with the
      transaction the Journal names), NOT_COMMITTED -> FAILED (``HANDLER_FAILED`` when the event failed, ``ABORTED`` for a
      prepared turn whose transaction aborted, ``INTERRUPTED`` otherwise), OPEN and UNKNOWN stay as they are."""

    buckets: dict[str, list[str]] = {name: [] for name in ("completed", "failed", "open", "unknown", "conflicted", "errors")}
    for turn in store.unfinished():
        try:
            buckets[_settle_one(store, inspection, turn)].append(turn.request_id)
        except ChatTurnRefusal:  # one turn's trouble never stops the others, and nothing already settled is lost
            buckets["errors"].append(turn.request_id)
    return SettleReport(**{name: tuple(ids) for name, ids in buckets.items()})


def _settle_one(store: ChatTurnStore, inspection: Any, turn: ChatTurn) -> str:
    if turn.state is TurnState.QUEUED:
        # Its handler never started: the handler binds the event (``store.start``) BEFORE it can reach a commit, so a
        # QUEUED row has no commit behind it, and it has no event id to look up anyway.
        store.fail(turn.request_id, turn.attempt, "INTERRUPTED")
        return "failed"
    outcome = journal_outcome(inspection, event_id=turn.event_id, transaction_id=turn.transaction_id)
    if outcome is JournalOutcome.COMMITTED:
        transaction_id = turn.transaction_id or (None if turn.event_id is None else _transaction_of_event(inspection, turn.event_id))
        if transaction_id is None:  # committed, but no transaction we can name: do not guess
            return "unknown"
        if turn.state is TurnState.RUNNING:
            if turn.cancel_requested:  # committed AND cancel-flagged: the index cannot say COMPLETED, and it must not say FAILED
                return "conflicted"
            store.prepare(turn.request_id, turn.attempt, transaction_id)
        episode_id = _episode_id(inspection, transaction_id)  # the experience id is not derivable here: a start-up completion leaves it out
        store.complete(turn.request_id, turn.attempt, transaction_id, episode_id=episode_id if is_episode_id(episode_id) else None)
        return "completed"
    if outcome is JournalOutcome.NOT_COMMITTED:
        store.fail(turn.request_id, turn.attempt, _failure_reason(turn, inspection), journal_confirmed=True)  # the Journal said NOT_COMMITTED
        return "failed"
    return "open" if outcome is JournalOutcome.OPEN else "unknown"


def _failure_reason(turn: ChatTurn, inspection: Any) -> str:
    if turn.transaction_id is not None and _transactions(inspection).get(turn.transaction_id, ("", "", ""))[1] == "aborted":
        return "ABORTED"
    if turn.event_id is not None and any(record.event_id == turn.event_id and record.lifecycle is EventLifecycle.FAILED for record in _records(inspection)):
        return "HANDLER_FAILED"
    return "INTERRUPTED"


__all__ = ["JournalOutcome", "SettleReport", "journal_outcome", "settle_from_journal"]
